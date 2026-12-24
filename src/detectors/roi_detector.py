"""Lighting-resilient multi-cue ROI presence detector (LAB+CLAHE, pure-OpenCV SSIM, Canny Edge, HSV, Motion Guard)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.detectors.base import BaseDetector
from src.models import DetectionResult, ZoneSpec


class ROIDetector(BaseDetector):
    """Evaluates tool presence inside calibrated bounding boxes without requiring a GPU."""

    def __init__(
        self,
        zones: Optional[List[ZoneSpec]] = None,
        ref_bgr: Optional[np.ndarray] = None,
        motion_thresh: float = 26.0,
        weights: Tuple[float, float, float] = (0.50, 0.25, 0.25),
        ablation_absdiff_only: bool = False,
    ) -> None:
        self.zones: List[ZoneSpec] = list(zones) if zones is not None else []
        self.motion_thresh: float = float(motion_thresh)
        w_sum = float(sum(weights))
        if w_sum <= 1e-6:
            raise ValueError(f"weights sum must be positive, got {weights!r}")
        self.weights: Tuple[float, float, float] = (
            float(weights[0]) / w_sum,
            float(weights[1]) / w_sum,
            float(weights[2]) / w_sum,
        )
        self.ablation_absdiff_only: bool = bool(ablation_absdiff_only)

        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._ref_shape: Optional[Tuple[int, int]] = None  # (H, W)
        self._ref_bgr: Optional[np.ndarray] = None
        self._ref_gray_raw: Optional[np.ndarray] = None
        self._ref_l_raw: Optional[np.ndarray] = None
        self._ref_l_norm: Optional[np.ndarray] = None
        self._bg_mask: Optional[np.ndarray] = None
        self._ref_bg_stats: Tuple[float, float] = (128.0, 40.0)  # (mean, std)
        self._prev_gray_raw: Optional[np.ndarray] = None

        # Precomputed per-zone reference representations
        self._zone_slices: Dict[str, Tuple[int, int, int, int]] = {}
        self._ref_zone_cache: Dict[str, Dict[str, np.ndarray]] = {}

        if ref_bgr is not None:
            self.set_reference(ref_bgr, self.zones)

    @staticmethod
    def _compute_inner_roi(bbox: Tuple[int, int, int, int], frame_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
        """Clip bbox safely to frame bounds and apply a small inner margin to suppress border jitter."""
        fh, fw = frame_shape
        x, y, w, h = bbox
        x0 = max(0, min(fw - 1, int(x)))
        y0 = max(0, min(fh - 1, int(y)))
        x1 = max(x0 + 1, min(fw, int(x + max(1, w))))
        y1 = max(y0 + 1, min(fh, int(y + max(1, h))))

        cw = x1 - x0
        ch = y1 - y0
        if cw > 16:
            px = min(10, max(1, int(round(cw * 0.05))))
            x0 += px
            x1 -= px
        if ch > 16:
            py = min(10, max(1, int(round(ch * 0.05))))
            y0 += py
            y1 -= py
        return x0, y0, x1, y1

    def _normalize_luminance(self, bgr: np.ndarray, is_reference: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Convert BGR to LAB, compensate global scene lighting drift, and apply CLAHE on L."""
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_raw = lab[:, :, 0]

        if is_reference:
            l_stabilized = l_raw
        else:
            l_float = l_raw.astype(np.float32)
            ref_mean, ref_std = self._ref_bg_stats
            if self._bg_mask is not None:
                bg_vals = l_float[self._bg_mask]
            else:
                bg_vals = l_float.ravel()

            cur_mean = float(np.mean(bg_vals))
            cur_std = float(np.std(bg_vals))
            gain = float(np.clip(ref_std / max(cur_std, 12.0), 0.65, 1.55))
            stabilized = (l_float - cur_mean) * gain + ref_mean
            l_stabilized = np.clip(stabilized, 0.0, 255.0).astype(np.uint8)

        l_clahe = self._clahe.apply(l_stabilized)
        return l_raw, l_clahe

    @staticmethod
    def _compute_edge_field(l_norm_roi: np.ndarray) -> np.ndarray:
        """Compute soft Gaussian-smoothed Canny edge density field tolerant to 1-2px residual jitter."""
        blurred = cv2.GaussianBlur(l_norm_roi, (3, 3), 0.8)
        med = float(np.median(blurred))
        low = int(max(20.0, min(110.0, 0.55 * med)))
        high = int(max(low + 35, min(220.0, 1.25 * med)))
        edges = cv2.Canny(blurred, low, high)
        soft_edges = cv2.GaussianBlur(edges.astype(np.float32) / 255.0, (5, 5), 1.2)
        return soft_edges

    @staticmethod
    def _grid_bounds(length: int, n_splits: int) -> List[Tuple[int, int]]:
        splits = min(max(1, n_splits), max(1, length // 6))
        pts = np.linspace(0, length, splits + 1, dtype=int)
        return [(int(pts[i]), int(pts[i + 1])) for i in range(splits) if pts[i + 1] > pts[i]]

    @staticmethod
    def _pool_cell_scores(scores: List[float], tail_fraction: float = 0.22) -> float:
        """Blend overall mean with lower-tail cell average so thin tools (<20% of bbox) drop sharply when removed."""
        if not scores:
            return 1.0
        arr = np.sort(np.asarray(scores, dtype=np.float32))
        k = max(1, int(round(tail_fraction * arr.size)))
        low_tail = float(np.mean(arr[:k]))
        overall = float(np.mean(arr))
        return float(np.clip(0.25 * overall + 0.75 * low_tail, 0.0, 1.0))

    @staticmethod
    def _compute_hs_and_l_hists(bgr_roi: np.ndarray, l_norm_roi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute normalized 2D Hue-Saturation histogram (with achromatic hue stabilization) and 1D L histogram."""
        hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
        # Canonicalize undefined Hue on near-gray pixels (S < 18) so YUV420 codec rounding does not scatter bins
        hsv[hsv[:, :, 1] < 18, 0] = 0
        hs_hist = cv2.calcHist([hsv], [0, 1], None, [12, 12], [0, 180, 0, 256])
        cv2.normalize(hs_hist, hs_hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L2)

        l_hist = cv2.calcHist([l_norm_roi], [0], None, [12], [0, 256])
        cv2.normalize(l_hist, l_hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L2)
        return hs_hist, l_hist

    @classmethod
    def _compute_ssim(cls, ref_l: np.ndarray, cur_l: np.ndarray) -> float:
        """Pure-OpenCV Structural Similarity Index with 4x4 spatial lower-tail pooling in [0.0, 1.0]."""
        h, w = ref_l.shape[:2]
        min_dim = min(h, w)
        if min_dim < 3:
            diff = float(np.mean(np.abs(ref_l.astype(np.float32) - cur_l.astype(np.float32))))
            return float(np.clip(1.0 - diff / 128.0, 0.0, 1.0))

        k = 11 if min_dim >= 11 else max(3, (min_dim // 2) * 2 - 1)
        c1 = (0.01 * 255.0) ** 2
        c2 = (0.03 * 255.0) ** 2

        x = ref_l.astype(np.float32)
        y = cur_l.astype(np.float32)

        mu_x = cv2.GaussianBlur(x, (k, k), 1.5)
        mu_y = cv2.GaussianBlur(y, (k, k), 1.5)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x2 = np.maximum(0.0, cv2.GaussianBlur(x * x, (k, k), 1.5) - mu_x2)
        sigma_y2 = np.maximum(0.0, cv2.GaussianBlur(y * y, (k, k), 1.5) - mu_y2)
        sigma_xy = cv2.GaussianBlur(x * y, (k, k), 1.5) - mu_xy

        numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        denominator = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
        ssim_map = numerator / np.maximum(denominator, 1e-6)

        ys = cls._grid_bounds(h, 4)
        xs = cls._grid_bounds(w, 4)
        cell_scores = [
            float(np.clip(np.mean(ssim_map[ry0:ry1, rx0:rx1]), 0.0, 1.0))
            for ry0, ry1 in ys
            for rx0, rx1 in xs
        ]
        return cls._pool_cell_scores(cell_scores, tail_fraction=0.20)

    @classmethod
    def _compute_edge_similarity(cls, ref_edge: np.ndarray, cur_edge: np.ndarray) -> float:
        """Spatial-grid Soft Tanimoto/Dice structural overlap between smoothed Canny edge maps."""
        total_ref = float(np.sum(ref_edge * ref_edge))
        total_cur = float(np.sum(cur_edge * cur_edge))
        if (total_ref + total_cur) < 1e-3:
            return 1.0

        h, w = ref_edge.shape[:2]
        ys = cls._grid_bounds(h, 4)
        xs = cls._grid_bounds(w, 4)
        num_cells = max(1, len(ys) * len(xs))
        min_cell_energy = max(1e-3, 0.15 * (total_ref + total_cur) / num_cells)

        cell_scores: List[float] = []
        for ry0, ry1 in ys:
            for rx0, rx1 in xs:
                re_c = ref_edge[ry0:ry1, rx0:rx1]
                ce_c = cur_edge[ry0:ry1, rx0:rx1]
                denom = float(np.sum(re_c * re_c) + np.sum(ce_c * ce_c))
                if denom >= min_cell_energy:
                    overlap = 2.0 * float(np.sum(re_c * ce_c))
                    cell_scores.append(float(np.clip(overlap / (denom + 1e-5), 0.0, 1.0)))

        if not cell_scores:
            overlap = 2.0 * float(np.sum(ref_edge * cur_edge))
            return float(np.clip(overlap / (total_ref + total_cur + 1e-5), 0.0, 1.0))
        return cls._pool_cell_scores(cell_scores, tail_fraction=0.25)

    @classmethod
    def _compute_grid_hists(cls, bgr_roi: np.ndarray, l_norm_roi: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Compute per-cell (HS, L) histograms over a 3x3 spatial grid."""
        h, w = l_norm_roi.shape[:2]
        ys = cls._grid_bounds(h, 3)
        xs = cls._grid_bounds(w, 3)
        out: List[Tuple[np.ndarray, np.ndarray]] = []
        for ry0, ry1 in ys:
            for rx0, rx1 in xs:
                out.append(cls._compute_hs_and_l_hists(bgr_roi[ry0:ry1, rx0:rx1], l_norm_roi[ry0:ry1, rx0:rx1]))
        return out

    @classmethod
    def _compute_hsv_grid_similarity(
        cls,
        ref_hists: List[Tuple[np.ndarray, np.ndarray]],
        cur_hists: List[Tuple[np.ndarray, np.ndarray]],
    ) -> float:
        cell_scores: List[float] = []
        for (r_hs, r_l), (c_hs, c_l) in zip(ref_hists, cur_hists):
            hs_c = cls._safe_hist_correl(r_hs, c_hs)
            l_c = cls._safe_hist_correl(r_l, c_l)
            cell_scores.append(float(np.clip(0.75 * hs_c + 0.25 * l_c, 0.0, 1.0)))
        return cls._pool_cell_scores(cell_scores, tail_fraction=0.25)

    @staticmethod
    def _safe_hist_correl(h1: np.ndarray, h2: np.ndarray) -> float:
        """Compute histogram correlation safely even if one histogram has zero variance."""
        if float(np.std(h1)) < 1e-7 and float(np.std(h2)) < 1e-7:
            # Both histograms are uniform or concentrated in identical single bin
            dist = float(np.linalg.norm(h1 - h2))
            return float(np.clip(1.0 - dist, 0.0, 1.0))
        if float(np.std(h1)) < 1e-7 or float(np.std(h2)) < 1e-7:
            # One has spread, the other collapsed to uniform/single bin -> check L2 similarity
            dot = float(np.sum(h1 * h2))
            return float(np.clip(dot, 0.0, 1.0))
        corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
        if not np.isfinite(corr):
            return 0.0
        return float(np.clip(corr, 0.0, 1.0))

    def set_reference(self, ref_bgr: np.ndarray, zones: List[ZoneSpec]) -> None:
        """Precompute normalized reference board features for all zones."""
        if ref_bgr is None or ref_bgr.size == 0:
            raise ValueError("Reference image cannot be None or empty.")

        self.zones = list(zones)
        fh, fw = ref_bgr.shape[:2]
        self._ref_shape = (fh, fw)
        self._ref_bgr = ref_bgr.copy()
        self._ref_gray_raw = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
        self._prev_gray_raw = None

        # Build background mask (pixels outside monitored tool zones) for global exposure tracking
        mask = np.ones((fh, fw), dtype=bool)
        for z in self.zones:
            bx, by, bw, bh = z.bbox
            x0 = max(0, min(fw, bx))
            y0 = max(0, min(fh, by))
            x1 = max(x0, min(fw, bx + bw))
            y1 = max(y0, min(fh, by + bh))
            mask[y0:y1, x0:x1] = False

        if int(np.count_nonzero(mask)) >= int(0.15 * fh * fw):
            self._bg_mask = mask
        else:
            self._bg_mask = None

        l_raw, l_norm = self._normalize_luminance(ref_bgr, is_reference=True)
        self._ref_l_raw = l_raw
        self._ref_l_norm = l_norm

        bg_pixels = l_raw[self._bg_mask].astype(np.float32) if self._bg_mask is not None else l_raw.astype(np.float32).ravel()
        self._ref_bg_stats = (float(np.mean(bg_pixels)), max(12.0, float(np.std(bg_pixels))))

        self._zone_slices.clear()
        self._ref_zone_cache.clear()

        for z in self.zones:
            x0, y0, x1, y1 = self._compute_inner_roi(z.bbox, (fh, fw))
            self._zone_slices[z.item_id] = (x0, y0, x1, y1)

            roi_bgr = ref_bgr[y0:y1, x0:x1]
            roi_gray = self._ref_gray_raw[y0:y1, x0:x1]
            roi_l = l_norm[y0:y1, x0:x1]
            roi_edge = self._compute_edge_field(roi_l)
            cell_hists = self._compute_grid_hists(roi_bgr, roi_l)

            self._ref_zone_cache[z.item_id] = {
                "gray": roi_gray,
                "l_norm": roi_l,
                "edge": roi_edge,
                "cell_hists": cell_hists,
            }

    def detect(self, frame_bgr: np.ndarray) -> Dict[str, DetectionResult]:
        """Score every zone in frame_bgr and detect active hand/motion occlusion."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame cannot be None or empty.")
        if self._ref_shape is None or self._ref_bgr is None:
            raise RuntimeError("ROIDetector.set_reference() must be called before detect().")

        ref_h, ref_w = self._ref_shape
        if frame_bgr.shape[:2] != (ref_h, ref_w):
            work_bgr = cv2.resize(frame_bgr, (ref_w, ref_h), interpolation=cv2.INTER_LINEAR)
        else:
            work_bgr = frame_bgr

        cur_gray_raw = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)

        # Compensate global frame-wide exposure gain/offset between consecutive frames
        # while keeping 100% raw pixel sensitivity when background lighting is steady.
        prev_gray_aligned: Optional[np.ndarray] = self._prev_gray_raw
        if self._prev_gray_raw is not None and self._bg_mask is not None:
            cur_bg = cur_gray_raw[self._bg_mask].astype(np.float32)
            prev_bg = self._prev_gray_raw[self._bg_mask].astype(np.float32)
            cur_m, cur_s = float(np.mean(cur_bg)), float(np.std(cur_bg))
            prev_m, prev_s = float(np.mean(prev_bg)), float(np.std(prev_bg))
            if abs(cur_m - prev_m) > 4.0 or abs(cur_s - prev_s) > 3.0:
                step_gain = float(np.clip(cur_s / max(prev_s, 10.0), 0.50, 2.00))
                prev_gray_aligned = np.clip(
                    (self._prev_gray_raw.astype(np.float32) - prev_m) * step_gain + cur_m,
                    0.0,
                    255.0,
                ).astype(np.uint8)

        results: Dict[str, DetectionResult] = {}

        if self.ablation_absdiff_only:
            for z in self.zones:
                x0, y0, x1, y1 = self._zone_slices[z.item_id]
                ref_gray_roi = self._ref_zone_cache[z.item_id]["gray"]
                cur_gray_roi = cur_gray_raw[y0:y1, x0:x1]

                abs_diff_map = np.abs(cur_gray_roi.astype(np.float32) - ref_gray_roi.astype(np.float32))
                rh, rw = abs_diff_map.shape[:2]
                ys = self._grid_bounds(rh, 4)
                xs = self._grid_bounds(rw, 4)
                cell_diffs = np.sort(
                    np.asarray(
                        [float(np.mean(abs_diff_map[ry0:ry1, rx0:rx1])) for ry0, ry1 in ys for rx0, rx1 in xs],
                        dtype=np.float32,
                    )
                )
                top_k = max(1, int(round(0.25 * cell_diffs.size)))
                mean_absdiff = float(0.25 * np.mean(cell_diffs) + 0.75 * np.mean(cell_diffs[-top_k:]))
                present_score = float(np.clip(1.0 - (mean_absdiff / 55.0), 0.0, 1.0))

                motion_val = 0.0
                if self._prev_gray_raw is not None:
                    prev_roi = self._prev_gray_raw[y0:y1, x0:x1]
                    motion_val = float(np.mean(np.abs(cur_gray_roi.astype(np.float32) - prev_roi.astype(np.float32))))

                results[z.item_id] = DetectionResult(
                    item_id=z.item_id,
                    present_score=present_score,
                    is_present_raw=bool(present_score >= z.low_thresh),
                    occluded=False,
                    method="absdiff_naive",
                    bbox=z.bbox,
                    details={
                        "ssim": 0.0,
                        "edge": 0.0,
                        "hsv": 0.0,
                        "motion": round(motion_val, 4),
                        "absdiff": round(mean_absdiff, 4),
                    },
                )
            self._prev_gray_raw = cur_gray_raw
            return results

        _, cur_l_norm = self._normalize_luminance(work_bgr, is_reference=False)
        w_ssim, w_edge, w_hsv = self.weights

        for z in self.zones:
            x0, y0, x1, y1 = self._zone_slices[z.item_id]
            cache = self._ref_zone_cache[z.item_id]

            cur_roi_bgr = work_bgr[y0:y1, x0:x1]
            cur_roi_gray = cur_gray_raw[y0:y1, x0:x1]
            cur_roi_l = cur_l_norm[y0:y1, x0:x1]

            ssim_score = self._compute_ssim(cache["l_norm"], cur_roi_l)
            cur_edge = self._compute_edge_field(cur_roi_l)
            edge_score = self._compute_edge_similarity(cache["edge"], cur_edge)

            cur_cell_hists = self._compute_grid_hists(cur_roi_bgr, cur_roi_l)
            hsv_score = self._compute_hsv_grid_similarity(cache["cell_hists"], cur_cell_hists)

            present_score = float(
                np.clip(
                    w_ssim * ssim_score + w_edge * edge_score + w_hsv * hsv_score,
                    0.0,
                    1.0,
                )
            )

            motion_delta = 0.0
            if prev_gray_aligned is not None:
                prev_roi_gray = prev_gray_aligned[y0:y1, x0:x1]
                abs_diff = np.abs(cur_roi_gray.astype(np.float32) - prev_roi_gray.astype(np.float32))
                full_mean = float(np.mean(abs_diff))
                flat_diff = abs_diff.ravel()
                top_k = max(1, int(round(0.35 * flat_diff.size)))
                top_mean = float(np.mean(np.partition(flat_diff, flat_diff.size - top_k)[-top_k:]))
                motion_delta = max(full_mean, 0.72 * top_mean)

            is_occluded = bool(motion_delta > self.motion_thresh)

            results[z.item_id] = DetectionResult(
                item_id=z.item_id,
                present_score=present_score,
                is_present_raw=bool(present_score >= z.low_thresh),
                occluded=is_occluded,
                method="roi_multicue",
                bbox=z.bbox,
                details={
                    "ssim": round(ssim_score, 4),
                    "edge": round(edge_score, 4),
                    "hsv": round(hsv_score, 4),
                    "motion": round(motion_delta, 4),
                },
            )

        self._prev_gray_raw = cur_gray_raw
        return results
