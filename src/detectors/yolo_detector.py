"""Ultralytics YOLOv8/YOLO11 object detector mapped onto calibrated workshop zones."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# CRITICAL: redirect Ultralytics config/cache inside workspace BEFORE importing ultralytics
os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parents[2] / ".ultralytics"),
)

import numpy as np

from src.detectors.base import BaseDetector
from src.models import DetectionResult, ZoneSpec


def _compute_iou_and_containment(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> Tuple[float, float]:
    """Compute (IoU, intersection_over_box_a) for two (x, y, w, h) boxes."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ax2, ay2 = ax + max(0.0, aw), ay + max(0.0, ah)
    bx2, by2 = bx + max(0.0, bw), by + max(0.0, bh)

    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0, 0.0

    area_a = max(1e-6, (ax2 - ax) * (ay2 - ay))
    area_b = max(1e-6, (bx2 - bx) * (by2 - by))
    union = max(1e-6, area_a + area_b - inter)
    return float(inter / union), float(inter / area_a)


class YOLODetector(BaseDetector):
    """Zone-aware YOLO detector supporting IoU matching and expected class counts."""

    def __init__(
        self,
        weights_path: str = "models/mta_best.pt",
        zones: Optional[List[ZoneSpec]] = None,
        conf_thresh: float = 0.35,
        iou_match_thresh: float = 0.25,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.zones: List[ZoneSpec] = list(zones) if zones is not None else []
        self.conf_thresh: float = float(conf_thresh)
        self.iou_match_thresh: float = float(iou_match_thresh)
        self._model: Any = None
        self._class_names: Dict[int, str] = {}

        self._load_model()

    def _load_model(self) -> None:
        if not self.weights_path.is_file():
            raise FileNotFoundError(
                f"YOLO ağırlık dosyası bulunamadı: '{self.weights_path}'. "
                "Lütfen eğitilmiş 'mta_best.pt' modelini 'models/' klasörüne yerleştirin "
                "veya detector_mode olarak 'roi' kullanın."
            )
        Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
        from ultralytics import YOLO

        self._model = YOLO(str(self.weights_path))
        names = getattr(self._model, "names", {})
        if isinstance(names, dict):
            self._class_names = {int(k): str(v) for k, v in names.items()}
        elif isinstance(names, (list, tuple)):
            self._class_names = {idx: str(v) for idx, v in enumerate(names)}

    def set_reference(self, ref_bgr: np.ndarray, zones: List[ZoneSpec]) -> None:
        """Update active zones (YOLO does not require a pixel reference template)."""
        self.zones = list(zones)

    def detect(self, frame_bgr: np.ndarray) -> Dict[str, DetectionResult]:
        """Run YOLO inference once on frame_bgr and match predictions to ZoneSpec boxes."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame cannot be None or empty.")
        if self._model is None:
            self._load_model()

        preds_raw = self._model.predict(frame_bgr, conf=self.conf_thresh, verbose=False)
        parsed_preds: List[Tuple[Tuple[float, float, float, float], float, str]] = []

        if preds_raw:
            boxes = getattr(preds_raw[0], "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy_arr = boxes.xyxy.cpu().numpy()
                conf_arr = boxes.conf.cpu().numpy()
                cls_arr = boxes.cls.cpu().numpy().astype(int)
                for xyxy, conf_val, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                    x1, y1, x2, y2 = (float(v) for v in xyxy)
                    cls_name = self._class_names.get(int(cls_id), str(cls_id))
                    parsed_preds.append(((x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1)), float(conf_val), cls_name))

        results: Dict[str, DetectionResult] = {}
        for z in self.zones:
            z_box = (float(z.bbox[0]), float(z.bbox[1]), float(z.bbox[2]), float(z.bbox[3]))
            expected = max(1, int(z.expected_count))
            target_cls = z.yolo_class.strip().lower() if z.yolo_class else None

            matched: List[Tuple[float, float]] = []  # (conf, iou)
            for p_box, p_conf, p_cls in parsed_preds:
                if target_cls and p_cls.strip().lower() != target_cls:
                    continue
                iou, containment = _compute_iou_and_containment(p_box, z_box)
                if iou >= self.iou_match_thresh or containment >= 0.55:
                    matched.append((p_conf, iou))

            matched.sort(key=lambda item: item[0], reverse=True)
            top_matched = matched[:expected]
            matched_count = len(matched)

            if not top_matched:
                present_score = 0.0
                mean_conf = 0.0
                best_iou = 0.0
            else:
                count_ratio = min(1.0, len(top_matched) / float(expected))
                mean_conf = float(np.mean([m[0] for m in top_matched]))
                best_iou = float(max(m[1] for m in top_matched))
                # Calibrate confident matches above high_thresh when full expected count is satisfied
                calibrated_conf = min(1.0, 0.35 + 0.65 * mean_conf)
                present_score = float(np.clip(count_ratio * calibrated_conf, 0.0, 1.0))

            results[z.item_id] = DetectionResult(
                item_id=z.item_id,
                present_score=present_score,
                is_present_raw=bool(present_score >= z.low_thresh),
                occluded=False,
                method="yolo",
                bbox=z.bbox,
                details={
                    "yolo_conf": round(mean_conf, 4),
                    "matched_count": float(matched_count),
                    "expected_count": float(expected),
                    "best_iou": round(best_iou, 4),
                },
            )

        return results
