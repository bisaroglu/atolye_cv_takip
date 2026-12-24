"""Planar homography board alignment using ArUco DICT_4X4_50 markers with ORB+RANSAC fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


CORNER_IDS: Tuple[int, int, int, int] = (0, 1, 2, 3)


def _load_turkish_font(size: int, bold: bool = False) -> Union[ImageFont.FreeTypeFont, ImageFont.ImageFont]:
    """Load a crisp Windows TrueType font supporting Turkish glyphs, with safe fallback."""
    candidates = (
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\calibri.ttf",
        ]
    )
    for font_path in candidates:
        if Path(font_path).is_file():
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _quad_area_and_convex(pts: np.ndarray) -> Tuple[float, bool]:
    """Check if 4 ordered 2D points form a properly oriented convex quad and return area."""
    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        return 0.0, False
    crosses: List[float] = []
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        p2 = pts[(i + 2) % 4]
        e1 = p1 - p0
        e2 = p2 - p1
        cross = float(e1[0] * e2[1] - e1[1] * e2[0])
        crosses.append(cross)
    # In image coords (x right, y down), TL->TR->BR->BL has positive z-cross products
    convex_same_sign = all(c > 1e-3 for c in crosses)
    # Shoelace area
    x = pts[:, 0]
    y = pts[:, 1]
    area = 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return area, convex_same_sign


class BoardAligner:
    """Aligns incoming camera frames back to reference board geometry via ArUco or ORB."""

    def __init__(self, use_aruco: bool = True, use_orb_fallback: bool = True) -> None:
        self.use_aruco = bool(use_aruco)
        self.use_orb_fallback = bool(use_orb_fallback)

        self._aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self._aruco_params = cv2.aruco.DetectorParameters()
        self._aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._aruco_detector: Optional[cv2.aruco.ArucoDetector] = (
            cv2.aruco.ArucoDetector(self._aruco_dict, self._aruco_params)
            if hasattr(cv2.aruco, "ArucoDetector")
            else None
        )

        self._orb = cv2.ORB_create(nfeatures=1500, scaleFactor=1.2, nlevels=8)
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        self._ref_shape: Optional[Tuple[int, int]] = None  # (h, w)
        self._ref_markers: Dict[int, np.ndarray] = {}  # marker_id -> (4, 2) float32 corners
        self._ref_kp: List[cv2.KeyPoint] = []
        self._ref_des: Optional[np.ndarray] = None

    def _to_norm_gray(self, bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        return self._clahe.apply(gray)

    def _detect_aruco_markers(self, bgr: np.ndarray) -> Dict[int, np.ndarray]:
        """Return map of marker_id -> (4, 2) float32 corner coordinates."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        if self._aruco_detector is not None:
            corners, ids, _ = self._aruco_detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self._aruco_dict, parameters=self._aruco_params)

        found: Dict[int, np.ndarray] = {}
        perimeters: Dict[int, float] = {}
        if ids is None or len(ids) == 0:
            return found

        for marker_corners, raw_id in zip(corners, ids.flatten()):
            mid = int(raw_id)
            pts = np.asarray(marker_corners, dtype=np.float32).reshape(4, 2)
            perim = float(cv2.arcLength(pts.reshape(-1, 1, 2), closed=True))
            if perim < 24.0:
                continue
            # Keep largest marker if a spurious duplicate ID ever appears
            if mid not in found or perim > perimeters[mid]:
                found[mid] = pts
                perimeters[mid] = perim
        return found

    def set_reference(self, ref_bgr: np.ndarray) -> dict:
        """Analyze reference image for ArUco markers and ORB features."""
        if ref_bgr is None or ref_bgr.size == 0:
            raise ValueError("Reference frame cannot be None or empty.")

        h, w = ref_bgr.shape[:2]
        self._ref_shape = (h, w)

        if self.use_aruco:
            self._ref_markers = self._detect_aruco_markers(ref_bgr)
        else:
            self._ref_markers = {}

        if self.use_orb_fallback:
            norm_gray = self._to_norm_gray(ref_bgr)
            kp, des = self._orb.detectAndCompute(norm_gray, None)
            self._ref_kp = list(kp) if kp is not None else []
            self._ref_des = des
        else:
            self._ref_kp = []
            self._ref_des = None

        corner_ids_found = sorted(mid for mid in self._ref_markers if mid in CORNER_IDS)
        return {
            "shape": (h, w),
            "aruco_ids": sorted(self._ref_markers.keys()),
            "corner_aruco_ids": corner_ids_found,
            "aruco_count": len(self._ref_markers),
            "orb_keypoints": len(self._ref_kp),
        }

    def _is_valid_homography(
        self,
        H: Optional[np.ndarray],
        src_shape: Tuple[int, int],
        dst_shape: Tuple[int, int],
    ) -> Tuple[bool, float]:
        """Validate homography against degenerate scale, shear, reflection, or extreme perspective."""
        if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
            return False, float("inf")
        if abs(float(H[2, 2])) < 1e-8:
            return False, float("inf")

        Hn = H / float(H[2, 2])
        A = Hn[:2, :2]
        det = float(np.linalg.det(A))
        # Reject orientation flip or extreme scale (<0.45x or >2.25x linear scale)
        if det < 0.20 or det > 5.20:
            return False, float("inf")

        # Check singular value ratio (anisotropic stretch / shear)
        singular_vals = np.linalg.svd(A, compute_uv=False)
        if singular_vals[1] < 1e-6 or (singular_vals[0] / singular_vals[1]) > 3.5:
            return False, float("inf")

        src_h, src_w = src_shape
        dst_h, dst_w = dst_shape

        # Reject wild projective foreshortening
        if abs(float(Hn[2, 0])) * src_w > 0.45 or abs(float(Hn[2, 1])) * src_h > 0.45:
            return False, float("inf")

        src_corners = np.array(
            [[0.0, 0.0], [float(src_w), 0.0], [float(src_w), float(src_h)], [0.0, float(src_h)]],
            dtype=np.float32,
        )
        warped_corners = cv2.perspectiveTransform(src_corners.reshape(-1, 1, 2), Hn).reshape(4, 2)
        area, is_convex = _quad_area_and_convex(warped_corners)
        if not is_convex:
            return False, float("inf")

        dst_area = float(dst_w * dst_h)
        if area < 0.20 * dst_area or area > 4.80 * dst_area:
            return False, float("inf")

        dst_corners = np.array(
            [[0.0, 0.0], [float(dst_w), 0.0], [float(dst_w), float(dst_h)], [0.0, float(dst_h)]],
            dtype=np.float32,
        )
        max_shift = float(np.max(np.linalg.norm(warped_corners - dst_corners, axis=1)))
        return True, max_shift

    def _warp_with_homography(
        self,
        frame_bgr: np.ndarray,
        H: np.ndarray,
        max_shift: float,
    ) -> np.ndarray:
        assert self._ref_shape is not None
        ref_h, ref_w = self._ref_shape
        if frame_bgr.shape[:2] == (ref_h, ref_w) and max_shift < 0.12:
            # Avoid unnecessary bilinear resampling blur when camera is completely stationary
            return frame_bgr.copy()
        return cv2.warpPerspective(
            frame_bgr,
            H,
            (ref_w, ref_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def _try_aruco_align(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        if not self.use_aruco or not self._ref_markers or self._ref_shape is None:
            return None

        cur_markers = self._detect_aruco_markers(frame_bgr)
        if not cur_markers:
            return None

        # Prefer primary board corner IDs (0, 1, 2, 3), supplemented by any other shared markers
        shared_ids = [mid for mid in CORNER_IDS if mid in self._ref_markers and mid in cur_markers]
        for mid in sorted(cur_markers.keys()):
            if mid not in shared_ids and mid in self._ref_markers:
                shared_ids.append(mid)

        if len(shared_ids) < 2:
            return None

        src_pts = np.vstack([cur_markers[mid] for mid in shared_ids]).astype(np.float32)
        dst_pts = np.vstack([self._ref_markers[mid] for mid in shared_ids]).astype(np.float32)

        H: Optional[np.ndarray] = None
        if len(shared_ids) >= 3:
            H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)
        else:
            # 2 visible markers (8 corners): similarity transform (translation + rotation + uniform scale)
            # Only accept if the 2 markers are separated sufficiently across the board
            c0 = np.mean(dst_pts[:4], axis=0)
            c1 = np.mean(dst_pts[4:8], axis=0)
            diag = float(np.hypot(self._ref_shape[1], self._ref_shape[0]))
            if float(np.linalg.norm(c1 - c0)) >= 0.25 * diag:
                M_aff, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=3.0)
                if M_aff is not None and M_aff.shape == (2, 3):
                    H = np.vstack([M_aff, [0.0, 0.0, 1.0]])

        ok, max_shift = self._is_valid_homography(H, frame_bgr.shape[:2], self._ref_shape)
        if not ok or H is None:
            return None
        return self._warp_with_homography(frame_bgr, H, max_shift)

    def _try_orb_align(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        if (
            not self.use_orb_fallback
            or self._ref_des is None
            or len(self._ref_kp) < 12
            or self._ref_shape is None
        ):
            return None

        norm_gray = self._to_norm_gray(frame_bgr)
        kp, des = self._orb.detectAndCompute(norm_gray, None)
        if des is None or kp is None or len(kp) < 12:
            return None

        raw_matches = self._bf.knnMatch(des, self._ref_des, k=2)
        good_matches = []
        for pair in raw_matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        if len(good_matches) < 12:
            return None

        src_pts = np.float32([kp[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([self._ref_kp[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
        if H is None or mask is None:
            return None

        inliers = int(np.sum(mask))
        if inliers < 10 or (inliers / len(good_matches)) < 0.22:
            return None

        ok, max_shift = self._is_valid_homography(H, frame_bgr.shape[:2], self._ref_shape)
        if not ok:
            return None
        return self._warp_with_homography(frame_bgr, H, max_shift)

    def align(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, bool, str]:
        """Align frame to reference coordinates.

        Returns:
            Tuple of (aligned_bgr, was_aligned, method_name) where method_name is
            'aruco', 'orb', or 'none'.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame cannot be None or empty.")

        if self._ref_shape is None:
            return frame_bgr.copy(), False, "none"

        aruco_warped = self._try_aruco_align(frame_bgr)
        if aruco_warped is not None:
            return aruco_warped, True, "aruco"

        orb_warped = self._try_orb_align(frame_bgr)
        if orb_warped is not None:
            return orb_warped, True, "orb"

        ref_h, ref_w = self._ref_shape
        if frame_bgr.shape[:2] != (ref_h, ref_w):
            resized = cv2.resize(frame_bgr, (ref_w, ref_h), interpolation=cv2.INTER_LINEAR)
            return resized, False, "none"
        return frame_bgr.copy(), False, "none"


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    color: Tuple[int, int, int] = (140, 148, 160),
    dash: int = 12,
    gap: int = 8,
    width: int = 2,
) -> None:
    x0, y0, x1, y1 = box
    step = dash + gap
    for x in range(x0, x1, step):
        draw.line([(x, y0), (min(x + dash, x1), y0)], fill=color, width=width)
        draw.line([(x, y1), (min(x + dash, x1), y1)], fill=color, width=width)
    for y in range(y0, y1, step):
        draw.line([(x0, y), (x0, min(y + dash, y1))], fill=color, width=width)
        draw.line([(x1, y), (x1, min(y + dash, y1))], fill=color, width=width)


def generate_aruco_sheet(output_path: Union[str, Path], marker_px: int = 260) -> Path:
    """Generate a printable PNG sheet containing ArUco DICT_4X4_50 markers ID 0..3 with cut guides."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    marker_px = max(80, int(marker_px))

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    title_text = "ATÖLYE CV TAKİP — ArUco Pano Hizalama İşaretleyicileri (DICT_4X4_50)"
    sub_text = "Kesikli çizgilerden keserek alet panosunun 4 köşesine beyaz çerçeve boşluğunu koruyarak yapıştırınız."
    footer_text = "Not: İşaretleyicileri döndürmeden düz (yukarı yönü koruyarak) yerleştiriniz. ID sırası: 0=TL, 1=TR, 2=BR, 3=BL."

    title_font = _load_turkish_font(size=26, bold=True)
    sub_font = _load_turkish_font(size=16, bold=False)
    label_font = _load_turkish_font(size=19, bold=True)
    hint_font = _load_turkish_font(size=14, bold=False)

    # Measure text widths on a scratch draw context so canvas always fits every text line + card cleanly
    probe_draw = ImageDraw.Draw(Image.new("RGB", (16, 16)))

    def _text_w(txt: str, fnt: Union[ImageFont.FreeTypeFont, ImageFont.ImageFont]) -> int:
        bbox = probe_draw.textbbox((0, 0), txt, font=fnt)
        return int(bbox[2] - bbox[0])

    sample_card_hint = "Bottom-Right (BR)  |  Kesim Kılavuzu (Cut Guide)"
    min_card_text_w = max(_text_w("ID 3 — Sol Alt", label_font), _text_w(sample_card_hint, hint_font)) + 48

    quiet_pad = max(28, int(round(marker_px * 0.14)))
    card_w = max(marker_px + quiet_pad * 2 + 60, min_card_text_w)
    card_h = marker_px + quiet_pad * 2 + 115

    margin_x = 64
    header_h = 146
    footer_h = 78
    gap_x = 56
    gap_y = 48

    max_header_w = max(
        _text_w(title_text, title_font),
        _text_w(sub_text, sub_font),
        _text_w(footer_text, hint_font),
    )
    grid_w = card_w * 2 + gap_x
    content_w = max(grid_w, max_header_w + 16)
    canvas_w = margin_x * 2 + content_w
    canvas_h = header_h + card_h * 2 + gap_y + footer_h

    sheet = Image.new("RGB", (canvas_w, canvas_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(sheet)

    draw.text((margin_x, 34), title_text, fill=(15, 23, 42), font=title_font)
    draw.text((margin_x, 78), sub_text, fill=(71, 85, 105), font=sub_font)
    draw.line([(margin_x, 118), (canvas_w - margin_x, 118)], fill=(203, 213, 225), width=2)

    specs = [
        (0, 0, 0, "ID 0 — Sol Üst", "Top-Left (TL)"),
        (1, 1, 0, "ID 1 — Sağ Üst", "Top-Right (TR)"),
        (3, 0, 1, "ID 3 — Sol Alt", "Bottom-Left (BL)"),
        (2, 1, 1, "ID 2 — Sağ Alt", "Bottom-Right (BR)"),
    ]

    grid_x0 = (canvas_w - grid_w) // 2
    for marker_id, col, row, tr_label, en_label in specs:
        cx0 = grid_x0 + col * (card_w + gap_x)
        cy0 = header_h + row * (card_h + gap_y)
        cx1 = cx0 + card_w
        cy1 = cy0 + card_h

        _draw_dashed_rect(draw, (cx0, cy0, cx1, cy1), color=(148, 163, 184), dash=12, gap=8, width=2)

        if hasattr(cv2.aruco, "generateImageMarker"):
            marker_gray = cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_px)
        else:
            marker_gray = np.zeros((marker_px, marker_px), dtype=np.uint8)
            cv2.aruco.drawMarker(aruco_dict, marker_id, marker_px, marker_gray, 1)

        marker_pil = Image.fromarray(marker_gray).convert("RGB")
        mx = cx0 + (card_w - marker_px) // 2
        my = cy0 + quiet_pad + 12
        sheet.paste(marker_pil, (mx, my))

        text_y = my + marker_px + quiet_pad // 2 + 6
        draw.text((cx0 + 24, text_y), tr_label, fill=(15, 23, 42), font=label_font)
        draw.text((cx0 + 24, text_y + 28), f"{en_label}  |  Kesim Kılavuzu (Cut Guide)", fill=(100, 116, 139), font=hint_font)

    footer_y = canvas_h - footer_h + 22
    draw.text((margin_x, footer_y), footer_text, fill=(100, 116, 139), font=hint_font)

    sheet.save(out_path, format="PNG")
    return out_path
