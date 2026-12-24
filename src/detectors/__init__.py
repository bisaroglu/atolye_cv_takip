"""Detector package exports and factory constructor."""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

from src.detectors.base import BaseDetector
from src.detectors.hybrid_detector import HybridDetector
from src.detectors.roi_detector import ROIDetector
from src.detectors.yolo_detector import YOLODetector
from src.models import ZoneSpec
from src.paths import resolve_path

logger = logging.getLogger(__name__)

__all__ = [
    "BaseDetector",
    "ROIDetector",
    "YOLODetector",
    "HybridDetector",
    "create_detector",
]


def create_detector(
    mode: str,
    zones: List[ZoneSpec],
    ref_bgr: Optional[np.ndarray] = None,
    yolo_weights: Optional[str] = None,
) -> BaseDetector:
    """Instantiate a detector by mode name ('roi', 'yolo', 'yolo_free', 'hybrid', 'absdiff')."""
    norm_mode = (mode or "roi").strip().lower()
    weights = str(resolve_path(yolo_weights or "models/mta_best.pt"))

    if norm_mode == "roi":
        return ROIDetector(zones=zones, ref_bgr=ref_bgr, ablation_absdiff_only=False)

    if norm_mode == "absdiff":
        return ROIDetector(zones=zones, ref_bgr=ref_bgr, ablation_absdiff_only=True)

    if norm_mode == "yolo":
        det = YOLODetector(weights_path=weights, zones=zones, free_placement=False)
        if ref_bgr is not None:
            det.set_reference(ref_bgr, zones)
        return det

    if norm_mode == "yolo_free":
        det = YOLODetector(weights_path=weights, zones=zones, free_placement=True)
        if ref_bgr is not None:
            det.set_reference(ref_bgr, zones)
        return det

    if norm_mode == "hybrid":
        roi_det = ROIDetector(zones=zones, ref_bgr=ref_bgr, ablation_absdiff_only=False)
        yolo_det: Optional[YOLODetector] = None
        try:
            yolo_det = YOLODetector(weights_path=weights, zones=zones, free_placement=False)
        except (FileNotFoundError, ImportError) as exc:
            logger.warning("Hibrit mod yalnızca ROI ile çalışıyor, YOLO yüklenemedi: %s", exc)
        return HybridDetector(roi_detector=roi_det, yolo_detector=yolo_det, roi_weight=0.6)

    raise ValueError(
        f"Unsupported detector mode: {mode!r}. Expected one of: 'roi', 'yolo', 'yolo_free', 'hybrid', 'absdiff'."
    )
