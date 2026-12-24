"""Weighted fusion of template-based ROIDetector and deep-learning YOLODetector."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from src.detectors.base import BaseDetector
from src.detectors.roi_detector import ROIDetector
from src.detectors.yolo_detector import YOLODetector
from src.models import DetectionResult, ZoneSpec


class HybridDetector(BaseDetector):
    """Combines multi-cue ROI structural similarity with YOLO semantic detection."""

    def __init__(
        self,
        roi_detector: ROIDetector,
        yolo_detector: Optional[YOLODetector] = None,
        roi_weight: float = 0.6,
    ) -> None:
        if roi_detector is None:
            raise ValueError("HybridDetector requires a valid ROIDetector instance.")
        self.roi_detector = roi_detector
        self.yolo_detector = yolo_detector
        self.roi_weight = float(min(1.0, max(0.0, roi_weight)))

    def set_reference(self, ref_bgr: np.ndarray, zones: List[ZoneSpec]) -> None:
        """Forward reference board and zone specs to underlying detectors."""
        self.roi_detector.set_reference(ref_bgr, zones)
        if self.yolo_detector is not None:
            self.yolo_detector.set_reference(ref_bgr, zones)

    def detect(self, frame_bgr: np.ndarray) -> Dict[str, DetectionResult]:
        """Run ROI (and YOLO if available), falling back cleanly to ROI when yolo_detector is None."""
        roi_results = self.roi_detector.detect(frame_bgr)
        if self.yolo_detector is None:
            fallback_results: Dict[str, DetectionResult] = {}
            for item_id, r_det in roi_results.items():
                details = dict(r_det.details)
                details["roi_score"] = round(r_det.present_score, 4)
                fallback_results[item_id] = DetectionResult(
                    item_id=r_det.item_id,
                    present_score=r_det.present_score,
                    is_present_raw=r_det.is_present_raw,
                    occluded=r_det.occluded,
                    method="hybrid_roi_fallback",
                    bbox=r_det.bbox,
                    details=details,
                )
            return fallback_results

        yolo_results = self.yolo_detector.detect(frame_bgr)
        zone_thresh_map = {z.item_id: z.low_thresh for z in self.roi_detector.zones}
        w_roi = self.roi_weight
        w_yolo = 1.0 - w_roi

        fused: Dict[str, DetectionResult] = {}
        for item_id, r_det in roi_results.items():
            y_det = yolo_results.get(item_id)
            if y_det is None:
                fused[item_id] = r_det
                continue

            combined_score = float(
                np.clip(w_roi * r_det.present_score + w_yolo * y_det.present_score, 0.0, 1.0)
            )
            low_thresh = zone_thresh_map.get(item_id, 0.48)
            merged_details = dict(r_det.details)
            merged_details.update(y_det.details)
            merged_details["roi_score"] = round(r_det.present_score, 4)
            merged_details["yolo_score"] = round(y_det.present_score, 4)

            fused[item_id] = DetectionResult(
                item_id=item_id,
                present_score=combined_score,
                is_present_raw=bool(combined_score >= low_thresh),
                occluded=r_det.occluded,
                method="hybrid",
                bbox=r_det.bbox,
                details=merged_details,
            )

        return fused
