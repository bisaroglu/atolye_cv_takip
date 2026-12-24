"""Abstract base interface for all workshop zone presence detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List

import numpy as np

from src.models import DetectionResult, ZoneSpec


class BaseDetector(ABC):
    """Common contract implemented by ROI, YOLO, and Hybrid detectors."""

    @abstractmethod
    def set_reference(self, ref_bgr: np.ndarray, zones: List[ZoneSpec]) -> None:
        """Configure reference board image and active tool zones."""

    @abstractmethod
    def detect(self, frame_bgr: np.ndarray) -> Dict[str, DetectionResult]:
        """Evaluate every configured zone on the given BGR frame."""
