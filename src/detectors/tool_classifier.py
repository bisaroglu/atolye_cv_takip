"""Second recognition stage: a close-up of one found object -> which tool it is, or none of them.

Telling 46 tools apart needs detail that is lost when the whole frame is shrunk for the detector.
The detector therefore only finds *something held or lying there*, and this model looks at that part
of the full-size frame.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.detectors.onnx_models import OnnxClassifier, choose_weights

CROP_SIZE = 224
CROP_MARGIN = 1.04  # side of the square crop relative to the longer side of the box
NONE_CLASS = "none"  # hands, faces, furniture: anything that is not a known tool

# A box is no candidate at all, whatever its best tool scores, when the classifier says "none" with at
# least NONE_VETO_THRESH, or when its best tool is not at least MIN_MARGIN_OVER_NONE ahead of "none".
# The margin is negative on purpose: a doubtful box may still make the app ask, never log. On the replayed
# showings a margin of 0 threw away the hints that led to a question and one tool was logged wrongly.
NONE_VETO_THRESH = 0.5
MIN_MARGIN_OVER_NONE = -0.2


def crop_square(image: np.ndarray, center: Tuple[float, float], side: float, size: int = CROP_SIZE) -> np.ndarray:
    """Square cut-out scaled to `size`; parts outside the image are grey."""
    scale = size / max(1.0, side)
    x0, y0 = center[0] - side / 2, center[1] - side / 2
    # Work on the needed part only: blurring a whole camera frame would cost more than the model
    h, w = image.shape[:2]
    left, top = max(0, int(x0) - 8), max(0, int(y0) - 8)
    part = image[top : min(h, int(y0 + side) + 9), left : min(w, int(x0 + side) + 9)]
    if part.size == 0:
        return np.full((size, size, 3), 114, np.uint8)
    if scale < 0.6:  # shrinking without a blur would alias
        part = cv2.GaussianBlur(part, (0, 0), 0.35 / scale)
    matrix = np.float32([[scale, 0, (left - x0) * scale], [0, scale, (top - y0) * scale]])
    return cv2.warpAffine(part, matrix, (size, size), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))


def split_columns(class_names: Sequence[str]) -> Tuple[List[int], Optional[int]]:
    """Columns of the tools and the column of NONE_CLASS (None if the model has no such class).

    Looked up by name, because the order of the classes depends on how the model was trained.
    """
    none = class_names.index(NONE_CLASS) if NONE_CLASS in class_names else None
    return [i for i in range(len(class_names)) if i != none], none


class ToolClassifier:
    def __init__(self, weights_path: Path, runtime: str = "torch") -> None:
        self.weights_path = choose_weights(weights_path, runtime)
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Alet sınıflandırma modeli bulunamadı: '{weights_path}'.")
        self._onnx: Optional[OnnxClassifier] = None
        self._model: Any = None
        if self.weights_path.suffix == ".onnx":
            self._onnx = OnnxClassifier(self.weights_path)
            names = self._onnx.names
        else:
            from ultralytics import YOLO

            self._model = YOLO(str(self.weights_path))
            names = self._model.names
        self.class_names: List[str] = [names[i] for i in range(len(names))]
        self.tool_columns, self.none_column = split_columns(self.class_names)

    def classify(self, frame_bgr: np.ndarray, boxes: Sequence[Tuple[float, float, float, float]]) -> np.ndarray:
        """Probabilities per (x, y, w, h) box, one column per entry of `class_names`."""
        if not boxes:
            return np.zeros((0, len(self.class_names)), np.float32)
        crops = [crop_square(frame_bgr, (x + w / 2, y + h / 2), CROP_MARGIN * max(w, h)) for x, y, w, h in boxes]
        if self._onnx is not None:
            return self._onnx.probabilities(crops)
        results = self._model.predict(crops, imgsz=CROP_SIZE, verbose=False)
        return np.stack([r.probs.data.cpu().numpy() for r in results])
