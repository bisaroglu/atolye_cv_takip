"""The two recognition models on ONNX Runtime, on a 4-core CPU almost twice as fast as PyTorch.

Optional: `pip install onnxruntime`, then `python scripts/export_onnx.py` once. The files are made on the
user's computer from the .pt files, so they always belong to the models in use.
"""

from __future__ import annotations

import ast
import importlib.util
import logging
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

RUNTIMES = ("auto", "torch", "onnx")
STRIDE = 32
NMS_IOU = 0.5  # given to both runtimes, because the default of Ultralytics changed between versions


def choose_weights(weights: Path, runtime: str = "auto") -> Path:
    """The .onnx file beside `weights` if it can be used, else `weights` itself.

    With runtime "onnx" a missing file or package is an error, with "auto" PyTorch takes over silently.
    """
    if runtime not in RUNTIMES:
        raise ValueError(f"Bilinmeyen çalışma biçimi: {runtime!r}. Seçenekler: {', '.join(RUNTIMES)}")
    exported = weights.with_suffix(".onnx")
    if runtime == "torch":
        return weights
    if not exported.is_file():
        problem = f"{exported.name} yok. Oluşturmak için: python scripts/export_onnx.py"
    elif weights.is_file() and exported.stat().st_mtime < weights.stat().st_mtime:
        problem = f"{exported.name}, {weights.name} dosyasından eski. Yenilemek için: python scripts/export_onnx.py"
        logger.warning(problem)
    elif importlib.util.find_spec("onnxruntime") is None:
        problem = "onnxruntime kurulu değil. Kurmak için: pip install onnxruntime"
    else:
        return exported
    if runtime == "onnx":
        raise FileNotFoundError(problem)
    return weights


class OnnxModel:
    def __init__(self, path: Path) -> None:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        # Two models take turns: the threads of one must not keep a core busy while the other works.
        # Without this ONNX Runtime was slower than PyTorch.
        options.add_session_config_entry("session.force_spinning_stop", "1")
        # Read here instead of by path: folder names with Turkish letters then work everywhere
        self._session = onnxruntime.InferenceSession(
            path.read_bytes(), options, providers=["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0].name
        about = self._session.get_modelmeta().custom_metadata_map
        self.names: Dict[int, str] = {int(k): str(v) for k, v in ast.literal_eval(about["names"]).items()}
        self.image_size: int = max(ast.literal_eval(about["imgsz"]))

    def _run(self, images_bgr: Sequence[np.ndarray]) -> np.ndarray:
        batch = np.stack(images_bgr)[:, :, :, ::-1].transpose(0, 3, 1, 2)
        return self._session.run(None, {self._input: np.ascontiguousarray(batch, np.float32) / 255.0})[0]


class OnnxFinder(OnnxModel):
    """First stage: a YOLO11 detection model exported with dynamic input size."""

    def find(self, frame: np.ndarray, conf: float, max_det: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(corners x1 y1 x2 y2, confidence, class id) per box, most certain first."""
        image, scale, left, top = letterbox(frame, self.image_size)
        out = self._run([image])[0].T  # one row per candidate: centre, size, score of every class
        classes = out[:, 4:].argmax(1)
        scores = out[np.arange(len(out)), 4 + classes]
        good = scores > conf
        out, scores, classes = out[good], scores[good], classes[good]
        corners = np.concatenate([out[:, :2] - out[:, 2:4] / 2, out[:, :2] + out[:, 2:4] / 2], 1)
        keep = suppress_overlaps(corners, scores, classes)[:max_det]
        corners = (corners[keep] - [left, top, left, top]) / scale
        h, w = frame.shape[:2]
        return corners.clip([0, 0, 0, 0], [w, h, w, h]).astype(np.float32), scores[keep], classes[keep]


class OnnxClassifier(OnnxModel):
    """Second stage: probabilities per close-up."""

    def probabilities(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        return self._run(crops)


def letterbox(frame: np.ndarray, size: int) -> Tuple[np.ndarray, float, int, int]:
    """(image, scale, left, top): the longer side becomes `size`, the shorter is padded to a multiple of STRIDE."""
    h, w = frame.shape[:2]
    scale = min(size / h, size / w)
    nw, nh = round(w * scale), round(h * scale)
    if (nw, nh) != (w, h):
        frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - nw) % STRIDE / 2, (size - nh) % STRIDE / 2
    top, left = round(dh - 0.1), round(dw - 0.1)
    padded = cv2.copyMakeBorder(
        frame, top, round(dh + 0.1), left, round(dw + 0.1), cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return padded, scale, left, top


def suppress_overlaps(corners: np.ndarray, scores: np.ndarray, classes: np.ndarray) -> List[int]:
    """Indices of the boxes to keep, most certain first; boxes of different classes may overlap."""
    kept: List[int] = []
    areas = (corners[:, 2] - corners[:, 0]) * (corners[:, 3] - corners[:, 1])
    order = np.argsort(-scores, kind="stable")
    while len(order):
        best, rest = order[0], order[1:]
        kept.append(int(best))
        near = np.minimum(corners[best, 2:], corners[rest, 2:]) - np.maximum(corners[best, :2], corners[rest, :2])
        shared = near.clip(0).prod(1)
        iou = shared / np.maximum(areas[best] + areas[rest] - shared, 1e-6)
        order = rest[(iou <= NMS_IOU) | (classes[rest] != classes[best])]
    return kept
