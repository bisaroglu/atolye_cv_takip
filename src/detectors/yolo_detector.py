"""YOLO tool recognition, for the whole frame (`scan`) or mapped onto calibrated zones (`detect`).

The shipped models work in two stages: models/mta_best.pt finds tools of any kind and
models/mta_classifier.pt names them. A single YOLO model that knows several classes also works.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# CRITICAL: redirect Ultralytics config/cache inside workspace BEFORE importing ultralytics
os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parents[2] / ".ultralytics"),
)

import numpy as np

from src.detectors.base import BaseDetector
from src.detectors.onnx_models import NMS_IOU, OnnxFinder, choose_weights
from src.detectors.reuse import AnswerMemory
from src.detectors.tool_classifier import MIN_MARGIN_OVER_NONE, NONE_VETO_THRESH, ToolClassifier
from src.models import DetectionResult, ZoneSpec
from src.paths import resolve_path
from src.tool_catalog import display_name

CLASSIFIER_FILE = "mta_classifier.pt"  # next to the detector weights
# How sure the first stage has to be that there is a tool at all. Low on purpose: the classifier
# throws out what is not a tool, but it can never bring back a tool that was not found.
FINDER_CONF = 0.1
MAX_TOOLS = 12  # boxes per frame that get classified
# Longer side of the picture the first stage looks at. It was trained with 512, which is enough for one
# tool in the hand. With several in view each one is smaller, and 640 finds more of them.
FINDER_SIZE = 640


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


def _without_repeats(boxes: Sequence[Tuple[float, float, float, float]], names: Sequence[int], scores: Sequence[float]) -> List[int]:
    """Indices to keep when several boxes, one inside the other, show the same tool."""
    kept: List[int] = []
    for i in sorted(range(len(boxes)), key=lambda k: -scores[k]):
        repeated = any(
            names[i] == names[j]
            and max(_compute_iou_and_containment(boxes[i], boxes[j])[1], _compute_iou_and_containment(boxes[j], boxes[i])[1]) >= 0.7
            for j in kept
        )
        if not repeated:
            kept.append(i)
    return kept


def tool_scores(
    probs: np.ndarray,
    tool_columns: Sequence[int],
    none_column: Optional[int],
    none_veto_thresh: float = NONE_VETO_THRESH,
    min_margin_over_none: float = MIN_MARGIN_OVER_NONE,
) -> Tuple[np.ndarray, np.ndarray]:
    """(tool probabilities per box, whether the box passes the "none" veto)."""
    scores = probs[:, list(tool_columns)]
    if none_column is None or not len(probs):
        return scores, np.ones(len(probs), bool)
    p_none = probs[:, none_column]
    return scores, (p_none < none_veto_thresh) & (scores.max(1) - p_none >= min_margin_over_none)


class YOLODetector(BaseDetector):
    """Zone-aware or free-placement YOLO detector for TÜBİTAK MTA tools."""

    def __init__(
        self,
        weights_path: str = "models/mta_best.pt",
        zones: Optional[List[ZoneSpec]] = None,
        conf_thresh: float = 0.35,
        iou_match_thresh: float = 0.25,
        free_placement: bool = False,
        none_veto_thresh: float = NONE_VETO_THRESH,
        min_margin_over_none: float = MIN_MARGIN_OVER_NONE,
        runtime: str = "auto",
    ) -> None:
        self.runtime = runtime  # "auto" uses ONNX Runtime when it is installed and the models were exported
        self.none_veto_thresh = float(none_veto_thresh)
        self.min_margin_over_none = float(min_margin_over_none)
        self.weights_path = resolve_path(weights_path)
        self.zones: List[ZoneSpec] = list(zones) if zones is not None else []
        self.conf_thresh: float = float(conf_thresh)
        self.iou_match_thresh: float = float(iou_match_thresh)
        self.free_placement: bool = bool(free_placement)
        self.last_raw_detections: List[Dict[str, Any]] = []
        self.last_boxes: List[Tuple[Tuple[int, int, int, int], float]] = []  # all found places, also vetoed ones
        self._model: Any = None
        self._class_names: Dict[int, str] = {}
        self._classifier: Optional[ToolClassifier] = None
        self._memory = AnswerMemory()
        self._scan_lock = threading.Lock()  # a photo may be analysed while the camera thread is ending
        # Duration of the last scan in ms, close-ups that went through the classifier and those that did not have to
        self.last_timing: Dict[str, float] = {}

        self._load_model()

    def _load_model(self) -> None:
        weights = choose_weights(self.weights_path, self.runtime)
        if not weights.is_file():
            raise FileNotFoundError(
                f"YOLO ağırlık dosyası bulunamadı: '{self.weights_path}'. "
                "Lütfen eğitilmiş 'mta_best.pt' modelini 'models/' klasörüne yerleştirin "
                "veya detector_mode olarak 'roi' kullanın."
            )
        Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
        if weights.suffix == ".onnx":
            self._model = OnnxFinder(weights)
        else:
            from ultralytics import YOLO

            self._model = YOLO(str(weights))
        names = getattr(self._model, "names", {})
        if isinstance(names, dict):
            self._class_names = {int(k): str(v) for k, v in names.items()}
        elif isinstance(names, (list, tuple)):
            self._class_names = {idx: str(v) for idx, v in enumerate(names)}
        if len(self._class_names) == 1:
            self._classifier = ToolClassifier(self.weights_path.with_name(CLASSIFIER_FILE), self.runtime)
            known = [self._classifier.class_names[i] for i in self._classifier.tool_columns]
            self._class_names = dict(enumerate(known))
            if isinstance(self._model, OnnxFinder):
                self._model.image_size = FINDER_SIZE

    def set_reference(self, ref_bgr: np.ndarray, zones: List[ZoneSpec]) -> None:
        """Update active zones (YOLO does not require a pixel reference template)."""
        self.zones = list(zones)

    @property
    def active_runtime(self) -> str:
        return "ONNX Runtime" if isinstance(self._model, OnnxFinder) else "PyTorch"

    def _find(self, frame_bgr: np.ndarray, conf: float, max_det: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """First stage: (corners x1 y1 x2 y2, confidence, class id) per box."""
        if isinstance(self._model, OnnxFinder):
            return self._model.find(frame_bgr, conf, max_det)
        size = {"imgsz": FINDER_SIZE} if self._classifier else {}  # other models keep the size they were trained with
        preds = self._model.predict(frame_bgr, conf=conf, iou=NMS_IOU, max_det=max_det, verbose=False, **size)
        boxes = getattr(preds[0], "boxes", None) if preds else None
        if boxes is None or len(boxes) == 0:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
        return boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()

    def scan(
        self,
        frame_bgr: np.ndarray,
        conf: Optional[float] = None,
        alternatives: bool = False,
        background: Optional[Sequence[Sequence[float]]] = None,
        t: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Every tool visible anywhere in the frame, most certain first.

        Each entry has bbox (x, y, w, h), class_id, class_name, display_name and conf. With
        `alternatives`, a box that could be more than one tool is listed once for each of them.

        For video, pass the boxes that are known to rest in the `background` (an empty list if none) and
        the time `t` in seconds. Places that still look the same then keep their name for a while, and the
        classifier only works on what is new or has changed.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame cannot be None or empty.")
        if self._model is None:
            self._load_model()
        min_conf = self.conf_thresh if conf is None else conf

        with self._scan_lock:
            began = time.perf_counter()
            corners, sure, classes = self._find(
                frame_bgr, FINDER_CONF if self._classifier else min_conf, MAX_TOOLS if self._classifier else 100
            )
            middle = time.perf_counter()
            rects = [(float(x1), float(y1), float(x2 - x1), float(y2 - y1)) for x1, y1, x2, y2 in corners]
            boxes = [(tuple(int(round(v)) for v in rect), float(p)) for rect, p in zip(rects, sure)]
            classified = 0
            if self._classifier is None:
                named = list(zip(rects, [[(int(c), float(p))] for c, p in zip(classes, sure)]))
            else:
                probs, classified = self._classify(frame_bgr, rects, background, time.monotonic() if t is None else t)
                named = self._name_boxes(rects, probs, alternatives)
            self.last_boxes = boxes
            self.last_timing = {
                "finder_ms": (middle - began) * 1000,
                "classifier_ms": (time.perf_counter() - middle) * 1000,
                "classified": classified,
                "reused": len(rects) - classified,
            }

        found: List[Dict[str, Any]] = []
        for (x, y, w, h), guesses in named:
            for class_id, score in guesses:
                if score < min_conf:
                    continue
                name = self._class_names.get(class_id, str(class_id))
                found.append(
                    {
                        "bbox": (int(round(x)), int(round(y)), max(1, int(round(w))), max(1, int(round(h)))),
                        "class_id": class_id,
                        "class_name": name,
                        "display_name": display_name(name),
                        "conf": score,
                    }
                )
        found.sort(key=lambda item: item["conf"], reverse=True)
        self.last_raw_detections = found
        return found

    def _classify(
        self, frame_bgr: np.ndarray, rects: List[Tuple[float, float, float, float]],
        background: Optional[Sequence[Sequence[float]]], t: float,
    ) -> Tuple[np.ndarray, int]:
        """(probabilities per box, how many boxes the classifier had to look at)"""
        if background is None:
            return self._classifier.classify(frame_bgr, rects), len(rects)
        answers = self._memory.recall(frame_bgr, rects, background, t)
        todo = [i for i, answer in enumerate(answers) if answer is None]
        fresh = self._classifier.classify(frame_bgr, [rects[i] for i in todo])
        return self._memory.store(rects, answers, fresh, t), len(todo)

    def _name_boxes(
        self, rects: List[Tuple[float, float, float, float]], probs: np.ndarray, alternatives: bool
    ) -> List[Tuple[Tuple[float, float, float, float], List[Tuple[int, float]]]]:
        """Boxes that are tools, each with its best names as (class id, probability)."""
        scores, passed = tool_scores(
            probs, self._classifier.tool_columns, self._classifier.none_column,
            self.none_veto_thresh, self.min_margin_over_none,
        )
        tools = np.flatnonzero(passed)
        rects, scores = [rects[k] for k in tools], scores[tools]
        if not rects:
            return []
        unique = _without_repeats(rects, scores.argmax(1), scores.max(1))
        keep = 3 if alternatives else 1
        return [(rects[k], [(int(i), float(scores[k][i])) for i in np.argsort(-scores[k])[:keep]]) for k in unique]

    @property
    def class_names(self) -> List[str]:
        return [self._class_names[i] for i in sorted(self._class_names)]

    def detect(self, frame_bgr: np.ndarray) -> Dict[str, DetectionResult]:
        """Run YOLO inference once on frame_bgr and match predictions (zone IoU or free-placement)."""
        raw_list = self.scan(frame_bgr)
        parsed_preds: List[Tuple[Tuple[float, float, float, float], float, str, int]] = [
            (tuple(float(v) for v in d["bbox"]), d["conf"], d["class_name"], d["class_id"]) for d in raw_list
        ]

        results: Dict[str, DetectionResult] = {}

        # Free-placement with no calibrated zones: return live detections keyed by class_name
        if self.free_placement and not self.zones:
            best_by_cls: Dict[str, Tuple[Tuple[float, float, float, float], float, int]] = {}
            counts: Dict[str, int] = {}
            for p_box, p_conf, p_cls, _ in parsed_preds:
                key = p_cls.strip().lower()
                counts[key] = counts.get(key, 0) + 1
                if key not in best_by_cls or p_conf > best_by_cls[key][1]:
                    best_by_cls[key] = (p_box, p_conf, counts[key])
            for key, (p_box, p_conf, _) in best_by_cls.items():
                calibrated_conf = min(1.0, 0.35 + 0.65 * p_conf)
                results[key] = DetectionResult(
                    item_id=key,
                    present_score=float(np.clip(calibrated_conf, 0.0, 1.0)),
                    is_present_raw=True,
                    occluded=False,
                    method="yolo_free",
                    bbox=(int(round(p_box[0])), int(round(p_box[1])), int(round(p_box[2])), int(round(p_box[3]))),
                    details={
                        "yolo_conf": round(p_conf, 4),
                        "matched_count": float(counts[key]),
                        "expected_count": 1.0,
                        "best_iou": 1.0,
                    },
                )
            return results

        for z in self.zones:
            z_box = (float(z.bbox[0]), float(z.bbox[1]), float(z.bbox[2]), float(z.bbox[3]))
            expected = max(1, int(z.expected_count))
            target_cls = z.yolo_class.strip().lower() if z.yolo_class else z.item_id.strip().lower()

            matched: List[Tuple[float, float, Tuple[float, float, float, float]]] = []  # (conf, iou, box)
            for p_box, p_conf, p_cls, _ in parsed_preds:
                p_cls_norm = p_cls.strip().lower()
                if self.free_placement:
                    if p_cls_norm != target_cls:
                        continue
                    iou, _ = _compute_iou_and_containment(p_box, z_box)
                    matched.append((p_conf, iou, p_box))
                else:
                    if z.yolo_class and p_cls_norm != target_cls:
                        continue
                    iou, containment = _compute_iou_and_containment(p_box, z_box)
                    if iou >= self.iou_match_thresh or containment >= 0.55:
                        matched.append((p_conf, iou, p_box))

            matched.sort(key=lambda item: item[0], reverse=True)
            top_matched = matched[:expected]
            matched_count = len(matched)

            if not top_matched:
                present_score = 0.0
                mean_conf = 0.0
                best_iou = 0.0
                out_bbox = z.bbox
            else:
                count_ratio = min(1.0, len(top_matched) / float(expected))
                mean_conf = float(np.mean([m[0] for m in top_matched]))
                best_iou = float(max(m[1] for m in top_matched))
                calibrated_conf = min(1.0, 0.35 + 0.65 * mean_conf)
                present_score = float(np.clip(count_ratio * calibrated_conf, 0.0, 1.0))
                if self.free_placement:
                    bx, by, bw, bh = top_matched[0][2]
                    out_bbox = (int(round(bx)), int(round(by)), int(round(bw)), int(round(bh)))
                else:
                    out_bbox = z.bbox

            results[z.item_id] = DetectionResult(
                item_id=z.item_id,
                present_score=present_score,
                is_present_raw=bool(present_score >= z.low_thresh),
                occluded=False,
                method="yolo_free" if self.free_placement else "yolo",
                bbox=out_bbox,
                details={
                    "yolo_conf": round(mean_conf, 4),
                    "matched_count": float(matched_count),
                    "expected_count": float(expected),
                    "best_iou": round(best_iou, 4),
                },
            )

        return results
