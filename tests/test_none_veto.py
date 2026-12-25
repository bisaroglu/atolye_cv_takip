"""The second stage says "none" for hands, faces and furniture; such boxes must never become tools."""

from __future__ import annotations

import unittest
from typing import List

import numpy as np

from src.detectors.tool_classifier import NONE_CLASS, split_columns
from src.detectors.yolo_detector import YOLODetector, tool_scores
from src.tool_catalog import CLASS_NAMES


class _Values:
    def __init__(self, values: List[list]) -> None:
        self._values = np.array(values, np.float32)

    def cpu(self) -> "_Values":
        return self

    def numpy(self) -> np.ndarray:
        return self._values


class _Finder:
    """First stage that always returns the same boxes."""

    def __init__(self, corners: List[list]) -> None:
        self.boxes = type("Boxes", (), {"xyxy": _Values(corners), "conf": _Values([0.9] * len(corners)),
                                        "__len__": lambda _s: len(corners)})()

    def predict(self, *_a: object, **_k: object) -> list:
        return [self]


class _Classifier:
    def __init__(self, names: List[str], probs: List[dict]) -> None:
        self.class_names = names
        self.tool_columns, self.none_column = split_columns(names)
        self._probs = np.array([[p.get(n, 0.0) for n in names] for p in probs], np.float32)

    def classify(self, _frame: np.ndarray, boxes: list) -> np.ndarray:
        return self._probs[: len(boxes)]


def scan(names: List[str], probs: List[dict], alternatives: bool = False, **settings: float) -> list:
    detector = object.__new__(YOLODetector)
    detector.none_veto_thresh, detector.min_margin_over_none = settings.get("veto", 0.5), settings.get("margin", 0.0)
    detector.conf_thresh = 0.2
    detector._model = _Finder([[100 * k, 0, 100 * k + 80, 80] for k in range(len(probs))])
    detector._classifier = _Classifier(names, probs)
    detector._class_names = dict(enumerate(names[i] for i in detector._classifier.tool_columns))
    return detector.scan(np.zeros((100, 900, 3), np.uint8), alternatives=alternatives)


class NoneVetoTests(unittest.TestCase):
    def test_names_stay_right_wherever_none_is_in_the_class_list(self) -> None:
        for names in (["cekic", "makas", NONE_CLASS], [NONE_CLASS, "cekic", "makas"], ["cekic", NONE_CLASS, "makas"]):
            found = scan(names, [{"makas": 0.9, NONE_CLASS: 0.1}, {"cekic": 0.8, "makas": 0.1}])
            self.assertEqual([(d["class_name"], d["bbox"][0]) for d in found], [("makas", 0), ("cekic", 100)], names)
            self.assertNotIn(NONE_CLASS, {d["class_name"] for d in found})

    def test_certain_none_is_never_a_candidate(self) -> None:
        names = ["cekic", "makas", NONE_CLASS]
        hand = {NONE_CLASS: 0.55, "makas": 0.45}
        self.assertEqual(scan(names, [hand], alternatives=True), [])
        self.assertEqual([d["class_name"] for d in scan(names, [hand, {"cekic": 0.9}], alternatives=True)], ["cekic"])

    def test_tool_must_beat_none(self) -> None:
        names = ["cekic", "makas", NONE_CLASS]
        face = {NONE_CLASS: 0.4, "makas": 0.35, "cekic": 0.25}
        self.assertEqual(scan(names, [face], alternatives=True), [])
        close = {NONE_CLASS: 0.35, "makas": 0.4, "cekic": 0.25}
        self.assertEqual(len(scan(names, [close])), 1)
        self.assertEqual(scan(names, [close], margin=0.1), [])

    def test_model_without_a_none_class(self) -> None:
        self.assertEqual(split_columns(["a", "b"]), ([0, 1], None))
        scores, passed = tool_scores(np.array([[0.6, 0.4]], np.float32), [0, 1], None)
        self.assertTrue(passed.all())
        self.assertEqual(scores.shape, (1, 2))
        self.assertEqual(tool_scores(np.zeros((0, 3), np.float32), [0, 1], 2)[1].shape, (0,))

    def test_shipped_classifier_knows_every_tool_and_none(self) -> None:
        try:
            from src.detectors.tool_classifier import ToolClassifier
            from src.paths import resolve_path

            classifier = ToolClassifier(resolve_path("models/mta_classifier.pt"))
        except ImportError:
            self.skipTest("ultralytics kurulu değil")
        self.assertEqual(classifier.class_names[classifier.none_column], NONE_CLASS)
        self.assertEqual({classifier.class_names[i] for i in classifier.tool_columns}, set(CLASS_NAMES))


if __name__ == "__main__":
    unittest.main()
