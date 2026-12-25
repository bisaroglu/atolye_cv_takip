"""Saving classifier work on video, and the optional ONNX Runtime models."""

from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import List

import numpy as np

from src.detectors.onnx_models import choose_weights, letterbox, suppress_overlaps
from src.detectors.reuse import MAX_AGE_BACKGROUND_SEC, MAX_AGE_SEC, AnswerMemory
from src.handheld import HandheldSession
from src.paths import PROJECT_ROOT, read_image

TOOL, SHELF = (40.0, 40.0, 100.0, 80.0), (300.0, 40.0, 100.0, 80.0)


class ReuseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(0)
        self.scene = self.rng.integers(0, 255, (240, 480, 3), np.uint8)
        self.memory, self.asked = AnswerMemory(), []

    def frame(self) -> np.ndarray:
        noise = self.rng.normal(0, 6, self.scene.shape)  # a noisy webcam
        return np.clip(self.scene + noise, 0, 255).astype(np.uint8)

    def look(self, rects: List[tuple], t: float, background: tuple = ()) -> np.ndarray:
        """One frame; the "classifier" answers with the time it was asked."""
        frame = self.frame()
        answers = self.memory.recall(frame, rects, background, t)
        todo = [i for i, a in enumerate(answers) if a is None]
        self.asked.append(todo)
        return self.memory.store(rects, answers, np.array([[t]] * len(todo)).reshape(-1, 1), t)

    def test_resting_things_are_named_once(self) -> None:
        for i in range(10):
            probs = self.look([TOOL, SHELF], i * 0.2, (SHELF,))
        self.assertEqual(sum(1 in todo for todo in self.asked), 1)  # the shelf
        self.assertGreater(sum(0 in todo for todo in self.asked), 2)  # the tool in the hand is looked at again
        self.assertEqual(probs.shape, (2, 1))
        self.assertEqual(probs[1, 0], 0.0)

    def test_answers_stay_with_their_box(self) -> None:
        self.look([TOOL, SHELF], 0.0)
        moved = (150.0, 120.0, 100.0, 80.0)
        probs = self.look([SHELF, moved], 0.2)  # other order, one new box
        self.assertEqual((self.asked[-1], probs[:, 0].tolist()), ([1], [0.0, 0.2]))

    def test_another_thing_in_the_same_place_is_noticed(self) -> None:
        self.look([SHELF], 0.0, (SHELF,))
        self.scene[40:120, 300:400] = 128
        self.look([SHELF], 0.2, (SHELF,))
        self.assertEqual(self.asked[-1], [0])

    def test_answers_expire(self) -> None:
        self.look([TOOL], 0.0)
        self.look([TOOL], MAX_AGE_SEC + 0.1)
        self.assertEqual(self.asked[-1], [0])
        self.look([SHELF], 10.0, (SHELF,))
        self.look([SHELF], 10.0 + MAX_AGE_BACKGROUND_SEC + 0.1, (SHELF,))
        self.assertEqual(self.asked[-1], [0])

    def test_background_is_refreshed_little_by_little(self) -> None:
        shelves = [(float(x), 20.0, 60.0, 60.0) for x in range(0, 480, 80)]
        self.look(shelves, 0.0, shelves)
        self.look(shelves, 9.0, shelves)
        self.assertEqual(len(self.asked[-1]), 1)

    def test_session_tells_what_rests(self) -> None:
        session, now = HandheldSession(), datetime.now()
        self.assertEqual(session.background_boxes, [])
        session.update([{"class_name": "makas", "conf": 0.9, "bbox": (1, 2, 30, 40)}], 0.0, now)
        self.assertEqual(session.background_boxes, [(1, 2, 30, 40)])


class RuntimeTests(unittest.TestCase):
    def test_choice_of_the_model_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "m.pt"
            weights.write_bytes(b"")
            self.assertEqual(choose_weights(weights, "auto"), weights)
            with self.assertRaisesRegex(FileNotFoundError, "export_onnx"):
                choose_weights(weights, "onnx")
            copy = Path(tmp) / "m.onnx"
            copy.write_bytes(b"")
            os.utime(copy, (1, 1))  # exported before the last training
            with self.assertLogs("src.detectors.onnx_models", "WARNING"):
                self.assertEqual(choose_weights(weights, "auto"), weights)
            self.assertEqual(choose_weights(weights, "torch"), weights)
            with self.assertRaises(ValueError):
                choose_weights(weights, "gpu")

    def test_letterbox_maps_back(self) -> None:
        for h, w in ((720, 1280), (1280, 960), (480, 640), (300, 300)):
            image, scale, left, top = letterbox(np.zeros((h, w, 3), np.uint8), 512)
            self.assertEqual((image.shape[0] % 32, image.shape[1] % 32, max(image.shape)), (0, 0, 512))
            self.assertLessEqual(top + round(h * scale), image.shape[0])
            self.assertLessEqual(left + round(w * scale), image.shape[1])

    def test_overlapping_boxes_of_one_class_are_merged(self) -> None:
        corners = np.float32([[0, 0, 100, 100], [5, 5, 105, 105], [200, 0, 300, 100], [4, 4, 104, 104]])
        kept = suppress_overlaps(corners, np.float32([0.6, 0.9, 0.5, 0.8]), np.array([0, 0, 0, 1]))
        self.assertEqual(kept, [1, 3, 2])

    def test_onnx_gives_the_same_answers(self) -> None:
        if any(importlib.util.find_spec(name) is None for name in ("onnx", "onnxruntime", "ultralytics")):
            self.skipTest("onnx ve onnxruntime kurulu değil")
        import shutil

        from scripts.export_onnx import MAX_DIFFERENCE, export
        from src.detectors import YOLODetector

        with tempfile.TemporaryDirectory() as tmp:
            for name, size in (("mta_best", None), ("mta_classifier", 224)):
                shutil.copy(PROJECT_ROOT / "models" / f"{name}.pt", tmp)
                export(Path(tmp) / f"{name}.pt", size)
            photo = read_image(next((PROJECT_ROOT / "data/mta_dataset_raw/images").rglob("img_89042.jpg")))
            torch_found, onnx_found = (
                YOLODetector(str(Path(tmp) / "mta_best.pt"), free_placement=True, runtime=r).scan(photo) for r in ("torch", "onnx")
            )
        self.assertEqual([d["class_name"] for d in torch_found], [d["class_name"] for d in onnx_found])
        self.assertTrue(torch_found)
        for a, b in zip(torch_found, onnx_found):
            self.assertLess(abs(a["conf"] - b["conf"]), MAX_DIFFERENCE)
            self.assertLess(max(abs(p - q) for p, q in zip(a["bbox"], b["bbox"])), 4)


if __name__ == "__main__":
    unittest.main()
