"""Pictures of corrections: the right tool, the right moment, and what is learned from them."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

import numpy as np

from src.feedback import (
    CAPTURE_SIZE,
    PER_CORRECTION,
    CloseUp,
    FeedbackStore,
    Showing,
    ShowingRecorder,
    close_up,
)
from src.handheld import HandheldSession, HandPhase
from src.models import ItemEvent
from src.paths import PROJECT_ROOT, read_image

try:
    from scripts import finetune_from_feedback as ft
except ImportError:
    ft = None

START = datetime(2026, 1, 5, 9, 0, 0)
SIZE = (640, 360)


def view_of(shade: int, at: float = 0.0) -> CloseUp:
    return close_up(np.full((SIZE[1], SIZE[0], 3), shade, np.uint8), (100, 100, 200, 100), at, [("makas", 0.7)])


class RecorderTests(unittest.TestCase):
    """Every tool is a flat colour here, so a picture tells which moment it is from."""

    def setUp(self) -> None:
        self.session, self.recorder, self.t = HandheldSession(), ShowingRecorder(), 0.0
        self.show(None, 0, 2)

    def show(self, cls: Optional[str], shade: int, seconds: float, conf: float = 0.8, named: bool = True) -> List[ItemEvent]:
        events: List[ItemEvent] = []
        for i in range(int(seconds * 8)):
            self.t += 0.125
            box = (100 + 9 * (i % 7), 60 + 7 * (i % 5), 200, 200)
            frame = np.full((SIZE[1], SIZE[0], 3), shade, np.uint8)
            found = [{"class_name": cls, "conf": conf, "bbox": box}] if cls and named else []
            if cls and named and conf < 0.5:  # two tools that look alike
                found.append({"class_name": "ege", "conf": conf - 0.02, "bbox": box})
            new = self.session.update(found, self.t, START + timedelta(seconds=self.t))
            self.recorder.watch(frame, self.session, found, [(box, 0.8)] if cls else [], new, self.t)
            events += new
        return events

    def shades(self, views: List[CloseUp]) -> List[int]:
        return sorted({int(v.image[160, 160, 0]) for v in views})

    def test_correction_after_the_tool_was_lowered(self) -> None:
        event = self.show("makas", 50, 3)[0]
        self.show(None, 0, 4)
        views = self.recorder.of_event(event)
        self.assertEqual((len(views), self.shades(views)), (PER_CORRECTION, [50]))
        self.assertEqual(views[0].guesses, (("makas", 0.8),))
        self.assertEqual(self.recorder.in_view(), [])  # nothing is held up now

    def test_a_later_showing_does_not_mix_in(self) -> None:
        first = self.show("makas", 50, 3)[0]
        self.show(None, 0, 4)
        self.show("cekic", 90, 0.4)  # too short to be logged
        self.assertEqual(self.shades(self.recorder.of_event(first)), [50])
        second = self.show("cekic", 90, 3)[0]
        self.assertEqual(self.shades(self.recorder.of_event(second)), [90])
        self.assertEqual(self.shades(self.recorder.of_event(first)), [50])  # can still be corrected

    def test_straight_from_one_tool_to_the_next(self) -> None:
        self.show("makas", 50, 3)
        event = self.show("cekic", 90, 5)[0]
        self.assertEqual(self.shades(self.recorder.of_event(event)), [90])

    def test_question_keeps_its_pictures_while_the_user_clicks(self) -> None:
        self.assertEqual(self.show("yan_keski", 70, 4, conf=0.4), [])
        self.assertEqual(self.session.view.phase, HandPhase.UNSURE)
        self.show(None, 0, 2)
        self.assertEqual(self.shades(self.recorder.of_question()), [70])

    def test_tool_that_got_no_name_can_be_saved_by_hand(self) -> None:
        self.show("cetvel", 120, 2, named=False)
        self.assertEqual(self.shades(self.recorder.in_view()), [120])
        self.show(None, 0, 4)
        self.assertEqual(self.recorder.in_view(), [])

    def test_a_logged_tool_is_not_offered_as_something_else(self) -> None:
        self.show("makas", 50, 3)
        self.assertEqual(self.recorder.in_view(), [])


class StoreTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = FeedbackStore(Path(tmp.name) / "düzeltmeler")

    def test_picture_and_description(self) -> None:
        paths = self.store.save("cekic", [view_of(40), view_of(60)], "yanlış alet", "makas", START)
        self.assertEqual([p.parent.name for p in paths], ["cekic", "cekic"])
        self.assertEqual(read_image(paths[0]).shape, (CAPTURE_SIZE, CAPTURE_SIZE, 3))
        about = json.loads(paths[0].with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual((about["class_id"], about["logged_as"], about["reason"]), ("cekic", "makas", "yanlış alet"))
        self.assertEqual((about["bbox"], about["frame_size"]), ([100, 100, 200, 100], [640, 360]))
        self.assertEqual(about["guesses"], [{"class_id": "makas", "conf": 0.7}])
        self.assertNotIn("borrower", about)
        self.assertEqual(self.store.count(), {"cekic": 2})
        self.store.discard(paths)
        self.assertEqual(self.store.count(), {})

    def test_problems_never_stop_the_app(self) -> None:
        with self.assertRaises(ValueError):
            self.store.save("../../etc", [view_of(1)], "x")
        self.store.folder.write_text("burada klasör yerine dosya var")
        with self.assertLogs("src.feedback", "WARNING"):
            self.assertEqual(self.store.save("cekic", [view_of(1)], "x"), [])
        self.assertEqual(self.store.count(), {})

    def test_best_views_are_sharp_and_spread_out(self) -> None:
        noise = np.random.default_rng(0).integers(0, 255, (CAPTURE_SIZE, CAPTURE_SIZE, 3), np.uint8)
        views = [CloseUp(noise if i in (1, 6) else np.zeros_like(noise), (0, 0, 9, 9), SIZE, float(i)) for i in range(8)]
        best = Showing(views=deque(views)).best(2)
        self.assertEqual([v.at for v in best], [1.0, 6.0])

    def test_captures_are_not_committed(self) -> None:
        self.assertIn("data/feedback_captures/", (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8"))


@unittest.skipIf(ft is None, "ultralytics kurulu değil")
class FinetuneTests(unittest.TestCase):
    def test_showings_stay_together_when_some_are_kept_for_the_check(self) -> None:
        blank = np.zeros((4, 4, 3), np.uint8)
        captures = [ft.Capture(blank, "cekic", f"s{i}") for i in range(8) for _ in range(3)] + [ft.Capture(blank, "ege", "tek")]
        learn, check = ft.hold_out(captures)
        self.assertEqual({c.showing for c in check}, {"s3", "s7"})
        self.assertFalse({c.showing for c in learn} & {c.showing for c in check})
        self.assertIn("ege", {c.class_id for c in learn})

    def test_last_layer_learns_a_correction_and_keeps_the_rest(self) -> None:
        import torch

        torch.manual_seed(0)
        head = torch.nn.Linear(8, 3)
        with torch.no_grad():
            head.weight.copy_(6 * torch.eye(3, 8)), head.bias.zero_()
        old_x = torch.eye(3, 8).repeat(20, 1) + 0.05 * torch.randn(60, 8)
        wrong = torch.eye(3, 8)[:1].repeat(6, 1) + 2 * torch.eye(8)[7:].repeat(6, 1)  # looks like 0, is 1
        x, y = torch.cat([wrong, old_x]), torch.cat([torch.ones(6, dtype=torch.long), torch.arange(3).repeat(20)])
        self.assertEqual(ft.share_right(head, wrong, y[:6]), 0)
        new = ft.learn_last_layer(head, x, y, torch.ones(len(y)), old_x)
        self.assertEqual((ft.share_right(new, wrong, y[:6]), ft.share_right(new, old_x, y[6:])), (1.0, 1.0))

    def test_whole_run_on_a_few_photos(self) -> None:
        only = ["img_89042"]
        images, labels = ft.workshop_close_ups(ft.RAW_DIR, random.Random(0), only)
        captures = [ft.Capture(a, name, "a") for a, name in zip(images, labels) if name != "none"]
        self.assertTrue(captures)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "mta_classifier.pt"
            self.assertTrue(ft.finetune(captures, ft.WEIGHTS, out, variants=2, dry_run=True, only_photos=only))
            self.assertFalse(out.exists())
            self.assertTrue(ft.finetune(captures, ft.WEIGHTS, out, variants=2, only_photos=only))
            from src.detectors.tool_classifier import ToolClassifier

            old, new = ToolClassifier(ft.WEIGHTS), ToolClassifier(out)
            self.assertEqual(new.class_names, old.class_names)
            photo = read_image(next((ft.RAW_DIR / "images").rglob("img_89042.jpg")))
            box = [(0.0, 0.0, float(photo.shape[1]), float(photo.shape[0]))]
            self.assertEqual(new.classify(photo, box).shape, old.classify(photo, box).shape)

    def test_nothing_collected_yet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(ft.main(["--captures", tmp]), 1)


if __name__ == "__main__":
    unittest.main()
