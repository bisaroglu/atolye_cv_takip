"""Tests for the "Elimdeki alet" logic: what gets logged, and what must not be."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, List, Optional

from src.handheld import HAND_NOTE, HandheldSession, HandPhase
from src.logger import EventLogger
from src.models import EventType, ItemEvent

START = datetime(2026, 1, 5, 9, 0, 0)
FPS = 8


def det(cls: str, conf: float = 0.8, box: tuple = (100, 100, 200, 200)) -> dict:
    return {"class_name": cls, "conf": conf, "bbox": box}


def held(cls: str, conf: float = 0.8) -> Callable[[int], List[dict]]:
    """A tool held in a hand: it never stays on exactly the same pixels."""
    return lambda i: [det(cls, conf, (100 + 9 * (i % 7), 100 + 7 * (i % 5), 200, 200))]


def nothing(_i: int) -> List[dict]:
    return []


class HandheldSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.session = HandheldSession()
        self.t = 0.0

    def play(self, seconds: float, frame: Callable[[int], List[dict]], fps: int = FPS) -> List[ItemEvent]:
        events: List[ItemEvent] = []
        for i in range(int(seconds * fps)):
            self.t += 1 / fps
            events += self.session.update(frame(i), self.t, START + timedelta(seconds=self.t))
        return events

    def names(self, events: List[ItemEvent]) -> List[tuple]:
        return [(e.item_id, e.event_type) for e in events]

    def test_first_showing_is_taken_second_is_returned(self) -> None:
        self.play(2, nothing)
        first = self.play(3, held("makas"))
        self.assertEqual(self.names(first), [("makas", EventType.TAKEN)])
        self.assertIn("makas", self.session.out_since)
        self.play(20, nothing)
        second = self.play(3, held("makas"))
        self.assertEqual(self.names(second), [("makas", EventType.RETURNED)])
        self.assertAlmostEqual(second[0].duration_sec, 23, delta=1.5)
        self.assertNotIn("makas", self.session.out_since)

    def test_long_showing_and_short_gap_log_only_once(self) -> None:
        self.play(2, nothing)
        self.assertEqual(len(self.play(30, held("makas"))), 1)
        self.play(2, nothing)
        self.assertEqual(self.play(3, held("makas")), [])

    def test_works_on_a_slow_computer(self) -> None:
        self.play(3, nothing, fps=2)
        self.assertEqual(self.names(self.play(5, held("makas"), fps=2)), [("makas", EventType.TAKEN)])

    def test_two_tools_one_after_the_other(self) -> None:
        self.play(2, nothing)
        events = self.play(3, held("makas")) + self.play(1.5, nothing) + self.play(3, held("multimetre"))
        self.assertEqual(self.names(events), [("makas", EventType.TAKEN), ("multimetre", EventType.TAKEN)])

    def test_tools_already_in_view_are_not_logged(self) -> None:
        shelf = det("baret", 0.9, (600, 20, 120, 120))
        self.play(2, lambda i: [shelf])
        self.assertEqual(self.play(10, lambda i: [shelf]), [])
        events = self.play(3, lambda i: [shelf, *held("makas")(i)])
        self.assertEqual(self.names(events), [("makas", EventType.TAKEN)])

    def test_tool_picked_up_from_the_background_is_logged(self) -> None:
        shelf = det("baret", 0.9, (600, 20, 120, 120))
        self.play(3, lambda i: [shelf])
        events = self.play(3, held("baret"))
        self.assertEqual(self.names(events), [("baret", EventType.TAKEN)])

    def test_moving_the_camera_does_not_log_the_background(self) -> None:
        self.play(3, lambda i: [det("baret", 0.9, (600, 20, 120, 120)), det("cekic", 0.9, (200, 300, 200, 80))])
        moved = lambda i: [det("baret", 0.9, (480, 90, 120 + i % 2, 120)), det("cekic", 0.9, (80, 370, 200, 80 + i % 2))]
        self.assertEqual(self.play(12, moved), [])

    def test_single_wrong_frames_are_ignored(self) -> None:
        self.play(2, nothing)
        self.assertEqual(self.play(10, lambda i: held("cekic", 0.9)(i) if i % 12 == 0 else []), [])
        events = self.play(4, lambda i: held("cekic" if i % 8 == 3 else "makas", 0.85)(i))
        self.assertEqual(self.names(events), [("makas", EventType.TAKEN)])

    def test_asks_instead_of_guessing(self) -> None:
        self.play(2, nothing)

        def split(i: int) -> List[dict]:
            box = (100 + 9 * (i % 7), 100, 200, 200)
            return [det("yan_keski", 0.5, box), det("kargaburun", 0.45, box)]

        self.assertEqual(self.play(5, split), [])
        self.assertEqual(self.session.view.phase, HandPhase.UNSURE)
        self.assertEqual(set(self.session.view.choices), {"yan_keski", "kargaburun"})
        # The tool is lowered to use the mouse: the question has to stay on the screen
        self.play(4, nothing)
        self.assertEqual(self.session.view.phase, HandPhase.UNSURE)
        event = self.session.choose("kargaburun", self.t, START + timedelta(seconds=self.t))
        self.assertEqual((event.item_id, event.event_type), ("kargaburun", EventType.TAKEN))
        self.play(20, nothing)
        self.assertEqual(self.session.view.phase, HandPhase.EMPTY)

    def test_low_confidence_alone_is_never_logged(self) -> None:
        self.play(2, nothing)
        self.assertEqual(self.play(10, held("cetvel", 0.35)), [])

    def test_undo_restores_the_previous_state(self) -> None:
        self.play(2, nothing)
        taken = self.play(3, held("makas"))[0]
        self.session.undo(taken)
        self.assertEqual(self.session.out_since, {})
        self.play(20, nothing)
        again = self.play(3, held("makas"))[0]
        self.play(20, nothing)
        returned = self.play(3, held("makas"))[0]
        self.assertEqual(returned.event_type, EventType.RETURNED)
        self.session.undo(returned)
        self.assertEqual(self.session.out_since, {"makas": again.timestamp})


class LoggerHandheldTests(unittest.TestCase):
    def _event(self, cls: str, kind: EventType, minute: int, note: Optional[str] = HAND_NOTE) -> ItemEvent:
        return ItemEvent(
            timestamp=START + timedelta(minutes=minute),
            item_id=cls,
            item_name=cls,
            event_type=kind,
            confidence=0.9,
            notes=note or "",
        )

    def test_items_out_survive_a_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger = EventLogger(log_dir=Path(tmp), session_name="a")
            logger.log_events(
                [
                    self._event("makas", EventType.TAKEN, 0),
                    self._event("cekic", EventType.TAKEN, 1),
                    self._event("makas", EventType.RETURNED, 2),
                    self._event("pano_aleti", EventType.TAKEN, 3, note=None),
                ]
            )
            logger.close()
            logger = EventLogger(log_dir=Path(tmp), session_name="b")
            self.assertEqual(logger.get_items_out(HAND_NOTE), {"cekic": START + timedelta(minutes=1)})
            logger.close()

    def test_delete_event_removes_only_that_event(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger = EventLogger(log_dir=Path(tmp), session_name="a")
            first, second = self._event("makas", EventType.TAKEN, 0), self._event("cekic", EventType.TAKEN, 1)
            logger.log_events([first, second])
            logger.delete_event(second)
            self.assertEqual([e.item_id for e in logger.get_recent_events()], ["makas"])
            logger.close()
            text = "".join(p.read_text(encoding="utf-8-sig") for p in Path(tmp).glob("*.csv"))
            self.assertIn("makas", text)
            self.assertNotIn("cekic", text)


if __name__ == "__main__":
    unittest.main()
