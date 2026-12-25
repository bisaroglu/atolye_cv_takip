"""Several units of one tool: who took which, and whether a showing takes or returns."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

from src.config import AppConfig, load_config, load_stock, save_config
from src.handheld import (
    HAND_NOTE,
    PHOTO_NOTE,
    HandheldSession,
    HandPhase,
    HandSettings,
    StockError,
    TransactionMode,
)
from src.logger import EventLogger
from src.models import EventType, ItemEvent
from src.tool_catalog import CLASS_NAMES

START = datetime(2026, 1, 5, 9, 0, 0)
DRIVER, SCISSORS = "izeltas_tornavida", "makas"
TAKEN, RETURNED = EventType.TAKEN, EventType.RETURNED


class StockSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.session = HandheldSession(stock={DRIVER: 4})
        self.t = 0.0
        self.wait(2)

    @property
    def now(self) -> datetime:
        return START + timedelta(seconds=self.t)

    def wait(self, seconds: float) -> None:
        for _ in range(int(seconds * 8)):
            self.t += 0.125
            self.session.update([], self.t, self.now)

    def show(self, cls: str, seconds: float = 3, person: Optional[str] = None) -> List[ItemEvent]:
        """Hold a tool up, lower it and wait until it can be shown again."""
        if person is not None:
            self.session.borrower = person
        events: List[ItemEvent] = []
        for i in range(int(seconds * 8)):
            self.t += 0.125
            box = (100 + 9 * (i % 7), 100 + 7 * (i % 5), 200, 200)
            events += self.session.update([{"class_name": cls, "conf": 0.8, "bbox": box}], self.t, self.now)
        self.wait(6)
        return events

    def test_take_mode_never_writes_a_return(self) -> None:
        self.session.mode = TransactionMode.TAKE
        events = [e for person in ("Ali", "Ayşe", "Can", "Ece") for e in self.show(DRIVER, person=person)]
        self.assertEqual([(e.event_type, e.borrower) for e in events],
                         [(TAKEN, "Ali"), (TAKEN, "Ayşe"), (TAKEN, "Can"), (TAKEN, "Ece")])
        self.assertEqual(len({b.record_id for b in self.session.borrowed}), 4)
        self.assertEqual(self.show(DRIVER), [])  # a fifth one does not exist
        self.assertEqual(self.session.view.phase, HandPhase.DIRECTION)
        self.assertEqual(self.session.view.directions, [RETURNED])
        self.assertIn("4 / 4", self.session.view.message)

    def test_return_mode_never_writes_a_taking(self) -> None:
        self.session.mode = TransactionMode.RETURN
        self.assertEqual(self.show(SCISSORS), [])
        self.assertEqual(self.session.view.directions, [TAKEN])
        self.session.mode = TransactionMode.TAKE
        self.show(DRIVER, person="Ali"), self.show(DRIVER, person="Ayşe")
        self.session.mode = TransactionMode.RETURN
        back = self.show(DRIVER, person="Ayşe")[0]
        self.assertEqual((back.event_type, back.borrower), (RETURNED, "Ayşe"))
        self.assertEqual([b.borrower for b in self.session.borrowed], ["Ali"])

    def test_auto_mode_toggles_a_single_unit(self) -> None:
        self.assertEqual([e.event_type for _ in range(2) for e in self.show(SCISSORS)], [TAKEN, RETURNED])

    def test_auto_mode_follows_the_selected_person(self) -> None:
        events = self.show(DRIVER, person="Ali") + self.show(DRIVER, person="Ayşe") + self.show(DRIVER, person="Ali")
        self.assertEqual([(e.event_type, e.borrower) for e in events], [(TAKEN, "Ali"), (TAKEN, "Ayşe"), (RETURNED, "Ali")])
        self.assertEqual(events[0].record_id, events[2].record_id)

    def test_auto_mode_asks_when_the_direction_is_unclear(self) -> None:
        self.assertEqual(len(self.show(DRIVER)), 1)
        self.assertEqual(self.show(DRIVER), [])
        view = self.session.view
        self.assertEqual((view.phase, view.class_id, view.directions), (HandPhase.DIRECTION, DRIVER, [TAKEN, RETURNED]))
        event = self.session.answer(TAKEN, self.now)
        self.assertEqual((event.event_type, event.item_id), (TAKEN, DRIVER))
        self.assertEqual(len(self.session.units_out(DRIVER)), 2)
        self.wait(3)
        self.assertEqual(self.session.view.phase, HandPhase.EMPTY)

    def test_question_survives_showing_the_tool_again_and_can_be_dismissed(self) -> None:
        self.show(DRIVER)
        self.show(DRIVER)
        for _ in range(2):  # shown again within the gap: the same showing
            self.t += 0.125
            self.session.update([{"class_name": DRIVER, "conf": 0.8, "bbox": (100, 100, 200, 200)}], self.t, self.now)
        self.assertEqual(self.session.view.phase, HandPhase.DIRECTION)
        self.assertIsNone(self.session.answer(None, self.now))
        self.assertEqual(len(self.session.borrowed), 1)
        self.assertIsNone(self.session.answer(TAKEN, self.now))  # answered already

    def test_unanswered_question_goes_away(self) -> None:
        self.show(DRIVER)
        self.show(DRIVER)
        self.wait(HandSettings().ask_sec + 1)
        self.assertEqual(self.session.view.phase, HandPhase.EMPTY)
        self.assertEqual(len(self.session.borrowed), 1)

    def test_without_a_person_the_oldest_unit_is_returned(self) -> None:
        first = self.session.record(DRIVER, TAKEN, START)
        second = self.session.record(DRIVER, TAKEN, START + timedelta(minutes=5))
        back = self.session.record(DRIVER, RETURNED, START + timedelta(minutes=9), PHOTO_NOTE)
        self.assertEqual((back.record_id, back.duration_sec), (first.record_id, 540))
        chosen = self.session.record(DRIVER, RETURNED, START + timedelta(minutes=9), record_id=second.record_id)
        self.assertEqual(chosen.duration_sec, 240)
        with self.assertRaises(StockError):
            self.session.record(DRIVER, RETURNED, START)

    def test_someone_else_returning_is_noted(self) -> None:
        self.session.borrower = "Ali"
        self.session.record(SCISSORS, TAKEN, START)
        self.session.borrower = "Ayşe"
        back = self.session.record(SCISSORS, RETURNED, START + timedelta(minutes=1), HAND_NOTE)
        self.assertEqual((back.borrower, back.notes), ("Ali", f"{HAND_NOTE}; iade eden: Ayşe"))

    def test_undo_touches_only_the_unit_of_the_event(self) -> None:
        a, b = (self.session.record(DRIVER, TAKEN, START + timedelta(minutes=m)) for m in (0, 1))
        back = self.session.record(DRIVER, RETURNED, START + timedelta(minutes=2))
        self.session.undo(back)
        self.assertEqual([u.record_id for u in self.session.borrowed], [a.record_id, b.record_id])
        self.session.undo(a)
        self.assertEqual([u.record_id for u in self.session.borrowed], [b.record_id])

    def test_units_survive_a_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.session.mode = TransactionMode.TAKE
            events = self.show(DRIVER, person="Ali") + self.show(DRIVER, person="Şule Öğüt")
            with EventLogger(log_dir=tmp) as log:
                log.log_events(events)
            with EventLogger(log_dir=tmp) as log:
                again = HandheldSession(log.get_open_borrows(HAND_NOTE), stock={DRIVER: 4})
            self.assertEqual([(u.record_id, u.borrower) for u in again.borrowed],
                             [(e.record_id, e.borrower) for e in events])


class StockFileTests(unittest.TestCase):
    def test_shipped_stock_file(self) -> None:
        stock = load_stock()
        self.assertEqual(set(stock), set(CLASS_NAMES))
        self.assertEqual((stock[DRIVER], stock[SCISSORS]), (4, 1))

    def test_own_changes_win_and_nonsense_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stok.yaml"
            path.write_text("default: 2\nstock_count:\n  makas: 3\n  cekic: 0\n  olmayan: 5\n  cetvel: çok\n", encoding="utf-8")
            with self.assertLogs("src.config", "WARNING"):
                stock = load_stock({"makas": 6}, path)
            self.assertEqual([stock[c] for c in ("makas", "cekic", "cetvel", "baret")], [6, 2, 2, 2])
            self.assertNotIn("olmayan", stock)
            save_config(AppConfig(stock={"makas": 6}), Path(tmp) / "cfg.yaml")
            self.assertEqual(load_config(Path(tmp) / "cfg.yaml").stock, {"makas": 6})


if __name__ == "__main__":
    unittest.main()
