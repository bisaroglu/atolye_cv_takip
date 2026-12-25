"""Tones and the full-screen board, without a sound card or a screen."""

from __future__ import annotations

import threading
import time
import unittest
from datetime import datetime, timedelta

from src.borrowers import NO_PERSON
from src.kiosk import PAGE_SEC, board_rows, coarse_duration, page_of
from src.models import BorrowRecord, EventType, ItemState, TrackedItemStatus
from src.sound import TONES, UNSURE, SoundPlayer

NOW = datetime(2026, 1, 5, 17, 0, 0)


class SoundTests(unittest.TestCase):
    def test_every_situation_has_its_own_tones(self) -> None:
        self.assertEqual(set(TONES), {EventType.TAKEN.value, EventType.RETURNED.value, UNSURE})
        self.assertEqual(len({tuple(t) for t in TONES.values()}), 3)
        self.assertTrue(all(37 <= f <= 32767 and ms <= 200 for tones in TONES.values() for f, ms in tones))  # winsound limits

    def test_playing_does_not_block_and_keeps_the_order(self) -> None:
        heard, go = [], threading.Event()
        player = SoundPlayer(beep=lambda f, ms: (go.wait(2), heard.append((f, ms))))
        started = time.monotonic()
        player.play(EventType.TAKEN.value)
        player.play(UNSURE)
        self.assertLess(time.monotonic() - started, 0.5)
        go.set()
        player.close()
        self.assertEqual(heard, [*TONES[EventType.TAKEN.value], *TONES[UNSURE]])

    def test_a_burst_is_cut_short(self) -> None:
        heard, go = [], threading.Event()
        player = SoundPlayer(beep=lambda f, ms: (go.wait(2), heard.append(f)))
        for _ in range(20):
            player.play(UNSURE)
        go.set()
        player.close()
        self.assertLessEqual(len(heard), 8)

    def test_switched_off_or_without_a_sound_card(self) -> None:
        heard = []
        player = SoundPlayer(enabled=False, beep=lambda *a: heard.append(a))
        player.play(UNSURE), player.close()
        self.assertEqual(heard, [])

        def broken(*_args: int) -> None:
            raise RuntimeError("Failed to beep")

        player = SoundPlayer(beep=broken)
        with self.assertLogs("src.sound", "WARNING"):
            player.play(UNSURE)
            player.close()
        SoundPlayer().play("bilinmeyen")  # on this system or with this name: silence


class BoardTests(unittest.TestCase):
    def status(self, cls: str, *units: tuple, since: float = 0) -> TrackedItemStatus:
        out = [BorrowRecord(f"{cls}{m}", cls, NOW - timedelta(minutes=m), who) for m, who in units]
        missing = out[0].taken_at if out else NOW - timedelta(minutes=since) if since else None
        state = ItemState.MISSING if missing else ItemState.PRESENT
        return TrackedItemStatus(cls, cls.title(), (0, 0, 1, 1), state, 1.0, missing_since=missing, units_out=out)

    def test_late_and_long_ones_come_first(self) -> None:
        statuses = {s.item_id: s for s in (
            self.status("makas", (5, "Ali")), self.status("tornavida", (200, "Ayşe"), (10, "Can")),
            self.status("cekic"), self.status("pense", since=30))}
        rows = board_rows(statuses, NOW, 120)
        self.assertEqual([(r["name"], r["borrower"], r["overdue"]) for r in rows],
                         [("Tornavida", "Ayşe", True), ("Pense", NO_PERSON, False), ("Tornavida", "Can", False), ("Makas", "Ali", False)])
        self.assertEqual(board_rows({"cekic": statuses["cekic"]}, NOW, 120), [])

    def test_pages(self) -> None:
        rows = [{"n": i} for i in range(7)]
        self.assertEqual([page_of(rows, 3, PAGE_SEC * k)[1:] for k in range(4)], [(1, 3), (2, 3), (3, 3), (1, 3)])
        self.assertEqual(page_of(rows, 3, PAGE_SEC * 2)[0], [{"n": 6}])
        self.assertEqual(page_of([], 3, 99), ([], 1, 1))

    def test_durations_are_short(self) -> None:
        self.assertEqual([coarse_duration(s) for s in (42, 847, 10_260)], ["42 sn", "14 dk", "2 sa 51 dk"])


if __name__ == "__main__":
    unittest.main()
