"""Kayıtların dayanıklılığı: WAL, eski veritabanı ve CSV'lerin yükseltilmesi, atomik yazım, kilitli CSV."""

from __future__ import annotations

import csv
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from src import logger as logger_module
from src.logger import CSV_COLUMNS, EventLogger
from src.models import BorrowRecord, EventType, ItemEvent

START = datetime(2026, 1, 5, 9, 0, 0)
DAY = "2026-01-05"
OLD_COLUMNS = [c for c in CSV_COLUMNS if c != "borrower"]


def event(cls: str, kind: EventType, minute: int, **kw) -> ItemEvent:
    return ItemEvent(START + timedelta(minutes=minute), cls, kw.pop("name", cls), kind, 0.9, **kw)


class DurabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def open(self) -> EventLogger:
        logger = EventLogger(log_dir=self.dir, session_name="s")
        self.addCleanup(logger.close)
        return logger

    def rows(self) -> list:
        with (self.dir / f"events_{DAY}.csv").open(encoding="utf-8-sig", newline="") as f:
            return list(csv.reader(f))

    def test_database_uses_wal_and_normal_sync(self) -> None:
        logger = self.open()
        self.assertEqual(logger._conn.execute("PRAGMA journal_mode").fetchone()[0], "wal")
        self.assertEqual(logger._conn.execute("PRAGMA synchronous").fetchone()[0], 1)

    def test_another_connection_reads_while_the_app_is_open(self) -> None:
        logger = self.open()
        logger.log_event(event("makas", EventType.TAKEN, 0))
        other = sqlite3.connect(self.dir / "inventory.db")
        self.addCleanup(other.close)
        self.assertEqual(other.execute("SELECT COUNT(*) FROM events").fetchone()[0], 1)

    def test_old_database_and_csv_are_upgraded(self) -> None:
        db = sqlite3.connect(self.dir / "inventory.db")
        db.execute(
            "CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL, event_date TEXT NOT NULL,"
            " session TEXT NOT NULL, item_id TEXT NOT NULL, item_name TEXT NOT NULL, event_type TEXT NOT NULL,"
            " confidence REAL NOT NULL, duration_sec REAL, zone_bbox TEXT, notes TEXT)"
        )
        db.execute(
            "INSERT INTO events (timestamp, event_date, session, item_id, item_name, event_type, confidence, notes)"
            " VALUES (?, ?, 'eski', 'cekic', 'Çekiç', 'ALINDI', 0.9, 'elde gösterildi')", (START.isoformat(), DAY),
        )
        db.commit()
        db.close()
        old = [START.isoformat(), "eski", "cekic", "Çekiç", "ALINDI", "0.9000", "", "", "elde gösterildi"]
        with (self.dir / f"events_{DAY}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows([OLD_COLUMNS, old])

        logger = self.open()
        self.assertEqual([(e.item_name, e.borrower) for e in logger.get_recent_events()], [("Çekiç", "")])
        self.assertEqual([r.class_id for r in logger.get_open_borrows()], ["cekic"])
        logger.log_event(event("makas", EventType.TAKEN, 1, borrower="Ayşe Öğüt", record_id="r1"))
        self.assertEqual(logger.get_recent_events()[0].borrower, "Ayşe Öğüt")
        rows = self.rows()
        self.assertEqual(rows[0], CSV_COLUMNS)
        self.assertEqual({len(r) for r in rows}, {len(CSV_COLUMNS)})
        self.assertEqual([r[-1] for r in rows[1:]], ["", "Ayşe Öğüt"])
        logger.close()
        self.open()  # a second start must not try to add the columns again

    def test_failed_rewrite_leaves_the_old_csv_complete(self) -> None:
        logger = self.open()
        first, second = event("makas", EventType.TAKEN, 0), event("cekic", EventType.TAKEN, 1)
        logger.log_events([first, second])
        before = (self.dir / f"events_{DAY}.csv").read_bytes()
        with mock.patch.object(logger_module.os, "replace", side_effect=PermissionError("Excel")):
            self.assertTrue(logger.delete_event(second))
        self.assertEqual((self.dir / f"events_{DAY}.csv").read_bytes(), before)
        self.assertEqual(list(self.dir.glob("*.tmp")) + list(self.dir.glob(".*.tmp")), [])
        self.assertEqual(logger.csv_waiting, [f"events_{DAY}.csv"])
        logger.log_event(event("cetvel", EventType.TAKEN, 2))  # the file is free again
        self.assertEqual([r[2] for r in self.rows()[1:]], ["makas", "cetvel"])
        self.assertEqual(logger.csv_waiting, [])

    def test_event_survives_a_csv_locked_by_excel(self) -> None:
        logger = self.open()
        logger.log_event(event("makas", EventType.TAKEN, 0))
        real_open = Path.open

        def locked(path: Path, mode: str = "r", *args, **kw):
            if path.suffix == ".csv" and "a" in mode:
                raise PermissionError("dosya kullanımda")
            return real_open(path, mode, *args, **kw)

        with mock.patch.object(Path, "open", locked):
            logger.log_event(event("cekic", EventType.TAKEN, 1))
        self.assertEqual([e.item_id for e in logger.get_recent_events()], ["cekic", "makas"])
        self.assertEqual([r[2] for r in self.rows()[1:]], ["makas"])
        logger.close()  # closing writes what is still waiting
        self.assertEqual([r[2] for r in self.rows()[1:]], ["makas", "cekic"])

    def test_failed_insert_stores_nothing(self) -> None:
        logger = self.open()
        bad = event("cekic", EventType.TAKEN, 1)
        bad.item_name = None  # type: ignore[assignment]
        with self.assertRaises(sqlite3.IntegrityError):
            logger.log_events([event("makas", EventType.TAKEN, 0), bad])
        self.assertEqual(logger.get_recent_events(), [])
        self.assertFalse((self.dir / f"events_{DAY}.csv").exists())

    def test_edits_made_in_excel_survive_a_deleted_event(self) -> None:
        logger = self.open()
        first, second = event("makas", EventType.TAKEN, 0), event("cekic", EventType.TAKEN, 1)
        logger.log_events([first, second])
        path = self.dir / f"events_{DAY}.csv"
        path.write_text(path.read_text(encoding="utf-8-sig").replace("makas,makas", "makas,Kırmızı makas"), encoding="utf-8-sig")
        logger.delete_event(second)
        self.assertEqual([r[3] for r in self.rows()[1:]], ["Kırmızı makas"])


class OpenBorrowTests(unittest.TestCase):
    def test_units_are_paired_by_record_then_by_age(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger = EventLogger(log_dir=tmp, session_name="s")
            tool, taken, back = "izeltas_tornavida", EventType.TAKEN, EventType.RETURNED
            logger.log_events([
                event(tool, taken, 0, borrower="Ali", record_id="a"),
                event(tool, taken, 1, borrower="Ayşe", record_id="b"),
                event(tool, taken, 2, borrower="Can", record_id="c"),
                event(tool, back, 3, borrower="Ayşe", record_id="b"),
                event("pano", taken, 4, notes="pano"),
            ])
            left = logger.get_open_borrows()
            self.assertEqual([(r.record_id, r.borrower) for r in left[:2]], [("a", "Ali"), ("c", "Can")])
            self.assertEqual(left[0], BorrowRecord("a", tool, START, "Ali"))
            logger.log_event(event(tool, back, 5))  # logged by an older version: no record id
            self.assertEqual([r.record_id for r in logger.get_open_borrows() if r.class_id == tool], ["c"])
            self.assertEqual([r.class_id for r in logger.get_open_borrows("pano")], ["pano"])
            logger.close()


if __name__ == "__main__":
    unittest.main()
