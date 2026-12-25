"""Who took a tool, how long ago, and when that becomes too long."""

from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path

import main
from src.borrowers import MAX_REMEMBERED, NO_PERSON, clean_name, is_overdue, remember, who_has_what
from src.config import AppConfig, load_config, save_config
from src.handheld import HAND_NOTE, HandheldSession
from src.logger import EventLogger
from src.models import BorrowRecord, EventType, ItemState, TrackedItemStatus
from src.tool_catalog import display_name

NOW = datetime.now().replace(microsecond=0)


def unit(cls: str, minutes: float, who: str = "") -> BorrowRecord:
    return BorrowRecord(f"{cls}{minutes}{who}", cls, NOW - timedelta(minutes=minutes), who)


class NameTests(unittest.TestCase):
    def test_names_are_tidied_and_keep_their_known_spelling(self) -> None:
        self.assertEqual(clean_name("  Şule   Öğüt "), "Şule Öğüt")
        self.assertEqual(clean_name("sule ogut", ["Ali", "Şule Öğüt"]), "Şule Öğüt")
        self.assertEqual(clean_name("ISIK", ["Işık"]), "Işık")
        self.assertEqual(len(clean_name("x" * 90)), 40)

    def test_recent_names_come_first_and_are_limited(self) -> None:
        self.assertEqual(remember("Ali", ["Ayşe", "Ali"]), ["Ali", "Ayşe"])
        self.assertEqual(remember("", ["Ayşe"]), ["Ayşe"])
        self.assertEqual(len(remember("yeni", [f"kişi {i}" for i in range(30)])), MAX_REMEMBERED)


class OverdueTests(unittest.TestCase):
    def test_limit(self) -> None:
        self.assertFalse(is_overdue(unit("makas", 119), NOW, 120))
        self.assertTrue(is_overdue(unit("makas", 120), NOW, 120))
        self.assertFalse(is_overdue(unit("makas", 9999), NOW, 0))  # 0 switches it off

    def test_list_is_sorted_by_person(self) -> None:
        units = [("Makas", unit("makas", 5)), ("Çekiç", unit("cekic", 200, "Şule")), ("Ege", unit("ege", 3, "Ali")),
                 ("Bant", unit("bant", 300, "Şule"))]
        rows = who_has_what(units, NOW, 120)
        self.assertEqual([(r["borrower"], r["name"], r["overdue"]) for r in rows],
                         [("Ali", "Ege", False), ("Şule", "Bant", True), ("Şule", "Çekiç", True), (NO_PERSON, "Makas", False)])
        self.assertEqual(rows[0]["out_sec"], 180)


class ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.logger = EventLogger(log_dir=self.dir)
        self.addCleanup(self.logger.close)
        self.session = HandheldSession(stock={"izeltas_tornavida": 4})

    def take(self, cls: str, who: str, minutes: float) -> None:
        self.session.borrower = who
        self.logger.log_event(self.session.record(cls, EventType.TAKEN, NOW - timedelta(minutes=minutes), HAND_NOTE))

    def statuses(self) -> dict:
        return {
            cls: TrackedItemStatus(cls, display_name(cls), (0, 0, 1, 1), ItemState.MISSING, 1.0,
                                   missing_since=self.session.out_since[cls], units_out=self.session.units_out(cls))
            for cls in self.session.out_since
        }

    def test_person_is_in_csv_and_in_both_reports(self) -> None:
        self.take("izeltas_tornavida", "Şule Öğüt", 30)
        self.take("izeltas_tornavida", "İbrahim", 180)
        self.take("makas", "", 1)
        summary = self.logger.generate_daily_summary(self.statuses(), overdue_minutes=120)
        self.assertEqual(summary["currently_missing"], 3)  # units, not kinds of tools
        text = Path(summary["report_path"]).read_text(encoding="utf-8")
        self.assertIn("## Kimde Ne Var?", text)
        self.assertRegex(text, r"\| İbrahim \| İzeltaş Tornavida \| .* \| 3 sa 00 dk \| \*\*GECİKTİ\*\* \|")
        self.assertRegex(text, r"\| Şule Öğüt \| İzeltaş Tornavida \| .* \| Dışarıda \|")
        self.assertIn(f"| {NO_PERSON} | Makas |", text)
        saved = json.loads(Path(summary["json_report_path"]).read_text(encoding="utf-8"))
        self.assertEqual([u["borrower"] for u in saved["who_has_what"]], ["İbrahim", "Şule Öğüt", NO_PERSON])
        rows = [r for p in self.dir.glob("*.csv") for r in csv.DictReader(io.StringIO(p.read_text(encoding="utf-8-sig")))]
        self.assertEqual({r["borrower"] for r in rows}, {"İbrahim", "Şule Öğüt", ""})

    def test_check_snapshot_lists_the_people(self) -> None:
        self.take("izeltas_tornavida", "Ali", 5), self.take("izeltas_tornavida", "Ayşe", 4)
        path = self.logger.log_check_snapshot(list(self.statuses().values()), now=NOW)
        item = json.loads(path.read_text(encoding="utf-8"))["missing_items"][0]
        self.assertEqual([u["borrower"] for u in item["units_out"]], ["Ali", "Ayşe"])
        row = next(csv.DictReader(io.StringIO(path.with_suffix(".csv").read_text(encoding="utf-8-sig"))))
        self.assertEqual((row["out_count"], row["borrowers"]), ("2", "Ali, Ayşe"))

    def test_name_is_never_a_formula_in_excel(self) -> None:
        self.take("makas", "=1+1", 1)
        event = self.logger.get_recent_events(1)[0]
        self.assertEqual(event.borrower, "=1+1")
        csv_file = next(self.dir.glob("*.csv"))
        self.assertIn("'=1+1", csv_file.read_text(encoding="utf-8-sig"))
        self.logger.delete_event(event)
        self.assertNotIn("1+1", csv_file.read_text(encoding="utf-8-sig"))

    def test_report_command_shows_who_has_what(self) -> None:
        self.take("makas", "Ayşe", 10)
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main.main(["report", "--log-dir", str(self.dir)]), 0)
        self.assertRegex(out.getvalue(), r"Ayşe +Makas +10 dk")


class SettingsTests(unittest.TestCase):
    def test_people_and_limit_are_saved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.yaml"
            self.assertEqual(AppConfig().overdue_minutes, 120)
            save_config(AppConfig(borrower="Şule", recent_borrowers=["Şule", "Masa 3"], overdue_minutes=45), path)
            again = load_config(path)
            self.assertEqual((again.borrower, again.recent_borrowers, again.overdue_minutes), ("Şule", ["Şule", "Masa 3"], 45))

    def test_veto_settings_match_the_measured_defaults(self) -> None:
        from src.detectors.tool_classifier import MIN_MARGIN_OVER_NONE, NONE_VETO_THRESH

        self.assertEqual((AppConfig().none_veto_thresh, AppConfig().min_margin_over_none), (NONE_VETO_THRESH, MIN_MARGIN_OVER_NONE))


if __name__ == "__main__":
    unittest.main()
