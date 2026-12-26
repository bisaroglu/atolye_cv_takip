"""The desktop window, driven without a camera. Skipped where there is no display."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, List, Optional
from unittest import mock

import numpy as np

from src.config import AppConfig, load_config
from src.models import EventType, ItemEvent, ItemState, TrackedItemStatus
from src.paths import read_image, write_image
from src.tool_catalog import display_name

DRIVER = "izeltas_tornavida"


def _display_missing() -> Optional[str]:
    if os.environ.get("SKIP_GUI_TESTS"):
        return "SKIP_GUI_TESTS ayarlı"
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        return "ekran yok"
    try:
        import customtkinter  # noqa: F401
    except ImportError:
        return "customtkinter kurulu değil"
    return None


class WindowTestCase(unittest.TestCase):
    """Opens the real window in "Elimdeki alet" mode; message boxes are recorded instead of shown."""

    def setUp(self) -> None:
        reason = _display_missing()
        if reason:
            self.skipTest(reason)
        from src import ui_app

        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.boxes: List[tuple] = []
        for name in ("showinfo", "showwarning", "showerror"):
            patch = mock.patch.object(ui_app.messagebox, name, lambda *a, _n=name, **_k: self.boxes.append((_n, *a)))
            patch.start()
            self.addCleanup(patch.stop)
        self.ui_app = ui_app
        self.app = self.open_app()

    def open_app(self, **settings: Any) -> Any:
        self.config_path = Path(self.tmp.name) / "config.yaml"
        config = load_config(self.config_path) if self.config_path.exists() else AppConfig(
            source=0, detector_mode="hand", log_dir=str(Path(self.tmp.name) / "logs"),
            feedback_dir=str(Path(self.tmp.name) / "feedback"),
        )
        for key, value in settings.items():
            setattr(config, key, value)
        app = self.ui_app.AtolyeTakipApp(config=config, config_path=self.config_path)
        self.addCleanup(lambda: app.root.winfo_exists() and app._on_close() if not getattr(app, "gone", False) else None)
        app.root.update()
        return app

    def close_app(self) -> None:
        self.app._on_close()
        self.app.gone = True

    def pump(self, seconds: float = 0.2) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.app.root.update()
            time.sleep(0.005)

    def widgets(self, root: Any = None) -> List[Any]:
        found = [root or self.app.root]
        for widget in found:
            found.extend(widget.winfo_children())
        return found

    def button(self, text: str, root: Any = None) -> Any:
        """The visible button with this text."""
        for widget in self.widgets(root):
            if type(widget).__name__ == "CTkButton" and widget.cget("text") == text and widget.winfo_ismapped():
                return widget
        raise AssertionError(f"Düğme bulunamadı: {text}")

    def texts(self, root: Any = None) -> List[str]:
        return [w.cget("text") for w in self.widgets(root) if type(w).__name__ == "CTkLabel" and w.winfo_ismapped()]

    def dialog(self) -> Any:
        self.pump(0.3)
        return [w for w in self.app.root.winfo_children() if type(w).__name__ == "CTkToplevel"][-1]


class StockWindowTests(WindowTestCase):
    def test_rows_and_counter_show_units(self) -> None:
        self.app._hand_record(DRIVER, EventType.TAKEN)
        self.app._hand_record(DRIVER, EventType.TAKEN)
        self.pump()
        self.assertTrue(self.app._rows[DRIVER].state.cget("text").startswith("2 / 4 dışarıda, "))
        self.assertEqual(self.app._rows["makas"].state.cget("text"), "Yerinde")
        self.assertEqual(self.app.count_lbl.cget("text"), "2 dışarıda")
        self.assertEqual(self.app.count_sub.cget("text"), "49 adedin 47 tanesi yerinde")

    def test_direction_buttons_steer_the_session(self) -> None:
        from src.handheld import TransactionMode

        bar = self.app.direction_bar.segments
        self.assertEqual(bar.cget("values"), ["Otomatik", "Alış (Alındı)", "İade (Geri kondu)"])
        bar._command("Alış (Alındı)")
        self.assertEqual(self.app._hand.mode, TransactionMode.TAKE)
        self.app._relearn_background()  # a restart of the camera keeps the choice
        self.assertEqual(self.app._hand.mode, TransactionMode.TAKE)
        self.app._hand_choose("makas"), self.app._hand_choose("makas")
        self.assertEqual(self.app._hand.view.directions, [EventType.RETURNED])
        self.assertEqual(len(self.app._recent_events), 1)

    def test_unclear_direction_is_asked_on_the_card(self) -> None:
        self.app._running = True  # the card shows the live view only while monitoring
        self.app._hand_choose(DRIVER)
        self.app._hand_choose(DRIVER)
        self.pump()
        self.assertIn("1 / 4 dışarıda. Alıyor musunuz, geri mi koyuyorsunuz?", self.texts(self.app.hand_card))
        self.button("Alındı", self.app.hand_card).invoke()
        self.pump()
        self.assertEqual([e.event_type for e in self.app._recent_events], [EventType.TAKEN] * 2)
        self.assertTrue(any(t.endswith("2 / 4 dışarıda") for t in self.texts(self.app.hand_card)))
        self.app._running = False

    def test_stock_dialog_returns_the_chosen_unit_and_saves_the_amount(self) -> None:
        self.app._hand_record(DRIVER, EventType.TAKEN)
        self.app._open_stock(DRIVER)
        dlg = self.dialog()
        self.button("+", dlg).invoke()
        self.button("Alındı yaz", dlg).invoke()
        self.pump()
        self.assertIn("2 / 5 dışarıda", self.texts(dlg))
        self.button("Geri kondu yaz", dlg).invoke()
        self.pump()
        self.assertIn("1 / 5 dışarıda", self.texts(dlg))
        self.assertEqual(load_config(self.config_path).stock, {DRIVER: 5})
        self.close_app()
        self.app = self.open_app()
        self.pump()
        self.assertTrue(self.app._rows[DRIVER].state.cget("text").startswith("1 / 5 dışarıda"))


class PhotoWindowTests(WindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.found = [
            {"class_name": c, "display_name": display_name(c), "conf": p, "bbox": (300 + 900 * i, 500, 800, 900)}
            for i, (c, p) in enumerate((("makas", 0.93), (DRIVER, 0.71)))
        ]
        self.app._load_hand_detector = lambda: mock.Mock(scan=lambda *_a, **_k: self.found)
        self.path = str(Path(self.tmp.name) / "tezgâh ışığı.png")
        write_image(Path(self.path), np.full((3024, 4032, 3), 120, np.uint8))

    def show(self) -> None:
        self.app._show_photo(self.path)
        end = time.monotonic() + 15
        while self.app._still_done is None and not self.app.photo_panel.winfo_ismapped() and time.monotonic() < end:
            self.pump(0.05)
        self.pump()

    def test_tools_are_listed_and_nothing_is_logged_by_itself(self) -> None:
        self.show()
        texts = self.texts(self.app.photo_panel)
        for wanted in ("Fotoğrafta 2 alet", "Makas", "%93", "İzeltaş Tornavida", "%71", "Yerinde, 4 adet"):
            self.assertIn(wanted, texts)
        self.assertEqual(self.app._recent_events, [])
        self.assertGreater(self.app.visualizer.text_scale, 2.5)  # was capped there, which made labels of 4K photos tiny

    def test_buttons_log_and_undo_one_row(self) -> None:
        self.show()
        self.button("Alındı kaydet", self.app.photo_panel).invoke()
        self.pump()
        event = self.app._recent_events[0]
        self.assertEqual((event.item_id, event.event_type, event.confidence), ("makas", EventType.TAKEN, 0.93))
        self.assertTrue(event.notes.startswith("elde gösterildi"))  # counts as out after a restart
        self.assertTrue(any(t.startswith("Alındı olarak kaydedildi") for t in self.texts(self.app.photo_panel)))
        self.button("Kaydı sil", self.app.photo_panel).invoke()
        self.pump()
        self.assertEqual(self.app._recent_events, [])
        self.assertEqual(self.app.logger.get_recent_events(5), [])

    def test_return_is_offered_only_for_tools_that_are_out(self) -> None:
        self.app._hand_record("makas", EventType.TAKEN)
        self.show()
        rows = self.app.photo_panel._rows
        self.assertEqual([[r[b].cget("state") for b in ("take", "back")] for r in rows],
                         [["disabled", "normal"], ["normal", "disabled"]])
        rows[0]["back"].invoke()
        self.assertEqual(self.app._recent_events[0].event_type, EventType.RETURNED)

    def test_wrong_name_on_a_photo_can_be_corrected(self) -> None:
        self.show()
        self.button("Yanlış alet", self.app.photo_panel).invoke()
        self.button("Baret", self.dialog()).invoke()
        self.pump()
        self.assertIn("Baret", self.texts(self.app.photo_panel))
        self.assertEqual(self.app.feedback.count(), {"baret": 1})
        self.app.photo_panel._rows[0]["take"].invoke()
        self.assertEqual(self.app._recent_events[0].item_id, "baret")

    def test_closing_brings_the_live_view_back(self) -> None:
        self.show()
        self.button("Fotoğrafı kapat").invoke()
        self.pump()
        self.assertIsNone(self.app._latest_frame_bgr)
        self.assertTrue(self.app.hand_card.winfo_ismapped() and self.app._events_panel.winfo_ismapped())

    def test_photo_that_cannot_be_analysed(self) -> None:
        self.app._load_hand_detector = mock.Mock(side_effect=RuntimeError("model yok"))
        self.show()
        self.assertEqual(self.boxes, [("showerror", "Fotoğraf incelenemedi", "model yok")])
        self.assertIsNone(self.app._still)


class FeedbackWindowTests(WindowTestCase):
    def hold_up(self, cls: str, conf: float, seconds: float) -> None:
        """What the recognition thread does for every frame."""
        app = self.app
        for i in range(int(seconds * 8)):
            self.t = getattr(self, "t", 0.0) + 0.125
            box = (100 + 9 * (i % 7), 60 + 7 * (i % 5), 200, 200)
            found = [{"class_name": cls, "conf": conf, "bbox": box}] if cls else []
            if cls and conf < 0.5:
                found.append({"class_name": "ege", "conf": conf - 0.02, "bbox": box})
            with app._lock:
                events = app._hand.update(found, self.t, datetime.now())
                app._recorder.watch(np.full((360, 640, 3), 80, np.uint8), app._hand, found, [(box, 0.9)] if cls else [], events, self.t)
                app._hand_view = app._hand.view
                app._record_hand_events(events)

    def pick(self, name: str) -> None:
        self.button(name, self.dialog()).invoke()

    def test_wrong_tool_is_replaced_and_its_picture_kept(self) -> None:
        self.hold_up("", 0, 2)
        self.hold_up("makas", 0.8, 3)
        self.app._hand_correct()
        self.pick("Baret")
        self.assertEqual([e.item_id for e in self.app._recent_events], ["baret"])
        self.assertEqual(self.app.feedback.count(), {"baret": 4})
        self.app._hand_undo()  # that was wrong as well: nothing may be learned from it
        self.assertEqual((self.app._recent_events, self.app.feedback.count()), ([], {}))

    def test_answer_to_unsure_is_kept(self) -> None:
        self.hold_up("", 0, 2)
        self.hold_up("makas", 0.4, 4)
        self.app._hand_choose("makas")
        self.assertEqual(self.app.feedback.count(), {"makas": 4})

    def test_nothing_is_kept_when_switched_off_or_without_a_picture(self) -> None:
        self.app._hand_pick()
        self.pick("Baret")
        self.app.config.save_feedback = False
        self.hold_up("", 0, 2)
        self.hold_up("makas", 0.8, 3)
        self.app._hand_correct()
        self.pick(display_name("ege"))
        self.assertEqual([e.item_id for e in self.app._recent_events], ["ege", "baret"])
        self.assertEqual(self.app.feedback.count(), {})


class ManyToolsWindowTests(WindowTestCase):
    """Two tools in view: the card is about one of them, the row below it lists both."""

    def setUp(self) -> None:
        super().setUp()
        app = self.app
        app._running = True  # the card shows the live view only while monitoring
        self.addCleanup(setattr, app, "_running", False)
        self.t = 0.0
        self.run_scene(2, ())
        self.run_scene(4, (("makas", 0, 40), ("cekic", 330, 160)))
        self.pump()

    def run_scene(self, seconds: float, tools: tuple) -> None:
        app = self.app
        for i in range(int(seconds * 8)):
            self.t += 0.125
            frame, found = np.zeros((360, 640, 3), np.uint8), []
            for name, left, shade in tools:
                x, y = left + 9 * (i % 7), 60 + 7 * (i % 5)
                frame[y:y + 200, x:x + 200] = shade
                found.append({"class_name": name, "conf": 0.8, "bbox": (x, y, 200, 200)})
            with app._lock:
                events = app._hand.update(found, self.t, datetime.now())
                app._recorder.watch(frame, app._hand, found, [(d["bbox"], 0.9) for d in found], events, self.t)
                app._take_hand_views()
                app._record_hand_events(events)

    def click(self, name: str) -> None:
        """Click the small entry of a tool below the card."""
        label = next(w for w in self.widgets(self.app.hand_card.chips)
                     if type(w).__name__ == "CTkLabel" and w.cget("text") == name)
        label._label.event_generate("<Button-1>")
        self.pump()

    def test_both_are_logged_and_listed(self) -> None:
        self.assertEqual(sorted(e.item_id for e in self.app._recent_events), ["cekic", "makas"])
        texts = self.texts(self.app.hand_card.chips)
        self.assertEqual([t for t in texts if t], [display_name("makas"), "Alındı", display_name("cekic"), "Alındı"])
        self.run_scene(3, (("makas", 0, 40),))
        self.pump()
        self.assertEqual(self.texts(self.app.hand_card.chips), [])  # one tool needs no list

    def test_the_chosen_one_is_corrected_and_the_other_stays(self) -> None:
        for name in ("makas", "cekic"):
            self.click(display_name(name))
            self.assertEqual(self.app.hand_card.title.cget("text"), display_name(name))
        self.click(display_name("makas"))
        self.button("Yanlış alet", self.app.hand_card).invoke()
        self.button("Baret", self.dialog()).invoke()
        self.pump()
        self.assertEqual(sorted(e.item_id for e in self.app._recent_events), ["baret", "cekic"])
        saved = [read_image(p)[160, 160, 0] for p in (Path(self.tmp.name) / "feedback" / "baret").glob("*.jpg")]
        self.assertTrue(saved and max(saved) < 60, saved)  # pictures of the dark tool, not of the light one

    def test_the_chosen_one_is_deleted(self) -> None:
        self.click(display_name("cekic"))
        self.button("Kaydı sil", self.app.hand_card).invoke()
        self.pump()
        self.assertEqual([e.item_id for e in self.app._recent_events], ["makas"])
        self.assertIn("Kayıt yok", self.texts(self.app.hand_card.chips))


class SoundAndBoardWindowTests(WindowTestCase):
    def test_f11_opens_the_board_and_it_follows_the_list(self) -> None:
        self.app._open_kiosk()
        self.pump()
        board = self.app._kiosk
        words = lambda: [board.canvas.itemcget(i, "text") for i in board.canvas.find_all() if board.canvas.type(i) == "text"]  # noqa: E731
        self.assertIn("Tüm aletler yerinde", words())
        self.app._set_borrower("Şule Öğüt")
        self.app._hand_record(DRIVER, EventType.TAKEN)
        board.draw()
        for wanted in ("1 alet dışarıda", "İzeltaş Tornavida", "Şule Öğüt"):
            self.assertIn(wanted, words())
        self.app._open_kiosk()  # a second F11 on the main window does not open another one
        self.assertIs(self.app._kiosk, board)
        board.close()
        self.assertIsNone(self.app._kiosk)

    def test_tones_follow_the_events(self) -> None:
        played: List[str] = []
        self.app.sound.play = played.append
        self.app._hand_record("makas", EventType.TAKEN)
        self.app._hand_record("makas", EventType.RETURNED)
        self.assertEqual(played, ["ALINDI", "GERI_KONDU"])

    def test_external_display_follows_the_app(self) -> None:
        shown: List[tuple] = []

        class Display:
            def __init__(self, port: str) -> None:
                self.port, self.connected, self.problem = port, True, ""

            def show(self, *args: Any) -> None:
                if not shown or shown[-1] != args:
                    shown.append(args)

            def close(self) -> None:
                shown.append(("kapandı", self.port))

        with mock.patch.object(self.ui_app, "HardwareBridge", Display):
            self.app.config.serial_port = "COM3"
            self.app._connect_display()
            self.app._connect_display()  # nothing changed, so the link stays
            event = self.app._hand_record("makas", EventType.TAKEN)
            self.pump(0.1)
            self.app._undo_event(event)
            self.pump(0.1)
            self.app.config.serial_port = ""
            self.app._connect_display()
        self.assertEqual(shown, [(1, "Makas", "ALINDI"), (1,), (0,), ("kapandı", "COM3")])


class PersonWindowTests(WindowTestCase):
    def type_name(self, name: str) -> None:
        self.app.person_bar.box.set(name)
        self.app._set_borrower(self.app.person_bar.box.get())  # what every key does

    def test_name_is_used_before_enter_and_remembered_after(self) -> None:
        self.type_name("  Şule  Öğüt")
        event = self.app._hand_record("makas", EventType.TAKEN)
        self.assertEqual(event.borrower, "Şule Öğüt")
        self.app.person_bar._entered(None)
        self.type_name("sule ogut")  # the known spelling is kept
        self.app._remember_borrower()
        self.assertEqual(self.app.person_bar.box.get(), "Şule Öğüt")
        self.app.person_bar._picked("Kişi yok")
        self.assertEqual(self.app._hand.borrower, "")
        config = load_config(self.config_path)
        self.assertEqual((config.borrower, config.recent_borrowers), ("", ["Şule Öğüt"]))
        self.pump()
        self.assertTrue(self.app._rows["makas"].state.cget("text").endswith("Şule Öğüt"))

    def test_late_tools_are_first_and_red(self) -> None:
        from src.palette import BAD

        for name, cls, minutes in (("Ali", "makas", 5), ("Ayşe", "cekic", 130)):
            self.app._set_borrower(name)
            now = datetime.now() - timedelta(minutes=minutes)
            self.app._record_hand_events([self.app._hand.record(cls, EventType.TAKEN, now)])
        self.pump()
        self.assertEqual(self.app._row_order[:2], ["cekic", "makas"])
        row = self.app._rows["cekic"].state
        self.assertEqual((row.cget("text").split(",")[0], row.cget("text_color")), ("Gecikti", BAD))
        self.assertTrue(self.app.count_sub.cget("text").startswith("1 alet gecikti"))
        self.app._open_check_modal()
        self.assertIn("2 alet dışarıda, 1 tanesi gecikti", self.texts(self.dialog()))

    def test_limit_can_be_changed_in_the_settings(self) -> None:
        self.app._open_settings()
        dlg = self.dialog()
        field = next(w for w in self.widgets(dlg) if type(w).__name__ == "CTkEntry")
        field.delete(0, "end"), field.insert(0, "yarım saat")
        self.button("Kaydet", dlg).invoke()
        self.assertEqual(self.app.config.overdue_minutes, 120)
        field.delete(0, "end"), field.insert(0, "30")
        self.button("Kaydet", dlg).invoke()
        self.assertEqual(load_config(self.config_path).overdue_minutes, 30)

    def test_board_modes_name_the_person_who_took_the_tool(self) -> None:
        def event(kind: EventType) -> ItemEvent:
            return ItemEvent(datetime.now(), "makas", "Makas", kind, 1.0)

        status = TrackedItemStatus("makas", "Makas", (0, 0, 1, 1), ItemState.MISSING, 1.0)
        self.app._set_borrower("Ali")
        taken, back = event(EventType.TAKEN), event(EventType.RETURNED)
        self.app._add_borrowers({"makas": status}, [taken])
        self.app._set_borrower("Ayşe")
        self.app._add_borrowers({}, [back])
        self.assertEqual([taken.borrower, back.borrower, status.units_out[0].borrower], ["Ali"] * 3)
        self.assertEqual(taken.record_id, back.record_id)


if __name__ == "__main__":
    unittest.main()
