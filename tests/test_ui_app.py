"""The desktop window, driven without a camera. Skipped where there is no display."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Callable, List, Optional
from unittest import mock

from src.config import AppConfig, load_config
from src.models import EventType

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
            source=0, detector_mode="hand", log_dir=str(Path(self.tmp.name) / "logs")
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


if __name__ == "__main__":
    unittest.main()
