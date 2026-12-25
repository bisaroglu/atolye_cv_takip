"""Result of "Fotoğrafta dene": the tools found on a still photo, each with buttons to log it."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List

import customtkinter as ctk
import numpy as np

from src import theme
from src.hand_panel import tool_image
from src.models import EventType, ItemEvent, TrackedItemStatus
from src.palette import LINE, MUTED, OK, OK_BG, OUT_BG, PANEL, RAISED, TEXT, WARN
from src.stock_panel import unit_text


@dataclass
class PhotoCheck:
    """One analysed photo. Nothing is logged until the user presses a button on a row."""

    name: str
    image: np.ndarray
    found: List[Dict[str, Any]]  # as returned by YOLODetector.scan
    logged: Dict[int, ItemEvent] = field(default_factory=dict)  # row -> event made with its button


class PhotoPanel(ctk.CTkFrame):
    def __init__(
        self,
        parent: Any,
        on_record: Callable[[int, EventType], None],
        on_undo: Callable[[int], None],
        on_correct: Callable[[int], None],
        on_close: Callable[[], None],
    ) -> None:
        super().__init__(parent, fg_color="transparent")
        self._on_record, self._on_undo, self._on_correct = on_record, on_undo, on_correct
        self._shown: tuple = ()
        self._rows: List[Dict[str, Any]] = []
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.title = theme.label(head, "", 16, bold=True)
        self.title.pack(side="left")
        self.hint = theme.label(head, "", 12, color=MUTED)
        self.hint.pack(side="left", padx=(12, 0))
        theme.button(head, "Fotoğrafı kapat", on_close, width=120, height=32).pack(side="right")
        self.list = ctk.CTkScrollableFrame(self, fg_color=PANEL, corner_radius=12, scrollbar_button_color=LINE)
        self.list.grid(row=1, column=0, sticky="nsew")
        self.list.grid_columnconfigure(0, weight=1)

    def open(self, check: PhotoCheck) -> None:
        for child in self.list.winfo_children():
            child.destroy()
        self._rows, self._shown = [], ()
        self.title.configure(text=f"Fotoğrafta {len(check.found)} alet" if check.found else "Tanıdık alet bulunamadı")
        self.hint.configure(text="Düğmeye basmadan hiçbir şey kaydedilmez." if check.found else "Aleti daha yakından ve net çekmeyi deneyin.")
        for i, det in enumerate(check.found):
            self._rows.append(self._add_row(i, det))

    def _add_row(self, index: int, det: Dict[str, Any]) -> Dict[str, Any]:
        row = theme.panel(self.list, corner_radius=8)
        row.grid(row=index, column=0, sticky="ew", pady=2)
        row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(row, text="", image=tool_image(det["class_name"], 40), width=44).grid(
            row=0, column=0, rowspan=2, padx=(10, 12), pady=6
        )
        theme.label(row, det["display_name"], 14, bold=True).grid(row=0, column=1, sticky="sw", pady=(6, 0))
        state = theme.label(row, "", 12, color=MUTED)
        state.grid(row=1, column=1, sticky="nw", pady=(0, 6))
        theme.label(row, f"%{round(det['conf'] * 100)}", 15, bold=True).grid(row=0, column=2, rowspan=2, padx=14)
        take = theme.button(row, "Alındı kaydet", lambda: self._on_record(index, EventType.TAKEN), width=118)
        back = theme.button(row, "İade kaydet", lambda: self._on_record(index, EventType.RETURNED), width=118)
        undo = theme.button(row, "Kaydı sil", lambda: self._on_undo(index), width=118)
        wrong = theme.button(row, "Yanlış alet", lambda: self._on_correct(index), "ghost", width=92)
        return {"row": row, "state": state, "take": take, "back": back, "undo": undo, "wrong": wrong}

    def refresh(self, check: PhotoCheck, statuses: Dict[str, TrackedItemStatus]) -> None:
        """Stock state and buttons of every row; widgets are only touched when something changed."""
        now = datetime.now()
        state = []
        for i, det in enumerate(check.found):
            st, event = statuses[det["class_name"]], check.logged.get(i)
            if event is not None:
                returned = event.event_type == EventType.RETURNED
                text = f"{'Geri kondu' if returned else 'Alındı'} olarak kaydedildi, saat {event.timestamp:%H:%M:%S}"
                state.append((text, OK if returned else WARN, OK_BG if returned else OUT_BG, None, None))
            else:
                state.append((unit_text(st, now), WARN if st.units_out else MUTED, RAISED,
                              len(st.units_out) < st.stock_count, bool(st.units_out)))
        for i, new in enumerate(state):
            if i < len(self._shown) and self._shown[i] == new:
                continue
            text, color, background, can_take, can_return = new
            widgets = self._rows[i]
            widgets["row"].configure(fg_color=background)
            widgets["state"].configure(text=text, text_color=color)
            for column, (name, allowed) in enumerate((("take", can_take), ("back", can_return))):
                if allowed is None:
                    widgets[name].grid_remove()
                else:
                    widgets[name].configure(state="normal" if allowed else "disabled", fg_color=LINE, text_color=TEXT)
                    widgets[name].grid(row=0, column=3 + column, rowspan=2, padx=(0, 10))
            if can_take is None:
                widgets["wrong"].grid_remove()
                widgets["undo"].grid(row=0, column=3, rowspan=2, padx=(0, 10))
            else:
                widgets["wrong"].grid(row=0, column=5, rowspan=2, padx=(0, 10))
                widgets["undo"].grid_remove()
        self._shown = tuple(state)
