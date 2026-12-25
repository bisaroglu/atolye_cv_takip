"""Full-screen board of the tools that are out, readable from across the workshop (F11)."""

from __future__ import annotations

import tkinter as tk
from datetime import datetime
from tkinter import font as tkfont
from typing import Any, Callable, Dict, List, Optional, Tuple

from src import theme
from src.borrowers import NO_PERSON, units_of, who_has_what
from src.models import TrackedItemStatus
from src.palette import BAD, BAD_BG, BG, MUTED, OK, OUT_BG, TEXT, WARN

PAGE_SEC = 8.0  # with more tools than fit, the pages change by themselves
REFRESH_MS = 1000


def board_rows(statuses: Dict[str, TrackedItemStatus], now: datetime, overdue_minutes: float) -> List[Dict[str, Any]]:
    """Units that are out: late ones first, then the one that has been out longest."""
    rows = who_has_what(units_of(statuses.values()), now, overdue_minutes)
    listed = {row["item_id"] for row in rows}
    for st in statuses.values():  # board modes: missing since before a person could be noted
        if st.missing_since is not None and not st.units_out and st.item_id not in listed:
            out_sec = round(max(0.0, (now - st.missing_since).total_seconds()))
            late = overdue_minutes > 0 and out_sec >= overdue_minutes * 60
            rows.append({"borrower": NO_PERSON, "item_id": st.item_id, "name": st.name, "out_sec": out_sec, "overdue": late})
    return sorted(rows, key=lambda r: (not r["overdue"], -r["out_sec"], r["name"]))


def page_of(rows: List[Dict[str, Any]], per_page: int, seconds: float) -> Tuple[List[Dict[str, Any]], int, int]:
    """(rows to show now, page number from 1, number of pages)"""
    per_page = max(1, per_page)
    pages = max(1, -(-len(rows) // per_page))
    page = int(seconds // PAGE_SEC) % pages
    return rows[page * per_page : (page + 1) * per_page], page + 1, pages


def coarse_duration(seconds: float) -> str:
    """Without seconds once it is minutes: nobody reads "14 dk 07 sn" from ten metres away."""
    minutes = int(seconds // 60)
    if minutes < 1:
        return f"{int(seconds)} sn"
    return f"{minutes} dk" if minutes < 60 else f"{minutes // 60} sa {minutes % 60:02d} dk"


class Kiosk(tk.Toplevel):
    """Drawn on a canvas in proportion to the screen, so that it fills a monitor and a TV alike."""

    def __init__(
        self,
        parent: Any,
        statuses: Callable[[], Tuple[Dict[str, TrackedItemStatus], bool]],
        overdue_minutes: Callable[[], float],
        on_close: Callable[[], None],
        word: str = "dışarıda",
    ) -> None:
        super().__init__(parent, bg=BG)
        self._statuses, self._overdue, self._on_close, self._word = statuses, overdue_minutes, on_close, word
        self._opened = datetime.now()
        self._after: Optional[str] = None
        self.title("Eksik panosu")
        self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0, cursor="none")
        self.canvas.pack(fill="both", expand=True)
        # Opened over the app first, so that it fills the monitor the app is on
        size = f"{self.winfo_screenwidth()}x{self.winfo_screenheight()}"
        self.geometry(f"{size}+{parent.winfo_rootx()}+{parent.winfo_rooty()}")
        self.attributes("-fullscreen", True)
        self.attributes("-topmost", True)
        for key in ("<Escape>", "<F11>", "<Double-Button-1>"):
            self.bind(key, lambda _e: self.close())
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.canvas.bind("<Configure>", lambda _e: self.draw())
        self.focus_force()
        self._tick()

    def close(self) -> None:
        if self._after is not None:
            self.after_cancel(self._after)
            self._after = None
        self.destroy()
        self._on_close()

    def _tick(self) -> None:
        self.draw()
        self._after = self.after(REFRESH_MS, self._tick)

    def draw(self) -> None:
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w < 200 or h < 150:
            return
        now = datetime.now()
        statuses, measured = self._statuses()
        rows = board_rows(statuses, now, self._overdue()) if measured else []
        late = sum(r["overdue"] for r in rows)
        unit = min(h / 100, w / 160)  # one percent of the height of a 16:10 screen
        family = theme.font().cget("family")

        def text(x: float, y: float, value: str, size: float, color: str, anchor: str = "w", bold: bool = True, room: float = 0) -> None:
            font = (family, -int(size * unit), "bold" if bold else "normal")
            if room:
                measure = tkfont.Font(root=self, font=font).measure
                while len(value) > 3 and measure(value) > room:
                    value = value[:-2].rstrip() + "…"
            self.canvas.create_text(x, y, text=value, font=font, fill=color, anchor=anchor)

        self.canvas.delete("all")
        margin = 5 * unit
        if not measured:
            title, color = "İzleme başlamadı", MUTED
        elif not rows:
            title, color = "Tüm aletler yerinde", OK
        else:
            title, color = f"{len(rows)} alet {self._word}", BAD if late else WARN
        text(margin, 10 * unit, title, 11, color)
        text(w - margin, 7.5 * unit, f"{now:%H:%M}", 8, TEXT, "e")
        text(w - margin, 14 * unit, f"{now:%d.%m.%Y}", 3, MUTED, "e", bold=False)

        top, bottom, gap = 21 * unit, h - 7 * unit, 1.4 * unit
        height = 13 * unit
        shown, page, pages = page_of(rows, int((bottom - top + gap) // (height + gap)), (now - self._opened).total_seconds())
        for i, row in enumerate(shown):
            y = top + i * (height + gap)
            tone, background = (BAD, BAD_BG) if row["overdue"] else (WARN, OUT_BG)
            self.canvas.create_rectangle(margin, y, w - margin, y + height, fill=background, width=0)
            self.canvas.create_rectangle(margin, y, margin + 1.2 * unit, y + height, fill=tone, width=0)
            middle = y + height / 2
            right = w - margin - 3 * unit
            text(right, middle - 2.2 * unit, coarse_duration(row["out_sec"]), 5.5, tone, "e")
            text(right, middle + 3.6 * unit, "Gecikti" if row["overdue"] else "Dışarıda", 2.8, tone, "e", bold=False)
            room = w - 2 * margin - 36 * unit
            named = row["borrower"] != NO_PERSON
            text(margin + 4 * unit, middle - (2.2 * unit if named else 0), row["name"], 6, TEXT, room=room)
            if named:
                text(margin + 4 * unit, middle + 3.6 * unit, row["borrower"], 3.6, TEXT, bold=False, room=room)
        if measured and not rows:
            cx, cy, r = w / 2, h * 0.55, 18 * unit
            self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r, outline=OK, width=2 * unit)
            self.canvas.create_line(cx - 0.42 * r, cy + 0.05 * r, cx - 0.1 * r, cy + 0.36 * r, cx + 0.46 * r, cy - 0.34 * r,
                                    fill=OK, width=2.6 * unit, capstyle="round", joinstyle="round")
        text(margin, h - 3.2 * unit, "Kapatmak için Esc veya F11", 2, MUTED, bold=False)
        if pages > 1:
            text(w - margin, h - 3.2 * unit, f"Sayfa {page} / {pages}", 2.6, MUTED, "e", bold=False)
