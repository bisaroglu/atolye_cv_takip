"""Widgets for the direction of a transaction and for the units of one tool."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Dict, List

import customtkinter as ctk

from src import theme
from src.hand_panel import tool_image
from src.handheld import TransactionMode
from src.models import BorrowRecord, TrackedItemStatus
from src.palette import BG, HOVER, LINE, MUTED, RAISED, TEXT, WARN, format_duration
from src.tool_catalog import display_name

DIRECTION_LABELS: Dict[TransactionMode, str] = {
    TransactionMode.AUTO: "Otomatik",
    TransactionMode.TAKE: "Alış (Alındı)",
    TransactionMode.RETURN: "İade (Geri kondu)",
}
MAX_STOCK = 99


def unit_text(status: TrackedItemStatus, now: datetime, late: int = 0) -> str:
    """Second line of a tool in the list: "2 / 4 dışarıda, 12 dk 03 sn" or "Yerinde". `late` units are overdue."""
    out, stock = status.units_out, status.stock_count
    if not out:
        return "Yerinde" if stock == 1 else f"Yerinde, {stock} adet"
    since = format_duration((now - out[0].taken_at).total_seconds())
    if stock > 1:
        return f"{len(out)} / {stock} dışarıda, " + (f"{late} gecikti, " if late else "") + since
    who = out[0].borrower
    return f"{'Gecikti' if late else 'Dışarıda'}, {since}" + (f", {shorten(who, 16)}" if who else "")


def shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


class DirectionBar(ctk.CTkFrame):
    """Whether the next tool shown is taken, returned, or decided by the app."""

    def __init__(self, parent: Any, on_mode: Callable[[TransactionMode], None]) -> None:
        super().__init__(parent, fg_color="transparent")
        self.grid_columnconfigure(0, weight=1)
        theme.label(self, "İşlem yönü", 12, color=MUTED).grid(row=0, column=0, sticky="w")
        modes = {label: mode for mode, label in DIRECTION_LABELS.items()}
        self.segments = ctk.CTkSegmentedButton(
            self, values=list(modes), command=lambda label: on_mode(modes[label]), height=36, corner_radius=8,
            font=theme.font(12, True), fg_color=BG, unselected_color=BG, unselected_hover_color=HOVER,
            selected_color=RAISED, selected_hover_color=RAISED, text_color=TEXT,
        )
        self.segments.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self.show(TransactionMode.AUTO)

    def show(self, mode: TransactionMode) -> None:
        self.segments.set(DIRECTION_LABELS[mode])


class PersonBar(ctk.CTkFrame):
    """Who takes the next tool: type a name or pick a recent one."""

    NOBODY = "Kişi yok"

    def __init__(self, parent: Any, on_name: Callable[[str], None], on_done: Callable[[], None]) -> None:
        super().__init__(parent, fg_color="transparent")
        self._on_name, self._on_done = on_name, on_done
        self.grid_columnconfigure(0, weight=1)
        theme.label(self, "Kişi / masa", 12, color=MUTED).grid(row=0, column=0, sticky="w")
        self.box = ctk.CTkComboBox(
            self, values=[], command=self._picked, height=36, corner_radius=8, border_width=1, font=theme.font(14, True),
            fg_color=BG, border_color=LINE, button_color=RAISED, button_hover_color=HOVER, text_color=TEXT,
            dropdown_fg_color=RAISED, dropdown_hover_color=HOVER, dropdown_text_color=TEXT, dropdown_font=theme.font(13),
        )
        self.box.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self.box.bind("<KeyRelease>", lambda _e: self._on_name(self.box.get()))
        self.box.bind("<Return>", self._entered)
        self.box.bind("<FocusOut>", lambda _e: self._on_done())

    def _entered(self, _event: object) -> None:
        self._on_name(self.box.get())
        self._on_done()
        self.winfo_toplevel().focus_set()

    def _picked(self, name: str) -> None:
        self._on_name("" if name == self.NOBODY else name)
        self._on_done()

    def show(self, name: str, recent: List[str]) -> None:
        self.box.configure(values=[*recent, self.NOBODY])
        if self.box.get() != name:
            self.box.set(name)


def open_stock_dialog(
    parent: Any,
    status: Callable[[], TrackedItemStatus],
    on_stock: Callable[[int], None],
    on_take: Callable[[], bool],
    on_return: Callable[[BorrowRecord], bool],
) -> None:
    """Units of one tool: how many there are, who has them, take one or bring one back."""
    first = status()
    dlg = theme.dialog(parent, first.name, 480, 430)
    head = ctk.CTkFrame(dlg, fg_color="transparent")
    head.pack(fill="x", padx=24, pady=(20, 10))
    ctk.CTkLabel(head, text="", image=tool_image(first.item_id, 64), width=64).pack(side="left", padx=(0, 14))
    titles = ctk.CTkFrame(head, fg_color="transparent")
    titles.pack(side="left", fill="x", expand=True)
    theme.label(titles, display_name(first.item_id), 18, bold=True).pack(anchor="w")
    state = theme.label(titles, "", 13, color=MUTED)
    state.pack(anchor="w")

    amount = theme.panel(dlg)
    amount.pack(fill="x", padx=24)
    theme.label(amount, "Atölyedeki adet", 13).pack(side="left", padx=16, pady=12)
    more = theme.button(amount, "+", lambda: change(1), width=40)
    more.pack(side="right", padx=(6, 12), pady=10)
    count = theme.label(amount, "", 16, bold=True, anchor="center", width=40)
    count.pack(side="right")
    less = theme.button(amount, "−", lambda: change(-1), width=40)
    less.pack(side="right", padx=6)

    foot = ctk.CTkFrame(dlg, fg_color="transparent")
    foot.pack(side="bottom", fill="x", padx=24, pady=(0, 18))
    theme.button(foot, "Kapat", dlg.destroy, width=90).pack(side="right")
    take = theme.button(foot, "Alındı yaz", lambda: act(on_take), width=120)
    take.pack(side="left")
    units = ctk.CTkScrollableFrame(dlg, fg_color="transparent", scrollbar_button_color=LINE)
    units.pack(fill="both", expand=True, padx=(18, 10), pady=12)

    def change(step: int) -> None:
        on_stock(status().stock_count + step)
        refresh()

    def act(action: Callable[[], bool]) -> None:
        if action():
            refresh()

    def refresh() -> None:
        now, st = datetime.now(), status()
        out: List[BorrowRecord] = st.units_out
        text = f"{len(out)} / {st.stock_count} dışarıda" if out else "Hepsi yerinde" if st.stock_count > 1 else "Yerinde"
        state.configure(text=text, text_color=WARN if out else MUTED)
        count.configure(text=str(st.stock_count))
        # A unit that is out cannot be removed from the stock
        less.configure(state="normal" if st.stock_count > max(1, len(out)) else "disabled")
        more.configure(state="normal" if st.stock_count < MAX_STOCK else "disabled")
        take.configure(state="normal" if len(out) < st.stock_count else "disabled")
        for child in units.winfo_children():
            child.destroy()
        for unit in out:
            row = theme.panel(units)
            row.pack(fill="x", pady=(0, 6))
            theme.button(row, "Geri kondu yaz", lambda u=unit: act(lambda: on_return(u)), width=120).pack(
                side="right", padx=12, pady=10
            )
            theme.label(row, shorten(unit.borrower, 26) or "Kişi seçilmedi", 13, bold=True).pack(anchor="w", padx=14, pady=(8, 0))
            taken = f"{unit.taken_at:%H:%M}" if unit.taken_at.date() == now.date() else f"{unit.taken_at:%d.%m.%Y %H:%M}"
            since = format_duration((now - unit.taken_at).total_seconds())
            theme.label(row, f"{taken}, {since}", 12, color=MUTED).pack(anchor="w", padx=14, pady=(0, 8))
        if not out:
            theme.label(units, "Şu an kimsede değil.", 13, color=MUTED).pack(anchor="w", padx=6)

    refresh()
