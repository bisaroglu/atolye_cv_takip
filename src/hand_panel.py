"""Widgets of the "Elimdeki alet" screen: result card, tool pictures and the tool picker."""

from __future__ import annotations

from functools import lru_cache
from textwrap import fill
from typing import Any, Callable, List, Optional, Sequence, Tuple

import customtkinter as ctk
from PIL import Image

from src import theme
from src.borrowers import fold
from src.handheld import QUESTIONS, HandPhase, HandView
from src.models import EventType, ItemEvent
from src.palette import (
    BUSY,
    EVENT_STYLE,
    LINE,
    MUTED,
    OK,
    OK_BG,
    OUT_BG,
    PANEL,
    RAISED,
    TEXT,
    WARN,
    format_duration,
    shorten,
)
from src.paths import resolve_path
from src.tool_catalog import CLASS_NAMES, display_name
from src.visualizer import hand_color

MAX_CHIPS = 6  # tools listed side by side below the card


@lru_cache(maxsize=256)
def tool_image(class_id: str, size: int) -> Optional[ctk.CTkImage]:
    """Picture of a tool cut out of the dataset photos, or None if there is none."""
    path = resolve_path(f"assets/tools/{class_id}.png")
    if not path.is_file():
        return None
    img = Image.open(path).convert("RGBA")
    return ctk.CTkImage(light_image=img, dark_image=img, size=(size, size))


class _Chip(ctk.CTkFrame):
    """One of several tools in view: picture, name and state. A click puts it on the card."""

    def __init__(
        self, parent: Any, track_id: int, class_id: str, state: str, color: str, chosen: bool, width: float,
        on_select: Callable[[int], None],
    ) -> None:
        super().__init__(parent, height=46, fg_color=RAISED, corner_radius=8, border_width=2,
                         border_color=color if chosen else RAISED)
        self.grid_propagate(False)
        self.grid_rowconfigure((0, 1), weight=1)
        letters = int((width - 20) / 7)
        parts: List[Any] = [self]
        if width > 130:  # no room for a picture beside a readable name
            picture = ctk.CTkLabel(self, text="", image=tool_image(class_id, 30), width=30)
            picture.grid(row=0, column=0, rowspan=2, padx=(10, 0), pady=4)
            letters = int((width - 56) / 7)
            parts.append(picture)
        name = theme.label(self, shorten(display_name(class_id), letters), 12, bold=True, height=16)
        name.grid(row=0, column=1, sticky="sw", padx=(9, 6), pady=(5, 0))
        about = theme.label(self, state, 12, color=color, height=16)
        about.grid(row=1, column=1, sticky="nw", padx=(9, 6), pady=(0, 5))
        parts += [name, about]
        for part in parts:
            part.configure(cursor="hand2")
            part.bind("<Button-1>", lambda _e: on_select(track_id))


class HandCard(ctk.CTkFrame):
    """Large readable answer to "what am I holding?", with one-click corrections.

    With several tools in view the card is about one of them and the row below lists all; a click there
    brings another one onto the card. The callbacks get the number of the tool they are about.
    """

    def __init__(
        self,
        parent: Any,
        on_choose: Callable[[str, int], None],
        on_undo: Callable[[Optional[ItemEvent]], None],
        on_correct: Callable[[int, Optional[ItemEvent]], None],
        on_other: Callable[[int], None],
        on_direction: Callable[[Optional[EventType], int], None],
        on_select: Callable[[int], None],
    ) -> None:
        super().__init__(parent, fg_color=PANEL, corner_radius=12)
        self._on_choose = on_choose
        self._on_other = on_other
        self._on_correct = on_correct
        self._on_direction = on_direction
        self._on_select = on_select
        self._shown: tuple = ()
        self._track_id = 0  # the tool the card is about
        self._event: Optional[ItemEvent] = None  # and what was logged for it
        self._chips_shown: tuple = ()
        self.grid_columnconfigure(1, weight=1)

        self.picture = ctk.CTkLabel(self, text="", width=112, height=112)
        self.picture.grid(row=0, column=0, rowspan=3, padx=(14, 6), pady=10)
        self.title = theme.label(self, "", 26, bold=True, justify="left")
        self.title.grid(row=0, column=1, sticky="sw", padx=(8, 12), pady=(16, 0))
        self.detail = theme.label(self, "", 15, color=MUTED, justify="left")
        self.detail.grid(row=1, column=1, sticky="nw", padx=(8, 12), pady=(2, 0))
        self.bar = ctk.CTkProgressBar(self, height=5, corner_radius=3, fg_color=LINE, progress_color=BUSY)

        self.actions = ctk.CTkFrame(self, fg_color="transparent")
        theme.button(self.actions, "Kaydı sil", lambda: on_undo(self._event), width=112).pack(pady=(0, 8))
        theme.button(self.actions, "Yanlış alet", self._correct, width=112).pack()

        self.choices = ctk.CTkFrame(self, fg_color="transparent")
        self.chips = ctk.CTkFrame(self, fg_color="transparent")
        self.bind("<Configure>", lambda _e: self._wrap_text())

    def _correct(self) -> None:
        self._on_correct(self._track_id, self._event)

    def _wrap_text(self) -> None:
        """Long names break into two lines instead of running under the buttons."""
        room = self.winfo_width() / theme.window_scale(self) - 160 - (136 if self.actions.winfo_manager() else 0)
        for lbl in (self.title, self.detail):
            lbl.configure(wraplength=max(160, int(room)))

    def show(
        self, view: Optional[HandView], last: Optional[ItemEvent], running: bool, loading: bool, units: str = "",
        others: Sequence[HandView] = (),
    ) -> None:
        """Update the card; widgets are only touched when the content changes.

        `units` is the stock state of the logged tool, e.g. "2 / 4 dışarıda". `others` is everything in view.
        """
        state = self._describe(view, last, running, loading, units)
        progress = state[-1]
        track_id = view.track_id if view is not None and running else 0
        self._event = self.event_shown(view, last, running)
        self._show_chips([v for v in others if v.track_id] if running else [], track_id)
        if state[:-1] != self._shown[:-1] or track_id != self._track_id:
            self._track_id = track_id
            self._apply(*state)
        elif progress != self._shown[-1] and progress is not None:
            self.bar.set(progress)
        self._shown = state

    @staticmethod
    def event_shown(view: Optional[HandView], last: Optional[ItemEvent], running: bool) -> Optional[ItemEvent]:
        """The entry in the log that the card is about."""
        return view.event if view is not None and running and view.phase == HandPhase.LOGGED else last

    def _show_chips(self, views: Sequence[HandView], selected: int) -> None:
        """One small button per tool in view, once there is more than one."""
        waiting = {HandPhase.UNSURE: "Emin değilim", HandPhase.DIRECTION: "Yön?", HandPhase.LOOKING: "Bakıyorum"}
        # With more tools than room, open questions and the newest ones stay
        first = sorted(views, key=lambda v: (v.phase not in QUESTIONS, -v.track_id))[:MAX_CHIPS]
        chips = []
        for view in views if len(views) > 1 else ():
            if view not in first:
                continue
            state = waiting.get(view.phase)
            if state is None:
                state = EVENT_STYLE[view.event.event_type][1] if view.event is not None else "Kayıt yok"
            chips.append((view.track_id, view.class_id or "", state, hand_color(view), view.track_id == selected))
        if tuple(chips) == self._chips_shown:
            return
        self._chips_shown = tuple(chips)
        for child in self.chips.winfo_children():
            child.destroy()
        columns = max(3, len(chips))  # two chips do not have to fill the whole row
        room = self.winfo_width() / theme.window_scale(self) if self.winfo_width() > 1 else 700
        width = (room - 22) / columns - 6
        for column in range(MAX_CHIPS):
            used = column < columns
            self.chips.grid_columnconfigure(column, weight=int(used), uniform="chip" if used else "")
        for column, chip in enumerate(chips):
            _Chip(self.chips, *chip, width, self._on_select).grid(row=0, column=column, sticky="ew", padx=(0, 6))
        if chips:
            self.chips.grid(row=3, column=0, columnspan=3, sticky="ew", padx=(14, 8), pady=(0, 12))
        else:
            self.chips.grid_remove()

    @staticmethod
    def _describe(
        view: Optional[HandView], last: Optional[ItemEvent], running: bool, loading: bool, units: str
    ) -> tuple:
        """(picture, title, title colour, detail, detail colour, background, buttons, actions, progress)"""

        def result(ev: ItemEvent) -> tuple:
            returned = ev.event_type == EventType.RETURNED
            word = "Geri kondu" if returned else "Alındı"
            detail = f"{word}, saat {ev.timestamp:%H:%M:%S}"
            if returned and ev.duration_sec is not None:
                detail += f", {format_duration(ev.duration_sec)} dışarıdaydı"
            detail += "".join(f", {part}" for part in (ev.borrower, units) if part)
            return (ev.item_id, ev.item_name, TEXT, detail, OK if returned else WARN,
                    OK_BG if returned else OUT_BG, (), True, None)

        def plain(title: str, detail: str, progress: Optional[float] = None) -> tuple:
            return ("", title, TEXT, detail, MUTED, PANEL, (), False, progress)

        if loading:
            return plain("Model yükleniyor", "İlk açılışta birkaç saniye sürer.")
        if running and view is None:
            return plain("Görüntü bekleniyor", "Kamera açılınca arka plan öğrenilir.")
        if view is None or not running:
            if last is not None:
                return result(last)
            return plain("Kamerayı başlatın", "Başlat'a basın, sonra bir aleti kameraya gösterin.")
        if view.phase == HandPhase.LEARNING:
            return plain("Arka plan öğreniliyor", "Bir an için elinizde alet tutmayın.", round(view.progress, 2))
        if view.phase == HandPhase.UNSURE:
            return ("", "Emin değilim", TEXT, view.message or "Aleti biraz çevirin ya da doğrusunu seçin.", MUTED, PANEL,
                    (*(("choose", c) for c in view.choices), ("other", "Başka")), False, None)
        if view.phase == HandPhase.DIRECTION and view.class_id:
            buttons = [("direction", kind.value) for kind in view.directions]
            return (view.class_id, display_name(view.class_id), TEXT, view.message, WARN, PANEL,
                    (*buttons, ("direction", ""), ("correct", "Yanlış alet")), False, None)
        if view.phase == HandPhase.LOOKING and view.class_id:
            return (view.class_id, f"{display_name(view.class_id)}?", TEXT, "Bakıyorum, sabit tutun.", MUTED, PANEL, (),
                    False, round(view.progress, 2))
        if view.phase == HandPhase.LOGGED and view.class_id:
            if view.event is not None:
                return result(view.event)
            return (view.class_id, display_name(view.class_id), TEXT, "Bu gösterim için kayıt yok.", MUTED, PANEL, (),
                    False, None)
        if last is not None:
            return result(last)
        return plain("Bir alet gösterin", "Tanınınca kendiliğinden kaydedilir.")

    def _apply(
        self, picture: str, title: str, title_color: str, detail: str, detail_color: str, background: str,
        buttons: Sequence[Tuple[str, str]], actions: bool, progress: Optional[float],
    ) -> None:
        self.configure(fg_color=background)
        image = tool_image(picture, 104) if picture else theme.icon("hand", MUTED, 54)
        self.picture.configure(image=image)
        self.title.configure(text=title, text_color=title_color)
        self.detail.configure(text=detail, text_color=detail_color)

        if progress is None:
            self.bar.grid_remove()
        else:
            self.bar.set(progress)
            self.bar.grid(row=2, column=1, sticky="new", padx=(8, 24), pady=(10, 0))
        if actions:
            self.actions.grid(row=0, column=2, rowspan=3, padx=(6, 16))
        else:
            self.actions.grid_remove()
        self._wrap_text()

        for child in self.choices.winfo_children():
            child.destroy()
        if buttons:
            for kind, value in buttons:
                self._add_button(kind, value)
            self.choices.grid(row=2, column=1, sticky="nw", padx=(8, 12), pady=(8, 12))
        else:
            self.choices.grid_remove()


    def _add_button(self, kind: str, value: str) -> None:
        if kind == "choose":
            button = theme.button(self.choices, display_name(value), lambda: self._on_choose(value, self._track_id), height=44)
            button.configure(image=tool_image(value, 34), compound="left")
        elif kind == "direction":
            event = EventType(value) if value else None
            text = {EventType.TAKEN: "Alındı", EventType.RETURNED: "Geri kondu", None: "Kaydetme"}[event]
            style = "primary" if event is not None else "secondary"
            button = theme.button(self.choices, text, lambda: self._on_direction(event, self._track_id), style, height=44, width=100)
        else:
            command = self._correct if kind == "correct" else lambda: self._on_other(self._track_id)
            button = theme.button(self.choices, value, command, height=44, width=80)
        button.pack(side="left", padx=(0, 8))


def pick_tool(parent: Any, title: str, hint: str, on_pick: Callable[[str], None]) -> None:
    """Dialog with every tool the model knows and a search box."""
    dlg = theme.dialog(parent, title, 760, 620)
    theme.label(dlg, title, 18, bold=True).pack(anchor="w", padx=24, pady=(20, 2))
    theme.label(dlg, f"{hint} Aramak için yazmaya başlayın.", 13, color=MUTED).pack(anchor="w", padx=24)
    search = theme.entry(dlg)
    search.pack(fill="x", padx=24, pady=(12, 10))
    grid = ctk.CTkScrollableFrame(dlg, fg_color="transparent", scrollbar_button_color=LINE)
    grid.pack(fill="both", expand=True, padx=(18, 10), pady=(0, 16))
    grid.grid_columnconfigure((0, 1, 2, 3), weight=1, uniform="t")

    def choose(cls: str) -> None:
        dlg.destroy()
        on_pick(cls)

    tiles: List[tuple] = []
    for cls in sorted(CLASS_NAMES, key=lambda c: fold(display_name(c))):
        name = fill(display_name(cls), 22)
        tile = theme.button(grid, name, lambda c=cls: choose(c), height=116, width=150)
        tile.configure(image=tool_image(cls, 68), compound="top", font=theme.font(12))
        tiles.append((fold(display_name(cls)), tile))

    def arrange(_event: object = None) -> None:
        wanted = fold(search.get())
        shown = 0
        for name, tile in tiles:
            if wanted in name:
                tile.grid(row=shown // 4, column=shown % 4, sticky="ew", padx=4, pady=4)
                shown += 1
            else:
                tile.grid_remove()

    search.bind("<KeyRelease>", arrange)
    arrange()
    dlg.after(80, search.focus_set)
