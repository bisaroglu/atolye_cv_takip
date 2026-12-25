"""Widgets of the "Elimdeki alet" screen: result card, tool pictures and the tool picker."""

from __future__ import annotations

from functools import lru_cache
from textwrap import fill
from typing import Any, Callable, List, Optional, Sequence, Tuple

import customtkinter as ctk
from PIL import Image

from src import theme
from src.handheld import HandPhase, HandView
from src.models import EventType, ItemEvent
from src.palette import BUSY, LINE, MUTED, OK, OK_BG, OUT_BG, PANEL, TEXT, WARN, format_duration
from src.paths import resolve_path
from src.tool_catalog import CLASS_NAMES, display_name


@lru_cache(maxsize=256)
def tool_image(class_id: str, size: int) -> Optional[ctk.CTkImage]:
    """Picture of a tool cut out of the dataset photos, or None if there is none."""
    path = resolve_path(f"assets/tools/{class_id}.png")
    if not path.is_file():
        return None
    img = Image.open(path).convert("RGBA")
    return ctk.CTkImage(light_image=img, dark_image=img, size=(size, size))


class HandCard(ctk.CTkFrame):
    """Large readable answer to "what am I holding?", with one-click corrections."""

    def __init__(
        self,
        parent: Any,
        on_choose: Callable[[str], None],
        on_undo: Callable[[], None],
        on_correct: Callable[[], None],
        on_other: Callable[[], None],
        on_direction: Callable[[Optional[EventType]], None],
    ) -> None:
        super().__init__(parent, fg_color=PANEL, corner_radius=12)
        self._on_choose = on_choose
        self._on_other = on_other
        self._on_correct = on_correct
        self._on_direction = on_direction
        self._shown: tuple = ()
        self.grid_columnconfigure(1, weight=1)

        self.picture = ctk.CTkLabel(self, text="", width=112, height=112)
        self.picture.grid(row=0, column=0, rowspan=3, padx=(14, 6), pady=10)
        self.title = theme.label(self, "", 26, bold=True)
        self.title.grid(row=0, column=1, sticky="sw", padx=(8, 12), pady=(16, 0))
        self.detail = theme.label(self, "", 15, color=MUTED)
        self.detail.grid(row=1, column=1, sticky="nw", padx=(8, 12), pady=(2, 0))
        self.bar = ctk.CTkProgressBar(self, height=5, corner_radius=3, fg_color=LINE, progress_color=BUSY)

        self.actions = ctk.CTkFrame(self, fg_color="transparent")
        theme.button(self.actions, "Kaydı sil", on_undo, width=112).pack(pady=(0, 8))
        theme.button(self.actions, "Yanlış alet", on_correct, width=112).pack()

        self.choices = ctk.CTkFrame(self, fg_color="transparent")
        self.bind("<Configure>", lambda _e: self._wrap_text())

    def _wrap_text(self) -> None:
        """Long names break into two lines instead of running under the buttons."""
        room = self.winfo_width() / theme.window_scale(self) - 160 - (136 if self.actions.winfo_manager() else 0)
        for lbl in (self.title, self.detail):
            lbl.configure(wraplength=max(160, int(room)))

    def show(
        self, view: Optional[HandView], last: Optional[ItemEvent], running: bool, loading: bool, units: str = ""
    ) -> None:
        """Update the card; widgets are only touched when the content changes.

        `units` is the stock state of the last logged tool, e.g. "2 / 4 dışarıda".
        """
        state = self._describe(view, last, running, loading, units)
        progress = state[-1]
        if state[:-1] != self._shown[:-1]:
            self._apply(*state)
        elif progress != self._shown[-1] and progress is not None:
            self.bar.set(progress)
        self._shown = state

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
            return ("", "Emin değilim", TEXT, "Aleti biraz çevirin ya da doğrusunu seçin.", MUTED, PANEL,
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
            button = theme.button(self.choices, display_name(value), lambda: self._on_choose(value), height=44)
            button.configure(image=tool_image(value, 34), compound="left")
        elif kind == "direction":
            event = EventType(value) if value else None
            text = {EventType.TAKEN: "Alındı", EventType.RETURNED: "Geri kondu", None: "Kaydetme"}[event]
            style = "primary" if event is not None else "secondary"
            button = theme.button(self.choices, text, lambda: self._on_direction(event), style, height=44, width=100)
        else:
            command = self._on_correct if kind == "correct" else self._on_other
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
    for cls in sorted(CLASS_NAMES, key=lambda c: _fold(display_name(c))):
        name = fill(display_name(cls), 22)
        tile = theme.button(grid, name, lambda c=cls: choose(c), height=116, width=150)
        tile.configure(image=tool_image(cls, 68), compound="top", font=theme.font(12))
        tiles.append((_fold(display_name(cls)), tile))

    def arrange(_event: object = None) -> None:
        wanted = _fold(search.get())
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


def _fold(text: str) -> str:
    """Lower case without Turkish accents, so that "cekic" finds "Çekiç"."""
    return text.translate(str.maketrans("İIĞÜŞÖÇığüşöç", "iigusocigusoc")).lower()
