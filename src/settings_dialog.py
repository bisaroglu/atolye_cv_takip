"""The "Ayarlar" window."""

from __future__ import annotations

from typing import Any, Callable

import customtkinter as ctk

from src import theme
from src.config import AppConfig
from src.palette import BAD, HOVER, LINE, MUTED, OK, TEXT
from src.sound import available


def _row(parent: Any, title: str, hint: str) -> ctk.CTkFrame:
    row = theme.panel(parent)
    row.pack(fill="x", padx=24, pady=(0, 10))
    row.grid_columnconfigure(0, weight=1)
    theme.label(row, title, 14).grid(row=0, column=0, sticky="w", padx=16, pady=(12, 0))
    theme.label(row, hint, 12, color=MUTED, justify="left", wraplength=420).grid(
        row=1, column=0, columnspan=2, sticky="w", padx=16, pady=(2, 12)
    )
    return row


def _switch(row: ctk.CTkFrame, on: bool) -> ctk.CTkSwitch:
    switch = ctk.CTkSwitch(row, text="", width=44, progress_color=OK, fg_color=LINE, button_color=TEXT, button_hover_color=HOVER)
    if on:
        switch.select()
    switch.grid(row=0, column=1, padx=(16, 8), pady=(12, 0))
    return switch


def open_settings(parent: Any, config: AppConfig, pictures: int, display: str, on_save: Callable[[], None]) -> None:
    """Edits `config` in place when the user saves.

    `pictures` is the number of stored corrections, `display` says how the serial display is doing.
    """
    dlg = theme.dialog(parent, "Ayarlar", 520, 520)
    theme.label(dlg, "Ayarlar", 18, bold=True).pack(anchor="w", padx=24, pady=(20, 12))

    late = _row(dlg, "Gecikme uyarısı (dakika)", "Daha uzun dışarıda kalan alet kırmızı olur. 0 yazarsanız uyarı kapanır.")
    minutes = theme.entry(late, width=80, justify="right")
    minutes.insert(0, f"{config.overdue_minutes:g}")
    minutes.grid(row=0, column=1, padx=16, pady=(12, 0))

    tones = _switch(
        _row(dlg, "Sesli bildirim", "Alındı, Geri kondu ve Emin değilim için üç farklı kısa ses çalar."
             if available() else "Bu bilgisayarda ses desteklenmiyor, yalnızca Windows'ta çalar."),
        config.sound,
    )
    learn = _switch(
        _row(dlg, "Düzeltmelerin resmini sakla",
             f"Aleti siz seçince elinizin ve aletin resmi bu bilgisayarda saklanır, model bunlarla geliştirilir. Şu an {pictures} resim var."),
        config.save_feedback,
    )
    screen = _row(dlg, "Harici ekran (seri port)", f"ESP32 / Arduino ekranı yoksa boş bırakın. auto yazarsanız port bulunur. {display}")
    port = theme.entry(screen, width=80, justify="right")
    port.insert(0, config.serial_port)
    port.grid(row=0, column=1, padx=16, pady=(12, 0))
    problem = theme.label(dlg, "", 12, color=BAD)
    problem.pack(anchor="w", padx=24)

    def save(_event: object = None) -> None:
        try:
            value = float(minutes.get().strip().replace(",", "."))
            if not 0 <= value <= 100_000:
                raise ValueError
        except ValueError:
            problem.configure(text="Gecikme için 0 veya daha büyük bir sayı yazın.")
            return
        config.overdue_minutes, config.save_feedback, config.sound = value, bool(learn.get()), bool(tones.get())
        config.serial_port = port.get().strip()
        dlg.destroy()
        on_save()

    foot = ctk.CTkFrame(dlg, fg_color="transparent")
    foot.pack(side="bottom", fill="x", padx=24, pady=(0, 18))
    theme.button(foot, "Kaydet", save, "primary", width=110).pack(side="right")
    theme.button(foot, "Vazgeç", dlg.destroy, width=100).pack(side="right", padx=(0, 10))
    dlg.bind("<Return>", save)
