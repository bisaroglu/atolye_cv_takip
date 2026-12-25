"""The "Ayarlar" window."""

from __future__ import annotations

from typing import Any, Callable

import customtkinter as ctk

from src import theme
from src.config import AppConfig
from src.palette import BAD, MUTED


def open_settings(parent: Any, config: AppConfig, on_save: Callable[[float], None]) -> None:
    dlg = theme.dialog(parent, "Ayarlar", 480, 260)
    theme.label(dlg, "Ayarlar", 18, bold=True).pack(anchor="w", padx=24, pady=(20, 10))

    late = theme.panel(dlg)
    late.pack(fill="x", padx=24)
    late.grid_columnconfigure(0, weight=1)
    theme.label(late, "Gecikme uyarısı (dakika)", 14).grid(row=0, column=0, sticky="w", padx=16, pady=(12, 0))
    theme.label(late, "Daha uzun dışarıda kalan alet kırmızı olur. 0 yazarsanız uyarı kapanır.", 12, color=MUTED).grid(
        row=1, column=0, columnspan=2, sticky="w", padx=16, pady=(0, 12)
    )
    minutes = theme.entry(late, width=80, justify="right")
    minutes.insert(0, f"{config.overdue_minutes:g}")
    minutes.grid(row=0, column=1, padx=16, pady=(12, 0))
    problem = theme.label(dlg, "", 12, color=BAD)
    problem.pack(anchor="w", padx=24, pady=(6, 0))

    def save(_event: object = None) -> None:
        try:
            value = float(minutes.get().strip().replace(",", "."))
            if not 0 <= value <= 100_000:
                raise ValueError
        except ValueError:
            problem.configure(text="Gecikme için 0 veya daha büyük bir sayı yazın.")
            return
        dlg.destroy()
        on_save(value)

    foot = ctk.CTkFrame(dlg, fg_color="transparent")
    foot.pack(side="bottom", fill="x", padx=24, pady=(0, 18))
    theme.button(foot, "Kaydet", save, "primary", width=110).pack(side="right")
    theme.button(foot, "Vazgeç", dlg.destroy, width=100).pack(side="right", padx=(0, 10))
    dlg.bind("<Return>", save)
