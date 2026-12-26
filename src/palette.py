"""Palette and Turkish labels shared by the desktop UI and the video overlay (no GUI imports).

Colour is reserved for tool state. Everything else stays neutral so that a missing
tool is the first thing the eye lands on.
"""

from __future__ import annotations

from typing import Dict, Tuple

from src.models import EventType, ItemState

BG = "#131517"
PANEL = "#1B1E21"
RAISED = "#262A2E"
HOVER = "#32373C"
LINE = "#2E3338"
TEXT = "#F1F3F4"
MUTED = "#9DA6AD"
INK = "#131517"

OK = "#4CC38A"
WARN = "#F0913A"
BAD = "#F2555A"
BUSY = "#7FB0DA"

BAD_BG = "#3A1E21"
OK_BG = "#1A3028"
OUT_BG = "#33271B"

STATE_STYLE: Dict[ItemState, Tuple[str, str]] = {
    ItemState.PRESENT: (OK, "Yerinde"),
    ItemState.SUSPECT_MISSING: (WARN, "Alınıyor mu?"),
    ItemState.SUSPECT_RETURNED: (WARN, "Geri konuyor"),
    ItemState.MISSING: (BAD, "Eksik"),
    ItemState.OCCLUDED: (BUSY, "Önü kapalı"),
}

EVENT_STYLE: Dict[EventType, Tuple[str, str]] = {
    EventType.TAKEN: (BAD, "Alındı"),
    EventType.RETURNED: (OK, "Geri kondu"),
    EventType.CHECK_MISSING: (WARN, "Kontrolde eksik"),
}

MODE_LABELS: Dict[str, str] = {
    "hand": "Elimdeki alet",
    "roi": "ROI (sabit pano)",
    "hybrid": "Hibrit (ROI + YOLO)",
    "yolo": "YOLO (bölge içinde)",
    "yolo_free": "YOLO (serbest yerleşim)",
    "absdiff": "Piksel farkı (test)",
}


def hex_to_rgb(value: str) -> Tuple[int, int, int]:
    return int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16)


def format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec} sn"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins} dk {rem:02d} sn"
    hrs, mins = divmod(mins, 60)
    return f"{hrs} sa {mins:02d} dk"


def shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"
