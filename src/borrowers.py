"""People and benches: cleaning up typed names, remembering them, and who has what for how long."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Iterable, List, Tuple

from src.models import BorrowRecord, TrackedItemStatus

NO_PERSON = "Belirtilmedi"
MAX_NAME = 40
MAX_REMEMBERED = 12


def fold(text: str) -> str:
    """Lower case without Turkish accents, so that "cekic" finds "Çekiç"."""
    return text.translate(str.maketrans("İIĞÜŞÖÇığüşöç", "iigusocigusoc")).lower()


def clean_name(text: str, known: Iterable[str] = ()) -> str:
    """Typed name without stray blanks; a remembered name keeps its spelling ("ayse" -> "Ayşe")."""
    name = " ".join(str(text).split())[:MAX_NAME].rstrip()
    return next((k for k in known if fold(k) == fold(name)), name)


def remember(name: str, recent: Iterable[str]) -> List[str]:
    """Recently used names, newest first."""
    names = [n for n in recent if n != name]
    return ([name] if name else []) + names[: MAX_REMEMBERED - bool(name)]


def is_overdue(unit: BorrowRecord, now: datetime, overdue_minutes: float) -> bool:
    """overdue_minutes <= 0 switches the warning off."""
    return overdue_minutes > 0 and (now - unit.taken_at).total_seconds() >= overdue_minutes * 60


def who_has_what(units: Iterable[Tuple[str, BorrowRecord]], now: datetime, overdue_minutes: float) -> List[Dict[str, Any]]:
    """One row per (tool name, unit) that is out: by person, longest out first, unnamed units last."""
    rows = [
        {
            "borrower": unit.borrower or NO_PERSON,
            "item_id": unit.class_id,
            "name": name,
            "taken_at": unit.taken_at.isoformat(timespec="seconds"),
            "out_sec": round(max(0.0, (now - unit.taken_at).total_seconds())),
            "overdue": is_overdue(unit, now, overdue_minutes),
        }
        for name, unit in units
    ]
    return sorted(rows, key=lambda r: (r["borrower"] == NO_PERSON, fold(r["borrower"]), r["taken_at"], r["name"]))


def units_of(statuses: Iterable[TrackedItemStatus]) -> List[Tuple[str, BorrowRecord]]:
    return [(st.name, unit) for st in statuses for unit in st.units_out]
