"""Core domain models and shared data contracts for Atölye CV Takip."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class ItemState(str, Enum):
    """Lifecycle state of a monitored workshop tool/material zone."""

    PRESENT = "PRESENT"
    SUSPECT_MISSING = "SUSPECT_MISSING"
    MISSING = "MISSING"
    SUSPECT_RETURNED = "SUSPECT_RETURNED"
    OCCLUDED = "OCCLUDED"


class EventType(str, Enum):
    """Turkish inventory event classifications persisted to CSV/SQLite logs."""

    TAKEN = "ALINDI"
    RETURNED = "GERI_KONDU"
    CHECK_MISSING = "KONTROL_EKSIK"


@dataclass
class ZoneSpec:
    """Region-of-interest specification for an individual tool or compartment."""

    item_id: str
    name: str
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    category: str = "genel"
    yolo_class: Optional[str] = None
    expected_count: int = 1
    low_thresh: float = 0.48
    high_thresh: float = 0.60

    def __post_init__(self) -> None:
        if len(self.bbox) != 4:
            raise ValueError(f"ZoneSpec.bbox must have 4 elements (x, y, w, h), got {self.bbox!r}")
        x, y, w, h = (int(round(v)) for v in self.bbox)
        self.bbox = (x, y, w, h)
        self.expected_count = max(1, int(self.expected_count))
        self.low_thresh = float(self.low_thresh)
        self.high_thresh = float(self.high_thresh)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "name": self.name,
            "bbox": list(self.bbox),
            "category": self.category,
            "yolo_class": self.yolo_class,
            "expected_count": self.expected_count,
            "low_thresh": self.low_thresh,
            "high_thresh": self.high_thresh,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ZoneSpec":
        raw_bbox = data["bbox"]
        return cls(
            item_id=str(data["item_id"]),
            name=str(data.get("name", data["item_id"])),
            bbox=(int(raw_bbox[0]), int(raw_bbox[1]), int(raw_bbox[2]), int(raw_bbox[3])),
            category=str(data.get("category", "genel")),
            yolo_class=data.get("yolo_class"),
            expected_count=int(data.get("expected_count", 1)),
            low_thresh=float(data.get("low_thresh", 0.48)),
            high_thresh=float(data.get("high_thresh", 0.60)),
        )


@dataclass
class DetectionResult:
    """Per-frame raw detector output for a single ZoneSpec."""

    item_id: str
    present_score: float
    is_present_raw: bool
    occluded: bool = False
    method: str = "roi_multicue"
    bbox: Optional[Tuple[int, int, int, int]] = None
    details: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.present_score = float(min(1.0, max(0.0, self.present_score)))
        self.is_present_raw = bool(self.is_present_raw)
        self.occluded = bool(self.occluded)
        if self.bbox is not None:
            self.bbox = (
                int(self.bbox[0]),
                int(self.bbox[1]),
                int(self.bbox[2]),
                int(self.bbox[3]),
            )


@dataclass(frozen=True)
class BorrowRecord:
    """One unit of a tool that is currently out. A tool with several units can have several records."""

    record_id: str
    class_id: str
    taken_at: datetime
    borrower: str = ""


@dataclass
class TrackedItemStatus:
    """Debounced temporal tracking status for UI rendering and reporting."""

    item_id: str
    name: str
    bbox: Tuple[int, int, int, int]
    state: ItemState
    confidence: float
    missing_since: Optional[datetime] = None
    pending_progress: float = 0.0
    last_taken_at: Optional[datetime] = None
    total_taken_count: int = 0
    total_missing_sec: float = 0.0
    stock_count: int = 1  # units the workshop owns
    units_out: List[BorrowRecord] = field(default_factory=list)  # one record per unit that is out


@dataclass
class ItemEvent:
    """Confirmed state-transition or audit-check event."""

    timestamp: datetime
    item_id: str
    item_name: str
    event_type: EventType
    confidence: float
    duration_sec: Optional[float] = None
    zone_bbox: Optional[Tuple[int, int, int, int]] = None
    notes: str = ""
    borrower: str = ""  # person or bench that has (or had) the item
    record_id: str = ""  # ties a GERI_KONDU event to the ALINDI event of the same unit
