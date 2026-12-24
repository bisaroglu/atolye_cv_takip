"""Temporal hysteresis, occlusion-pausing debounce state machine, and event tracker."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Union

from src.models import DetectionResult, EventType, ItemEvent, ItemState, TrackedItemStatus, ZoneSpec


@dataclass
class _ItemRuntime:
    """Internal per-zone state machine bookkeeping."""

    zone: ZoneSpec
    confirmed_state: ItemState = ItemState.PRESENT
    visual_state: ItemState = ItemState.PRESENT
    confidence: float = 1.0
    missing_since: Optional[datetime] = None
    last_taken_at: Optional[datetime] = None
    total_taken_count: int = 0
    closed_missing_sec: float = 0.0

    # Debounce timer fields
    pending_target: Optional[ItemState] = None  # ItemState.MISSING or ItemState.PRESENT
    pending_elapsed_sec: float = 0.0
    last_pending_tick: Optional[datetime] = None
    paused_by_occlusion: bool = False


class InventoryTracker:
    """Tracks tool zones over time using Schmitt-trigger hysteresis and occlusion-aware debouncing."""

    def __init__(
        self,
        zones: List[ZoneSpec],
        missing_confirm_sec: float = 3.0,
        return_confirm_sec: float = 2.0,
        base_time: Optional[datetime] = None,
    ) -> None:
        self._zones: List[ZoneSpec] = list(zones)
        self.missing_confirm_sec: float = max(0.0, float(missing_confirm_sec))
        self.return_confirm_sec: float = max(0.0, float(return_confirm_sec))
        self.base_time: datetime = base_time if base_time is not None else datetime.now()
        self._last_now: datetime = self.base_time
        self._items: Dict[str, _ItemRuntime] = {}
        self.reset()

    def reset(self) -> None:
        """Reset all tracked items back to initial PRESENT state with cleared counters."""
        self._last_now = self.base_time
        self._items = {
            z.item_id: _ItemRuntime(zone=z)
            for z in self._zones
        }

    def _resolve_timestamp(self, now: Optional[Union[datetime, float]]) -> datetime:
        if now is None:
            return datetime.now()
        if isinstance(now, datetime):
            return now
        if isinstance(now, (int, float)):
            return self.base_time + timedelta(seconds=float(now))
        raise TypeError(f"Unsupported timestamp type for 'now': {type(now)!r}")

    @staticmethod
    def _clear_pending(rt: _ItemRuntime) -> None:
        rt.pending_target = None
        rt.pending_elapsed_sec = 0.0
        rt.last_pending_tick = None
        rt.paused_by_occlusion = False

    def _build_status(self, rt: _ItemRuntime, now_dt: datetime) -> TrackedItemStatus:
        active_missing = 0.0
        if rt.confirmed_state == ItemState.MISSING and rt.missing_since is not None:
            active_missing = max(0.0, (now_dt - rt.missing_since).total_seconds())

        progress = 0.0
        if rt.visual_state == ItemState.SUSPECT_MISSING:
            if self.missing_confirm_sec > 0.0:
                progress = min(1.0, max(0.0, rt.pending_elapsed_sec / self.missing_confirm_sec))
            else:
                progress = 1.0
        elif rt.visual_state == ItemState.SUSPECT_RETURNED:
            if self.return_confirm_sec > 0.0:
                progress = min(1.0, max(0.0, rt.pending_elapsed_sec / self.return_confirm_sec))
            else:
                progress = 1.0

        return TrackedItemStatus(
            item_id=rt.zone.item_id,
            name=rt.zone.name,
            bbox=rt.zone.bbox,
            state=rt.visual_state,
            confidence=round(float(min(1.0, max(0.0, rt.confidence))), 4),
            missing_since=rt.missing_since,
            pending_progress=round(float(progress), 4),
            last_taken_at=rt.last_taken_at,
            total_taken_count=rt.total_taken_count,
            total_missing_sec=round(float(rt.closed_missing_sec + active_missing), 4),
        )

    def update(
        self,
        detections: Dict[str, DetectionResult],
        now: Optional[Union[datetime, float]] = None,
    ) -> Tuple[Dict[str, TrackedItemStatus], List[ItemEvent]]:
        """Update item state machines with current frame detections and emit confirmed events."""
        now_dt = self._resolve_timestamp(now)
        self._last_now = now_dt

        events: List[ItemEvent] = []
        statuses: Dict[str, TrackedItemStatus] = {}

        for item_id, rt in self._items.items():
            det = detections.get(item_id)
            if det is None:
                statuses[item_id] = self._build_status(rt, now_dt)
                continue

            score = float(min(1.0, max(0.0, det.present_score)))
            zone = rt.zone

            # 1. Occlusion guard: pause pending timers without altering underlying confirmed state
            if det.occluded:
                rt.visual_state = ItemState.OCCLUDED
                rt.confidence = score if rt.confirmed_state == ItemState.PRESENT else (1.0 - score)
                if rt.pending_target is not None:
                    rt.paused_by_occlusion = True
                    rt.last_pending_tick = now_dt
                statuses[item_id] = self._build_status(rt, now_dt)
                continue

            # 2. Underlying confirmed state == PRESENT
            if rt.confirmed_state == ItemState.PRESENT:
                if score < zone.low_thresh:
                    missing_conf = 1.0 - score
                    rt.confidence = missing_conf

                    if rt.pending_target != ItemState.MISSING:
                        rt.pending_target = ItemState.MISSING
                        rt.pending_elapsed_sec = 0.0
                        rt.last_pending_tick = now_dt
                        rt.paused_by_occlusion = False
                    elif rt.paused_by_occlusion or rt.last_pending_tick is None:
                        # Resume timer cleanly after occlusion without counting the occluded interval
                        rt.paused_by_occlusion = False
                        rt.last_pending_tick = now_dt
                    else:
                        dt_sec = max(0.0, (now_dt - rt.last_pending_tick).total_seconds())
                        rt.pending_elapsed_sec += dt_sec
                        rt.last_pending_tick = now_dt

                    if rt.pending_elapsed_sec + 1e-9 >= self.missing_confirm_sec:
                        rt.confirmed_state = ItemState.MISSING
                        rt.visual_state = ItemState.MISSING
                        rt.missing_since = now_dt
                        rt.last_taken_at = now_dt
                        rt.total_taken_count += 1
                        self._clear_pending(rt)

                        events.append(
                            ItemEvent(
                                timestamp=now_dt,
                                item_id=zone.item_id,
                                item_name=zone.name,
                                event_type=EventType.TAKEN,
                                confidence=round(missing_conf, 4),
                                duration_sec=None,
                                zone_bbox=zone.bbox,
                                notes=f"present_score={score:.3f} < low_thresh={zone.low_thresh:.2f}",
                            )
                        )
                    else:
                        rt.visual_state = ItemState.SUSPECT_MISSING
                else:
                    # Hysteresis: score >= low_thresh keeps confirmed PRESENT item in PRESENT
                    self._clear_pending(rt)
                    rt.visual_state = ItemState.PRESENT
                    rt.confidence = score

            # 3. Underlying confirmed state == MISSING
            else:
                if score >= zone.high_thresh:
                    rt.confidence = score

                    if rt.pending_target != ItemState.PRESENT:
                        rt.pending_target = ItemState.PRESENT
                        rt.pending_elapsed_sec = 0.0
                        rt.last_pending_tick = now_dt
                        rt.paused_by_occlusion = False
                    elif rt.paused_by_occlusion or rt.last_pending_tick is None:
                        rt.paused_by_occlusion = False
                        rt.last_pending_tick = now_dt
                    else:
                        dt_sec = max(0.0, (now_dt - rt.last_pending_tick).total_seconds())
                        rt.pending_elapsed_sec += dt_sec
                        rt.last_pending_tick = now_dt

                    if rt.pending_elapsed_sec + 1e-9 >= self.return_confirm_sec:
                        duration_sec = 0.0
                        if rt.missing_since is not None:
                            duration_sec = max(0.0, (now_dt - rt.missing_since).total_seconds())
                        rt.closed_missing_sec += duration_sec
                        rt.confirmed_state = ItemState.PRESENT
                        rt.visual_state = ItemState.PRESENT
                        rt.missing_since = None
                        self._clear_pending(rt)

                        events.append(
                            ItemEvent(
                                timestamp=now_dt,
                                item_id=zone.item_id,
                                item_name=zone.name,
                                event_type=EventType.RETURNED,
                                confidence=round(score, 4),
                                duration_sec=round(duration_sec, 4),
                                zone_bbox=zone.bbox,
                                notes=f"present_score={score:.3f} >= high_thresh={zone.high_thresh:.2f}",
                            )
                        )
                    else:
                        rt.visual_state = ItemState.SUSPECT_RETURNED
                else:
                    # Hysteresis: score < high_thresh keeps confirmed MISSING item in MISSING
                    self._clear_pending(rt)
                    rt.visual_state = ItemState.MISSING
                    rt.confidence = 1.0 - score

            statuses[item_id] = self._build_status(rt, now_dt)

        return statuses, events

    def get_missing_items(self) -> List[TrackedItemStatus]:
        """Return current statuses for all items whose confirmed state is MISSING."""
        return [
            self._build_status(rt, self._last_now)
            for rt in self._items.values()
            if rt.confirmed_state == ItemState.MISSING
        ]

    def get_all_statuses(self) -> Dict[str, TrackedItemStatus]:
        """Return current status snapshot for every configured zone."""
        return {
            item_id: self._build_status(rt, self._last_now)
            for item_id, rt in self._items.items()
        }
