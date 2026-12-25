"""Decides which tool the person in front of the camera is holding and when to log it.

One detection frame proves nothing: a turned or half-covered tool can look like another one
for a moment. A tool is only logged after the model has agreed with itself for a while. When it
cannot, the session asks the user instead of guessing.

Rules:
- Things already in view when monitoring starts are background and never logged.
- First confirmed showing of a tool logs ALINDI, the next showing logs GERI_KONDU. With several units
  of a tool in stock that rule is not enough, so the direction can be fixed (Alış / İade), follows the
  selected person, or is asked for.
- A tool has to leave the view (or be put down and left still) before it can be logged again.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple
from uuid import uuid4

from src.models import BorrowRecord, EventType, ItemEvent
from src.tool_catalog import display_name

Box = Tuple[int, int, int, int]  # x, y, w, h
HAND_SCAN_CONF = 0.05  # weak guesses count as evidence too; the session decides what is certain
HAND_NOTE = "elde gösterildi"
MANUAL_NOTE = "elde gösterildi, elle seçildi"  # every note of this mode starts with HAND_NOTE
PHOTO_NOTE = "elde gösterildi, fotoğraftan"


class HandPhase(str, Enum):
    LEARNING = "LEARNING"  # collecting the background
    EMPTY = "EMPTY"  # nothing held up
    LOOKING = "LOOKING"  # something is held up, gathering evidence
    UNSURE = "UNSURE"  # evidence is split between tools, the user has to pick
    DIRECTION = "DIRECTION"  # the tool is certain, but not whether it goes out or comes back
    LOGGED = "LOGGED"  # recognised; waiting for the tool to leave the view


class TransactionMode(str, Enum):
    AUTO = "auto"  # first showing takes, next showing returns
    TAKE = "take"  # every showing takes a unit
    RETURN = "return"  # every showing returns a unit


class StockError(ValueError):
    """The event would contradict the stock: nothing left to take, or nothing out to return."""


@dataclass
class HandSettings:
    learn_sec: float = 1.5
    confirm_sec: float = 1.0
    unsure_sec: float = 2.5
    ask_sec: float = 15.0  # the question stays this long after the tool left, so the user can click
    clear_sec: float = 1.0  # nothing in view for this long: ready for the next tool
    same_tool_gap_sec: float = 5.0  # shorter absence of the same tool is still the same showing
    put_down_sec: float = 8.0  # lying still for this long: treated as background
    settle_sec: float = 2.5  # a background tool lying still in a new place becomes background again
    min_conf: float = 0.55  # average confidence needed to log
    min_share: float = 0.8  # share of the evidence the winning tool needs
    min_hits: int = 4
    min_hit_ratio: float = 0.6


@dataclass
class HandView:
    """What the UI shows for the current moment."""

    phase: HandPhase = HandPhase.LEARNING
    class_id: Optional[str] = None
    confidence: float = 0.0
    progress: float = 0.0
    bbox: Optional[Box] = None
    choices: List[str] = field(default_factory=list)
    event: Optional[ItemEvent] = None
    message: str = ""
    directions: List[EventType] = field(default_factory=list)  # possible answers in phase DIRECTION


@dataclass
class _Still:
    """Object that belongs to the background."""

    class_id: str
    bbox: Box
    last_seen: float


@dataclass
class _Observation:
    t: float
    scores: Dict[str, float]
    bbox: Optional[Box]


def overlap(a: Box, b: Box) -> Tuple[float, float]:
    """(IoU, share of the smaller box that is covered)."""
    ix = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    iy = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0, 0.0
    inter, area_a, area_b = float(ix * iy), float(a[2] * a[3]), float(b[2] * b[3])
    return inter / max(1.0, area_a + area_b - inter), inter / max(1.0, min(area_a, area_b))


class HandheldSession:
    """Turns per-frame detections into ALINDI / GERI_KONDU events for tools held up to the camera."""

    def __init__(
        self,
        borrowed: Iterable[BorrowRecord] = (),
        settings: Optional[HandSettings] = None,
        stock: Optional[Dict[str, int]] = None,
        mode: TransactionMode = TransactionMode.AUTO,
        borrower: str = "",
    ) -> None:
        self.settings = settings or HandSettings()
        self.borrowed: List[BorrowRecord] = sorted(borrowed, key=lambda b: b.taken_at)  # one entry per unit out
        self.stock: Dict[str, int] = dict(stock or {})
        self.mode = mode
        self.borrower = borrower  # who takes the next tool
        self._returned: Dict[str, BorrowRecord] = {}  # closed records, so that a return can be undone
        self.view = HandView()
        self._start: Optional[float] = None
        self._background: List[_Still] = []
        self._visible: List[Tuple[str, float, Box]] = []  # what this frame shows besides the background
        self._window: Deque[_Observation] = deque()
        self._since: Optional[float] = None  # start of the current evidence
        self._last_hit = -1e9
        self._held: Optional[str] = None  # logged tool still in view
        self._held_box: Optional[Box] = None
        self._held_seen = -1e9
        self._rest: Optional[Tuple[Box, float]] = None  # where and since when the held tool lies still
        self._last_seen: Dict[str, float] = {}
        self._asked_at = -1e9  # last time the session was unsure
        self._question_note = HAND_NOTE

    # --- Stock ---------------------------------------------------------------

    def units_out(self, cls: str) -> List[BorrowRecord]:
        return [b for b in self.borrowed if b.class_id == cls]

    def stock_of(self, cls: str) -> int:
        return max(1, int(self.stock.get(cls, 1)))

    @property
    def out_since(self) -> Dict[str, datetime]:
        """Tools with at least one unit out -> when the first of those units was taken."""
        out: Dict[str, datetime] = {}
        for record in self.borrowed:
            out.setdefault(record.class_id, record.taken_at)
        return out

    def _direction(self, cls: str) -> Tuple[Optional[EventType], str]:
        """Whether showing this tool takes or returns a unit; None and the reason if that is not clear."""
        out, stock = self.units_out(cls), self.stock_of(cls)
        if self.mode == TransactionMode.TAKE:
            if len(out) < stock:
                return EventType.TAKEN, ""
            return None, f"Kayda göre hepsi zaten dışarıda ({len(out)} / {stock})."
        if self.mode == TransactionMode.RETURN:
            return (EventType.RETURNED, "") if out else (None, "Bu alet kayıtlarda dışarıda görünmüyor.")
        if not out:
            return EventType.TAKEN, ""
        if len(out) >= stock:
            return EventType.RETURNED, ""
        if self.borrower:
            mine = any(b.borrower == self.borrower for b in out)
            return (EventType.RETURNED if mine else EventType.TAKEN), ""
        return None, f"{len(out)} / {stock} dışarıda. Alıyor musunuz, geri mi koyuyorsunuz?"

    def record(
        self, cls: str, kind: EventType, now: datetime, note: str = MANUAL_NOTE, conf: float = 1.0,
        box: Optional[Box] = None, record_id: Optional[str] = None,
    ) -> ItemEvent:
        """Take or return one unit. Raises StockError if the stock does not allow it.

        A return closes the given record, else one of the selected person, else the one out longest.
        """
        out = self.units_out(cls)
        duration = None
        if kind == EventType.TAKEN:
            if len(out) >= self.stock_of(cls):
                raise StockError(f"{display_name(cls)}: hepsi zaten dışarıda ({len(out)} / {self.stock_of(cls)}).")
            unit = BorrowRecord(uuid4().hex[:12], cls, now, self.borrower)
            self.borrowed.append(unit)
        else:
            unit = next((b for b in out if b.record_id == record_id), None)
            if unit is None and record_id is None and out:
                unit = next((b for b in out if self.borrower and b.borrower == self.borrower), out[0])
            if unit is None:
                raise StockError(f"{display_name(cls)}: dışarıda görünmüyor.")
            self.borrowed.remove(unit)
            self._returned[unit.record_id] = unit
            duration = max(0.0, (now - unit.taken_at).total_seconds())
            if self.borrower and unit.borrower and self.borrower != unit.borrower:
                note = f"{note}; iade eden: {self.borrower}"
        return ItemEvent(
            timestamp=now,
            item_id=cls,
            item_name=display_name(cls),
            event_type=kind,
            confidence=round(conf, 4),
            duration_sec=duration,
            zone_bbox=box,
            notes=note,
            borrower=unit.borrower or self.borrower,
            record_id=unit.record_id,
        )

    # --- Per frame -----------------------------------------------------------

    def update(self, detections: Sequence[Dict[str, Any]], t: float, now: datetime) -> List[ItemEvent]:
        """Feed one frame. `detections` need class_name, conf and bbox (x, y, w, h); `t` is in seconds."""
        s = self.settings
        if self._start is None:
            self._start = t
        dets = [(str(d["class_name"]), float(d["conf"]), tuple(d["bbox"])) for d in detections]

        if t - self._start < s.learn_sec:
            for cls, _conf, box in dets:
                self._remember_background(cls, box, t)
            self.view = HandView(phase=HandPhase.LEARNING, progress=(t - self._start) / max(1e-6, s.learn_sec))
            return []

        moving = [d for d in dets if not self._is_background(d, t)]
        if self._held is not None:
            moving = self._follow_held(moving, t)
        self._visible = moving
        self._collect(moving, t)
        return self._decide(t, now)

    def _remember_background(self, cls: str, box: Box, t: float) -> None:
        for item in self._background:
            if item.class_id == cls and overlap(item.bbox, box)[0] >= 0.5:
                item.bbox, item.last_seen = box, t
                return
        self._background.append(_Still(cls, box, t))

    def _is_background(self, det: Tuple[str, float, Box], t: float) -> bool:
        cls, conf, box = det
        for item in self._background:
            iou = overlap(item.bbox, box)[0]
            if item.class_id == cls and iou >= 0.5:
                item.last_seen = t
                return True
            # The same resting object read as another class for a moment
            if iou >= 0.6 and conf < 0.6:
                return True
        return False

    def _was_background(self, cls: str, t: float) -> bool:
        return any(b.class_id == cls and t - b.last_seen < self.settings.same_tool_gap_sec for b in self._background)

    def _only_shifted(self, cls: str, hits: List[_Observation], t: float) -> bool:
        """True for a background tool that is lying still in a new place: the camera was moved, or
        the tool was pushed aside. A tool in a hand never keeps the same box."""
        if not self._was_background(cls, t):
            return False
        boxes = [o.bbox for o in hits if o.bbox is not None and cls in o.scores]
        return all(overlap(boxes[-1], box)[0] >= 0.92 for box in boxes)

    def _forget_taken_background(self, cls: str, t: float) -> None:
        """A background tool that was picked up leaves its place empty; learn that."""
        self._background = [b for b in self._background if b.class_id != cls or t - b.last_seen < 1.0]

    def _follow_held(self, dets: List[Tuple[str, float, Box]], t: float) -> List[Tuple[str, float, Box]]:
        """Keep track of the already logged tool and return only detections of something else."""
        s = self.settings
        same = [d for d in dets if d[0] == self._held]
        if same:
            box = max(same, key=lambda d: d[1])[2]
            if self._rest is None or overlap(self._rest[0], box)[0] < 0.92:
                self._rest = (box, t)
            self._held_box, self._held_seen = box, t
            self._last_seen[self._held] = t
            if t - self._rest[1] >= s.put_down_sec:
                # Put down in view: background from now on, and the next pick-up is a new showing
                self._remember_background(self._held, box, t)
                self._last_seen[self._held] = t - s.same_tool_gap_sec
                self._release()
                return []
        others = [d for d in dets if d[0] != self._held]
        if self._held_box is not None:
            # Same place, other name: the held tool misread for a moment, not a second tool
            others = [d for d in others if overlap(self._held_box, d[2])[1] < 0.5]
        if not same and not others and t - self._held_seen >= s.clear_sec:
            self._release()
        return others

    def _release(self) -> None:
        self._held = self._held_box = self._rest = None

    def _collect(self, dets: List[Tuple[str, float, Box]], t: float) -> None:
        s = self.settings
        obs = _Observation(t, {}, None)
        if dets:
            previous = next((o.bbox for o in reversed(self._window) if o.bbox), None)
            main = max(dets, key=lambda d: d[1] + (0.15 if previous and overlap(previous, d[2])[0] > 0.2 else 0.0))
            obs.bbox = main[2]
            for cls, conf, box in dets:
                if box is main[2] or overlap(main[2], box)[1] >= 0.6:
                    obs.scores[cls] = max(conf, obs.scores.get(cls, 0.0))
            self._last_hit = t
            if self._since is None:
                self._since = t
        self._window.append(obs)
        keep = max(s.confirm_sec, 1.5)
        # Slow computers check only 2-3 frames a second; keep enough of them to reach min_hits
        while len(self._window) > s.min_hits + 2 and t - self._window[0].t > keep:
            self._window.popleft()
        if self._since is not None and t - self._last_hit >= s.clear_sec:
            self._reset_evidence()

    def _reset_evidence(self) -> None:
        self._window.clear()
        self._since = None

    def _decide(self, t: float, now: datetime) -> List[ItemEvent]:
        s = self.settings
        if self._since is None:
            if self.view.phase == HandPhase.DIRECTION and self._held is not None:
                self._asked_at = max(self._asked_at, self._held_seen)
            if self._question_open and t - self._asked_at < s.ask_sec:
                self.view.bbox = self._held_box if t - self._held_seen < 0.3 else None
            elif self._held is None:
                self.view = HandView(phase=HandPhase.EMPTY)
            elif self.view.phase == HandPhase.LOGGED:
                self.view.bbox = self._held_box if t - self._held_seen < 0.3 else None
            return []

        seen = [o for o in self._window if o.t >= self._since]
        hits = [o for o in seen if o.scores]
        if not hits:
            return []
        totals: Dict[str, float] = {}
        for o in hits:
            for cls, conf in o.scores.items():
                totals[cls] = totals.get(cls, 0.0) + conf
        ranked = sorted(totals, key=lambda c: -totals[c])
        best = ranked[0]
        mean_conf = totals[best] / len(hits)
        share = totals[best] / sum(totals.values())
        waited = t - self._since
        # Going from one tool straight to another without lowering the first is easy to confuse
        # with a misreading, so it takes twice as long
        needed = s.confirm_sec * (2.0 if self._held is not None else 1.0)
        steady = len(hits) >= s.min_hits and len(hits) / len(seen) >= s.min_hit_ratio

        if waited >= needed and steady and mean_conf >= s.min_conf and share >= s.min_share:
            if not self._only_shifted(best, hits, t):
                return self._confirm(best, mean_conf, hits[-1].bbox, t, now, HAND_NOTE)
            if waited >= s.settle_sec:
                for cls, _conf, box in self._visible:  # after a camera move everything has shifted
                    if self._was_background(cls, t):
                        self._remember_background(cls, box, t)
                self._reset_evidence()
                self.view = HandView(phase=HandPhase.EMPTY)
                return []

        if self._held is not None:  # keep showing the logged tool until the second one is certain
            return []
        unsure = waited >= s.unsure_sec and steady and mean_conf >= 0.25
        if unsure:
            self._asked_at = t
        elif self._question_open and (waited < s.confirm_sec / 2 or t - self._last_hit > 0.3):
            return []  # neither a flicker nor lowering the tool may wipe the open question
        self.view = HandView(
            phase=HandPhase.UNSURE if unsure else HandPhase.LOOKING,
            class_id=best,
            confidence=mean_conf,
            progress=min(1.0, waited / needed),
            bbox=seen[-1].bbox,
            choices=ranked[:3] if unsure else [],
        )
        return []

    @property
    def _question_open(self) -> bool:
        return self.view.phase in (HandPhase.UNSURE, HandPhase.DIRECTION)

    def _confirm(
        self, cls: str, conf: float, box: Optional[Box], t: float, now: datetime, note: str
    ) -> List[ItemEvent]:
        away = t - self._last_seen.get(cls, -1e9)
        self._last_seen[cls] = t
        self._forget_taken_background(cls, t)
        self._held, self._held_box, self._held_seen = cls, box, t
        self._rest = None
        self._reset_evidence()
        if away < self.settings.same_tool_gap_sec:
            if self.view.phase == HandPhase.DIRECTION and self.view.class_id == cls:
                self.view.bbox = box  # still waiting for the answer
            else:
                self.view = HandView(phase=HandPhase.LOGGED, class_id=cls, confidence=conf, progress=1.0, bbox=box)
            return []
        event = self._log_or_ask(cls, conf, box, t, now, note)
        return [event] if event else []

    def _log_or_ask(
        self, cls: str, conf: float, box: Optional[Box], t: float, now: datetime, note: str
    ) -> Optional[ItemEvent]:
        kind, message = self._direction(cls)
        if kind is not None:
            event = self.record(cls, kind, now, note, conf, box)
            self.view = HandView(HandPhase.LOGGED, class_id=cls, confidence=conf, progress=1.0, bbox=box, event=event)
            return event
        out = len(self.units_out(cls))
        possible = [EventType.TAKEN] * (out < self.stock_of(cls)) + [EventType.RETURNED] * (out > 0)
        self._asked_at = t
        self.view = HandView(
            HandPhase.DIRECTION, class_id=cls, confidence=conf, progress=1.0, bbox=box, message=message, directions=possible
        )
        self._question_note = note
        return None

    @property
    def background_boxes(self) -> List[Box]:
        """Places where a tool has been lying since the background was learned."""
        return [item.bbox for item in self._background]

    def rests_in_background(self, box: Sequence[float]) -> bool:
        """True for a place where something was lying already, whatever it is."""
        return any(overlap(item.bbox, box)[0] >= 0.5 for item in self._background)

    # --- User corrections ------------------------------------------------------

    def choose(self, cls: str, t: float, now: datetime) -> Optional[ItemEvent]:
        """The user names the tool: used when the session is unsure or logged the wrong one.

        Returns None when the direction has to be asked as well (view.phase is then DIRECTION).
        """
        self._last_seen[cls] = t
        box = self.view.bbox
        self._held, self._held_box, self._held_seen = cls, box, t
        self._rest = None
        self._reset_evidence()
        return self._log_or_ask(cls, 1.0, box, t, now, MANUAL_NOTE)

    def answer(self, kind: Optional[EventType], now: datetime) -> Optional[ItemEvent]:
        """The user says whether the shown tool goes out or comes back; None logs nothing."""
        view = self.view
        if view.phase != HandPhase.DIRECTION or view.class_id is None:
            return None
        event = None
        if kind is not None:
            event = self.record(view.class_id, kind, now, self._question_note, view.confidence, view.bbox)
        self.view = HandView(
            HandPhase.LOGGED, class_id=view.class_id, confidence=view.confidence, progress=1.0, bbox=view.bbox, event=event
        )
        return event

    def undo(self, event: ItemEvent) -> None:
        """Take back the effect of an event on which units are out."""
        if event.event_type == EventType.TAKEN:
            self.borrowed = [b for b in self.borrowed if b.record_id != event.record_id]
        elif event.duration_sec is not None:
            unit = self._returned.pop(event.record_id, None) or BorrowRecord(
                event.record_id or uuid4().hex[:12], event.item_id,
                event.timestamp - timedelta(seconds=event.duration_sec), event.borrower,
            )
            self.borrowed = sorted([*self.borrowed, unit], key=lambda b: b.taken_at)
        if self.view.event is event:
            self.view.event = None
