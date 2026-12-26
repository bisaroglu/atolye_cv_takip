"""Decides which tools are shown to the camera and when to log them.

One detection frame proves nothing: a turned or half-covered tool can look like another one
for a moment. A tool is only logged after the model has agreed with itself for a while. When it
cannot, the session asks the user instead of guessing.

Any number of tools can be in view. Each one is followed on its own (`_Track`), with its own evidence,
its own log entry and its own question.

Rules:
- Things already in view when monitoring starts are background and never logged.
- First confirmed showing of a tool logs ALINDI, the next showing logs GERI_KONDU. With several units
  of a tool in stock that rule is not enough, so the direction can be fixed (Alış / İade), follows the
  selected person, or is asked for.
- Units of the same tool shown together go the same way. A tool of which only one exists cannot be in
  view twice, so the second one is asked about.
- A tool has to leave the view before it can be logged again. Putting it down in view is not enough.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple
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
    RESTING = "RESTING"  # has been lying there since the background was learned; never logged


QUESTIONS = (HandPhase.UNSURE, HandPhase.DIRECTION)  # the session waits for the user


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
    """What the UI shows about one tool, or about the whole scene when there is none."""

    phase: HandPhase = HandPhase.LEARNING
    class_id: Optional[str] = None
    confidence: float = 0.0
    progress: float = 0.0
    bbox: Optional[Box] = None
    choices: List[str] = field(default_factory=list)
    event: Optional[ItemEvent] = None
    message: str = ""
    directions: List[EventType] = field(default_factory=list)  # possible answers in phase DIRECTION
    track_id: int = 0  # stays the same while the tool is in view; 0: no particular tool


@dataclass
class _Still:
    """Object that belongs to the background."""

    class_id: str
    bbox: Box
    last_seen: float
    conf: float = 0.0
    view: Optional[HandView] = None  # set for a tool that was logged and then put down in view


@dataclass
class _Observation:
    """One object in one frame: the names it could have, with their confidence."""

    t: float
    scores: Dict[str, float]
    bbox: Optional[Box]
    shared: bool = False  # mostly the same place as another object, one within the outline of the other

    @property
    def best(self) -> str:
        return max(self.scores, key=lambda c: self.scores[c])


@dataclass
class _Track:
    """One tool in view, followed from frame to frame."""

    view: HandView
    since: float  # start of the evidence
    seen: float  # last time it was in view
    bbox: Optional[Box]
    window: Deque[_Observation] = field(default_factory=deque)
    name: Optional[str] = None  # the tool, once that is certain
    also: Set[str] = field(default_factory=set)  # names the model gives it although the user said otherwise
    doubtful: bool = False  # may be another tool that is misread, so it needs twice the evidence
    part: bool = False  # seems to be a part of a tool beside it; only the user can say otherwise
    rest: Optional[Tuple[Box, float]] = None  # where and since when it lies still
    changed: float = 0.0  # when it was logged or the question came up
    asked_at: float = -1e9  # last time the question was still true
    note: str = HAND_NOTE

    @property
    def id(self) -> int:
        return self.view.track_id

    @property
    def strength(self) -> float:
        return sum(max(o.scores.values(), default=0.0) for o in self.window) / max(1, len(self.window))

    @property
    def asking(self) -> bool:
        return self.view.phase in QUESTIONS

    def is_called(self, cls: str) -> bool:
        return cls == self.name or cls in self.also

    def fits(self, obj: _Observation) -> bool:
        """The object can be this tool, though another name may look a little more likely right now."""
        return any(self.is_called(cls) and conf >= 0.3 * obj.scores[obj.best] for cls, conf in obj.scores.items())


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
        self.view = HandView()  # the tool that needs attention most
        self.views: List[HandView] = []  # everything in view, and questions that are still open
        self._start: Optional[float] = None
        self._background: List[_Still] = []
        self._tracks: List[_Track] = []
        self._last_id = 0
        self._now = 0.0
        self._before = 0.0  # time of the frame before this one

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

    def _direction(self, cls: str, beside: Optional[EventType] = None) -> Tuple[Optional[EventType], str]:
        """Whether showing this tool takes or returns a unit; None and the reason if that is not clear.

        `beside` is what was logged for another unit of the same tool that is still in view.
        """
        out, stock = self.units_out(cls), self.stock_of(cls)
        if self.mode == TransactionMode.TAKE:
            if len(out) < stock:
                return EventType.TAKEN, ""
            return None, f"Kayda göre hepsi zaten dışarıda ({len(out)} / {stock})."
        if self.mode == TransactionMode.RETURN:
            return (EventType.RETURNED, "") if out else (None, "Bu alet kayıtlarda dışarıda görünmüyor.")
        if beside == EventType.TAKEN and len(out) < stock or beside == EventType.RETURNED and out:
            return beside, ""
        if beside is not None:
            return None, f"Aynı aletten bir tane daha ekranda, ama kayda göre {len(out)} / {stock} dışarıda."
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
        self._before, self._now = self._now, t
        if self._start is None:
            self._start = t
        dets = [(str(d["class_name"]), float(d["conf"]), tuple(d["bbox"])) for d in detections]

        if t - self._start < s.learn_sec:
            for cls, conf, box in dets:
                self._remember_background(cls, box, t, conf)
            self._show(t)
            self.view = HandView(phase=HandPhase.LEARNING, progress=(t - self._start) / max(1e-6, s.learn_sec))
            return []

        objects = self._objects([d for d in dets if not self._is_background(d, t)], t)
        self._follow(objects, t)
        events: List[ItemEvent] = []
        for track in list(self._tracks):
            if track in self._tracks:  # another one may have replaced it
                event = self._decide(track, objects, t, now)
                if event is not None:
                    events.append(event)
        self._tracks = [track for track in self._tracks if not self._is_over(track, t)]
        self._show(t)
        return events

    # Background

    def _remember_background(
        self, cls: str, box: Box, t: float, conf: float = 0.0, view: Optional[HandView] = None
    ) -> None:
        for item in self._background:
            if item.class_id == cls and overlap(item.bbox, box)[0] >= 0.5:
                item.bbox, item.last_seen, item.conf, item.view = box, t, max(item.conf, conf), view or item.view
                return
        self._background.append(_Still(cls, box, t, conf, view))

    def _is_background(self, det: Tuple[str, float, Box], t: float) -> bool:
        cls, conf, box = det
        for item in self._background:
            iou = overlap(item.bbox, box)[0]
            if item.class_id == cls and iou >= 0.5:
                item.last_seen = t
                item.conf += 0.2 * (conf - item.conf)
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

    def _settle(self, objects: List[_Observation], t: float) -> None:
        """After a camera move everything has shifted: learn the new places."""
        for obj in objects:
            moved = [cls for cls in obj.scores if self._was_background(cls, t)]
            for cls in moved:
                old = next((b for b in self._background if b.class_id == cls and b.view and t - b.last_seen >= 0.5), None)
                if old is not None:
                    old.bbox, old.last_seen = obj.bbox, t
                else:
                    self._remember_background(cls, obj.bbox, t, obj.scores[cls])
            if moved:
                self._tracks = [k for k in self._tracks if k.name or k.bbox != obj.bbox]

    def _pick_up(self, cls: str, t: float) -> Optional[HandView]:
        """A background tool that was picked up leaves its place empty; learn that.

        Returns what was logged for it if it had been put down in view a moment ago.
        """
        taken = [b for b in self._background if b.class_id == cls and t - b.last_seen >= 1.0]
        self._background = [b for b in self._background if b not in taken]
        recent = [b.view for b in taken if b.view and t - b.last_seen < self.settings.same_tool_gap_sec]
        return recent[0] if recent else None

    # Following

    @staticmethod
    def _objects(dets: List[Tuple[str, float, Box]], t: float) -> List[_Observation]:
        """One entry per thing in the frame: the detector lists a box once for every name it could have."""
        found: List[_Observation] = []
        for cls, conf, box in sorted(dets, key=lambda d: -d[1]):
            for obj in found:
                iou, inside = overlap(obj.bbox, box)
                if iou >= 0.6 or inside >= 0.6 and cls == obj.best:
                    obj.scores[cls] = max(conf, obj.scores.get(cls, 0.0))
                    break
            else:
                found.append(_Observation(t, {cls: conf}, box))
        for obj in found:
            obj.shared = any(overlap(other.bbox, obj.bbox)[1] >= 0.7 for other in found if other is not obj)
        return found

    def _is_lost(self, track: _Track, t: float) -> bool:
        # On a very slow computer more time than that passes between two frames
        return track.bbox is None or t - track.seen >= self.settings.clear_sec and track.seen < self._before

    @staticmethod
    def _affinity(track: _Track, obj: _Observation) -> float:
        """How well an object of this frame continues a track; 0 if it cannot be the same tool."""
        iou, inside = overlap(track.bbox, obj.bbox)
        if track.name is not None:
            if iou > 0 and track.fits(obj):
                return 3 + iou
            if track.is_called(obj.best):
                return 1.5
            return 1 + iou if inside >= 0.5 else 0.0  # same place, other name: misread for a moment
        if iou > 0.2:
            return 2 + iou
        (ax, ay, aw, ah), (bx, by, bw, bh) = track.bbox, obj.bbox
        away = max(abs(ax + aw / 2 - bx - bw / 2) / max(aw, bw), abs(ay + ah / 2 - by - bh / 2) / max(ah, bh))
        known = next((o.best for o in reversed(track.window) if o.scores), None)
        # Moved fast between two frames. Another name does not rule that out: a doubtful tool changes names
        return max(0.0, 1 - away / 1.5) * (1.0 if known == obj.best else 0.5)

    def _follow(self, objects: List[_Observation], t: float) -> None:
        """Hand every object of this frame to the track it continues, or start a new one."""
        live = [track for track in self._tracks if not self._is_lost(track, t)]
        pairs = [(self._affinity(track, obj), i, j) for i, track in enumerate(live) for j, obj in enumerate(objects)]
        given: Dict[int, _Observation] = {}
        left = set(range(len(objects)))
        for fit, i, j in sorted(pairs, key=lambda p: -p[0]):
            if fit > 0 and i not in given and j in left:
                given[i] = objects[j]
                left.discard(j)
        for i, track in enumerate(live):
            self._see(track, given.get(i), t)
        unseen = [k for k in live if k.name and k.seen < t]
        for j in sorted(left):
            obj = objects[j]
            self._last_id += 1
            track = _Track(HandView(HandPhase.LOOKING, obj.best, track_id=self._last_id), t, t, obj.bbox)
            # Lowering one tool while raising the next is easy to confuse with misreading the first
            track.doubtful = bool(unseen) or any(k.name and overlap(k.bbox, obj.bbox)[1] >= 0.5 for k in live)
            self._see(track, obj, t)
            self._tracks.append(track)

    def _see(self, track: _Track, obj: Optional[_Observation], t: float) -> None:
        s = self.settings
        if track.name is None:
            track.window.append(obj or _Observation(t, {}, None))
            # Slow computers check only 2-3 frames a second; keep enough of them to reach min_hits
            while len(track.window) > s.min_hits + 2 and t - track.window[0].t > max(s.confirm_sec, 1.5):
                track.window.popleft()
        if obj is None or track.name is not None and not track.fits(obj):
            return
        track.bbox, track.seen = obj.bbox, t
        if track.rest is None or overlap(track.rest[0], obj.bbox)[0] < 0.92:
            track.rest = (obj.bbox, t)

    def _is_over(self, track: _Track, t: float) -> bool:
        if not self._is_lost(track, t):
            return False
        if track.asking and t - track.asked_at < self.settings.ask_sec:
            return False
        return track.name is None or t - track.seen >= self.settings.same_tool_gap_sec

    # Deciding

    def _decide(self, track: _Track, objects: List[_Observation], t: float, now: datetime) -> Optional[ItemEvent]:
        s = self.settings
        if self._is_lost(track, t):
            return None
        still = t - track.rest[1] if track.rest else 0.0
        if track.name is not None:
            if track.asking:
                track.asked_at = track.seen
            if still >= s.put_down_sec and track.seen == t and not (track.asking and t - track.changed < s.ask_sec):
                # Put down in view: its place is background from now on. A question nobody answers is
                # dropped, so picking the tool up again brings it back
                view = None if track.asking else track.view
                self._remember_background(track.name, track.bbox, t, track.view.confidence, view)
                self._tracks.remove(track)
            return None

        hits = [o for o in track.window if o.scores]
        totals: Dict[str, float] = {}
        for o in hits:
            for cls, conf in o.scores.items():
                totals[cls] = totals.get(cls, 0.0) + conf
        ranked = sorted(totals, key=lambda c: -totals[c])
        best = ranked[0]
        mean_conf = totals[best] / len(hits)
        share = totals[best] / sum(totals.values())
        waited = t - track.since
        needed = s.confirm_sec * (2.0 if track.doubtful else 1.0)
        steady = len(hits) >= s.min_hits and len(hits) / len(track.window) >= s.min_hit_ratio
        certain = track.seen == t and waited >= needed and steady and mean_conf >= s.min_conf and share >= s.min_share
        unsure = waited >= max(s.unsure_sec, needed) and steady and mean_conf >= 0.25

        if (certain or unsure) and self._only_shifted(best, hits, t):
            if waited >= s.settle_sec:
                self._settle(objects, t)
            return None
        twin = self._twin(track, best, t)
        if twin is not None and self.stock_of(best) == 1:
            if twin.bbox is not None and overlap(twin.bbox, track.bbox)[1] >= 0.5:
                return None  # a part of the same tool
            certain = False
        if track.part or self._gives_way(track, hits, t):
            track.part = track.part or certain
            unsure, certain = track.part, False
        if certain:
            return self._confirm(track, best, mean_conf, t, now)

        if unsure:
            if track.view.phase != HandPhase.UNSURE:
                track.changed = t
                self._drop_question(set(ranked[:3]), track, t)
            elif still >= s.put_down_sec and t - track.changed >= s.ask_sec:
                for cls in ranked[:3]:  # nobody answers and it just lies there
                    self._remember_background(cls, track.bbox, t, totals[cls] / len(hits))
                self._tracks.remove(track)
                return None
            track.asked_at = t
        elif track.asking:
            return None  # a flicker may not wipe the open question
        track.view = HandView(
            phase=HandPhase.UNSURE if unsure else HandPhase.LOOKING,
            class_id=best,
            confidence=mean_conf,
            progress=min(1.0, waited / needed),
            choices=ranked[:3] if unsure else [],
            message=f"{display_name(best)} zaten ekranda. Bu hangisi?" if unsure and twin is not None else "",
            track_id=track.id,
        )
        return None

    def _gives_way(self, track: _Track, hits: List[_Observation], t: float) -> bool:
        """True for the weaker of two objects in the same place: mostly a part of a tool with a name of
        its own, sometimes really a second tool. Only the user can tell."""
        often = sum(o.shared for o in hits) >= 0.4 * len(hits)
        for other in self._tracks:
            if other is track or self._is_lost(other, t):
                continue
            if overlap(other.bbox, track.bbox)[1] >= (0.01 if often else 0.7):
                if other.name is not None or other.strength > track.strength:
                    return True
        return False

    def _twin(self, track: Optional[_Track], cls: str, t: float) -> Optional[HandView]:
        """Another tool in view that was logged under this name."""
        for other in self._tracks:
            if other is not track and other.name == cls and not self._is_lost(other, t) and other.view.event:
                return replace(other.view, bbox=other.bbox)
        for item in self._background:
            if item.class_id == cls and item.view and item.view.event and t - item.last_seen < self.settings.clear_sec:
                return replace(item.view, bbox=item.bbox)
        return None

    def _drop_question(self, names: Set[str], track: _Track, t: float) -> None:
        """The tool of an open question is shown again: the new look at it counts."""
        self._tracks = [
            k for k in self._tracks
            if k is track or k.view.phase != HandPhase.UNSURE or not self._is_lost(k, t) or not names & set(k.view.choices)
        ]

    def _confirm(self, track: _Track, cls: str, conf: float, t: float, now: datetime) -> Optional[ItemEvent]:
        track.name, track.changed, track.rest = cls, t, None
        self._drop_question({cls}, track, t)
        before = self._pick_up(cls, t)
        for other in self._tracks:
            if other is not track and other.name and other.is_called(cls) and self._is_lost(other, t):
                if t - other.seen < self.settings.same_tool_gap_sec:
                    before, track.name, track.also, track.note = other.view, other.name, other.also, other.note
                    track.asked_at = other.asked_at
                self._tracks.remove(other)
                break
        if before is not None:  # gone for a moment only: still the same showing
            if before.class_id != track.name:  # the user gave it another name than the model does
                track.name, track.also = before.class_id, track.also | {cls}
            track.view = replace(before, track_id=track.id)
            return None
        return self._log_or_ask(track, cls, conf, t, now, HAND_NOTE)

    def _log_or_ask(
        self, track: _Track, cls: str, conf: float, t: float, now: datetime, note: str
    ) -> Optional[ItemEvent]:
        twin = self._twin(track, cls, t) if track.bbox is not None else None
        kind, message = self._direction(cls, twin.event.event_type if twin is not None else None)
        track.changed = t
        view = HandView(HandPhase.LOGGED, cls, conf, 1.0, message=message, track_id=track.id)
        if kind is not None:
            view.event = self.record(cls, kind, now, note, conf, track.bbox)
        else:
            out = len(self.units_out(cls))
            view.phase = HandPhase.DIRECTION
            view.directions = [EventType.TAKEN] * (out < self.stock_of(cls)) + [EventType.RETURNED] * (out > 0)
            track.asked_at, track.note = t, note
        track.view = view
        return view.event

    # Showing

    def _show(self, t: float) -> None:
        """Refresh `views` and `view` from what is known now."""
        shown: List[HandView] = []
        order: List[Tuple[Tuple[int, float], HandView]] = []
        for track in self._tracks:
            lost = self._is_lost(track, t)
            if lost and not track.asking and track.bbox is not None:
                continue
            if track.view.phase == HandPhase.LOOKING and (t - track.since < 0.25 or track.view.confidence < 0.25):
                continue  # most weak guesses are gone in the next frame
            view = replace(track.view, bbox=track.bbox if t - track.seen < 0.3 else None)
            shown.append(view)
            if track.asking and not lost:
                order.append(((3, -track.changed), view))  # the question that has been open longest
            else:
                order.append(((1, track.since) if view.phase == HandPhase.LOOKING else (2, track.changed), view))
        self.view = max(order, key=lambda o: o[0])[1] if order else HandView(phase=HandPhase.EMPTY)

        places: List[Box] = []
        for item in sorted(self._background, key=lambda b: (b.view is None, -b.conf)):
            if t - item.last_seen >= 0.7 or not item.view and item.conf < 0.35:
                continue
            if any(overlap(place, item.bbox)[0] >= 0.5 for place in places):
                continue  # the same thing under a less likely name
            places.append(item.bbox)
            resting = HandView(HandPhase.RESTING, item.class_id, item.conf)
            shown.append(replace(item.view or resting, bbox=item.bbox))
        self.views = shown

    @property
    def background_boxes(self) -> List[Box]:
        """Places where a tool has been lying since the background was learned."""
        return [item.bbox for item in self._background]

    def follows(self, box: Sequence[float]) -> bool:
        """True for a place where a tool is being followed, even if it is too early to show it."""
        return any(not self._is_lost(k, self._now) and overlap(k.bbox, box)[1] >= 0.5 for k in self._tracks)

    def rests_in_background(self, box: Sequence[float]) -> bool:
        """True for a place where something was lying already, whatever it is."""
        return any(overlap(item.bbox, box)[0] >= 0.5 for item in self._background)

    # --- User corrections ------------------------------------------------------

    def choose(self, cls: str, t: float, now: datetime, track_id: Optional[int] = None) -> Optional[ItemEvent]:
        """The user names a tool: used when the session is unsure, logged the wrong one or saw nothing.

        `track_id` is the tool meant, 0 for one that is not followed. Without it, it is the one the session
        is asking about or looking at.
        Returns None when the direction has to be asked as well (view.phase is then DIRECTION).
        """
        if track_id is None and self.view.phase in (*QUESTIONS, HandPhase.LOOKING):
            track_id = self.view.track_id
        track = next((k for k in self._tracks if k.id == track_id), None) if track_id else None
        put_down = next((b for b in self._background if b.view and b.view.track_id == track_id), None)
        if track is None:
            self._last_id += 1
            track = _Track(HandView(track_id=self._last_id), t, t, None)
            self._tracks.append(track)
        else:
            if not self._is_lost(track, t):
                track.also |= {track.name or track.view.class_id or cls, *track.view.choices[:1]} - {cls}
            track.seen = t
        track.name, track.rest = cls, None
        event = self._log_or_ask(track, cls, 1.0, t, now, MANUAL_NOTE)
        if put_down is not None:
            put_down.view = track.view if event else None
            if event:
                self._tracks.remove(track)
        self._show(t)
        return event

    def track_of(self, event: ItemEvent) -> Optional[int]:
        """The tool in view this event was logged for; None once it has left."""
        known = [k.view for k in self._tracks] + [b.view for b in self._background if b.view]
        return next((view.track_id for view in known if view.event is event), None)

    def answer(self, kind: Optional[EventType], now: datetime, track_id: Optional[int] = None) -> Optional[ItemEvent]:
        """The user says whether a tool goes out or comes back; None logs nothing."""
        wanted = track_id or self.view.track_id
        track = next((k for k in self._tracks if k.id == wanted and k.view.phase == HandPhase.DIRECTION), None)
        if track is None or track.name is None:
            return None
        event = None
        if kind is not None:
            event = self.record(track.name, kind, now, track.note, track.view.confidence, track.bbox)
        track.view = HandView(HandPhase.LOGGED, track.name, track.view.confidence, 1.0, event=event, track_id=track.id)
        self._show(self._now)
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
        known = [k.view for k in self._tracks] + [b.view for b in self._background if b.view]
        for view in (self.view, *self.views, *known):
            if view.event is event:
                view.event = None
