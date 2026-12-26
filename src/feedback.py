"""Pictures of the moments the user had to correct the app, kept as training data.

Every correction ("Yanlış alet", a choice after "Emin değilim", "Elle kaydet") says which tool was
really in the picture. A few close-ups of that showing go to data/feedback_captures/<class_id>/, each
with a JSON file beside it. scripts/finetune_from_feedback.py teaches them to the classifier.

The pictures stay on this computer. They show the tool and the hand around it, never a person's name.
"""

from __future__ import annotations

import json
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from src.detectors.tool_classifier import crop_square
from src.handheld import HandheldSession, HandPhase, HandView
from src.models import ItemEvent
from src.paths import resolve_path
from src.tool_catalog import CLASS_NAMES

logger = logging.getLogger(__name__)

Box = Tuple[int, int, int, int]
CAPTURE_DIR = "data/feedback_captures"
CAPTURE_MARGIN = 1.15  # a little more than the classifier looks at, so that training can shift the cut-out
CAPTURE_SIZE = 320
PER_CORRECTION = 4  # pictures of one showing look alike; more would only add weight
MAX_PER_CLASS = 400


@dataclass(frozen=True)
class CloseUp:
    """One view of the tool in the hand, cut from the camera frame before anything was drawn on it."""

    image: np.ndarray
    bbox: Box
    frame_size: Tuple[int, int]
    at: float  # session time in seconds
    guesses: Tuple[Tuple[str, float], ...] = ()  # what the app thought, best first


def close_up(frame: np.ndarray, bbox: Sequence[float], at: float, guesses: Sequence[Tuple[str, float]] = ()) -> CloseUp:
    x, y, w, h = (int(round(v)) for v in bbox)
    image = crop_square(frame, (x + w / 2, y + h / 2), CAPTURE_MARGIN * max(w, h), CAPTURE_SIZE)
    return CloseUp(image, (x, y, w, h), (frame.shape[1], frame.shape[0]), at, tuple(guesses))


@dataclass
class Showing:
    """Close-ups of one showing, at most one every `gap_sec` and spread over its whole length."""

    gap_sec: float = 0.3
    views: Deque[CloseUp] = field(default_factory=lambda: deque(maxlen=16))

    def due(self, at: float) -> bool:
        return not self.views or at - self.views[-1].at >= self.gap_sec

    def add(self, view: CloseUp) -> None:
        self.views.append(view)

    def best(self, count: int = PER_CORRECTION) -> List[CloseUp]:
        """The sharpest view of each of `count` equal stretches of the showing."""
        views = list(self.views)
        parts = [part for part in np.array_split(np.arange(len(views)), min(count, len(views)) or 1) if len(part)]
        return [views[max(part, key=lambda i: _sharpness(views[i].image))] for part in parts]


class ShowingRecorder:
    """Follows the session and keeps close-ups, so that a later click can save the right pictures.

    The click comes seconds after the fact: the tool may be lowered or other ones be shown by then.
    """

    MISSED_CONF = 0.3  # a place the first stage is this sure about, though it got no tool name
    MISSED_SEC = 3.0
    KEPT_EVENTS = 8  # several tools can be logged at once, and any of them can be corrected

    def __init__(self) -> None:
        self._showings: Dict[int, Showing] = {}  # track id -> what was seen of that tool
        self._events: Deque[Tuple[ItemEvent, Showing]] = deque(maxlen=self.KEPT_EVENTS)
        self._missed = Showing()
        self._view = HandView()
        self._now = 0.0

    def watch(
        self, frame: np.ndarray, session: HandheldSession, detections: Sequence[Dict[str, Any]],
        boxes: Sequence[Tuple[Box, float]], events: Sequence[ItemEvent], t: float,
    ) -> None:
        """Call once per analysed frame, after session.update()."""
        self._view, self._now = session.view, t
        views = {v.track_id: v for v in session.views if v.track_id}
        self._showings = {i: showing for i, showing in self._showings.items() if i in views}
        for track_id, view in views.items():
            if view.bbox is not None and any(tuple(b) == tuple(view.bbox) for b, _ in boxes):
                showing = self._showings.setdefault(track_id, Showing())
                if showing.due(t):
                    showing.add(close_up(frame, view.bbox, t, guesses_of(detections, view.bbox)))
        for event in events:
            showing = next((self._showings.get(i) for i, view in views.items() if view.event is event), None)
            self._events.append((event, showing or Showing()))  # goes on growing while the tool is in view

        places = [
            b for b, conf in boxes
            if conf >= self.MISSED_CONF and not session.rests_in_background(b) and not session.follows(b)
        ]
        if len(places) == 1 and self._view.phase != HandPhase.LEARNING and self._missed.due(t):
            self._missed.add(close_up(frame, places[0], t))

    def of_event(self, event: Optional[ItemEvent]) -> List[CloseUp]:
        """Views of the showing that led to this event."""
        return next((showing.best() for known, showing in self._events if known is event and showing.views), [])

    def of_question(self, track_id: Optional[int] = None) -> List[CloseUp]:
        """Views of a tool the app is asking about; without a number, of the one on the card."""
        showing = self._showings.get(track_id or self._view.track_id)
        return showing.best() if showing else []

    def in_view(self) -> List[CloseUp]:
        """Views of the tool that is held up right now and not logged yet, even if it was not recognised."""
        if self._view.phase in (HandPhase.LOOKING, HandPhase.UNSURE):
            return self.of_question()
        recent = Showing(views=deque(v for v in self._missed.views if self._now - v.at <= self.MISSED_SEC))
        return recent.best() if recent.views else []

    def remember(self, event: ItemEvent, views: Sequence[CloseUp]) -> None:
        """Tie views to an event the user made by hand, in case that is corrected as well."""
        self._events.append((event, Showing(views=deque(views))))


def _sharpness(image: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())


class FeedbackStore:
    def __init__(self, folder: Union[str, Path] = CAPTURE_DIR) -> None:
        self.folder = resolve_path(folder)

    def save(
        self, class_id: str, views: Sequence[CloseUp], reason: str, logged_as: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> List[Path]:
        """Write the pictures of one correction. A failure is only logged: it must never stop the shop."""
        if class_id not in CLASS_NAMES:
            raise ValueError(f"Bilinmeyen alet: {class_id}")
        now = now or datetime.now()
        target = self.folder / class_id
        saved: List[Path] = []
        try:
            target.mkdir(parents=True, exist_ok=True)
            room = MAX_PER_CLASS - sum(1 for _ in target.glob("*.jpg"))
            if room < len(views):
                logger.warning("%s için yeterince resim var, yenisi eklenmedi.", class_id)
                return []
            showing = f"{now:%Y%m%d_%H%M%S_%f}"[:-3]
            for i, view in enumerate(views):
                path = target / f"{showing}_{i}.jpg"
                ok, data = cv2.imencode(".jpg", view.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if not ok:
                    continue
                path.write_bytes(data.tobytes())
                saved.append(path)
                about = {
                    "class_id": class_id,
                    "logged_as": logged_as,
                    "reason": reason,
                    "showing": showing,
                    "timestamp": now.isoformat(timespec="seconds"),
                    "guesses": [{"class_id": c, "conf": round(float(p), 4)} for c, p in view.guesses],
                    "bbox": list(view.bbox),
                    "frame_size": list(view.frame_size),
                    "margin": CAPTURE_MARGIN,
                }
                path.with_suffix(".json").write_text(json.dumps(about, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            logger.warning("Geri bildirim resmi yazılamadı: %s", exc)
        return saved

    @staticmethod
    def discard(paths: Sequence[Path]) -> None:
        """Remove pictures of a correction that the user took back."""
        for path in paths:
            for file in (path, path.with_suffix(".json")):
                try:
                    file.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("Geri bildirim resmi silinemedi: %s", exc)

    def count(self) -> Dict[str, int]:
        """class_id -> number of pictures."""
        if not self.folder.is_dir():
            return {}
        found = {d.name: sum(1 for _ in d.glob("*.jpg")) for d in sorted(self.folder.iterdir()) if d.name in CLASS_NAMES}
        return {name: n for name, n in found.items() if n}


def guesses_of(detections: Sequence[Dict[str, Any]], bbox: Sequence[float]) -> List[Tuple[str, float]]:
    """Names the detector gave to one box, best first."""
    here = [(str(d["class_name"]), float(d["conf"])) for d in detections if tuple(d["bbox"]) == tuple(bbox)]
    return sorted(here, key=lambda g: -g[1])[:3]
