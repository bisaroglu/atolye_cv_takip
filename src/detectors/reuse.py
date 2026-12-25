"""Skip naming what was named a moment ago: on a CPU every close-up costs 10 to 15 ms.

On a full bench most boxes show things that lie there all day. Their picture does not change, so the
answer of the classifier does not either. Only new or changed boxes are worth its time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

Rect = Tuple[float, float, float, float]
SAME_PLACE = 0.85  # IoU from which two boxes of different frames are the same place
THUMB = 24
# Mean difference of the brightness pattern (0 to 255). Camera noise averages out to less than 2.
SAME_LOOK = 5.0
MAX_AGE_SEC = 0.6  # a tool in the hand is looked at again after this time, however still it is held
MAX_AGE_BACKGROUND_SEC = 4.0
REFRESH_PER_FRAME = 1  # background boxes that are looked at again in one frame, oldest first


def _iou(a: Rect, b: Rect) -> float:
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h)


def _look(frame: np.ndarray, rect: Rect) -> np.ndarray:
    x, y, w, h = (int(round(v)) for v in rect)
    part = frame[max(0, y) : max(1, y + h), max(0, x) : max(1, x + w)]
    if part.size == 0:
        return np.zeros((THUMB, THUMB, 3), np.float32)
    return cv2.resize(part, (THUMB, THUMB), interpolation=cv2.INTER_AREA).astype(np.float32)


@dataclass
class _Known:
    rect: Rect
    look: np.ndarray
    probs: np.ndarray
    at: float  # when the classifier saw it


class AnswerMemory:
    """Answers of the classifier for places that still look the same."""

    def __init__(self) -> None:
        self._known: List[_Known] = []
        self._looks: List[np.ndarray] = []

    def recall(
        self, frame: np.ndarray, rects: Sequence[Rect], background: Sequence[Sequence[float]], t: float
    ) -> List[Optional[np.ndarray]]:
        """Remembered probabilities per box, or None for the boxes that have to be classified."""
        self._looks = [_look(frame, r) for r in rects]
        answers: List[Optional[np.ndarray]] = []
        old_background: List[Tuple[float, int]] = []
        for i, (rect, look) in enumerate(zip(rects, self._looks)):
            match = max(self._known, key=lambda k: _iou(k.rect, rect), default=None)
            answers.append(None)
            if match is None or _iou(match.rect, rect) < SAME_PLACE or not 0 <= t - match.at:
                continue
            if np.abs(match.look - look).mean() >= SAME_LOOK:
                continue
            resting = any(_iou(tuple(b), rect) >= SAME_PLACE for b in background)
            if t - match.at < (MAX_AGE_BACKGROUND_SEC if resting else MAX_AGE_SEC):
                answers[i] = match.probs
            elif resting:
                answers[i] = match.probs
                old_background.append((match.at, i))
        for _, i in sorted(old_background)[:REFRESH_PER_FRAME]:
            answers[i] = None
        return answers

    def store(self, rects: Sequence[Rect], answers: Sequence[Optional[np.ndarray]], fresh: np.ndarray, t: float) -> np.ndarray:
        """Remember this frame. Returns the probabilities of all boxes, with `fresh` filled into the gaps."""
        known, new = [], iter(fresh)
        for rect, look, answer in zip(rects, self._looks, answers):
            if answer is None:
                known.append(_Known(rect, look, next(new), t))
            else:  # keep the look the answer was given for, so that slow changes add up and are noticed
                before = max(self._known, key=lambda k: _iou(k.rect, rect))
                known.append(_Known(before.rect, before.look, answer, before.at))
        self._known = known
        return np.stack([k.probs for k in known]) if known else fresh
