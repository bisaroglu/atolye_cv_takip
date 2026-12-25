"""Short tones for "taken", "returned" and "not sure", so that nobody has to look at the screen.

Uses winsound, which is part of Python on Windows. On other systems the same calls do nothing.
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import Callable, Dict, Optional, Sequence, Tuple

from src.models import EventType

try:
    import winsound
except ImportError:  # not Windows
    winsound = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

Tone = Tuple[int, int]  # frequency in Hz, duration in ms
UNSURE = "UNSURE"
# Rising = goes out, falling = comes back, two equal low tones = please look at the screen
TONES: Dict[str, Sequence[Tone]] = {
    EventType.TAKEN.value: ((784, 90), (1175, 140)),
    EventType.RETURNED.value: ((1175, 90), (784, 140)),
    UNSURE: ((440, 120), (440, 120)),
}


def available() -> bool:
    return winsound is not None


def _windows_beep(frequency: int, duration_ms: int) -> None:
    winsound.Beep(frequency, duration_ms)


class SoundPlayer:
    """Plays tones on its own thread, because winsound.Beep blocks until the tone has ended."""

    def __init__(self, enabled: bool = True, beep: Optional[Callable[[int, int], None]] = None) -> None:
        self.enabled = enabled
        self._beep = beep or (_windows_beep if available() else None)
        self._waiting: "queue.Queue[Optional[str]]" = queue.Queue(maxsize=3)  # late tones would only confuse
        self._thread: Optional[threading.Thread] = None

    def play(self, name: str) -> None:
        """Queue a tone (an EventType value or UNSURE) and return at once."""
        if not self.enabled or self._beep is None or name not in TONES:
            return
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="Ses", daemon=True)
            self._thread.start()
        try:
            self._waiting.put_nowait(name)
        except queue.Full:
            pass

    def _run(self) -> None:
        while True:
            name = self._waiting.get()
            if name is None:
                return
            for frequency, duration in TONES[name]:
                try:
                    self._beep(frequency, duration)
                except Exception as exc:  # no sound device: stay silent, the app goes on
                    logger.warning("Ses çalınamadı: %s", exc)
                    break

    def close(self) -> None:
        if self._thread is not None:
            self._waiting.put(None)
            self._thread.join(timeout=1.0)
            self._thread = None
