"""Unified video/camera capture stream supporting webcam, file, RTSP, and HTTP/MJPEG."""

from __future__ import annotations

import logging
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# A real camera never delivers exactly the same picture twice, because of sensor noise. A few equal frames
# are normal for compressed streams of a quiet scene; this many seconds of them mean that it hangs.
FROZEN_SEC = 5.0
MAX_FROZEN_SEC = 60.0
FIRST_FRAME_SEC = 3.0  # a webcam that opens but gives no picture for this long is tried another way


@dataclass
class StreamStats:
    """Runtime statistics for a CameraStream instance."""

    fps: float
    connected: bool
    source: str
    frame_count: int
    reconnect_count: int
    resolution: Tuple[int, int]
    is_file: bool
    frozen: bool = False  # the source is connected but repeats the same picture


class FreezeDetector:
    """Notices a live stream that keeps sending one and the same frame."""

    def __init__(self, frozen_sec: float = FROZEN_SEC) -> None:
        self.frozen = False
        self._first_limit = self._limit = frozen_sec
        self._last: Optional[np.ndarray] = None
        self._since = 0.0

    def update(self, frame: np.ndarray, now: float) -> bool:
        """True when it is time to reconnect: the picture has been exactly the same for too long.

        `frozen` stays set until the picture changes. If it does not change after reconnecting either, it
        may simply be a still image, so the next reconnect comes later each time.
        """
        last = self._last
        same = (
            last is not None
            and last.shape == frame.shape
            and np.array_equal(last[::16, ::16], frame[::16, ::16])  # settles it for nearly every frame
            and np.array_equal(last, frame)
        )
        if not same:
            self._last, self._since = frame, now
            self.frozen, self._limit = False, self._first_limit
        elif now - self._since >= self._limit:
            self.frozen, self._since = True, now
            self._limit = min(self._limit * 2, MAX_FROZEN_SEC)
            return True
        return False


def webcam_backends() -> List[int]:
    """Ways to open a webcam, in the order to try. On Windows the default one (Media Foundation) fails or
    stays black with some cameras that work through DirectShow."""
    return [cv2.CAP_ANY, cv2.CAP_DSHOW] if sys.platform.startswith("win") else [cv2.CAP_ANY]


def _parse_source(source: Union[str, int]) -> Tuple[Union[str, int], str, bool]:
    """Detect source kind: webcam, rtsp, http, http_snapshot, or file."""
    if isinstance(source, int):
        return source, "webcam", False

    raw = str(source).strip()
    if raw.isdigit():
        return int(raw), "webcam", False

    lower = raw.lower()
    if lower.startswith(("rtsp://", "rtsps://")):
        return raw, "rtsp", False

    if lower.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(raw)
        if parsed.path.lower().endswith("/shot.jpg") or "shot.jpg" in lower:
            return raw, "http_snapshot", False
        return raw, "http", False

    return raw, "file", True


def _derive_snapshot_url(http_url: str) -> str:
    """Convert an IP Webcam stream URL (e.g. /video) to its /shot.jpg fallback URL."""
    parsed = urllib.parse.urlparse(http_url)
    path = parsed.path or ""
    if path.lower().endswith("/shot.jpg"):
        return http_url
    if path.lower().endswith(("/video", "/videofeed", "/mjpeg", "/mjpegfeed")):
        base_path = path.rsplit("/", 1)[0]
        new_path = f"{base_path}/shot.jpg"
    elif path in ("", "/"):
        new_path = "/shot.jpg"
    else:
        new_path = path.rstrip("/") + "/shot.jpg"
    return urllib.parse.urlunparse((parsed.scheme, parsed.netloc, new_path, "", "", ""))


class CameraStream:
    """Unified camera/video reader with deterministic file mode and threaded live reconnect."""

    def __init__(
        self,
        source: Union[str, int],
        target_fps: float = 15.0,
        loop_video: bool = False,
        resize_to: Optional[Tuple[int, int]] = None,
        realtime_file: bool = True,
        reconnect_delay: float = 0.5,
        max_reconnect_delay: float = 5.0,
        request_timeout: float = 3.0,
        frozen_sec: float = FROZEN_SEC,
    ) -> None:
        self._raw_source = source
        self._source, self._source_type, self._is_file = _parse_source(source)
        self.target_fps = float(target_fps) if target_fps and target_fps > 0 else 15.0
        self.loop_video = bool(loop_video)
        self.resize_to = (int(resize_to[0]), int(resize_to[1])) if resize_to is not None else None
        self.realtime_file = bool(realtime_file)
        self._reconnect_delay = float(max(0.05, reconnect_delay))
        self._max_reconnect_delay = float(max(self._reconnect_delay, max_reconnect_delay))
        self._request_timeout = float(max(0.5, request_timeout))

        self._cap: Optional[cv2.VideoCapture] = None
        self._use_snapshot_polling = self._source_type == "http_snapshot"
        self._snapshot_url: Optional[str] = (
            _derive_snapshot_url(str(self._source))
            if self._source_type in ("http", "http_snapshot")
            else None
        )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._started = False

        # Shared state
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._last_read_ts: float = 0.0
        self._connected = False
        self._frame_count = 0
        self._sync_frame_idx = 0
        self._reconnect_count = 0
        self._video_fps = self.target_fps
        self._resolution: Tuple[int, int] = (0, 0)
        self._fps_estimate = 0.0
        self._last_fps_wall = 0.0
        self._fps_window_frames = 0
        self._eof = False
        self._backend_turn = 0  # raised when a webcam fails, so that the next attempt starts with another backend
        self._freeze = FreezeDetector(max(0.1, frozen_sec))

    def __enter__(self) -> "CameraStream":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    @property
    def is_file(self) -> bool:
        return self._is_file

    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        if self.resize_to is not None:
            tw, th = self.resize_to
            if frame.shape[1] != tw or frame.shape[0] != th:
                frame = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
        return frame

    def _update_fps_estimate(self, now_wall: float) -> None:
        self._fps_window_frames += 1
        if self._last_fps_wall == 0.0:
            self._last_fps_wall = now_wall
            return
        dt = now_wall - self._last_fps_wall
        if dt >= 0.5:
            self._fps_estimate = self._fps_window_frames / dt
            self._fps_window_frames = 0
            self._last_fps_wall = now_wall

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        if self._source_type == "file":
            file_path = Path(str(self._source))
            if not file_path.exists():
                logger.warning("Video dosyası bulunamadı: %s", file_path)
                return None
            cap = cv2.VideoCapture(str(file_path))
            if not cap.isOpened():
                cap.release()
                return None
            return cap

        if self._source_type == "webcam":
            return self._open_webcam()

        if self._source_type == "rtsp":
            # Hint FFmpeg for low-latency RTSP transport
            os.environ.setdefault(
                "OPENCV_FFMPEG_CAPTURE_OPTIONS",
                "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;500000",
            )
            cap = cv2.VideoCapture(str(self._source), cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(str(self._source))
            if not cap.isOpened():
                cap.release()
                return None
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            return cap

        if self._source_type == "http":
            cap = cv2.VideoCapture(str(self._source))
            if not cap.isOpened():
                cap.release()
                return None
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            return cap

        return None

    def _open_webcam(self) -> Optional[cv2.VideoCapture]:
        """Open the webcam with the first backend that really delivers a picture."""
        backends = webcam_backends()
        turn = self._backend_turn % len(backends)
        for backend in backends[turn:] + backends[:turn]:
            cap = cv2.VideoCapture(int(self._source), backend)
            if cap.isOpened():
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                deadline = time.monotonic() + FIRST_FRAME_SEC
                while time.monotonic() < deadline and not self._stop_event.is_set():
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        return cap
                    self._stop_event.wait(0.05)
            cap.release()
            if len(backends) > 1:
                logger.info("Webcam %s bu yolla açılamadı (backend %s).", self._source, backend)
        return None

    def _hangs(self, frame: np.ndarray, now: float) -> bool:
        """Check a live frame. True means: reconnect, the stream repeats one picture."""
        hangs = self._freeze.update(frame, now)
        if hangs:
            logger.warning("Görüntü bir süredir hiç değişmedi, yeniden bağlanılıyor.")
            self._backend_turn += 1
        with self._lock:
            self._reconnect_count += hangs
        return hangs

    def _read_video_fps(self, cap: cv2.VideoCapture) -> float:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0.1 or fps > 240.0:
            return self.target_fps
        return fps

    def _fetch_http_snapshot(self) -> Optional[np.ndarray]:
        if not self._snapshot_url:
            return None
        req = urllib.request.Request(
            self._snapshot_url,
            headers={"User-Agent": "AtolyeCVTakip/0.1", "Cache-Control": "no-cache"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self._request_timeout) as resp:
                data = resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.debug("HTTP snapshot alınamadı (%s): %s", self._snapshot_url, exc)
            return None

        if not data:
            return None
        arr = np.frombuffer(data, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame

    def start(self) -> "CameraStream":
        """Start the stream (synchronous open for deterministic file mode, threaded otherwise)."""
        if self._started:
            return self

        self._stop_event.clear()
        self._eof = False

        if self._is_file and not self.realtime_file:
            cap = self._open_capture()
            self._cap = cap
            if cap is not None:
                self._video_fps = self._read_video_fps(cap)
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                if self.resize_to is not None:
                    self._resolution = self.resize_to
                elif w > 0 and h > 0:
                    self._resolution = (w, h)
                self._connected = True
            else:
                self._connected = False
            self._started = True
            return self

        self._thread = threading.Thread(
            target=self._reader_loop,
            name=f"CameraStream-{self._source_type}",
            daemon=True,
        )
        self._started = True
        self._thread.start()
        return self

    def _release_cap(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def _wait_backoff(self, delay: float) -> float:
        self._stop_event.wait(delay)
        return min(delay * 1.7, self._max_reconnect_delay)

    def _reader_loop(self) -> None:
        backoff = self._reconnect_delay
        has_connected_once = False
        file_start_wall: Optional[float] = None
        file_frame_idx = 0
        min_snapshot_interval = 1.0 / max(1.0, self.target_fps)

        while not self._stop_event.is_set():
            # HTTP /shot.jpg polling path (direct or fallback)
            if self._use_snapshot_polling:
                t0 = time.monotonic()
                frame = self._fetch_http_snapshot()
                if frame is not None:
                    frame = self._preprocess_frame(frame)
                    now_wall = time.monotonic()
                    self._hangs(frame, now_wall)  # every picture is a new request, there is nothing to reopen
                    with self._lock:
                        self._latest_frame = frame
                        self._latest_ts = now_wall
                        self._connected = True
                        self._frame_count += 1
                        self._resolution = (frame.shape[1], frame.shape[0])
                        self._update_fps_estimate(now_wall)
                    has_connected_once = True
                    backoff = self._reconnect_delay
                    elapsed = time.monotonic() - t0
                    remaining = min_snapshot_interval - elapsed
                    if remaining > 0:
                        self._stop_event.wait(remaining)
                else:
                    with self._lock:
                        self._connected = False
                        self._reconnect_count += 1
                    backoff = self._wait_backoff(backoff)
                continue

            # Ensure VideoCapture is open
            if self._cap is None:
                cap = self._open_capture()
                if cap is None:
                    if self._source_type == "http" and self._snapshot_url:
                        logger.info(
                            "HTTP akışı açılamadı, snapshot fallback deneniyor: %s",
                            self._snapshot_url,
                        )
                        self._use_snapshot_polling = True
                        continue
                    with self._lock:
                        self._connected = False
                        if has_connected_once:
                            self._reconnect_count += 1
                    backoff = self._wait_backoff(backoff)
                    continue

                self._cap = cap
                self._video_fps = self._read_video_fps(cap)
                if has_connected_once and not self._is_file:
                    with self._lock:
                        self._reconnect_count += 1
                has_connected_once = True
                backoff = self._reconnect_delay
                if self._is_file:
                    file_start_wall = time.monotonic()
                    file_frame_idx = 0

            ok, frame = self._cap.read()
            if not ok or frame is None:
                if self._is_file:
                    if self.loop_video:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    self._release_cap()
                    with self._lock:
                        self._connected = False
                        self._eof = True
                    break

                # Live stream read failure -> reconnect (or switch HTTP to /shot.jpg fallback)
                self._release_cap()
                self._backend_turn += 1
                with self._lock:
                    self._connected = False
                    self._reconnect_count += 1

                if self._source_type == "http" and self._snapshot_url:
                    probe = self._fetch_http_snapshot()
                    if probe is not None:
                        self._use_snapshot_polling = True
                        probe = self._preprocess_frame(probe)
                        now_wall = time.monotonic()
                        with self._lock:
                            self._latest_frame = probe
                            self._latest_ts = now_wall
                            self._connected = True
                            self._frame_count += 1
                            self._resolution = (probe.shape[1], probe.shape[0])
                            self._update_fps_estimate(now_wall)
                        backoff = self._reconnect_delay
                        continue

                backoff = self._wait_backoff(backoff)
                continue

            frame = self._preprocess_frame(frame)
            now_wall = time.monotonic()
            if self._is_file:
                ts = file_frame_idx / max(0.1, self._video_fps)
                file_frame_idx += 1
            else:
                ts = now_wall
                if self._hangs(frame, now_wall):
                    self._release_cap()
                    continue

            with self._lock:
                self._latest_frame = frame
                self._latest_ts = ts
                self._connected = True
                self._frame_count += 1
                self._resolution = (frame.shape[1], frame.shape[0])
                self._update_fps_estimate(now_wall)

            backoff = self._reconnect_delay

            if self._is_file and self.realtime_file and file_start_wall is not None:
                target_wall = file_start_wall + (file_frame_idx / max(0.1, self._video_fps))
                sleep_sec = target_wall - time.monotonic()
                if sleep_sec > 0.001:
                    self._stop_event.wait(sleep_sec)

        self._release_cap()

    def _read_sync_file(self) -> Tuple[bool, Optional[np.ndarray], float]:
        if self._cap is None or self._eof:
            return False, None, self._last_read_ts

        ok, frame = self._cap.read()
        if not ok or frame is None:
            if self.loop_video:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    self._connected = False
                    self._eof = True
                    return False, None, self._last_read_ts
            else:
                self._connected = False
                self._eof = True
                return False, None, self._last_read_ts

        frame = self._preprocess_frame(frame)
        ts = self._sync_frame_idx / max(0.1, self._video_fps)
        self._sync_frame_idx += 1
        self._frame_count += 1
        self._last_read_ts = ts
        self._resolution = (frame.shape[1], frame.shape[0])
        self._connected = True
        self._update_fps_estimate(time.monotonic())
        return True, frame, float(ts)

    def read(self) -> Tuple[bool, Optional[np.ndarray], float]:
        """Read a frame and its timestamp (seconds).

        In deterministic file mode (is_file=True, realtime_file=False), returns every
        frame sequentially with exact timestamp = frame_idx / video_fps.
        """
        if not self._started:
            self.start()

        if self._is_file and not self.realtime_file:
            return self._read_sync_file()

        with self._lock:
            if self._latest_frame is None or (self._eof and not self._connected):
                return False, None, self._last_read_ts
            frame = self._latest_frame.copy()
            ts = float(self._latest_ts)
            self._last_read_ts = ts
            connected = self._connected
        return connected, frame, ts

    def get_stats(self) -> StreamStats:
        """Return a snapshot of current stream statistics."""
        with self._lock:
            fps = self._fps_estimate if self._fps_estimate > 0 else (
                self._video_fps if self._is_file else 0.0
            )
            return StreamStats(
                fps=round(float(fps), 2),
                connected=bool(self._connected),
                source=str(self._source),
                frame_count=int(self._frame_count),
                reconnect_count=int(self._reconnect_count),
                resolution=(int(self._resolution[0]), int(self._resolution[1])),
                is_file=bool(self._is_file),
                frozen=self._freeze.frozen,
            )

    def stop(self) -> None:
        """Stop background thread and release video resources."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None
        self._release_cap()
        with self._lock:
            self._connected = False
        self._started = False
