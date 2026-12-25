"""Live sources that fail in the ways webcams and phones really do. The camera itself is simulated."""

from __future__ import annotations

import time
import unittest
from typing import Callable, Dict, List, Optional
from unittest import mock

import cv2
import numpy as np

from src import camera
from src.camera import MAX_FROZEN_SEC, CameraStream, FreezeDetector


class FakeCamera:
    """Stands in for cv2.VideoCapture; `behaviour` says per backend what read() returns."""

    opened: List[int] = []
    behaviour: Dict[int, Callable[[int], Optional[np.ndarray]]] = {}

    def __init__(self, _index: int, backend: int = cv2.CAP_ANY) -> None:
        self.backend, self.reads = backend, 0
        FakeCamera.opened.append(backend)

    def isOpened(self) -> bool:
        return self.backend in self.behaviour

    def read(self) -> tuple:
        time.sleep(0.002)
        self.reads += 1
        frame = self.behaviour[self.backend](self.reads)
        return frame is not None, frame

    def get(self, _prop: int) -> float:
        return 30.0

    def set(self, *_args: float) -> bool:
        return True

    def release(self) -> None:
        pass


def alive(n: int) -> np.ndarray:
    return np.full((48, 64, 3), n % 250, np.uint8)


def black(_n: int) -> None:
    return None


def hanging(_n: int) -> np.ndarray:
    return np.full((48, 64, 3), 7, np.uint8)


class WebcamTests(unittest.TestCase):
    def open(self, platform: str, behaviour: dict, **settings: float) -> CameraStream:
        FakeCamera.opened, FakeCamera.behaviour = [], behaviour
        for patch in (
            mock.patch.object(camera.cv2, "VideoCapture", FakeCamera),
            mock.patch.object(camera.sys, "platform", platform),
            mock.patch.object(camera, "FIRST_FRAME_SEC", 0.1),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        stream = CameraStream(0, reconnect_delay=0.05, **settings)
        self.addCleanup(stream.stop)
        return stream.start()

    def wait_for(self, condition: Callable[[], bool], seconds: float = 5.0) -> None:
        end = time.monotonic() + seconds
        while not condition():
            self.assertLess(time.monotonic(), end, f"{FakeCamera.opened}")
            time.sleep(0.01)

    def test_directshow_takes_over_when_the_default_does_not_open(self) -> None:
        stream = self.open("win32", {cv2.CAP_DSHOW: alive})
        self.wait_for(lambda: stream.read()[0])
        self.assertEqual(FakeCamera.opened, [cv2.CAP_ANY, cv2.CAP_DSHOW])

    def test_directshow_takes_over_when_the_default_stays_black(self) -> None:
        stream = self.open("win32", {cv2.CAP_ANY: black, cv2.CAP_DSHOW: alive})
        self.wait_for(lambda: stream.read()[0])
        self.assertEqual(FakeCamera.opened, [cv2.CAP_ANY, cv2.CAP_DSHOW])

    def test_default_is_kept_when_it_works_and_elsewhere_there_is_only_one(self) -> None:
        stream = self.open("win32", {cv2.CAP_ANY: alive, cv2.CAP_DSHOW: alive})
        self.wait_for(lambda: stream.read()[0])
        self.assertEqual(FakeCamera.opened, [cv2.CAP_ANY])
        with mock.patch.object(camera.sys, "platform", "linux"):
            self.assertEqual(camera.webcam_backends(), [cv2.CAP_ANY])

    def test_hanging_webcam_is_reported_and_reopened_the_other_way(self) -> None:
        with self.assertLogs("src.camera", "WARNING"):
            stream = self.open("win32", {cv2.CAP_ANY: hanging, cv2.CAP_DSHOW: alive}, frozen_sec=0.3)
            self.wait_for(lambda: cv2.CAP_DSHOW in FakeCamera.opened)
        self.wait_for(lambda: not stream.get_stats().frozen)
        self.assertEqual(FakeCamera.opened, [cv2.CAP_ANY, cv2.CAP_DSHOW])
        self.assertGreaterEqual(stream.get_stats().reconnect_count, 1)


class FreezeTests(unittest.TestCase):
    def test_repeated_picture(self) -> None:
        detector, picture = FreezeDetector(5), np.zeros((40, 60, 3), np.uint8)
        self.assertEqual([detector.update(picture.copy(), t) for t in (0, 2, 4.9)], [False] * 3)
        self.assertFalse(detector.frozen)
        self.assertTrue(detector.update(picture.copy(), 5))
        # Still the same after reconnecting: stays reported, but the next attempts come later and later
        attempts = [t for t in range(6, 400) if detector.update(picture.copy(), t)]
        self.assertTrue(detector.frozen)
        gaps = np.diff([5, *attempts])
        self.assertEqual(gaps[:3].tolist(), [10, 20, 40])
        self.assertEqual(gaps.max(), MAX_FROZEN_SEC)

    def test_one_changed_pixel_is_life(self) -> None:
        detector, picture = FreezeDetector(5), np.zeros((40, 60, 3), np.uint8)
        for t in range(30):
            picture = picture.copy()
            picture[3, 5] = t  # not on the coarse grid that is compared first
            self.assertFalse(detector.update(picture, t))
        self.assertFalse(detector.frozen)


if __name__ == "__main__":
    unittest.main()
