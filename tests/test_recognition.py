"""The shipped models on real workshop photos, from picture to log entry."""

from __future__ import annotations

import importlib.util
import unittest
from datetime import datetime, timedelta

import cv2
import numpy as np

from src.detectors import YOLODetector
from src.detectors.tool_classifier import crop_square
from src.detectors.yolo_detector import _without_repeats
from src.handheld import HAND_SCAN_CONF, HandheldSession
from src.models import EventType
from src.paths import PROJECT_ROOT, read_image

IMAGES = PROJECT_ROOT / "data" / "mta_dataset_raw" / "images"


class CropTests(unittest.TestCase):
    def test_crop_is_centred_and_padded_with_grey(self) -> None:
        image = np.zeros((400, 600, 3), np.uint8)
        cv2.rectangle(image, (280, 180), (319, 219), (255, 255, 255), -1)
        middle = crop_square(image, (300, 200), 80, 224)
        self.assertEqual(middle.shape, (224, 224, 3))
        self.assertTrue((middle[70:150, 70:150] > 250).all())
        self.assertTrue((middle[:40] < 5).all())
        corner = crop_square(image, (0, 0), 100, 224)
        self.assertTrue((corner[:100, :100] == 114).all())
        self.assertTrue((corner[125:, 125:] < 5).all())
        self.assertTrue((crop_square(image, (-500, -500), 50, 64) == 114).all())


class RepeatTests(unittest.TestCase):
    def test_nested_boxes_of_one_tool_count_once(self) -> None:
        whole, part, other = (100, 100, 200, 100), (110, 110, 80, 80), (400, 100, 200, 100)
        self.assertEqual(sorted(_without_repeats([whole, part, other], [3, 3, 3], [0.9, 0.7, 0.8])), [0, 2])
        self.assertEqual(sorted(_without_repeats([whole, part], [3, 4], [0.9, 0.7])), [0, 1])


@unittest.skipIf(importlib.util.find_spec("ultralytics") is None, "ultralytics kurulu değil")
class RecognitionTests(unittest.TestCase):
    PHOTOS = {
        "train/img_89043": "dewalt_matkap",
        "train/img_89045": "kargaburun",
        "train/img_89046": "sikma_pensesi",
        "val/img_89055": "izeltas_sac_makasi",
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.detector = YOLODetector(free_placement=True)

    def test_names_the_tools_in_real_photos(self) -> None:
        for name, expected in self.PHOTOS.items():
            found = self.detector.scan(read_image(IMAGES / f"{name}.jpg"), conf=0.5)
            self.assertIn(expected, [d["class_name"] for d in found], name)

    def test_showing_a_tool_twice_logs_taken_and_returned(self) -> None:
        photo = cv2.resize(read_image(IMAGES / "train" / "img_89046.jpg"), None, fx=0.5, fy=0.5)
        empty = np.full_like(photo, 90)
        session, events, t = HandheldSession(), [], 0.0
        for showing, seconds in ((False, 2), (True, 3), (False, 7), (True, 3)):
            for i in range(seconds * 4):
                t += 0.25
                shift = np.float32([[1, 0, 9 * (i % 4)], [0, 1, 6 * (i % 3)]])
                frame = cv2.warpAffine(photo, shift, photo.shape[1::-1]) if showing else empty
                found = self.detector.scan(frame, conf=HAND_SCAN_CONF, alternatives=True)
                events += session.update(found, t, datetime(2026, 1, 5) + timedelta(seconds=t))
        self.assertEqual(
            [(e.item_id, e.event_type) for e in events],
            [("sikma_pensesi", EventType.TAKEN), ("sikma_pensesi", EventType.RETURNED)],
        )

    def test_several_tools_put_in_view_together_are_all_logged(self) -> None:
        bench = read_image(next(IMAGES.rglob("vid_89057_f00700_*.jpg")))
        on_it = {"bosch_sicak_hava_tabancasi", "bosch_takim_kutusu", "cetvel", "dewalt_matkap", "dewalt_zimpara",
                 "kesim_mati", "parca_kutusu"}
        empty = np.full_like(bench, 90)
        session, events, t = HandheldSession(), [], 0.0
        for showing, seconds in ((False, 2), (True, 4)):
            for _ in range(seconds * 4):
                t += 0.25
                found = self.detector.scan(bench if showing else empty, conf=HAND_SCAN_CONF, alternatives=True)
                events += session.update(found, t, datetime(2026, 1, 5) + timedelta(seconds=t))
        self.assertEqual(sorted(e.item_id for e in events), sorted(on_it))
        self.assertTrue(all(e.event_type == EventType.TAKEN for e in events))


if __name__ == "__main__":
    unittest.main()
