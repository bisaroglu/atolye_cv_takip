"""Labels and outlines have to be readable at the size the picture is shown, not at its own size."""

from __future__ import annotations

import unittest
from typing import Tuple

import cv2
import numpy as np

from src.visualizer import FrameVisualizer

GREY = 90


def shown_label(frame_size: Tuple[int, int], view: Tuple[int, int]) -> Tuple[float, float]:
    """(height of the label, width of the outline) in screen pixels after fitting the frame into the view."""
    w, h = frame_size
    visualizer = FrameVisualizer(show_hud=False)
    visualizer.fit_text(frame_size, view)
    box = (w // 4, h // 4, w // 2, h // 4)
    found = [{"bbox": box, "display_name": "Ölçü Aleti ğüşıöç", "conf": 0.9}]
    out = visualizer.render(np.full((h, w, 3), GREY, np.uint8), {}, raw_detections=found)
    changed = (cv2.absdiff(out, np.full_like(out, GREY)).max(2) > 12)
    shrink = min(view[0] / w, view[1] / h)
    below = changed[box[1] + box[3] + 1 :, box[0] + w // 200 : box[0] + w // 50]  # the label hangs below the box
    left_edge = changed[box[1] + box[3] // 2, : box[0] + w // 8]
    return below.any(1).sum() * shrink, left_edge.sum() * shrink


class LabelSizeTests(unittest.TestCase):
    def test_same_size_on_screen_for_small_and_4k_pictures(self) -> None:
        view = (720, 405)
        sizes = [shown_label(size, view) for size in ((640, 480), (1280, 720), (4032, 3024), (3000, 4000), (8000, 6000))]
        for label, line in sizes:
            self.assertGreater(label, 19, sizes)
            self.assertLess(label, 34, sizes)
            self.assertGreater(line, 2.0, sizes)

    def test_large_views_do_not_shrink_text(self) -> None:
        self.assertGreater(shown_label((640, 480), (1900, 1000))[0], 19)

    def test_overlapping_boxes_do_not_hide_names(self) -> None:
        def render(boxes: list) -> np.ndarray:
            found = [{"bbox": b, "display_name": "Mavi Kablo", "conf": 0.9} for b in boxes]
            return FrameVisualizer(show_hud=False).render(np.full((720, 1280, 3), GREY, np.uint8), {}, raw_detections=found)

        small, large = (900, 40, 200, 100), (300, 120, 700, 500)  # the name of the small one is inside the large one
        alone, both = render([small]), render([small, large])
        name = (slice(146, 166), slice(905, 995))
        self.assertTrue((alone[name] != GREY).any())
        np.testing.assert_array_equal(both[name], alone[name])


if __name__ == "__main__":
    unittest.main()
