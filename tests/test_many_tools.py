"""Several tools in view at once: each one is followed, logged and asked about on its own."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta
from typing import Callable, Dict, List

import numpy as np

from src.feedback import ShowingRecorder
from src.handheld import HandheldSession, HandPhase, HandView
from src.models import EventType, ItemEvent
from src.visualizer import FrameVisualizer

START = datetime(2026, 1, 5, 9, 0, 0)
TAKEN, RETURNED = EventType.TAKEN, EventType.RETURNED
DRIVER = "izeltas_tornavida"  # 4 in stock below
Scene = Callable[[int], List[dict]]


def det(cls: str, box: tuple, conf: float = 0.8) -> dict:
    return {"class_name": cls, "conf": conf, "bbox": box}


def held(cls: str, x: int, conf: float = 0.8) -> Scene:
    """A tool in a hand around x: it never stays on exactly the same pixels."""
    return lambda i: [det(cls, (x + 9 * (i % 7), 100 + 7 * (i % 5), 150, 150), conf)]


def lying(cls: str, x: int, conf: float = 0.8) -> Scene:
    return lambda _i: [det(cls, (x, 100, 150, 150), conf)]


def together(*scenes: Scene) -> Scene:
    return lambda i: [d for scene in scenes for d in scene(i)]


class ManyToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.session = HandheldSession(stock={DRIVER: 4})
        self.recorder = ShowingRecorder()
        self.t = 0.0
        self.play(2, together())

    @property
    def now(self) -> datetime:
        return START + timedelta(seconds=self.t)

    def play(self, seconds: float, scene: Scene) -> List[ItemEvent]:
        events: List[ItemEvent] = []
        for i in range(int(seconds * 8)):
            self.t += 0.125
            found = scene(i)
            new = self.session.update(found, self.t, self.now)
            # The shade of a picture tells where in the frame it was cut out
            frame = np.repeat(np.linspace(0, 200, 1200, dtype=np.uint8)[None, :, None], 3, 2).repeat(500, 0)
            self.recorder.watch(frame, self.session, found, [(d["bbox"], 0.8) for d in found], new, self.t)
            events += new
        return events

    def names(self, events: List[ItemEvent]) -> List[tuple]:
        return sorted((e.item_id, e.event_type) for e in events)

    def views(self) -> Dict[str, HandView]:
        return {v.class_id: v for v in self.session.views}

    def test_every_tool_in_view_is_logged_once(self) -> None:
        scene = together(held("makas", 0), held("cekic", 250), lying("multimetre", 500), lying("bant", 750), held("ege", 1000))
        events = self.play(5, scene)
        self.assertEqual(self.names(events), [(c, TAKEN) for c in ("bant", "cekic", "ege", "makas", "multimetre")])
        views = self.views()
        self.assertEqual({c: v.phase for c, v in views.items()}, {e.item_id: HandPhase.LOGGED for e in events})
        self.assertEqual(len({v.track_id for v in views.values()}), 5)
        self.assertTrue(all(v.bbox is not None for v in views.values()))
        self.assertEqual(self.play(30, scene), [])

    def test_works_on_a_very_slow_computer(self) -> None:
        events: List[ItemEvent] = []
        for i in range(6):
            self.t += 1.3
            events += self.session.update(together(held("makas", 0), held("cekic", 400))(i), self.t, self.now)
        self.assertEqual(self.names(events), [("cekic", TAKEN), ("makas", TAKEN)])

    def test_one_leaves_and_comes_back_while_the_others_stay(self) -> None:
        self.play(4, together(held("makas", 0), held("cekic", 400)))
        self.assertEqual(self.play(7, held("cekic", 400)), [])
        self.assertEqual(list(self.views()), ["cekic"])
        back = self.play(4, together(held("makas", 0), held("cekic", 400)))
        self.assertEqual(self.names(back), [("makas", RETURNED)])
        self.assertEqual(list(self.session.out_since), ["cekic"])

    def test_tools_that_change_places_keep_their_names(self) -> None:
        def crossing(i: int) -> List[dict]:
            x = 20 * min(i, 32)
            return [det("makas", (x, 100, 150, 150)), det("cekic", (640 - x, 120, 150, 150))]

        events = self.play(2, together(held("makas", 0), held("cekic", 640))) + self.play(5, crossing)
        self.assertEqual(self.names(events), [("cekic", TAKEN), ("makas", TAKEN)])
        self.assertLess(self.views()["cekic"].bbox[0], self.views()["makas"].bbox[0])

    def test_units_shown_together_go_the_same_way(self) -> None:
        pair = together(held(DRIVER, 0), held(DRIVER, 400))
        self.assertEqual([e.event_type for e in self.play(4, pair)], [TAKEN, TAKEN])
        self.assertEqual(len(self.session.units_out(DRIVER)), 2)
        self.assertEqual([v.phase for v in self.session.views], [HandPhase.LOGGED] * 2)

    def test_a_tool_that_exists_once_is_not_taken_and_returned_at_the_same_time(self) -> None:
        events = self.play(5, together(held("makas", 0), held("makas", 400)))
        self.assertEqual(self.names(events), [("makas", TAKEN)])
        view = self.session.view
        self.assertEqual((view.phase, view.message), (HandPhase.UNSURE, "Makas zaten ekranda. Bu hangisi?"))
        self.session.choose("ege", self.t, self.now, view.track_id)
        self.assertEqual(sorted(self.session.out_since), ["ege", "makas"])

    def test_a_question_is_about_one_tool_only(self) -> None:
        def unclear(i: int) -> List[dict]:
            box = held("yan_keski", 700)(i)[0]["bbox"]
            return [det("yan_keski", box, 0.5), det("kargaburun", box, 0.45)]

        scene = together(held("makas", 0), unclear, held("cekic", 350))
        self.assertEqual(self.names(self.play(5, scene)), [("cekic", TAKEN), ("makas", TAKEN)])
        view = self.session.view
        self.assertEqual((view.phase, set(view.choices)), (HandPhase.UNSURE, {"yan_keski", "kargaburun"}))
        self.assertGreater(self.recorder.of_question(view.track_id)[0].image.mean(), 110)  # pictures of the right one
        event = self.session.choose("kargaburun", self.t, self.now, view.track_id)
        self.assertEqual((event.item_id, event.event_type), ("kargaburun", TAKEN))
        self.assertEqual(self.play(8, scene), [])  # the model still has doubts, the user has none
        self.assertEqual({v.phase for v in self.session.views}, {HandPhase.LOGGED})

    def test_any_of_the_logged_tools_can_be_corrected(self) -> None:
        scene = together(held("makas", 0), held("cekic", 700))
        first = {e.item_id: e for e in self.play(4, scene)}["makas"]
        self.assertLess(self.recorder.of_event(first)[0].image.mean(), 60)
        track_id = self.session.track_of(first)
        self.session.undo(first)
        self.session.choose("ege", self.t, self.now, track_id)
        self.assertEqual(self.play(10, scene), [])
        self.assertEqual(sorted(self.session.out_since), ["cekic", "ege"])
        self.assertEqual(sorted(self.views()), ["cekic", "ege"])

    def test_a_part_of_a_tool_is_not_logged_as_another_one(self) -> None:
        def part(i: int) -> List[dict]:
            x, y, w, h = held("makas", 0)(i)[0]["bbox"]
            return [det("bant", (x, y, w - 80, h - 80), 0.7)]

        self.assertEqual(self.names(self.play(6, together(held("makas", 0, 0.9), part))), [("makas", TAKEN)])
        self.assertEqual((self.session.view.phase, self.session.view.class_id), (HandPhase.UNSURE, "bant"))

    def test_putting_down_and_picking_up_in_view_is_one_showing(self) -> None:
        self.assertEqual(len(self.play(2, held("makas", 0))), 1)
        self.assertEqual(self.play(15, together(lying("makas", 300), lying("baret", 700)))[0].item_id, "baret")
        self.assertEqual(self.views()["makas"].event.event_type, TAKEN)  # still shown with its state
        self.assertEqual(self.play(4, together(held("makas", 0), lying("baret", 700))), [])
        self.assertEqual(self.views()["makas"].event.event_type, TAKEN)
        self.play(7, lying("baret", 700))
        self.assertEqual(self.names(self.play(3, together(held("makas", 0), lying("baret", 700)))), [("makas", RETURNED)])

    def test_a_tool_that_was_put_down_can_be_corrected(self) -> None:
        event = self.play(12, lying("makas", 300))[0]
        track_id = self.session.track_of(event)
        self.session.undo(event)
        self.session.choose("ege", self.t, self.now, track_id)
        self.assertEqual(self.play(3, lying("makas", 300)) + self.play(4, held("makas", 0)), [])
        self.assertEqual(list(self.session.out_since), ["ege"])
        self.assertEqual(list(self.views()), ["ege"])

    def test_tools_that_were_there_from_the_start_are_named_but_not_logged(self) -> None:
        self.session, self.t = HandheldSession(), 0.0
        shelf = together(lying("baret", 700), lying("cekic", 900))
        self.assertEqual(self.play(5, shelf), [])
        self.assertEqual({c: v.phase for c, v in self.views().items()}, {c: HandPhase.RESTING for c in ("baret", "cekic")})
        self.assertEqual(self.session.view.phase, HandPhase.EMPTY)


class ManyLabelsTests(unittest.TestCase):
    def test_labels_of_close_tools_do_not_cover_each_other(self) -> None:
        taken: List[tuple] = []
        visualizer = FrameVisualizer()
        draw_tag = FrameVisualizer._draw_tag

        def spy(*args: object, **kw: object) -> None:
            draw_tag(*args, **kw)
            taken[:] = kw["taken"]

        visualizer._draw_tag = spy
        views = [HandView(HandPhase.LOGGED, "dewalt_matkap", 0.9, bbox=(200 + 40 * i, 200 + 6 * i, 220, 160)) for i in range(3)]
        frame = np.zeros((720, 1280, 3), np.uint8)
        self.assertTrue(visualizer.render_hand(frame, views, mirror=True).any())
        self.assertEqual(len(taken), 3)
        for i, a in enumerate(taken):
            for b in taken[i + 1:]:
                self.assertFalse(a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3])
        self.assertIs(visualizer.render_hand(frame, []), frame)


if __name__ == "__main__":
    unittest.main()
