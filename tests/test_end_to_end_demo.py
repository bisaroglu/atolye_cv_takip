"""TÜBİTAK MTA gerçek alet kesitli demo videosu üzerinde uçtan uca boru hattı doğrulama testi."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.alignment import BoardAligner
from src.camera import CameraStream
from src.config import load_zones
from src.detectors import ROIDetector
from src.logger import EventLogger
from src.models import EventType, ItemEvent, ItemState
from src.tracker import InventoryTracker


class TestEndToEndMTADemo(unittest.TestCase):
    """Gerçek MTA demo videosu (mta_demo_scenario.mp4) üzerinde tam boru hattı kalite kapısı testi."""

    def test_full_pipeline_matches_mta_demo_ground_truth(self) -> None:
        video_path = PROJECT_ROOT / "data" / "demo" / "mta_demo_scenario.mp4"
        ref_path = PROJECT_ROOT / "data" / "demo" / "mta_reference.png"
        zones_path = PROJECT_ROOT / "configs" / "demo_zones.json"
        gt_path = PROJECT_ROOT / "data" / "demo" / "demo_ground_truth.json"

        for req_file in (video_path, ref_path, zones_path, gt_path):
            self.assertTrue(req_file.exists(), f"Gerekli demo dosyası eksik: {req_file}")

        # GitHub boyut sınırı kontrolü (<= 5 MB)
        video_size_bytes = video_path.stat().st_size
        self.assertLessEqual(
            video_size_bytes,
            5 * 1024 * 1024,
            f"Demo videosu 5 MB sınırını aşıyor: {video_size_bytes / (1024 * 1024):.2f} MB",
        )

        ground_truth = json.loads(gt_path.read_text(encoding="utf-8"))
        self.assertIsInstance(ground_truth, dict)

        ref_bgr = cv2.imread(str(ref_path))
        self.assertIsNotNone(ref_bgr, "Referans görüntü okunamadı.")
        self.assertEqual((ref_bgr.shape[1], ref_bgr.shape[0]), (1280, 720))

        zones, meta = load_zones(zones_path)
        zone_ids = {z.item_id for z in zones}
        expected_ids = {
            "izeltas_tornavida",
            "buyutecli_tutucu",
            "multimetre",
            "dewalt_matkap",
            "kargaburun",
            "izeltas_sac_makasi",
        }
        self.assertEqual(zone_ids, expected_ids)

        aligner = BoardAligner(use_aruco=bool(meta.get("aruco_enabled", True)), use_orb_fallback=True)
        aligner.set_reference(ref_bgr)

        detector = ROIDetector(zones=zones, ref_bgr=ref_bgr)
        tracker = InventoryTracker(zones=zones, missing_confirm_sec=3.0, return_confirm_sec=2.0)

        all_events: list[ItemEvent] = []
        frame_count = 0
        aligned_count = 0

        with tempfile.TemporaryDirectory() as tmpdir:
            with EventLogger(log_dir=tmpdir, session_name="e2e_demo_test") as logger:
                with CameraStream(str(video_path), realtime_file=False, loop_video=False) as stream:
                    while True:
                        ok, frame_bgr, ts_sec = stream.read()
                        if not ok or frame_bgr is None:
                            break
                        frame_count += 1
                        aligned_bgr, was_aligned, _ = aligner.align(frame_bgr)
                        if was_aligned:
                            aligned_count += 1
                        detections = detector.detect(aligned_bgr)
                        _, events = tracker.update(detections, now=ts_sec)
                        if events:
                            all_events.extend(events)
                            logger.log_events(events)

                final_statuses = tracker.get_all_statuses()
                summary = logger.generate_daily_summary(final_statuses, export_markdown=True)
                logged_recent = logger.get_recent_events(limit=20)

        self.assertGreaterEqual(frame_count, 240, f"Beklenen ~260 kare yerine {frame_count} kare okundu.")
        self.assertGreater(aligned_count, int(frame_count * 0.90), "Karelerin >%90'ı hizalanmalıydı.")

        events_by_item: dict[str, list[ItemEvent]] = {zid: [] for zid in expected_ids}
        for ev in all_events:
            events_by_item.setdefault(ev.item_id, []).append(ev)

        # 1. El geçişi olan İzeltaş Tornavida: SIFIR yanlış alarm!
        self.assertEqual(
            len(events_by_item["izeltas_tornavida"]),
            0,
            f"1.2s el geçişinde izeltas_tornavida yanlış alarm üretti: {events_by_item['izeltas_tornavida']}",
        )
        self.assertEqual(final_statuses["izeltas_tornavida"].state, ItemState.PRESENT)

        # 2. DeWalt Matkap: ALINDI ve sonrasında GERİ KONDU, video sonunda PRESENT!
        drill_events = events_by_item["dewalt_matkap"]
        self.assertEqual(
            [e.event_type for e in drill_events],
            [EventType.TAKEN, EventType.RETURNED],
            f"dewalt_matkap için beklenen [ALINDI, GERI_KONDU] yerine: {drill_events}",
        )
        self.assertIsNotNone(drill_events[1].duration_sec)
        self.assertGreater(float(drill_events[1].duration_sec), 5.0)
        self.assertEqual(final_statuses["dewalt_matkap"].state, ItemState.PRESENT)

        # 3. Multimetre ve Kargaburun: ALINDI ve video sonunda hala MISSING!
        for missing_id in ("multimetre", "kargaburun"):
            evs = events_by_item[missing_id]
            self.assertEqual(
                [e.event_type for e in evs],
                [EventType.TAKEN],
                f"{missing_id} için beklenen [ALINDI] yerine: {evs}",
            )
            self.assertEqual(final_statuses[missing_id].state, ItemState.MISSING)

        # 4. Büyüteçli Tutucu ve İzeltaş Sac Makası: video boyunca hiç dokunulmadı -> PRESENT, 0 olay!
        for untouched_id in ("buyutecli_tutucu", "izeltas_sac_makasi"):
            self.assertEqual(
                len(events_by_item[untouched_id]),
                0,
                f"Dokunulmayan {untouched_id} için yanlış olay üretildi: {events_by_item[untouched_id]}",
            )
            self.assertEqual(final_statuses[untouched_id].state, ItemState.PRESENT)

        # 5. Ground-truth beklenen bitiş durumu ve Logger tutarlılığı
        self.assertEqual(len(logged_recent), 4)
        missing_now = {s.item_id for s in tracker.get_missing_items()}
        expected_missing_end = set(ground_truth.get("expected_end_state", {}).get("missing", ["multimetre", "kargaburun"]))
        self.assertEqual(missing_now, expected_missing_end)
        for no_ev_id in ground_truth.get("expected_no_event_items", []):
            self.assertEqual(len(events_by_item[no_ev_id]), 0)
        self.assertEqual(summary["total_items"], 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
