"""AppConfig, bölge (zones) JSON serileştirme, EventLogger (UTF-8-SIG CSV + SQLite) ve CameraStream testleri."""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera import CameraStream, StreamStats
from src.config import (
    AppConfig,
    load_config,
    load_zones,
    load_zones_list,
    save_config,
    save_zones,
)
from src.logger import EventLogger
from src.models import EventType, ItemEvent, ItemState, TrackedItemStatus, ZoneSpec


class TestConfigAndZones(unittest.TestCase):
    """AppConfig ve ZoneSpec yükleme/kaydetme roundtrip testleri."""

    def test_app_config_defaults_and_yaml_roundtrip(self) -> None:
        default_cfg = load_config(None)
        self.assertIsInstance(default_cfg, AppConfig)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            missing_cfg = load_config(tmp_path / "mevcut_degil.yaml")
            self.assertIsInstance(missing_cfg, AppConfig)

            custom = AppConfig(
                source="data/demo/mta_demo_scenario.mp4",
                zones_path="configs/demo_zones.json",
                reference_path="data/demo/mta_reference.png",
                detector_mode="hybrid",
                yolo_weights="models/mta_best.pt",
                use_aruco=True,
                missing_confirm_sec=3.5,
                return_confirm_sec=2.5,
                log_dir="data/logs",
                target_fps=12.0,
                loop_video=True,
            )
            yaml_file = tmp_path / "config.yaml"
            saved_path = save_config(custom, yaml_file)
            self.assertTrue(Path(saved_path).exists())

            loaded = load_config(yaml_file)
            self.assertEqual(loaded.detector_mode, "hybrid")
            self.assertAlmostEqual(loaded.missing_confirm_sec, 3.5)
            self.assertAlmostEqual(loaded.return_confirm_sec, 2.5)
            self.assertAlmostEqual(loaded.target_fps, 12.0)
            self.assertTrue(loaded.loop_video)

    def test_zones_dict_and_list_json_formats(self) -> None:
        zones = [
            ZoneSpec(
                item_id="izeltas_tornavida",
                name="İzeltaş Yıldız Tornavida",
                bbox=(110, 95, 90, 180),
                category="el_aleti",
                yolo_class="screwdriver",
                expected_count=1,
                low_thresh=0.47,
                high_thresh=0.61,
            ),
            ZoneSpec(
                item_id="buyutecli_tutucu",
                name="Büyüteçli Üçüncü El Tutucu",
                bbox=(260, 110, 140, 160),
                category="lehimleme",
            ),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            dict_json_path = tmp_path / "zones_dict.json"
            save_zones(
                dict_json_path,
                zones,
                reference_image="data/demo/mta_reference.png",
                frame_size=(1280, 720),
                aruco_enabled=True,
            )

            loaded_zones, meta = load_zones(dict_json_path)
            self.assertEqual(len(loaded_zones), 2)
            self.assertEqual(loaded_zones[0].name, "İzeltaş Yıldız Tornavida")
            self.assertEqual(loaded_zones[0].bbox, (110, 95, 90, 180))
            self.assertAlmostEqual(loaded_zones[0].low_thresh, 0.47)
            self.assertEqual(meta.get("reference_image"), "data/demo/mta_reference.png")
            self.assertEqual(list(meta.get("frame_size")), [1280, 720])
            self.assertTrue(meta.get("aruco_enabled"))

            # Düz liste formatındaki JSON da sorunsuz okunabilmeli
            list_json_path = tmp_path / "zones_list.json"
            raw_list = [
                {
                    "item_id": "izeltas_sac_makasi",
                    "name": "İzeltaş Sac Makası",
                    "bbox": [450, 200, 115, 190],
                    "category": "kesici",
                }
            ]
            list_json_path.write_text(json.dumps(raw_list, ensure_ascii=False), encoding="utf-8")

            from_list, list_meta = load_zones(list_json_path)
            self.assertEqual(len(from_list), 1)
            self.assertEqual(from_list[0].name, "İzeltaş Sac Makası")
            self.assertIsInstance(list_meta, dict)

            only_list = load_zones_list(list_json_path)
            self.assertEqual(len(only_list), 1)
            self.assertEqual(only_list[0].item_id, "izeltas_sac_makasi")


class TestEventLogger(unittest.TestCase):
    """UTF-8-SIG BOM CSV, Türkçe karakter bütünlüğü, SQLite ve gün sonu özeti testleri."""

    def test_utf8_sig_csv_turkish_sqlite_snapshot_and_daily_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir)
            now_dt = datetime(2026, 12, 24, 14, 15, 0)
            target_date = now_dt.strftime("%Y-%m-%d")

            with EventLogger(log_dir=log_dir, session_name="birim_test_oturumu") as logger:
                ev1 = ItemEvent(
                    timestamp=now_dt,
                    item_id="izeltas_sac_makasi",
                    item_name="İzeltaş Sac Makası",
                    event_type=EventType.TAKEN,
                    confidence=0.91,
                    duration_sec=None,
                    zone_bbox=(450, 200, 115, 190),
                    notes="Türkçe karakter testi: ğüşiöçĞÜŞİÖÇ",
                )
                ev2 = ItemEvent(
                    timestamp=datetime(2026, 12, 24, 14, 18, 30),
                    item_id="dewalt_matkap",
                    item_name="DeWalt Akülü Matkap",
                    event_type=EventType.TAKEN,
                    confidence=0.88,
                    zone_bbox=(150, 150, 130, 110),
                )
                ev3 = ItemEvent(
                    timestamp=datetime(2026, 12, 24, 14, 20, 0),
                    item_id="dewalt_matkap",
                    item_name="DeWalt Akülü Matkap",
                    event_type=EventType.RETURNED,
                    confidence=0.93,
                    duration_sec=90.0,
                    zone_bbox=(150, 150, 130, 110),
                    notes="Yerine bırakıldı",
                )
                logger.log_event(ev1)
                logger.log_events([ev2, ev3])

                # UTF-8-SIG BOM ve CSV kolon kontrolü
                csv_files = list(log_dir.glob("events_*.csv"))
                self.assertEqual(len(csv_files), 1)
                raw_bytes = csv_files[0].read_bytes()
                self.assertTrue(
                    raw_bytes.startswith(b"\xef\xbb\xbf"),
                    "Excel Türkçe uyumu için CSV dosyası UTF-8-SIG BOM ile başlamalıdır.",
                )
                decoded = raw_bytes.decode("utf-8-sig")
                rows = list(csv.DictReader(decoded.splitlines()))
                self.assertEqual(len(rows), 3)
                expected_cols = {
                    "timestamp",
                    "session",
                    "item_id",
                    "item_name",
                    "event_type",
                    "confidence",
                    "duration_sec",
                    "zone_bbox",
                    "notes",
                }
                self.assertTrue(expected_cols.issubset(set(rows[0].keys())))
                self.assertEqual(rows[0]["item_name"], "İzeltaş Sac Makası")
                self.assertIn("ğüşiöçĞÜŞİÖÇ", rows[0]["notes"])
                self.assertEqual(rows[0]["event_type"], EventType.TAKEN.value)

                # get_recent_events kontrolü
                recent = logger.get_recent_events(limit=10)
                self.assertEqual(len(recent), 3)
                names = {e.item_name for e in recent}
                self.assertIn("İzeltaş Sac Makası", names)

                # Anlık kontrol snapshot kaydı
                statuses = {
                    "izeltas_sac_makasi": TrackedItemStatus(
                        item_id="izeltas_sac_makasi",
                        name="İzeltaş Sac Makası",
                        bbox=(450, 200, 115, 190),
                        state=ItemState.MISSING,
                        confidence=0.91,
                        missing_since=now_dt,
                        last_taken_at=now_dt,
                        total_taken_count=1,
                        total_missing_sec=300.0,
                    ),
                    "dewalt_matkap": TrackedItemStatus(
                        item_id="dewalt_matkap",
                        name="DeWalt Akülü Matkap",
                        bbox=(150, 150, 130, 110),
                        state=ItemState.PRESENT,
                        confidence=0.94,
                        total_taken_count=1,
                        total_missing_sec=90.0,
                    ),
                }
                snap_path = logger.log_check_snapshot([statuses["izeltas_sac_makasi"]], now=now_dt)
                self.assertTrue(Path(snap_path).exists())

                # Gün sonu özeti (Markdown + JSON)
                summary = logger.generate_daily_summary(
                    statuses=statuses,
                    target_date=target_date,
                    export_markdown=True,
                )
                self.assertIsInstance(summary, dict)
                self.assertEqual(summary["total_items"], 2)
                self.assertGreaterEqual(summary["total_taken_events"], 2)
                self.assertGreaterEqual(summary["total_returned_events"], 1)

                md_files = list(log_dir.glob("daily_summary_*.md"))
                json_files = list(log_dir.glob("daily_summary_*.json"))
                self.assertGreaterEqual(len(md_files), 1)
                self.assertGreaterEqual(len(json_files), 1)
                md_text = md_files[0].read_text(encoding="utf-8")
                self.assertIn("İzeltaş Sac Makası", md_text)

            # SQLite kalıcılığı doğrulaması
            db_path = log_dir / "inventory.db"
            self.assertTrue(db_path.exists())
            conn = sqlite3.connect(str(db_path))
            try:
                ev_count = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
                snap_count = conn.execute("SELECT COUNT(*) FROM check_snapshots").fetchone()[0]
                self.assertGreaterEqual(ev_count, 3)
                self.assertGreaterEqual(snap_count, 1)
            finally:
                conn.close()


class TestCameraStream(unittest.TestCase):
    """Deterministik video dosyası okuma (realtime_file=False) testleri."""

    def test_deterministic_file_reading_no_frame_drops(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = Path(tmpdir) / "synthetic_test.mp4"
            fps = 10.0
            total_frames = 16
            width, height = 320, 240

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
            self.assertTrue(writer.isOpened(), "OpenCV mp4v VideoWriter açılamadı.")
            for idx in range(total_frames):
                frame = np.full((height, width, 3), idx * 12, dtype=np.uint8)
                writer.write(frame)
            writer.release()

            timestamps: list[float] = []
            means: list[float] = []
            with CameraStream(str(video_path), target_fps=fps, loop_video=False, realtime_file=False) as stream:
                while True:
                    ok, frame, ts_sec = stream.read()
                    if not ok:
                        break
                    self.assertIsNotNone(frame)
                    self.assertEqual(frame.shape, (height, width, 3))
                    timestamps.append(ts_sec)
                    means.append(float(frame.mean()))

                stats = stream.get_stats()
                self.assertIsInstance(stats, StreamStats)
                self.assertTrue(stats.is_file)
                self.assertEqual(stats.frame_count, total_frames)
                self.assertEqual(stats.resolution, (width, height))

            self.assertEqual(len(timestamps), total_frames, "Deterministik modda hiçbir kare atlanmamalıdır.")
            for i in range(total_frames):
                self.assertAlmostEqual(timestamps[i], i / fps, delta=0.025)
            self.assertTrue(all(means[i] < means[i + 1] for i in range(total_frames - 1)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
