"""InventoryTracker durum makinesi, debounce, oklüzyon duraklatma ve histerezis birim testleri."""

from __future__ import annotations

import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import DetectionResult, EventType, ItemState, ZoneSpec
from src.tracker import InventoryTracker


def _det(item_id: str, score: float, occluded: bool = False) -> dict[str, DetectionResult]:
    return {
        item_id: DetectionResult(
            item_id=item_id,
            present_score=score,
            is_present_raw=score >= 0.50,
            occluded=occluded,
            method="test_synthetic",
            bbox=(100, 100, 120, 90),
        )
    }


class TestInventoryTracker(unittest.TestCase):
    """Zamansal filtreleme, histerezis ve olay üretimi doğrulama testleri."""

    def setUp(self) -> None:
        self.zone = ZoneSpec(
            item_id="dewalt_matkap",
            name="DeWalt Akülü Matkap",
            bbox=(100, 100, 120, 90),
            category="elektrikli",
            low_thresh=0.48,
            high_thresh=0.60,
        )
        self.base_time = datetime(2026, 12, 24, 9, 0, 0)
        self.tracker = InventoryTracker(
            zones=[self.zone],
            missing_confirm_sec=3.0,
            return_confirm_sec=2.0,
            base_time=self.base_time,
        )

    def test_momentary_drop_below_confirm_sec_causes_no_taken_event(self) -> None:
        statuses, events = self.tracker.update(_det("dewalt_matkap", 0.92), now=0.0)
        self.assertEqual(statuses["dewalt_matkap"].state, ItemState.PRESENT)
        self.assertEqual(len(events), 0)

        # 1.0 sn'de skor düşer -> SUSPECT_MISSING başlamalı
        statuses, events = self.tracker.update(_det("dewalt_matkap", 0.22), now=1.0)
        self.assertEqual(statuses["dewalt_matkap"].state, ItemState.SUSPECT_MISSING)
        self.assertEqual(len(events), 0)

        # 3.4 sn'de (geçen süre 2.4 sn < 3.0 sn) hala onaylanmamış olmalı
        statuses, events = self.tracker.update(_det("dewalt_matkap", 0.20), now=3.4)
        self.assertEqual(statuses["dewalt_matkap"].state, ItemState.SUSPECT_MISSING)
        self.assertGreater(statuses["dewalt_matkap"].pending_progress, 0.5)
        self.assertLess(statuses["dewalt_matkap"].pending_progress, 1.0)
        self.assertEqual(len(events), 0)

        # 3.6 sn'de skor geri yükselir -> yanlış alarm üretmeden PRESENT'e dönmeli
        statuses, events = self.tracker.update(_det("dewalt_matkap", 0.88), now=3.6)
        st = statuses["dewalt_matkap"]
        self.assertEqual(st.state, ItemState.PRESENT)
        self.assertEqual(st.pending_progress, 0.0)
        self.assertEqual(st.total_taken_count, 0)
        self.assertEqual(len(events), 0)
        self.assertEqual(len(self.tracker.get_missing_items()), 0)

    def test_confirmed_taken_after_missing_confirm_sec(self) -> None:
        self.tracker.update(_det("dewalt_matkap", 0.90), now=0.0)
        self.tracker.update(_det("dewalt_matkap", 0.18), now=1.0)
        self.tracker.update(_det("dewalt_matkap", 0.18), now=2.8)
        statuses, events = self.tracker.update(_det("dewalt_matkap", 0.18), now=4.1)

        st = statuses["dewalt_matkap"]
        self.assertEqual(st.state, ItemState.MISSING)
        self.assertEqual(st.total_taken_count, 1)
        self.assertIsNotNone(st.missing_since)
        self.assertIsNotNone(st.last_taken_at)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event_type, EventType.TAKEN)
        self.assertEqual(events[0].item_id, "dewalt_matkap")
        self.assertEqual(len(self.tracker.get_missing_items()), 1)

        # Eksik kalmaya devam ederken mükerrer TAKEN üretilmemeli
        _, more_events = self.tracker.update(_det("dewalt_matkap", 0.15), now=7.0)
        self.assertEqual(len(more_events), 0)

    def test_occlusion_pauses_missing_timer_without_false_alarm(self) -> None:
        self.tracker.update(_det("dewalt_matkap", 0.91), now=0.0)

        # 5 saniye boyunca skor düşük AMA occluded=True -> asla TAKEN üretmemeli
        for ts in (1.0, 2.0, 3.5, 5.0, 6.2):
            statuses, events = self.tracker.update(_det("dewalt_matkap", 0.12, occluded=True), now=ts)
            self.assertEqual(statuses["dewalt_matkap"].state, ItemState.OCCLUDED)
            self.assertEqual(len(events), 0)
            self.assertEqual(statuses["dewalt_matkap"].total_taken_count, 0)

        # El çekildiğinde alet yerinde -> doğrudan PRESENT
        statuses, events = self.tracker.update(_det("dewalt_matkap", 0.89, occluded=False), now=6.5)
        self.assertEqual(statuses["dewalt_matkap"].state, ItemState.PRESENT)
        self.assertEqual(len(events), 0)

        # SUSPECT_MISSING sırasında el girerse sayaç ilerlememeli / TAKEN tetiklememeli
        self.tracker.update(_det("dewalt_matkap", 0.20, occluded=False), now=8.0)
        for ts in (9.0, 10.5, 12.0):
            statuses, events = self.tracker.update(_det("dewalt_matkap", 0.15, occluded=True), now=ts)
            self.assertEqual(statuses["dewalt_matkap"].state, ItemState.OCCLUDED)
            self.assertEqual(len(events), 0)

    def test_hysteresis_deadband_between_low_and_high_thresh(self) -> None:
        # PRESENT iken skor ölü bölgede (0.48 <= 0.54 < 0.60) kalırsa PRESENT korunmalı
        self.tracker.update(_det("dewalt_matkap", 0.90), now=0.0)
        for ts in (1.0, 3.0, 5.0):
            statuses, events = self.tracker.update(_det("dewalt_matkap", 0.54), now=ts)
            self.assertEqual(statuses["dewalt_matkap"].state, ItemState.PRESENT)
            self.assertEqual(len(events), 0)

        # Şimdi gerçekten çıkaralım -> MISSING
        self.tracker.update(_det("dewalt_matkap", 0.20), now=6.0)
        statuses, events = self.tracker.update(_det("dewalt_matkap", 0.20), now=9.2)
        self.assertEqual(statuses["dewalt_matkap"].state, ItemState.MISSING)
        self.assertEqual(len(events), 1)

        # MISSING iken skor sadece ölü bölgeye (0.54 < high_thresh=0.60) çıkarsa RETURNED olmamalı
        for ts in (10.0, 11.5, 13.0):
            statuses, events = self.tracker.update(_det("dewalt_matkap", 0.54), now=ts)
            self.assertEqual(statuses["dewalt_matkap"].state, ItemState.MISSING)
            self.assertEqual(len(events), 0)

    def test_confirmed_returned_duration_accounting_and_reset(self) -> None:
        # 1. Döngü: t=1.0'da çıkar, t=4.0'da TAKEN onaylanır; t=14.0'te geri konur, t=16.0'da RETURNED onaylanır
        self.tracker.update(_det("dewalt_matkap", 0.92), now=0.0)
        self.tracker.update(_det("dewalt_matkap", 0.18), now=1.0)
        _, ev_taken = self.tracker.update(_det("dewalt_matkap", 0.18), now=4.0)
        self.assertEqual(len(ev_taken), 1)
        self.assertEqual(ev_taken[0].event_type, EventType.TAKEN)

        statuses, ev_mid = self.tracker.update(_det("dewalt_matkap", 0.85), now=14.0)
        self.assertEqual(statuses["dewalt_matkap"].state, ItemState.SUSPECT_RETURNED)
        self.assertEqual(len(ev_mid), 0)

        statuses, ev_ret = self.tracker.update(_det("dewalt_matkap", 0.86), now=16.0)
        st = statuses["dewalt_matkap"]
        self.assertEqual(st.state, ItemState.PRESENT)
        self.assertIsNone(st.missing_since)
        self.assertEqual(len(ev_ret), 1)
        self.assertEqual(ev_ret[0].event_type, EventType.RETURNED)
        self.assertIsNotNone(ev_ret[0].duration_sec)
        first_dur = float(ev_ret[0].duration_sec)
        self.assertGreaterEqual(first_dur, 10.0)
        self.assertLessEqual(first_dur, 15.5)
        self.assertAlmostEqual(st.total_missing_sec, first_dur, places=2)

        # 2. Döngü: tekrar al ve geri koy -> sayaç ve toplam eksik süre doğru birikmeli
        self.tracker.update(_det("dewalt_matkap", 0.15), now=20.0)
        self.tracker.update(_det("dewalt_matkap", 0.15), now=23.2)
        self.tracker.update(_det("dewalt_matkap", 0.88), now=28.0)
        statuses, ev_ret2 = self.tracker.update(_det("dewalt_matkap", 0.88), now=30.1)
        self.assertEqual(len(ev_ret2), 1)
        second_dur = float(ev_ret2[0].duration_sec)
        st2 = statuses["dewalt_matkap"]
        self.assertEqual(st2.total_taken_count, 2)
        self.assertAlmostEqual(st2.total_missing_sec, first_dur + second_dur, places=2)

        # Reset kontrolü
        self.tracker.reset()
        all_st = self.tracker.get_all_statuses()
        self.assertEqual(all_st["dewalt_matkap"].state, ItemState.PRESENT)
        self.assertEqual(all_st["dewalt_matkap"].total_taken_count, 0)
        self.assertEqual(all_st["dewalt_matkap"].total_missing_sec, 0.0)
        self.assertEqual(len(self.tracker.get_missing_items()), 0)

    def test_datetime_timestamps_supported(self) -> None:
        t0 = self.base_time
        self.tracker.update(_det("dewalt_matkap", 0.90), now=t0)
        self.tracker.update(_det("dewalt_matkap", 0.15), now=t0 + timedelta(seconds=1))
        statuses, events = self.tracker.update(_det("dewalt_matkap", 0.15), now=t0 + timedelta(seconds=4.2))
        self.assertEqual(statuses["dewalt_matkap"].state, ItemState.MISSING)
        self.assertEqual(len(events), 1)
        self.assertIsInstance(events[0].timestamp, datetime)


if __name__ == "__main__":
    unittest.main(verbosity=2)
