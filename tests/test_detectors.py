"""Dedektör (ROIDetector, HybridDetector, YOLODetector) ve Hizalama (BoardAligner) birim testleri."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.alignment import BoardAligner, generate_aruco_sheet
from src.detectors import (
    HybridDetector,
    ROIDetector,
    YOLODetector,
    create_detector,
)
from src.models import DetectionResult, ZoneSpec


def _build_synthetic_board(width: int = 640, height: int = 480) -> tuple[np.ndarray, np.ndarray, list[ZoneSpec]]:
    """ArUco işaretçili, dokulu pegboard arka planı ve 2 sentetik alet içeren test sahnesi üretir."""
    rng = np.random.default_rng(42)
    empty_bg = np.full((height, width, 3), (58, 64, 72), dtype=np.uint8)

    # Pegboard delik dokusu ve hafif gradyan (ORB anahtar noktaları + gerçekçi kenar dokusu için)
    for y in range(20, height - 20, 24):
        for x in range(20, width - 20, 24):
            cv2.circle(empty_bg, (x, y), 2, (36, 40, 46), -1)
    noise = rng.integers(-5, 6, size=empty_bg.shape, dtype=np.int16)
    empty_bg = np.clip(empty_bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # 4 köşeye DICT_4X4_50 ArUco işaretçileri (ID 0=TL, 1=TR, 2=BR, 3=BL)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_px = 56
    pad = 8
    total_px = marker_px + 2 * pad
    margin = 42  # Dönme/kayma altında tüm işaretçiler kare içinde kalsın
    corners_xy = {
        0: (margin, margin),
        1: (width - margin - total_px, margin),
        2: (width - margin - total_px, height - margin - total_px),
        3: (margin, height - margin - total_px),
    }
    for marker_id, (mx, my) in corners_xy.items():
        empty_bg[my : my + total_px, mx : mx + total_px] = 255
        marker_img = cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_px)
        marker_bgr = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)
        empty_bg[my + pad : my + pad + marker_px, mx + pad : mx + pad + marker_px] = marker_bgr

    ref_bgr = empty_bg.copy()

    # Alet 1: Sarı-siyah matkap silueti
    z1 = ZoneSpec(
        item_id="dewalt_matkap",
        name="DeWalt Akülü Matkap",
        bbox=(150, 150, 130, 110),
        category="elektrikli",
        low_thresh=0.48,
        high_thresh=0.60,
    )
    cv2.rectangle(ref_bgr, (170, 168), (258, 205), (20, 185, 245), -1)
    cv2.rectangle(ref_bgr, (198, 205), (228, 248), (25, 30, 35), -1)
    cv2.rectangle(ref_bgr, (158, 178), (172, 196), (180, 185, 195), -1)
    cv2.line(ref_bgr, (175, 186), (250, 186), (20, 20, 20), 3)
    cv2.circle(ref_bgr, (242, 186), 8, (40, 40, 40), -1)

    # Alet 2: Kırmızı-metalik kargaburun silueti
    z2 = ZoneSpec(
        item_id="kargaburun",
        name="Kargaburun",
        bbox=(360, 155, 120, 125),
        category="el_aleti",
        low_thresh=0.48,
        high_thresh=0.60,
    )
    cv2.line(ref_bgr, (395, 262), (416, 205), (30, 45, 220), 10)
    cv2.line(ref_bgr, (445, 262), (424, 205), (30, 45, 220), 10)
    pts = np.array([[412, 205], [428, 205], [420, 165]], dtype=np.int32)
    cv2.fillPoly(ref_bgr, [pts], (195, 205, 210))
    cv2.circle(ref_bgr, (420, 205), 6, (90, 95, 100), -1)

    return empty_bg, ref_bgr, [z1, z2]


class TestROIDetector(unittest.TestCase):
    """Çok ipuçlu (SSIM + LAB-CLAHE + Canny + HSV + Hareket) ROIDetector testleri."""

    def setUp(self) -> None:
        self.empty_bg, self.ref_bgr, self.zones = _build_synthetic_board()

    def test_present_vs_removed_score_separation(self) -> None:
        detector = ROIDetector(zones=self.zones, ref_bgr=self.ref_bgr)

        rng = np.random.default_rng(7)
        present_frame = np.clip(
            self.ref_bgr.astype(np.int16) + rng.integers(-2, 3, size=self.ref_bgr.shape, dtype=np.int16),
            0,
            255,
        ).astype(np.uint8)

        res_present = detector.detect(present_frame)
        self.assertIn("dewalt_matkap", res_present)
        self.assertIn("kargaburun", res_present)

        drill_ok = res_present["dewalt_matkap"]
        self.assertIsInstance(drill_ok, DetectionResult)
        self.assertGreater(drill_ok.present_score, 0.80)
        self.assertTrue(drill_ok.is_present_raw)
        self.assertEqual(drill_ok.bbox, self.zones[0].bbox)
        for key in ("ssim", "edge", "hsv"):
            self.assertIn(key, drill_ok.details)

        # Matkabı sahneden kaldır (boş pegboard arka planı ortaya çıksın)
        removed_frame = present_frame.copy()
        x, y, w, h = self.zones[0].bbox
        removed_frame[y : y + h, x : x + w] = self.empty_bg[y : y + h, x : x + w]

        # İlk geçişte hareket farkı yüksek olabilir; ikinci sabit karede kararlı skoru doğrula
        detector.detect(removed_frame)
        res_removed = detector.detect(removed_frame)

        self.assertLess(res_removed["dewalt_matkap"].present_score, 0.45)
        self.assertFalse(res_removed["dewalt_matkap"].is_present_raw)
        self.assertGreater(res_removed["kargaburun"].present_score, 0.80)
        self.assertTrue(res_removed["kargaburun"].is_present_raw)

    def test_lighting_shift_invariance_clahe(self) -> None:
        detector = ROIDetector(zones=self.zones, ref_bgr=self.ref_bgr)

        bright_frame = np.clip(self.ref_bgr.astype(np.float32) * 1.25, 0, 255).astype(np.uint8)
        dim_frame = np.clip(self.ref_bgr.astype(np.float32) * 0.75, 0, 255).astype(np.uint8)

        detector.detect(bright_frame)
        res_bright = detector.detect(bright_frame)
        for item_id, det in res_bright.items():
            self.assertGreaterEqual(
                det.present_score,
                0.60,
                f"+%25 parlaklık artışında {item_id} skoru yüksek eşik (0.60) altına düştü: {det.present_score:.3f}",
            )

        detector.detect(dim_frame)
        res_dim = detector.detect(dim_frame)
        for item_id, det in res_dim.items():
            self.assertGreaterEqual(
                det.present_score,
                0.60,
                f"-%25 loş ışıkta {item_id} skoru yüksek eşik (0.60) altına düştü: {det.present_score:.3f}",
            )

        # Loş ışıkta bile kaldırılan alet düşük eşiğin altında kalmalı
        dim_removed = dim_frame.copy()
        x, y, w, h = self.zones[0].bbox
        dim_bg = np.clip(self.empty_bg.astype(np.float32) * 0.75, 0, 255).astype(np.uint8)
        dim_removed[y : y + h, x : x + w] = dim_bg[y : y + h, x : x + w]
        detector.detect(dim_removed)
        res_dim_removed = detector.detect(dim_removed)
        self.assertLess(res_dim_removed["dewalt_matkap"].present_score, 0.48)

    def test_hand_occlusion_motion_flag(self) -> None:
        detector = ROIDetector(zones=self.zones, ref_bgr=self.ref_bgr, motion_thresh=24.0)
        # Kare 1: referans ile aynı (önceki gri kare tamponunu başlatır)
        res_init = detector.detect(self.ref_bgr)
        self.assertFalse(res_init["dewalt_matkap"].occluded)

        # Kare 2: matkap ROI'si üzerinden geçen el/kol silueti
        hand_frame = self.ref_bgr.copy()
        x, y, w, h = self.zones[0].bbox
        cv2.rectangle(hand_frame, (x + 5, y + 5), (x + w - 5, y + h - 5), (145, 175, 225), -1)

        res_hand = detector.detect(hand_frame)
        self.assertTrue(
            res_hand["dewalt_matkap"].occluded,
            "El geçişi sırasında yüksek kare farkı occluded=True üretmeliydi.",
        )
        self.assertFalse(
            res_hand["kargaburun"].occluded,
            "Dokunulmayan ROI'de occluded=False kalmalıydı.",
        )

    def test_ablation_absdiff_only_mode(self) -> None:
        abs_det = ROIDetector(zones=self.zones, ref_bgr=self.ref_bgr, ablation_absdiff_only=True)
        multi_det = ROIDetector(zones=self.zones, ref_bgr=self.ref_bgr, ablation_absdiff_only=False)

        res_same = abs_det.detect(self.ref_bgr)
        self.assertGreater(res_same["dewalt_matkap"].present_score, 0.90)

        # Güçlü global aydınlatma ofseti altında CLAHE tabanlı dedektör naive absdiff'ten daha dayanıklı olmalı
        shifted = np.clip(self.ref_bgr.astype(np.int16) + 55, 0, 255).astype(np.uint8)
        abs_det.detect(shifted)
        res_abs_shift = abs_det.detect(shifted)
        multi_det.detect(shifted)
        res_multi_shift = multi_det.detect(shifted)

        self.assertGreaterEqual(res_abs_shift["dewalt_matkap"].present_score, 0.0)
        self.assertLessEqual(res_abs_shift["dewalt_matkap"].present_score, 1.0)
        self.assertGreater(
            res_multi_shift["dewalt_matkap"].present_score,
            res_abs_shift["dewalt_matkap"].present_score,
        )

    def test_edge_clipped_zone_does_not_crash(self) -> None:
        edge_zone = ZoneSpec(item_id="kenar_alet", name="Kenar Test", bbox=(590, 430, 80, 80))
        detector = ROIDetector(zones=[edge_zone], ref_bgr=self.ref_bgr)
        res = detector.detect(self.ref_bgr)
        self.assertIn("kenar_alet", res)
        self.assertGreaterEqual(res["kenar_alet"].present_score, 0.0)


class TestBoardAligner(unittest.TestCase):
    """ArUco DICT_4X4_50 homografi ve ORB yedek hizalama testleri."""

    def setUp(self) -> None:
        self.empty_bg, self.ref_bgr, self.zones = _build_synthetic_board()

    def test_aruco_warp_recovery_translation_rotation_scale(self) -> None:
        aligner = BoardAligner(use_aruco=True, use_orb_fallback=True)
        info = aligner.set_reference(self.ref_bgr)
        self.assertIsInstance(info, dict)

        h, w = self.ref_bgr.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle=3.2, scale=0.96)
        M[0, 2] += 10.0
        M[1, 2] -= 7.0
        warped = cv2.warpAffine(self.ref_bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

        aligned_bgr, was_aligned, method_name = aligner.align(warped)
        self.assertTrue(was_aligned, f"ArUco hizalama başarısız oldu (method={method_name})")
        self.assertIn("aruco", method_name.lower())
        self.assertEqual(aligned_bgr.shape, self.ref_bgr.shape)

        # Hizalama sonrası ROI skoru hizalanmamış görüntüden belirgin biçimde yüksek olmalı
        det_raw = ROIDetector(zones=self.zones, ref_bgr=self.ref_bgr)
        det_aligned = ROIDetector(zones=self.zones, ref_bgr=self.ref_bgr)
        raw_score = det_raw.detect(warped)["dewalt_matkap"].present_score
        aligned_score = det_aligned.detect(aligned_bgr)["dewalt_matkap"].present_score

        self.assertGreater(aligned_score, 0.72)
        self.assertGreater(aligned_score, raw_score)

    def test_orb_fallback_when_aruco_markers_obscured(self) -> None:
        # ORB için zengin iç doku ekle
        textured_ref = self.ref_bgr.copy()
        rng = np.random.default_rng(123)
        for _ in range(45):
            pt1 = (int(rng.integers(120, 520)), int(rng.integers(110, 370)))
            pt2 = (pt1[0] + int(rng.integers(12, 35)), pt1[1] + int(rng.integers(12, 35)))
            color = tuple(int(c) for c in rng.integers(80, 230, size=3))
            cv2.rectangle(textured_ref, pt1, pt2, color, 2)

        aligner = BoardAligner(use_aruco=True, use_orb_fallback=True)
        aligner.set_reference(textured_ref)

        # 3 ArUco işaretçisini kapat (yalnızca 1 işaretçi kalsın -> len(shared_ids) < 2) ve hafif öteleme uygula
        h, w = textured_ref.shape[:2]
        M = np.float32([[1, 0, 7.0], [0, 1, -5.0]])
        shifted = cv2.warpAffine(textured_ref, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        cv2.rectangle(shifted, (0, 0), (130, 130), (60, 60, 60), -1)
        cv2.rectangle(shifted, (w - 130, 0), (w, 130), (60, 60, 60), -1)
        cv2.rectangle(shifted, (w - 130, h - 130), (w, h), (60, 60, 60), -1)

        aligned_bgr, was_aligned, method_name = aligner.align(shifted)
        self.assertTrue(was_aligned, f"ORB yedek hizalama devreye girmeliydi (method={method_name})")
        self.assertIn("orb", method_name.lower())
        self.assertEqual(aligned_bgr.shape, textured_ref.shape)

    def test_generate_aruco_sheet_creates_detectable_markers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "aruco_sheet.png"
            returned_path = generate_aruco_sheet(out_path, marker_px=200)
            self.assertEqual(Path(returned_path), out_path)
            self.assertTrue(out_path.exists())
            self.assertGreater(out_path.stat().st_size, 5_000)

            sheet_bgr = cv2.imread(str(out_path))
            self.assertIsNotNone(sheet_bgr)

            aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
            _, ids, _ = detector.detectMarkers(sheet_bgr)
            self.assertIsNotNone(ids, "Üretilen ArUco sayfasında işaretçiler algılanamadı.")
            detected_ids = {int(i) for i in ids.flatten()}
            self.assertEqual(detected_ids, {0, 1, 2, 3})


class TestHybridAndYOLODetector(unittest.TestCase):
    """HybridDetector geri dönüşü (fallback), fabrika fonksiyonu ve YOLO ortam koruması testleri."""

    def setUp(self) -> None:
        self.empty_bg, self.ref_bgr, self.zones = _build_synthetic_board()

    def test_hybrid_fallback_when_yolo_is_none(self) -> None:
        roi_det = ROIDetector(zones=self.zones, ref_bgr=self.ref_bgr)
        hybrid = HybridDetector(roi_detector=roi_det, yolo_detector=None, roi_weight=0.6)
        res = hybrid.detect(self.ref_bgr)
        self.assertEqual(set(res.keys()), {"dewalt_matkap", "kargaburun"})
        self.assertGreater(res["dewalt_matkap"].present_score, 0.80)

        # create_detector fabrika modları
        det_roi = create_detector("roi", self.zones, ref_bgr=self.ref_bgr)
        det_abs = create_detector("absdiff", self.zones, ref_bgr=self.ref_bgr)
        det_hyb = create_detector("hybrid", self.zones, ref_bgr=self.ref_bgr, yolo_weights="models/_nonexistent_fallback_test.pt")
        self.assertGreater(det_roi.detect(self.ref_bgr)["dewalt_matkap"].present_score, 0.80)
        self.assertGreater(det_abs.detect(self.ref_bgr)["dewalt_matkap"].present_score, 0.80)
        self.assertGreater(det_hyb.detect(self.ref_bgr)["dewalt_matkap"].present_score, 0.80)

    def test_yolo_config_dir_guard_and_missing_weights_error(self) -> None:
        yolo_src_path = PROJECT_ROOT / "src" / "detectors" / "yolo_detector.py"
        self.assertTrue(yolo_src_path.exists())
        src_text = yolo_src_path.read_text(encoding="utf-8")
        self.assertIn("YOLO_CONFIG_DIR", src_text)

        # YOLO_CONFIG_DIR ortam değişkeni tanımlı olmalı
        self.assertTrue(bool(os.environ.get("YOLO_CONFIG_DIR")))

        missing_weights = str(PROJECT_ROOT / "models" / "_olmayan_agirlik_dosyasi_.pt")
        with self.assertRaises(FileNotFoundError):
            yolo_det = YOLODetector(weights_path=missing_weights, zones=self.zones)
            yolo_det.detect(self.ref_bgr)

    def test_yolo_free_loads_custom_model_and_detects_mta_tools(self) -> None:
        weights = PROJECT_ROOT / "models" / "mta_best.pt"
        ref_path = PROJECT_ROOT / "data" / "demo" / "mta_reference.png"
        if not weights.is_file() or not ref_path.is_file():
            self.skipTest("models/mta_best.pt or demo reference image not available yet")
        if importlib.util.find_spec("ultralytics") is None:
            self.skipTest("opsiyonel 'ultralytics' paketi kurulu değil")

        from src.config import load_zones

        zones, _ = load_zones(PROJECT_ROOT / "configs" / "demo_zones.json")
        det = create_detector("yolo_free", zones=zones, yolo_weights=str(weights))
        ref_bgr = cv2.imread(str(ref_path))
        self.assertIsNotNone(ref_bgr)

        results = det.detect(ref_bgr)
        self.assertTrue(hasattr(det, "last_raw_detections"))
        self.assertGreaterEqual(len(det.last_raw_detections), 3)
        detected_present = [k for k, v in results.items() if v.is_present_raw]
        self.assertGreaterEqual(len(detected_present), 3)
        self.assertEqual(next(iter(results.values())).method, "yolo_free")


if __name__ == "__main__":
    unittest.main(verbosity=2)
