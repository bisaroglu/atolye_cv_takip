"""Ultralytics YOLOv8/YOLO11 object detector mapped onto calibrated workshop zones."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# CRITICAL: redirect Ultralytics config/cache inside workspace BEFORE importing ultralytics
os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parents[2] / ".ultralytics"),
)

import numpy as np

from src.detectors.base import BaseDetector
from src.models import DetectionResult, ZoneSpec


def _compute_iou_and_containment(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> Tuple[float, float]:
    """Compute (IoU, intersection_over_box_a) for two (x, y, w, h) boxes."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ax2, ay2 = ax + max(0.0, aw), ay + max(0.0, ah)
    bx2, by2 = bx + max(0.0, bw), by + max(0.0, bh)

    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0, 0.0

    area_a = max(1e-6, (ax2 - ax) * (ay2 - ay))
    area_b = max(1e-6, (bx2 - bx) * (by2 - by))
    union = max(1e-6, area_a + area_b - inter)
    return float(inter / union), float(inter / area_a)


TURKISH_CLASS_LABELS: Dict[str, str] = {
    "izeltas_tornavida": "İzeltaş Tornavida",
    "aixun_havya_istasyonu": "AiXun Havya İstasyonu",
    "pcb_tutucu_mengene": "PCB Tutucu Mengene",
    "buyutecli_tutucu": "Büyüteçli Tutucu",
    "multimetre": "Multimetre",
    "quick_861de_sicak_hava": "Quick 861DE Sıcak Hava",
    "dewalt_matkap": "DeWalt Akülü Matkap",
    "kargaburun": "Kargaburun",
    "sikma_pensesi": "Sıkma Pensesi",
    "izeltas_sac_makasi": "İzeltaş Sac Makası",
}


class YOLODetector(BaseDetector):
    """Zone-aware or free-placement YOLO detector for TÜBİTAK MTA tools."""

    def __init__(
        self,
        weights_path: str = "models/mta_best.pt",
        zones: Optional[List[ZoneSpec]] = None,
        conf_thresh: float = 0.35,
        iou_match_thresh: float = 0.25,
        free_placement: bool = False,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.zones: List[ZoneSpec] = list(zones) if zones is not None else []
        self.conf_thresh: float = float(conf_thresh)
        self.iou_match_thresh: float = float(iou_match_thresh)
        self.free_placement: bool = bool(free_placement)
        self.last_raw_detections: List[Dict[str, Any]] = []
        self._model: Any = None
        self._class_names: Dict[int, str] = {}

        self._load_model()

    def _load_model(self) -> None:
        if not self.weights_path.is_file():
            raise FileNotFoundError(
                f"YOLO ağırlık dosyası bulunamadı: '{self.weights_path}'. "
                "Lütfen eğitilmiş 'mta_best.pt' modelini 'models/' klasörüne yerleştirin "
                "veya detector_mode olarak 'roi' kullanın."
            )
        Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
        from ultralytics import YOLO

        self._model = YOLO(str(self.weights_path))
        names = getattr(self._model, "names", {})
        if isinstance(names, dict):
            self._class_names = {int(k): str(v) for k, v in names.items()}
        elif isinstance(names, (list, tuple)):
            self._class_names = {idx: str(v) for idx, v in enumerate(names)}

    def set_reference(self, ref_bgr: np.ndarray, zones: List[ZoneSpec]) -> None:
        """Update active zones (YOLO does not require a pixel reference template)."""
        self.zones = list(zones)

    def detect(self, frame_bgr: np.ndarray) -> Dict[str, DetectionResult]:
        """Run YOLO inference once on frame_bgr and match predictions (zone IoU or free-placement)."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame cannot be None or empty.")
        if self._model is None:
            self._load_model()

        preds_raw = self._model.predict(frame_bgr, conf=self.conf_thresh, verbose=False)
        parsed_preds: List[Tuple[Tuple[float, float, float, float], float, str, int]] = []
        raw_list: List[Dict[str, Any]] = []

        if preds_raw:
            boxes = getattr(preds_raw[0], "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy_arr = boxes.xyxy.cpu().numpy()
                conf_arr = boxes.conf.cpu().numpy()
                cls_arr = boxes.cls.cpu().numpy().astype(int)
                for xyxy, conf_val, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                    x1, y1, x2, y2 = (float(v) for v in xyxy)
                    bw = max(1.0, x2 - x1)
                    bh = max(1.0, y2 - y1)
                    cls_id_int = int(cls_id)
                    cls_name = self._class_names.get(cls_id_int, str(cls_id_int))
                    conf_f = float(conf_val)
                    parsed_preds.append(((x1, y1, bw, bh), conf_f, cls_name, cls_id_int))
                    tr_name = TURKISH_CLASS_LABELS.get(cls_name.strip().lower(), cls_name)
                    raw_list.append(
                        {
                            "bbox": (int(round(x1)), int(round(y1)), int(round(bw)), int(round(bh))),
                            "class_id": cls_id_int,
                            "class_name": cls_name,
                            "display_name": tr_name,
                            "conf": conf_f,
                        }
                    )

        raw_list.sort(key=lambda item: item["conf"], reverse=True)
        self.last_raw_detections = raw_list

        results: Dict[str, DetectionResult] = {}

        # Free-placement with no calibrated zones: return live detections keyed by class_name
        if self.free_placement and not self.zones:
            best_by_cls: Dict[str, Tuple[Tuple[float, float, float, float], float, int]] = {}
            counts: Dict[str, int] = {}
            for p_box, p_conf, p_cls, _ in parsed_preds:
                key = p_cls.strip().lower()
                counts[key] = counts.get(key, 0) + 1
                if key not in best_by_cls or p_conf > best_by_cls[key][1]:
                    best_by_cls[key] = (p_box, p_conf, counts[key])
            for key, (p_box, p_conf, _) in best_by_cls.items():
                calibrated_conf = min(1.0, 0.35 + 0.65 * p_conf)
                results[key] = DetectionResult(
                    item_id=key,
                    present_score=float(np.clip(calibrated_conf, 0.0, 1.0)),
                    is_present_raw=True,
                    occluded=False,
                    method="yolo_free",
                    bbox=(int(round(p_box[0])), int(round(p_box[1])), int(round(p_box[2])), int(round(p_box[3]))),
                    details={
                        "yolo_conf": round(p_conf, 4),
                        "matched_count": float(counts[key]),
                        "expected_count": 1.0,
                        "best_iou": 1.0,
                    },
                )
            return results

        for z in self.zones:
            z_box = (float(z.bbox[0]), float(z.bbox[1]), float(z.bbox[2]), float(z.bbox[3]))
            expected = max(1, int(z.expected_count))
            target_cls = z.yolo_class.strip().lower() if z.yolo_class else z.item_id.strip().lower()

            matched: List[Tuple[float, float, Tuple[float, float, float, float]]] = []  # (conf, iou, box)
            for p_box, p_conf, p_cls, _ in parsed_preds:
                p_cls_norm = p_cls.strip().lower()
                if self.free_placement:
                    if p_cls_norm != target_cls:
                        continue
                    iou, _ = _compute_iou_and_containment(p_box, z_box)
                    matched.append((p_conf, iou, p_box))
                else:
                    if z.yolo_class and p_cls_norm != target_cls:
                        continue
                    iou, containment = _compute_iou_and_containment(p_box, z_box)
                    if iou >= self.iou_match_thresh or containment >= 0.55:
                        matched.append((p_conf, iou, p_box))

            matched.sort(key=lambda item: item[0], reverse=True)
            top_matched = matched[:expected]
            matched_count = len(matched)

            if not top_matched:
                present_score = 0.0
                mean_conf = 0.0
                best_iou = 0.0
                out_bbox = z.bbox
            else:
                count_ratio = min(1.0, len(top_matched) / float(expected))
                mean_conf = float(np.mean([m[0] for m in top_matched]))
                best_iou = float(max(m[1] for m in top_matched))
                calibrated_conf = min(1.0, 0.35 + 0.65 * mean_conf)
                present_score = float(np.clip(count_ratio * calibrated_conf, 0.0, 1.0))
                if self.free_placement:
                    bx, by, bw, bh = top_matched[0][2]
                    out_bbox = (int(round(bx)), int(round(by)), int(round(bw)), int(round(bh)))
                else:
                    out_bbox = z.bbox

            results[z.item_id] = DetectionResult(
                item_id=z.item_id,
                present_score=present_score,
                is_present_raw=bool(present_score >= z.low_thresh),
                occluded=False,
                method="yolo_free" if self.free_placement else "yolo",
                bbox=out_bbox,
                details={
                    "yolo_conf": round(mean_conf, 4),
                    "matched_count": float(matched_count),
                    "expected_count": float(expected),
                    "best_iou": round(best_iou, 4),
                },
            )

        return results
