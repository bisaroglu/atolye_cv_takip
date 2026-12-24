"""Train a custom 10-class YOLO11n model locally on TÜBİTAK MTA tools.

Saves best weights to `models/mta_best.pt` and runs sanity inference on
`data/demo/mta_reference.png`.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
YOLO_CFG_DIR = REPO_ROOT / ".ultralytics"
YOLO_CFG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CFG_DIR))

import cv2
from ultralytics import YOLO

TRAIN_YAML = REPO_ROOT / "configs" / "mta_yolo_train.yaml"
OUT_WEIGHTS = REPO_ROOT / "models" / "mta_best.pt"
REF_IMAGE = REPO_ROOT / "data" / "demo" / "mta_reference.png"


def main() -> int:
    if not TRAIN_YAML.is_file():
        print(f"[ERROR] Missing training YAML: {TRAIN_YAML}. Run scripts/build_yolo_training_set.py first.")
        return 1

    OUT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Starting YOLO11n CPU training using {TRAIN_YAML} ...")
    model = YOLO("yolo11n.pt")

    results = model.train(
        data=str(TRAIN_YAML),
        imgsz=416,
        epochs=20,
        batch=16,
        device="cpu",
        workers=4,
        cache=True,
        patience=8,
        project=str(REPO_ROOT / "runs" / "mta_yolo"),
        name="mta_v1",
        exist_ok=True,
        verbose=True,
    )

    best_pt = REPO_ROOT / "runs" / "mta_yolo" / "mta_v1" / "weights" / "best.pt"
    if not best_pt.is_file():
        print(f"[ERROR] Expected best weights not found at: {best_pt}")
        return 1

    shutil.copy2(best_pt, OUT_WEIGHTS)
    size_mb = OUT_WEIGHTS.stat().st_size / (1024 * 1024)
    print(f"\n[OK] Exported custom weights: {OUT_WEIGHTS} ({size_mb:.2f} MB)")

    # Print validation metrics
    metrics = getattr(results, "results_dict", None) or {}
    if metrics:
        print("[METRICS] Validation summary:")
        for key in (
            "metrics/precision(B)",
            "metrics/recall(B)",
            "metrics/mAP50(B)",
            "metrics/mAP50-95(B)",
        ):
            if key in metrics:
                print(f"   {key}: {float(metrics[key]):.4f}")

    # Sanity inference on data/demo/mta_reference.png
    if REF_IMAGE.is_file():
        print(f"\n[SANITY] Running inference on {REF_IMAGE} ...")
        trained = YOLO(str(OUT_WEIGHTS))
        img = cv2.imread(str(REF_IMAGE))
        preds = trained.predict(img, conf=0.25, verbose=False)
        boxes = getattr(preds[0], "boxes", None) if preds else None
        if boxes is None or len(boxes) == 0:
            print("   (No detections at conf>=0.25)")
        else:
            names = trained.names
            for xyxy, conf_val, cls_id in zip(
                boxes.xyxy.cpu().numpy(),
                boxes.conf.cpu().numpy(),
                boxes.cls.cpu().numpy().astype(int),
            ):
                x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
                cls_name = names.get(int(cls_id), str(cls_id)) if isinstance(names, dict) else names[int(cls_id)]
                print(f"   - {cls_name:<24} conf={float(conf_val):.3f} box=({x1},{y1},{x2-x1},{y2-y1})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
