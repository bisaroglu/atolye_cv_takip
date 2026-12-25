"""Make ONNX copies of the two recognition models, which run almost twice as fast on a CPU.

    pip install onnx onnxruntime
    python scripts/export_onnx.py

The app uses models/mta_best.onnx and models/mta_classifier.onnx by itself from then on (config:
`runtime`). Run this again after training: a copy that is older than its .pt file is ignored.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # never install packages behind the user's back
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from src.detectors.tool_classifier import CROP_SIZE
from src.detectors.yolo_detector import CLASSIFIER_FILE, YOLODetector
from src.paths import read_image

MODELS = REPO_ROOT / "models"
MAX_DIFFERENCE = 0.02  # between the probabilities of the two runtimes


def export(weights: Path, image_size: Optional[int] = None) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    size = image_size or int(model.overrides.get("imgsz", 640))
    return Path(model.export(format="onnx", dynamic=True, simplify=False, imgsz=size))


def compare(finder: Path, photos: List[Path], repeat: int = 5) -> float:
    """Print the time per photo for both runtimes; returns the largest difference between their answers."""
    images = [read_image(p) for p in photos]
    answers = {}
    print(f"\n{'':<14}{'1. aşama':>10}{'2. aşama':>10}{'Toplam':>10}   (ms, fotoğraf başına)")
    for runtime in ("torch", "onnx"):
        detector = YOLODetector(str(finder), free_placement=True, runtime=runtime)
        detector.scan(images[0])
        times, answers[runtime] = [], []
        for image in images:
            runs = []
            for _ in range(repeat):
                found = detector.scan(image, conf=0.3)
                runs.append((detector.last_timing["finder_ms"], detector.last_timing["classifier_ms"]))
            times.append(np.median(runs, axis=0))
            answers[runtime].append({(d["class_name"], round(d["bbox"][0] / 8)): d["conf"] for d in found})
        first, second = np.mean(times, axis=0)
        print(f"{detector.active_runtime:<14}{first:>10.0f}{second:>10.0f}{first + second:>10.0f}")
    differences = [
        abs(a.get(key, 0.3) - b.get(key, 0.3))
        for a, b in zip(answers["torch"], answers["onnx"]) for key in {*a, *b}
    ]
    return max(differences, default=0.0)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=MODELS / "mta_best.pt", help="first stage; the second lies beside it")
    args = parser.parse_args(argv)

    missing = [name for name in ("onnx", "onnxruntime") if not _installed(name)]
    if missing:
        print(f"[HATA] Eksik paket: {', '.join(missing)}. Kurmak için: pip install onnx onnxruntime")
        return 1
    started = time.time()
    for weights, size in ((args.weights, None), (args.weights.with_name(CLASSIFIER_FILE), CROP_SIZE)):
        if not weights.is_file():
            print(f"[HATA] Model bulunamadı: {weights}")
            return 1
        out = export(weights, size)
        print(f"[OK] {out} ({out.stat().st_size / 1e6:.0f} MB)")

    photos = sorted((REPO_ROOT / "data" / "mta_dataset_raw" / "images").rglob("img_*.jpg"))[:8]
    if photos:
        difference = compare(args.weights, photos)
        print(f"\nİki yöntemin güven değerleri arasındaki en büyük fark: {difference:.3f}")
        if difference > MAX_DIFFERENCE:
            print("[!] Fark beklenenden büyük. ONNX dosyalarını silerseniz uygulama PyTorch ile çalışır.")
            return 2
    print(f"[OK] Bitti ({time.time() - started:.0f} sn). Uygulama artık ONNX kopyalarını kullanır.")
    return 0


def _installed(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
