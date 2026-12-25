"""Measure recognition on the labelled workshop photos, with the same code the app uses.

    python scripts/evaluate_recognition.py
    python scripts/evaluate_recognition.py --only img_89025 vid_89057_f00630     # photos kept out of training

Prints found and rightly named tools, a summary of the mix-ups and how long each stage takes. `--runtime`
compares PyTorch with ONNX Runtime; `--video` also measures the speed on a still camera picture, where
places that do not change keep their name.

Photos the models were trained on give a flattering result. To measure honestly, build the training
set with `--exclude <photos>`, train, and evaluate with `--only <the same photos>`.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from src.detectors import YOLODetector
from src.detectors.onnx_models import RUNTIMES
from src.handheld import overlap
from src.paths import read_image
from src.tool_catalog import CLASS_NAMES, display_name

RAW_DIR = REPO_ROOT / "data" / "mta_dataset_raw"
SAME_PLACE = 0.45  # IoU from which a box counts as pointing at the labelled tool


def _labels(path: Path, width: int, height: int) -> List[Tuple[str, Tuple[int, int, int, int]]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cls, xc, yc, w, h = (float(v) for v in line.split())
        box = ((xc - w / 2) * width, (yc - h / 2) * height, w * width, h * height)
        out.append((CLASS_NAMES[int(cls)], tuple(round(v) for v in box)))
    return out


def print_confusion(pairs: Counter) -> None:
    """Rows of the confusion matrix that are not on its diagonal: what was taken for what, and how often."""
    wrong = Counter({(cls, guess): n for (cls, guess), n in pairs.items() if cls != guess})
    seen = Counter()
    for (cls, _), n in pairs.items():
        seen[cls] += n
    print("\nKarışıklık özeti (bulunan aletler)")
    print(f"  Doğru: {sum(pairs.values()) - sum(wrong.values())} / {sum(pairs.values())}")
    if not wrong:
        print("  Karıştırılan alet yok.")
        return
    print(f"  {'Gerçekte':<28}{'Sanılan':<28}{'Kaç kez':>8}{'Pay':>7}")
    for (cls, guess), n in wrong.most_common(15):
        print(f"  {display_name(cls):<28}{display_name(guess):<28}{n:>8}{n / seen[cls]:>7.0%}")


def print_latency(title: str, timings: Sequence[Dict[str, float]]) -> None:
    """Time per frame of both stages: median, and the slowest of twenty."""
    first = np.array([t["finder_ms"] for t in timings])
    second = np.array([t["classifier_ms"] for t in timings])
    total = first + second
    crops = np.mean([t["classified"] for t in timings])
    saved = np.mean([t["reused"] for t in timings])
    print(f"\n{title} ({len(timings)} kare)")
    print(f"  {'':<34}{'ortanca':>9}{'%95':>8}")
    for name, values in (("1. aşama, aleti bulma (ms)", first), ("2. aşama, adını koyma (ms)", second), ("Toplam (ms)", total)):
        print(f"  {name:<34}{np.median(values):>9.0f}{np.percentile(values, 95):>8.0f}")
    print(f"  Saniyede {1000 / total.mean():.1f} kare. Kare başına {crops:.1f} kırpıntı sınıflandırıldı, {saved:.1f} tanesi hatırlandı.")


def camera_frames(photo: np.ndarray, count: int = 40) -> List[np.ndarray]:
    """What a camera that does not move sees: the same picture with fresh noise."""
    rng = np.random.default_rng(0)
    noise = [rng.normal(0, 4, photo.shape).astype(np.int16) for _ in range(4)]
    return [np.clip(photo + np.roll(noise[i % 4], 7 * i, 1), 0, 255).astype(np.uint8) for i in range(count)]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default="models/mta_best.pt")
    parser.add_argument("--only", nargs="*", default=[], help="photo names (the beginning is enough)")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--runtime", choices=RUNTIMES, default="auto")
    parser.add_argument("--video", action="store_true", help="also measure the speed on a still camera picture")
    args = parser.parse_args(argv)

    detector = YOLODetector(weights_path=args.weights, free_placement=True, runtime=args.runtime)
    photos = [p for p in sorted((RAW_DIR / "images").rglob("*.jpg")) if not args.only or p.stem.startswith(tuple(args.only))]
    seen: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0])  # labelled, found, named right
    pairs: Counter = Counter()  # (labelled tool, recognised tool) -> how often
    false_alarms = 0
    timings: List[Dict[str, float]] = []
    busiest: Tuple[int, Optional[np.ndarray]] = (0, None)
    if photos:
        detector.scan(read_image(photos[0]))  # the first run is slow and would spoil the times
    for photo in photos:
        image = read_image(photo)
        labels = _labels(RAW_DIR / "labels" / photo.parent.name / f"{photo.stem}.txt", image.shape[1], image.shape[0])
        found = detector.scan(image, conf=args.conf)
        timings.append(detector.last_timing)
        busiest = max(busiest, (len(detector.last_boxes), image), key=lambda b: b[0])
        used = set()
        for cls, box in labels:
            here = [i for i, d in enumerate(found) if overlap(box, d["bbox"])[0] >= SAME_PLACE]
            right = [i for i in here if found[i]["class_name"] == cls and i not in used]
            seen[cls][0] += 1
            seen[cls][1] += bool(here)
            if right:
                seen[cls][2] += 1
                used.add(right[0])
                pairs[(cls, cls)] += 1
            elif here:
                pairs[(cls, found[here[0]]["class_name"])] += 1
        false_alarms += sum(
            all(overlap(box, d["bbox"])[0] < SAME_PLACE for _, box in labels) for d in found
        )

    print(f"{'Alet':<30}{'Etiket':>8}{'Bulundu':>9}{'Doğru':>7}")
    for cls in CLASS_NAMES:
        if cls in seen:
            print(f"{display_name(cls):<30}{seen[cls][0]:>8}{seen[cls][1]:>9}{seen[cls][2]:>7}")
    total, hit, right = (sum(v[i] for v in seen.values()) for i in range(3))
    print(f"\n{len(photos)} fotoğraf, {total} alet: {hit / max(1, total):.0%} bulundu, {right / max(1, total):.0%} doğru adlandırıldı")
    print(f"Bulunanların {right / max(1, hit):.0%} kadarı doğru. Alet olmayan yerde {false_alarms} yanlış kutu.")
    print_confusion(pairs)
    if timings:
        print_latency(f"Süre, {detector.active_runtime}, fotoğraflar", timings)
    if args.video and busiest[1] is not None:
        for title, resting in (("her şey her karede sınıflandırılırsa", None), ("değişmeyen yerler hatırlanınca", True)):
            timings, background = [], []
            for i, frame in enumerate(camera_frames(busiest[1])):
                detector.scan(frame, background=background if resting else None, t=i / 5)
                background = [box for box, _ in detector.last_boxes]
                timings.append(detector.last_timing)
            print_latency(f"Sabit kamera, {title}", timings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
