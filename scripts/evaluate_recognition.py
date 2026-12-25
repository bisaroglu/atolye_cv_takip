"""Measure recognition on the labelled workshop photos, with the same code the app uses.

    python scripts/evaluate_recognition.py
    python scripts/evaluate_recognition.py --only img_89025 vid_89057_f00630     # photos kept out of training

Photos the models were trained on give a flattering result. To measure honestly, build the training
set with `--exclude <photos>`, train, and evaluate with `--only <the same photos>`.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.detectors import YOLODetector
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


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default="models/mta_best.pt")
    parser.add_argument("--only", nargs="*", default=[], help="photo names (the beginning is enough)")
    parser.add_argument("--conf", type=float, default=0.5)
    args = parser.parse_args(argv)

    detector = YOLODetector(weights_path=args.weights, free_placement=True)
    photos = [p for p in sorted((RAW_DIR / "images").rglob("*.jpg")) if not args.only or p.stem.startswith(tuple(args.only))]
    seen: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0])  # labelled, found, named right
    mistakes: Counter = Counter()
    false_alarms = 0
    for photo in photos:
        image = read_image(photo)
        labels = _labels(RAW_DIR / "labels" / photo.parent.name / f"{photo.stem}.txt", image.shape[1], image.shape[0])
        found = detector.scan(image, conf=args.conf)
        used = set()
        for cls, box in labels:
            here = [i for i, d in enumerate(found) if overlap(box, d["bbox"])[0] >= SAME_PLACE]
            right = [i for i in here if found[i]["class_name"] == cls and i not in used]
            seen[cls][0] += 1
            seen[cls][1] += bool(here)
            if right:
                seen[cls][2] += 1
                used.add(right[0])
            elif here:
                mistakes[(cls, found[here[0]]["class_name"])] += 1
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
    for (cls, guess), n in mistakes.most_common(10):
        print(f"  {display_name(cls)} yerine {display_name(guess)}: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
