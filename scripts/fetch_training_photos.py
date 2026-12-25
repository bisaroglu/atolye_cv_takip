"""Download the third-party photos that scripts/build_yolo_training_set.py mixes with the workshop tools.

    python scripts/fetch_training_photos.py            # about 550 MB of downloads, once

Output (not stored in git):
  data/training_photos/backgrounds/   899 COCO val2017 photos of people and rooms
  data/training_photos/hands/         113 closed hands from the Ultralytics Hand Keypoints set, with masks

The chosen files are listed in configs/training_photos.json. Both sets have their own licences and are
used only for training: https://cocodataset.org/#termsofuse and
https://docs.ultralytics.com/datasets/pose/hand-keypoints/
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".ultralytics"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.paths import read_image, write_image

LIST_FILE = REPO_ROOT / "configs" / "training_photos.json"
OUT_DIR = REPO_ROOT / "data" / "training_photos"
COCO_URL = "https://s3.amazonaws.com/images.cocodataset.org/val2017/{}.jpg"
HANDS_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/hand-keypoints.zip"


def _download(url: str, target: Path) -> None:
    if target.is_file():
        return
    part = target.with_name(target.name + ".part")
    urllib.request.urlretrieve(url, part)
    part.replace(target)


def fetch_backgrounds(names: List[str], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(16) as pool:
        for i, _ in enumerate(pool.map(lambda n: _download(COCO_URL.format(n), folder / f"{n}.jpg"), names), 1):
            if i % 100 == 0 or i == len(names):
                print(f"[INFO] Backgrounds: {i}/{len(names)}")


def fetch_hands(names: List[str], folder: Path) -> None:
    """Take the listed hands from the zip and cut each one out with MobileSAM."""
    from ultralytics import SAM

    folder.mkdir(parents=True, exist_ok=True)
    archive = OUT_DIR / "hand-keypoints.zip"
    print("[INFO] Hands: downloading 370 MB ...")
    _download(HANDS_URL, archive)
    sam = SAM(str(OUT_DIR / "mobile_sam.pt"))
    with zipfile.ZipFile(archive) as zf:
        for name in names:
            image_path = folder / f"{name}.jpg"
            image_path.write_bytes(zf.read(f"images/train/{name}.jpg"))
            image = read_image(image_path)
            h, w = image.shape[:2]
            values = [float(v) for v in zf.read(f"labels/train/{name}.txt").split()]
            center, size = np.array(values[1:3]) * (w, h), np.array(values[3:5]) * (w, h)
            points = np.array(values[5:]).reshape(21, 3)[:, :2] * (w, h)
            np.save(image_path.with_suffix(".npy"), np.vstack([center, size, points]))
            palm = [points[[0, 5, 9, 17, 13]].tolist()]
            result = sam(image, points=palm, labels=[[1] * 5], verbose=False)[0]
            mask = (result.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8) * 255
            write_image(folder / f"{name}_m.png", cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST))
    print(f"[INFO] Hands: {len(names)}/{len(names)}")


def main() -> int:
    names = json.loads(LIST_FILE.read_text(encoding="utf-8"))
    fetch_backgrounds(names["coco_val2017"], OUT_DIR / "backgrounds")
    fetch_hands(names["hand_keypoints"], OUT_DIR / "hands")
    print("[OK] Now run: python scripts/build_yolo_training_set.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
