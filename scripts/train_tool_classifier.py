"""Train the "which tool is it" model on the close-ups made by scripts/build_yolo_training_set.py.

    python scripts/train_tool_classifier.py                                     # from ImageNet weights
    python scripts/train_tool_classifier.py --base models/mta_classifier.pt --epochs 2 --lr 0.0002

Uses the GPU when there is one. The result replaces models/mta_classifier.pt.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".ultralytics"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO

from src.detectors.tool_classifier import CROP_MARGIN, CROP_SIZE, NONE_CLASS
from src.paths import read_image
from src.tool_catalog import CLASS_NAMES

NAMES = [*CLASS_NAMES, NONE_CLASS]
CROPS_DIR = REPO_ROOT / "data" / "mta_yolo_synth" / "crops"
OUT_WEIGHTS = REPO_ROOT / "models" / "mta_classifier.pt"


class CloseUps(Dataset):
    def __init__(self, folder: Path, augment: bool) -> None:
        self.items = [(p, i) for i, name in enumerate(NAMES) for p in sorted((folder / name).glob("*.jpg"))]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        path, label = self.items[index]
        img = read_image(path)
        img = vary(img) if self.augment else as_seen(img)
        rgb = img[:, :, ::-1].copy()
        return torch.from_numpy(rgb).permute(2, 0, 1), label


def vary(img: np.ndarray) -> np.ndarray:
    """A training view of a close-up that was cut with a margin of 1.15 around the tool."""
    full = img.shape[0]
    side = random.randint(round(full * 0.81), full)
    x, y = random.randint(0, full - side), random.randint(0, full - side)
    img = cv2.resize(img[y : y + side, x : x + side], (CROP_SIZE, CROP_SIZE))
    if random.random() < 0.5:
        img = img[:, ::-1]
    if random.random() < 0.15:
        img = img[::-1]
    gains = random.uniform(0.8, 1.2) * np.float32([random.uniform(0.93, 1.07) for _ in range(3)])
    img = np.clip(img.astype(np.float32) * gains + random.uniform(-12, 12), 0, 255)
    if random.random() < 0.3:  # hide a part, as fingers do
        h, w = random.randint(25, 85), random.randint(25, 85)
        y, x = random.randint(0, CROP_SIZE - h - 1), random.randint(0, CROP_SIZE - w - 1)
        img[y : y + h, x : x + w] = np.random.randint(0, 255, 3)
    return img.astype(np.uint8)


def as_seen(img: np.ndarray) -> np.ndarray:
    """Exactly the part of such a close-up that the app looks at."""
    full = img.shape[0]
    m = (full - round(full * CROP_MARGIN / 1.15)) // 2
    return cv2.resize(img[m : full - m, m : full - m], (CROP_SIZE, CROP_SIZE))


def load_model(base: str) -> Tuple[Any, torch.nn.Module]:
    wrapper = YOLO(base)
    net = wrapper.model
    head = net.model[-1]
    if head.linear.out_features != len(NAMES):
        head.linear = torch.nn.Linear(head.linear.in_features, len(NAMES))
    net.names, net.nc = dict(enumerate(NAMES)), len(NAMES)
    net.yaml["nc"] = len(NAMES)
    for p in net.parameters():
        p.requires_grad = True
    return wrapper, net


def features(net: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    """What the last layer decides on: 1280 numbers per close-up."""
    x = images.float().div(255).contiguous(memory_format=torch.channels_last)
    for layer in net.model[:-1]:
        x = layer(x)
    head = net.model[-1]
    return head.pool(head.conv(x)).flatten(1)


def logits(net: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    head = net.model[-1]
    return head.linear(head.drop(features(net, images)))


def evaluate(net: torch.nn.Module, data: CloseUps, device: str) -> Tuple[float, float]:
    """Share of correct answers for tools and for close-ups without a tool."""
    net.eval()
    right, total = [0, 0], [0, 0]
    with torch.no_grad(), torch.autocast(device, torch.bfloat16):
        for images, labels in DataLoader(data, 64):
            guess = logits(net, images.to(device)).argmax(1).cpu()
            for g, y in zip(guess.tolist(), labels.tolist()):
                kind = int(y == len(NAMES) - 1)
                total[kind] += 1
                right[kind] += int(g == y)
    return right[0] / max(1, total[0]), right[1] / max(1, total[1])


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="yolo11s-cls.pt", help="weights to start from")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--data", type=Path, default=CROPS_DIR)
    parser.add_argument("--out", type=Path, default=OUT_WEIGHTS)
    args = parser.parse_args(argv)

    train_set, val_set = CloseUps(args.data / "train", True), CloseUps(args.data / "val", False)
    if not len(train_set):
        print(f"[ERROR] No close-ups in {args.data}. Run scripts/build_yolo_training_set.py first.")
        return 1
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wrapper, net = load_model(args.base)
    net = net.to(device, memory_format=torch.channels_last)
    head = net.model[-1]
    head.drop.p = 0.2

    # The new last layer starts from nothing, so it learns faster than the pretrained ones
    last = list(head.linear.parameters())
    body = [p for p in net.parameters() if not any(p is q for q in last)]
    head_boost = 10 if "-cls" in Path(args.base).name else 1
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in body if p.ndim > 1], "lr": args.lr, "weight_decay": 0.05},
            {"params": [p for p in body if p.ndim <= 1], "lr": args.lr, "weight_decay": 0.0},
            {"params": last, "lr": args.lr * head_boost, "weight_decay": 0.01},
        ]
    )
    loader = DataLoader(train_set, args.batch, shuffle=True, num_workers=args.workers, drop_last=True,
                        persistent_workers=args.workers > 0)
    steps = args.epochs * len(loader)
    warmup = min(200, max(1, steps // 10))

    def schedule(k: int) -> float:
        if k < warmup:
            return (k + 1) / warmup
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (k - warmup) / max(1, steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    average = copy.deepcopy(net)
    step, started = 0, time.time()
    for epoch in range(args.epochs):
        net.train()
        for images, labels in loader:
            with torch.autocast(device, torch.bfloat16):
                out = logits(net, images.to(device))
            loss = F.cross_entropy(out.float(), labels.to(device), label_smoothing=0.05)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            step += 1
            keep = min(0.998, (1 + step) / (10 + step))
            with torch.no_grad():
                for a, b in zip(average.state_dict().values(), net.state_dict().values()):
                    if a.dtype.is_floating_point:
                        a.mul_(keep).add_(b, alpha=1 - keep)
                    else:
                        a.copy_(b)
            if step % 50 == 0:
                left = (time.time() - started) / step * (steps - step) / 60
                print(f"[INFO] Step {step}/{steps}, loss {loss.item():.3f}, {left:.0f} min left", flush=True)
        tools, nothing = evaluate(average, val_set, device)
        print(f"[INFO] Epoch {epoch + 1}: tools {tools:.1%}, nothing {nothing:.1%}", flush=True)
        average.model[-1].drop.p = 0.0
        wrapper.model = copy.deepcopy(average).cpu().half()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        wrapper.save(str(args.out))
    print(f"[OK] {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
