"""Teach the classifier the corrections collected while the app was used. Takes a few minutes on a CPU.

    python scripts/finetune_from_feedback.py                 # learn, check, replace models/mta_classifier.pt
    python scripts/finetune_from_feedback.py --dry-run       # learn and check only

Input: data/feedback_captures/<class_id>/*.jpg, written by the app at every "Yanlış alet", choice after
"Emin değilim" and "Elle kaydet". Look through the folder first and delete pictures that do not show
the tool named by their folder: whatever is in there is taught as the truth.

Only the last layer of the second stage learns. The rest of the network stays as it is, so a handful of
pictures cannot spoil what it knows. The labelled workshop photos are repeated beside the corrections,
and the new model is kept only if it recognises those as well as before.
"""

from __future__ import annotations

import argparse
import copy
import os
import random
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".ultralytics"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

from scripts.train_tool_classifier import as_seen, features, vary
from src.detectors.tool_classifier import NONE_CLASS, crop_square, split_columns
from src.feedback import CAPTURE_DIR, CAPTURE_MARGIN, CAPTURE_SIZE
from src.handheld import overlap
from src.paths import read_image, resolve_path
from src.tool_catalog import CLASS_NAMES, display_name

RAW_DIR = REPO_ROOT / "data" / "mta_dataset_raw"
WEIGHTS = REPO_ROOT / "models" / "mta_classifier.pt"
MAY_LOSE = 0.005  # share of the workshop photos that may be recognised worse than before
# Found by correcting the mistakes of a model on replayed showings and playing new ones to it: all 7
# corrected showings were then right, 1 wrong name on new showings became none, nothing else got worse.
STAY = 0.02
CORRECTIONS_WEIGHT = 3.0  # all corrections together, relative to all workshop close-ups together


@dataclass(frozen=True)
class Capture:
    image: np.ndarray
    class_id: str
    showing: str  # pictures of one showing look alike and stay together


def load_captures(folder: Path) -> List[Capture]:
    captures = []
    for path in sorted(folder.glob("*/*.jpg")):
        image = read_image(path)
        if path.parent.name not in CLASS_NAMES:
            print(f"[UYARI] Tanınmayan klasör atlandı: {path.parent.name}")
        elif image is None:
            print(f"[UYARI] Açılamayan resim atlandı: {path.name}")
        else:
            captures.append(Capture(image, path.parent.name, path.stem.rpartition("_")[0] or path.stem))
    return captures


def hold_out(captures: Sequence[Capture]) -> Tuple[List[Capture], List[Capture]]:
    """(to learn, to check with): every fourth showing of a tool is only used for checking."""
    learn, check = [], []
    for cls in dict.fromkeys(c.class_id for c in captures):
        mine = [c for c in captures if c.class_id == cls]
        showings = list(dict.fromkeys(c.showing for c in mine))
        kept_out = set(showings[3::4])
        for c in mine:
            (check if c.showing in kept_out else learn).append(c)
    return learn, check


def workshop_close_ups(raw_dir: Path, rng: random.Random, only: Optional[Sequence[str]] = None) -> Tuple[List[np.ndarray], List[str]]:
    """Every labelled tool of the workshop photos, and places on them without a tool."""
    images, labels = [], []
    for path in sorted((raw_dir / "images").rglob("*.jpg")):
        if only is not None and path.stem not in only:
            continue
        photo = read_image(path)
        h, w = photo.shape[:2]
        boxes = []
        for line in (raw_dir / "labels" / path.parent.name / f"{path.stem}.txt").read_text(encoding="utf-8").splitlines():
            cls, xc, yc, bw, bh = (float(v) for v in line.split())
            boxes.append(((xc - bw / 2) * w, (yc - bh / 2) * h, bw * w, bh * h))
            images.append(crop_square(photo, (xc * w, yc * h), CAPTURE_MARGIN * max(bw * w, bh * h), CAPTURE_SIZE))
            labels.append(CLASS_NAMES[int(cls)])
        for _ in range(12):
            side = rng.uniform(0.12, 0.45) * min(w, h)
            box = (rng.uniform(0, w - side), rng.uniform(0, h - side), side, side)
            if all(max(overlap(box, b)) < 0.05 for b in boxes):
                images.append(crop_square(photo, (box[0] + side / 2, box[1] + side / 2), side, CAPTURE_SIZE))
                labels.append(NONE_CLASS)
    return images, labels


def describe(net: torch.nn.Module, images: Sequence[np.ndarray]) -> torch.Tensor:
    """Input of the last layer for every image."""
    out = []
    with torch.inference_mode():
        for i in range(0, len(images), 64):
            batch = np.stack(images[i : i + 64])[:, :, :, ::-1].copy()
            out.append(features(net, torch.from_numpy(batch).permute(0, 3, 1, 2)).float())
    return torch.cat(out).clone() if out else torch.zeros((0, net.model[-1].linear.in_features))


def learn_last_layer(
    head: torch.nn.Linear, x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor, old_x: torch.Tensor,
    stay: float = STAY, keep_answers: float = 1.0, steps: int = 60,
) -> torch.nn.Linear:
    """Last layer that also gets the corrections right, changed as little as possible.

    `stay` pulls the weights towards the old ones; `keep_answers` keeps the answers on `old_x` as they were.
    """
    new = copy.deepcopy(head)
    before = [p.detach().clone() for p in head.parameters()]
    with torch.no_grad():
        old_answers = head(old_x).softmax(1)
    optimizer = torch.optim.LBFGS(new.parameters(), max_iter=steps, history_size=20, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = (F.cross_entropy(new(x), y, reduction="none", label_smoothing=0.05) * weight).sum() / weight.sum()
        loss = loss + keep_answers * F.kl_div(new(old_x).log_softmax(1), old_answers, reduction="batchmean")
        loss = loss + stay * sum(((p - q) ** 2).sum() for p, q in zip(new.parameters(), before))
        loss.backward()
        return loss

    optimizer.step(closure)
    return new


def share_right(head: torch.nn.Linear, x: torch.Tensor, y: torch.Tensor) -> float:
    with torch.no_grad():
        return float((head(x).argmax(1) == y).float().mean()) if len(y) else 0.0


def finetune(
    captures: Sequence[Capture], weights: Path, out: Path, variants: int = 12, dry_run: bool = False,
    only_photos: Optional[Sequence[str]] = None,
) -> bool:
    """Learn from the captures; True if the new model is at least as good and was (or would be) kept."""
    random.seed(0), np.random.seed(0), torch.manual_seed(0)
    wrapper = YOLO(str(weights))
    net = wrapper.model.float().eval()
    head = net.model[-1].linear
    names = [net.names[i] for i in range(len(net.names))]
    column = {name: i for i, name in enumerate(names)}
    none_column = split_columns(names)[1]
    learn, check = hold_out(captures)

    def targets(labels: Sequence[str], repeat: int = 1) -> torch.Tensor:
        return torch.tensor([column[name] for name in labels for _ in range(repeat)], dtype=torch.long)

    print(f"[1/3] {len(captures)} düzeltme resmi ve atölye fotoğrafları inceleniyor…", flush=True)
    photos, photo_labels = workshop_close_ups(RAW_DIR, random.Random(0), only_photos)
    new_x = describe(net, [vary(c.image) for c in learn for _ in range(variants)])
    new_y = targets([c.class_id for c in learn], variants)
    old_x = describe(net, [vary(a) for a in photos for _ in range(2)])
    old_y = targets(photo_labels, 2)

    print("[2/3] Son katman öğreniyor…", flush=True)
    share = torch.cat([torch.full((len(new_y),), CORRECTIONS_WEIGHT * len(old_y) / len(new_y)), torch.ones(len(old_y))])
    new_head = learn_last_layer(head, torch.cat([new_x, old_x]), torch.cat([new_y, old_y]), share, old_x)

    print("[3/3] Eski ve yeni model karşılaştırılıyor…", flush=True)
    seen_x, seen_y = describe(net, [as_seen(a) for a in photos]), targets(photo_labels)
    tools = seen_y != none_column
    rows = [
        ("Atölye fotoğraflarındaki aletler", seen_x[tools], seen_y[tools]),
        ("Alet olmayan yerler", seen_x[~tools], seen_y[~tools]),
        ("Öğretilen düzeltmeler", describe(net, [as_seen(c.image) for c in learn]), targets([c.class_id for c in learn])),
        ("Öğretilmeyen düzeltmeler (sınav)", describe(net, [as_seen(c.image) for c in check]), targets([c.class_id for c in check])),
    ]
    print(f"\n{'':<36}{'Resim':>7}{'Eski':>8}{'Yeni':>8}")
    before, after = [], []
    for title, x, y in rows:
        before.append(share_right(head, x, y))
        after.append(share_right(new_head, x, y))
        if len(y):
            print(f"{title:<36}{len(y):>7}{before[-1]:>8.0%}{after[-1]:>8.0%}")
    good = all(new >= old - MAY_LOSE for old, new in zip(before[:2], after[:2])) and all(
        new >= old for old, new in zip(before[2:], after[2:])
    )
    if not good:
        print("\n[!] Yeni model her satırda en az eskisi kadar iyi değil, eski model yerinde kaldı.")
        return False
    if dry_run:
        print("\n[OK] Yeni model daha iyi. --dry-run verildiği için hiçbir dosya değişmedi.")
        return True

    net.model[-1].linear = new_head
    backup = out.with_name(f"{out.stem}_old{out.suffix}")
    if out.is_file():
        shutil.copy2(out, backup)
    wrapper.model = net.half()
    tmp = out.with_name(f"{out.stem}.new{out.suffix}")
    wrapper.save(str(tmp))
    os.replace(tmp, out)
    print(f"\n[OK] Yeni model kaydedildi: {out}")
    if backup.is_file():
        print(f"     Eskisi: {backup}. Geri dönmek için bu dosyanın adını {out.name} yapın.")
    if out.with_suffix(".onnx").is_file():
        print("     ONNX kopyası artık eski. Yenilemek için: python scripts/export_onnx.py")
    return True


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--captures", type=Path, default=resolve_path(CAPTURE_DIR))
    parser.add_argument("--weights", type=Path, default=WEIGHTS, help="model to start from")
    parser.add_argument("--out", type=Path, default=WEIGHTS)
    parser.add_argument("--variants", type=int, default=12, help="slightly different views made of every picture")
    parser.add_argument("--dry-run", action="store_true", help="compare only, change no file")
    args = parser.parse_args(argv)

    started = time.time()
    captures = load_captures(args.captures)
    if not captures:
        print(f"[!] {args.captures} içinde düzeltme resmi yok. Uygulamada 'Yanlış alet' veya 'Elle kaydet' kullandıkça birikir.")
        return 1
    amounts: Dict[str, int] = {}
    for c in captures:
        amounts[c.class_id] = amounts.get(c.class_id, 0) + 1
    print("Öğrenilecek resimler: " + ", ".join(f"{display_name(k)} {n}" for k, n in amounts.items()))
    kept = finetune(captures, args.weights, args.out, args.variants, args.dry_run)
    print(f"     Süre: {time.time() - started:.0f} sn")
    return 0 if kept else 2


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
