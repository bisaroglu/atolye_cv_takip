"""Build a labeled 10-class YOLO training dataset from real TÜBİTAK MTA photos.

Outputs:
  - Labels for real single-tool photos in `data/mta_dataset_raw/labels/{train,val}/`
  - Domain-randomized multi-object dataset in `data/mta_yolo_synth/`:
      240 train + 60 val synthetic composite images (640x480)
      + copies of the labeled real MTA photos
  - Training config: `configs/mta_yolo_train.yaml`
"""

from __future__ import annotations

import math
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_demo_scenario import (
    clean_mask,
    crop_norm,
    segment_dewalt_drill,
    segment_kargaburun,
    segment_magnifier,
    segment_multimeter,
    segment_screwdriver,
    segment_yellow_bench_tool,
    tight_crop_rgba,
)

RAW_DIR = REPO_ROOT / "data" / "mta_dataset_raw"
SYNTH_DIR = REPO_ROOT / "data" / "mta_yolo_synth"
TRAIN_YAML = REPO_ROOT / "configs" / "mta_yolo_train.yaml"

CLASS_NAMES: List[str] = [
    "izeltas_tornavida",       # 0
    "aixun_havya_istasyonu",   # 1
    "pcb_tutucu_mengene",      # 2
    "buyutecli_tutucu",        # 3
    "multimetre",              # 4
    "quick_861de_sicak_hava",  # 5
    "dewalt_matkap",           # 6
    "kargaburun",              # 7
    "sikma_pensesi",           # 8
    "izeltas_sac_makasi",      # 9
]

# Real single/dual-tool photos in data/mta_dataset_raw/images/{train,val}
# Normalized (x0, y0, x1, y1) bounding boxes matching the actual tool location in each photo
REAL_PHOTO_LABELS: Dict[str, List[Tuple[int, Tuple[float, float, float, float]]]] = {
    "img_89023.jpg": [(0, (0.40, 0.09, 0.62, 0.88))],
    "img_89024.jpg": [(0, (0.08, 0.34, 0.90, 0.60))],
    "img_89026.jpg": [(1, (0.14, 0.25, 0.72, 0.68))],
    "img_89028.jpg": [(1, (0.06, 0.17, 0.68, 0.92))],
    "img_89030.jpg": [(2, (0.16, 0.12, 0.70, 0.94))],
    "img_89031.jpg": [(2, (0.08, 0.12, 0.92, 0.90))],
    "img_89033.jpg": [(2, (0.04, 0.14, 0.98, 0.96))],
    "img_89035.jpg": [(3, (0.14, 0.19, 0.76, 0.80))],
    "img_89036.jpg": [(3, (0.16, 0.16, 0.78, 0.86))],
    "img_89038.jpg": [
        (5, (0.15, 0.26, 0.75, 0.72)),
        (4, (0.72, 0.40, 1.00, 0.66)),
    ],
    "img_89040.jpg": [(5, (0.03, 0.20, 0.88, 0.88))],
    "img_89043.jpg": [(6, (0.19, 0.25, 0.74, 0.98))],
    "img_89044.jpg": [(6, (0.14, 0.16, 0.86, 0.96))],
    "img_89045.jpg": [(7, (0.28, 0.28, 0.74, 0.71))],
    "img_89046.jpg": [(8, (0.26, 0.20, 0.68, 0.86))],
    "img_89055.jpg": [(9, (0.29, 0.12, 0.62, 0.87))],
    "img_89056.jpg": [(9, (0.24, 0.10, 0.72, 0.90))],
}


def find_raw_photo(filename: str) -> Tuple[Path, str]:
    """Locate a photo in train or val split of data/mta_dataset_raw/images."""
    for split in ("train", "val"):
        cand = RAW_DIR / "images" / split / filename
        if cand.is_file():
            return cand, split
    raise FileNotFoundError(f"Could not find {filename} in {RAW_DIR}/images/{{train,val}}")


def _load_bgr(path: Path) -> np.ndarray:
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def _box_to_yolo_line(cls_id: int, xyxy_norm: Tuple[float, float, float, float]) -> str:
    x0, y0, x1, y1 = xyxy_norm
    x0 = max(0.0, min(1.0, x0))
    y0 = max(0.0, min(1.0, y0))
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    w = max(0.001, x1 - x0)
    h = max(0.001, y1 - y0)
    xc = max(0.0, min(1.0, x0 + w * 0.5))
    yc = max(0.0, min(1.0, y0 + h * 0.5))
    return f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def _segment_sikma_pensesi(img: np.ndarray) -> np.ndarray:
    """89046.jpg — yellow-handled crimping pliers on gray pegboard."""
    crop = crop_norm(img, 0.25, 0.20, 0.69, 0.87)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    fg_yellow = s > 65
    fg_dark = v < 95
    # Ignore bright pegboard holes (high V, low S)
    bg_hole = (v > 140) & (s < 40)
    fg = (fg_yellow | fg_dark) & (~bg_hole)
    mask = clean_mask(fg.astype(np.uint8) * 255, open_k=3, close_k=9, keep_largest=True)
    return tight_crop_rgba(crop, mask, pad=6)


def _segment_quick_861de(img: np.ndarray) -> np.ndarray:
    """89038.jpg — Quick 861DE hot air station front box on yellow bench."""
    crop = crop_norm(img, 0.14, 0.25, 0.75, 0.72)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    _, _, b_ch = cv2.split(lab)
    bg_yellow = (h_ch >= 15) & (h_ch <= 40) & (s_ch >= 90) & (v_ch >= 95) & (b_ch >= 145)
    fg = ~bg_yellow
    # Keep solid central device body cleanly
    mask = clean_mask(fg.astype(np.uint8) * 255, open_k=5, close_k=11, keep_largest=True)
    return tight_crop_rgba(crop, mask, pad=6)


def _segment_aixun_station(img: np.ndarray) -> np.ndarray:
    """89026.jpg — AiXun dual-channel soldering station (top-down cutout)."""
    crop = crop_norm(img, 0.17, 0.25, 0.69, 0.68)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    _, _, b_ch = cv2.split(lab)
    bg_yellow = (h_ch >= 16) & (h_ch <= 40) & (s_ch >= 88) & (v_ch >= 92) & (b_ch >= 142)
    fg = ~bg_yellow
    mask = clean_mask(fg.astype(np.uint8) * 255, open_k=5, close_k=13, keep_largest=True)
    return tight_crop_rgba(crop, mask, pad=6)


def _segment_pcb_mengene(img: np.ndarray) -> np.ndarray:
    """89033.jpg — blue/black PCB holder vise on yellow bench."""
    crop = crop_norm(img, 0.04, 0.14, 0.98, 0.97)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    _, _, b_ch = cv2.split(lab)
    bg_yellow = (h_ch >= 15) & (h_ch <= 40) & (s_ch >= 85) & (v_ch >= 90) & (b_ch >= 140)
    fg_blue = (h_ch >= 95) & (h_ch <= 135) & (s_ch >= 60)
    fg_dark = v_ch < 75
    fg = (~bg_yellow) | fg_blue | fg_dark
    # Mask top-right background bench mat/outlet region softly
    ch, cw = crop.shape[:2]
    fg[: int(ch * 0.16), : int(cw * 0.30)] = False
    fg[: int(ch * 0.25), int(cw * 0.68) :] = False
    mask = clean_mask(fg.astype(np.uint8) * 255, open_k=5, close_k=11, keep_largest=True)
    return tight_crop_rgba(crop, mask, pad=6)


def extract_tool_cutouts() -> Tuple[Dict[int, List[np.ndarray]], np.ndarray, np.ndarray]:
    """Extract RGBA cutouts for all 10 MTA tool classes + pegboard/bench texture patches."""
    cutouts: Dict[int, List[np.ndarray]] = {i: [] for i in range(len(CLASS_NAMES))}

    def load_raw(name: str) -> np.ndarray:
        path, _ = find_raw_photo(name)
        return _load_bgr(path)

    img_89023 = load_raw("img_89023.jpg")
    img_89024 = load_raw("img_89024.jpg")
    img_89026 = load_raw("img_89026.jpg")
    img_89033 = load_raw("img_89033.jpg")
    img_89035 = load_raw("img_89035.jpg")
    img_89038 = load_raw("img_89038.jpg")
    img_89043 = load_raw("img_89043.jpg")
    img_89045 = load_raw("img_89045.jpg")
    img_89046 = load_raw("img_89046.jpg")
    img_89055 = load_raw("img_89055.jpg")

    # 0: izeltas_tornavida (vertical + rotated horizontal view)
    cutouts[0].append(segment_screwdriver(img_89023))
    cutouts[0].append(cv2.rotate(cutouts[0][0], cv2.ROTATE_90_CLOCKWISE))
    # Horizontal natural photo crop too
    c24 = crop_norm(img_89024, 0.08, 0.34, 0.90, 0.60)
    hsv24 = cv2.cvtColor(c24, cv2.COLOR_BGR2HSV)
    m24 = clean_mask((hsv24[:, :, 1] > 55).astype(np.uint8) * 255, open_k=3, close_k=9, keep_largest=True)
    cutouts[0].append(tight_crop_rgba(c24, m24, pad=6))

    # 1: aixun_havya_istasyonu
    cutouts[1].append(_segment_aixun_station(img_89026))
    # Slightly trimmed upright-oriented copy
    cutouts[1].append(cv2.rotate(cutouts[1][0], cv2.ROTATE_90_COUNTERCLOCKWISE))

    # 2: pcb_tutucu_mengene
    cutouts[2].append(_segment_pcb_mengene(img_89033))

    # 3: buyutecli_tutucu
    cutouts[3].append(segment_magnifier(img_89035))

    # 4: multimetre
    cutouts[4].append(segment_multimeter(img_89038))

    # 5: quick_861de_sicak_hava
    cutouts[5].append(_segment_quick_861de(img_89038))

    # 6: dewalt_matkap
    cutouts[6].append(segment_dewalt_drill(img_89043))

    # 7: kargaburun
    cutouts[7].append(segment_kargaburun(img_89045))

    # 8: sikma_pensesi
    cutouts[8].append(_segment_sikma_pensesi(img_89046))

    # 9: izeltas_sac_makasi
    cutouts[9].append(
        segment_yellow_bench_tool(
            img_89055, (0.29, 0.12, 0.62, 0.87), keep_largest=True, close_k=9, shadow_protect=True
        )
    )

    pegboard_patch = crop_norm(img_89046, 0.02, 0.06, 0.28, 0.90)
    bench_patch = crop_norm(img_89055, 0.65, 0.12, 0.94, 0.56)
    return cutouts, pegboard_patch, bench_patch


def generate_background(
    rng: random.Random,
    np_rng: np.random.Generator,
    pegboard_patch: np.ndarray,
    bench_patch: np.ndarray,
    w: int = 640,
    h: int = 480,
) -> np.ndarray:
    """Create a domain-randomized background (MTA pegboard, yellow bench, wood/desk, neutral office)."""
    kind = rng.choice(["pegboard", "yellow_bench", "split_mta", "neutral_desk", "wood_desk", "dark_office"])

    if kind == "pegboard":
        ph, pw = pegboard_patch.shape[:2]
        tw = max(100, int(round(pw * (h / float(ph)) * rng.uniform(0.6, 1.1))))
        tile = cv2.resize(pegboard_patch, (tw, h), interpolation=cv2.INTER_AREA)
        flip = cv2.flip(tile, 1)
        pieces = [tile if i % 2 == 0 else flip for i in range((w // tw) + 2)]
        bg = np.hstack(pieces)[:, :w]
        bg = cv2.convertScaleAbs(bg, alpha=rng.uniform(0.65, 1.15), beta=rng.uniform(-25, 25))
    elif kind == "yellow_bench":
        med = np.median(bench_patch.reshape(-1, 3), axis=0).astype(np.float32)
        med *= np_rng.uniform(0.75, 1.15, size=3)
        bg = np.full((h, w, 3), np.clip(med, 0, 255), dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        grad = rng.uniform(0.85, 1.05) + rng.uniform(-0.18, 0.18) * (yy / h)
        bg = np.clip(bg * grad[:, :, None] + np_rng.normal(0, 4.0, (h, w, 1)), 0, 255).astype(np.uint8)
    elif kind == "split_mta":
        split_y = rng.randint(int(h * 0.42), int(h * 0.58))
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        tw = max(90, int(round(pegboard_patch.shape[1] * (split_y / float(pegboard_patch.shape[0])))))
        tile = cv2.resize(pegboard_patch, (tw, split_y), interpolation=cv2.INTER_AREA)
        flip = cv2.flip(tile, 1)
        bg[:split_y] = np.hstack([tile if i % 2 == 0 else flip for i in range((w // tw) + 2)])[:, :w]
        bg[:split_y] = cv2.convertScaleAbs(bg[:split_y], alpha=rng.uniform(0.72, 1.0), beta=rng.uniform(-18, 5))
        med = np.median(bench_patch.reshape(-1, 3), axis=0).astype(np.float32)
        bg[split_y:] = np.clip(med * rng.uniform(0.85, 1.1), 0, 255).astype(np.uint8)
        cv2.rectangle(bg, (0, split_y - 3), (w, split_y + 3), (60, 64, 70), -1)
    elif kind == "wood_desk":
        base = np.array([rng.randint(60, 125), rng.randint(95, 165), rng.randint(135, 210)], dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        grain = 12.0 * np.sin(yy * rng.uniform(0.08, 0.25) + 3.0 * np.sin(xx * 0.02))
        noise = np_rng.normal(0, 4.5, (h, w))
        bg = np.clip(base[None, None, :] + (grain + noise)[:, :, None], 0, 255).astype(np.uint8)
    elif kind == "dark_office":
        base = np.array([rng.randint(35, 90), rng.randint(38, 95), rng.randint(42, 100)], dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
        rad = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(w, h)
        light = 1.25 - 0.55 * rad
        bg = np.clip(base * light[:, :, None] + np_rng.normal(0, 5.0, (h, w, 1)), 0, 255).astype(np.uint8)
    else:  # neutral_desk
        val = rng.randint(130, 215)
        tint = np_rng.integers(-18, 19, size=3)
        base = np.clip(np.array([val, val, val]) + tint, 40, 240).astype(np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        grad = 1.08 - 0.20 * (yy / h)
        bg = np.clip(base * grad[:, :, None] + np_rng.normal(0, 4.0, (h, w, 1)), 0, 255).astype(np.uint8)

    # Occasional subtle clutter lines/rectangles for robustness against room backgrounds
    if rng.random() < 0.45:
        for _ in range(rng.randint(1, 3)):
            color = tuple(int(c) for c in np_rng.integers(30, 210, size=3))
            x1, y1 = rng.randint(0, w - 1), rng.randint(0, h - 1)
            x2, y2 = rng.randint(0, w - 1), rng.randint(0, h - 1)
            if rng.random() < 0.5:
                cv2.line(bg, (x1, y1), (x2, y2), color, rng.randint(1, 4))
            else:
                cv2.rectangle(bg, (x1, y1), (x2, y2), color, -1 if rng.random() < 0.25 else 2)
        bg = cv2.GaussianBlur(bg, (3, 3), 0.7)

    return bg


def augment_tool_rgba(rgba: np.ndarray, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Apply random flip, rotation, and color/brightness jitter to an RGBA cutout."""
    out = rgba.copy()
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)

    angle = rng.uniform(-35.0, 35.0)
    sh, sw = out.shape[:2]
    mat = cv2.getRotationMatrix2D((sw * 0.5, sh * 0.5), angle, 1.0)
    cos_a = abs(mat[0, 0])
    sin_a = abs(mat[0, 1])
    nw = max(1, int(math.ceil(sh * sin_a + sw * cos_a)))
    nh = max(1, int(math.ceil(sh * cos_a + sw * sin_a)))
    mat[0, 2] += (nw * 0.5) - (sw * 0.5)
    mat[1, 2] += (nh * 0.5) - (sh * 0.5)
    out = cv2.warpAffine(out, mat, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))

    # Color / illumination jitter on BGR channels only
    bgr = out[:, :, :3].astype(np.float32)
    alpha = out[:, :, 3]
    gain = rng.uniform(0.75, 1.25)
    bias = rng.uniform(-18.0, 18.0)
    bgr = np.clip(bgr * gain + bias, 0, 255)

    # Mild HSV saturation/hue jitter
    hsv = cv2.cvtColor(bgr.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + rng.uniform(-4.0, 4.0)) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.80, 1.20), 0, 255)
    bgr_jit = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Re-tighten crop to rotated non-zero alpha mask
    ys, xs = np.where(alpha > 32)
    if len(xs) > 0 and len(ys) > 0:
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        return np.dstack([bgr_jit[y0:y1, x0:x1], alpha[y0:y1, x0:x1]])
    return np.dstack([bgr_jit, alpha])


def _iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1, (bx1 - bx0) * (by1 - by0))
    return float(inter / (area_a + area_b - inter))


def compose_sample(
    cutouts: Dict[int, List[np.ndarray]],
    pegboard_patch: np.ndarray,
    bench_patch: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
    w: int = 640,
    h: int = 480,
) -> Tuple[np.ndarray, List[str]]:
    """Compose one domain-randomized 640x480 image with 1–4 non-overlapping tools."""
    canvas = generate_background(rng, np_rng, pegboard_patch, bench_patch, w=w, h=h)
    num_tools = rng.randint(1, 4)
    chosen_classes = rng.choices(range(len(CLASS_NAMES)), k=num_tools)
    placed_boxes: List[Tuple[int, int, int, int]] = []
    label_lines: List[str] = []

    for cls_id in chosen_classes:
        src_rgba = rng.choice(cutouts[cls_id])
        tool_rgba = augment_tool_rgba(src_rgba, rng, np_rng)
        th, tw = tool_rgba.shape[:2]

        # Target longest side between 20% and 68% of canvas height
        target_max = rng.uniform(0.22, 0.66) * h if num_tools <= 2 else rng.uniform(0.20, 0.48) * h
        scale = target_max / max(float(tw), float(th), 1.0)
        nw = max(24, min(w - 16, int(round(tw * scale))))
        nh = max(24, min(h - 16, int(round(th * scale))))
        if nw >= w - 8 or nh >= h - 8:
            continue

        resized = cv2.resize(tool_rgba, (nw, nh), interpolation=cv2.INTER_AREA)

        # Find non-overlapping position
        placed: Optional[Tuple[int, int, int, int]] = None
        for _ in range(25):
            px = rng.randint(4, w - nw - 4)
            py = rng.randint(4, h - nh - 4)
            cand = (px, py, px + nw, py + nh)
            if all(_iou_xyxy(cand, prev) < 0.03 for prev in placed_boxes):
                placed = cand
                break
        if placed is None:
            continue

        px, py, px2, py2 = placed
        alpha = resized[:, :, 3:4].astype(np.float32) / 255.0
        rgb = resized[:, :, :3].astype(np.float32)

        # Soft drop shadow
        sx0, sy0 = min(w - 1, px + 4), min(h - 1, py + 5)
        sx1, sy1 = min(w, px2 + 4), min(h, py2 + 5)
        if sx1 > sx0 and sy1 > sy0:
            a_sh = alpha[: sy1 - sy0, : sx1 - sx0, 0]
            sh_blur = cv2.GaussianBlur(a_sh, (9, 9), 2.5) * rng.uniform(0.22, 0.40)
            roi_sh = canvas[sy0:sy1, sx0:sx1].astype(np.float32)
            canvas[sy0:sy1, sx0:sx1] = np.clip(roi_sh * (1.0 - sh_blur[:, :, None]), 0, 255).astype(np.uint8)

        roi = canvas[py:py2, px:px2].astype(np.float32)
        canvas[py:py2, px:px2] = np.clip(rgb * alpha + roi * (1.0 - alpha), 0, 255).astype(np.uint8)

        placed_boxes.append(placed)
        label_lines.append(_box_to_yolo_line(cls_id, (px / w, py / h, px2 / w, py2 / h)))

    # Mild sensor blur / noise
    if rng.random() < 0.35:
        canvas = cv2.GaussianBlur(canvas, (3, 3), rng.uniform(0.4, 0.9))
    if rng.random() < 0.35:
        sigma = rng.uniform(2.0, 7.0)
        canvas = np.clip(canvas.astype(np.float32) + np_rng.normal(0, sigma, canvas.shape), 0, 255).astype(np.uint8)

    return canvas, label_lines


def write_real_labels_and_copy(synth_dir: Path) -> Tuple[int, int]:
    """Write real YOLO .txt labels into data/mta_dataset_raw/labels and copy into synth dataset."""
    copied_train = 0
    copied_val = 0
    for filename, annots in REAL_PHOTO_LABELS.items():
        img_path, split = find_raw_photo(filename)
        raw_lbl_dir = RAW_DIR / "labels" / split
        raw_lbl_dir.mkdir(parents=True, exist_ok=True)

        lines = [_box_to_yolo_line(cls_id, box) for cls_id, box in annots]
        lbl_content = "\n".join(lines) + "\n"
        (raw_lbl_dir / f"{img_path.stem}.txt").write_text(lbl_content, encoding="utf-8")

        dst_img = synth_dir / "images" / split / f"real_{img_path.name}"
        dst_lbl = synth_dir / "labels" / split / f"real_{img_path.stem}.txt"
        shutil.copy2(img_path, dst_img)
        dst_lbl.write_text(lbl_content, encoding="utf-8")
        if split == "train":
            copied_train += 1
        else:
            copied_val += 1
    return copied_train, copied_val


def validate_labels(labels_dir: Path) -> Tuple[int, int]:
    """Verify every label file has valid normalized YOLO coordinates."""
    file_count = 0
    box_count = 0
    for txt in labels_dir.rglob("*.txt"):
        file_count += 1
        for line in txt.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            assert len(parts) == 5, f"Invalid label line in {txt}: {line}"
            cls_id = int(parts[0])
            xc, yc, w, h = (float(v) for v in parts[1:])
            assert 0 <= cls_id < len(CLASS_NAMES), f"Bad class id {cls_id} in {txt}"
            for name, val in (("xc", xc), ("yc", yc), ("w", w), ("h", h)):
                assert 0.0 <= val <= 1.0, f"Out-of-bounds {name}={val} in {txt}"
            assert w > 0.0 and h > 0.0, f"Zero-area box in {txt}"
            box_count += 1
    return file_count, box_count


def main() -> int:
    rng = random.Random(2026)
    np_rng = np.random.default_rng(2026)

    # Clean output directory
    if SYNTH_DIR.exists():
        shutil.rmtree(SYNTH_DIR)
    for split in ("train", "val"):
        (SYNTH_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (SYNTH_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    print("[1/4] Real MTA photos -> RGBA cutouts...")
    cutouts, pegboard_patch, bench_patch = extract_tool_cutouts()
    for cid, items in cutouts.items():
        print(f"   class {cid} ({CLASS_NAMES[cid]}): {len(items)} cutout(s)")

    print("[2/4] Writing real single-tool labels & copying into data/mta_yolo_synth...")
    real_tr, real_va = write_real_labels_and_copy(SYNTH_DIR)

    print("[3/4] Generating 240 train + 60 val domain-randomized composites (640x480)...")
    for split, count in (("train", 240), ("val", 60)):
        generated = 0
        attempts = 0
        while generated < count and attempts < count * 5:
            attempts += 1
            img, lines = compose_sample(cutouts, pegboard_patch, bench_patch, rng, np_rng)
            if not lines:
                continue
            stem = f"synth_{split}_{generated:04d}"
            cv2.imwrite(
                str(SYNTH_DIR / "images" / split / f"{stem}.jpg"),
                img,
                [int(cv2.IMWRITE_JPEG_QUALITY), 90],
            )
            (SYNTH_DIR / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            generated += 1

    print("[4/4] Validating YOLO labels & writing configs/mta_yolo_train.yaml...")
    lbl_files, box_count = validate_labels(SYNTH_DIR / "labels")
    raw_lbl_files, raw_box_count = validate_labels(RAW_DIR / "labels")

    yaml_cfg = {
        "path": str(SYNTH_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(CLASS_NAMES),
        "names": {idx: name for idx, name in enumerate(CLASS_NAMES)},
    }
    TRAIN_YAML.write_text(yaml.safe_dump(yaml_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    train_imgs = len(list((SYNTH_DIR / "images" / "train").glob("*.jpg")))
    val_imgs = len(list((SYNTH_DIR / "images" / "val").glob("*.jpg")))
    print(f"[OK] Real labeled photos: {raw_lbl_files} files ({raw_box_count} boxes) -> train={real_tr}, val={real_va}")
    print(f"[OK] Total training set : train={train_imgs}, val={val_imgs}, label_files={lbl_files}, boxes={box_count}")
    print(f"[OK] YAML config saved  : {TRAIN_YAML}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
