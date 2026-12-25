"""Build the YOLO training set: the labelled workshop photos plus "tool held up to the camera" composites.

The workshop photos show tools lying on the bench or hanging on the board, never in a hand, so a model
trained on them alone fails in front of a live camera. This script pastes the cut-out tools from
`data/mta_cutouts/` onto photos of people and rooms and covers part of each tool with a hand.

    python scripts/fetch_training_photos.py       # once: backgrounds and hands
    python scripts/build_yolo_training_set.py

Inputs
  data/mta_dataset_raw/       photos and hand-checked labels
  data/mta_cutouts/<class>/   transparent tool cut-outs taken from those photos
  --backgrounds               any photos of people and rooms (default: data/training_photos/backgrounds)
  --hands                     closed hands: name.jpg, name_m.png (hand mask) and name.npy (box and keypoints)
                              (default: data/training_photos/hands)
Output
  data/mta_yolo_synth/images|labels/{train,val}   whole frames for the "where is a tool" model
  data/mta_yolo_synth/crops/{train,val}/<class>/  close-ups for the "which tool" model, plus `none`
"""

from __future__ import annotations

import argparse
import math
import random
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.detectors.tool_classifier import NONE_CLASS, crop_square
from src.paths import read_image
from src.tool_catalog import CLASS_NAMES, TOOLS

RAW_DIR = REPO_ROOT / "data" / "mta_dataset_raw"
CUTOUT_DIR = REPO_ROOT / "data" / "mta_cutouts"
SYNTH_DIR = REPO_ROOT / "data" / "mta_yolo_synth"
PHOTOS_DIR = REPO_ROOT / "data" / "training_photos"

FRAME_SIZES = ((640, 480), (640, 360), (640, 360), (640, 480), (480, 640), (640, 640))
KNUCKLES_CM = 7.0  # index to little finger knuckle, sets the scale between hand and tool

# Longest side of each tool in cm, so that hand and tool sizes match
SIZE_CM: Dict[str, float] = {
    "izeltas_tornavida": 24, "aixun_havya_istasyonu": 26, "pcb_tutucu_mengene": 28, "buyutecli_tutucu": 24,
    "multimetre": 19, "quick_861de_sicak_hava": 25, "dewalt_matkap": 23, "kargaburun": 15, "sikma_pensesi": 20,
    "izeltas_sac_makasi": 25, "yan_keski": 14, "duz_burun_pense": 15, "kablo_siyirma_pensesi": 22,
    "otomatik_kablo_siyirici": 19, "segman_pensesi": 17, "makas": 21, "maket_bicagi": 16, "cekic": 30, "ege": 26,
    "cetvel": 36, "kalem_havya": 21, "dc_guc_kaynagi": 28, "elektronik_yuk": 28, "osiloskop": 33,
    "quick_sicak_hava_kolu": 28, "sutunlu_matkap": 60, "bosch_sicak_hava_tabancasi": 25, "bosch_el_supurgesi": 30,
    "dewalt_zimpara": 18, "dewalt_sarj_cihazi": 18, "dremel_seti": 40, "bosch_takim_kutusu": 20, "yuz_siperi": 30,
    "koruyucu_gozluk": 20, "baret": 29, "kulaklik": 21, "lehim_teli": 10, "lehim_pompasi": 19, "duman_emici": 15,
    "akfix_yapistirici": 17, "bant": 9, "kablo_makarasi": 15, "kesim_mati": 40, "silikon_mat": 38,
    "parca_kutusu": 17, "hassas_tornavida_seti": 20,
}

# Where a hand holds the tool, as (x, y) fractions of the cut-out. Tools without an entry are gripped at an edge.
GRIP: Dict[str, Tuple[float, float]] = {
    "izeltas_tornavida": (0.5, 0.2), "kargaburun": (0.5, 0.78), "sikma_pensesi": (0.5, 0.78),
    "izeltas_sac_makasi": (0.45, 0.22), "yan_keski": (0.5, 0.75), "duz_burun_pense": (0.5, 0.78),
    "kablo_siyirma_pensesi": (0.5, 0.8), "otomatik_kablo_siyirici": (0.45, 0.72), "segman_pensesi": (0.5, 0.78),
    "makas": (0.5, 0.18), "maket_bicagi": (0.55, 0.75), "cekic": (0.35, 0.75), "ege": (0.5, 0.8),
    "kalem_havya": (0.2, 0.35), "dewalt_matkap": (0.52, 0.62), "bosch_sicak_hava_tabancasi": (0.45, 0.3),
    "bosch_el_supurgesi": (0.72, 0.3), "dewalt_zimpara": (0.45, 0.22), "quick_sicak_hava_kolu": (0.4, 0.3),
}
GRIP_BY_PHOTO: Dict[Tuple[str, str], Tuple[float, float]] = {
    ("izeltas_tornavida", "img_89023"): (0.5, 0.8),
    ("izeltas_tornavida", "img_89024"): (0.2, 0.5),
    ("izeltas_tornavida", "img_89025"): (0.8, 0.5),
    ("kargaburun", "img_89045"): (0.2, 0.5),
    ("izeltas_sac_makasi", "img_89055"): (0.5, 0.78),
    ("dewalt_matkap", "img_89042"): (0.75, 0.5),
    ("kalem_havya", "vid_89057_f01750_1"): (0.75, 0.8),
}

Label = Tuple[int, float, float, float, float]  # class, x0, y0, x1, y1 in pixels


class Cutout(NamedTuple):
    cls: int
    photo: str
    path: Path


class Assets(NamedTuple):
    cutouts: List[List[Cutout]]  # per class
    weights: List[float]
    photos: List[Tuple[Path, Path]]
    backgrounds: List[Path]
    hands: List[Path]


_assets: Optional[Assets] = None


def _photo_of(cutout: Path) -> str:
    return cutout.stem.rpartition("_")[0]


def collect_assets(backgrounds: Optional[Path], hands: Optional[Path], exclude: Sequence[str]) -> Assets:
    """Gather inputs, leaving out photos (and everything cut from them) whose name starts with an `exclude` entry."""
    held_out = tuple(exclude)

    def usable(name: str) -> bool:
        return not (held_out and name.startswith(held_out))

    cutouts: List[List[Cutout]] = []
    weights: List[float] = []
    for idx, cls in enumerate(CLASS_NAMES):
        found = [Cutout(idx, _photo_of(p), p) for p in sorted((CUTOUT_DIR / cls).glob("*.webp")) if usable(p.stem)]
        cutouts.append(found)
        hand_tool = TOOLS[cls].category in ("el_aleti", "koruyucu") or cls in GRIP
        weights.append(0.0 if not found else 1.6 if hand_tool else 1.0)

    photos = []
    for image in sorted((RAW_DIR / "images").rglob("*.*")):
        label = RAW_DIR / "labels" / image.parent.name / f"{image.stem}.txt"
        if usable(image.stem) and label.is_file():
            photos.append((image, label))

    def pictures(folder: Optional[Path]) -> List[Path]:
        if folder is None:
            return []
        return sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.stem.endswith("_m"))

    hand_files = [p for p in pictures(hands) if p.with_name(p.stem + "_m.png").is_file() and p.with_suffix(".npy").is_file()]
    return Assets(cutouts, weights, photos, pictures(backgrounds), hand_files)


# --- Reading ----------------------------------------------------------------


def _load_rgba(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        raise RuntimeError(f"Saydam görüntü okunamadı: {path}")
    return img


class Hand(NamedTuple):
    image: np.ndarray
    mask: np.ndarray
    center: np.ndarray
    knuckles: np.ndarray  # vector from index to little finger knuckle


def _load_hand(path: Path) -> Optional[Hand]:
    image = read_image(path)
    mask = cv2.imdecode(np.frombuffer(path.with_name(path.stem + "_m.png").read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    pts = np.load(path.with_suffix(".npy"))[2:]
    if image is None or mask is None or len(pts) != 21:
        return None
    # Some masks spill over to the face behind the hand; those are useless as a hand
    low, high = pts.min(0), pts.max(0)
    size = max(high - low)
    x0, y0 = np.maximum(0, low - 0.45 * size).astype(int)
    x1, y1 = (high + 0.45 * size).astype(int)
    if mask[y0:y1, x0:x1].sum() < 0.72 * mask.sum() or np.linalg.norm(pts[17] - pts[5]) < 0.18 * size:
        return None
    return Hand(image, mask, pts[[5, 8, 12, 17, 20, 9, 13]].mean(0), pts[17] - pts[5])


# --- Drawing ----------------------------------------------------------------


def _photo_noise(img: np.ndarray, rng: random.Random, strength: float = 1.0) -> np.ndarray:
    """Brightness, contrast, white balance and saturation change of a BGR image."""
    gains = np.array([rng.uniform(1 - 0.13 * strength, 1 + 0.13 * strength) for _ in range(3)])
    gain, bias = rng.uniform(1 - 0.3 * strength, 1 + 0.25 * strength), rng.uniform(-18, 18) * strength
    gamma = math.exp(rng.uniform(-0.35, 0.35) * strength)
    ramp = np.arange(256) / 255.0
    lut = np.stack([np.clip((ramp**gamma) * 255 * gain * g + bias, 0, 255) for g in gains], axis=1).astype(np.uint8)
    out = cv2.LUT(img, lut.reshape(256, 1, 3))
    grey = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    sat = rng.uniform(1 - 0.35 * strength, 1 + 0.25 * strength)
    return cv2.addWeighted(out, sat, grey, 1 - sat, 0)


def _paste(frame: np.ndarray, patch: np.ndarray, alpha: np.ndarray) -> None:
    ys, xs = np.where(alpha.max(1) > 0)[0], np.where(alpha.max(0) > 0)[0]
    if len(ys) == 0:
        return
    box = np.s_[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
    a = cv2.merge([alpha[box]] * 3).astype(np.uint16)
    frame[box] = ((patch[box] * a + frame[box] * (255 - a)) // 255).astype(np.uint8)


def _tool_matrix(
    shape: Tuple[int, int], anchor: Tuple[float, float], target: Tuple[float, float], scale: float, angle: float,
    flip: bool, rng: random.Random,
) -> np.ndarray:
    """Homography that puts `anchor` of the cut-out on `target`, scaled, turned and slightly tilted."""
    h, w = shape
    jitter = 0.09
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    size = min(w, h)
    dst = src + np.float32([[rng.uniform(-jitter, jitter) * size for _ in range(2)] for _ in range(4)])
    tilt = cv2.getPerspectiveTransform(src, dst)
    ax, ay = cv2.perspectiveTransform(np.float32([[anchor]]), tilt)[0, 0]
    c, s = math.cos(angle) * scale, math.sin(angle) * scale
    squeeze = rng.uniform(0.82, 1.0)  # foreshortening
    move_back = np.array([[1, 0, target[0]], [0, 1, target[1]], [0, 0, 1]], float)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)
    mirror = np.array([[-squeeze if flip else squeeze, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    move = np.array([[1, 0, -ax], [0, 1, -ay], [0, 0, 1]], float)
    return move_back @ turn @ mirror @ move @ tilt


def _grip_point(cut: Cutout, rgba: np.ndarray, rng: random.Random) -> Tuple[float, float]:
    cls = CLASS_NAMES[cut.cls]
    h, w = rgba.shape[:2]
    known = GRIP_BY_PHOTO.get((cls, cut.path.stem)) or GRIP_BY_PHOTO.get((cls, cut.photo)) or GRIP.get(cls)
    if known and rng.random() < 0.85:
        return (known[0] + rng.uniform(-0.08, 0.08)) * w, (known[1] + rng.uniform(-0.1, 0.1)) * h
    ys, xs = np.where(rgba[..., 3] > 60)
    if known:
        i = rng.randrange(len(xs))
        return float(xs[i]), float(ys[i])
    # Boxes, spools and helmets: held by an edge, more often from below
    theta = rng.gauss(math.pi / 2, 1.1)
    along = xs * math.cos(theta) + ys * math.sin(theta)
    i = int(np.argsort(along)[-1 - rng.randrange(max(1, len(along) // 30))])
    return float(xs[i]), float(ys[i])


def _draw_tool(
    frame: np.ndarray, cut: Cutout, rng: random.Random, px_per_cm: float, target: Tuple[float, float],
    angle: float, grip: bool,
) -> Tuple[Optional[Label], np.ndarray]:
    """Paste a tool; returns its label (None if hardly visible) and its alpha in the frame."""
    fh, fw = frame.shape[:2]
    rgba = _load_rgba(cut.path)
    h, w = rgba.shape[:2]
    length = SIZE_CM[CLASS_NAMES[cut.cls]] * rng.uniform(0.8, 1.3) * px_per_cm
    length = min(length, rng.uniform(0.7, 1.15) * max(fh, fw) * 0.85)
    scale = max(34.0, length) / max(h, w)
    anchor = _grip_point(cut, rgba, rng) if grip else (w / 2, h / 2)
    m = _tool_matrix((h, w), anchor, target, scale, angle, rng.random() < 0.5, rng)

    bgr = _photo_noise(rgba[..., :3], rng)
    if scale < 0.6:  # warping alone would alias
        bgr = cv2.GaussianBlur(bgr, (0, 0), 0.35 / scale)
    patch = cv2.warpPerspective(bgr, m, (fw, fh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    alpha = cv2.warpPerspective(rgba[..., 3], m, (fw, fh), flags=cv2.INTER_LINEAR)
    if rng.random() < 0.45:
        k = rng.choice((3, 3, 5))
        patch, alpha = cv2.GaussianBlur(patch, (k, k), 0), cv2.GaussianBlur(alpha, (3, 3), 0)
    _paste(frame, patch, alpha)

    corners = cv2.perspectiveTransform(np.float32([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]]), m)
    solid = alpha > 50
    ys, xs = np.where(solid.any(1))[0], np.where(solid.any(0))[0]
    if len(ys) == 0:
        return None, alpha
    full = float((rgba[..., 3] > 50).mean()) * abs(cv2.contourArea(corners))
    if solid.sum() < 0.45 * full or xs[-1] - xs[0] < 12 or ys[-1] - ys[0] < 12:
        return None, alpha
    return (cut.cls, float(xs[0]), float(ys[0]), float(xs[-1] + 1), float(ys[-1] + 1)), alpha


def _cover(img: np.ndarray, size: Tuple[int, int], rng: random.Random, min_part: float = 0.6) -> np.ndarray:
    """2x3 matrix that fills a frame of `size` with a random part of the image, mirrored half of the time."""
    fw, fh = size
    h, w = img.shape[:2]
    scale = max(fw / w, fh / h) / rng.uniform(min_part, 1.0)
    dx, dy = rng.uniform(0, w * scale - fw), rng.uniform(0, h * scale - fh)
    if rng.random() < 0.5:
        return np.array([[-scale, 0, w * scale - dx], [0, scale, -dy]])
    return np.array([[scale, 0, -dx], [0, scale, -dy]])


# --- Scenes -----------------------------------------------------------------


def _pick_cutout(rng: random.Random) -> Cutout:
    assert _assets is not None
    cls = rng.choices(range(len(CLASS_NAMES)), weights=_assets.weights)[0]
    photos = sorted({c.photo for c in _assets.cutouts[cls]})  # pick by photo: six cut-outs of one frame count once
    photo = rng.choice(photos)
    return rng.choice([c for c in _assets.cutouts[cls] if c.photo == photo])


def _background(size: Tuple[int, int], rng: random.Random) -> np.ndarray:
    assert _assets is not None
    if not _assets.backgrounds:
        tone = np.array([rng.randrange(256) for _ in range(3)], np.uint8)
        return np.tile(tone, (size[1], size[0], 1))
    img = read_image(rng.choice(_assets.backgrounds))
    frame = cv2.warpAffine(img, _cover(img, size, rng), size, flags=cv2.INTER_LINEAR)
    return _photo_noise(frame, rng, 0.6)


def _axis_angle(cut: Cutout) -> float:
    """Angle of the long axis of the cut-out."""
    rgba = _load_rgba(cut.path)
    ys, xs = np.where(rgba[::4, ::4, 3] > 60)
    if len(xs) < 5:
        return 0.0
    pts = np.stack([xs, ys], 1).astype(float)
    _, _, vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
    return math.atan2(vt[0][1], vt[0][0])


def _tool_angle(cut: Cutout, knuckles: np.ndarray, rng: random.Random) -> float:
    """A closed hand holds a handle along its knuckles; sometimes the wrist is turned any way."""
    if CLASS_NAMES[cut.cls] not in GRIP or rng.random() < 0.25:
        return rng.gauss(0, 0.45) if rng.random() < 0.6 else rng.uniform(-math.pi, math.pi)
    along = math.atan2(knuckles[1], knuckles[0]) - _axis_angle(cut)
    return along + (math.pi if rng.random() < 0.5 else 0.0) + rng.gauss(0, 0.3)


def _visible_after(label: Label, tool: np.ndarray, hand: np.ndarray) -> bool:
    x0, y0, x1, y1 = (int(v) for v in label[1:])
    area = tool[y0:y1, x0:x1] > 50
    return bool((area & (hand[y0:y1, x0:x1] < 128)).sum() >= 0.42 * max(1, area.sum()))


def _scene_selfie(size: Tuple[int, int], rng: random.Random, with_tool: bool = True) -> Tuple[np.ndarray, List[Label]]:
    """A person holds a closed hand up to the camera; the tool goes behind the fingers."""
    assert _assets is not None
    for _ in range(12):
        hand = _load_hand(rng.choice(_assets.hands))
        if hand is None:
            continue
        m = _cover(hand.image, size, rng, 0.72)
        center = m[:, :2] @ hand.center + m[:, 2]
        if not (0.08 * size[0] < center[0] < 0.92 * size[0] and 0.08 * size[1] < center[1] < 0.92 * size[1]):
            continue
        scene = _photo_noise(cv2.warpAffine(hand.image, m, size, flags=cv2.INTER_CUBIC), rng, 0.6)
        if not with_tool:
            return scene, []
        mask = cv2.warpAffine(hand.mask, m, size, flags=cv2.INTER_LINEAR)
        knuckles = m[:, :2] @ hand.knuckles
        frame, cut = scene.copy(), _pick_cutout(rng)
        px_per_cm = float(np.linalg.norm(knuckles)) / KNUCKLES_CM * rng.uniform(0.75, 1.2)
        label, alpha = _draw_tool(frame, cut, rng, px_per_cm, tuple(center), _tool_angle(cut, knuckles, rng), True)
        if label is None or not _visible_after(label, alpha, mask):
            continue
        _paste(frame, scene, cv2.GaussianBlur(mask, (3, 3), 0))
        return frame, [label]
    return _background(size, rng), []


def _scene_room(size: Tuple[int, int], rng: random.Random, hand_share: float = 0.85) -> Tuple[np.ndarray, List[Label]]:
    """Any photo as background, a tool, and a hand cut out of another photo."""
    assert _assets is not None
    for _ in range(12):
        frame = _background(size, rng)
        px_per_cm = math.exp(rng.uniform(math.log(4.5), math.log(20.0))) * min(size) / 480
        target = (rng.uniform(0.2, 0.8) * size[0], rng.uniform(0.2, 0.8) * size[1])
        cut = _pick_cutout(rng)
        hand = _load_hand(rng.choice(_assets.hands)) if _assets.hands and rng.random() < hand_share else None
        if hand is None:
            angle = rng.gauss(0, 0.5) if rng.random() < 0.5 else rng.uniform(-math.pi, math.pi)
            label, _ = _draw_tool(frame, cut, rng, px_per_cm, target, angle, False)
            if label is None:
                continue
            return frame, [label]

        turn, scale = rng.gauss(0, 0.6), px_per_cm * KNUCKLES_CM / float(np.linalg.norm(hand.knuckles))
        c, s = math.cos(turn) * scale, math.sin(turn) * scale
        flip = -1.0 if rng.random() < 0.5 else 1.0
        rot = np.array([[c * flip, -s], [s * flip, c]])
        m = np.hstack([rot, (np.array(target) - rot @ hand.center)[:, None]])
        knuckles = rot @ hand.knuckles
        label, alpha = _draw_tool(frame, cut, rng, px_per_cm, target, _tool_angle(cut, knuckles, rng), True)
        mask = cv2.warpAffine(hand.mask, m, size, flags=cv2.INTER_LINEAR)
        if label is None or not _visible_after(label, alpha, mask):
            continue
        skin = _photo_noise(cv2.warpAffine(hand.image, m, size, flags=cv2.INTER_LINEAR), rng, 0.8)
        _paste(frame, skin, cv2.GaussianBlur(mask, (3, 3), 0))
        return frame, [label]
    return _background(size, rng), []


def _scene_photo(size: Tuple[int, int], rng: random.Random) -> Tuple[np.ndarray, List[Label]]:
    """A labelled workshop photo, randomly cropped and mirrored."""
    assert _assets is not None
    path, label_path = rng.choice(_assets.photos)
    img = read_image(path)
    h, w = img.shape[:2]
    m = _cover(img, size, rng, 0.55)
    if rng.random() < 0.35:  # whole photo on a plain border
        s = min(size[0] / w, size[1] / h)
        m = np.array([[s, 0, (size[0] - w * s) / 2], [0, s, (size[1] - h * s) / 2]])
    scale = abs(m[0, 0])
    if scale < 0.6:
        img = cv2.GaussianBlur(img, (0, 0), 0.35 / scale)
    frame = _photo_noise(
        cv2.warpAffine(img, m, size, flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114)), rng, 0.7
    )
    labels: List[Label] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        cls, xc, yc, bw, bh = (float(v) for v in line.split())
        xs = sorted(m[0, 0] * (xc + d * bw / 2) * w + m[0, 2] for d in (-1, 1))
        ys = sorted(m[1, 1] * (yc + d * bh / 2) * h + m[1, 2] for d in (-1, 1))
        x0, x1 = max(0.0, xs[0]), min(float(size[0]), xs[1])
        y0, y1 = max(0.0, ys[0]), min(float(size[1]), ys[1])
        if x1 - x0 < 10 or y1 - y0 < 10 or (x1 - x0) * (y1 - y0) < 0.35 * (xs[1] - xs[0]) * (ys[1] - ys[0]):
            continue
        labels.append((int(cls), x0, y0, x1, y1))
    return frame, labels


def _camera_effects(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """What a webcam does to a frame: motion blur, low resolution, noise."""
    h, w = img.shape[:2]
    if rng.random() < 0.18:
        k = rng.choice((5, 7, 9))
        kernel = np.zeros((k, k), np.float32)
        a = rng.uniform(0, math.pi)
        c = k // 2
        cv2.line(kernel, (round(c - c * math.cos(a)), round(c - c * math.sin(a))), (round(c + c * math.cos(a)), round(c + c * math.sin(a))), 1.0)
        img = cv2.filter2D(img, -1, kernel / max(1.0, kernel.sum()))
    if rng.random() < 0.25:
        s = rng.uniform(0.45, 0.85)
        img = cv2.resize(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.3:
        noise = np.random.default_rng(rng.randrange(2**31)).normal(0, rng.uniform(2, 9), img.shape[:2]).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise[..., None], 0, 255).astype(np.uint8)
    return img


def make_scene(seed: int) -> Tuple[np.ndarray, List[Label]]:
    assert _assets is not None
    rng = random.Random(seed)
    size = rng.choice(FRAME_SIZES)
    kind = rng.random()
    if kind < 0.07:  # nothing to find: people, rooms and empty hands
        if _assets.hands and rng.random() < 0.6:
            frame, labels = _scene_selfie(size, rng, with_tool=False)
        else:
            frame, labels = _background(size, rng), []
    elif kind < 0.22:
        frame, labels = _scene_photo(size, rng)
    elif kind < 0.52 and _assets.hands:
        frame, labels = _scene_selfie(size, rng)
    else:
        frame, labels = _scene_room(size, rng)
    return _camera_effects(frame, rng), labels


CLOSE_UP_SIZE = 248  # a little more than the model needs, so that training can shift and zoom


def make_close_ups(seed: int) -> List[Tuple[np.ndarray, str]]:
    """Close-ups of the tools in one random scene, and sometimes of a spot without any tool."""
    assert _assets is not None
    rng = random.Random(seed)
    size = rng.choice(((640, 480), (640, 360), (640, 480), (480, 640), (960, 720)))
    kind = rng.random()
    labels: List[Label] = []
    if kind < 0.10 and _assets.hands:
        frame, labels = _scene_selfie(size, rng, with_tool=False)
    elif kind < 0.25 and _assets.photos:
        frame, labels = _scene_photo(size, rng)
    elif kind < 0.50 and _assets.hands:
        frame, labels = _scene_selfie(size, rng)
    else:
        frame, labels = _scene_room(size, rng)
    frame = _camera_effects(frame, rng)
    if len(labels) > 4:
        labels = rng.sample(labels, 4)

    out = []
    for cls, x0, y0, x1, y1 in labels:
        # The box of the first model is never exact: move and resize it a little
        longer = max(x1 - x0, y1 - y0)
        center = ((x0 + x1) / 2 + rng.gauss(0, 0.05) * longer, (y0 + y1) / 2 + rng.gauss(0, 0.05) * longer)
        side = 1.15 * longer * math.exp(rng.uniform(-0.14, 0.26))
        out.append((crop_square(frame, center, side, CLOSE_UP_SIZE), CLASS_NAMES[cls]))
    if not labels or rng.random() < 0.07:
        for _ in range(8):
            side = math.exp(rng.uniform(math.log(60), math.log(min(size) * 0.9)))
            cx, cy = rng.uniform(0.1, 0.9) * size[0], rng.uniform(0.1, 0.9) * size[1]
            spot = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
            if all(_shared(spot, label[1:]) < 0.06 * side * side for label in labels):
                out.append((crop_square(frame, (cx, cy), side * 1.1, CLOSE_UP_SIZE), NONE_CLASS))
                break
    return out


def _shared(a: Sequence[float], b: Sequence[float]) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


# --- Writing ----------------------------------------------------------------


def _yolo_lines(labels: List[Label], w: int, h: int) -> str:
    rows = []
    for cls, x0, y0, x1, y1 in labels:
        rows.append(f"{cls} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
    return "\n".join(rows) + ("\n" if rows else "")


def _init_worker(assets: Assets) -> None:
    global _assets
    _assets = assets
    cv2.setNumThreads(1)


def _write_scene(job: Tuple[int, str, Path]) -> int:
    seed, split, out_dir = job
    frame, labels = make_scene(seed)
    h, w = frame.shape[:2]
    name = f"s{seed:07d}"
    quality = 70 + seed % 25
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Görüntü kodlanamadı: {name}")
    (out_dir / "images" / split / f"{name}.jpg").write_bytes(buf.tobytes())
    (out_dir / "labels" / split / f"{name}.txt").write_text(_yolo_lines(labels, w, h), encoding="utf-8")
    return len(labels)


def _write_close_ups(job: Tuple[int, str, Path]) -> int:
    seed, split, out_dir = job
    crops = make_close_ups(seed)
    for i, (crop, name) in enumerate(crops):
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise RuntimeError(f"Görüntü kodlanamadı: {seed}")
        (out_dir / "crops" / split / name / f"c{seed:07d}_{i}.jpg").write_bytes(buf.tobytes())
    return len(crops)


def build(
    count: int, val_count: int, backgrounds: Optional[Path], hands: Optional[Path], out_dir: Path = SYNTH_DIR,
    exclude: Sequence[str] = (), seed: int = 0, workers: int = 4, crop_scenes: int = 0,
) -> int:
    """Write `count` training and `val_count` validation frames and the close-ups of `crop_scenes` more scenes.

    Returns the number of labelled tools in the frames.
    """
    assets = collect_assets(backgrounds, hands, exclude)
    empty = [c for c, found in zip(CLASS_NAMES, assets.cutouts) if not found]
    if len(empty) == len(CLASS_NAMES):
        raise SystemExit(f"[HATA] Kesilmiş alet görüntüsü yok: {CUTOUT_DIR}")
    if empty:
        print(f"[UYARI] Kesilmiş görüntüsü olmayan sınıflar: {', '.join(empty)}")
    if not assets.hands or not assets.backgrounds:
        print("[UYARI] --hands ve --backgrounds verilmezse model elde tutulan aletlerde zayıf kalır.")

    jobs, crop_jobs = [], []
    for split, n, first in (("train", count, seed * 1_000_000), ("val", val_count, seed * 1_000_000 + 900_000)):
        for kind in ("images", "labels"):
            folder = out_dir / kind / split
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True)
        jobs += [(first + i, split, out_dir) for i in range(n)]
        shutil.rmtree(out_dir / "crops" / split, ignore_errors=True)
        for name in (*CLASS_NAMES, NONE_CLASS):
            (out_dir / "crops" / split / name).mkdir(parents=True)
        crop_jobs += [(first + 500_000 + i, split, out_dir) for i in range(crop_scenes * n // max(1, count))]
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(assets,)) as pool:
        total = sum(pool.map(_write_scene, jobs, chunksize=32))
        close_ups = sum(pool.map(_write_close_ups, crop_jobs, chunksize=32))
    print(f"[OK] {count} eğitim + {val_count} doğrulama görüntüsü, {total} etiket, {close_ups} yakın plan: {out_dir}")
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description="YOLO eğitim setini hazırla")
    ap.add_argument("--count", type=int, default=10000, help="Üretilecek eğitim görüntüsü sayısı")
    ap.add_argument("--val-count", type=int, default=400)
    ap.add_argument("--crop-scenes", type=int, default=24000, help="Yakın plan üretilecek sahne sayısı")
    ap.add_argument("--backgrounds", type=Path, default=PHOTOS_DIR / "backgrounds", help="İnsan ve oda fotoğrafları klasörü")
    ap.add_argument("--hands", type=Path, default=PHOTOS_DIR / "hands", help="Kapalı el fotoğrafları, maskeleri ve anahtar noktaları")
    ap.add_argument("--exclude", nargs="*", default=[], help="Test için ayrılan fotoğrafların adları (başlangıcı yeterli)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    for folder in (args.backgrounds, args.hands):
        if not folder.is_dir():
            raise SystemExit(f"[HATA] Klasör bulunamadı: {folder}. Önce scripts/fetch_training_photos.py çalıştırın.")
    build(args.count, args.val_count, args.backgrounds, args.hands, exclude=args.exclude, seed=args.seed, workers=args.workers, crop_scenes=args.crop_scenes)


if __name__ == "__main__":
    main()
