"""Gerçek TÜBİTAK MTA alet kırpıntılarıyla tekrarlanabilir demo sahnesi ve video üretici.

Üretilen dosyalar:
    - data/demo/mta_reference.png      (1280x720, 4 ArUco köşe işaretçili referans pano)
    - configs/demo_zones.json          (paylaşılan sözleşmeye birebir uygun ROI bölgesi tanımı)
    - data/demo/mta_demo_scenario.mp4  (1280x720, 10 fps, 26s = 260 kare, mp4v, <= 5 MB)
    - data/demo/demo_ground_truth.json (olay zaman çizelgesi, örtme ve bozulma etiketleri)

Gizlilik:
    Yalnızca 2026-12-24 tarihli seçili TÜBİTAK MTA fotoğrafları okunur.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import read_image, write_image  # noqa: E402

DEFAULT_SOURCE_DIR = Path.home() / "Downloads" / "Mobile Devices"
TARGET_DATE = dt.date(2026, 12, 24)

OUT_DEMO_DIR = PROJECT_ROOT / "data" / "demo"
OUT_ZONES_PATH = PROJECT_ROOT / "configs" / "demo_zones.json"

CANVAS_W = 1280
CANVAS_H = 720
FPS = 10
DURATION_SEC = 26.0
TOTAL_FRAMES = int(round(FPS * DURATION_SEC))
SPLIT_Y = 368

# 4 köşe ArUco işaretçisi (DICT_4X4_50, IDs: 0=TL, 1=TR, 2=BR, 3=BL)
MARKER_PX = 72
MARKER_BORDER = 10
MARKER_TOTAL = MARKER_PX + 2 * MARKER_BORDER  # 92px
MARKER_POSITIONS: List[Tuple[int, int, int]] = [
    (0, 14, 14),
    (1, CANVAS_W - 14 - MARKER_TOTAL, 14),
    (2, CANVAS_W - 14 - MARKER_TOTAL, CANVAS_H - 14 - MARKER_TOTAL),
    (3, 14, CANVAS_H - 14 - MARKER_TOTAL),
]


def load_mta_photo(source_dir: Path, filename: str, expected_date: dt.date = TARGET_DATE) -> np.ndarray:
    """Tarih doğrulaması yaparak yalnızca belirtilen güne ait MTA fotoğrafını okur."""
    path = source_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Gerekli MTA fotoğrafı bulunamadı: {path}")
    file_date = dt.date.fromtimestamp(path.stat().st_mtime)
    if file_date != expected_date:
        raise PermissionError(
            f"Gizlilik koruması: {filename} tarihi {file_date}, beklenen {expected_date}."
        )
    img = read_image(path)
    if img is None:
        raise RuntimeError(f"Fotoğraf okunamadı: {path}")
    return img


def crop_norm(img: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    h, w = img.shape[:2]
    return img[int(h * y0) : int(h * y1), int(w * x0) : int(w * x1)].copy()


def clean_mask(mask: np.ndarray, open_k: int = 3, close_k: int = 7, keep_largest: bool = False) -> np.ndarray:
    """İkili maskeyi morfolojik olarak temizler ve kenarları hafif yumuşatır."""
    m = (mask > 0).astype(np.uint8) * 255
    if open_k > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    if close_k > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    if keep_largest:
        num, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if num > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            best = 1 + int(np.argmax(areas))
            m = np.where(labels == best, 255, 0).astype(np.uint8)
    # Delikleri doldur (büyük konturlar içi)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    min_area = max(60, int(0.002 * m.shape[0] * m.shape[1]))
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
    return filled


def tight_crop_rgba(bgr: np.ndarray, mask: np.ndarray, pad: int = 6) -> np.ndarray:
    """Maske sınırlarına sıkı kırparak yumuşak kenarlı BGRA kesit döndürür."""
    ys, xs = np.where(mask > 127)
    if len(xs) == 0 or len(ys) == 0:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    h, w = mask.shape[:2]
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    y1 = min(h, int(ys.max()) + pad + 1)
    crop_bgr = bgr[y0:y1, x0:x1]
    crop_alpha = cv2.GaussianBlur(mask[y0:y1, x0:x1], (5, 5), 0.9)
    return np.dstack([crop_bgr, crop_alpha])


def segment_screwdriver(img: np.ndarray) -> np.ndarray:
    """89023.jpg — nötr gri zemin üzerinde kırmızı/sarı İzeltaş tornavida."""
    crop = crop_norm(img, 0.38, 0.08, 0.65, 0.90)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    # Kırmızı/sarı sap ve gövde: doygunluk yüksek. Metal uç: üst bölgede düşük parlaklık.
    fg_sat = s > 55
    fg_tip = (v < 115) & (np.arange(crop.shape[0])[:, None] < crop.shape[0] * 0.25)
    mask = clean_mask((fg_sat | fg_tip).astype(np.uint8) * 255, open_k=3, close_k=9, keep_largest=True)
    return tight_crop_rgba(crop, mask, pad=6)


def segment_yellow_bench_tool(
    img: np.ndarray,
    box: Tuple[float, float, float, float],
    keep_largest: bool = True,
    close_k: int = 7,
    shadow_protect: bool = False,
) -> np.ndarray:
    """Sarı MTA tezgahı üzerindeki metal/kırmızı/siyah aletleri yüksek doğrulukla ayırır."""
    crop = crop_norm(img, *box)
    # Hızlı işlem için makul boyuta indir
    ch, cw = crop.shape[:2]
    if max(ch, cw) > 900:
        sc = 900.0 / max(ch, cw)
        crop = cv2.resize(crop, (int(cw * sc), int(ch * sc)), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    _, a_ch, b_ch = cv2.split(lab)

    # Sarı tezgah arka planı (b* çok yüksek, a* nötr, HSV H 15..39)
    bg_yellow = (h_ch >= 15) & (h_ch <= 40) & (s_ch >= 90) & (v_ch >= 95) & (b_ch >= 145)
    if shadow_protect:
        # Kargaburun / sac makasındaki koyu gölgeyi sarımsı ama düşük parlaklıklı piksel olarak ele
        bg_shadow = (h_ch >= 14) & (h_ch <= 40) & (s_ch >= 85) & (v_ch >= 68) & (a_ch < 138)
        bg = bg_yellow | bg_shadow
    else:
        bg = bg_yellow

    # Çok parlak masa yansımalarını (lamba parlaması) arka plan say
    glare = (v_ch > 192) & (s_ch < 78)
    fg = ~(bg | glare)

    # Kırmızı saplar (a* yüksek) ve koyu metal parçalar (v düşük) kesin ön plan
    fg |= (a_ch > 148) & (s_ch > 70)
    fg |= (v_ch < 115) & (s_ch < 65)
    fg |= (v_ch < 72)

    if shadow_protect:
        # Kargaburun ağzının sağ taraftaki metal uçlarını koru, altındaki yuvarlak parlamayı temizle
        ch, cw = crop.shape[:2]
        yg, xg = np.ogrid[:ch, :cw]
        lower_glare = (yg > ch * 0.54) & (xg > cw * 0.42) & (v_ch > 175) & (s_ch < 95)
        fg &= ~lower_glare
        fg |= (yg > ch * 0.34) & (yg < ch * 0.56) & (xg > cw * 0.44) & (v_ch < 165) & (s_ch < 55)

    mask = clean_mask(fg.astype(np.uint8) * 255, open_k=3, close_k=close_k, keep_largest=keep_largest)
    return tight_crop_rgba(crop, mask, pad=6)


def segment_kargaburun(img: np.ndarray) -> np.ndarray:
    """89045.jpg — kırmızı saplı kargaburun (ince çelik ağızlar korunarak)."""
    crop = crop_norm(img, 0.28, 0.28, 0.74, 0.71)
    ch, cw = crop.shape[:2]
    sc = 900.0 / max(ch, cw)
    crop = cv2.resize(crop, (int(cw * sc), int(ch * sc)), interpolation=cv2.INTER_AREA)
    ch, cw = crop.shape[:2]

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    _, a_ch, b_ch = cv2.split(lab)

    # Sarı masa ve lamba yansıması arka plan
    bg_yellow = (h_ch >= 15) & (h_ch <= 40) & (s_ch >= 90) & (v_ch >= 95) & (b_ch >= 148)
    bg_shadow = (h_ch >= 14) & (h_ch <= 40) & (s_ch >= 85) & (v_ch >= 68) & (a_ch < 138)
    yg, xg = np.ogrid[:ch, :cw]
    lower_glare = (yg > ch * 0.54) & (xg > cw * 0.42) & (v_ch > 175) & (s_ch < 95)

    fg = ~(bg_yellow | bg_shadow | lower_glare)
    # Kırmızı saplar ve koyu gölgeler kesin ön plan
    fg |= (a_ch > 148) & (s_ch > 70)
    fg |= v_ch < 72
    # Sağ yarıdaki ince çelik kargaburun ağızları (b* daha düşük veya doygunluk düşük)
    jaw_zone = (yg > ch * 0.34) & (yg < ch * 0.60) & (xg > cw * 0.56) & (xg < cw * 0.96)
    fg |= jaw_zone & ((b_ch < 150) | (s_ch < 105) | (v_ch < 105))
    fg &= ~lower_glare

    mask = clean_mask(fg.astype(np.uint8) * 255, open_k=3, close_k=5, keep_largest=True)
    return tight_crop_rgba(crop, mask, pad=6)


def segment_magnifier(img: np.ndarray) -> np.ndarray:
    """89035.jpg — sarı tezgah üzerindeki büyüteçli tutucu (üçüncü el) + cam mercek."""
    crop = crop_norm(img, 0.14, 0.19, 0.76, 0.80)
    ch, cw = crop.shape[:2]
    if max(ch, cw) > 900:
        sc = 900.0 / max(ch, cw)
        crop = cv2.resize(crop, (int(cw * sc), int(ch * sc)), interpolation=cv2.INTER_AREA)
    ch, cw = crop.shape[:2]

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    _, _, b_ch = cv2.split(lab)

    # Sarı masa ve lamba yansıması (beyaz parlak leke) arka plan
    bg_yellow = (h_ch >= 15) & (h_ch <= 42) & (s_ch >= 68) & (v_ch >= 75) & (b_ch >= 140)
    bg_glare = (v_ch > 195) & (s_ch < 85)
    # Sağ alt köşedeki parlak beyaz masa lambası lekesini kesinlikle dışarıda bırak
    bg_corner_glare = (np.arange(ch)[:, None] > ch * 0.72) & (np.arange(cw)[None, :] > cw * 0.56) & (v_ch > 170) & (s_ch < 95)
    fg = ~(bg_yellow | bg_glare | bg_corner_glare)
    # Koyu döküm taban ve krom kollar kesin ön plan
    fg |= v_ch < 82
    fg |= (s_ch < 36) & (v_ch > 130) & (~bg_corner_glare) & (~bg_glare)

    mask = clean_mask(fg.astype(np.uint8) * 255, open_k=3, close_k=5, keep_largest=False)
    # Yalnızca metal gövdeye ait anlamlı büyük parçaları koru (köşedeki parlamaları at)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    min_area = int(0.015 * ch * cw)
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        cx, cy = centroids[i]
        # Sağ alttaki yuvarlak parlama adasını reddet
        if cx > cw * 0.58 and cy > ch * 0.72:
            continue
        if area >= min_area:
            cleaned[labels == i] = 255

    # Üstteki cam mercek çemberini hafif yarı-saydam cam olarak koru
    lens_cx, lens_cy = int(cw * 0.55), int(ch * 0.25)
    lens_ax, lens_ay = int(cw * 0.20), int(ch * 0.21)
    lens_mask = np.zeros((ch, cw), dtype=np.uint8)
    cv2.ellipse(lens_mask, (lens_cx, lens_cy), (lens_ax, lens_ay), -10, 0, 360, 255, -1)
    lens_ring = np.zeros((ch, cw), dtype=np.uint8)
    cv2.ellipse(lens_ring, (lens_cx, lens_cy), (lens_ax, lens_ay), -10, 0, 360, 255, 10)
    ring_edge = cv2.ellipse(np.zeros((ch, cw), dtype=np.uint8), (lens_cx, lens_cy), (lens_ax, lens_ay), -10, 0, 360, 255, 3)

    # Hafif gerçekçi cam dokusu ve parlama çizgisi
    bgr_out = crop.copy()
    alpha = cv2.GaussianBlur(cleaned, (5, 5), 0.9).astype(np.float32)

    # Cam içi yarı saydam (açık soğuk tonlu cam)
    glass_tint = np.full_like(bgr_out, (230, 232, 226), dtype=np.float32)
    glass_zone = (lens_mask > 0) & (cleaned == 0)
    bgr_out[glass_zone] = np.clip(bgr_out[glass_zone].astype(np.float32) * 0.25 + glass_tint[glass_zone] * 0.75, 0, 255).astype(np.uint8)
    alpha[glass_zone] = 88.0

    # Krom mercek çerçevesini netleştir
    rim_zone = (lens_ring > 0) & (cleaned == 0)
    bgr_out[rim_zone] = np.array([150, 155, 160], dtype=np.uint8)
    alpha[rim_zone] = 240.0
    bgr_out[ring_edge > 0] = np.array([215, 220, 226], dtype=np.uint8)
    alpha[ring_edge > 0] = 250.0

    final_mask = np.clip(alpha, 0, 255).astype(np.uint8)
    ys, xs = np.where(final_mask > 40)
    if len(xs) == 0 or len(ys) == 0:
        return np.dstack([bgr_out, final_mask])
    pad = 6
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(cw, int(xs.max()) + pad + 1)
    y1 = min(ch, int(ys.max()) + pad + 1)
    return np.dstack([bgr_out[y0:y1, x0:x1], final_mask[y0:y1, x0:x1]])


def segment_dewalt_drill(img: np.ndarray) -> np.ndarray:
    """89043.jpg — DeWalt 18V XR akülü matkap için sıkı GrabCut tabanlı stüdyo kesiti."""
    crop = crop_norm(img, 0.19, 0.25, 0.74, 0.99)
    ch, cw = crop.shape[:2]
    sc = 640.0 / max(ch, cw)
    small = cv2.resize(crop, (int(cw * sc), int(ch * sc)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    # Matkap gövdesinin genel zarfı (T şekli: üst gövde + ortada kabza + altta akü)
    gc_mask[int(sh * 0.06) : int(sh * 0.36), int(sw * 0.02) : int(sw * 0.90)] = cv2.GC_PR_FGD
    gc_mask[int(sh * 0.32) : int(sh * 0.72), int(sw * 0.44) : int(sw * 0.70)] = cv2.GC_PR_FGD
    gc_mask[int(sh * 0.66) : int(sh * 0.99), int(sw * 0.38) : int(sw * 0.82)] = cv2.GC_PR_FGD

    # Kesin arka plan: delikli pano üst kenar, sol alttaki Quick 861DE + sarı masa, sağdaki kablolar
    gc_mask[0 : int(sh * 0.09), :] = cv2.GC_BGD
    gc_mask[0 : int(sh * 0.16), 0 : int(sw * 0.36)] = cv2.GC_BGD
    gc_mask[0 : int(sh * 0.14), int(sw * 0.84) :] = cv2.GC_BGD
    gc_mask[int(sh * 0.31) :, 0 : int(sw * 0.43)] = cv2.GC_BGD
    gc_mask[int(sh * 0.28) : int(sh * 0.33), 0 : int(sw * 0.22)] = cv2.GC_BGD
    gc_mask[int(sh * 0.35) : int(sh * 0.68), int(sw * 0.68) :] = cv2.GC_BGD
    gc_mask[int(sh * 0.30) :, int(sw * 0.84) :] = cv2.GC_BGD
    gc_mask[int(sh * 0.68) :, 0 : int(sw * 0.36)] = cv2.GC_BGD
    gc_mask[int(sh * 0.36) : int(sh * 0.56), int(sw * 0.36) : int(sw * 0.48)] = cv2.GC_PR_BGD

    # Yeşil kesim matını kesin arka plan olarak işaretle
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    green_mat = (hsv[:, :, 0] >= 50) & (hsv[:, :, 0] <= 102) & (hsv[:, :, 1] >= 55)
    gc_mask[green_mat] = cv2.GC_BGD

    # Sağ arkadaki kırmızı/turuncu multimetre-kablo parçasını kesin dışarıda bırak
    right_red = (
        (np.arange(sw)[None, :] > sw * 0.66)
        & (np.arange(sh)[:, None] > sh * 0.32)
        & (np.arange(sh)[:, None] < sh * 0.60)
        & (((hsv[:, :, 0] <= 14) | (hsv[:, :, 0] >= 160)) & (hsv[:, :, 1] > 100))
    )
    gc_mask[right_red] = cv2.GC_BGD

    # Sol arkadaki Quick 861DE bulanık beyaz kutu
    quick_bg = (
        (np.arange(sh)[:, None] > sh * 0.33)
        & (np.arange(sh)[:, None] < sh * 0.68)
        & (np.arange(sw)[None, :] < sw * 0.46)
        & (hsv[:, :, 1] < 70)
    )
    gc_mask[quick_bg] = cv2.GC_BGD

    # Kesin ön plan çekirdekleri (mandren, motor gövdesi, kabza, akü)
    cv2.rectangle(gc_mask, (int(sw * 0.08), int(sh * 0.16)), (int(sw * 0.46), int(sh * 0.31)), cv2.GC_FGD, -1)
    cv2.rectangle(gc_mask, (int(sw * 0.44), int(sh * 0.12)), (int(sw * 0.85), int(sh * 0.32)), cv2.GC_FGD, -1)
    cv2.rectangle(gc_mask, (int(sw * 0.52), int(sh * 0.33)), (int(sw * 0.67), int(sh * 0.69)), cv2.GC_FGD, -1)
    cv2.rectangle(gc_mask, (int(sw * 0.42), int(sh * 0.70)), (int(sw * 0.77), int(sh * 0.94)), cv2.GC_FGD, -1)

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(small, gc_mask, None, bgd_model, fgd_model, 6, cv2.GC_INIT_WITH_MASK)

    bin_mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    bin_mask = clean_mask(bin_mask, open_k=3, close_k=5, keep_largest=True)
    return tight_crop_rgba(small, bin_mask, pad=6)


def segment_multimeter(img: np.ndarray) -> np.ndarray:
    """89038.jpg sağ tarafındaki kırmızı/siyah dijital multimetre."""
    crop = crop_norm(img, 0.715, 0.40, 1.00, 0.66)
    ch, cw = crop.shape[:2]
    if max(ch, cw) > 700:
        sc = 700.0 / max(ch, cw)
        crop = cv2.resize(crop, (int(cw * sc), int(ch * sc)), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    _, a_ch, b_ch = cv2.split(lab)

    # Sarı masa arka planı
    bg_yellow = (h_ch >= 16) & (h_ch <= 40) & (s_ch >= 90) & (v_ch >= 95) & (b_ch >= 145)
    # Sol kenardaki Quick 861DE açık gri/yeşilimsi gövde dilimi
    x_grid = np.arange(crop.shape[1])[None, :]
    bg_quick = (x_grid < crop.shape[1] * 0.14) & (s_ch < 65)
    # Kırmızı kılıf ve siyah ön panel kesin ön plan
    fg_red = ((h_ch <= 12) | (h_ch >= 165)) & (s_ch > 90)
    fg_red |= a_ch > 148
    fg_dark = v_ch < 95
    fg = (~(bg_yellow | bg_quick)) | fg_red | fg_dark

    # Üst arkadaki dağınık kabloları azaltmak için sadece en büyük ana gövdeyi al
    mask = clean_mask(fg.astype(np.uint8) * 255, open_k=5, close_k=9, keep_largest=True)
    return tight_crop_rgba(crop, mask, pad=6)


def build_workshop_background(pegboard_src: np.ndarray, bench_src: np.ndarray) -> np.ndarray:
    """Gerçek MTA delikli pano (89046) ve sarı tezgah (89055) dokularından 1280x720 sahne üretir."""
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)

    # Üst bölüm: gerçek gri kare delikli pano yaması (89046.jpg sol şeridi)
    peg_patch = crop_norm(pegboard_src, 0.02, 0.06, 0.28, 0.90)
    # Pano deliklerini daha zarif/dengeli göstermek için biraz küçült ve yatayda simetrik döşe
    target_h = SPLIT_Y
    patch_w = int(round(peg_patch.shape[1] * (target_h / float(peg_patch.shape[0]))))
    peg_scaled = cv2.resize(peg_patch, (patch_w, target_h), interpolation=cv2.INTER_AREA)
    peg_flip = cv2.flip(peg_scaled, 1)

    tiles = []
    cur_x = 0
    idx = 0
    while cur_x < CANVAS_W:
        tiles.append(peg_scaled if idx % 2 == 0 else peg_flip)
        cur_x += patch_w
        idx += 1
    peg_full = np.hstack(tiles)[:, :CANVAS_W]
    # Hafif kontrast & koyulaştırma -> aletler net öne çıksın
    peg_full = cv2.convertScaleAbs(peg_full, alpha=0.82, beta=-10)
    canvas[:SPLIT_Y, :] = peg_full

    # Alt bölüm: gerçek sarı TÜBİTAK MTA tezgah rengi + hafif aydınlatma gradyanı
    bench_patch = crop_norm(bench_src, 0.65, 0.12, 0.94, 0.56)
    mean_bgr = np.median(bench_patch.reshape(-1, 3), axis=0)
    bench_h = CANVAS_H - SPLIT_Y
    bench_bg = np.full((bench_h, CANVAS_W, 3), mean_bgr, dtype=np.float32)

    # Gerçek tezgahın hafif dokusunu ve üstten gelen lamba gradyanını ekle
    yy, xx = np.mgrid[0:bench_h, 0:CANVAS_W].astype(np.float32)
    grad_y = 1.04 - 0.14 * (yy / float(bench_h))
    vignette_x = 1.0 - 0.06 * ((xx - CANVAS_W * 0.5) / (CANVAS_W * 0.5)) ** 2
    light = (grad_y * vignette_x)[:, :, None]
    rng = np.random.default_rng(7)
    micro_noise = rng.normal(0.0, 2.0, size=(bench_h, CANVAS_W, 1)).astype(np.float32)
    bench_bg = np.clip(bench_bg * light + micro_noise, 0, 255).astype(np.uint8)
    canvas[SPLIT_Y:, :] = bench_bg

    # Pano ile tezgah arasında ince metalik alüminyum şerit
    cv2.rectangle(canvas, (0, SPLIT_Y - 5), (CANVAS_W, SPLIT_Y + 4), (58, 62, 68), -1)
    cv2.line(canvas, (0, SPLIT_Y - 5), (CANVAS_W, SPLIT_Y - 5), (125, 132, 140), 2)
    cv2.line(canvas, (0, SPLIT_Y + 4), (CANVAS_W, SPLIT_Y + 4), (30, 32, 36), 2)
    return canvas


def draw_aruco_markers(canvas: np.ndarray) -> List[Dict[str, Any]]:
    """4 köşeye yüksek kontrastlı beyaz çerçeveli DICT_4X4_50 ArUco işaretçileri basar."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    placed: List[Dict[str, Any]] = []
    for marker_id, x, y in MARKER_POSITIONS:
        cv2.rectangle(canvas, (x, y), (x + MARKER_TOTAL - 1, y + MARKER_TOTAL - 1), (255, 255, 255), -1)
        marker_img = cv2.aruco.generateImageMarker(aruco_dict, marker_id, MARKER_PX)
        marker_bgr = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)
        ix = x + MARKER_BORDER
        iy = y + MARKER_BORDER
        canvas[iy : iy + MARKER_PX, ix : ix + MARKER_PX] = marker_bgr
        cv2.rectangle(canvas, (x, y), (x + MARKER_TOTAL - 1, y + MARKER_TOTAL - 1), (40, 44, 52), 1)
        placed.append({"id": marker_id, "bbox": [x, y, MARKER_TOTAL, MARKER_TOTAL]})
    return placed


def draw_empty_slot_hint(canvas: np.ndarray, bbox: Tuple[int, int, int, int], on_pegboard: bool) -> None:
    """Boş alet yuvasında temiz 5S gölge-pano alanı ve zarif köşe kılavuzları."""
    x, y, w, h = bbox
    if on_pegboard:
        # 5S atölye standardı: delikli pano üzerinde hafif mat arka plaka (kontrastı ve okunurluğu artırır)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x + 2, y + 2), (x + w - 2, y + h - 2), (206, 210, 216), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
        cv2.rectangle(canvas, (x + 2, y + 2), (x + w - 2, y + h - 2), (110, 118, 130), 2)
    color = (62, 68, 80) if on_pegboard else (130, 112, 32)
    corner = 14
    thick = 2
    pts = [
        ((x + 6, y + 6), (x + 6 + corner, y + 6), (x + 6, y + 6 + corner)),
        ((x + w - 6, y + 6), (x + w - 6 - corner, y + 6), (x + w - 6, y + 6 + corner)),
        ((x + 6, y + h - 6), (x + 6 + corner, y + h - 6), (x + 6, y + h - 6 - corner)),
        ((x + w - 6, y + h - 6), (x + w - 6 - corner, y + h - 6), (x + w - 6, y + h - 6 - corner)),
    ]
    for p0, p1, p2 in pts:
        cv2.line(canvas, p0, p1, color, thick, cv2.LINE_AA)
        cv2.line(canvas, p0, p2, color, thick, cv2.LINE_AA)


def paste_tool_with_shadow(canvas: np.ndarray, rgba: np.ndarray, bbox: Tuple[int, int, int, int], pad: int = 5) -> None:
    """BGRA alet kesitini bbox içine oranlı sığdırıp yumuşak gölgeyle yapıştırır."""
    x, y, w, h = bbox
    max_w = max(10, w - 2 * pad)
    max_h = max(10, h - 2 * pad)
    sh, sw = rgba.shape[:2]
    scale = min(max_w / float(sw), max_h / float(sh))
    nw = max(1, int(round(sw * scale)))
    nh = max(1, int(round(sh * scale)))
    resized = cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA)

    px = x + (w - nw) // 2
    py = y + (h - nh) // 2

    alpha = resized[:, :, 3:4].astype(np.float32) / 255.0
    rgb = resized[:, :, :3].astype(np.float32)

    # Yumuşak düşen gölge
    shadow_shift_x, shadow_shift_y = 6, 8
    sx0 = max(0, px + shadow_shift_x)
    sy0 = max(0, py + shadow_shift_y)
    sx1 = min(canvas.shape[1], px + nw + shadow_shift_x)
    sy1 = min(canvas.shape[0], py + nh + shadow_shift_y)
    if sx1 > sx0 and sy1 > sy0:
        a_slice = alpha[
            sy0 - (py + shadow_shift_y) : sy1 - (py + shadow_shift_y),
            sx0 - (px + shadow_shift_x) : sx1 - (px + shadow_shift_x),
            0,
        ]
        shadow_alpha = cv2.GaussianBlur(a_slice, (13, 13), 4.0) * 0.40
        roi = canvas[sy0:sy1, sx0:sx1].astype(np.float32)
        canvas[sy0:sy1, sx0:sx1] = np.clip(roi * (1.0 - shadow_alpha[:, :, None]), 0, 255).astype(np.uint8)

    # Alet bindirmesi
    roi = canvas[py : py + nh, px : px + nw].astype(np.float32)
    blended = rgb * alpha + roi * (1.0 - alpha)
    canvas[py : py + nh, px : px + nw] = np.clip(blended, 0, 255).astype(np.uint8)


def draw_hand_occlusion(canvas: np.ndarray, target_bbox: Tuple[int, int, int, int], progress: float) -> None:
    """0..1 ilerlemeye göre soldan gelip tornavida ROI'sini geçen gerçekçi el/kol örtmesi."""
    x, y, w, h = target_bbox
    # Hızlı giriş-çıkış zarfı: tornavida ROI'sini net örter ve hareket eşiğinin (26) üzerine çıkar
    envelope = math.sin(math.pi * progress) ** 0.75
    hand_cx = int(-110 + envelope * (x + w * 0.92 + 110))
    hand_cy = int(y + h * 0.50 + math.sin(progress * math.pi * 4.0) * 18)

    overlay = canvas.copy()
    shadow_layer = canvas.copy()

    sleeve_color = (58, 36, 26)  # Koyu lacivert iş kıyafeti kolu (BGR, yüksek kontrast)
    skin_color = (146, 178, 224)  # Doğal ten tonu (BGR)
    skin_shade = (118, 146, 192)

    # Kol gölgesi
    cv2.ellipse(shadow_layer, (hand_cx - 110, hand_cy + 18), (165, 86), -6, 0, 360, (16, 16, 18), -1)
    cv2.ellipse(shadow_layer, (hand_cx + 12, hand_cy + 14), (72, 74), -6, 0, 360, (16, 16, 18), -1)
    cv2.addWeighted(shadow_layer, 0.42, canvas, 0.58, 0, canvas)

    # İş kıyafeti kolu (tornavida bölgesini genişçe süpürür)
    cv2.line(overlay, (-60, hand_cy + 20), (hand_cx - 28, hand_cy), sleeve_color, 164, cv2.LINE_AA)
    # Manşet çizgisi
    cv2.line(overlay, (hand_cx - 46, hand_cy - 68), (hand_cx - 32, hand_cy + 74), (36, 24, 18), 14, cv2.LINE_AA)
    # Avuç içi
    cv2.ellipse(overlay, (hand_cx + 14, hand_cy), (68, 62), -6, 0, 360, skin_color, -1, cv2.LINE_AA)
    # Parmaklar
    for idx, dy in enumerate((-40, -14, 12, 38)):
        flen = 46 - abs(idx - 1.5) * 6
        cv2.line(
            overlay,
            (hand_cx + 42, hand_cy + dy),
            (int(hand_cx + 42 + flen), hand_cy + dy - 4),
            skin_color,
            22,
            cv2.LINE_AA,
        )
        cv2.line(
            overlay,
            (hand_cx + 46, hand_cy + dy + 2),
            (int(hand_cx + 40 + flen), hand_cy + dy - 2),
            skin_shade,
            6,
            cv2.LINE_AA,
        )
    # Başparmak
    cv2.line(overlay, (hand_cx + 12, hand_cy - 48), (hand_cx + 52, hand_cy - 74), skin_color, 22, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.96, canvas, 0.04, 0, canvas)


def apply_lighting_shift(frame: np.ndarray, t_sec: float) -> Tuple[np.ndarray, float]:
    """10.0 - 15.0s arasında yumuşak ±%12 aydınlatma dalgalanması."""
    if not (10.0 <= t_sec < 15.0):
        return frame, 1.0
    phase = (t_sec - 10.0) / 5.0
    gain = 1.0 + 0.12 * math.sin(phase * 2.0 * math.pi)
    shifted = np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return shifted, gain


def apply_camera_jitter(frame: np.ndarray, t_sec: float) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """19.0 - 23.0s arasında ArUco hizalamasını test eden 2-3 px kamera titreşimi."""
    if not (19.0 <= t_sec < 23.0):
        return frame, (0.0, 0.0, 0.0)
    dx = 2.6 * math.sin((t_sec - 19.0) * 5.2) + 0.4 * math.cos((t_sec - 19.0) * 11.7)
    dy = 2.2 * math.cos((t_sec - 19.0) * 4.3)
    angle = 0.28 * math.sin((t_sec - 19.0) * 3.1)
    center = (CANVAS_W * 0.5, CANVAS_H * 0.5)
    mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    mat[0, 2] += dx
    mat[1, 2] += dy
    warped = cv2.warpAffine(
        frame,
        mat,
        (CANVAS_W, CANVAS_H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped, (round(dx, 2), round(dy, 2), round(angle, 3))


def boxes_overlap(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> bool:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    return not (x1 + w1 <= x2 or x2 + w2 <= x1 or y1 + h1 <= y2 or y2 + h2 <= y1)


def main() -> int:
    parser = argparse.ArgumentParser(description="TÜBİTAK MTA demo sahnesi ve test videosu üretici")
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    if not source_dir.is_dir():
        print(f"[HATA] Kaynak klasör bulunamadı: {source_dir}\n       --source-dir ile ham MTA fotoğraflarının klasörünü verin.")
        return 1
    OUT_DEMO_DIR.mkdir(parents=True, exist_ok=True)
    OUT_ZONES_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("[INFO] Gerçek TÜBİTAK MTA fotoğrafları yükleniyor (yalnızca 2026-12-24)...")
    img_tornavida = load_mta_photo(source_dir, "89023.jpg")
    img_buyutec = load_mta_photo(source_dir, "89035.jpg")
    img_multimetre = load_mta_photo(source_dir, "89038.jpg")
    img_dewalt = load_mta_photo(source_dir, "89043.jpg")
    img_kargaburun = load_mta_photo(source_dir, "89045.jpg")
    img_pegboard = load_mta_photo(source_dir, "89046.jpg")
    img_sac_makasi = load_mta_photo(source_dir, "89055.jpg")

    print("[INFO] Alet kesitleri (BGRA) hazırlanıyor...")
    cutouts: Dict[str, np.ndarray] = {
        "izeltas_tornavida": segment_screwdriver(img_tornavida),
        "dewalt_matkap": segment_dewalt_drill(img_dewalt),
        "izeltas_sac_makasi": segment_yellow_bench_tool(
            img_sac_makasi, (0.29, 0.12, 0.62, 0.87), keep_largest=True, close_k=9, shadow_protect=True
        ),
        "kargaburun": segment_kargaburun(img_kargaburun),
        "buyutecli_tutucu": segment_magnifier(img_buyutec),
        "multimetre": segment_multimeter(img_multimetre),
    }

    tools_spec: List[Dict[str, Any]] = [
        {
            "item_id": "izeltas_tornavida",
            "name": "İzeltaş Tornavida",
            "bbox": [195, 72, 130, 280],
            "category": "el_aleti",
            "yolo_class": "izeltas_tornavida",
            "expected_count": 1,
            "low_thresh": 0.48,
            "high_thresh": 0.60,
            "on_pegboard": True,
            "source_file": "89023.jpg",
        },
        {
            "item_id": "dewalt_matkap",
            "name": "DeWalt Akülü Matkap",
            "bbox": [512, 72, 256, 280],
            "category": "guclu_alet",
            "yolo_class": "dewalt_matkap",
            "expected_count": 1,
            "low_thresh": 0.48,
            "high_thresh": 0.60,
            "on_pegboard": True,
            "source_file": "89043.jpg",
        },
        {
            "item_id": "izeltas_sac_makasi",
            "name": "İzeltaş Sac Makası",
            "bbox": [940, 72, 150, 280],
            "category": "kesme_aleti",
            "yolo_class": "izeltas_sac_makasi",
            "expected_count": 1,
            "low_thresh": 0.48,
            "high_thresh": 0.60,
            "on_pegboard": True,
            "source_file": "89055.jpg",
        },
        {
            "item_id": "kargaburun",
            "name": "Kargaburun",
            "bbox": [165, 420, 232, 192],
            "category": "el_aleti",
            "yolo_class": "kargaburun",
            "expected_count": 1,
            "low_thresh": 0.48,
            "high_thresh": 0.60,
            "on_pegboard": False,
            "source_file": "89045.jpg",
        },
        {
            "item_id": "buyutecli_tutucu",
            "name": "Büyüteçli Tutucu",
            "bbox": [530, 386, 220, 256],
            "category": "lehimleme",
            "yolo_class": "buyutecli_tutucu",
            "expected_count": 1,
            "low_thresh": 0.48,
            "high_thresh": 0.60,
            "on_pegboard": False,
            "source_file": "89035.jpg",
        },
        {
            "item_id": "multimetre",
            "name": "Multimetre",
            "bbox": [895, 398, 228, 238],
            "category": "olcum_aleti",
            "yolo_class": "multimetre",
            "expected_count": 1,
            "low_thresh": 0.48,
            "high_thresh": 0.60,
            "on_pegboard": False,
            "source_file": "89038.jpg",
        },
    ]

    # Boş arka plan ve ArUco köşe işaretçileri
    empty_base = build_workshop_background(img_pegboard, img_sac_makasi)
    placed_markers = draw_aruco_markers(empty_base)

    # Çakışma güvenlik kontrolü: hiçbir ROI ArUco işaretçisiyle veya başka ROI ile çakışmamalı
    for t in tools_spec:
        tb = tuple(t["bbox"])
        for mk in placed_markers:
            if boxes_overlap(tb, tuple(mk["bbox"])):
                raise ValueError(f"ROI {t['item_id']} ArUco ID={mk['id']} ile çakışıyor!")
        for other in tools_spec:
            if other["item_id"] != t["item_id"] and boxes_overlap(tb, tuple(other["bbox"])):
                raise ValueError(f"ROI {t['item_id']} ve {other['item_id']} çakışıyor!")

    # Boş yuvalara çok zarif köşe kılavuzları çiz
    for t in tools_spec:
        draw_empty_slot_hint(empty_base, tuple(t["bbox"]), on_pegboard=bool(t["on_pegboard"]))

    # Referans görüntü: tüm 6 alet yerinde
    reference = empty_base.copy()
    for t in tools_spec:
        paste_tool_with_shadow(reference, cutouts[t["item_id"]], tuple(t["bbox"]))

    ref_path = OUT_DEMO_DIR / "mta_reference.png"
    write_image(ref_path, reference)
    print(f"[OK] Referans görüntü kaydedildi: {ref_path}")

    # configs/demo_zones.json (sözleşmeye birebir uygun)
    zones_payload = {
        "reference_image": "data/demo/mta_reference.png",
        "frame_size": [CANVAS_W, CANVAS_H],
        "aruco_enabled": True,
        "zones": [
            {
                "item_id": t["item_id"],
                "name": t["name"],
                "bbox": t["bbox"],
                "category": t["category"],
                "yolo_class": t["yolo_class"],
                "expected_count": t["expected_count"],
                "low_thresh": t["low_thresh"],
                "high_thresh": t["high_thresh"],
            }
            for t in tools_spec
        ],
    }
    OUT_ZONES_PATH.write_text(json.dumps(zones_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Demo zone konfigürasyonu kaydedildi: {OUT_ZONES_PATH}")

    # Video yazımı (mp4v, 1280x720, 10 fps, 260 kare)
    video_path = OUT_DEMO_DIR / "mta_demo_scenario.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, float(FPS), (CANVAS_W, CANVAS_H))
    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter açılamadı: {video_path}")

    tornavida_bbox = tuple(tools_spec[0]["bbox"])
    for frame_idx in range(TOTAL_FRAMES):
        t_sec = frame_idx / float(FPS)

        # Hangi aletler fiziksel olarak yerinde?
        absent = set()
        if 5.0 <= t_sec < 16.0:
            absent.add("dewalt_matkap")
        if 6.0 <= t_sec <= DURATION_SEC:
            absent.add("multimetre")
        if 11.0 <= t_sec <= DURATION_SEC:
            absent.add("kargaburun")

        frame = empty_base.copy()
        for t in tools_spec:
            if t["item_id"] not in absent:
                paste_tool_with_shadow(frame, cutouts[t["item_id"]], tuple(t["bbox"]))

        # 3.0 - 4.2s arasında izeltas_tornavida üzerinden el/kol geçişi (1.2s < 3.0s debounce)
        if 3.0 <= t_sec < 4.2:
            prog = (t_sec - 3.0) / 1.2
            draw_hand_occlusion(frame, tornavida_bbox, prog)

        # 10.0 - 15.0s arası ±%12 aydınlatma değişimi
        frame, _ = apply_lighting_shift(frame, t_sec)

        # 19.0 - 23.0s arası 2-3 px kamera titreşimi
        frame, _ = apply_camera_jitter(frame, t_sec)

        writer.write(frame)

    writer.release()
    video_size_mb = video_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Demo video kaydedildi: {video_path} ({video_size_mb:.2f} MB, {TOTAL_FRAMES} kare)")

    if video_size_mb > 5.0:
        raise RuntimeError(f"Video boyutu sınırı aştı: {video_size_mb:.2f} MB > 5.0 MB")

    # Ground-truth JSON
    ground_truth = {
        "video": "data/demo/mta_demo_scenario.mp4",
        "reference_image": "data/demo/mta_reference.png",
        "zones_config": "configs/demo_zones.json",
        "frame_size": [CANVAS_W, CANVAS_H],
        "fps": FPS,
        "duration_sec": DURATION_SEC,
        "total_frames": TOTAL_FRAMES,
        "missing_confirm_sec": 3.0,
        "return_confirm_sec": 2.0,
        "aruco_markers": placed_markers,
        "tools": [
            {"item_id": t["item_id"], "name": t["name"], "bbox": t["bbox"], "source_file": t["source_file"]}
            for t in tools_spec
        ],
        "physical_intervals_missing": {
            "dewalt_matkap": [[5.0, 16.0]],
            "multimetre": [[6.0, 26.0]],
            "kargaburun": [[11.0, 26.0]],
        },
        "occlusions": [
            {
                "item_id": "izeltas_tornavida",
                "start_sec": 3.0,
                "end_sec": 4.2,
                "duration_sec": 1.2,
                "expected_false_alarms": 0,
                "description": "Kısa süreli el/kol geçiş örtmesi (1.2s < 3.0s debounce)",
            }
        ],
        "perturbations": [
            {
                "type": "lighting_shift",
                "start_sec": 10.0,
                "end_sec": 15.0,
                "amplitude": 0.12,
                "description": "Yumuşak ±%12 aydınlatma dalgalanması (CLAHE dayanıklılık testi)",
            },
            {
                "type": "camera_shake",
                "start_sec": 19.0,
                "end_sec": 23.0,
                "max_shift_px": 3.0,
                "max_angle_deg": 0.28,
                "description": "Hafif kamera titreşimi (ArUco homografi hizalama testi)",
            },
        ],
        "expected_events": [
            {"item_id": "dewalt_matkap", "event_type": "ALINDI", "physical_sec": 5.0, "expected_sec": 8.0, "tolerance_sec": 1.2},
            {"item_id": "multimetre", "event_type": "ALINDI", "physical_sec": 6.0, "expected_sec": 9.0, "tolerance_sec": 1.2},
            {"item_id": "kargaburun", "event_type": "ALINDI", "physical_sec": 11.0, "expected_sec": 14.0, "tolerance_sec": 1.2},
            {"item_id": "dewalt_matkap", "event_type": "GERI_KONDU", "physical_sec": 16.0, "expected_sec": 18.0, "tolerance_sec": 1.2},
        ],
        "expected_end_state": {
            "missing": ["multimetre", "kargaburun"],
            "present": ["izeltas_tornavida", "dewalt_matkap", "izeltas_sac_makasi", "buyutecli_tutucu"],
        },
        "expected_no_event_items": ["izeltas_tornavida", "buyutecli_tutucu", "izeltas_sac_makasi"],
    }
    gt_path = OUT_DEMO_DIR / "demo_ground_truth.json"
    gt_path.write_text(json.dumps(ground_truth, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Ground-truth kaydedildi: {gt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
