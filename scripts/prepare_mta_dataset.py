"""TÜBİTAK MTA ham fotoğraf ve videolarından YOLO eğitim veri seti ve katalog üretici.

GİZLİLİK KURALI:
    Kaynak klasörde farklı tarihlerde kişisel dosyalar bulunabileceği için, bu betik
    YALNIZCA belirtilen tarih (varsayılan: 2026-12-24) ile eşleşen medya dosyalarını
    okur ve diğer dosyalara kesinlikle dokunmaz / listelemez.

Çıktılar:
    - data/mta_dataset_raw/images/train/ ve images/val/ (%80 / %20 deterministik bölünme)
    - data/mta_dataset_raw/labels/train/ ve labels/val/ (boş YOLO etiket klasörleri)
    - data/mta_dataset_raw/dataset_manifest.json (özet rapor)
    - assets/mta_tools_catalog.jpg (Türkçe etiketli görsel katalog, < 400 KB)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import read_image, to_project_relative, write_image  # noqa: E402

DEFAULT_SOURCE_DIR = Path.home() / "Downloads" / "Mobile Devices"
DEFAULT_DATE = "2026-12-24"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "mta_dataset_raw"
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "assets" / "mta_tools_catalog.jpg"

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}

CATALOG_ITEMS: List[Tuple[str, str, str]] = [
    ("89023.jpg", "İzeltaş Tornavida", "El Aleti"),
    ("89026.jpg", "AiXun Havya İstasyonu", "Lehimleme"),
    ("89033.jpg", "PCB Tutucu Mengene", "Montaj"),
    ("89035.jpg", "Büyüteçli Tutucu", "Lehimleme"),
    ("89038.jpg", "Multimetre & Quick 861DE", "Ölçüm / Sıcak Hava"),
    ("89043.jpg", "DeWalt Akülü Matkap", "Güçlü El Aleti"),
    ("89045.jpg", "Kargaburun", "El Aleti"),
    ("89046.jpg", "Sarı Sıkma Pensesi", "El Aleti"),
    ("89049.jpg", "UNI-T DC Güç Kaynağı", "Güç Kaynağı"),
    ("89055.jpg", "İzeltaş Sac Makası", "Kesme Aleti"),
]


def load_tr_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Türkçe karakterleri sorunsuz destekleyen Windows fontunu yükler."""
    candidates = [
        Path(r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf"),
        Path(r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def list_files_for_date(source_dir: Path, target_date: dt.date) -> Tuple[List[Path], List[Path]]:
    """Kaynak dizinden YALNIZCA target_date tarihine ait fotoğraf ve videoları döndürür."""
    if not source_dir.exists():
        raise FileNotFoundError(f"Kaynak klasör bulunamadı: {source_dir}")

    images: List[Path] = []
    videos: List[Path] = []
    for entry in source_dir.iterdir():
        if not entry.is_file():
            continue
        file_date = dt.date.fromtimestamp(entry.stat().st_mtime)
        if file_date != target_date:
            # Gizlilik kuralı: başka tarihli dosyaları yok say, adını bile saklama/yazdırma.
            continue
        ext = entry.suffix.lower()
        if ext in IMAGE_EXTS:
            images.append(entry)
        elif ext in VIDEO_EXTS:
            videos.append(entry)

    images.sort(key=lambda p: p.name)
    videos.sort(key=lambda p: p.name)
    return images, videos


def resize_max_dim(img_bgr: np.ndarray, max_dim: int = 1280) -> np.ndarray:
    """En-boy oranını koruyarak en uzun kenarı max_dim pikselle sınırlar."""
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img_bgr
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def compute_sharpness(img_bgr: np.ndarray) -> float:
    """Laplacian varyansı ile görüntü keskinlik skoru (yüksek = daha keskin)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if max(h, w) > 640:
        scale = 640.0 / max(h, w)
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_dhash(img_bgr: np.ndarray, hash_size: int = 8) -> int:
    """64-bit algısal difference hash (dHash)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def is_duplicate(candidate_hash: int, seen_hashes: List[int], max_dist: int) -> bool:
    return any(hamming_distance(candidate_hash, prev) <= max_dist for prev in seen_hashes)


def extract_video_frames(
    video_path: Path,
    sample_interval_sec: float,
    blur_thresh: float,
    dhash_dist: int,
    max_dim: int,
    seen_hashes: List[int],
    max_frames_per_video: int,
) -> Tuple[List[Tuple[str, np.ndarray, float, int]], Dict[str, Any]]:
    """Videodan belirli aralıklarla keskin ve benzersiz kareler çıkarır."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], {"file": video_path.name, "error": "video_acilmadi"}

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = total_frames / fps if fps > 0 else 0.0
    step_frames = max(1, int(round(fps * sample_interval_sec)))

    kept: List[Tuple[str, np.ndarray, float, int]] = []
    stats = {
        "file": video_path.name,
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "duration_sec": round(duration_sec, 2),
        "sampled": 0,
        "dropped_blur": 0,
        "dropped_dup": 0,
        "kept": 0,
    }

    frame_idx = 0
    while frame_idx < total_frames and len(kept) < max_frames_per_video:
        if frame_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        stats["sampled"] += 1
        resized = resize_max_dim(frame, max_dim=max_dim)
        sharp = compute_sharpness(resized)
        if sharp < blur_thresh:
            stats["dropped_blur"] += 1
            frame_idx += step_frames
            continue

        hval = compute_dhash(resized)
        if is_duplicate(hval, seen_hashes, dhash_dist):
            stats["dropped_dup"] += 1
            frame_idx += step_frames
            continue

        seen_hashes.append(hval)
        sec_mark = frame_idx / fps if fps > 0 else 0.0
        out_name = f"vid_{video_path.stem}_f{frame_idx:05d}_{int(round(sec_mark * 10)):04d}.jpg"
        kept.append((out_name, resized, sharp, hval))
        stats["kept"] += 1
        frame_idx += step_frames

    cap.release()
    return kept, stats


def build_catalog_sheet(
    photo_map: Dict[str, Path],
    output_path: Path,
    jpeg_quality: int = 82,
) -> Tuple[Path, int, List[str]]:
    """10 gerçek TÜBİTAK MTA aletini gösteren Türkçe etiketli görsel katalog üretir."""
    cols, rows = 5, 2
    tile_w, tile_h = 264, 240
    img_h = 186
    pad = 16
    header_h = 74
    footer_h = 34

    canvas_w = pad + cols * (tile_w + pad)
    canvas_h = header_h + pad + rows * (tile_h + pad) + footer_h

    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 28, 36))
    draw = ImageDraw.Draw(canvas)

    # Üst başlık şeridi
    draw.rectangle([0, 0, canvas_w, header_h], fill=(18, 24, 34))
    draw.rectangle([0, header_h - 4, canvas_w, header_h], fill=(245, 194, 46))

    font_title = load_tr_font(26, bold=True)
    font_sub = load_tr_font(14, bold=False)
    font_label = load_tr_font(15, bold=True)
    font_cat = load_tr_font(12, bold=False)
    font_idx = load_tr_font(12, bold=True)
    font_footer = load_tr_font(12, bold=False)

    draw.text((pad, 13), "TÜBİTAK MTA Atölye Alet Kataloğu", fill=(245, 247, 250), font=font_title)
    draw.text(
        (pad, 46),
        "Gerçek atölye fotoğraflarından seçilmiş 10 referans ekipman (2026-12-24 saha çekimi)",
        fill=(182, 194, 210),
        font=font_sub,
    )

    used_files: List[str] = []
    for idx, (fname, title_tr, category_tr) in enumerate(CATALOG_ITEMS):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tile_w + pad)
        y0 = header_h + pad + r * (tile_h + pad)

        # Kart arka planı ve ince çerçeve
        draw.rounded_rectangle(
            [x0, y0, x0 + tile_w, y0 + tile_h],
            radius=10,
            fill=(34, 40, 52),
            outline=(68, 79, 98),
            width=1,
        )

        src_path = photo_map.get(fname)
        if src_path is not None and src_path.exists():
            used_files.append(fname)
            bgr = read_image(src_path)
            if bgr is not None:
                from PIL import ImageFilter

                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                pil_src = Image.fromarray(rgb)
                box_w, box_h = tile_w - 12, img_h - 6

                # Arka plan: kutuyu dolduran hafif bulanık + karartılmış sürüm
                pw, ph = pil_src.size
                target_ratio = box_w / float(box_h)
                src_ratio = pw / float(ph)
                if src_ratio > target_ratio:
                    new_pw = int(ph * target_ratio)
                    left = (pw - new_pw) // 2
                    bg_img = pil_src.crop((left, 0, left + new_pw, ph))
                else:
                    new_ph = int(pw / target_ratio)
                    top = (ph - new_ph) // 2
                    bg_img = pil_src.crop((0, top, pw, top + new_ph))
                bg_img = bg_img.resize((box_w, box_h), Image.Resampling.BILINEAR).filter(
                    ImageFilter.GaussianBlur(radius=10)
                )
                bg_arr = (np.asarray(bg_img, dtype=np.float32) * 0.45).astype(np.uint8)
                card_img = Image.fromarray(bg_arr)

                # Ön plan: aletin tamamını oranlı sığdır (hiçbir uç/sap kesilmez)
                scale = min(box_w / float(pw), box_h / float(ph))
                fw = max(1, int(round(pw * scale)))
                fh = max(1, int(round(ph * scale)))
                fg_img = pil_src.resize((fw, fh), Image.Resampling.LANCZOS)
                card_img.paste(fg_img, ((box_w - fw) // 2, (box_h - fh) // 2))
                canvas.paste(card_img, (x0 + 6, y0 + 6))

        # Numara rozeti
        badge_x, badge_y = x0 + 12, y0 + 12
        draw.rounded_rectangle([badge_x, badge_y, badge_x + 28, badge_y + 22], radius=6, fill=(245, 194, 46))
        draw.text((badge_x + 7, badge_y + 3), f"{idx + 1:02d}", fill=(18, 22, 30), font=font_idx)

        # Kaynak dosya etiketi (sağ üst)
        src_badge = fname
        draw.rounded_rectangle([x0 + tile_w - 78, y0 + 12, x0 + tile_w - 12, y0 + 32], radius=5, fill=(16, 20, 28))
        draw.text((x0 + tile_w - 72, y0 + 14), src_badge, fill=(205, 214, 226), font=font_cat)

        # Türkçe başlık & kategori
        draw.text((x0 + 10, y0 + img_h + 6), title_tr, fill=(244, 246, 250), font=font_label)
        draw.text((x0 + 10, y0 + img_h + 28), category_tr, fill=(165, 180, 200), font=font_cat)

    # Alt bilgi
    draw.text(
        (pad, canvas_h - 24),
        "Atölye CV Takip  •  Ar-Ge Prototipi v0.1-demo  •  Yalnızca 2026-12-24 tarihli TÜBİTAK MTA medyaları kullanılmıştır.",
        fill=(140, 154, 174),
        font=font_footer,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    quality = jpeg_quality
    while quality >= 55:
        canvas.save(str(output_path), format="JPEG", quality=quality, optimize=True)
        size_bytes = output_path.stat().st_size
        if size_bytes < 400 * 1024:
            break
        quality -= 5

    return output_path, output_path.stat().st_size, used_files


def prepare_dataset(args: argparse.Namespace) -> int:
    target_date = dt.date.fromisoformat(args.date)
    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)
    catalog_path = Path(args.catalog_path)

    print(f"[INFO] Kaynak klasör: {source_dir} | Tarih filtresi: {target_date.isoformat()}")
    if not source_dir.is_dir():
        print("[HATA] Kaynak klasör bulunamadı. --source-dir ile ham medya klasörünü verin.", file=sys.stderr)
        return 1
    photos, videos = list_files_for_date(source_dir, target_date)
    print(f"[INFO] Tarihle eşleşen: {len(photos)} fotoğraf, {len(videos)} video")

    if not photos and not videos:
        print("[WARN] Belirtilen tarihte medya bulunamadı.", file=sys.stderr)
        return 1

    # Çıktı dizinlerini hazırla (eski çıktıları temiz tutmak için sadece images/ ve labels/ altına yazılır)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    seen_hashes: List[int] = []
    accepted_items: List[Tuple[str, np.ndarray, str, float]] = []  # (name, img, origin, sharpness)

    photo_stats = {"total": len(photos), "dropped_blur": 0, "dropped_dup": 0, "kept": 0}
    photo_map: Dict[str, Path] = {p.name: p for p in photos}

    # 1) Fotoğrafları işle
    for p in photos:
        img = read_image(p)
        if img is None:
            continue
        resized = resize_max_dim(img, max_dim=args.max_dim)
        sharp = compute_sharpness(resized)
        if sharp < args.photo_blur_thresh:
            photo_stats["dropped_blur"] += 1
            continue
        hval = compute_dhash(resized)
        if is_duplicate(hval, seen_hashes, args.dhash_dist):
            photo_stats["dropped_dup"] += 1
            continue
        seen_hashes.append(hval)
        accepted_items.append((f"img_{p.stem}.jpg", resized, p.name, sharp))
        photo_stats["kept"] += 1

    # 2) Videolardan keskin kare çıkar
    video_stats: List[Dict[str, Any]] = []
    for v in videos:
        frames, vstat = extract_video_frames(
            video_path=v,
            sample_interval_sec=args.video_interval,
            blur_thresh=args.video_blur_thresh,
            dhash_dist=args.dhash_dist,
            max_dim=args.max_dim,
            seen_hashes=seen_hashes,
            max_frames_per_video=args.max_frames_per_video,
        )
        video_stats.append(vstat)
        for fname, frame_img, sharp, _ in frames:
            accepted_items.append((fname, frame_img, v.name, sharp))
        print(
            f"[VIDEO] {v.name}: {vstat.get('duration_sec', 0):.1f}s | "
            f"sampled={vstat.get('sampled', 0)} kept={vstat.get('kept', 0)} "
            f"blur_drop={vstat.get('dropped_blur', 0)} dup_drop={vstat.get('dropped_dup', 0)}"
        )

    # 3) Deterministik 80/20 train/val bölünmesi
    rng = random.Random(args.seed)
    items_shuffled = list(accepted_items)
    rng.shuffle(items_shuffled)
    split_idx = max(1, int(round(len(items_shuffled) * args.train_ratio)))
    if len(items_shuffled) >= 2 and split_idx >= len(items_shuffled):
        split_idx = len(items_shuffled) - 1

    train_items = items_shuffled[:split_idx]
    val_items = items_shuffled[split_idx:]

    # Mevcut eski jpg'leri temizle ki manifest birebir uyuşsun
    for split_name in ("train", "val"):
        for old_file in (output_dir / "images" / split_name).glob("*.jpg"):
            old_file.unlink()

    manifest_entries: List[Dict[str, Any]] = []
    for split_name, subset in (("train", train_items), ("val", val_items)):
        for fname, img, origin, sharp in subset:
            dst = output_dir / "images" / split_name / fname
            write_image(dst, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            manifest_entries.append(
                {
                    "file": fname,
                    "split": split_name,
                    "origin": origin,
                    "size": [int(img.shape[1]), int(img.shape[0])],
                    "sharpness": round(sharp, 2),
                }
            )

    # 4) Görsel katalog üret
    cat_path, cat_size, cat_used = build_catalog_sheet(photo_map, catalog_path, jpeg_quality=82)
    print(f"[CATALOG] {cat_path} ({cat_size / 1024:.1f} KB, {len(cat_used)}/10 alet)")

    # 5) Manifest JSON yaz
    manifest = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "date_filter": target_date.isoformat(),
        "source_dir": source_dir.name,
        "params": {
            "max_dim": args.max_dim,
            "photo_blur_thresh": args.photo_blur_thresh,
            "video_blur_thresh": args.video_blur_thresh,
            "video_interval_sec": args.video_interval,
            "dhash_dist": args.dhash_dist,
            "train_ratio": args.train_ratio,
            "seed": args.seed,
        },
        "summary": {
            "total_images": len(accepted_items),
            "train_count": len(train_items),
            "val_count": len(val_items),
            "photos": photo_stats,
            "videos": video_stats,
            "catalog_path": to_project_relative(cat_path),
            "catalog_size_bytes": cat_size,
            "catalog_items_used": cat_used,
        },
        "files": manifest_entries,
    }
    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[DONE] Veri seti hazır: toplam={len(accepted_items)} "
        f"(train={len(train_items)}, val={len(val_items)}) | manifest={manifest_path}"
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TÜBİTAK MTA medya setini YOLO eğitim verisine dönüştürür.")
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR), help="Ham medya klasörü")
    parser.add_argument("--date", default=DEFAULT_DATE, help="YYYY-MM-DD strict tarih filtresi")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Ham veri seti çıktı klasörü")
    parser.add_argument("--catalog-path", default=str(DEFAULT_CATALOG_PATH), help="Görsel katalog JPG yolu")
    parser.add_argument("--max-dim", type=int, default=1280, help="Maksimum kenar uzunluğu (px)")
    parser.add_argument("--photo-blur-thresh", type=float, default=30.0, help="Fotoğraf Laplacian keskinlik eşiği")
    parser.add_argument("--video-blur-thresh", type=float, default=45.0, help="Video karesi Laplacian keskinlik eşiği")
    parser.add_argument("--video-interval", type=float, default=1.2, help="Video örnekleme aralığı (saniye)")
    parser.add_argument("--max-frames-per-video", type=int, default=45, help="Video başına maksimum kare")
    parser.add_argument("--dhash-dist", type=int, default=6, help="dHash kopya algılama Hamming eşiği")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Eğitim seti oranı")
    parser.add_argument("--seed", type=int, default=42, help="Deterministik bölünme tohumu")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(prepare_dataset(parse_args()))
