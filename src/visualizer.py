"""Dark-industrial HUD visualizer with crisp Turkish font rendering via Pillow."""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.models import DetectionResult, ItemState, TrackedItemStatus

# Dark-industrial palette (RGB)
COLOR_BG_DARK = (15, 23, 42)          # #0F172A
COLOR_SURFACE = (30, 41, 59)          # #1E293B
COLOR_BORDER = (51, 65, 85)           # #334155
COLOR_TEXT = (248, 250, 252)          # #F8FAFC
COLOR_MUTED = (148, 163, 184)         # #94A3B8

COLOR_PRESENT = (16, 185, 129)        # #10B981 Emerald
COLOR_SUSPECT = (245, 158, 11)        # #F59E0B Amber
COLOR_MISSING = (239, 68, 68)         # #EF4444 Crimson
COLOR_OCCLUDED = (56, 189, 248)       # #38BDF8 Sky Blue

STATE_META: Dict[ItemState, Tuple[Tuple[int, int, int], str]] = {
    ItemState.PRESENT: (COLOR_PRESENT, "YERİNDE"),
    ItemState.SUSPECT_MISSING: (COLOR_SUSPECT, "ŞÜPHELİ"),
    ItemState.SUSPECT_RETURNED: (COLOR_SUSPECT, "DÖNÜŞTE"),
    ItemState.MISSING: (COLOR_MISSING, "EKSİK"),
    ItemState.OCCLUDED: (COLOR_OCCLUDED, "EL/ENGEL"),
}

_FONT_CANDIDATES_REGULAR = (
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)

_FONT_CANDIDATES_BOLD = (
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


@lru_cache(maxsize=32)
def load_turkish_font(size: int = 16, bold: bool = False) -> ImageFont.ImageFont:
    """Load a TrueType font with full Turkish glyph support, falling back safely."""
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REGULAR
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _text_size(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont
) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def _draw_corner_brackets(
    draw: ImageDraw.ImageDraw,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int, int],
    length: int = 18,
    width: int = 3,
) -> None:
    """Draw industrial corner brackets around a bounding box."""
    arm = max(6, min(length, (x2 - x1) // 3, (y2 - y1) // 3))
    # Top-left
    draw.line([(x1, y1), (x1 + arm, y1)], fill=color, width=width)
    draw.line([(x1, y1), (x1, y1 + arm)], fill=color, width=width)
    # Top-right
    draw.line([(x2 - arm, y1), (x2, y1)], fill=color, width=width)
    draw.line([(x2, y1), (x2, y1 + arm)], fill=color, width=width)
    # Bottom-left
    draw.line([(x1, y2), (x1 + arm, y2)], fill=color, width=width)
    draw.line([(x1, y2 - arm), (x1, y2)], fill=color, width=width)
    # Bottom-right
    draw.line([(x2 - arm, y2), (x2, y2)], fill=color, width=width)
    draw.line([(x2, y2 - arm), (x2, y2)], fill=color, width=width)


def _format_duration_compact(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec} sn"
    minutes, rem = divmod(sec, 60)
    if minutes < 60:
        return f"{minutes} dk {rem:02d} sn"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} sa {minutes:02d} dk"


class FrameVisualizer:
    """Renders crisp dark-industrial Turkish overlays onto BGR video frames."""

    def __init__(self, show_scores: bool = True, show_hud: bool = True) -> None:
        self.show_scores = show_scores
        self.show_hud = show_hud

    def render(
        self,
        frame_bgr: np.ndarray,
        statuses: Dict[str, TrackedItemStatus],
        detections: Optional[Dict[str, DetectionResult]] = None,
        fps: float = 0.0,
        source_label: str = "",
        aligned: bool = False,
        align_method: str = "",
        now: Optional[datetime] = None,
        raw_detections: Optional[List[Dict[str, Any]]] = None,
    ) -> np.ndarray:
        """Annotate a BGR frame with HUD bar, zone boxes, badges, and debounce bars."""
        if frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr

        h, w = frame_bgr.shape[:2]
        scale = max(0.75, min(1.4, w / 1280.0))

        hud_h = int(round(48 * scale)) if self.show_hud else 0
        font_title = load_turkish_font(max(13, int(round(17 * scale))), bold=True)
        font_hud = load_turkish_font(max(11, int(round(13 * scale))), bold=True)
        font_hud_reg = load_turkish_font(max(11, int(round(13 * scale))), bold=False)
        font_label = load_turkish_font(max(11, int(round(13 * scale))), bold=True)
        font_badge = load_turkish_font(max(10, int(round(12 * scale))), bold=True)

        # Convert BGR -> RGBA for crisp anti-aliased compositing
        base_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        base_img = Image.fromarray(base_rgb).convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # Count states
        present_cnt = 0
        missing_cnt = 0
        transit_cnt = 0
        for st in statuses.values():
            if st.state == ItemState.PRESENT:
                present_cnt += 1
            elif st.state == ItemState.MISSING:
                missing_cnt += 1
            else:
                transit_cnt += 1

        # Draw zone overlays first (under top HUD bar)
        for item_id, st in statuses.items():
            x, y, bw, bh = [int(v) for v in st.bbox]
            x1 = max(2, min(w - 3, x))
            y1 = max(hud_h + 2, min(h - 3, y))
            x2 = max(x1 + 4, min(w - 2, x + bw))
            y2 = max(y1 + 4, min(h - 2, y + bh))

            color_rgb, state_label = STATE_META.get(
                st.state, (COLOR_MUTED, str(st.state.value))
            )

            # Tinted fill strength by state
            if st.state == ItemState.MISSING:
                fill_alpha = 52
                border_alpha = 185
            elif st.state in (ItemState.SUSPECT_MISSING, ItemState.SUSPECT_RETURNED):
                fill_alpha = 34
                border_alpha = 175
            elif st.state == ItemState.OCCLUDED:
                fill_alpha = 36
                border_alpha = 180
            else:
                fill_alpha = 16
                border_alpha = 120

            radius = max(4, int(round(7 * scale)))
            draw.rounded_rectangle(
                [x1, y1, x2, y2],
                radius=radius,
                fill=(*color_rgb, fill_alpha),
                outline=(*color_rgb, border_alpha),
                width=max(1, int(round(1.5 * scale))),
            )

            _draw_corner_brackets(
                draw,
                x1,
                y1,
                x2,
                y2,
                color=(*color_rgb, 245),
                length=int(round(18 * scale)),
                width=max(2, int(round(3 * scale))),
            )

            # Debounce progress bar for transition states
            if st.state in (ItemState.SUSPECT_MISSING, ItemState.SUSPECT_RETURNED):
                prog = float(max(0.0, min(1.0, st.pending_progress)))
                bar_h = max(6, int(round(8 * scale)))
                pad = max(6, int(round(8 * scale)))
                bx1 = x1 + pad
                bx2 = x2 - pad
                by2 = y2 - pad
                by1 = by2 - bar_h
                if bx2 > bx1 + 12 and by1 > y1 + 8:
                    draw.rounded_rectangle(
                        [bx1, by1, bx2, by2],
                        radius=bar_h // 2,
                        fill=(*COLOR_BG_DARK, 215),
                        outline=(*COLOR_BORDER, 200),
                        width=1,
                    )
                    fill_w = max(bar_h, int(round((bx2 - bx1) * prog)))
                    if prog > 0.01:
                        draw.rounded_rectangle(
                            [bx1, by1, min(bx2, bx1 + fill_w), by2],
                            radius=bar_h // 2,
                            fill=(*COLOR_SUSPECT, 245),
                        )

            # Resolve confidence score
            score = st.confidence
            if detections and item_id in detections:
                score = detections[item_id].present_score
            pct = int(round(max(0.0, min(1.0, float(score))) * 100))

            # Build crisp Turkish tag: [Item Name] [Score %] [State Badge]
            name_txt = st.name
            score_txt = f"{pct}%" if self.show_scores else ""
            if st.state == ItemState.MISSING and st.missing_since and now:
                try:
                    elapsed = (now - st.missing_since).total_seconds()
                    badge_txt = f"{state_label} · {_format_duration_compact(elapsed)}"
                except TypeError:
                    badge_txt = state_label
            elif st.state in (ItemState.SUSPECT_MISSING, ItemState.SUSPECT_RETURNED):
                prog_pct = int(round(max(0.0, min(1.0, st.pending_progress)) * 100))
                badge_txt = f"{state_label} {prog_pct}%"
            else:
                badge_txt = state_label

            nw, nh = _text_size(draw, name_txt, font_label)
            sw, _ = _text_size(draw, score_txt, font_badge) if score_txt else (0, 0)
            bw_txt, bh_txt = _text_size(draw, badge_txt, font_badge)

            pad_x = int(round(8 * scale))
            gap = int(round(7 * scale))
            badge_pad_x = int(round(7 * scale))
            tag_h = max(nh, bh_txt) + int(round(10 * scale))
            tag_w = (
                pad_x
                + nw
                + (gap + sw if score_txt else 0)
                + gap
                + bw_txt
                + badge_pad_x * 2
                + int(round(4 * scale))
            )

            # Position tag above bbox if room, else inside top edge of bbox
            tx1 = x1
            ty1 = y1 - tag_h - 4
            if ty1 < hud_h + 4:
                ty1 = y1 + 4
            if tx1 + tag_w > w - 4:
                tx1 = max(4, w - 4 - tag_w)
            tx2 = min(w - 4, tx1 + tag_w)
            ty2 = min(h - 4, ty1 + tag_h)

            draw.rounded_rectangle(
                [tx1, ty1, tx2, ty2],
                radius=max(4, int(round(5 * scale))),
                fill=(*COLOR_BG_DARK, 228),
                outline=(*color_rgb, 210),
                width=1,
            )

            # Item name
            text_y_name = ty1 + (tag_h - nh) // 2 - 1
            draw.text(
                (tx1 + pad_x, text_y_name),
                name_txt,
                font=font_label,
                fill=(*COLOR_TEXT, 255),
            )

            cursor_x = tx1 + pad_x + nw
            if score_txt:
                cursor_x += gap
                text_y_score = ty1 + (tag_h - bh_txt) // 2 - 1
                draw.text(
                    (cursor_x, text_y_score),
                    score_txt,
                    font=font_badge,
                    fill=(*COLOR_MUTED, 255),
                )
                cursor_x += sw

            # Colored state pill inside the tag
            px1 = cursor_x + gap
            py1 = ty1 + 3
            px2 = tx2 - 3
            py2 = ty2 - 3
            if px2 > px1 + 10:
                draw.rounded_rectangle(
                    [px1, py1, px2, py2],
                    radius=max(3, int(round(4 * scale))),
                    fill=(*color_rgb, 235),
                )
                # High-contrast dark text on bright amber/emerald/sky, white on crimson
                pill_text_color = (
                    (255, 255, 255, 255)
                    if st.state == ItemState.MISSING
                    else (15, 23, 42, 255)
                )
                pill_tx = px1 + max(2, ((px2 - px1) - bw_txt) // 2)
                pill_ty = py1 + max(0, ((py2 - py1) - bh_txt) // 2 - 1)
                draw.text(
                    (pill_tx, pill_ty),
                    badge_txt,
                    font=font_badge,
                    fill=pill_text_color,
                )

            # Subtle central warning marker when MISSING
            if st.state == ItemState.MISSING and (x2 - x1) >= 70 and (y2 - y1) >= 60:
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                r = max(14, int(round(18 * scale)))
                draw.ellipse(
                    [cx - r, cy - r, cx + r, cy + r],
                    fill=(*COLOR_MISSING, 185),
                    outline=(*COLOR_TEXT, 220),
                    width=2,
                )
                cross = max(5, int(round(7 * scale)))
                draw.line(
                    [(cx - cross, cy - cross), (cx + cross, cy + cross)],
                    fill=(255, 255, 255, 245),
                    width=max(2, int(round(3 * scale))),
                )
                draw.line(
                    [(cx + cross, cy - cross), (cx - cross, cy + cross)],
                    fill=(255, 255, 255, 245),
                    width=max(2, int(round(3 * scale))),
                )

        # Draw live YOLO free-placement raw bounding boxes anywhere in the frame
        if raw_detections:
            live_color = (56, 189, 248)  # Sky Cyan for live free-placement detections
            for det_info in raw_detections:
                bbox = det_info.get("bbox")
                if not bbox or len(bbox) != 4:
                    continue
                rx_b, ry_b, rw_b, rh_b = (int(v) for v in bbox)
                x1 = max(2, min(w - 3, rx_b))
                y1 = max(hud_h + 2, min(h - 3, ry_b))
                x2 = max(x1 + 4, min(w - 2, rx_b + rw_b))
                y2 = max(y1 + 4, min(h - 2, ry_b + rh_b))

                disp_name = str(det_info.get("display_name") or det_info.get("class_name") or "Nesne")
                conf_pct = int(round(max(0.0, min(1.0, float(det_info.get("conf", 0.0)))) * 100))
                live_tag = f"{disp_name} {conf_pct}%"

                draw.rounded_rectangle(
                    [x1, y1, x2, y2],
                    radius=max(4, int(round(6 * scale))),
                    fill=(*live_color, 20),
                    outline=(*live_color, 225),
                    width=max(2, int(round(2.0 * scale))),
                )
                _draw_corner_brackets(
                    draw,
                    x1,
                    y1,
                    x2,
                    y2,
                    color=(*COLOR_PRESENT, 245),
                    length=int(round(16 * scale)),
                    width=max(2, int(round(3 * scale))),
                )

                ltw, lth = _text_size(draw, live_tag, font_label)
                lpad_x = int(round(8 * scale))
                ltag_h = lth + int(round(8 * scale))
                ltag_w = ltw + lpad_x * 2
                ltx1 = x1
                lty1 = y2 + 4 if (y2 + 4 + ltag_h < h - 2) else max(hud_h + 4, y1 - ltag_h - 4)
                if ltx1 + ltag_w > w - 4:
                    ltx1 = max(4, w - 4 - ltag_w)
                draw.rounded_rectangle(
                    [ltx1, lty1, min(w - 4, ltx1 + ltag_w), min(h - 2, lty1 + ltag_h)],
                    radius=max(4, int(round(5 * scale))),
                    fill=(12, 74, 110, 232),
                    outline=(*live_color, 235),
                    width=1,
                )
                draw.text(
                    (ltx1 + lpad_x, lty1 + (ltag_h - lth) // 2 - 1),
                    live_tag,
                    font=font_label,
                    fill=(*COLOR_TEXT, 255),
                )

        # Draw top translucent HUD bar
        if self.show_hud:
            draw.rectangle([0, 0, w, hud_h], fill=(*COLOR_BG_DARK, 224))
            draw.line([(0, hud_h - 1), (w, hud_h - 1)], fill=(*COLOR_BORDER, 255), width=1)

            # Left: accent dot + title + source
            lx = int(round(14 * scale))
            dot_r = max(4, int(round(5 * scale)))
            dot_cy = hud_h // 2
            dot_color = COLOR_MISSING if missing_cnt > 0 else COLOR_PRESENT
            draw.ellipse(
                [lx, dot_cy - dot_r, lx + dot_r * 2, dot_cy + dot_r],
                fill=(*dot_color, 255),
            )
            lx += dot_r * 2 + int(round(10 * scale))

            title = "ATÖLYE CV TAKİP"
            tw, th = _text_size(draw, title, font_title)
            draw.text(
                (lx, (hud_h - th) // 2 - 1),
                title,
                font=font_title,
                fill=(*COLOR_TEXT, 255),
            )
            lx += tw + int(round(14 * scale))

            if source_label:
                draw.line(
                    [(lx, int(hud_h * 0.24)), (lx, int(hud_h * 0.76))],
                    fill=(*COLOR_BORDER, 255),
                    width=1,
                )
                lx += int(round(12 * scale))
                short_src = source_label if len(source_label) <= 34 else ("..." + source_label[-31:])
                _, sh = _text_size(draw, short_src, font_hud_reg)
                draw.text(
                    (lx, (hud_h - sh) // 2 - 1),
                    short_src,
                    font=font_hud_reg,
                    fill=(*COLOR_MUTED, 255),
                )

            # Right-aligned pills: Counts, Alignment badge, FPS
            rx = w - int(round(12 * scale))
            pill_gap = int(round(8 * scale))
            pill_h = int(round(28 * scale))
            pill_y1 = (hud_h - pill_h) // 2
            pill_y2 = pill_y1 + pill_h

            def _draw_right_pill(
                text: str,
                bg_rgb: Tuple[int, int, int],
                fg_rgb: Tuple[int, int, int],
                border_rgb: Tuple[int, int, int],
            ) -> None:
                nonlocal rx
                pw, ph = _text_size(draw, text, font_hud)
                box_w = pw + int(round(18 * scale))
                px1 = rx - box_w
                if px1 < lx + 40:
                    return
                draw.rounded_rectangle(
                    [px1, pill_y1, rx, pill_y2],
                    radius=max(4, int(round(6 * scale))),
                    fill=(*bg_rgb, 235),
                    outline=(*border_rgb, 220),
                    width=1,
                )
                draw.text(
                    (px1 + (box_w - pw) // 2, pill_y1 + (pill_h - ph) // 2 - 1),
                    text,
                    font=font_hud,
                    fill=(*fg_rgb, 255),
                )
                rx = px1 - pill_gap

            _draw_right_pill(
                f"Eksik: {missing_cnt}",
                (69, 10, 10) if missing_cnt > 0 else COLOR_SURFACE,
                (252, 165, 165) if missing_cnt > 0 else COLOR_MUTED,
                COLOR_MISSING if missing_cnt > 0 else COLOR_BORDER,
            )
            _draw_right_pill(
                f"Geçişte: {transit_cnt}",
                (69, 26, 3) if transit_cnt > 0 else COLOR_SURFACE,
                (252, 211, 77) if transit_cnt > 0 else COLOR_MUTED,
                COLOR_SUSPECT if transit_cnt > 0 else COLOR_BORDER,
            )
            _draw_right_pill(
                f"Yerinde: {present_cnt}",
                (6, 78, 59),
                (167, 243, 208),
                COLOR_PRESENT,
            )

            # Alignment pill
            method_norm = (align_method or "").strip().lower()
            if aligned:
                if "aruco" in method_norm:
                    align_txt = "ArUco HİZALI"
                elif "orb" in method_norm:
                    align_txt = "ORB HİZALI"
                else:
                    align_txt = f"HİZALI ({align_method})"
                _draw_right_pill(align_txt, (12, 74, 110), (186, 230, 253), COLOR_OCCLUDED)
            else:
                align_txt = "HAM GÖRÜNTÜ"
                _draw_right_pill(align_txt, COLOR_SURFACE, COLOR_MUTED, COLOR_BORDER)

            # FPS pill
            _draw_right_pill(
                f"{fps:4.1f} FPS",
                COLOR_SURFACE,
                COLOR_TEXT,
                COLOR_BORDER,
            )

        composited = Image.alpha_composite(base_img, overlay).convert("RGB")
        return cv2.cvtColor(np.asarray(composited), cv2.COLOR_RGB2BGR)
