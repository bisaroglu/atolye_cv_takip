"""Zone and status overlay with crisp Turkish text rendering via Pillow."""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.handheld import MANUAL_NOTE, HandPhase, HandView
from src.models import DetectionResult, EventType, ItemState, TrackedItemStatus
from src.palette import (
    BAD,
    BG,
    BUSY,
    INK,
    MUTED,
    OK,
    STATE_STYLE,
    TEXT,
    WARN,
    format_duration,
    hex_to_rgb,
)
from src.tool_catalog import display_name

Box = Tuple[int, int, int, int]
# Labels grow at most this much. A 4000 px photo in a 700 px panel needs about 4.
MAX_TEXT_SCALE = 12.0
RGB = Tuple[int, int, int]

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


def hand_color(view: HandView) -> str:
    """Colour of one tool in the "Elimdeki alet" mode, the same on the video and beside it."""
    if view.phase == HandPhase.RESTING:
        return MUTED
    if view.phase != HandPhase.LOGGED:
        return BUSY
    if view.event is None:
        return MUTED
    return OK if view.event.event_type == EventType.RETURNED else WARN


class FrameVisualizer:
    """Renders tool zones, labels and an optional status bar onto BGR video frames."""

    def __init__(self, show_scores: bool = True, show_hud: bool = True, text_scale: float = 1.0) -> None:
        self.show_scores = show_scores
        self.show_hud = show_hud
        # >1 enlarges labels when the frame will be shown scaled down (desktop panel)
        self.text_scale = text_scale

    def fit_text(self, frame_size: Tuple[int, int], view_size: Tuple[int, int], ui_scale: float = 1.0) -> None:
        """Choose text_scale so that labels keep their normal size when a (width, height) frame is
        shown scaled to fit the view. Call it before rendering."""
        shown = min(view_size[0] / frame_size[0], view_size[1] / frame_size[1])
        self.text_scale = ui_scale / max(1e-6, shown * self._base_scale(frame_size[0]))

    @staticmethod
    def _base_scale(width: int) -> float:
        return max(0.75, min(1.4, width / 1280.0))

    def _text_size(self, width: int) -> float:
        return self._base_scale(width) * max(0.6, min(MAX_TEXT_SCALE, self.text_scale))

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
        idle: bool = False,
    ) -> np.ndarray:
        """Annotate a BGR frame. With idle=True zones are drawn neutral (nothing measured yet)."""
        if frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr

        h, w = frame_bgr.shape[:2]
        scale, ts = self._base_scale(w), self._text_size(w)
        hud_h = int(round(46 * scale)) if self.show_hud else 0

        base_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        for item_id, st in statuses.items():
            state_hex, state_label = STATE_STYLE.get(st.state, (MUTED, str(st.state.value)))
            color = hex_to_rgb(MUTED if idle else state_hex)
            box = self._clip_box(st.bbox, w, h, hud_h)
            calm = idle or st.state == ItemState.PRESENT
            self._draw_zone(draw, box, color, ts, fill_alpha=0 if calm else 48, emphasis=not calm)

            pending = not idle and st.state in (ItemState.SUSPECT_MISSING, ItemState.SUSPECT_RETURNED)
            if pending:
                self._draw_progress(draw, box, color, ts, st.pending_progress)

            detail = ""
            if not idle:
                if st.state == ItemState.MISSING:
                    detail = state_label
                    if st.missing_since and now:
                        try:
                            detail += f" {format_duration((now - st.missing_since).total_seconds())}"
                        except TypeError:
                            pass
                elif st.state != ItemState.PRESENT:
                    detail = state_label
                elif self.show_scores:
                    score = detections[item_id].present_score if detections and item_id in detections else st.confidence
                    detail = f"%{int(round(max(0.0, min(1.0, float(score))) * 100))}"
            self._draw_tag(draw, box, st.name, detail, color, ts, w, h, hud_h, strong=not calm)

        found = [(self._clip_box(d["bbox"], w, h, hud_h), d) for d in raw_detections or [] if len(d.get("bbox") or ()) == 4]
        color = hex_to_rgb(BUSY)
        for box, _ in found:
            self._draw_zone(draw, box, color, ts, fill_alpha=0, emphasis=True)
        for box, det in found:  # after all outlines, so that no box covers the name of another one
            name = str(det.get("display_name") or det.get("class_name") or "Nesne")
            conf = int(round(max(0.0, min(1.0, float(det.get("conf", 0.0)))) * 100))
            self._draw_tag(draw, box, name, f"%{conf}", color, ts, w, h, hud_h, below=True)

        if self.show_hud:
            self._draw_hud(draw, w, hud_h, scale, statuses, fps, source_label, aligned, align_method)

        composited = Image.alpha_composite(base_img, overlay).convert("RGB")
        return cv2.cvtColor(np.asarray(composited), cv2.COLOR_RGB2BGR)

    def render_hand(self, frame_bgr: np.ndarray, views: Sequence[HandView], mirror: bool = False) -> np.ndarray:
        """Outline and name every tool in view. mirror=True flips the picture, not the text."""
        h, w = frame_bgr.shape[:2]
        frame = cv2.flip(frame_bgr, 1) if mirror else frame_bgr
        placed = []
        for view in sorted(views, key=lambda v: v.phase != HandPhase.RESTING):  # calm ones go below
            if view.bbox is not None:
                x, y, bw, bh = view.bbox
                placed.append((view, self._clip_box((w - x - bw if mirror else x, y, bw, bh), w, h, 0)))
        if not placed:
            return frame
        ts = self._text_size(w)
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for view, box in placed:
            calm = view.phase == HandPhase.RESTING
            self._draw_zone(draw, box, hex_to_rgb(hand_color(view)), ts, fill_alpha=0, emphasis=not calm)
        taken: List[Box] = []
        for view, box in reversed(placed):  # after all outlines; the tools in the hand choose their place first
            name, score = display_name(view.class_id or ""), f"%{round(view.confidence * 100)}"
            if view.phase == HandPhase.UNSURE:
                name, score = "Emin değilim", ""
            elif view.phase == HandPhase.RESTING or view.event is not None and view.event.notes.startswith(MANUAL_NOTE):
                score = ""
            self._draw_tag(
                draw, box, name, score, hex_to_rgb(hand_color(view)), ts, w, h, 0,
                strong=view.phase == HandPhase.LOGGED, taken=taken,
            )
        base = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
        return cv2.cvtColor(np.asarray(Image.alpha_composite(base, overlay).convert("RGB")), cv2.COLOR_RGB2BGR)

    @staticmethod
    def _clip_box(bbox: Sequence[float], w: int, h: int, top: int) -> Box:
        x, y, bw, bh = (int(v) for v in bbox)
        x1 = max(2, min(w - 7, x))
        y1 = max(top + 2, min(h - 7, y))
        return x1, y1, max(x1 + 4, min(w - 2, x + bw)), max(y1 + 4, min(h - 2, y + bh))

    @staticmethod
    def _draw_zone(
        draw: ImageDraw.ImageDraw, box: Box, color: RGB, ts: float, fill_alpha: int, emphasis: bool
    ) -> None:
        # Dark outer hairline keeps the outline readable on both the bright bench and the dark board
        x1, y1, x2, y2 = box
        radius = max(4, int(round(8 * ts)))
        width = max(2, int(round((2.4 if emphasis else 1.6) * ts)))
        draw.rounded_rectangle([x1 - 1, y1 - 1, x2 + 1, y2 + 1], radius=radius + 1, outline=(0, 0, 0, 110), width=width + 2)
        draw.rounded_rectangle(box, radius=radius, fill=(*color, fill_alpha) if fill_alpha else None, outline=(*color, 255), width=width)

    @staticmethod
    def _draw_progress(draw: ImageDraw.ImageDraw, box: Box, color: RGB, ts: float, progress: float) -> None:
        x1, y1, x2, y2 = box
        pad, bar_h = int(round(10 * ts)), max(5, int(round(6 * ts)))
        bx1, bx2, by2 = x1 + pad, x2 - pad, y2 - pad
        if bx2 <= bx1 + 12 or by2 - bar_h <= y1 + 8:
            return
        draw.rounded_rectangle([bx1, by2 - bar_h, bx2, by2], radius=bar_h // 2, fill=(*hex_to_rgb(BG), 210))
        prog = max(0.0, min(1.0, float(progress)))
        if prog > 0.01:
            fill_w = max(bar_h, int(round((bx2 - bx1) * prog)))
            draw.rounded_rectangle([bx1, by2 - bar_h, min(bx2, bx1 + fill_w), by2], radius=bar_h // 2, fill=(*color, 255))

    @staticmethod
    def _draw_tag(
        draw: ImageDraw.ImageDraw,
        box: Box,
        name: str,
        detail: str,
        color: RGB,
        ts: float,
        w: int,
        h: int,
        top: int,
        strong: bool = False,
        below: bool = False,
        taken: Optional[List[Box]] = None,
    ) -> None:
        """Label next to a zone. strong=True fills the tag with the state colour.

        With `taken`, the places of earlier labels, it moves to a free place and adds that to the list.
        """
        x1, y1, _, y2 = box
        size = max(11, int(round(13 * ts)))
        f_name, f_detail = load_turkish_font(size, bold=True), load_turkish_font(size, bold=False)
        pad, gap = int(round(8 * ts)), int(round(7 * ts)) if detail else 0
        name_w = int(draw.textlength(name, font=f_name))
        tag_w = pad * 2 + name_w + gap + int(draw.textlength(detail, font=f_detail))
        tag_h = int(round(size * 1.75))

        tx = max(4, min(x1, w - 4 - tag_w))
        ty = y2 + 5 if below else y1 - tag_h - 5
        if below and ty + tag_h > h - 2 or not below and ty < top + 4:
            ty = y1 + 5
        if taken is not None:
            places = [y for y in (ty, y2 + 5, y1 + 5, y2 - tag_h - 5) if top + 4 <= y <= h - 2 - tag_h] or [ty]
            ty = next((y for y in places if not any(
                tx < b[2] and b[0] < tx + tag_w and y < b[3] and b[1] < y + tag_h for b in taken
            )), ty)
            taken.append((tx, ty, tx + tag_w, ty + tag_h))
        ink = hex_to_rgb(INK)
        bg, fg, sub = ((*color, 255), ink, ink) if strong else ((*hex_to_rgb(BG), 225), hex_to_rgb(TEXT), hex_to_rgb(MUTED))
        draw.rounded_rectangle([tx, ty, tx + tag_w, ty + tag_h], radius=max(4, int(round(5 * ts))), fill=bg)
        mid = ty + tag_h / 2
        draw.text((tx + pad, mid), name, font=f_name, fill=(*fg, 255), anchor="lm")
        if detail:
            draw.text((tx + pad + name_w + gap, mid), detail, font=f_detail, fill=(*sub, 255), anchor="lm")

    @staticmethod
    def _draw_hud(
        draw: ImageDraw.ImageDraw,
        w: int,
        hud_h: int,
        scale: float,
        statuses: Dict[str, TrackedItemStatus],
        fps: float,
        source_label: str,
        aligned: bool,
        align_method: str,
    ) -> None:
        present = sum(1 for s in statuses.values() if s.state == ItemState.PRESENT)
        missing = sum(1 for s in statuses.values() if s.state == ItemState.MISSING)
        transit = len(statuses) - present - missing

        size = max(11, int(round(14 * scale)))
        bold, regular = load_turkish_font(size, bold=True), load_turkish_font(size, bold=False)
        text, muted = (*hex_to_rgb(TEXT), 255), (*hex_to_rgb(MUTED), 255)
        mid, pad, gap = hud_h / 2, int(round(16 * scale)), int(round(20 * scale))
        draw.rectangle([0, 0, w, hud_h], fill=(*hex_to_rgb(BG), 235))

        method = (align_method or "").strip().lower()
        align_txt = "Hizalama yok"
        if aligned:
            align_txt = "ArUco hizalı" if "aruco" in method else "ORB hizalı" if "orb" in method else "Hizalı"

        rx = w - pad
        for txt, fill, fnt in (
            (f"{missing} eksik", (*hex_to_rgb(BAD), 255) if missing else muted, bold),
            (f"{transit} geçişte", (*hex_to_rgb(WARN), 255) if transit else muted, bold),
            (f"{present} yerinde", (*hex_to_rgb(OK), 255) if present else muted, bold),
            (align_txt, muted, regular),
            (f"{fps:.1f} FPS", muted, regular),
        ):
            draw.text((rx, mid), txt, font=fnt, fill=fill, anchor="rm")
            rx -= int(draw.textlength(txt, font=fnt)) + gap

        title = "Atölye CV Takip"
        draw.text((pad, mid), title, font=bold, fill=text, anchor="lm")
        sx = pad + int(draw.textlength(title, font=bold)) + int(round(14 * scale))
        short = source_label if len(source_label) <= 34 else "..." + source_label[-31:]
        if short and sx + draw.textlength(short, font=regular) < rx:
            draw.text((sx, mid), short, font=regular, fill=muted, anchor="lm")
