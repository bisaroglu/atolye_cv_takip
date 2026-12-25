"""Fonts, icons and customtkinter widget helpers for the desktop UI."""

from __future__ import annotations

from tkinter import font as tkfont
from tkinter import ttk
from typing import Any, Callable, Optional, Tuple

import customtkinter as ctk
from PIL import Image, ImageDraw

from src.palette import BAD_BG, BG, HOVER, INK, LINE, MUTED, PANEL, RAISED, TEXT

_family: Optional[str] = None


def setup() -> None:
    ctk.set_appearance_mode("dark")


def font(size: int = 13, bold: bool = False) -> ctk.CTkFont:
    """UI font: Segoe UI on Windows, closest installed match elsewhere."""
    global _family
    if _family is None:
        installed = set(tkfont.families())
        _family = next(
            (f for f in ("Segoe UI", "SF Pro Text", "Inter", "Noto Sans", "DejaVu Sans") if f in installed),
            "TkDefaultFont",
        )
    return ctk.CTkFont(family=_family, size=size, weight="bold" if bold else "normal")


# --- Icons -----------------------------------------------------------------
# Drawn on a 24x24 grid so the app ships no icon font or image files.

_Pen = Callable[..., None]


def _icon_strokes(name: str, line: _Pen, box: _Pen, dot: _Pen, poly: _Pen) -> None:
    if name == "film":
        box(3, 5, 21, 19, 2)
        poly((10, 9), (15, 12), (10, 15))
    elif name == "webcam":
        dot(12, 10, 7, False)
        dot(12, 10, 2.5, True)
        line((7, 21), (17, 21))
        line((12, 17), (12, 21))
    elif name == "phone":
        box(7, 2.5, 17, 21.5, 2.5)
        line((11, 18), (13, 18))
    elif name == "target":
        line((3, 8), (3, 3), (8, 3))
        line((16, 3), (21, 3), (21, 8))
        line((21, 16), (21, 21), (16, 21))
        line((8, 21), (3, 21), (3, 16))
        dot(12, 12, 3, False)
    elif name == "zones":
        box(3, 3, 10.5, 13, 1.5)
        box(14, 3, 21, 9, 1.5)
        box(3, 16.5, 10.5, 21, 1.5)
        box(14, 12.5, 21, 21, 1.5)
    elif name == "report":
        box(5, 3, 19, 21, 2)
        line((9, 9), (15, 9))
        line((9, 13), (15, 13))
        line((9, 17), (12, 17))
    elif name == "sliders":
        for y, knob in ((6, 15), (12, 8), (18, 13)):
            line((4, y), (20, y))
            dot(knob, y, 2.4, True)
    elif name == "folder":
        line((3, 19), (3, 5), (9, 5), (11.5, 8), (21, 8), (21, 19), (3, 19))
    elif name == "check":
        line((4, 12.5), (9.5, 18), (20, 6.5))
    elif name == "play":
        poly((7, 4.5), (19, 12), (7, 19.5))
    elif name == "stop":
        poly((6, 6), (18, 6), (18, 18), (6, 18))
    elif name == "photo":
        box(3, 5, 21, 19, 2)
        dot(8.5, 10, 1.5, True)
        line((5, 17), (11, 12), (14, 15), (17, 12.5), (20, 15.5))
    elif name == "plus":
        line((12, 5), (12, 19))
        line((5, 12), (19, 12))
    elif name == "refresh":
        line((20, 12), (18.2, 17), (13.5, 20), (8, 19), (4.6, 15), (4.2, 10), (7, 5.6), (12, 4), (17, 5.8), (19, 8))
        line((19.5, 3.5), (19.2, 8.4), (14.4, 8.2))
    elif name == "hand":
        line((7, 12), (7, 6.5))
        line((10.3, 11), (10.3, 4.2))
        line((13.7, 11), (13.7, 4.8))
        line((17, 12), (17, 7))
        line((7, 12), (4.2, 10.4), (3.6, 11.6), (8.2, 19), (11, 21), (14.5, 21), (17, 18), (17, 12))
    elif name == "marker":  # ArUco-style mark, same family as the board corner markers
        poly((2, 2), (22, 2), (22, 22), (2, 22))


def icon(name: str, color: str = TEXT, size: int = 18) -> ctk.CTkImage:
    k = 6
    img = Image.new("RGBA", (24 * k, 24 * k), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    w = int(1.8 * k)

    def line(*pts: Tuple[float, float]) -> None:
        d.line([(x * k, y * k) for x, y in pts], fill=color, width=w, joint="curve")
        for x, y in (pts[0], pts[-1]):
            d.ellipse([x * k - w / 2, y * k - w / 2, x * k + w / 2, y * k + w / 2], fill=color)

    def box(x0: float, y0: float, x1: float, y1: float, r: float) -> None:
        d.rounded_rectangle([x0 * k, y0 * k, x1 * k, y1 * k], radius=r * k, outline=color, width=w)

    def dot(cx: float, cy: float, r: float, fill: bool) -> None:
        bb = [(cx - r) * k, (cy - r) * k, (cx + r) * k, (cy + r) * k]
        d.ellipse(bb, fill=color if fill else None, outline=color, width=w)

    def poly(*pts: Tuple[float, float]) -> None:
        d.polygon([(x * k, y * k) for x, y in pts], fill=color)

    _icon_strokes(name, line, box, dot, poly)
    if name == "marker":
        for cx, cy in ((1, 0), (0, 1), (2, 1), (3, 2), (1, 3), (2, 3)):
            x, y = 5 + cx * 3.5, 5 + cy * 3.5
            d.rectangle([x * k, y * k, (x + 3.5) * k, (y + 3.5) * k], fill=PANEL)
    return ctk.CTkImage(light_image=img, dark_image=img, size=(size, size))


# --- Widget helpers ----------------------------------------------------------


def button(parent: Any, text: str, command: Callable[[], Any], kind: str = "secondary", **kw: Any) -> ctk.CTkButton:
    """kind: 'primary' (one per view), 'secondary', 'ghost' (sidebar), 'danger'."""
    fg, hover, text_color = {
        "primary": (TEXT, "#D5D9DC", INK),
        "secondary": (RAISED, HOVER, TEXT),
        "ghost": ("transparent", RAISED, TEXT),
        "danger": (BAD_BG, "#4C262A", "#FFB3B5"),
    }[kind]
    icon_name = kw.pop("icon", None)
    if icon_name:
        kw["image"] = icon(icon_name, text_color)
    kw.setdefault("height", 36)
    kw.setdefault("font", font(13, bold=kind == "primary"))
    return ctk.CTkButton(
        parent,
        text=text,
        command=command,
        fg_color=fg,
        hover_color=hover,
        text_color=text_color,
        corner_radius=8,
        **kw,
    )


def label(parent: Any, text: str = "", size: int = 13, bold: bool = False, color: str = TEXT, **kw: Any) -> ctk.CTkLabel:
    kw.setdefault("anchor", "w")
    kw.setdefault("height", int(size * 1.6))
    return ctk.CTkLabel(parent, text=text, font=font(size, bold), text_color=color, **kw)


def panel(parent: Any, **kw: Any) -> ctk.CTkFrame:
    kw.setdefault("fg_color", PANEL)
    kw.setdefault("corner_radius", 12)
    return ctk.CTkFrame(parent, **kw)


def entry(parent: Any, **kw: Any) -> ctk.CTkEntry:
    kw.setdefault("height", 36)
    return ctk.CTkEntry(
        parent, font=font(13), fg_color=BG, border_color=LINE, border_width=1, text_color=TEXT, corner_radius=8, **kw
    )


def window_scale(widget: Any) -> float:
    """DPI scale customtkinter applies to this window (1.0 on a 96 dpi screen)."""
    return ctk.ScalingTracker.get_window_scaling(widget)


def grab_when_visible(win: ctk.CTkToplevel) -> None:
    """Make a window modal. grab_set() fails until the window is mapped, so retry until it is."""

    def attempt() -> None:
        if not win.winfo_exists():
            return
        if win.winfo_viewable():
            win.grab_set()
            win.lift()
        else:
            win.after(30, attempt)

    win.after(30, attempt)


def dialog(parent: Any, title: str, width: int, height: int) -> ctk.CTkToplevel:
    """Centered modal window; closes on Escape."""
    win = ctk.CTkToplevel(parent, fg_color=BG)
    win.title(title)
    win.transient(parent)
    scale = window_scale(win)
    px = parent.winfo_rootx() + (parent.winfo_width() - int(width * scale)) // 2
    py = parent.winfo_rooty() + (parent.winfo_height() - int(height * scale)) // 2
    win.geometry(f"{width}x{height}+{max(0, px)}+{max(0, py)}")
    win.bind("<Escape>", lambda _e: win.destroy())
    grab_when_visible(win)
    return win


def dot_image(color: str, size: int) -> Image.Image:
    """Smooth filled circle, used as a status mark in tables."""
    img = Image.new("RGBA", (size * 4, size * 4), (0, 0, 0, 0))
    ImageDraw.Draw(img).ellipse([0, 0, size * 4 - 1, size * 4 - 1], fill=color)
    return img.resize((size, size), Image.LANCZOS)


def style_tables(root: Any) -> None:
    """Flat ttk.Treeview style ('App.Treeview') that matches the rest of the UI."""
    scale = window_scale(root)
    family = font().cget("family")
    style = ttk.Style(root)
    style.theme_use("clam")
    style.layout("App.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
    # Without the expand arrow, which would only leave an empty gap
    style.layout("App.Treeview.Item", [("Treeitem.image", {"side": "left", "sticky": ""})])
    style.configure(
        "App.Treeview",
        background=PANEL,
        fieldbackground=PANEL,
        foreground=TEXT,
        borderwidth=0,
        rowheight=int(34 * scale),
        font=(family, -int(13 * scale)),
    )
    style.map("App.Treeview", background=[("selected", HOVER)], foreground=[("selected", TEXT)])
    style.configure(
        "App.Treeview.Heading",
        background=PANEL,
        foreground=MUTED,
        borderwidth=0,
        relief="flat",
        font=(family, -int(12 * scale)),
        padding=(4, 6),
    )
    style.map("App.Treeview.Heading", background=[("active", PANEL)])
