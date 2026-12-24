"""Interactive Tkinter ROI calibration tool with Turkish label support."""

from __future__ import annotations

import re
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from src.camera import CameraStream
from src.config import load_zones, save_zones
from src.models import ZoneSpec
from src.visualizer import load_turkish_font

# Dark-industrial palette
BG = "#0F172A"
CARD = "#1E293B"
BORDER = "#334155"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
EMERALD = "#10B981"
AMBER = "#F59E0B"
RED = "#EF4444"
SKY = "#38BDF8"


def _slugify_turkish(text: str) -> str:
    """Convert Turkish display name into a clean ASCII item_id."""
    trans = str.maketrans("ğüşöçıİĞÜŞÖÇ ", "gusociigusoc_")
    cleaned = text.strip().translate(trans).lower()
    cleaned = re.sub(r"[^a-z0-9_]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "malzeme"


def _grab_clean_frame(source: Union[str, int]) -> Optional[np.ndarray]:
    """Capture a single clean BGR frame from an image file, video, webcam, or stream."""
    if isinstance(source, (str, Path)):
        src_path = Path(str(source))
        if src_path.is_file() and src_path.suffix.lower() in {
            ".png",
            ".jpg",
            ".jpeg",
            ".bmp",
            ".webp",
        }:
            return cv2.imread(str(src_path))

    stream = CameraStream(source, target_fps=15.0, loop_video=False, realtime_file=False)
    try:
        stream.start()
        for _ in range(15):
            ok, frame, _ = stream.read()
            if ok and frame is not None and frame.size > 0:
                return frame.copy()
    except Exception:
        return None
    finally:
        stream.stop()
    return None


class _ZoneDialog(tk.Toplevel):
    """Dark-themed modal dialog for entering Turkish tool metadata."""

    def __init__(
        self,
        parent: tk.Misc,
        default_index: int,
        initial: Optional[ZoneSpec] = None,
    ) -> None:
        super().__init__(parent)
        self.title("Bölge / Malzeme Tanımla")
        self.configure(bg=BG)
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        self.result: Optional[dict] = None

        frame = tk.Frame(self, bg=CARD, padx=20, pady=18, highlightthickness=1, highlightbackground=BORDER)
        frame.pack(fill="both", expand=True, padx=14, pady=14)

        tk.Label(
            frame,
            text="Seçilen Bölge Özellikleri",
            bg=CARD,
            fg=TEXT,
            font=("Segoe UI", 12, "bold"),
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))

        self.var_name = tk.StringVar(value=initial.name if initial else f"Alet {default_index}")
        self.var_id = tk.StringVar(value=initial.item_id if initial else f"alet_{default_index}")
        self.var_category = tk.StringVar(value=initial.category if initial else "el_aleti")
        self.var_yolo = tk.StringVar(value=(initial.yolo_class or "") if initial else "")
        self.var_low = tk.StringVar(value=f"{initial.low_thresh:.2f}" if initial else "0.48")
        self.var_high = tk.StringVar(value=f"{initial.high_thresh:.2f}" if initial else "0.60")

        fields = [
            ("Malzeme Adı (Türkçe):", self.var_name),
            ("Kimlik (item_id):", self.var_id),
            ("Kategori:", self.var_category),
            ("YOLO Sınıfı (opsiyonel):", self.var_yolo),
            ("Alt Eşik (low_thresh):", self.var_low),
            ("Üst Eşik (high_thresh):", self.var_high),
        ]

        self._user_edited_id = initial is not None

        for idx, (label, var) in enumerate(fields, start=1):
            tk.Label(frame, text=label, bg=CARD, fg=MUTED, font=("Segoe UI", 10)).grid(
                row=idx, column=0, sticky="w", pady=5, padx=(0, 12)
            )
            entry = tk.Entry(
                frame,
                textvariable=var,
                bg=BG,
                fg=TEXT,
                insertbackground=TEXT,
                relief="flat",
                highlightthickness=1,
                highlightbackground=BORDER,
                highlightcolor=SKY,
                font=("Segoe UI", 10),
                width=28,
            )
            entry.grid(row=idx, column=1, sticky="ew", pady=5, ipady=4)
            if idx == 1:
                self._name_entry = entry
            if idx == 2:
                entry.bind("<KeyRelease>", self._on_id_edited)

        self.var_name.trace_add("write", self._auto_slug)

        btn_row = tk.Frame(frame, bg=CARD)
        btn_row.grid(row=len(fields) + 1, column=0, columnspan=2, sticky="e", pady=(14, 0))

        tk.Button(
            btn_row,
            text="İptal",
            command=self.destroy,
            bg=BORDER,
            fg=TEXT,
            activebackground="#475569",
            activeforeground=TEXT,
            relief="flat",
            padx=14,
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="right", padx=(8, 0))

        tk.Button(
            btn_row,
            text="Ekle",
            command=self._submit,
            bg=EMERALD,
            fg="#0F172A",
            activebackground="#059669",
            activeforeground="#0F172A",
            relief="flat",
            padx=16,
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="right")

        self.bind("<Return>", lambda _e: self._submit())
        self.bind("<Escape>", lambda _e: self.destroy())
        self._name_entry.focus_set()
        self._name_entry.selection_range(0, "end")

        self.update_idletasks()
        pw = parent.winfo_width() or 1000
        ph = parent.winfo_height() or 700
        px = parent.winfo_rootx() + (pw - self.winfo_width()) // 2
        py = parent.winfo_rooty() + (ph - self.winfo_height()) // 2
        self.geometry(f"+{max(0, px)}+{max(0, py)}")

    def _on_id_edited(self, _event: tk.Event) -> None:
        self._user_edited_id = True

    def _auto_slug(self, *_args: object) -> None:
        if not self._user_edited_id:
            self.var_id.set(_slugify_turkish(self.var_name.get()))

    def _submit(self) -> None:
        name = self.var_name.get().strip()
        item_id = _slugify_turkish(self.var_id.get() or name)
        category = self.var_category.get().strip() or "genel"
        yolo_class = self.var_yolo.get().strip() or None
        try:
            low = float(self.var_low.get().replace(",", "."))
            high = float(self.var_high.get().replace(",", "."))
            if not (0.0 < low < high <= 1.0):
                raise ValueError("Eşikler 0 < low < high <= 1 olmalıdır.")
        except ValueError as exc:
            messagebox.showerror("Geçersiz Eşik", str(exc), parent=self)
            return

        if not name:
            messagebox.showerror("Eksik Alan", "Malzeme adı boş olamaz.", parent=self)
            return

        self.result = {
            "item_id": item_id,
            "name": name,
            "category": category,
            "yolo_class": yolo_class,
            "low_thresh": low,
            "high_thresh": high,
        }
        self.destroy()


class _CalibratorWindow:
    """Tkinter interactive ROI calibration window."""

    def __init__(
        self,
        source: Union[str, int],
        frame_bgr: np.ndarray,
        zones_out_path: Path,
        ref_out_path: Path,
        initial_zones: Optional[List[ZoneSpec]] = None,
        parent: Optional[tk.Misc] = None,
    ) -> None:
        self.source = source
        self.frame_bgr = frame_bgr.copy()
        self.zones_out_path = zones_out_path
        self.ref_out_path = ref_out_path
        self.zones: List[ZoneSpec] = list(initial_zones or [])
        self.saved = False

        self._owns_root = parent is None
        self.win = tk.Tk() if parent is None else tk.Toplevel(parent)
        self.win.title("Atölye CV Takip — Bölge Kalibrasyon Aracı")
        self.win.configure(bg=BG)
        self.win.geometry("1220x780")
        self.win.minsize(920, 620)
        if parent is not None:
            self.win.transient(parent)
            self.win.grab_set()

        self._photo: Optional[ImageTk.PhotoImage] = None
        self._display_scale = 1.0
        self._offset_x = 0
        self._offset_y = 0
        self._drag_start: Optional[Tuple[int, int]] = None
        self._drag_rect_id: Optional[int] = None

        self._build_ui()
        self._refresh_list()
        self.win.after(60, self._render_canvas)
        self.win.protocol("WM_DELETE_WINDOW", self._cancel)
        self.win.bind("<Control-z>", lambda _e: self._delete_last())
        self.win.bind("<Control-s>", lambda _e: self._save_and_close())
        self.win.bind("<Escape>", lambda _e: self._cancel())

    def _build_ui(self) -> None:
        # Header
        header = tk.Frame(self.win, bg=CARD, height=58, highlightthickness=1, highlightbackground=BORDER)
        header.pack(fill="x", padx=12, pady=(12, 6))
        header.pack_propagate(False)

        tk.Label(
            header,
            text="BÖLGE KALİBRASYONU",
            bg=CARD,
            fg=TEXT,
            font=("Segoe UI", 13, "bold"),
        ).pack(side="left", padx=16)

        tk.Label(
            header,
            text="Görüntü üzerinde fare ile sürükleyerek malzeme bölgelerini çizin",
            bg=CARD,
            fg=MUTED,
            font=("Segoe UI", 9),
        ).pack(side="left", padx=6)

        btn_specs = [
            ("Kaydet & Çık", self._save_and_close, EMERALD, "#0F172A"),
            ("Kareyi Yenile", self._recapture, SKY, "#0F172A"),
            ("Son Bölgeyi Sil", self._delete_last, AMBER, "#0F172A"),
            ("İptal", self._cancel, BORDER, TEXT),
        ]
        for label, cmd, bg_c, fg_c in btn_specs:
            tk.Button(
                header,
                text=label,
                command=cmd,
                bg=bg_c,
                fg=fg_c,
                relief="flat",
                padx=12,
                pady=6,
                font=("Segoe UI", 9, "bold"),
                cursor="hand2",
            ).pack(side="right", padx=(0, 8), pady=12)

        # Body
        body = tk.Frame(self.win, bg=BG)
        body.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        body.columnconfigure(0, weight=4)
        body.columnconfigure(1, weight=1, minsize=290)
        body.rowconfigure(0, weight=1)

        # Canvas card
        canvas_card = tk.Frame(body, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        canvas_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        self.canvas = tk.Canvas(canvas_card, bg="#0B1120", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, padx=6, pady=6)
        self.canvas.bind("<Configure>", lambda _e: self._render_canvas())
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        # Right sidebar
        side = tk.Frame(body, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        side.grid(row=0, column=1, sticky="nsew")

        tk.Label(
            side,
            text="Tanımlı Bölgeler",
            bg=CARD,
            fg=TEXT,
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", padx=12, pady=(12, 6))

        style = ttk.Style(self.win)
        style.theme_use("clam")
        style.configure(
            "Calib.Treeview",
            background=BG,
            foreground=TEXT,
            fieldbackground=BG,
            borderwidth=0,
            rowheight=26,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Calib.Treeview.Heading",
            background=BORDER,
            foreground=TEXT,
            font=("Segoe UI", 9, "bold"),
            relief="flat",
        )
        style.map("Calib.Treeview", background=[("selected", "#1D4ED8")])

        cols = ("name", "bbox")
        self.tree = ttk.Treeview(side, columns=cols, show="headings", style="Calib.Treeview")
        self.tree.heading("name", text="Malzeme")
        self.tree.heading("bbox", text="Kutu (x,y,g,y)")
        self.tree.column("name", width=155, anchor="w")
        self.tree.column("bbox", width=110, anchor="center")
        self.tree.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        side_btns = tk.Frame(side, bg=CARD)
        side_btns.pack(fill="x", padx=10, pady=(0, 10))

        tk.Button(
            side_btns,
            text="Seçiliyi Sil",
            command=self._delete_selected,
            bg=RED,
            fg=TEXT,
            relief="flat",
            pady=5,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))

        tk.Button(
            side_btns,
            text="Tümünü Temizle",
            command=self._clear_all,
            bg=BORDER,
            fg=TEXT,
            relief="flat",
            pady=5,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="right", fill="x", expand=True, padx=(4, 0))

        self.var_aruco = tk.BooleanVar(value=True)
        tk.Checkbutton(
            side,
            text="ArUco Hizalama Aktif",
            variable=self.var_aruco,
            bg=CARD,
            fg=TEXT,
            selectcolor=BG,
            activebackground=CARD,
            activeforeground=TEXT,
            font=("Segoe UI", 9),
        ).pack(anchor="w", padx=12, pady=(0, 8))

        self.status_lbl = tk.Label(
            side,
            text="Kısayollar: Ctrl+Z geri al • Ctrl+S kaydet",
            bg=CARD,
            fg=MUTED,
            font=("Segoe UI", 8),
        )
        self.status_lbl.pack(anchor="w", padx=12, pady=(0, 10))

    def _canvas_to_frame(self, cx: int, cy: int) -> Tuple[int, int]:
        h, w = self.frame_bgr.shape[:2]
        fx = int(round((cx - self._offset_x) / max(self._display_scale, 1e-6)))
        fy = int(round((cy - self._offset_y) / max(self._display_scale, 1e-6)))
        return max(0, min(w - 1, fx)), max(0, min(h - 1, fy))

    def _render_canvas(self) -> None:
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 20 or ch < 20:
            return

        fh, fw = self.frame_bgr.shape[:2]
        scale = min(cw / fw, ch / fh)
        self._display_scale = scale
        nw = max(1, int(round(fw * scale)))
        nh = max(1, int(round(fh * scale)))
        self._offset_x = (cw - nw) // 2
        self._offset_y = (ch - nh) // 2

        rgb = cv2.cvtColor(self.frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).convert("RGBA")
        overlay = Image.new("RGBA", (fw, fh), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        font = load_turkish_font(max(12, int(round(14 * (fw / 1280.0)))), bold=True)

        for idx, z in enumerate(self.zones, start=1):
            x, y, bw, bh = z.bbox
            draw.rounded_rectangle(
                [x, y, x + bw, y + bh],
                radius=6,
                fill=(16, 185, 129, 34),
                outline=(16, 185, 129, 240),
                width=2,
            )
            tag = f"{idx}. {z.name}"
            tb = draw.textbbox((0, 0), tag, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            ty = max(2, y - th - 10)
            draw.rounded_rectangle(
                [x, ty, x + tw + 14, ty + th + 8],
                radius=4,
                fill=(15, 23, 42, 225),
                outline=(16, 185, 129, 220),
                width=1,
            )
            draw.text((x + 7, ty + 3), tag, font=font, fill=(248, 250, 252, 255))

        merged = Image.alpha_composite(img, overlay).convert("RGB")
        resized = merged.resize((nw, nh), Image.Resampling.LANCZOS)
        self._photo = ImageTk.PhotoImage(resized)

        self.canvas.delete("all")
        self.canvas.create_image(self._offset_x, self._offset_y, anchor="nw", image=self._photo)

    def _on_press(self, event: tk.Event) -> None:
        self._drag_start = (event.x, event.y)
        if self._drag_rect_id is not None:
            self.canvas.delete(self._drag_rect_id)
        self._drag_rect_id = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline=SKY, width=2, dash=(4, 3)
        )

    def _on_drag(self, event: tk.Event) -> None:
        if self._drag_start and self._drag_rect_id is not None:
            self.canvas.coords(
                self._drag_rect_id, self._drag_start[0], self._drag_start[1], event.x, event.y
            )

    def _on_release(self, event: tk.Event) -> None:
        if not self._drag_start:
            return
        sx, sy = self._drag_start
        self._drag_start = None
        if self._drag_rect_id is not None:
            self.canvas.delete(self._drag_rect_id)
            self._drag_rect_id = None

        x1, y1 = self._canvas_to_frame(sx, sy)
        x2, y2 = self._canvas_to_frame(event.x, event.y)
        rx, ry = min(x1, x2), min(y1, y2)
        rw, rh = abs(x2 - x1), abs(y2 - y1)

        if rw < 24 or rh < 24:
            return

        dlg = _ZoneDialog(self.win, default_index=len(self.zones) + 1)
        self.win.wait_window(dlg)
        if not dlg.result:
            return

        # Guarantee unique item_id
        existing_ids = {z.item_id for z in self.zones}
        base_id = dlg.result["item_id"]
        item_id = base_id
        suffix = 2
        while item_id in existing_ids:
            item_id = f"{base_id}_{suffix}"
            suffix += 1

        zone = ZoneSpec(
            item_id=item_id,
            name=dlg.result["name"],
            bbox=(rx, ry, rw, rh),
            category=dlg.result["category"],
            yolo_class=dlg.result["yolo_class"],
            expected_count=1,
            low_thresh=dlg.result["low_thresh"],
            high_thresh=dlg.result["high_thresh"],
        )
        self.zones.append(zone)
        self._refresh_list()
        self._render_canvas()

    def _refresh_list(self) -> None:
        for row in self.tree.get_children():
            self.tree.delete(row)
        for z in self.zones:
            self.tree.insert("", "end", iid=z.item_id, values=(z.name, f"{z.bbox[0]},{z.bbox[1]},{z.bbox[2]},{z.bbox[3]}"))
        self.status_lbl.configure(text=f"Toplam {len(self.zones)} bölge • Ctrl+Z geri al • Ctrl+S kaydet")

    def _delete_last(self) -> None:
        if self.zones:
            self.zones.pop()
            self._refresh_list()
            self._render_canvas()

    def _delete_selected(self) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        ids = set(sel)
        self.zones = [z for z in self.zones if z.item_id not in ids]
        self._refresh_list()
        self._render_canvas()

    def _clear_all(self) -> None:
        if not self.zones:
            return
        if messagebox.askyesno("Tümünü Temizle", "Tüm tanımlı bölgeler silinsin mi?", parent=self.win):
            self.zones.clear()
            self._refresh_list()
            self._render_canvas()

    def _recapture(self) -> None:
        fresh = _grab_clean_frame(self.source)
        if fresh is None:
            messagebox.showwarning("Kare Alınamadı", "Kaynaktan yeni görüntü alınamadı.", parent=self.win)
            return
        self.frame_bgr = fresh
        self._render_canvas()

    def _save_and_close(self) -> None:
        if not self.zones:
            messagebox.showwarning("Bölge Yok", "Lütfen kaydetmeden önce en az bir bölge çizin.", parent=self.win)
            return

        self.ref_out_path.parent.mkdir(parents=True, exist_ok=True)
        self.zones_out_path.parent.mkdir(parents=True, exist_ok=True)

        # cv2.imwrite handles Unicode paths safely using imencode
        ok, buf = cv2.imencode(".png", self.frame_bgr)
        if not ok:
            messagebox.showerror("Hata", "Referans görüntü PNG olarak kodlanamadı.", parent=self.win)
            return
        self.ref_out_path.write_bytes(buf.tobytes())

        fh, fw = self.frame_bgr.shape[:2]
        save_zones(
            self.zones_out_path,
            self.zones,
            reference_image=str(self.ref_out_path.as_posix()),
            frame_size=(fw, fh),
            aruco_enabled=bool(self.var_aruco.get()),
        )
        self.saved = True
        self.win.destroy()

    def _cancel(self) -> None:
        self.saved = False
        self.win.destroy()

    def run(self) -> bool:
        if self._owns_root:
            self.win.mainloop()
        else:
            self.win.wait_window()
        return self.saved


def run_calibrator(
    source: Union[str, int],
    zones_out_path: Union[str, Path],
    ref_out_path: Union[str, Path],
    parent: Optional[tk.Misc] = None,
    preload_existing: bool = True,
) -> bool:
    """Launch the interactive ROI calibration tool.

    Returns True if reference image and zones JSON were saved successfully.
    """
    zones_path = Path(zones_out_path)
    ref_path = Path(ref_out_path)

    frame = _grab_clean_frame(source)
    if frame is None:
        if parent is not None:
            messagebox.showerror(
                "Kaynak Hatası",
                f"Kalibrasyon için kaynaktan görüntü alınamadı:\n{source}",
                parent=parent,
            )
        else:
            print(f"[HATA] Kalibrasyon için kaynaktan görüntü alınamadı: {source}")
        return False

    initial_zones: List[ZoneSpec] = []
    if preload_existing and zones_path.is_file():
        try:
            existing, _meta = load_zones(zones_path)
            initial_zones = existing
        except Exception:
            initial_zones = []

    app = _CalibratorWindow(
        source=source,
        frame_bgr=frame,
        zones_out_path=zones_path,
        ref_out_path=ref_path,
        initial_zones=initial_zones,
        parent=parent,
    )
    return app.run()
