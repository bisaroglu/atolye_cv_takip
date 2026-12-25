"""Interactive window for drawing the board zones on a frame (customtkinter)."""

from __future__ import annotations

import re
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Dict, List, Optional, Tuple, Union

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageTk

from src import theme
from src.camera import CameraStream
from src.config import load_zones, save_zones
from src.models import ZoneSpec
from src.palette import BAD, BG, INK, LINE, MUTED, OK, PANEL, TEXT, WARN
from src.paths import read_image, to_project_relative, write_image
from src.tool_catalog import CLASS_NAMES, display_name

MIN_ZONE_PX = 24  # smaller drags are treated as accidental clicks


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
        src_path = Path(source)
        if src_path.is_file() and src_path.suffix.lower() in {
            ".png",
            ".jpg",
            ".jpeg",
            ".bmp",
            ".webp",
        }:
            return read_image(src_path)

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


class _ZoneDialog:
    """Asks for the name and matching settings of a newly drawn zone."""

    def __init__(self, parent: tk.Misc, default_index: int) -> None:
        self.result: Optional[Dict[str, object]] = None
        self.win = theme.dialog(parent, "Bölge tanımla", 440, 440)
        self._id_edited = False

        theme.label(self.win, "Bu bölgede hangi alet duruyor?", 17, bold=True).pack(anchor="w", padx=24, pady=(22, 10))
        form = ctk.CTkFrame(self.win, fg_color="transparent")
        form.pack(fill="x", padx=24)
        form.grid_columnconfigure((0, 1), weight=1, uniform="f")

        self.fields: Dict[str, ctk.CTkEntry] = {}

        def add(key: str, text: str, value: str, row: int, col: int = 0, span: int = 2) -> ctk.CTkEntry:
            pad = (0, 0) if span == 2 else ((0, 6) if col == 0 else (6, 0))
            theme.label(form, text, 12, color=MUTED).grid(row=row, column=col, columnspan=span, sticky="w", padx=pad, pady=(8, 2))
            field = theme.entry(form)
            field.insert(0, value)
            field.grid(row=row + 1, column=col, columnspan=span, sticky="ew", padx=pad)
            self.fields[key] = field
            return field

        name = add("name", "Alet adı", f"Alet {default_index}", 0)
        item_id = add("item_id", "Kimlik (kayıtlarda kullanılır)", f"alet_{default_index}", 2)
        add("category", "Kategori", "el_aleti", 4, 0, 1)
        add("yolo_class", "Model sınıfı (isteğe bağlı)", "", 4, 1, 1)
        add("low_thresh", "Alt eşik", "0.48", 6, 0, 1)
        add("high_thresh", "Üst eşik", "0.60", 6, 1, 1)
        name.bind("<KeyRelease>", lambda _e: self._sync_id())
        item_id.bind("<Key>", lambda _e: setattr(self, "_id_edited", True))

        self.problem = theme.label(self.win, "", 12, color=BAD)
        self.problem.pack(anchor="w", padx=24, pady=(8, 0))

        row = ctk.CTkFrame(self.win, fg_color="transparent")
        row.pack(side="bottom", fill="x", padx=24, pady=(0, 20))
        theme.button(row, "Ekle", self._submit, "primary", width=110).pack(side="right")
        theme.button(row, "Vazgeç", self.win.destroy, width=100).pack(side="right", padx=(0, 10))
        self.win.bind("<Return>", lambda _e: self._submit())

        def focus() -> None:
            name.focus_set()
            name.select_range(0, "end")

        self.win.after(80, focus)

    def _sync_id(self) -> None:
        if not self._id_edited:
            field = self.fields["item_id"]
            field.delete(0, "end")
            field.insert(0, _slugify_turkish(self.fields["name"].get()))
        # A tool the model knows gets its class filled in
        known = {_slugify_turkish(display_name(c)): c for c in CLASS_NAMES}.get(_slugify_turkish(self.fields["name"].get()))
        if known and not self.fields["yolo_class"].get():
            self.fields["yolo_class"].insert(0, known)

    def _submit(self) -> None:
        values = {key: field.get().strip() for key, field in self.fields.items()}
        if not values["name"]:
            self.problem.configure(text="Alet adı boş olamaz.")
            return
        try:
            low = float(values["low_thresh"].replace(",", "."))
            high = float(values["high_thresh"].replace(",", "."))
        except ValueError:
            self.problem.configure(text="Eşikler sayı olmalı, örneğin 0.48.")
            return
        if not 0.0 < low < high <= 1.0:
            self.problem.configure(text="Alt eşik üst eşikten küçük, ikisi de 0 ile 1 arasında olmalı.")
            return
        if values["yolo_class"] and values["yolo_class"] not in CLASS_NAMES:
            self.problem.configure(text="Model bu sınıfı tanımıyor. Boş bırakabilirsiniz.")
            return
        self.result = {
            "item_id": _slugify_turkish(values["item_id"] or values["name"]),
            "name": values["name"],
            "category": values["category"] or "genel",
            "yolo_class": values["yolo_class"] or None,
            "low_thresh": low,
            "high_thresh": high,
        }
        self.win.destroy()

    def wait(self) -> Optional[Dict[str, object]]:
        self.win.wait_window()
        return self.result


class _CalibratorWindow:
    """Draw, list and delete zones on a still frame, then save them with the frame as reference."""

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
        if parent is None:
            theme.setup()
            self.win: Union[ctk.CTk, ctk.CTkToplevel] = ctk.CTk(fg_color=BG)
        else:
            self.win = ctk.CTkToplevel(parent, fg_color=BG)
            self.win.transient(parent)
            theme.grab_when_visible(self.win)
        self.win.title("Bölgeleri düzenle")
        self.win.geometry("1240x780")
        self.win.minsize(940, 620)
        theme.style_tables(self.win)

        self._photo: Optional[ImageTk.PhotoImage] = None
        self._scale = 1.0
        self._offset = (0, 0)
        self._drag_start: Optional[Tuple[int, int]] = None
        self._drag_rect: Optional[int] = None

        self._build_ui()
        self._refresh_list()
        self.win.protocol("WM_DELETE_WINDOW", self._cancel)
        self.win.bind("<Control-z>", lambda _e: self._delete_last())
        self.win.bind("<Control-s>", lambda _e: self._save_and_close())
        self.win.bind("<Escape>", lambda _e: self._cancel())

    def _build_ui(self) -> None:
        self.win.grid_columnconfigure(0, weight=1)
        self.win.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self.win, fg_color="transparent")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=20, pady=(16, 14))
        header.grid_columnconfigure(0, weight=1)
        theme.label(header, "Bölgeleri düzenle", 20, bold=True).grid(row=0, column=0, sticky="w")
        theme.label(header, "Görüntüde her aletin çevresine fareyle bir kutu çizin.", 13, color=MUTED).grid(
            row=1, column=0, sticky="w"
        )
        for col, (text, command, kind, width) in enumerate(
            (
                ("Kareyi yenile", self._recapture, "secondary", 130),
                ("Vazgeç", self._cancel, "secondary", 100),
                ("Kaydet", self._save_and_close, "primary", 110),
            ),
            start=1,
        ):
            theme.button(header, text, command, kind, width=width, height=40).grid(row=0, column=col, rowspan=2, padx=(10, 0))

        view = theme.panel(self.win)
        view.grid(row=1, column=0, sticky="nsew", padx=(20, 16), pady=(0, 20))
        self.canvas = tk.Canvas(view, bg=PANEL, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, padx=8, pady=8)
        self.canvas.bind("<Configure>", lambda _e: self._render_canvas())
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        side = theme.panel(self.win, width=300)
        side.grid(row=1, column=1, sticky="ns", padx=(0, 20), pady=(0, 20))
        side.grid_propagate(False)
        side.grid_columnconfigure(0, weight=1)
        side.grid_rowconfigure(1, weight=1)
        self.count_lbl = theme.label(side, "", 14, bold=True)
        self.count_lbl.grid(row=0, column=0, sticky="w", padx=16, pady=(14, 6))

        self.tree = ttk.Treeview(side, columns=("name",), show="", style="App.Treeview", selectmode="extended")
        self.tree.grid(row=1, column=0, sticky="nsew", padx=8)
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._render_canvas())
        self.tree.bind("<Delete>", lambda _e: self._delete_selected())

        actions = ctk.CTkFrame(side, fg_color="transparent")
        actions.grid(row=2, column=0, sticky="ew", padx=12, pady=(10, 0))
        actions.grid_columnconfigure((0, 1), weight=1, uniform="a")
        theme.button(actions, "Seçiliyi sil", self._delete_selected, width=60).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        theme.button(actions, "Hepsini sil", self._clear_all, "danger", width=60).grid(row=0, column=1, sticky="ew", padx=(4, 0))

        self.var_aruco = tk.BooleanVar(master=self.win, value=True)
        ctk.CTkCheckBox(
            side,
            text="ArUco ile hizala",
            variable=self.var_aruco,
            font=theme.font(13),
            text_color=TEXT,
            fg_color=OK,
            hover_color=OK,
            checkmark_color=INK,
            border_color=LINE,
            border_width=2,
            checkbox_width=20,
            checkbox_height=20,
            corner_radius=5,
        ).grid(row=3, column=0, sticky="w", padx=14, pady=(14, 4))
        theme.label(side, "Ctrl+Z son kutuyu siler, Ctrl+S kaydeder.", 12, color=MUTED).grid(
            row=4, column=0, sticky="w", padx=16, pady=(6, 14)
        )

    def _canvas_to_frame(self, cx: int, cy: int) -> Tuple[int, int]:
        h, w = self.frame_bgr.shape[:2]
        fx = int(round((cx - self._offset[0]) / max(self._scale, 1e-6)))
        fy = int(round((cy - self._offset[1]) / max(self._scale, 1e-6)))
        return max(0, min(w - 1, fx)), max(0, min(h - 1, fy))

    def _render_canvas(self) -> None:
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if cw < 20 or ch < 20:
            return
        fh, fw = self.frame_bgr.shape[:2]
        self._scale = min(cw / fw, ch / fh)
        nw, nh = max(1, round(fw * self._scale)), max(1, round(fh * self._scale))
        self._offset = ((cw - nw) // 2, (ch - nh) // 2)

        resized = cv2.resize(
            cv2.cvtColor(self.frame_bgr, cv2.COLOR_BGR2RGB),
            (nw, nh),
            interpolation=cv2.INTER_AREA if self._scale < 1 else cv2.INTER_LINEAR,
        )
        self._photo = ImageTk.PhotoImage(Image.fromarray(resized), master=self.win)
        self.canvas.delete("all")
        self.canvas.create_image(*self._offset, anchor="nw", image=self._photo)

        ui = theme.window_scale(self.win)
        family = theme.font().cget("family")
        selected = set(self.tree.selection())
        for zone in self.zones:
            color = WARN if zone.item_id in selected else TEXT
            x, y, w, h = zone.bbox
            x0, y0 = self._offset[0] + x * self._scale, self._offset[1] + y * self._scale
            x1, y1 = x0 + w * self._scale, y0 + h * self._scale
            self.canvas.create_rectangle(x0, y0, x1, y1, outline=color, width=2)
            text = self.canvas.create_text(
                x0 + 6 * ui, y0 + 5 * ui, anchor="nw", text=zone.name, fill=INK,
                font=(family, -int(12 * ui), "bold"), width=max(40, x1 - x0 - 12 * ui),
            )
            left, top, right, bottom = self.canvas.bbox(text)
            tag = self.canvas.create_rectangle(
                left - 6 * ui, top - 4 * ui, right + 6 * ui, bottom + 4 * ui, fill=color, width=0
            )
            self.canvas.tag_lower(tag, text)

    def _on_press(self, event: tk.Event) -> None:
        self._drag_start = (event.x, event.y)
        self._drag_rect = self.canvas.create_rectangle(event.x, event.y, event.x, event.y, outline=WARN, width=2, dash=(4, 3))

    def _on_drag(self, event: tk.Event) -> None:
        if self._drag_start and self._drag_rect is not None:
            self.canvas.coords(self._drag_rect, *self._drag_start, event.x, event.y)

    def _on_release(self, event: tk.Event) -> None:
        if self._drag_start is None:
            return
        start, self._drag_start = self._drag_start, None
        x1, y1 = self._canvas_to_frame(*start)
        x2, y2 = self._canvas_to_frame(event.x, event.y)
        bbox = (min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
        if bbox[2] >= MIN_ZONE_PX and bbox[3] >= MIN_ZONE_PX:
            answer = _ZoneDialog(self.win, default_index=len(self.zones) + 1).wait()
            if self._owns_root is False:
                self.win.grab_set()
            if answer:
                self._add_zone(bbox, answer)
        if self._drag_rect is not None:
            self.canvas.delete(self._drag_rect)
            self._drag_rect = None

    def _add_zone(self, bbox: Tuple[int, int, int, int], answer: Dict[str, object]) -> None:
        taken = {z.item_id for z in self.zones}
        base_id = item_id = str(answer["item_id"])
        suffix = 2
        while item_id in taken:
            item_id = f"{base_id}_{suffix}"
            suffix += 1
        self.zones.append(ZoneSpec(**{**answer, "item_id": item_id, "bbox": bbox}))  # type: ignore[arg-type]
        self._refresh_list()

    def _refresh_list(self) -> None:
        self.tree.delete(*self.tree.get_children())
        for zone in self.zones:
            self.tree.insert("", "end", iid=zone.item_id, values=(zone.name,))
        self.count_lbl.configure(text=f"{len(self.zones)} bölge" if self.zones else "Henüz bölge yok")
        self._render_canvas()

    def _delete_last(self) -> None:
        if self.zones:
            self.zones.pop()
            self._refresh_list()

    def _delete_selected(self) -> None:
        ids = set(self.tree.selection())
        if ids:
            self.zones = [z for z in self.zones if z.item_id not in ids]
            self._refresh_list()

    def _clear_all(self) -> None:
        if self.zones and messagebox.askyesno("Hepsini sil", "Tüm bölgeler silinsin mi?", parent=self.win):
            self.zones.clear()
            self._refresh_list()

    def _recapture(self) -> None:
        fresh = _grab_clean_frame(self.source)
        if fresh is None:
            messagebox.showwarning("Görüntü alınamadı", "Kaynaktan yeni görüntü alınamadı.", parent=self.win)
            return
        self.frame_bgr = fresh
        self._render_canvas()

    def _save_and_close(self) -> None:
        if not self.zones:
            messagebox.showwarning("Bölge yok", "Kaydetmeden önce en az bir bölge çizin.", parent=self.win)
            return
        fh, fw = self.frame_bgr.shape[:2]
        try:
            write_image(self.ref_out_path, self.frame_bgr)
            save_zones(
                self.zones_out_path,
                self.zones,
                reference_image=to_project_relative(self.ref_out_path),
                frame_size=(fw, fh),
                aruco_enabled=bool(self.var_aruco.get()),
            )
        except (OSError, RuntimeError) as exc:
            messagebox.showerror("Kaydedilemedi", str(exc), parent=self.win)
            return
        self.saved = True
        self.win.destroy()

    def _cancel(self) -> None:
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
    initial_zones: Optional[List[ZoneSpec]] = None,
) -> bool:
    """Open the zone editor on one frame of `source`; True if zones and reference were saved.

    Starts from `initial_zones`, or from the zones already in `zones_out_path` when omitted.
    """
    zones_path, ref_path = Path(zones_out_path), Path(ref_out_path)

    frame = _grab_clean_frame(source)
    if frame is None:
        text = f"Bölge çizmek için kaynaktan görüntü alınamadı:\n{source}"
        if parent is not None:
            messagebox.showerror("Görüntü alınamadı", text, parent=parent)
        else:
            print(f"[HATA] {text}")
        return False

    if initial_zones is None:
        initial_zones = []
        if zones_path.is_file():
            try:
                initial_zones, _meta = load_zones(zones_path)
            except (OSError, ValueError, KeyError) as exc:
                print(f"[UYARI] Mevcut bölgeler okunamadı, boş başlanıyor: {exc}")

    return _CalibratorWindow(source, frame, zones_path, ref_path, initial_zones, parent).run()
