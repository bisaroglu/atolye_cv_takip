"""Dark-industrial Tkinter desktop dashboard for Atölye CV Takip."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageTk

from src.alignment import BoardAligner
from src.calibrator import run_calibrator
from src.camera import CameraStream
from src.config import AppConfig, load_config, load_zones, save_config
from src.detectors import BaseDetector, create_detector
from src.logger import EventLogger
from src.models import DetectionResult, EventType, ItemEvent, ItemState, TrackedItemStatus, ZoneSpec
from src.tracker import InventoryTracker
from src.visualizer import FrameVisualizer

# Palette
BG = "#0F172A"
CARD = "#1E293B"
SURFACE = "#162032"
BORDER = "#334155"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
EMERALD = "#10B981"
EMERALD_BG = "#064E3B"
AMBER = "#F59E0B"
AMBER_BG = "#451A03"
RED = "#EF4444"
RED_BG = "#450A0A"
SKY = "#38BDF8"
SKY_BG = "#0C4A6E"


def _read_image_unicode(path: Union[str, Path]) -> Optional[np.ndarray]:
    """Read an image file reliably on Windows even with non-ASCII paths."""
    p = Path(path)
    if not p.is_file():
        return None
    data = np.frombuffer(p.read_bytes(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _write_image_unicode(path: Union[str, Path], img_bgr: np.ndarray) -> bool:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(p.suffix or ".png", img_bgr)
    if not ok:
        return False
    p.write_bytes(buf.tobytes())
    return True


def _format_duration_tr(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec} sn"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins} dk {rem:02d} sn"
    hrs, mins = divmod(mins, 60)
    return f"{hrs} sa {mins:02d} dk"


def _state_label_tr(state: ItemState) -> str:
    return {
        ItemState.PRESENT: "YERİNDE",
        ItemState.SUSPECT_MISSING: "ŞÜPHELİ",
        ItemState.SUSPECT_RETURNED: "DÖNÜŞTE",
        ItemState.MISSING: "EKSİK",
        ItemState.OCCLUDED: "EL/ENGEL",
    }.get(state, str(state.value))


def _event_label_tr(event_type: EventType) -> str:
    return {
        EventType.TAKEN: "ALINDI",
        EventType.RETURNED: "GERİ KONDU",
        EventType.CHECK_MISSING: "KONTROL EKSİK",
    }.get(event_type, str(event_type.value))


def _source_display(source: Union[str, int]) -> str:
    if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        return f"Webcam #{source}"
    s = str(source)
    if s.startswith(("http://", "https://", "rtsp://")):
        return s if len(s) <= 42 else s[:39] + "..."
    return Path(s).name


class AtolyeTakipApp:
    """Main Tkinter desktop dashboard controlling the vision pipeline."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        config_path: Optional[Union[str, Path]] = None,
        auto_start: bool = False,
    ) -> None:
        self.config_path = Path(config_path) if config_path else None
        self.config = config if config is not None else load_config(self.config_path)

        self.root = tk.Tk()
        self.root.title("Atölye CV Takip — Görsel Malzeme İzleme Paneli")
        self.root.configure(bg=BG)
        self.root.geometry("1380x820")
        self.root.minsize(1100, 680)

        # Shared state protected by lock
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._running = False
        self._stream: Optional[CameraStream] = None

        self._latest_frame_bgr: Optional[np.ndarray] = None
        self._latest_raw_bgr: Optional[np.ndarray] = None
        self._latest_statuses: Dict[str, TrackedItemStatus] = {}
        self._latest_detections: Dict[str, DetectionResult] = {}
        self._latest_fps: float = 0.0
        self._latest_aligned: bool = False
        self._latest_align_method: str = "-"
        self._latest_error: Optional[str] = None
        self._recent_events: List[ItemEvent] = []
        self._stream_finished: bool = False

        # Core pipeline components
        self.zones: List[ZoneSpec] = []
        self.ref_bgr: Optional[np.ndarray] = None
        self.aligner = BoardAligner(use_aruco=self.config.use_aruco, use_orb_fallback=True)
        self.detector: Optional[BaseDetector] = None
        self.tracker: Optional[InventoryTracker] = None
        self.visualizer = FrameVisualizer()
        self.logger = EventLogger(log_dir=self.config.log_dir)

        self._photo: Optional[ImageTk.PhotoImage] = None
        self._last_event_count_key = ""
        self._after_id: Optional[str] = None

        self._configure_styles()
        self._build_ui()
        self._load_pipeline_assets()
        self._load_initial_events()
        self._render_initial_preview()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._ui_tick()

        if auto_start:
            self.root.after(250, self.start_monitoring)

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Dark.Treeview",
            background=SURFACE,
            foreground=TEXT,
            fieldbackground=SURFACE,
            borderwidth=0,
            rowheight=26,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Dark.Treeview.Heading",
            background=BORDER,
            foreground=TEXT,
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padding=(6, 5),
        )
        style.map(
            "Dark.Treeview.Heading",
            background=[("active", "#475569")],
        )
        style.map(
            "Dark.Treeview",
            background=[("selected", "#1E3A5F")],
            foreground=[("selected", TEXT)],
        )
        style.configure(
            "Vertical.TScrollbar",
            background=CARD,
            troughcolor=BG,
            bordercolor=BORDER,
            arrowcolor=MUTED,
        )

    def _make_btn(
        self,
        parent: tk.Misc,
        text: str,
        command,
        bg: str = BORDER,
        fg: str = TEXT,
        active_bg: Optional[str] = None,
        padx: int = 11,
        pady: int = 6,
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=active_bg or bg,
            activeforeground=fg,
            relief="flat",
            bd=0,
            padx=padx,
            pady=pady,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )

    def _build_ui(self) -> None:
        # 1. Header bar
        header = tk.Frame(self.root, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        header.pack(fill="x", padx=12, pady=(10, 8))

        left_hdr = tk.Frame(header, bg=CARD)
        left_hdr.pack(side="left", padx=14, pady=10)

        title_row = tk.Frame(left_hdr, bg=CARD)
        title_row.pack(anchor="w")
        tk.Label(
            title_row,
            text="ATÖLYE CV TAKİP",
            bg=CARD,
            fg=TEXT,
            font=("Segoe UI", 15, "bold"),
        ).pack(side="left")

        self.status_pill = tk.Label(
            title_row,
            text="● HAZIR",
            bg=SURFACE,
            fg=MUTED,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=2,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        self.status_pill.pack(side="left", padx=(12, 0))

        tk.Label(
            left_hdr,
            text="Gerçek Zamanlı Görsel Malzeme ve El Aleti Takip Sistemi",
            bg=CARD,
            fg=MUTED,
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(1, 0))

        # Toolbar buttons on right
        toolbar = tk.Frame(header, bg=CARD)
        toolbar.pack(side="right", padx=12, pady=10)

        self._make_btn(toolbar, "Video Seç", self._choose_video, bg=SURFACE, active_bg="#334155").pack(side="left", padx=3)
        self._make_btn(toolbar, "Webcam", self._use_webcam, bg=SURFACE, active_bg="#334155").pack(side="left", padx=3)
        self._make_btn(toolbar, "IP / RTSP", self._choose_ip_stream, bg=SURFACE, active_bg="#334155").pack(side="left", padx=3)

        tk.Frame(toolbar, bg=BORDER, width=1, height=26).pack(side="left", padx=6)

        self.mode_var = tk.StringVar(value=self.config.detector_mode)
        mode_combo = ttk.Combobox(
            toolbar,
            textvariable=self.mode_var,
            values=("yolo_free", "roi", "hybrid", "yolo"),
            state="readonly",
            width=10,
            font=("Segoe UI", 9, "bold"),
        )
        mode_combo.pack(side="left", padx=3)
        mode_combo.bind("<<ComboboxSelected>>", self._on_mode_changed)

        tk.Frame(toolbar, bg=BORDER, width=1, height=26).pack(side="left", padx=6)

        self.btn_toggle = self._make_btn(
            toolbar, "Başlat", self.toggle_monitoring, bg=EMERALD, fg="#0F172A", active_bg="#059669", padx=14
        )
        self.btn_toggle.pack(side="left", padx=3)
        self._make_btn(toolbar, "Referans Al", self._capture_reference, bg=SKY, fg="#0F172A", active_bg="#0284C7").pack(side="left", padx=3)
        self._make_btn(toolbar, "Kalibrasyon", self._open_calibrator, bg=BORDER, active_bg="#475569").pack(side="left", padx=3)
        self._make_btn(toolbar, "Kontrol Et", self._open_check_modal, bg=AMBER, fg="#0F172A", active_bg="#D97706").pack(side="left", padx=3)
        self._make_btn(toolbar, "Gün Sonu Özeti", self._open_summary_modal, bg="#3B82F6", fg=TEXT, active_bg="#2563EB").pack(side="left", padx=3)

        # 2. Main 2-column content area
        main_frame = tk.Frame(self.root, bg=BG)
        main_frame.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        main_frame.columnconfigure(0, weight=7)
        main_frame.columnconfigure(1, weight=3, minsize=400)
        main_frame.rowconfigure(0, weight=1)

        # Left column: Live video canvas
        video_card = tk.Frame(main_frame, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        video_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        video_card.rowconfigure(0, weight=1)
        video_card.columnconfigure(0, weight=1)

        self.video_canvas = tk.Canvas(video_card, bg="#080D1A", highlightthickness=0)
        self.video_canvas.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        self.video_canvas.bind("<Configure>", lambda _e: self._redraw_canvas())

        # Right column: KPIs + Missing table + Events log table
        right_col = tk.Frame(main_frame, bg=BG)
        right_col.grid(row=0, column=1, sticky="nsew")
        right_col.columnconfigure(0, weight=1)
        right_col.rowconfigure(1, weight=2)
        right_col.rowconfigure(2, weight=3)

        # KPI cards row
        kpi_row = tk.Frame(right_col, bg=BG)
        kpi_row.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        kpi_row.columnconfigure((0, 1, 2), weight=1, uniform="kpi")

        self.kpi_total = self._build_kpi_card(kpi_row, 0, "TOPLAM", "0", SKY, "Tanımlı bölge")
        self.kpi_present = self._build_kpi_card(kpi_row, 1, "YERİNDE", "0", EMERALD, "Aktif takip")
        self.kpi_missing = self._build_kpi_card(kpi_row, 2, "EKSİK", "0", RED, "Geçişte: 0")

        # Card 1: Instant Missing List
        missing_card = tk.Frame(right_col, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        missing_card.grid(row=1, column=0, sticky="nsew", pady=(0, 8))

        m_hdr = tk.Frame(missing_card, bg=CARD)
        m_hdr.pack(fill="x", padx=12, pady=(10, 6))
        tk.Label(
            m_hdr, text="Anlık Eksik Listesi", bg=CARD, fg=TEXT, font=("Segoe UI", 10, "bold")
        ).pack(side="left")
        self.missing_badge = tk.Label(
            m_hdr, text="0 Eksik", bg=EMERALD_BG, fg="#A7F3D0", font=("Segoe UI", 8, "bold"), padx=8, pady=2
        )
        self.missing_badge.pack(side="right")

        m_body = tk.Frame(missing_card, bg=CARD)
        m_body.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.missing_tree = ttk.Treeview(
            m_body,
            columns=("item", "state", "duration", "conf"),
            show="headings",
            style="Dark.Treeview",
        )
        self.missing_tree.heading("item", text="Malzeme")
        self.missing_tree.heading("state", text="Durum")
        self.missing_tree.heading("duration", text="Eksik Süre")
        self.missing_tree.heading("conf", text="Güven")
        self.missing_tree.column("item", width=150, anchor="w")
        self.missing_tree.column("state", width=88, anchor="center")
        self.missing_tree.column("duration", width=82, anchor="center")
        self.missing_tree.column("conf", width=56, anchor="center")
        self.missing_tree.tag_configure("missing", foreground="#FCA5A5")
        self.missing_tree.tag_configure("suspect", foreground="#FCD34D")
        self.missing_tree.tag_configure("occluded", foreground="#7DD3FC")

        m_scroll = ttk.Scrollbar(m_body, orient="vertical", command=self.missing_tree.yview)
        self.missing_tree.configure(yscrollcommand=m_scroll.set)
        self.missing_tree.pack(side="left", fill="both", expand=True)
        m_scroll.pack(side="right", fill="y")

        # Card 2: Live Event Log
        event_card = tk.Frame(right_col, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        event_card.grid(row=2, column=0, sticky="nsew")

        e_hdr = tk.Frame(event_card, bg=CARD)
        e_hdr.pack(fill="x", padx=12, pady=(10, 6))
        tk.Label(
            e_hdr, text="Canlı Olay Kaydı", bg=CARD, fg=TEXT, font=("Segoe UI", 10, "bold")
        ).pack(side="left")
        self.event_count_lbl = tk.Label(
            e_hdr, text="0 Olay", bg=SURFACE, fg=MUTED, font=("Segoe UI", 8, "bold"), padx=8, pady=2
        )
        self.event_count_lbl.pack(side="right")

        e_body = tk.Frame(event_card, bg=CARD)
        e_body.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.events_tree = ttk.Treeview(
            e_body,
            columns=("time", "item", "event", "duration"),
            show="headings",
            style="Dark.Treeview",
        )
        self.events_tree.heading("time", text="Saat")
        self.events_tree.heading("item", text="Malzeme")
        self.events_tree.heading("event", text="Olay")
        self.events_tree.heading("duration", text="Süre")
        self.events_tree.column("time", width=68, anchor="center")
        self.events_tree.column("item", width=148, anchor="w")
        self.events_tree.column("event", width=98, anchor="center")
        self.events_tree.column("duration", width=68, anchor="center")
        self.events_tree.tag_configure("ALINDI", foreground="#FCA5A5")
        self.events_tree.tag_configure("GERI_KONDU", foreground="#6EE7B7")
        self.events_tree.tag_configure("KONTROL_EKSIK", foreground="#FCD34D")

        e_scroll = ttk.Scrollbar(e_body, orient="vertical", command=self.events_tree.yview)
        self.events_tree.configure(yscrollcommand=e_scroll.set)
        self.events_tree.pack(side="left", fill="both", expand=True)
        e_scroll.pack(side="right", fill="y")

        # 3. Bottom status bar
        status_bar = tk.Frame(self.root, bg=CARD, height=32, highlightthickness=1, highlightbackground=BORDER)
        status_bar.pack(fill="x", padx=12, pady=(0, 10))
        status_bar.pack_propagate(False)

        self.sb_fps = self._sb_label(status_bar, "FPS: 0.0")
        self.sb_align = self._sb_label(status_bar, "Hizalama: -")
        self.sb_mode = self._sb_label(status_bar, f"Dedektör: {self.config.detector_mode.upper()}")
        self.sb_source = self._sb_label(status_bar, f"Kaynak: {_source_display(self.config.source)}")
        today_csv = f"events_{datetime.now().strftime('%Y-%m-%d')}.csv"
        self.sb_log = tk.Label(
            status_bar,
            text=f"Log: {Path(self.config.log_dir) / today_csv}",
            bg=CARD,
            fg=MUTED,
            font=("Segoe UI", 8),
        )
        self.sb_log.pack(side="right", padx=12)

    def _build_kpi_card(
        self, parent: tk.Frame, col: int, title: str, value: str, accent: str, subtitle: str
    ) -> Tuple[tk.Label, tk.Label]:
        pad_r = 6 if col < 2 else 0
        card = tk.Frame(parent, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        card.grid(row=0, column=col, sticky="nsew", padx=(0, pad_r))
        tk.Frame(card, bg=accent, height=3).pack(fill="x")
        tk.Label(card, text=title, bg=CARD, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(
            anchor="w", padx=12, pady=(8, 0)
        )
        val_lbl = tk.Label(card, text=value, bg=CARD, fg=TEXT, font=("Segoe UI", 24, "bold"))
        val_lbl.pack(anchor="w", padx=12, pady=(0, 2))
        sub_lbl = tk.Label(card, text=subtitle, bg=CARD, fg=MUTED, font=("Segoe UI", 8))
        sub_lbl.pack(anchor="w", padx=12, pady=(0, 8))
        return val_lbl, sub_lbl

    def _sb_label(self, parent: tk.Frame, text: str) -> tk.Label:
        lbl = tk.Label(parent, text=text, bg=CARD, fg=TEXT, font=("Segoe UI", 8, "bold"))
        lbl.pack(side="left", padx=(12, 6))
        tk.Frame(parent, bg=BORDER, width=1, height=16).pack(side="left", padx=4)
        return lbl

    def _load_pipeline_assets(self) -> None:
        zones_path = Path(self.config.zones_path)
        meta: Dict = {}
        if zones_path.is_file():
            try:
                self.zones, meta = load_zones(zones_path)
            except Exception as exc:
                self.zones = []
                messagebox.showwarning("Bölge Dosyası", f"Bölgeler yüklenemedi:\n{exc}", parent=self.root)
        else:
            self.zones = []

        ref_path = Path(self.config.reference_path)
        if not ref_path.is_file() and meta.get("reference_image"):
            ref_path = Path(meta["reference_image"])
        self.ref_bgr = _read_image_unicode(ref_path) if ref_path.is_file() else None

        use_aruco = bool(self.config.use_aruco and meta.get("aruco_enabled", True))
        self.aligner = BoardAligner(use_aruco=use_aruco, use_orb_fallback=True)
        if self.ref_bgr is not None:
            self.aligner.set_reference(self.ref_bgr)

        mode = self.config.detector_mode
        try:
            self.detector = create_detector(
                mode=mode,
                zones=self.zones,
                ref_bgr=self.ref_bgr,
                yolo_weights=self.config.yolo_weights,
            )
        except Exception as exc:
            if mode != "roi":
                messagebox.showwarning(
                    "Dedektör Geri Dönüşü",
                    f"'{mode}' modu başlatılamadı ({exc}). ROI moduna geçiliyor.",
                    parent=self.root,
                )
                self.config.detector_mode = "roi"
                self.detector = create_detector("roi", self.zones, ref_bgr=self.ref_bgr)
            else:
                self.detector = None

        self.tracker = InventoryTracker(
            zones=self.zones,
            missing_confirm_sec=self.config.missing_confirm_sec,
            return_confirm_sec=self.config.return_confirm_sec,
        )
        with self._lock:
            self._latest_statuses = self.tracker.get_all_statuses()
        self.sb_mode.configure(text=f"Dedektör: {self.config.detector_mode.upper()}")
        if hasattr(self, "mode_var"):
            self.mode_var.set(self.config.detector_mode)
        self.sb_source.configure(text=f"Kaynak: {_source_display(self.config.source)}")

    def _load_initial_events(self) -> None:
        try:
            events = self.logger.get_recent_events(limit=60)
            with self._lock:
                self._recent_events = list(events)
        except Exception:
            pass

    def _render_initial_preview(self) -> None:
        if self.ref_bgr is not None:
            with self._lock:
                statuses = dict(self._latest_statuses)
                self._latest_raw_bgr = self.ref_bgr.copy()
                self._latest_frame_bgr = self.visualizer.render(
                    self.ref_bgr,
                    statuses=statuses,
                    fps=0.0,
                    source_label="Referans Görüntü",
                    aligned=bool(self.config.use_aruco),
                    align_method="ArUco" if self.config.use_aruco else "Ham",
                )
            self._redraw_canvas()

    def _set_status_pill(self, text: str, fg: str, bg: str, border: str) -> None:
        self.status_pill.configure(text=text, fg=fg, bg=bg, highlightbackground=border)

    def toggle_monitoring(self) -> None:
        if self._running:
            self.stop_monitoring()
        else:
            self.start_monitoring()

    def _on_mode_changed(self, _event=None) -> None:
        new_mode = self.mode_var.get().strip().lower()
        if not new_mode or new_mode == self.config.detector_mode:
            return
        was_running = self._running
        if was_running:
            self.stop_monitoring()
        self.config.detector_mode = new_mode
        self._load_pipeline_assets()
        self._render_initial_preview()
        if was_running:
            self.start_monitoring()

    def start_monitoring(self) -> None:
        if self._running:
            return
        is_free = self.config.detector_mode == "yolo_free"
        if not self.zones and not is_free:
            messagebox.showwarning(
                "Bölge Tanımlı Değil",
                "İzlemeyi başlatmadan önce lütfen Kalibrasyon aracıyla bölgeleri tanımlayın.",
                parent=self.root,
            )
            return

        # Reload tracker cleanly on fresh start
        self.tracker = InventoryTracker(
            zones=self.zones,
            missing_confirm_sec=self.config.missing_confirm_sec,
            return_confirm_sec=self.config.return_confirm_sec,
        )
        self._stop_event.clear()
        self._stream_finished = False
        self._running = True
        self.btn_toggle.configure(text="Durdur", bg=RED, fg=TEXT, activebackground="#DC2626")
        self._set_status_pill("● İZLENİYOR", "#A7F3D0", EMERALD_BG, EMERALD)

        self._worker_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._worker_thread.start()

    def stop_monitoring(self) -> None:
        if not self._running and self._worker_thread is None:
            return
        self._stop_event.set()
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
            except Exception:
                pass
            self._stream = None
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        self._worker_thread = None
        self.btn_toggle.configure(text="Başlat", bg=EMERALD, fg="#0F172A", activebackground="#059669")
        self._set_status_pill("● DURDURULDU", MUTED, SURFACE, BORDER)

    def _process_loop(self) -> None:
        source = self.config.source
        stream = CameraStream(
            source=source,
            target_fps=self.config.target_fps,
            loop_video=self.config.loop_video,
            realtime_file=True,
        )
        self._stream = stream
        try:
            stream.start()
        except Exception as exc:
            with self._lock:
                self._latest_error = f"Kaynak açılamadı: {exc}"
            self._running = False
            return

        src_label = _source_display(source)
        prev_t = time.perf_counter()
        fps_ema = 0.0
        base_dt = datetime.now()
        last_ts = -1.0

        while not self._stop_event.is_set():
            ok, frame_bgr, ts_sec = stream.read()
            if not ok or frame_bgr is None:
                stats = stream.get_stats()
                if stats.is_file and not self.config.loop_video and stats.frame_count > 0:
                    with self._lock:
                        self._stream_finished = True
                    break
                time.sleep(0.02)
                continue

            # Skip duplicate frames when reading slow live sources
            if abs(ts_sec - last_ts) < 1e-6 and fps_ema > 0:
                time.sleep(0.01)
                continue
            last_ts = ts_sec

            t_now = time.perf_counter()
            dt_wall = max(1e-3, t_now - prev_t)
            prev_t = t_now
            inst_fps = min(120.0, 1.0 / dt_wall)
            fps_ema = inst_fps if fps_ema == 0.0 else (0.8 * fps_ema + 0.2 * inst_fps)

            raw_copy = frame_bgr.copy()
            aligned_frame = frame_bgr
            was_aligned = False
            align_method = "none"

            if self.ref_bgr is not None and self.config.detector_mode != "yolo_free":
                try:
                    aligned_frame, was_aligned, align_method = self.aligner.align(frame_bgr)
                except Exception:
                    aligned_frame, was_aligned, align_method = frame_bgr, False, "error"
            elif self.config.detector_mode == "yolo_free":
                align_method = "free"

            detections: Dict[str, DetectionResult] = {}
            raw_dets = None
            statuses: Dict[str, TrackedItemStatus] = {}
            events: List[ItemEvent] = []

            if self.detector is not None and self.tracker is not None:
                try:
                    detections = self.detector.detect(aligned_frame)
                    raw_dets = getattr(self.detector, "last_raw_detections", None)
                    stats = stream.get_stats()
                    if stats.is_file:
                        now_arg: Union[datetime, float] = datetime.fromtimestamp(
                            base_dt.timestamp() + max(0.0, float(ts_sec))
                        )
                    else:
                        now_arg = datetime.now()
                    statuses, events = self.tracker.update(detections, now=now_arg)
                except Exception as exc:
                    with self._lock:
                        self._latest_error = str(exc)

            if events:
                try:
                    self.logger.log_events(events)
                except Exception:
                    pass

            rendered = self.visualizer.render(
                aligned_frame,
                statuses=statuses,
                detections=detections,
                fps=fps_ema,
                source_label=src_label,
                aligned=was_aligned,
                align_method=align_method,
                now=datetime.now(),
                raw_detections=raw_dets,
            )

            with self._lock:
                self._latest_raw_bgr = raw_copy
                self._latest_frame_bgr = rendered
                self._latest_statuses = dict(statuses)
                self._latest_detections = dict(detections)
                self._latest_fps = fps_ema
                self._latest_aligned = was_aligned
                self._latest_align_method = align_method
                if events:
                    self._recent_events = list(reversed(events)) + self._recent_events
                    self._recent_events = self._recent_events[:100]

            # Friendly pacing so we don't starve Tkinter UI thread
            sleep_for = max(0.0, (1.0 / max(1.0, self.config.target_fps)) - (time.perf_counter() - t_now))
            if sleep_for > 0.002:
                time.sleep(min(sleep_for, 0.05))

        stream.stop()
        self._stream = None
        self._running = False

    def _ui_tick(self) -> None:
        with self._lock:
            frame = self._latest_frame_bgr
            statuses = dict(self._latest_statuses)
            detections = dict(self._latest_detections)
            fps = self._latest_fps
            aligned = self._latest_aligned
            align_method = self._latest_align_method
            events = list(self._recent_events)
            err = self._latest_error
            self._latest_error = None
            finished = self._stream_finished
            self._stream_finished = False

        if err:
            self._set_status_pill("● HATA", "#FCA5A5", RED_BG, RED)

        if finished:
            self.stop_monitoring()
            self._set_status_pill("● TAMAMLANDI", "#BAE6FD", SKY_BG, SKY)

        if frame is not None:
            self._redraw_canvas()

        # KPIs
        total = len(statuses)
        present = sum(1 for s in statuses.values() if s.state == ItemState.PRESENT)
        missing = sum(1 for s in statuses.values() if s.state == ItemState.MISSING)
        transit = total - present - missing

        self.kpi_total[0].configure(text=str(total))
        self.kpi_total[1].configure(text=f"{len(self.zones)} kayıtlı bölge")
        self.kpi_present[0].configure(text=str(present), fg=EMERALD if present > 0 else TEXT)
        self.kpi_present[1].configure(text="Sorunsuz izleniyor" if missing == 0 else "Eksik tespit edildi")
        self.kpi_missing[0].configure(text=str(missing), fg=RED if missing > 0 else TEXT)
        self.kpi_missing[1].configure(text=f"Geçişte: {transit}")

        # Missing badge
        if missing > 0:
            self.missing_badge.configure(text=f"{missing} Eksik", bg=RED_BG, fg="#FCA5A5")
        elif transit > 0:
            self.missing_badge.configure(text=f"{transit} Geçişte", bg=AMBER_BG, fg="#FCD34D")
        else:
            self.missing_badge.configure(text="0 Eksik", bg=EMERALD_BG, fg="#A7F3D0")

        # Update Missing Treeview
        for row in self.missing_tree.get_children():
            self.missing_tree.delete(row)

        now_dt = datetime.now()
        non_present = [s for s in statuses.values() if s.state != ItemState.PRESENT]
        non_present.sort(key=lambda s: (0 if s.state == ItemState.MISSING else 1, s.name))
        for st in non_present:
            dur_str = "-"
            if st.state == ItemState.MISSING and st.missing_since:
                try:
                    dur_str = _format_duration_tr((now_dt - st.missing_since).total_seconds())
                except TypeError:
                    dur_str = "-"
            elif st.state in (ItemState.SUSPECT_MISSING, ItemState.SUSPECT_RETURNED):
                dur_str = f"%{int(round(st.pending_progress * 100))}"
            score = detections[st.item_id].present_score if st.item_id in detections else st.confidence
            tag = (
                "missing"
                if st.state == ItemState.MISSING
                else ("occluded" if st.state == ItemState.OCCLUDED else "suspect")
            )
            self.missing_tree.insert(
                "",
                "end",
                values=(st.name, _state_label_tr(st.state), dur_str, f"%{int(round(score * 100))}"),
                tags=(tag,),
            )

        # Update Events Treeview only when list changed
        key = f"{len(events)}:{events[0].timestamp.isoformat() if events else ''}"
        if key != self._last_event_count_key:
            self._last_event_count_key = key
            for row in self.events_tree.get_children():
                self.events_tree.delete(row)
            for ev in events[:50]:
                t_str = ev.timestamp.strftime("%H:%M:%S")
                dur_str = _format_duration_tr(ev.duration_sec) if ev.duration_sec is not None else "-"
                self.events_tree.insert(
                    "",
                    "end",
                    values=(t_str, ev.item_name, _event_label_tr(ev.event_type), dur_str),
                    tags=(ev.event_type.value,),
                )
            self.event_count_lbl.configure(text=f"{len(events)} Olay")

        # Bottom status bar
        self.sb_fps.configure(text=f"FPS: {fps:.1f}")
        align_disp = f"{align_method.upper()}" if aligned else "HAM"
        self.sb_align.configure(text=f"Hizalama: {align_disp}")
        self.sb_source.configure(text=f"Kaynak: {_source_display(self.config.source)}")

        self._after_id = self.root.after(40, self._ui_tick)

    def _redraw_canvas(self) -> None:
        cw = self.video_canvas.winfo_width()
        ch = self.video_canvas.winfo_height()
        if cw < 20 or ch < 20:
            return

        with self._lock:
            frame = self._latest_frame_bgr

        self.video_canvas.delete("all")
        if frame is None:
            self.video_canvas.create_text(
                cw // 2,
                ch // 2 - 12,
                text="Görüntü bekleniyor",
                fill=TEXT,
                font=("Segoe UI", 14, "bold"),
            )
            self.video_canvas.create_text(
                cw // 2,
                ch // 2 + 16,
                text="Bir video, webcam veya telefon IP/RTSP akışı seçip 'Başlat'a tıklayın",
                fill=MUTED,
                font=("Segoe UI", 10),
            )
            return

        fh, fw = frame.shape[:2]
        scale = min(cw / fw, ch / fh)
        nw = max(1, int(round(fw * scale)))
        nh = max(1, int(round(fh * scale)))
        ox = (cw - nw) // 2
        oy = (ch - nh) // 2

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        self._photo = ImageTk.PhotoImage(Image.fromarray(resized))
        self.video_canvas.create_image(ox, oy, anchor="nw", image=self._photo)

    def _choose_video(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Video Dosyası Seç",
            filetypes=[("Video Dosyaları", "*.mp4 *.avi *.mov *.mkv"), ("Tüm Dosyalar", "*.*")],
        )
        if not path:
            return
        self.stop_monitoring()
        self.config.source = path
        self.sb_source.configure(text=f"Kaynak: {_source_display(path)}")
        self._set_status_pill("● HAZIR", "#BAE6FD", SKY_BG, SKY)

    def _use_webcam(self) -> None:
        idx = simpledialog.askinteger(
            "Webcam Seç",
            "Kamera indeksi (genellikle 0 veya 1):",
            initialvalue=0,
            minvalue=0,
            maxvalue=10,
            parent=self.root,
        )
        if idx is None:
            return
        self.stop_monitoring()
        self.config.source = idx
        self.sb_source.configure(text=f"Kaynak: {_source_display(idx)}")
        self._set_status_pill("● HAZIR", "#BAE6FD", SKY_BG, SKY)

    def _choose_ip_stream(self) -> None:
        dlg = tk.Toplevel(self.root)
        dlg.title("Telefon / IP Kamera Bağlantısı")
        dlg.configure(bg=BG)
        dlg.resizable(False, False)
        dlg.transient(self.root)
        dlg.grab_set()

        card = tk.Frame(dlg, bg=CARD, padx=20, pady=18, highlightthickness=1, highlightbackground=BORDER)
        card.pack(fill="both", expand=True, padx=14, pady=14)

        tk.Label(card, text="HTTP / MJPEG / RTSP Akış Adresi", bg=CARD, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        tk.Label(
            card,
            text="Örnek: http://192.168.1.42:8080/video  veya  http://192.168.1.42:8080/shot.jpg\n"
                 "RTSP: rtsp://kullanici:sifre@192.168.1.50:554/stream1",
            bg=CARD,
            fg=MUTED,
            font=("Segoe UI", 8),
            justify="left",
        ).pack(anchor="w", pady=(4, 10))

        cur = str(self.config.source) if str(self.config.source).startswith(("http", "rtsp")) else "http://192.168.1.100:8080/video"
        url_var = tk.StringVar(value=cur)
        entry = tk.Entry(
            card,
            textvariable=url_var,
            bg=BG,
            fg=TEXT,
            insertbackground=TEXT,
            relief="flat",
            highlightthickness=1,
            highlightbackground=BORDER,
            highlightcolor=SKY,
            font=("Segoe UI", 10),
            width=48,
        )
        entry.pack(fill="x", ipady=5)
        entry.focus_set()

        btns = tk.Frame(card, bg=CARD)
        btns.pack(fill="x", pady=(14, 0))

        def _ok() -> None:
            url = url_var.get().strip()
            if not url:
                return
            self.stop_monitoring()
            self.config.source = url
            self.sb_source.configure(text=f"Kaynak: {_source_display(url)}")
            self._set_status_pill("● HAZIR", "#BAE6FD", SKY_BG, SKY)
            dlg.destroy()

        self._make_btn(btns, "Bağlan", _ok, bg=EMERALD, fg="#0F172A").pack(side="right", padx=(8, 0))
        self._make_btn(btns, "İptal", dlg.destroy, bg=BORDER).pack(side="right")
        dlg.bind("<Return>", lambda _e: _ok())

    def _capture_reference(self) -> None:
        with self._lock:
            raw = self._latest_raw_bgr.copy() if self._latest_raw_bgr is not None else None
        if raw is None:
            messagebox.showinfo(
                "Görüntü Yok",
                "Referans almak için önce bir akış başlatıp görüntü yakalayın.",
                parent=self.root,
            )
            return

        if not messagebox.askyesno(
            "Referans Al",
            "Mevcut kare yeni referans görüntü olarak ayarlansın mı?\n"
            "(Tüm aletler şu an yerinde kabul edilecek ve sayaçlar sıfırlanacaktır.)",
            parent=self.root,
        ):
            return

        self.ref_bgr = raw
        _write_image_unicode(self.config.reference_path, raw)
        self.aligner.set_reference(raw)
        if self.detector is not None:
            self.detector.set_reference(raw, self.zones)
        if self.tracker is not None:
            self.tracker.reset()
        self._set_status_pill("● REFERANS GÜNCELLENDİ", "#A7F3D0", EMERALD_BG, EMERALD)

    def _open_calibrator(self) -> None:
        was_running = self._running
        if was_running:
            self.stop_monitoring()

        saved = run_calibrator(
            source=self.config.source,
            zones_out_path=self.config.zones_path,
            ref_out_path=self.config.reference_path,
            parent=self.root,
        )
        if saved:
            self._load_pipeline_assets()
            self._render_initial_preview()
            messagebox.showinfo("Kalibrasyon Kaydedildi", "Yeni bölgeler ve referans görüntü yüklendi.", parent=self.root)
        elif was_running:
            self.start_monitoring()

    def _open_check_modal(self) -> None:
        with self._lock:
            statuses = dict(self._latest_statuses)
        missing = [s for s in statuses.values() if s.state == ItemState.MISSING]
        now_dt = datetime.now()

        snapshot_path: Optional[Path] = None
        try:
            snapshot_path = self.logger.log_check_snapshot(missing, now=now_dt)
        except Exception as exc:
            messagebox.showwarning("Kayıt Uyarısı", f"Kontrol kaydı yazılamadı: {exc}", parent=self.root)

        dlg = tk.Toplevel(self.root)
        dlg.title("Anlık Kontrol Raporu")
        dlg.configure(bg=BG)
        dlg.geometry("560x420")
        dlg.transient(self.root)
        dlg.grab_set()

        hdr_color = RED_BG if missing else EMERALD_BG
        hdr_accent = RED if missing else EMERALD
        hdr = tk.Frame(dlg, bg=hdr_color, highlightthickness=1, highlightbackground=hdr_accent)
        hdr.pack(fill="x", padx=14, pady=(14, 8))

        title_txt = (
            f"DİKKAT: {len(missing)} Malzeme Eksik!" if missing else "Tüm Malzemeler Yerinde!"
        )
        tk.Label(hdr, text=title_txt, bg=hdr_color, fg=TEXT, font=("Segoe UI", 13, "bold")).pack(
            anchor="w", padx=14, pady=(10, 2)
        )
        tk.Label(
            hdr,
            text=f"Kontrol zamanı: {now_dt.strftime('%d.%m.%Y %H:%M:%S')}",
            bg=hdr_color,
            fg="#E2E8F0",
            font=("Segoe UI", 9),
        ).pack(anchor="w", padx=14, pady=(0, 10))

        body = tk.Frame(dlg, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        body.pack(fill="both", expand=True, padx=14, pady=(0, 8))

        if missing:
            tree = ttk.Treeview(
                body, columns=("name", "since", "dur"), show="headings", style="Dark.Treeview"
            )
            tree.heading("name", text="Eksik Malzeme")
            tree.heading("since", text="Alınma Saati")
            tree.heading("dur", text="Geçen Süre")
            tree.column("name", width=220, anchor="w")
            tree.column("since", width=120, anchor="center")
            tree.column("dur", width=120, anchor="center")
            for st in missing:
                since_str = st.missing_since.strftime("%H:%M:%S") if st.missing_since else "-"
                dur_str = (
                    _format_duration_tr((now_dt - st.missing_since).total_seconds())
                    if st.missing_since
                    else "-"
                )
                tree.insert("", "end", values=(st.name, since_str, dur_str), tags=("missing",))
            tree.tag_configure("missing", foreground="#FCA5A5")
            tree.pack(fill="both", expand=True, padx=8, pady=8)
        else:
            tk.Label(
                body,
                text="✓ Eksik veya kayıp malzeme tespit edilmedi.",
                bg=CARD,
                fg="#6EE7B7",
                font=("Segoe UI", 11, "bold"),
            ).pack(expand=True)

        foot = tk.Frame(dlg, bg=BG)
        foot.pack(fill="x", padx=14, pady=(0, 14))
        if snapshot_path:
            tk.Label(
                foot,
                text=f"Kayıt: {snapshot_path.name}",
                bg=BG,
                fg=MUTED,
                font=("Segoe UI", 8),
            ).pack(side="left")
        self._make_btn(foot, "Kapat", dlg.destroy, bg=BORDER).pack(side="right")

    def _open_summary_modal(self) -> None:
        with self._lock:
            statuses = dict(self._latest_statuses)

        try:
            summary = self.logger.generate_daily_summary(statuses, export_markdown=True)
        except Exception as exc:
            messagebox.showerror("Özet Hatası", f"Gün sonu özeti oluşturulamadı:\n{exc}", parent=self.root)
            return

        dlg = tk.Toplevel(self.root)
        dlg.title("Gün Sonu Özeti")
        dlg.configure(bg=BG)
        dlg.geometry("680x520")
        dlg.transient(self.root)
        dlg.grab_set()

        card = tk.Frame(dlg, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        card.pack(fill="both", expand=True, padx=14, pady=(14, 8))

        tk.Label(
            card,
            text=f"Gün Sonu Raporu — {summary.get('date', '')}",
            bg=CARD,
            fg=TEXT,
            font=("Segoe UI", 13, "bold"),
        ).pack(anchor="w", padx=16, pady=(14, 10))

        stats_grid = tk.Frame(card, bg=CARD)
        stats_grid.pack(fill="x", padx=14, pady=(0, 10))
        stats_grid.columnconfigure((0, 1, 2, 3), weight=1, uniform="sum")

        items = [
            ("TOPLAM", str(summary.get("total_items", 0)), SKY),
            ("ŞU AN EKSİK", str(summary.get("currently_missing", 0)), RED),
            ("ALINDI", str(summary.get("total_taken_events", 0)), AMBER),
            ("GERİ KONDU", str(summary.get("total_returned_events", 0)), EMERALD),
        ]
        for i, (lbl, val, col) in enumerate(items):
            box = tk.Frame(stats_grid, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
            box.grid(row=0, column=i, sticky="ew", padx=4)
            tk.Label(box, text=lbl, bg=SURFACE, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(pady=(8, 0))
            tk.Label(box, text=val, bg=SURFACE, fg=col, font=("Segoe UI", 18, "bold")).pack(pady=(0, 8))

        text_box = tk.Text(
            card,
            bg=SURFACE,
            fg=TEXT,
            font=("Consolas", 9),
            relief="flat",
            wrap="word",
            highlightthickness=1,
            highlightbackground=BORDER,
            padx=10,
            pady=10,
        )
        text_box.pack(fill="both", expand=True, padx=14, pady=(0, 12))

        report_path = summary.get("report_path")
        content_lines = [
            f"Ortalama Eksik Kalma Süresi: {summary.get('avg_missing_sec', 0.0):.1f} sn",
            "",
            "En Çok Kullanılan Malzemeler:",
        ]
        most_used = summary.get("most_used_items") or []
        if most_used:
            for entry in most_used:
                if isinstance(entry, dict):
                    name = entry.get("item_name", entry.get("name", entry.get("item_id")))
                    taken = entry.get("taken_count", entry.get("count", 0))
                    returned = entry.get("returned_count", 0)
                    tot_sec = entry.get("total_missing_sec", 0.0)
                    content_lines.append(
                        f"  - {name}: {taken} alındı, {returned} iade (toplam {tot_sec:.1f} sn)"
                    )
                elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    content_lines.append(f"  - {entry[0]}: {entry[1]} kez")
                else:
                    content_lines.append(f"  - {entry}")
        else:
            content_lines.append("  (Henüz kayıt yok)")

        content_lines.extend(["", "Şu An Eksik Olan Malzemeler:"])
        missing_detail = summary.get("missing_items_detail") or []
        if missing_detail:
            for entry in missing_detail:
                if isinstance(entry, dict):
                    content_lines.append(
                        f"  - {entry.get('name', entry.get('item_id'))} (Alınma: {entry.get('missing_since', '-')})"
                    )
                else:
                    content_lines.append(f"  - {entry}")
        else:
            content_lines.append("  (Eksik malzeme yok)")

        if report_path:
            content_lines.extend(["", f"Dışa Aktarılan Rapor: {report_path}"])

        text_box.insert("1.0", "\n".join(content_lines))
        text_box.configure(state="disabled")

        foot = tk.Frame(dlg, bg=BG)
        foot.pack(fill="x", padx=14, pady=(0, 14))

        def _open_log_dir() -> None:
            log_dir = Path(self.config.log_dir).resolve()
            log_dir.mkdir(parents=True, exist_ok=True)
            if sys.platform.startswith("win"):
                os.startfile(str(log_dir))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(log_dir)])
            else:
                subprocess.Popen(["xdg-open", str(log_dir)])

        self._make_btn(foot, "Klasörü Aç", _open_log_dir, bg=SKY, fg="#0F172A").pack(side="left")
        self._make_btn(foot, "Kapat", dlg.destroy, bg=BORDER).pack(side="right")

    def _on_close(self) -> None:
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
        self.stop_monitoring()
        try:
            self.logger.close()
        except Exception:
            pass
        if self.config_path and self.config_path.exists():
            try:
                save_config(self.config, self.config_path)
            except Exception:
                pass
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()
