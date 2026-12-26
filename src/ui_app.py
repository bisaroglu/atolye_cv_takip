"""Desktop control panel (customtkinter) for Atölye CV Takip."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
from uuid import uuid4

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageTk

from src import theme
from src.alignment import BoardAligner
from src.borrowers import clean_name, is_overdue, remember, units_of, who_has_what
from src.calibrator import run_calibrator
from src.camera import CameraStream
from src.config import AppConfig, load_config, load_stock, load_zones, save_config
from src.detectors import BaseDetector, YOLODetector, create_detector
from src.feedback import CloseUp, FeedbackStore, ShowingRecorder, close_up
from src.hand_panel import HandCard, pick_tool, tool_image
from src.handheld import (
    HAND_NOTE,
    HAND_SCAN_CONF,
    MANUAL_NOTE,
    PHOTO_NOTE,
    QUESTIONS,
    HandheldSession,
    HandPhase,
    HandView,
    StockError,
    TransactionMode,
)
from src.hardware_bridge import HardwareBridge
from src.kiosk import Kiosk
from src.logger import EventLogger
from src.models import (
    BorrowRecord,
    DetectionResult,
    EventType,
    ItemEvent,
    ItemState,
    TrackedItemStatus,
    ZoneSpec,
)
from src.palette import (
    BAD,
    BAD_BG,
    BG,
    EVENT_STYLE,
    HOVER,
    LINE,
    MODE_LABELS,
    MUTED,
    OK,
    OK_BG,
    OUT_BG,
    PANEL,
    RAISED,
    STATE_STYLE,
    TEXT,
    WARN,
    format_duration,
    shorten,
)
from src.paths import (
    CUSTOM_REFERENCE,
    CUSTOM_ZONES,
    DEMO_REFERENCE,
    DEMO_ZONES,
    is_stream_url,
    protect_demo_file,
    read_image,
    resolve_path,
    resolve_source,
    to_project_relative,
    write_image,
)
from src.photo_panel import PhotoCheck, PhotoPanel
from src.settings_dialog import open_settings
from src.sound import UNSURE, SoundPlayer
from src.stock_panel import DirectionBar, PersonBar, open_stock_dialog, unit_text
from src.tool_catalog import CLASS_NAMES, display_name
from src.tracker import InventoryTracker
from src.visualizer import FrameVisualizer

HAND_CARD_HEIGHT = 148
STALL_SEC = 3.0  # live source is reported as disconnected after this long without a frame
NO_SIGNAL_SEC = 6.0  # no first frame for this long: tell the user what to check
EVENTS_MIN_HEIGHT = 170
PHOTO_PANEL_HEIGHT = 290  # room kept for the list of tools below a photo
PHOTO_CONF = 0.4
PHOTO_TYPES = "*.jpg *.jpeg *.png *.bmp *.webp"


def _source_kind(source: Union[str, int]) -> str:
    if isinstance(source, int) or str(source).isdigit():
        return "webcam"
    return "stream" if is_stream_url(source) else "file"


def _source_display(source: Union[str, int]) -> str:
    kind = _source_kind(source)
    if kind == "webcam":
        return f"Webcam {source}"
    s = str(source)
    if kind == "stream":
        # Never show credentials embedded in rtsp://user:pass@host
        scheme, _, rest = s.partition("://")
        host, slash, path = rest.partition("/")
        s = f"{scheme}://{host.rpartition('@')[2]}{slash}{path}"
        return s if len(s) <= 46 else s[:43] + "..."
    return Path(s).name


def _open_questions(views: Sequence[HandView]) -> set:
    return {v.track_id for v in views if v.phase in QUESTIONS}


def _count_out(statuses: Dict[str, TrackedItemStatus]) -> int:
    return sum(len(st.units_out) or st.missing_since is not None for st in statuses.values())


class _ToolRow(ctk.CTkFrame):
    """One tool in the inventory list; widgets are only touched when their value changes."""

    def __init__(
        self,
        parent: ctk.CTkBaseClass,
        name: str,
        picture: Optional[ctk.CTkImage] = None,
        on_click: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(parent, fg_color="transparent", corner_radius=8)
        self.grid_columnconfigure(1, weight=1)
        self._cache: tuple = ()
        self.dot = ctk.CTkFrame(self, width=10, height=10, corner_radius=5, fg_color=LINE)
        if picture is None:
            self.dot.grid(row=0, column=0, rowspan=2, padx=(12, 12))
        else:
            ctk.CTkLabel(self, text="", image=picture).grid(row=0, column=0, rowspan=2, padx=(8, 10), pady=4)
            self.dot.grid(row=0, column=3, rowspan=2, padx=(0, 12))
        theme.label(self, name, 13, bold=True).grid(row=0, column=1, sticky="w", pady=(8, 0))
        self.state = theme.label(self, "", 12, color=MUTED)
        self.state.grid(row=1, column=1, sticky="w", pady=(0, 8))
        self.score = theme.label(self, "", 12, color=MUTED, anchor="e")
        self.score.grid(row=0, column=2, rowspan=2, padx=(8, 12))
        self.bar = ctk.CTkProgressBar(self, height=3, width=64, corner_radius=2, fg_color=LINE, progress_color=WARN)
        if on_click is not None:
            for widget in (self, *self.winfo_children()):
                widget.bind("<Button-1>", lambda _e: on_click())
                widget.configure(cursor="hand2")

    def show(self, dot: str, text: str, text_color: str, score: str, bg: str, progress: Optional[float]) -> None:
        new = (dot, text, text_color, score, bg, progress)
        if new == self._cache:
            return
        self._cache = new
        self.configure(fg_color=bg)
        self.dot.configure(fg_color=dot)
        self.state.configure(text=text, text_color=text_color)
        self.score.configure(text=score)
        if progress is None:
            self.bar.grid_remove()
            self.score.grid()
        else:
            self.score.grid_remove()
            self.bar.grid(row=0, column=2, rowspan=2, padx=(8, 12))
            self.bar.set(progress)


class AtolyeTakipApp:
    """Main window: owns the vision pipeline, its worker thread and all dialogs."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        config_path: Optional[Union[str, Path]] = None,
        auto_start: bool = False,
    ) -> None:
        # config_path is where the last used settings are written; None disables saving
        self.config_path = resolve_path(config_path) if config_path else None
        self.config = config if config is not None else load_config(self.config_path)

        theme.setup()
        tool_image.cache_clear()  # pictures belong to the window they were first shown in
        self.root = ctk.CTk(fg_color=BG)
        self.root.title("Atölye CV Takip")
        self.root.geometry("1380x820")
        self.root.minsize(1100, 680)

        # Shared with the worker thread, guarded by _lock
        self._lock = threading.Lock()
        self._latest_frame_bgr: Optional[np.ndarray] = None
        self._latest_raw_bgr: Optional[np.ndarray] = None
        self._latest_statuses: Dict[str, TrackedItemStatus] = {}
        self._latest_detections: Dict[str, DetectionResult] = {}
        self._latest_fps = 0.0
        self._latest_align = "-"
        self._recent_events: List[ItemEvent] = []
        self._error: Optional[str] = None
        self._stream_finished = False
        self._frame_seq = 0
        self._last_frame_wall = 0.0
        self._measured_at: Optional[datetime] = None  # None until a live frame has been analysed

        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._stream: Optional[CameraStream] = None
        self._running = False
        self._state_note: Optional[tuple] = None

        self.zones: List[ZoneSpec] = []
        self.ref_bgr: Optional[np.ndarray] = None
        self.aligner = BoardAligner(use_aruco=self.config.use_aruco, use_orb_fallback=True)
        self.detector: Optional[BaseDetector] = None
        self.tracker: Optional[InventoryTracker] = None
        self.visualizer = FrameVisualizer(show_scores=False, show_hud=False)
        self.logger = EventLogger(log_dir=self.config.log_dir)
        self.sound = SoundPlayer(self.config.sound)
        self._bridge: Optional[HardwareBridge] = None
        self._connect_display()
        self._kiosk: Optional[Kiosk] = None

        # "Elimdeki alet" mode
        self._hand: Optional[HandheldSession] = None
        self._stock = load_stock(self.config.stock)
        self._direction = TransactionMode.AUTO
        self._board_units: Dict[str, BorrowRecord] = {}  # board modes: who took the missing tools
        self._hand_view: Optional[HandView] = None  # the tool that needs attention most
        self._hand_views: List[HandView] = []  # every tool in view
        self._selected = 0  # the one the user clicked instead
        self.feedback = FeedbackStore(self.config.feedback_dir)
        self._recorder = ShowingRecorder()
        self._saved: Tuple[Optional[ItemEvent], List[Path]] = (None, [])  # pictures of the last correction
        self._hand_last: Optional[ItemEvent] = None
        self._hand_loading = False
        self._waiting_since = 0.0  # when the current source was opened
        self._hand_clock = (0.0, time.perf_counter())  # (session time, wall time) of the last update

        self._still: Optional[PhotoCheck] = None  # photo on the canvas instead of the camera
        self._still_done: Optional[tuple] = None  # (photo, error) handed over by the analysis thread
        self._still_size = (0, 0)
        self._still_thread: Optional[threading.Thread] = None
        self._model_lock = threading.Lock()

        self._photo: Optional[ImageTk.PhotoImage] = None
        self._drawn: tuple = ()
        self._events_key = ""
        self._rows: Dict[str, _ToolRow] = {}
        self._row_order: List[str] = []
        self._strip_key: tuple = ()
        self._after_id: Optional[str] = None

        theme.style_tables(self.root)
        self._build_ui()
        self._load_pipeline_assets()
        self._load_initial_events()
        self._render_idle_preview()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<F11>", lambda _e: self._open_kiosk())
        self._ui_tick()

        if auto_start:
            self.root.after(250, self.start_monitoring)

    @property
    def _hand_mode(self) -> bool:
        return self.config.detector_mode == "hand"

    # --- Layout --------------------------------------------------------------

    def _build_ui(self) -> None:
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_rowconfigure(0, weight=1)
        self._build_sidebar()

        main = ctk.CTkFrame(self.root, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew", padx=20, pady=(16, 20))
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(1, weight=1)
        self._build_header(main)
        self._build_center(main)
        self._build_inventory(main)

    def _build_sidebar(self) -> None:
        side = ctk.CTkFrame(self.root, width=236, corner_radius=0, fg_color=PANEL)
        side.grid(row=0, column=0, sticky="ns")
        side.grid_propagate(False)
        side.pack_propagate(False)

        ctk.CTkLabel(
            side,
            text="  Atölye CV Takip",
            image=theme.icon("marker", TEXT, 26),
            compound="left",
            font=theme.font(16, True),
            text_color=TEXT,
        ).pack(anchor="w", padx=18, pady=(22, 18))

        def section(title: str, parent: Optional[ctk.CTkFrame] = None) -> None:
            theme.label(parent or side, title, 12, color=MUTED).pack(anchor="w", padx=20, pady=(16, 6))

        def item(
            text: str, icon: str, command: Callable[[], None], parent: Optional[ctk.CTkFrame] = None
        ) -> ctk.CTkButton:
            btn = theme.button(parent or side, text, command, "ghost", icon=icon, anchor="w")
            btn.pack(fill="x", padx=12, pady=1)
            return btn

        section("Görüntü kaynağı")
        self.source_btns = {
            "file": item("Video dosyası", "film", self._choose_video),
            "webcam": item("Webcam", "webcam", self._use_webcam),
            "stream": item("Telefon / IP kamera", "phone", self._choose_ip_stream),
        }

        section("Algılama modu")
        self.mode_menu = ctk.CTkOptionMenu(
            side,
            values=list(MODE_LABELS.values()),
            command=self._on_mode_changed,
            height=36,
            corner_radius=8,
            fg_color=RAISED,
            button_color=RAISED,
            button_hover_color=HOVER,
            text_color=TEXT,
            dropdown_fg_color=RAISED,
            dropdown_hover_color=HOVER,
            dropdown_text_color=TEXT,
            font=theme.font(13),
            dropdown_font=theme.font(13),
        )
        self.mode_menu.pack(fill="x", padx=16)

        # Only the tools of the active mode are shown here
        self.mode_tools = ctk.CTkFrame(side, fg_color="transparent")
        self.mode_tools.pack(fill="x")
        self.board_tools = ctk.CTkFrame(self.mode_tools, fg_color="transparent")
        section("Pano ayarı", self.board_tools)
        item("Referans al", "target", self._capture_reference, self.board_tools)
        item("Bölgeleri düzenle", "zones", self._open_calibrator, self.board_tools)
        self.hand_tools = ctk.CTkFrame(self.mode_tools, fg_color="transparent")
        section("Elimdeki alet", self.hand_tools)
        item("Elle kaydet", "plus", self._hand_pick, self.hand_tools)
        item("Fotoğrafta dene", "photo", self._try_photo, self.hand_tools)
        item("Arka planı yenile", "refresh", self._relearn_background, self.hand_tools)

        section("Kayıtlar")
        item("Gün sonu özeti", "report", self._open_summary_modal)
        item("Kayıt klasörünü aç", "folder", self._open_log_dir)
        item("Ayarlar", "sliders", self._open_settings)

    def _build_header(self, main: ctk.CTkFrame) -> None:
        header = ctk.CTkFrame(main, fg_color="transparent")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 16))
        header.grid_columnconfigure(0, weight=1)

        self.title_lbl = theme.label(header, "", 20, bold=True)
        self.title_lbl.grid(row=0, column=0, sticky="w")
        self.status_lbl = theme.label(header, "", 13, color=MUTED)
        self.status_lbl.grid(row=1, column=0, sticky="w")

        theme.button(header, "Kontrol et", self._open_check_modal, "secondary", icon="check", width=124, height=40).grid(
            row=0, column=1, rowspan=2, padx=(0, 10)
        )
        self.btn_toggle = theme.button(
            header, "Başlat", self.toggle_monitoring, "primary", icon="play", width=124, height=40
        )
        self.btn_toggle.grid(row=0, column=2, rowspan=2)

    def _build_center(self, main: ctk.CTkFrame) -> None:
        center = ctk.CTkFrame(main, fg_color="transparent")
        center.grid(row=1, column=0, sticky="nsew", padx=(0, 16))
        center.grid_columnconfigure(0, weight=1)
        center.grid_rowconfigure(2, weight=1)
        center.grid_propagate(False)
        self._center = center

        video = theme.panel(center)
        video.grid(row=0, column=0, sticky="nsew")
        video.grid_columnconfigure(0, weight=1)
        video.grid_rowconfigure(0, weight=1)
        self.video_canvas = tk.Canvas(video, bg=PANEL, highlightthickness=0, width=1, height=1)
        self.video_canvas.grid(row=0, column=0, sticky="nsew", padx=8, pady=(8, 0))
        self.video_canvas.bind("<Configure>", self._on_canvas_resized)
        self.info_lbl = theme.label(video, "", 12, color=MUTED)
        self.info_lbl.grid(row=1, column=0, sticky="ew", padx=14, pady=6)
        center.bind("<Configure>", self._fit_video_height)

        self.hand_card = HandCard(
            center, self._hand_choose, self._hand_undo, self._hand_correct, self._hand_pick, self._hand_answer,
            self._select_tool,
        )

        self.photo_panel = PhotoPanel(
            center, self._photo_record, self._photo_undo, self._photo_correct, self._close_photo
        )

        events = theme.panel(center)
        self._events_panel = events
        events.grid(row=2, column=0, sticky="nsew", pady=(16, 0))
        events.grid_columnconfigure(0, weight=1)
        events.grid_rowconfigure(1, weight=1)
        events.grid_propagate(False)
        theme.label(events, "Son olaylar", 14, bold=True).grid(row=0, column=0, sticky="w", padx=16, pady=(12, 4))
        self.csv_lbl = theme.label(events, "", 12, color=WARN)
        self.csv_lbl.grid(row=0, column=0, sticky="e", padx=16, pady=(12, 4))

        self.events_tree = ttk.Treeview(
            events, columns=("time", "item", "event", "person", "duration"), show="tree", style="App.Treeview", selectmode="none"
        )
        scale = theme.window_scale(self.root)
        # In a narrow window the tool name keeps its room and the duration at the end is cut off first
        for col, width, least in (("time", 88, 88), ("item", 170, 150), ("event", 96, 96), ("person", 130, 80), ("duration", 130, 130)):
            self.events_tree.column(
                col, width=int(width * scale), minwidth=int(least * scale), stretch=least < width, anchor="w"
            )
        self.events_tree.column("#0", width=int(24 * scale), minwidth=20, stretch=False)
        self._dots = {color: ImageTk.PhotoImage(theme.dot_image(color, int(9 * scale)), master=self.root)
                      for color in (OK, WARN, BAD)}
        self.events_tree.grid(row=1, column=0, sticky="nsew", padx=(12, 0), pady=(0, 10))
        scroll = ctk.CTkScrollbar(
            events, command=self.events_tree.yview, fg_color=PANEL, button_color=LINE, button_hover_color=HOVER
        )
        scroll.grid(row=1, column=1, sticky="ns", padx=(0, 4), pady=(0, 10))
        self.events_tree.configure(yscrollcommand=scroll.set)
        self.events_empty = theme.label(
            events, "Henüz olay yok. Alınan ve geri konan aletler burada listelenir.", 13, color=MUTED
        )

    def _build_inventory(self, main: ctk.CTkFrame) -> None:
        column = ctk.CTkFrame(main, width=340, fg_color="transparent")
        column.grid(row=1, column=1, sticky="ns")
        column.grid_propagate(False)
        column.grid_columnconfigure(0, weight=1)
        column.grid_rowconfigure(1, weight=1)
        self.transaction = theme.panel(column)
        self.transaction.grid(row=0, column=0, sticky="ew", pady=(0, 16))
        self.person_bar = PersonBar(self.transaction, self._set_borrower, self._remember_borrower)
        self.person_bar.pack(fill="x", padx=14, pady=(10, 14))
        self.person_bar.show(self.config.borrower, self.config.recent_borrowers)
        self.direction_bar = DirectionBar(self.transaction, self._set_direction)

        inv = theme.panel(column)
        inv.grid(row=1, column=0, sticky="nsew")
        inv.grid_columnconfigure(0, weight=1)
        inv.grid_rowconfigure(3, weight=1)

        self.count_lbl = theme.label(inv, "", 34, bold=True)
        self.count_lbl.grid(row=0, column=0, sticky="w", padx=18, pady=(14, 0))
        self.count_sub = theme.label(inv, "", 13, color=MUTED)
        self.count_sub.grid(row=1, column=0, sticky="w", padx=18)
        # One segment per tool, coloured by its state: the board at a glance
        self.strip = tk.Canvas(inv, bg=PANEL, highlightthickness=0, height=10)
        self.strip.grid(row=2, column=0, sticky="ew", padx=18, pady=(12, 10))
        self.strip.bind("<Configure>", lambda _e: self._draw_strip())

        self.tool_list = ctk.CTkScrollableFrame(
            inv, fg_color="transparent", scrollbar_button_color=LINE, scrollbar_button_hover_color=HOVER
        )
        self.tool_list.grid(row=3, column=0, sticky="nsew", padx=(8, 4), pady=(0, 10))
        self.tool_list.grid_columnconfigure(0, weight=1)

    def _fit_video_height(self, _event: Optional[tk.Event] = None) -> None:
        """Give the video exactly the height its aspect ratio needs; events take the rest."""
        w, h = self._center.winfo_width(), self._center.winfo_height()
        if w < 50 or h < 50:
            return
        frame = self._latest_frame_bgr
        aspect = frame.shape[0] / frame.shape[1] if frame is not None else 9 / 16
        scale = theme.window_scale(self.root)
        wanted = int((w - 16 * scale) * aspect + 42 * scale)
        below = EVENTS_MIN_HEIGHT + (HAND_CARD_HEIGHT if self._hand_mode else 0)
        if self._still is not None:
            below = PHOTO_PANEL_HEIGHT
        tk.Frame.grid_rowconfigure(self._center, 0, minsize=max(120, min(wanted, h - int(below * scale))))

    # --- Pipeline ------------------------------------------------------------

    def _load_pipeline_assets(self) -> None:
        self._close_photo()
        self._show_mode_widgets()
        if self._hand_mode:
            self._load_hand_assets()
            return
        self.zones, meta = [], {}
        zones_path = resolve_path(self.config.zones_path)
        if zones_path.is_file():
            try:
                self.zones, meta = load_zones(zones_path)
            except Exception as exc:
                messagebox.showwarning("Bölge dosyası", f"Bölgeler yüklenemedi:\n{exc}", parent=self.root)
        else:
            messagebox.showwarning("Bölge dosyası", f"Bölge dosyası bulunamadı:\n{zones_path}", parent=self.root)

        self.ref_bgr = read_image(resolve_path(self.config.reference_path))
        if self.ref_bgr is None and meta.get("reference_image"):
            self.ref_bgr = read_image(resolve_path(meta["reference_image"]))

        self.aligner = BoardAligner(
            use_aruco=bool(self.config.use_aruco and meta.get("aruco_enabled", True)), use_orb_fallback=True
        )
        if self.ref_bgr is not None:
            self.aligner.set_reference(self.ref_bgr)

        mode = self.config.detector_mode
        try:
            self.detector = create_detector(mode, self.zones, self.ref_bgr, self.config.yolo_weights)
        except Exception as exc:
            reason = (
                'YOLO için ultralytics paketi gerekli:\npip install "ultralytics>=8.3.0"'
                if isinstance(exc, ImportError)
                else str(exc)
            )
            messagebox.showwarning(
                "Mod başlatılamadı",
                f"{MODE_LABELS.get(mode, mode)} açılamadı, ROI modu kullanılacak.\n\n{reason}",
                parent=self.root,
            )
            self.config.detector_mode = "roi"
            self.detector = create_detector("roi", self.zones, self.ref_bgr)

        self._reset_tracker()
        self.mode_menu.set(MODE_LABELS.get(self.config.detector_mode, self.config.detector_mode))
        self._rebuild_rows()
        self._show_source()

    def _show_mode_widgets(self) -> None:
        if self._hand_mode:
            self.board_tools.pack_forget()
            self.hand_tools.pack(fill="x")
            self.hand_card.grid(row=1, column=0, sticky="ew", pady=(16, 0))
            self.direction_bar.pack(fill="x", padx=14, pady=(0, 14))
        else:
            self.hand_tools.pack_forget()
            self.board_tools.pack(fill="x")
            self.hand_card.grid_remove()
            self.direction_bar.pack_forget()
        self.mode_menu.set(MODE_LABELS.get(self.config.detector_mode, self.config.detector_mode))

    def _load_hand_assets(self) -> None:
        """No board and no reference: the only state is which tools were taken out."""
        self.zones, self.ref_bgr, self.tracker, self.detector = [], None, None, None
        self._hand_last = None
        self._hand = self._new_session(self.logger.get_open_borrows(HAND_NOTE))
        self._hand_view, self._hand_views = None, []
        with self._lock:
            self._latest_statuses = self._hand_statuses()
            self._latest_detections = {}
            self._latest_frame_bgr = self._latest_raw_bgr = None
            self._frame_seq += 1
            self._measured_at = datetime.now()
        self._rebuild_rows()
        self._show_source()

    def _new_session(self, borrowed: List[BorrowRecord]) -> HandheldSession:
        return HandheldSession(borrowed, stock=self._stock, mode=self._direction, borrower=self.config.borrower)

    def _hand_statuses(self) -> Dict[str, TrackedItemStatus]:
        """The tool list in the same form the board modes use, so reports and checks work for both."""
        statuses = {}
        for cls in CLASS_NAMES:
            out = self._hand.units_out(cls) if self._hand is not None else []
            statuses[cls] = TrackedItemStatus(
                item_id=cls,
                name=display_name(cls),
                bbox=(0, 0, 1, 1),
                state=ItemState.MISSING if out else ItemState.PRESENT,
                confidence=1.0,
                missing_since=out[0].taken_at if out else None,
                stock_count=self._stock.get(cls, 1),
                units_out=out,
            )
        return statuses

    def _reset_tracker(self) -> None:
        if self._hand_mode:
            return
        self.tracker = InventoryTracker(
            zones=self.zones,
            missing_confirm_sec=self.config.missing_confirm_sec,
            return_confirm_sec=self.config.return_confirm_sec,
        )
        with self._lock:
            self._board_units = {}
            self._latest_statuses = self.tracker.get_all_statuses()
            self._latest_detections = {}
            self._measured_at = None

    def _load_initial_events(self) -> None:
        try:
            self._recent_events = self.logger.get_recent_events(limit=60)
        except Exception as exc:
            self._error = f"Geçmiş olaylar okunamadı: {exc}"

    def _render_idle_preview(self) -> None:
        if self.ref_bgr is None:
            return
        frame = self.visualizer.render(self.ref_bgr, statuses=dict(self._latest_statuses), idle=True)
        with self._lock:
            self._latest_raw_bgr = None
            self._latest_frame_bgr = frame
            self._frame_seq += 1
        self._fit_video_height()
        self._redraw_canvas()

    def toggle_monitoring(self) -> None:
        if self._running:
            self.stop_monitoring()
        else:
            self.start_monitoring()

    def start_monitoring(self) -> None:
        if self._running:
            return
        if not self.zones and self.config.detector_mode not in ("yolo_free", "hand"):
            messagebox.showwarning(
                "Bölge tanımlı değil",
                "İzlemeden önce soldaki 'Bölgeleri düzenle' ile aletlerin yerlerini çizin.",
                parent=self.root,
            )
            return
        source = resolve_source(self.config.source)
        if _source_kind(source) == "file" and not Path(str(source)).is_file():
            self._set_note("Video dosyası bulunamadı", BAD)
            messagebox.showerror("Kaynak bulunamadı", f"Video dosyası bulunamadı:\n{source}", parent=self.root)
            return

        self._close_photo()
        self._reset_tracker()
        self._stop_event = threading.Event()
        with self._lock:
            self._stream_finished = False
            self._error = None
            self._last_frame_wall = 0.0
        self._state_note = None
        self._waiting_since = time.monotonic()
        self._running = True
        if self._hand_mode:
            self._relearn_background()
        self.btn_toggle.configure(text="Durdur", image=theme.icon("stop", "#FFB3B5"), fg_color=BAD_BG,
                                  hover_color="#4C262A", text_color="#FFB3B5")
        self._worker_thread = threading.Thread(target=self._process_loop, args=(source, self._stop_event), daemon=True)
        self._worker_thread.start()

    def stop_monitoring(self, note: str = "Durduruldu") -> None:
        if self._worker_thread is None:
            return
        self._stop_event.set()
        self._running = False
        self._worker_thread.join(timeout=1.5)
        self._worker_thread = None
        self.btn_toggle.configure(text="Başlat", image=theme.icon("play", BG), fg_color=TEXT,
                                  hover_color="#D5D9DC", text_color=BG)
        self._set_note(note, MUTED)

    def _process_loop(self, source: Union[str, int], stop: threading.Event) -> None:
        stream = CameraStream(
            source=source, target_fps=self.config.target_fps, loop_video=self.config.loop_video, realtime_file=True
        )
        self._stream = stream
        try:
            if self._hand_mode:
                self._read_hand_frames(stream, stop)
            else:
                stream.start()
                self._read_frames(stream, stop)
        except Exception as exc:
            with self._lock:
                self._error = f"İzleme durdu: {exc}"
                self._stream_finished = not stop.is_set()
        finally:
            stream.stop()

    def _read_frames(self, stream: CameraStream, stop: threading.Event) -> None:
        free_mode = self.config.detector_mode == "yolo_free"
        src_label = _source_display(self.config.source)
        prev_t = time.perf_counter()
        fps_ema = 0.0
        base_dt = datetime.now()
        last_ts = -1.0

        while not stop.is_set():
            ok, frame_bgr, ts_sec = stream.read()
            if not ok or frame_bgr is None:
                stats = stream.get_stats()
                if stats.is_file and not self.config.loop_video and stats.frame_count > 0:
                    with self._lock:
                        self._stream_finished = True
                    return
                time.sleep(0.02)
                continue

            if abs(ts_sec - last_ts) < 1e-6 and fps_ema > 0:  # same frame as last time
                time.sleep(0.01)
                continue
            last_ts = ts_sec

            t_now = time.perf_counter()
            inst_fps = min(120.0, 1.0 / max(1e-3, t_now - prev_t))
            prev_t = t_now
            fps_ema = inst_fps if fps_ema == 0.0 else 0.8 * fps_ema + 0.2 * inst_fps

            aligned_frame, was_aligned, method = frame_bgr, False, "none"
            if self.ref_bgr is not None and not free_mode:
                aligned_frame, was_aligned, method = self.aligner.align(frame_bgr)

            detections: Dict[str, DetectionResult] = {}
            raw_dets = None
            statuses: Dict[str, TrackedItemStatus] = {}
            events: List[ItemEvent] = []
            error: Optional[str] = None
            now_dt = datetime.now()
            if stream.is_file:
                now_dt = datetime.fromtimestamp(base_dt.timestamp() + max(0.0, float(ts_sec)))

            if self.detector is not None and self.tracker is not None:
                try:
                    detections = self.detector.detect(aligned_frame)
                    raw_dets = getattr(self.detector, "last_raw_detections", None)
                    statuses, events = self.tracker.update(detections, now=now_dt)
                    self._add_borrowers(statuses, events)
                except Exception as exc:
                    error = f"Algılama hatası: {exc}"
            if events:
                try:
                    self.logger.log_events(events)
                except Exception as exc:
                    error = f"Olay kaydedilemedi: {exc}"

            rendered = self.visualizer.render(
                aligned_frame,
                statuses=statuses,
                detections=detections,
                source_label=src_label,
                now=now_dt,
                raw_detections=raw_dets if free_mode else None,
            )

            if stop.is_set():
                return
            with self._lock:
                self._latest_raw_bgr = frame_bgr
                self._latest_frame_bgr = rendered
                self._frame_seq += 1
                self._last_frame_wall = time.monotonic()
                if statuses:
                    self._latest_statuses = dict(statuses)
                    self._latest_detections = dict(detections)
                    self._measured_at = now_dt
                self._latest_fps = fps_ema
                self._announce(events)
                self._latest_align = ("ArUco" if "aruco" in method.lower() else "ORB") if was_aligned else "yok"
                if error:
                    self._error = error
                if events:
                    self._recent_events = (list(reversed(events)) + self._recent_events)[:100]

            # Pace the loop so Tk stays responsive
            sleep_for = 1.0 / max(1.0, self.config.target_fps) - (time.perf_counter() - t_now)
            if sleep_for > 0.002:
                time.sleep(min(sleep_for, 0.05))

    def _add_borrowers(self, statuses: Dict[str, TrackedItemStatus], events: List[ItemEvent]) -> None:
        """Board modes: a tool taken now goes to the selected person, a returned one comes from whoever took it."""
        for ev in events:
            if ev.event_type == EventType.TAKEN:
                unit = BorrowRecord(uuid4().hex[:12], ev.item_id, ev.timestamp, self.config.borrower)
                self._board_units[ev.item_id] = unit
            else:
                unit = self._board_units.pop(ev.item_id, None)
            if unit is not None:
                ev.borrower, ev.record_id = unit.borrower, unit.record_id
        for item_id, unit in self._board_units.items():
            if item_id in statuses:
                statuses[item_id].units_out = [unit]

    # --- "Elimdeki alet" -------------------------------------------------------

    def _load_hand_detector(self) -> YOLODetector:
        with self._model_lock:
            if not isinstance(self.detector, YOLODetector):
                self._hand_loading = True
                try:
                    detector = YOLODetector(
                        weights_path=self.config.yolo_weights,
                        free_placement=True,
                        none_veto_thresh=self.config.none_veto_thresh,
                        min_margin_over_none=self.config.min_margin_over_none,
                        runtime=self.config.runtime,
                    )
                    detector.scan(np.zeros((360, 640, 3), np.uint8))  # the first run is slow, get it over with
                    self.detector = detector
                except ImportError as exc:
                    raise RuntimeError("ultralytics kurulu değil. Çalıştırın: pip install -r requirements.txt") from exc
                finally:
                    self._hand_loading = False
            return self.detector

    def _read_hand_frames(self, stream: CameraStream, stop: threading.Event) -> None:
        """Show every camera frame; recognition runs beside it on the newest one."""
        detector = self._load_hand_detector()
        self._waiting_since = time.monotonic()
        if stop.is_set():
            return
        stream.start()
        newest: Dict[str, object] = {}
        fresh = threading.Event()
        recogniser = threading.Thread(target=self._recognise_loop, args=(detector, newest, fresh, stop), daemon=True)
        recogniser.start()
        mirror = _source_kind(self.config.source) == "webcam"  # people expect to see themselves mirrored
        base_dt, last_ts, started = datetime.now(), -1.0, time.perf_counter()
        try:
            while not stop.is_set():
                ok, frame, ts = stream.read()
                if not ok or frame is None:
                    stats = stream.get_stats()
                    if stats.is_file and not self.config.loop_video and stats.frame_count > 0:
                        with self._lock:
                            self._stream_finished = True
                        return
                    time.sleep(0.02)
                    continue
                if abs(ts - last_ts) < 1e-6:
                    time.sleep(0.005)
                    continue
                last_ts = ts
                t = float(ts) if stream.is_file else time.perf_counter() - started
                now = datetime.fromtimestamp(base_dt.timestamp() + t) if stream.is_file else datetime.now()
                newest["frame"] = (frame, t, now)
                fresh.set()
                with self._lock:
                    views = self._hand_views
                rendered = self.visualizer.render_hand(frame, views, mirror)
                with self._lock:
                    self._latest_raw_bgr, self._latest_frame_bgr = frame, rendered
                    self._frame_seq += 1
                    self._last_frame_wall = time.monotonic()
                time.sleep(0.004)
        finally:
            stop.set()
            fresh.set()
            recogniser.join(timeout=2.0)

    def _recognise_loop(
        self, detector: YOLODetector, newest: Dict[str, object], fresh: threading.Event, stop: threading.Event
    ) -> None:
        fps = 0.0
        while True:
            fresh.wait()
            fresh.clear()
            if stop.is_set():
                return
            frame, t, now = newest["frame"]  # type: ignore[misc]
            began = time.perf_counter()
            try:
                with self._lock:
                    resting = self._hand.background_boxes if self._hand is not None else []
                found = detector.scan(frame, conf=HAND_SCAN_CONF, alternatives=True, background=resting, t=t)
                with self._lock:
                    if self._hand is None:
                        return
                    asked = _open_questions(self._hand.views)
                    events = self._hand.update(found, t, now)
                    if _open_questions(self._hand.views) - asked:
                        self.sound.play(UNSURE)
                    self._recorder.watch(frame, self._hand, found, detector.last_boxes, events, t)
                    self._take_hand_views()
                    self._hand_clock = (t, time.perf_counter())
                    self._record_hand_events(events)
            except Exception as exc:
                with self._lock:
                    self._error = f"Algılama hatası: {exc}"
            rate = 1.0 / max(1e-3, time.perf_counter() - began)
            fps = 0.8 * fps + 0.2 * rate if fps else rate
            self._latest_fps = fps

    def _record_hand_events(self, events: List[ItemEvent]) -> None:
        """Log events and refresh the tool list. The caller holds the lock."""
        if not events:
            return
        self._hand_last = events[-1]
        self._recent_events = (list(reversed(events)) + self._recent_events)[:100]
        self._latest_statuses = self._hand_statuses()
        self._announce(events)
        self.logger.log_events(events)

    def _announce(self, events: List[ItemEvent]) -> None:
        """Tone and external display. The tool list already has to show the new state."""
        if events:
            self.sound.play(events[-1].event_type.value)
        if self._bridge is not None:
            for ev in events:
                self._bridge.show(_count_out(self._latest_statuses), ev.item_name, ev.event_type.value)

    def _connect_display(self) -> None:
        """Start, stop or move the link to the external display, as the settings say."""
        port = self.config.serial_port
        if self._bridge is not None and self._bridge.port != port:
            self._bridge.close()
            self._bridge = None
        if port and self._bridge is None:
            self._bridge = HardwareBridge(port)

    def _hand_now(self) -> float:
        """Current time on the clock the session was fed with."""
        t, wall = self._hand_clock
        return t + (time.perf_counter() - wall)

    def _take_hand_views(self) -> None:
        """Copy what the session wants to show. The caller holds the lock."""
        if self._hand is not None:
            self._hand_view, self._hand_views = self._hand.view, self._hand.views

    def _select_tool(self, track_id: int) -> None:
        """Show another tool on the card; a second click goes back to the one that needs attention most."""
        self._selected = 0 if track_id == self._selected else track_id

    def _hand_choose(self, class_id: str, track_id: Optional[int] = None) -> None:
        """The answer to "Emin değilim"."""
        with self._lock:
            views = self._recorder.of_question(track_id)
        self._correct_to(class_id, "emin değildi", views, track_id=track_id)

    def _correct_to(
        self, class_id: str, reason: str, views: List[CloseUp], logged_as: Optional[str] = None,
        track_id: Optional[int] = None,
    ) -> None:
        """The user says which tool it is: log it and keep the pictures for training."""
        try:
            with self._lock:
                if self._hand is None:
                    return
                event = self._hand.choose(class_id, self._hand_now(), datetime.now().replace(microsecond=0), track_id)
                self._take_hand_views()
                self._record_hand_events([event] if event else [])
        except Exception as exc:
            messagebox.showerror("Kaydedilemedi", str(exc), parent=self.root)
            return
        paths = self._keep_pictures(class_id, views, reason, logged_as)
        if event is not None:
            with self._lock:
                self._recorder.remember(event, views)
            self._saved = (event, paths)

    def _keep_pictures(
        self, class_id: str, views: List[CloseUp], reason: str, logged_as: Optional[str] = None
    ) -> List[Path]:
        if not views or not self.config.save_feedback:
            return []
        return self.feedback.save(class_id, views, reason, logged_as)

    def _hand_answer(self, kind: Optional[EventType], track_id: Optional[int] = None) -> None:
        """The user says whether the tool on the card goes out or comes back; None logs nothing."""
        try:
            with self._lock:
                if self._hand is None:
                    return
                event = self._hand.answer(kind, datetime.now().replace(microsecond=0), track_id)
                self._take_hand_views()
                self._record_hand_events([event] if event else [])
        except Exception as exc:
            messagebox.showerror("Kaydedilemedi", str(exc), parent=self.root)

    def _hand_record(self, class_id: str, kind: EventType, note: str = MANUAL_NOTE, **details: Any) -> Optional[ItemEvent]:
        """Log one unit from a button. None if the stock did not allow it."""
        try:
            with self._lock:
                if self._hand is None:
                    return None
                event = self._hand.record(class_id, kind, datetime.now().replace(microsecond=0), note, **details)
                self._record_hand_events([event])
            return event
        except StockError as exc:
            messagebox.showinfo("Kaydedilmedi", str(exc), parent=self.root)
        except Exception as exc:
            messagebox.showerror("Kaydedilemedi", str(exc), parent=self.root)
        return None

    def _set_direction(self, mode: TransactionMode) -> None:
        self._direction = mode
        with self._lock:
            if self._hand is not None:
                self._hand.mode = mode

    def _set_borrower(self, name: str) -> None:
        """Called on every key, so the name counts even if Enter was never pressed."""
        self.config.borrower = clean_name(name, self.config.recent_borrowers)
        with self._lock:
            if self._hand is not None:
                self._hand.borrower = self.config.borrower

    def _remember_borrower(self) -> None:
        recent = remember(self.config.borrower, self.config.recent_borrowers)
        self.person_bar.show(self.config.borrower, recent)
        if recent != self.config.recent_borrowers:
            self.config.recent_borrowers = recent
        self._save_settings()

    def _open_settings(self) -> None:
        def save() -> None:
            self.sound.enabled = self.config.sound
            self._connect_display()
            self._save_settings()

        bridge = self._bridge
        display = "" if bridge is None else "Şu an bağlı." if bridge.connected else f"Bağlı değil: {bridge.problem or 'deneniyor'}"
        open_settings(self.root, self.config, sum(self.feedback.count().values()), display, save)

    def _set_stock(self, class_id: str, count: int) -> None:
        shipped = load_stock()
        if count == shipped[class_id]:
            self.config.stock.pop(class_id, None)
        else:
            self.config.stock[class_id] = count
        with self._lock:
            self._stock = load_stock(self.config.stock)
            if self._hand is not None:
                self._hand.stock = self._stock
            self._latest_statuses = self._hand_statuses()
        self._save_settings()

    def _open_stock(self, class_id: str) -> None:
        open_stock_dialog(
            self.root,
            lambda: self._latest_statuses[class_id],
            lambda count: self._set_stock(class_id, count),
            lambda: self._hand_record(class_id, EventType.TAKEN) is not None,
            lambda unit: self._hand_record(class_id, EventType.RETURNED, record_id=unit.record_id) is not None,
        )

    def _hand_undo(self, event: Optional[ItemEvent] = None) -> bool:
        return self._undo_event(event or self._hand_last)

    def _undo_event(self, event: Optional[ItemEvent]) -> bool:
        with self._lock:
            if event is None or self._hand is None:
                return False
            self._hand.undo(event)
            if self._hand_last is event:
                self._hand_last = None
            self._recent_events = [e for e in self._recent_events if e is not event]
            self._latest_statuses = self._hand_statuses()
            self._take_hand_views()
        if self._saved[0] is event:  # the user named the tool and takes that back: do not learn it
            self.feedback.discard(self._saved[1])
            self._saved = (None, [])
        try:
            self.logger.delete_event(event)
        except Exception as exc:
            messagebox.showerror("Kayıt silinemedi", str(exc), parent=self.root)
        return True

    def _hand_correct(self, track_id: Optional[int] = None, event: Optional[ItemEvent] = None) -> None:
        with self._lock:
            asked = track_id or (self._hand_view.track_id if self._hand_view and event is None else 0)
            view = next((v for v in self._hand_views if asked and v.track_id == asked), None)
            wrong = event or self._hand_last
            views, shown = self._recorder.of_question(track_id), self._recorder.of_event(wrong)
        if view is not None and view.phase == HandPhase.DIRECTION:  # nothing is logged yet
            pick_tool(self.root, "Doğru aleti seçin", "Seçtiğiniz alet kaydedilir.",
                      lambda class_id: self._correct_to(class_id, "yanlış alet", views, view.class_id, view.track_id))
            return

        def replace(class_id: str) -> None:
            if any(e is wrong for e in self._recent_events) and class_id != wrong.item_id:
                with self._lock:
                    tool = self._hand.track_of(wrong) if self._hand is not None else None
                self._undo_event(wrong)
                self._correct_to(class_id, "yanlış alet", shown, wrong.item_id, tool or 0)

        if wrong is not None:
            pick_tool(self.root, "Doğru aleti seçin", f"'{wrong.item_name}' kaydı silinir.", replace)

    def _hand_pick(self, track_id: Optional[int] = None) -> None:
        with self._lock:  # now, not after the list has been searched
            views = self._recorder.of_question(track_id) if track_id else self._recorder.in_view()
            view = self._hand_view
            if not track_id and view is not None and view.phase in (HandPhase.LOOKING, HandPhase.UNSURE):
                track_id = view.track_id
        pick_tool(self.root, "Elinizdeki alet hangisi?", "Seçtiğiniz alet kaydedilir.",
                  lambda class_id: self._correct_to(class_id, "elle kaydedildi", views, track_id=track_id or 0))

    def _relearn_background(self) -> None:
        with self._lock:
            self._hand = self._new_session(self._hand.borrowed if self._hand is not None else [])
            self._recorder = ShowingRecorder()
            self._hand_view, self._hand_views = None, []

    def _try_photo(self) -> None:
        """Recognise tools on a photo; the user decides below it what is logged."""
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Fotoğraf seç",
            initialdir=str(resolve_path("data/mta_dataset_raw/images")),
            filetypes=[("Fotoğraflar", PHOTO_TYPES), ("Tüm dosyalar", "*.*")],
        )
        if path:
            self._show_photo(path)

    def _show_photo(self, path: str) -> None:
        self.stop_monitoring()
        image = read_image(Path(path))
        if image is None:
            messagebox.showerror("Fotoğraf açılamadı", path, parent=self.root)
            return
        photo = PhotoCheck(Path(path).name, image, [])
        self._still, self._hand_view, self._hand_views = photo, None, []
        self._set_note(f"{photo.name} inceleniyor…", WARN)
        self._draw_photo()

        def analyse() -> None:
            error = None
            try:
                photo.found = self._load_hand_detector().scan(image, conf=PHOTO_CONF)
            except Exception as exc:
                error = str(exc)
            with self._lock:
                self._still_done = (photo, error)

        self._still_thread = threading.Thread(target=analyse, daemon=True)
        self._still_thread.start()

    def _photo_analysed(self, photo: PhotoCheck, error: Optional[str]) -> None:
        if photo is not self._still:  # closed in the meantime
            return
        if error is not None:
            self._close_photo()
            messagebox.showerror("Fotoğraf incelenemedi", error, parent=self.root)
            return
        self.hand_card.grid_remove()
        self._events_panel.grid_remove()
        self.photo_panel.open(photo)
        self.photo_panel.grid(row=1, column=0, rowspan=2, sticky="nsew", pady=(16, 0))
        self._set_note(photo.name)
        self._draw_photo()

    def _draw_photo(self) -> None:
        """Render the photo with labels that are readable at the size it is shown."""
        if self._still is None:
            return
        self._fit_video_height()
        self.root.update_idletasks()
        image = self._still.image
        self._still_size = (self.video_canvas.winfo_width(), self.video_canvas.winfo_height())
        self.visualizer.fit_text((image.shape[1], image.shape[0]), self._still_size, theme.window_scale(self.root))
        rendered = self.visualizer.render(image, statuses={}, raw_detections=self._still.found)
        with self._lock:
            self._latest_frame_bgr = rendered
            self._frame_seq += 1
        self._redraw_canvas()

    def _on_canvas_resized(self, _event: tk.Event) -> None:
        self._redraw_canvas()
        size = (self.video_canvas.winfo_width(), self.video_canvas.winfo_height())
        if self._still is not None and size != self._still_size:
            self._still_size = size
            self.root.after(150, lambda: self._still_size == size and self._draw_photo())

    def _photo_record(self, row: int, kind: EventType) -> None:
        photo = self._still
        if photo is None or row in photo.logged:
            return
        det = photo.found[row]
        event = self._hand_record(det["class_name"], kind, PHOTO_NOTE, conf=det["conf"], box=det["bbox"])
        if event is not None:
            photo.logged[row] = event

    def _photo_correct(self, row: int) -> None:
        """Another name for one box of the photo; its picture is kept for training."""
        photo = self._still
        if photo is None or row in photo.logged:
            return
        det = photo.found[row]

        def rename(class_id: str) -> None:
            if photo is not self._still or class_id == det["class_name"]:
                return
            view = close_up(photo.image, det["bbox"], 0.0, [(det["class_name"], det["conf"])])
            self._keep_pictures(class_id, [view], "fotoğrafta yanlış alet", det["class_name"])
            photo.found[row] = {**det, "class_name": class_id, "display_name": display_name(class_id), "conf": 1.0}
            self.photo_panel.open(photo)
            self._draw_photo()

        pick_tool(self.root, "Doğru aleti seçin", f"Fotoğraftaki '{det['display_name']}' yerine geçer.", rename)

    def _photo_undo(self, row: int) -> None:
        if self._still is not None:
            self._undo_event(self._still.logged.pop(row, None))

    def _close_photo(self) -> None:
        if self._still is None:
            return
        self._still = None
        self.photo_panel.grid_remove()
        self._events_panel.grid()
        if self._hand_mode:
            self.hand_card.grid()
        self._set_note("Hazır")
        with self._lock:
            self._latest_frame_bgr = None
            self._frame_seq += 1
        self._fit_video_height()

    # --- Periodic UI refresh ---------------------------------------------------

    def _set_note(self, text: str, color: str = MUTED) -> None:
        """Status line shown while not monitoring."""
        self._state_note = (text, color)

    def _ui_tick(self) -> None:
        with self._lock:
            statuses = dict(self._latest_statuses)
            detections = dict(self._latest_detections)
            fps, align = self._latest_fps, self._latest_align
            events = list(self._recent_events)
            error, finished = self._error, self._stream_finished
            self._stream_finished = False
            last_wall = self._last_frame_wall
            measured = self._measured_at is not None
            hand_view, hand_views, hand_last = self._hand_view, self._hand_views, self._hand_last
            still_done, self._still_done = self._still_done, None

        if still_done is not None:
            self._photo_analysed(*still_done)
        if finished:
            self.stop_monitoring("Video bitti")

        if error:
            status = (error, BAD)
        elif self._running:
            if last_wall == 0.0:
                if self._hand_loading:
                    status = ("Model yükleniyor…", WARN)
                elif self._no_signal():
                    status = ("Görüntü alınamıyor, yeniden deneniyor…", BAD)
                else:
                    status = ("Bağlanıyor…", WARN)
            elif _source_kind(self.config.source) != "file" and time.monotonic() - last_wall > STALL_SEC:
                status = ("Bağlantı koptu, yeniden deneniyor…", BAD)
            elif self._stream is not None and self._stream.get_stats().frozen:
                status = ("Görüntü donmuş, kameraya yeniden bağlanılıyor…", BAD)
            else:
                status = ("İzleniyor", OK)
        else:
            status = self._state_note or ("Hazır", MUTED)
        self._set_text(self.status_lbl, *status)

        info = f"Algılama: {MODE_LABELS.get(self.config.detector_mode, self.config.detector_mode)}"
        if self._hand_mode:
            info = f"{len(CLASS_NAMES)} çeşit malzeme tanınıyor"
            if self._running and last_wall:
                info += f"     Saniyede {fps:.0f} kontrol"
        elif self._running and last_wall:
            info = f"{fps:.0f} FPS     Hizalama: {align}     {info}"
        self._set_text(self.info_lbl, info, MUTED)

        if self._hand_mode:
            units = ""
            chosen = next((v for v in hand_views if self._selected and v.track_id == self._selected), None)
            if chosen is None:
                self._selected = 0
            hand_view = chosen or hand_view
            entry = self.hand_card.event_shown(hand_view, hand_last, self._running)
            if entry is not None and entry.item_id in statuses:
                st = statuses[entry.item_id]
                units = f"{len(st.units_out)} / {st.stock_count} dışarıda" if st.stock_count > 1 else ""
            self.hand_card.show(
                hand_view, hand_last, self._running, self._running and self._hand_loading, units, hand_views
            )
        if self._still is not None and self.photo_panel.winfo_manager():
            self.photo_panel.refresh(self._still, statuses)
        if self._bridge is not None:
            self._bridge.show(_count_out(statuses))
        self._redraw_canvas()
        self._refresh_inventory(statuses, detections, measured)
        self._refresh_events(events)
        waiting = self.logger.csv_waiting
        self._set_text(self.csv_lbl, f"{waiting[0]} Excel'de açık, kapanınca güncellenir" if waiting else "", WARN)
        self._after_id = self.root.after(40, self._ui_tick)

    def _no_signal(self) -> bool:
        """True when a source was started a while ago but has not delivered a single frame."""
        return self._running and self._last_frame_wall == 0.0 and time.monotonic() - self._waiting_since > NO_SIGNAL_SEC

    @staticmethod
    def _set_text(lbl: ctk.CTkLabel, text: str, color: str) -> None:
        if lbl.cget("text") != text or lbl.cget("text_color") != color:
            lbl.configure(text=text, text_color=color)

    def _show_source(self) -> None:
        self._set_text(self.title_lbl, _source_display(self.config.source), TEXT)
        kind = _source_kind(self.config.source)
        for key, btn in self.source_btns.items():
            btn.configure(fg_color=RAISED if key == kind else "transparent")

    def _rebuild_rows(self) -> None:
        for row in self._rows.values():
            row.destroy()
        if self._hand_mode:
            self._rows = {
                c: _ToolRow(self.tool_list, display_name(c), tool_image(c, 36), lambda c=c: self._open_stock(c))
                for c in CLASS_NAMES
            }
        else:
            self._rows = {z.item_id: _ToolRow(self.tool_list, z.name) for z in self.zones}
        self._row_order = []

    def _refresh_inventory(
        self, statuses: Dict[str, TrackedItemStatus], detections: Dict[str, DetectionResult], measured: bool
    ) -> None:
        total, now = len(statuses), datetime.now()
        overdue = {
            i: sum(is_overdue(u, now, self.config.overdue_minutes) for u in st.units_out) for i, st in statuses.items()
        }
        late = sum(overdue.values())
        missing = [s for s in statuses.values() if s.missing_since is not None]
        if not total:
            self._set_text(self.count_lbl, "0 alet", TEXT)
            self._set_text(self.count_sub, "Henüz bölge tanımlanmadı", MUTED)
        elif not measured:
            self._set_text(self.count_lbl, f"{total} alet", TEXT)
            self._set_text(self.count_sub, "İzleme henüz başlamadı", MUTED)
        elif self._hand_mode:
            units = sum(s.stock_count for s in statuses.values())
            out = sum(len(s.units_out) for s in statuses.values())
            self._set_text(self.count_lbl, f"{out} dışarıda" if out else "Hepsi yerinde", WARN if out else TEXT)
            in_place = f"{units} adedin {units - out} tanesi yerinde"
            self._set_text(self.count_sub, f"{late} alet gecikti, {in_place}" if late else in_place, BAD if late else MUTED)
        elif missing:
            self._set_text(self.count_lbl, f"{len(missing)} eksik", BAD)
            in_place = f"{total} aletin {total - len(missing)} tanesi yerinde"
            self._set_text(self.count_sub, f"{late} alet gecikti, {in_place}" if late else in_place, BAD if late else MUTED)
        else:
            self._set_text(self.count_lbl, "Tamam", TEXT)
            self._set_text(self.count_sub, f"{total} aletin hepsi yerinde", MUTED)

        for item_id, st in statuses.items():
            row = self._rows.get(item_id)
            if row is None:
                continue
            if not measured:
                row.show(LINE, "Bekliyor", MUTED, "", "transparent", None)
                continue
            color, text = STATE_STYLE[st.state]
            if self._hand_mode:
                color, text = WARN if st.units_out else LINE, unit_text(st, now, overdue[item_id])
            elif st.state == ItemState.MISSING and st.missing_since:
                who = st.units_out[0].borrower if st.units_out else ""
                text = "Gecikti" if overdue[item_id] else text
                text += f", {format_duration((now - st.missing_since).total_seconds())}" + (f", {shorten(who, 16)}" if who else "")
            if overdue[item_id]:
                color = BAD
            score = detections[item_id].present_score if item_id in detections else st.confidence
            pending = st.state in (ItemState.SUSPECT_MISSING, ItemState.SUSPECT_RETURNED)
            row.show(
                color,
                text,
                MUTED if st.state == ItemState.PRESENT else color,
                f"%{round(score * 100)}" if st.state == ItemState.PRESENT and not self._hand_mode else "",
                "transparent" if st.missing_since is None else OUT_BG if self._hand_mode and not overdue[item_id] else BAD_BG,
                round(st.pending_progress, 2) if pending else None,
            )

        order = [i for i in self._rows if i in statuses]
        if measured:
            order.sort(key=lambda i: (not overdue[i], statuses[i].missing_since is None))  # stable: late, missing, rest
        if order != self._row_order:
            self._row_order = order
            for idx, item_id in enumerate(order):
                self._rows[item_id].grid(row=idx, column=0, sticky="ew", pady=1)

        if self._hand_mode:
            key = tuple(BAD if overdue[i] else WARN if s.missing_since else LINE for i, s in statuses.items())
        else:
            key = tuple(STATE_STYLE[s.state][0] if measured else LINE for s in statuses.values())
        if key != self._strip_key:
            self._strip_key = key
            self._draw_strip()

    def _draw_strip(self) -> None:
        self.strip.delete("all")
        n, w, h = len(self._strip_key), self.strip.winfo_width(), self.strip.winfo_height()
        if not n or w < 10:
            return
        gap = 4 if n <= 24 else 1
        seg = (w - gap * (n - 1)) / n
        for i, color in enumerate(self._strip_key):
            x = i * (seg + gap)
            self.strip.create_rectangle(x, 0, x + seg, h, fill=color, width=0)

    def _refresh_events(self, events: List[ItemEvent]) -> None:
        key = f"{len(events)}:{events[0].timestamp.isoformat() if events else ''}:{events[0].item_id if events else ''}"
        if key == self._events_key:
            return
        self._events_key = key
        self.events_tree.delete(*self.events_tree.get_children())
        today = datetime.now().date()
        for ev in events[:50]:
            fmt = "%H:%M:%S" if ev.timestamp.date() == today else "%d.%m  %H:%M"
            duration = f"{format_duration(ev.duration_sec)} sonra" if ev.duration_sec is not None else ""
            self.events_tree.insert(
                "",
                "end",
                image=self._dots[WARN if self._hand_mode and ev.event_type == EventType.TAKEN else EVENT_STYLE[ev.event_type][0]],
                values=(
                    ev.timestamp.strftime(fmt), ev.item_name, EVENT_STYLE[ev.event_type][1], shorten(ev.borrower, 18), duration
                ),
            )
        if events:
            self.events_empty.grid_remove()
        else:
            self.events_empty.grid(row=1, column=0, sticky="nw", padx=16, pady=4)
            self.events_empty.lift()

    def _redraw_canvas(self) -> None:
        cw, ch = self.video_canvas.winfo_width(), self.video_canvas.winfo_height()
        if cw < 20 or ch < 20:
            return
        with self._lock:
            frame, seq = self._latest_frame_bgr, self._frame_seq
        key = (seq, cw, ch, frame is None and (self._running, self._no_signal()))
        if self._drawn == key:
            return
        self._drawn = key

        self.video_canvas.delete("all")
        if frame is None:
            scale = theme.window_scale(self.root)
            family = theme.font().cget("family")
            title, hint = "Referans görüntü yok", "Soldan bir kaynak seçip 'Bölgeleri düzenle' ile panoyu tanımlayın."
            if self._hand_mode:
                title, hint = "Görüntü kapalı", "Soldan kamerayı seçip 'Başlat'a basın."
            if self._no_signal():
                title = "Görüntü alınamıyor"
                hint = "Kamera takılı mı, başka bir uygulama kullanıyor mu? Telefonda yayın açık mı?"
            elif self._running:
                title, hint = "Görüntü bekleniyor", "Kamera açılıyor."
            self.video_canvas.create_text(
                cw // 2, ch // 2 - int(14 * scale), text=title, fill=TEXT,
                font=(family, -int(16 * scale), "bold"),
            )
            self.video_canvas.create_text(
                cw // 2, ch // 2 + int(14 * scale), fill=MUTED, font=(family, -int(13 * scale)),
                text=hint,
            )
            return

        fh, fw = frame.shape[:2]
        scale = min(cw / fw, ch / fh)
        nw, nh = max(1, round(fw * scale)), max(1, round(fh * scale))
        if self._still is None:  # labels of the next camera frame are drawn for this size
            self.visualizer.fit_text((fw, fh), (cw, ch), theme.window_scale(self.root))

        resized = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            (nw, nh),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )
        self._photo = ImageTk.PhotoImage(Image.fromarray(resized))
        self.video_canvas.create_image((cw - nw) // 2, (ch - nh) // 2, anchor="nw", image=self._photo)

    # --- Source, mode and board setup --------------------------------------------

    def _set_source(self, source: Union[str, int]) -> None:
        self.stop_monitoring()
        with self._lock:
            self._error = None
        self.config.source = source
        self._reset_tracker()
        self._show_source()
        self._set_note("Hazır")
        self._save_settings()

    def _save_settings(self) -> None:
        if self.config_path is None:
            return
        try:
            save_config(self.config, self.config_path)
        except OSError as exc:
            with self._lock:
                self._error = f"Ayarlar kaydedilemedi: {exc}"

    def _on_mode_changed(self, choice: str) -> None:
        new_mode = next(k for k, v in MODE_LABELS.items() if v == choice)
        if new_mode == self.config.detector_mode:
            return
        was_running = self._running
        self.stop_monitoring()
        self.config.detector_mode = new_mode
        self._load_pipeline_assets()
        self._render_idle_preview()
        self._save_settings()
        if was_running:
            self.start_monitoring()

    def _choose_video(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Video dosyası seç",
            initialdir=str(resolve_path("data/demo")),
            filetypes=[("Video dosyaları", "*.mp4 *.avi *.mov *.mkv"), ("Tüm dosyalar", "*.*")],
        )
        if path:
            self._set_source(to_project_relative(path))

    def _ask(self, title: str, hint: str, initial: str, ok_text: str, parse: Callable[[str], Union[str, int]]) -> None:
        """One-field dialog; parse() validates and raises ValueError with a user-facing message."""
        dlg = theme.dialog(self.root, title, 460, 230)
        theme.label(dlg, title, 17, bold=True).pack(anchor="w", padx=24, pady=(22, 4))
        theme.label(dlg, hint, 12, color=MUTED, justify="left").pack(anchor="w", padx=24)
        field = theme.entry(dlg)
        field.insert(0, initial)
        field.pack(fill="x", padx=24, pady=(12, 0))
        problem = theme.label(dlg, "", 12, color=BAD)
        problem.pack(anchor="w", padx=24, pady=(4, 0))

        def submit() -> None:
            try:
                value = parse(field.get().strip())
            except ValueError as exc:
                problem.configure(text=str(exc))
                return
            dlg.destroy()
            self._set_source(value)

        row = ctk.CTkFrame(dlg, fg_color="transparent")
        row.pack(side="bottom", fill="x", padx=24, pady=(0, 20))
        theme.button(row, ok_text, submit, "primary", width=110).pack(side="right")
        theme.button(row, "Vazgeç", dlg.destroy, width=100).pack(side="right", padx=(0, 10))
        dlg.bind("<Return>", lambda _e: submit())
        dlg.after(80, field.focus_set)

    def _use_webcam(self) -> None:
        def parse(value: str) -> int:
            if not value.isdigit() or int(value) > 10:
                raise ValueError("0 ile 10 arasında bir sayı girin.")
            return int(value)

        current = str(self.config.source) if _source_kind(self.config.source) == "webcam" else "0"
        self._ask("Webcam seç", "Kamera numarası. Dahili kamera genellikle 0, USB kamera 1 olur.", current, "Seç", parse)

    def _choose_ip_stream(self) -> None:
        def parse(value: str) -> str:
            if not is_stream_url(value):
                raise ValueError("Adres http://, https:// veya rtsp:// ile başlamalı.")
            return value

        current = str(self.config.source) if _source_kind(self.config.source) == "stream" else "http://192.168.1.42:8080/video"
        self._ask(
            "Telefon / IP kamera",
            "HTTP: http://192.168.1.42:8080/video\nRTSP: rtsp://kullanici:sifre@192.168.1.50:554/stream1",
            current,
            "Seç",
            parse,
        )

    def _capture_reference(self) -> None:
        with self._lock:
            raw = self._latest_raw_bgr.copy() if self._latest_raw_bgr is not None else None
        if raw is None:
            messagebox.showinfo("Görüntü yok", "Referans almak için önce izlemeyi başlatın.", parent=self.root)
            return
        if not messagebox.askyesno(
            "Referans al",
            "Şu anki kare yeni referans olsun mu?\n\nTüm aletler yerinde kabul edilir ve sayaçlar sıfırlanır.",
            parent=self.root,
        ):
            return

        was_running = self._running
        self.stop_monitoring()
        # The demo reference belongs to the repository; user captures go to a separate file
        self.config.reference_path = protect_demo_file(self.config.reference_path, DEMO_REFERENCE, CUSTOM_REFERENCE)
        try:
            write_image(resolve_path(self.config.reference_path), raw)
        except (OSError, RuntimeError) as exc:
            messagebox.showerror("Referans kaydedilemedi", str(exc), parent=self.root)
            return
        self._save_settings()
        self._load_pipeline_assets()
        self._render_idle_preview()
        self._set_note("Referans güncellendi", OK)
        if was_running and _source_kind(self.config.source) != "file":
            self.start_monitoring()

    def _open_calibrator(self) -> None:
        was_running = self._running
        self.stop_monitoring()
        zones_out = protect_demo_file(self.config.zones_path, DEMO_ZONES, CUSTOM_ZONES)
        ref_out = protect_demo_file(self.config.reference_path, DEMO_REFERENCE, CUSTOM_REFERENCE)
        saved = run_calibrator(
            source=resolve_source(self.config.source),
            zones_out_path=resolve_path(zones_out),
            ref_out_path=resolve_path(ref_out),
            parent=self.root,
            initial_zones=self.zones,
        )
        if saved:
            self.config.zones_path, self.config.reference_path = zones_out, ref_out
            self._save_settings()
            self._load_pipeline_assets()
            self._render_idle_preview()
            self._set_note(f"Bölgeler kaydedildi: {zones_out}", OK)
        elif was_running:
            self.start_monitoring()

    # --- Reports -------------------------------------------------------------

    def _table(
        self, parent: ctk.CTkBaseClass, columns: List[tuple], rows: List[tuple], late: Sequence[bool] = ()
    ) -> ttk.Treeview:
        """`late` marks the rows that are written in the warning colour."""
        scale = theme.window_scale(self.root)
        tree = ttk.Treeview(
            parent, columns=[c[0] for c in columns], show="headings", style="App.Treeview",
            selectmode="none", height=min(8, max(1, len(rows))),
        )
        for name, width in columns:
            tree.heading(name, text=name, anchor="w")
            tree.column(name, width=int(width * scale), anchor="w")
        tree.tag_configure("late", foreground=BAD)
        for i, row in enumerate(rows):
            tree.insert("", "end", values=row, tags=("late",) if i < len(late) and late[i] else ())
        return tree

    def _who_table(self, parent: ctk.CTkBaseClass, who: List[Dict[str, Any]]) -> ttk.Treeview:
        """ "Kimde ne var?": one row per unit that is out."""
        rows = [
            (shorten(u["borrower"], 22), u["name"], f"{datetime.fromisoformat(u['taken_at']):%d.%m %H:%M}",
             format_duration(u["out_sec"]) + (", gecikti" if u["overdue"] else ""))
            for u in who
        ]
        columns = [("Kişi / masa", 140), ("Alet", 190), ("Alındı", 100), ("Geçen süre", 150)]
        return self._table(parent, columns, rows, [u["overdue"] for u in who])

    def _open_check_modal(self) -> None:
        with self._lock:
            statuses = dict(self._latest_statuses)
            measured_at = self._measured_at
        if measured_at is None:
            messagebox.showinfo(
                "Henüz ölçüm yok", "Kontrol için önce izlemeyi başlatın; aletler henüz görülmedi.", parent=self.root
            )
            return

        # missing_since also covers missing tools whose zone is momentarily blocked by a hand
        missing = [s for s in statuses.values() if s.missing_since is not None]
        now = datetime.now()
        who = who_has_what(units_of(missing), now, self.config.overdue_minutes)
        amount, late = max(len(who), len(missing)), sum(u["overdue"] for u in who)
        saved_as = ""
        try:
            self.logger.log_check_snapshot(missing, now=now)
            saved_as = f"Kaydedildi, {now:%H:%M}"
        except Exception as exc:
            messagebox.showwarning("Kontrol kaydedilemedi", str(exc), parent=self.root)

        dlg = theme.dialog(self.root, "Kontrol sonucu", 640, 440 if missing else 240)
        color, background = (OK, OK_BG) if not missing else (WARN, OUT_BG) if self._hand_mode and not late else (BAD, BAD_BG)
        head = ctk.CTkFrame(dlg, fg_color=background, corner_radius=12)
        head.pack(fill="x", padx=20, pady=(20, 12))
        title = f"{amount} alet {'dışarıda' if self._hand_mode else 'eksik'}" if missing else "Tüm aletler yerinde"
        if late:
            title += f", {late} tanesi gecikti"
        theme.label(head, title, 20, bold=True, color=color).pack(anchor="w", padx=18, pady=(14, 0))
        when = now.strftime("%d.%m.%Y %H:%M:%S")
        if not self._running and not self._hand_mode:
            when += "  (izleme kapalı, son görüntüye göre)"
        theme.label(head, when, 12, color=TEXT).pack(anchor="w", padx=18, pady=(0, 14))

        foot = ctk.CTkFrame(dlg, fg_color="transparent")
        foot.pack(side="bottom", fill="x", padx=20, pady=(0, 18))
        theme.label(foot, saved_as, 12, color=MUTED).pack(side="left")
        theme.button(foot, "Kapat", dlg.destroy, width=100).pack(side="right")

        def full_screen() -> None:
            dlg.destroy()
            self._open_kiosk()

        theme.button(foot, "Tam ekran pano (F11)", full_screen, "primary", icon="target", width=180).pack(
            side="right", padx=(0, 10)
        )

        if missing:
            body = theme.panel(dlg)
            body.pack(fill="both", expand=True, padx=20, pady=(0, 14))
            self._who_table(body, who).pack(fill="both", expand=True, padx=10, pady=10)

    def _open_kiosk(self) -> None:
        """Large board of what is missing, for a monitor at the door. F11 or Esc closes it."""
        if self._kiosk is not None:
            return

        def state() -> tuple:
            with self._lock:
                return dict(self._latest_statuses), self._measured_at is not None

        def closed() -> None:
            self._kiosk = None

        word = "dışarıda" if self._hand_mode else "eksik"
        self._kiosk = Kiosk(self.root, state, lambda: self.config.overdue_minutes, closed, word)

    def _open_summary_modal(self) -> None:
        with self._lock:
            statuses = dict(self._latest_statuses)
        try:
            summary = self.logger.generate_daily_summary(
                statuses, export_markdown=True, overdue_minutes=self.config.overdue_minutes
            )
        except Exception as exc:
            messagebox.showerror("Özet oluşturulamadı", str(exc), parent=self.root)
            return

        used = summary["most_used_items"]
        who = summary["who_has_what"]
        dlg = theme.dialog(self.root, "Gün sonu özeti", 700, 640 if who else 540)
        day = datetime.strptime(summary["date"], "%Y-%m-%d").strftime("%d.%m.%Y")
        theme.label(dlg, f"Gün sonu özeti, {day}", 18, bold=True).pack(anchor="w", padx=24, pady=(22, 14))

        stats = ctk.CTkFrame(dlg, fg_color="transparent")
        stats.pack(fill="x", padx=24)
        now_missing = summary["currently_missing"]
        for i, (value, text, color) in enumerate(
            (
                (now_missing, "şu an dışarıda" if self._hand_mode else "şu an eksik", TEXT if not now_missing else WARN if self._hand_mode else BAD),
                (summary["total_taken_events"], "kez alındı", TEXT),
                (summary["total_returned_events"], "kez geri kondu", TEXT),
                (format_duration(summary["avg_missing_sec"]), "ortalama dışarıda", TEXT),
            )
        ):
            stats.grid_columnconfigure(i, weight=1, uniform="s")
            cell = theme.panel(stats)
            cell.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 5, 0 if i == 3 else 5))
            theme.label(cell, str(value), 22, bold=True, color=color).pack(anchor="w", padx=14, pady=(10, 0))
            theme.label(cell, text, 12, color=MUTED).pack(anchor="w", padx=14, pady=(0, 10))

        foot = ctk.CTkFrame(dlg, fg_color="transparent")
        foot.pack(side="bottom", fill="x", padx=24, pady=(0, 20))
        theme.label(foot, f"Rapor: {to_project_relative(summary['report_path'])}", 12, color=MUTED).pack(side="left")
        theme.button(foot, "Kapat", dlg.destroy, width=90).pack(side="right")
        theme.button(foot, "Klasörü aç", self._open_log_dir, icon="folder", width=120).pack(side="right", padx=(0, 10))

        if who:
            holders = theme.panel(dlg)
            holders.pack(fill="both", expand=True, padx=24, pady=(14, 0))
            theme.label(holders, "Kimde ne var?", 14, bold=True).pack(anchor="w", padx=14, pady=(10, 0))
            self._who_table(holders, who).pack(fill="both", expand=True, padx=10, pady=(4, 10))
        body = theme.panel(dlg)
        body.pack(fill="both", expand=True, padx=24, pady=14)
        theme.label(body, "Bugün kullanılanlar", 14, bold=True).pack(anchor="w", padx=14, pady=(10, 0))
        if used:
            rows = [
                (u["item_name"], u["taken_count"], u["returned_count"], format_duration(u["total_missing_sec"]))
                for u in used
            ]
            self._table(body, [("Alet", 230), ("Alındı", 90), ("Geri kondu", 100), ("Dışarıda", 130)], rows).pack(
                fill="both", expand=True, padx=10, pady=10
            )
        else:
            theme.label(body, "Bugün henüz alınan veya geri konan alet yok.", 13, color=MUTED).pack(padx=16, pady=16, anchor="w")

    def _open_log_dir(self) -> None:
        log_dir = str(self.logger.log_dir)
        try:
            if sys.platform.startswith("win"):
                os.startfile(log_dir)  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", log_dir])
        except OSError:
            messagebox.showinfo("Kayıt klasörü", log_dir, parent=self.root)

    # --- Lifecycle -------------------------------------------------------------

    def _on_close(self) -> None:
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
        self.stop_monitoring()
        if self._kiosk is not None:
            self._kiosk.close()
        self.sound.close()
        if self._bridge is not None:
            self._bridge.close()
        self.logger.close()
        self._save_settings()
        self.root.destroy()
        if self._still_thread is not None:  # leaving Python while the model runs would crash it
            self._still_thread.join(timeout=20)

    def run(self) -> None:
        self.root.mainloop()
