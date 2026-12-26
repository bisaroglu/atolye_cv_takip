"""CLI and GUI entry point for Atölye CV Takip."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.alignment import BoardAligner, generate_aruco_sheet
from src.borrowers import clean_name
from src.camera import CameraStream
from src.config import AppConfig, load_config, load_stock, load_zones
from src.detectors import create_detector
from src.handheld import HAND_NOTE, HAND_SCAN_CONF, HandheldSession, HandPhase, TransactionMode
from src.logger import EventLogger
from src.models import DetectionResult, ItemEvent, ItemState, TrackedItemStatus
from src.palette import EVENT_STYLE, format_duration
from src.paths import (
    DEFAULT_CONFIG_PATH,
    DEMO_REFERENCE,
    DEMO_VIDEO,
    DEMO_ZONES,
    LOCAL_CONFIG_PATH,
    PROJECT_ROOT,
    is_stream_url,
    read_image,
    resolve_path,
    resolve_source,
    write_image,
)
from src.tool_catalog import display_name
from src.tracker import InventoryTracker
from src.visualizer import FrameVisualizer

BOARD_MODES = ["roi", "hybrid", "yolo", "yolo_free", "absdiff"]
GUI_MODES = ["hand", *BOARD_MODES]


def _ensure_utf8_console() -> None:
    """Ensure Turkish characters print cleanly on Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _score_preview_frame(
    statuses: Dict[str, TrackedItemStatus],
    detections: Dict[str, DetectionResult],
    ts_sec: float,
) -> Tuple[int, int, int, float]:
    """Rank frames to pick the richest mid-action HUD preview screenshot."""
    missing = sum(1 for s in statuses.values() if s.state == ItemState.MISSING)
    suspect = sum(
        1 for s in statuses.values() if s.state in (ItemState.SUSPECT_MISSING, ItemState.SUSPECT_RETURNED)
    )
    occluded = sum(1 for s in statuses.values() if s.state == ItemState.OCCLUDED)
    distinct_non_present = len({s.state for s in statuses.values() if s.state != ItemState.PRESENT})
    # Strongly prefer frames showing MISSING + transition/occlusion simultaneously
    richness = distinct_non_present * 10 + missing * 3 + suspect * 4 + occluded * 4
    # Slight tie-break preference for mid-timeline clarity
    return (richness, missing + suspect + occluded, 1 if 11.0 <= ts_sec <= 16.0 else 0, -abs(ts_sec - 13.0))


def _print_events_table(events: List[ItemEvent], statuses: Dict[str, TrackedItemStatus], summary: dict) -> None:
    print("\n" + "=" * 78)
    print("  ATÖLYE CV TAKİP — ÇALIŞMA ÖZETİ")
    print("=" * 78)
    print(f"  {'Zaman':<10} {'Olay':<15} {'Malzeme':<26} {'Güven':>7} {'Süre':>10}")
    print("-" * 78)
    if events:
        for ev in events:
            t_str = ev.timestamp.strftime("%H:%M:%S")
            dur = f"{ev.duration_sec:.1f} sn" if ev.duration_sec is not None else "-"
            print(
                f"  {t_str:<10} {ev.event_type.value:<15} {ev.item_name:<26} "
                f"{ev.confidence * 100:>6.1f}% {dur:>10}"
            )
    else:
        print("  (Olay kaydedilmedi)")

    print("-" * 78)
    missing = [s for s in statuses.values() if s.state == ItemState.MISSING]
    print(f"  Toplam Malzeme : {len(statuses)}")
    print(f"  Yerinde        : {sum(1 for s in statuses.values() if s.state == ItemState.PRESENT)}")
    print(f"  Eksik          : {len(missing)}")
    if missing:
        for st in missing:
            since = st.missing_since.strftime("%H:%M:%S") if st.missing_since else "-"
            print(f"    • {st.name} (id={st.item_id}, alınma={since}, toplam_alınma={st.total_taken_count})")
    print(f"  Günlük Rapor   : {summary.get('report_path', '-')}")
    print("=" * 78 + "\n")


def _run_pipeline(
    source: Union[str, int],
    zones_path: Path,
    ref_path: Path,
    mode: str = "roi",
    yolo_weights: Optional[str] = None,
    use_aruco: bool = True,
    missing_confirm_sec: float = 3.0,
    return_confirm_sec: float = 2.0,
    log_dir: Path = PROJECT_ROOT / "data" / "logs",
    realtime_file: bool = False,
    display: bool = False,
    max_frames: Optional[int] = None,
    save_preview: Optional[Path] = None,
    output_video: Optional[Path] = None,
    auto_best_preview: bool = False,
    target_fps: float = 15.0,
) -> int:
    if isinstance(source, str) and not is_stream_url(source) and not Path(source).is_file():
        print(f"[HATA] Kaynak dosya bulunamadı: {source}")
        return 1
    if not zones_path.is_file():
        print(f"[HATA] Bölge dosyası bulunamadı: {zones_path}")
        print("       Önce şu komutla oluşturun: python main.py calibrate --zones <dosya> --reference <görüntü>")
        return 1

    zones, meta = load_zones(zones_path)
    if not zones:
        print(f"[HATA] Bölge bulunamadı: {zones_path}")
        return 1

    ref_bgr = read_image(ref_path)
    if ref_bgr is None and meta.get("reference_image"):
        ref_bgr = read_image(resolve_path(meta["reference_image"]))
    if ref_bgr is None:
        print(f"[HATA] Referans görüntü okunamadı: {ref_path}")
        return 1

    aligner = BoardAligner(
        use_aruco=bool(use_aruco and meta.get("aruco_enabled", True)),
        use_orb_fallback=True,
    )
    use_aligner = mode != "yolo_free"
    if use_aligner:
        aligner.set_reference(ref_bgr)

    try:
        detector = create_detector(
            mode=mode,
            zones=zones,
            ref_bgr=ref_bgr,
            yolo_weights=yolo_weights,
        )
    except ImportError:
        print(f"[HATA] '{mode}' modu için ultralytics gerekli: pip install \"ultralytics>=8.3.0\"")
        return 1
    except FileNotFoundError as exc:
        print(f"[HATA] {exc}")
        return 1
    base_time = datetime.now().replace(microsecond=0)
    tracker = InventoryTracker(
        zones=zones,
        missing_confirm_sec=missing_confirm_sec,
        return_confirm_sec=return_confirm_sec,
        base_time=base_time,
    )
    visualizer = FrameVisualizer()
    logger = EventLogger(log_dir=log_dir, session_name=f"cli_{mode}")

    stream = CameraStream(
        source=source,
        target_fps=target_fps,
        loop_video=False,
        realtime_file=realtime_file,
    )

    writer: Optional[cv2.VideoWriter] = None
    all_events: List[ItemEvent] = []
    best_score: Tuple[int, int, int, float] = (-1, -1, -1, -1e9)
    best_preview_frame: Optional[np.ndarray] = None
    last_rendered: Optional[np.ndarray] = None
    statuses: Dict[str, TrackedItemStatus] = tracker.get_all_statuses()
    src_label = str(source) if isinstance(source, int) or is_stream_url(source) else Path(source).name

    t0 = time.perf_counter()
    frame_idx = 0
    try:
        stream.start()
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break
            ok, frame_bgr, ts_sec = stream.read()
            if not ok or frame_bgr is None:
                break

            t_f = time.perf_counter()
            if use_aligner:
                aligned_frame, was_aligned, align_method = aligner.align(frame_bgr)
            else:
                aligned_frame, was_aligned, align_method = frame_bgr, False, "free"
            detections = detector.detect(aligned_frame)
            raw_dets = getattr(detector, "last_raw_detections", None)
            statuses, events = tracker.update(detections, now=float(ts_sec))

            if events:
                logger.log_events(events)
                all_events.extend(events)

            elapsed = max(1e-4, time.perf_counter() - t0)
            avg_fps = (frame_idx + 1) / elapsed
            now_dt = datetime.fromtimestamp(base_time.timestamp() + float(ts_sec))

            rendered = visualizer.render(
                aligned_frame,
                statuses=statuses,
                detections=detections,
                fps=avg_fps,
                source_label=src_label,
                aligned=was_aligned,
                align_method=align_method,
                now=now_dt,
                raw_detections=raw_dets,
            )
            last_rendered = rendered

            if auto_best_preview and save_preview is not None:
                score = _score_preview_frame(statuses, detections, float(ts_sec))
                if score > best_score:
                    best_score = score
                    best_preview_frame = rendered.copy()

            if output_video is not None:
                if writer is None:
                    output_video.parent.mkdir(parents=True, exist_ok=True)
                    h, w = rendered.shape[:2]
                    vid_fps = 10.0 if not realtime_file else max(5.0, target_fps)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(output_video), fourcc, vid_fps, (w, h))
                writer.write(rendered)

            if display:
                cv2.imshow("Atolye CV Takip", rendered)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

            frame_idx += 1
            _ = t_f
    finally:
        stream.stop()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    summary = logger.generate_daily_summary(statuses, export_markdown=True)
    logger.close()

    if save_preview is not None:
        chosen = best_preview_frame if (auto_best_preview and best_preview_frame is not None) else last_rendered
        if chosen is not None:
            write_image(save_preview, chosen)
            print(f"[OK] Önizleme kaydedildi: {save_preview}")

    if output_video is not None and output_video.is_file():
        print(f"[OK] Çıktı videosu kaydedildi: {output_video}")

    elapsed_total = max(1e-4, time.perf_counter() - t0)
    print(f"[OK] {frame_idx} kare işlendi ({elapsed_total:.2f} sn, ort. {frame_idx / elapsed_total:.1f} FPS)")
    _print_events_table(all_events, statuses, summary)
    return 0


def _run_hand_pipeline(
    source: Union[str, int],
    yolo_weights: Optional[str],
    log_dir: Path,
    display: bool = False,
    max_frames: Optional[int] = None,
    save_preview: Optional[Path] = None,
    output_video: Optional[Path] = None,
    realtime_file: bool = False,
    target_fps: float = 15.0,
    direction: str = "auto",
    borrower: str = "",
) -> int:
    """Log the tools a person holds up to the camera, without the desktop window."""
    from src.detectors import YOLODetector

    if isinstance(source, str) and not is_stream_url(source) and not Path(source).is_file():
        print(f"[HATA] Kaynak dosya bulunamadı: {source}")
        return 1
    config = load_config(LOCAL_CONFIG_PATH)  # amounts and limits set in the app count here too
    try:
        detector = YOLODetector(
            weights_path=yolo_weights,
            free_placement=True,
            none_veto_thresh=config.none_veto_thresh,
            min_margin_over_none=config.min_margin_over_none,
            runtime=config.runtime,
        )
    except ImportError:
        print("[HATA] 'hand' modu için ultralytics gerekli: pip install -r requirements.txt")
        return 1
    except FileNotFoundError as exc:
        print(f"[HATA] {exc}")
        return 1

    logger = EventLogger(log_dir=log_dir, session_name="cli_hand")
    session = HandheldSession(
        logger.get_open_borrows(HAND_NOTE),
        stock=load_stock(config.stock),
        mode=TransactionMode(direction),
        borrower=clean_name(borrower, config.recent_borrowers),
    )
    visualizer = FrameVisualizer()
    stream = CameraStream(source=source, target_fps=target_fps, loop_video=False, realtime_file=realtime_file)
    base = datetime.now().replace(microsecond=0)
    writer: Optional[cv2.VideoWriter] = None
    events: List[ItemEvent] = []
    preview: Optional[np.ndarray] = None
    frames, t0, asked = 0, time.perf_counter(), set()
    try:
        stream.start()
        while max_frames is None or frames < max_frames:
            ok, frame, ts_sec = stream.read()
            if not ok or frame is None:
                break
            now = datetime.fromtimestamp(base.timestamp() + float(ts_sec))
            found = detector.scan(
                frame, conf=HAND_SCAN_CONF, alternatives=True, background=session.background_boxes, t=float(ts_sec)
            )
            for event in session.update(found, float(ts_sec), now):
                logger.log_events([event])
                events.append(event)
                print(f"  {event.timestamp:%H:%M:%S}  {EVENT_STYLE[event.event_type][1]:<11} {event.item_name}")
            for view in session.views:
                if view.phase == HandPhase.DIRECTION and view.track_id not in asked:
                    asked.add(view.track_id)
                    name = display_name(view.class_id or "")
                    print(f"  {now:%H:%M:%S}  Kaydedilmedi {name}: {view.message} --direction take veya return kullanın.")
            rendered = visualizer.render_hand(frame, session.views)
            if preview is None or session.view.event is not None:
                preview = rendered
            if output_video is not None:
                if writer is None:
                    output_video.parent.mkdir(parents=True, exist_ok=True)
                    size = (rendered.shape[1], rendered.shape[0])
                    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), target_fps, size)
                writer.write(rendered)
            if display:
                cv2.imshow("Atolye CV Takip", rendered)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
            frames += 1
    finally:
        stream.stop()
        logger.close()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    if save_preview is not None and preview is not None:
        write_image(save_preview, preview)
        print(f"[OK] Önizleme kaydedildi: {save_preview}")
    print(f"[OK] {frames} kare işlendi, {len(events)} olay kaydedildi ({frames / (time.perf_counter() - t0):.1f} FPS)")
    out = ", ".join(f"{display_name(c)} ({len(session.units_out(c))} adet)" for c in session.out_since) or "yok"
    print(f"[OK] Şu an dışarıda: {out}")
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    from src.ui_app import AtolyeTakipApp

    if args.config:
        cfg_path = save_path = resolve_path(args.config)
        if not cfg_path.is_file():
            print(f"[HATA] Yapılandırma dosyası bulunamadı: {cfg_path}")
            return 1
    else:
        # Kullanıcının son ayarları git'e girmeyen local_config.yaml dosyasında tutulur;
        # açıklamalı default_config.yaml hiçbir zaman üzerine yazılmaz.
        cfg_path = LOCAL_CONFIG_PATH if LOCAL_CONFIG_PATH.is_file() else DEFAULT_CONFIG_PATH
        save_path = LOCAL_CONFIG_PATH
    cfg = load_config(cfg_path)
    if args.source is not None:
        cfg.source = resolve_source(args.source)
    if args.zones is not None:
        cfg.zones_path = args.zones
    if args.reference is not None:
        cfg.reference_path = args.reference
    if args.mode is not None:
        cfg.detector_mode = args.mode

    app = AtolyeTakipApp(config=cfg, config_path=save_path, auto_start=args.auto_start)
    app.run()
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    demo_video = resolve_path(DEMO_VIDEO)
    demo_zones = resolve_path(DEMO_ZONES)
    demo_ref = resolve_path(DEMO_REFERENCE)
    preview_out = resolve_path(args.save_preview) if args.save_preview else resolve_path("assets/demo_hud_preview.png")

    if not args.headless:
        from src.ui_app import AtolyeTakipApp

        cfg = AppConfig(
            source=str(demo_video),
            zones_path=str(demo_zones),
            reference_path=str(demo_ref),
            detector_mode=args.mode,
            use_aruco=not args.no_aruco,
        )
        app = AtolyeTakipApp(config=cfg, auto_start=True)
        app.run()
        return 0

    return _run_pipeline(
        source=str(demo_video),
        zones_path=demo_zones,
        ref_path=demo_ref,
        mode=args.mode,
        use_aruco=not args.no_aruco,
        missing_confirm_sec=3.0,
        return_confirm_sec=2.0,
        log_dir=resolve_path(args.log_dir),
        realtime_file=False,
        display=False,
        max_frames=args.max_frames,
        save_preview=preview_out,
        output_video=resolve_path(args.output_video) if args.output_video else None,
        auto_best_preview=True,
    )


def _cmd_run(args: argparse.Namespace) -> int:
    src = resolve_source(args.source)
    if args.mode == "hand":
        return _run_hand_pipeline(
            source=src,
            yolo_weights=args.yolo_weights,
            log_dir=resolve_path(args.log_dir),
            display=not args.no_display,
            max_frames=args.max_frames,
            save_preview=resolve_path(args.save_preview) if args.save_preview else None,
            output_video=resolve_path(args.output_video) if args.output_video else None,
            realtime_file=args.realtime,
            direction=args.direction,
            borrower=args.borrower,
        )
    return _run_pipeline(
        source=src,
        zones_path=resolve_path(args.zones),
        ref_path=resolve_path(args.reference),
        mode=args.mode,
        yolo_weights=args.yolo_weights,
        use_aruco=not args.no_aruco,
        missing_confirm_sec=args.missing_sec,
        return_confirm_sec=args.return_sec,
        log_dir=resolve_path(args.log_dir),
        realtime_file=args.realtime,
        display=not args.no_display,
        max_frames=args.max_frames,
        save_preview=resolve_path(args.save_preview) if args.save_preview else None,
        output_video=resolve_path(args.output_video) if args.output_video else None,
        auto_best_preview=False,
    )


def _cmd_calibrate(args: argparse.Namespace) -> int:
    from src.calibrator import run_calibrator

    src = resolve_source(args.source)
    ok = run_calibrator(
        source=src,
        zones_out_path=resolve_path(args.zones),
        ref_out_path=resolve_path(args.reference),
    )
    return 0 if ok else 1


def _cmd_report(args: argparse.Namespace) -> int:
    log_dir = resolve_path(args.log_dir)
    logger = EventLogger(log_dir=log_dir, session_name="report")
    statuses: Dict[str, TrackedItemStatus] = {}
    zones_path = resolve_path(args.zones) if args.zones else None
    if zones_path and zones_path.is_file():
        zones, _ = load_zones(zones_path)
        statuses = {
            z.item_id: TrackedItemStatus(
                item_id=z.item_id,
                name=z.name,
                bbox=z.bbox,
                state=ItemState.PRESENT,
                confidence=1.0,
            )
            for z in zones
        }
    summary = logger.generate_daily_summary(
        statuses=statuses,
        target_date=args.date,
        export_markdown=True,
        overdue_minutes=load_config(LOCAL_CONFIG_PATH).overdue_minutes,
        units_out=[(display_name(b.class_id), b) for b in logger.get_open_borrows(HAND_NOTE)],
    )
    events = logger.get_recent_events(limit=args.limit)
    logger.close()

    print("\n" + "=" * 72)
    print(f"  GÜN SONU RAPORU — {summary.get('date', '')}")
    print("=" * 72)
    print(f"  Toplam Malzeme         : {summary.get('total_items', 0)}")
    print(f"  Alındı Olayları        : {summary.get('total_taken_events', 0)}")
    print(f"  Geri Kondu Olayları    : {summary.get('total_returned_events', 0)}")
    print(f"  Ortalama Eksik Süresi  : {summary.get('avg_missing_sec', 0.0):.1f} sn")
    print(f"  Dışa Aktarılan Dosya   : {summary.get('report_path', '-')}")
    print("-" * 72)
    print("  Kimde ne var?")
    for unit in summary["who_has_what"]:
        late = "  GECİKTİ" if unit["overdue"] else ""
        print(f"    {unit['borrower']:<20} {unit['name']:<28} {format_duration(unit['out_sec'])}{late}")
    if not summary["who_has_what"]:
        print("    Kayıtlara göre kimsede alet yok.")
    print("-" * 72)
    if events:
        print(f"  Son {len(events)} olay:")
        for ev in events:
            dur = f"{ev.duration_sec:.1f} sn" if ev.duration_sec is not None else "-"
            who = f", {ev.borrower}" if ev.borrower else ""
            print(f"    [{ev.timestamp.strftime('%Y-%m-%d %H:%M:%S')}] {ev.event_type.value:<13} {ev.item_name} ({dur}{who})")
    else:
        print("  (Henüz kayıtlı olay bulunmuyor)")
    print("=" * 72 + "\n")
    return 0


def _cmd_aruco_sheet(args: argparse.Namespace) -> int:
    out = resolve_path(args.output)
    saved = generate_aruco_sheet(output_path=out, marker_px=args.marker_px)
    print(f"[OK] ArUco işaretçi sayfası oluşturuldu: {saved}")
    return 0


def _cmd_web(args: argparse.Namespace) -> int:
    from src.web_panel import create_server, lan_addresses, read_state

    cfg = load_config(LOCAL_CONFIG_PATH)
    log_dir = resolve_path(args.log_dir or cfg.log_dir)
    logger = EventLogger(log_dir=log_dir, session_name="web")  # creates or updates the tables, then only reading
    logger.close()

    def state() -> dict:
        now_cfg = load_config(LOCAL_CONFIG_PATH)  # settings changed in the app count at once
        return read_state(logger.db_path, now_cfg.overdue_minutes, load_stock(now_cfg.stock), datetime.now())

    try:
        server = create_server(args.host, args.port, state)
    except OSError as exc:
        print(f"[HATA] {args.port} numaralı port açılamadı ({exc}). Başka bir numara deneyin: python main.py web --port 8090")
        return 1
    print("Web panosu açık. Aynı Wi-Fi ağındaki telefondan şu adresi açın:")
    for address in lan_addresses() if args.host in ("0.0.0.0", "") else [args.host]:
        print(f"  http://{address}:{server.server_port}")
    print(f"  http://localhost:{server.server_port} (bu bilgisayar)")
    print("Windows güvenlik duvarı sorarsa özel ağlar için izin verin. Kapatmak için Ctrl+C.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atolye_cv_takip",
        description="Atölye CV Takip — Görsel Malzeme ve El Aleti Takip Sistemi",
    )
    sub = parser.add_subparsers(dest="command")

    # gui
    p_gui = sub.add_parser("gui", help="Masaüstü kontrol panelini başlat")
    p_gui.add_argument("--config", default=None, help="YAML/JSON yapılandırma dosyası")
    p_gui.add_argument("--source", default=None, help="Video, webcam indeksi veya IP/RTSP URL")
    p_gui.add_argument("--zones", default=None, help="Bölge JSON dosyası")
    p_gui.add_argument("--reference", default=None, help="Referans görüntü yolu")
    p_gui.add_argument("--mode", choices=GUI_MODES, default=None)
    p_gui.add_argument("--auto-start", action="store_true", help="Açılışta izlemeyi otomatik başlat")

    # demo
    p_demo = sub.add_parser("demo", help="Hazır TÜBİTAK MTA demo senaryosunu çalıştır")
    p_demo.add_argument("--headless", action="store_true", help="Penceresiz deterministik mod")
    p_demo.add_argument("--mode", choices=BOARD_MODES, default="roi")
    p_demo.add_argument("--no-aruco", action="store_true")
    p_demo.add_argument("--max-frames", type=int, default=None)
    p_demo.add_argument("--output-video", default=None, help="İşaretlenmiş çıktı MP4 yolu")
    p_demo.add_argument("--save-preview", default="assets/demo_hud_preview.png")
    p_demo.add_argument("--log-dir", default="data/logs")

    # run
    p_run = sub.add_parser("run", help="Herhangi bir kaynak üzerinde takip çalıştır")
    p_run.add_argument("--source", required=True, help="Video yolu, webcam (0) veya HTTP/RTSP URL")
    p_run.add_argument("--zones", default="configs/demo_zones.json")
    p_run.add_argument("--reference", default="data/demo/mta_reference.png")
    p_run.add_argument("--mode", choices=GUI_MODES, default="roi")
    p_run.add_argument("--yolo-weights", default="models/mta_best.pt")
    p_run.add_argument(
        "--direction", choices=[m.value for m in TransactionMode], default="auto",
        help="hand modu: auto (al/iade sırayla), take (hep alış), return (hep iade)",
    )
    p_run.add_argument("--borrower", default="", help="hand modu: aletleri alan kişi veya masa")
    p_run.add_argument("--no-aruco", action="store_true")
    p_run.add_argument("--no-display", action="store_true")
    p_run.add_argument("--realtime", action="store_true")
    p_run.add_argument("--missing-sec", type=float, default=3.0)
    p_run.add_argument("--return-sec", type=float, default=2.0)
    p_run.add_argument("--max-frames", type=int, default=None)
    p_run.add_argument("--save-preview", default=None)
    p_run.add_argument("--output-video", default=None)
    p_run.add_argument("--log-dir", default="data/logs")

    # calibrate
    p_cal = sub.add_parser("calibrate", help="İnteraktif bölge (ROI) kalibrasyon aracını aç")
    p_cal.add_argument("--source", default="0", help="Video, görüntü, webcam (0) veya URL")
    p_cal.add_argument("--zones", default="configs/custom_zones.json")
    p_cal.add_argument("--reference", default="data/reference_custom.png")

    # report
    p_rep = sub.add_parser("report", help="Gün sonu özet raporunu oluştur ve yazdır")
    p_rep.add_argument("--log-dir", default="data/logs")
    p_rep.add_argument("--zones", default="configs/demo_zones.json")
    p_rep.add_argument("--date", default=None, help="YYYY-AA-GG")
    p_rep.add_argument("--limit", type=int, default=20)

    # web
    p_web = sub.add_parser("web", help="Telefondan izlemek için salt okunur web panosunu aç")
    p_web.add_argument("--port", type=int, default=8080)
    p_web.add_argument("--host", default="0.0.0.0", help="Yalnızca bu bilgisayardan açılsın isterseniz 127.0.0.1")
    p_web.add_argument("--log-dir", default=None, help="Kayıt klasörü (varsayılan: uygulamanın kullandığı)")

    # aruco-sheet
    p_aru = sub.add_parser("aruco-sheet", help="Yazdırılabilir ArUco işaretçi sayfası üret")
    p_aru.add_argument("--output", default="assets/aruco_markers_sheet.png")
    p_aru.add_argument("--marker-px", type=int, default=260)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    _ensure_utf8_console()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        return _cmd_gui(
            argparse.Namespace(
                config=None, source=None, zones=None, reference=None, mode=None, auto_start=False
            )
        )
    if args.command == "gui":
        return _cmd_gui(args)
    if args.command == "demo":
        return _cmd_demo(args)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "calibrate":
        return _cmd_calibrate(args)
    if args.command == "report":
        return _cmd_report(args)
    if args.command == "web":
        return _cmd_web(args)
    if args.command == "aruco-sheet":
        return _cmd_aruco_sheet(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
