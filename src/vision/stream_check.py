"""Tests a camera for 5 seconds and says in plain words what is wrong with it.

    python -m src.vision.stream_check 0                              webcam
    python -m src.vision.stream_check 192.168.1.35:8080              IP Webcam app on a phone
    python -m src.vision.stream_check rtsp://ad:sifre@192.168.1.40/stream1

Exit code: 0 good, 1 works but with problems, 2 no picture.
"""

from __future__ import annotations

import argparse
import re
import socket
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union
from urllib.parse import urlsplit

if __package__ in (None, ""):  # started as a file instead of with -m
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.camera import CameraStream
from src.paths import is_stream_url, resolve_source

TEST_SEC = 5.0
FIRST_FRAME_SEC = 12.0  # RTSP cameras can take a while to answer
MIN_FPS = 8.0  # the "Elimdeki alet" mode needs a few good looks per second
MIN_SHORT_SIDE = 480
MAX_CONNECT_MS = 150.0
MAX_GAP_SEC = 1.0
DARK_LEVEL = 25.0  # mean brightness out of 255
DEFAULT_PORTS = {"rtsp": 554, "rtsps": 322, "http": 80, "https": 443}


@dataclass
class Report:
    """What was measured. `problems` and `advice` are sentences for the user."""

    source: str
    ok: bool = False
    resolution: Tuple[int, int] = (0, 0)
    fps: float = 0.0
    frames: int = 0
    connect_ms: Optional[float] = None
    first_frame_sec: Optional[float] = None
    longest_gap_sec: float = 0.0
    brightness: float = 0.0
    problems: List[str] = field(default_factory=list)
    advice: List[str] = field(default_factory=list)

    @property
    def exit_code(self) -> int:
        return 2 if not self.ok else 1 if self.problems else 0

    def add(self, problem: str, advice: str = "") -> None:
        self.problems.append(problem)
        if advice:
            self.advice.append(advice)


def normalise(source: Union[str, int]) -> Union[str, int]:
    """Also accepts what people read off the phone: "192.168.1.35:8080" becomes http://192.168.1.35:8080/video."""
    raw = str(source).strip()
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}(:\d+)?", raw):
        return f"http://{raw if ':' in raw else raw + ':8080'}/video"
    if re.fullmatch(r"https?://[^/]+/?", raw):
        return raw.rstrip("/") + "/video"
    return resolve_source(source)


def without_password(source: Union[str, int]) -> str:
    return re.sub(r"(//[^/:@]*):[^/@]*@", r"\1:***@", str(source))


def connect_time(host: str, port: int, tries: int = 3) -> float:
    """Median time in ms to open a connection. Raises OSError if the device does not answer."""
    times = []
    for _ in range(tries):
        started = time.perf_counter()
        socket.create_connection((host, port), timeout=3.0).close()
        times.append((time.perf_counter() - started) * 1000)
    return statistics.median(times)


def _check_network(url: str, report: Report) -> bool:
    """False if there is no point in trying to open the stream."""
    parts = urlsplit(url)
    try:
        host, port = parts.hostname or "", parts.port or DEFAULT_PORTS[parts.scheme.lower()]
    except ValueError:
        report.add("Adresteki port numarası geçersiz.", "Adresi telefondaki uygulamada yazdığı gibi girin.")
        return False
    try:
        report.connect_ms = connect_time(host, port)
    except socket.gaierror:
        report.add(f"'{host}' adresi bulunamadı.", "Adresi telefondaki uygulamada yazdığı gibi, rakamlarla girin.")
        return False
    except ConnectionRefusedError:
        report.add(
            f"{host} açık ama {port} numaralı portta yayın yok.",
            "Telefondaki kamera uygulamasında sunucuyu başlatın ve port numarasını kontrol edin.",
        )
        return False
    except OSError:
        report.add(
            f"{host} cevap vermiyor.",
            "Telefon ile bilgisayar aynı Wi-Fi ağında olmalı. Misafir ağı ve VPN bağlantıyı engeller. "
            "Telefonun IP adresi değişmiş olabilir.",
        )
        return False
    if report.connect_ms > MAX_CONNECT_MS:
        report.add(
            f"Ağ yavaş ({report.connect_ms:.0f} ms).", "Telefonu modeme yaklaştırın ya da 5 GHz Wi-Fi veya kablo kullanın."
        )
    if not url.lower().startswith("http"):
        return True

    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "AtolyeCVTakip/0.1"}), timeout=5.0) as answer:
            kind = answer.headers.get_content_type()
        if kind == "text/html":
            report.add("Bu adres bir web sayfası açıyor, görüntü yayını değil.", "Adresin sonuna /video ekleyin.")
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            report.add("Kamera kullanıcı adı ve şifre istiyor.", "Adresi http://ad:sifre@… biçiminde yazın ya da uygulamada şifreyi kapatın.")
        elif exc.code == 404:
            report.add("Cihaz cevap veriyor ama bu adreste yayın yok.", "IP Webcam için adresin sonu /video, DroidCam için /video ya da /mjpegfeed olur.")
        else:
            report.add(f"Kamera {exc.code} hatası verdi.", "Telefondaki uygulamayı kapatıp yeniden başlatın.")
    except OSError:
        report.add("Kamera bağlantıyı kabul etti ama yayını göndermedi.", "Yayını izleyen başka bir program varsa kapatın.")
    return True


def _measure(source: Union[str, int], seconds: float, wait: float, report: Report) -> None:
    started = time.monotonic()
    first: Optional[np.ndarray] = None
    begin = last_at = started
    seen, light = 0, []
    frozen = True
    # frozen_sec: a reconnect in the middle of the test would spoil the numbers
    with CameraStream(source, target_fps=60.0, frozen_sec=1e9) as stream:
        while time.monotonic() - started < wait + seconds:
            ok, frame, _ = stream.read()
            count, now = stream.get_stats().frame_count, time.monotonic()
            if not ok or frame is None or count == seen:
                if first is None and now - started > wait or first is not None and now - begin >= seconds:
                    break
                time.sleep(0.004)
                continue
            if first is None:
                first, begin = frame, now
                report.first_frame_sec = now - started
                base = count
            else:
                report.longest_gap_sec = max(report.longest_gap_sec, now - last_at)
                frozen = frozen and frame.shape == first.shape and np.array_equal(frame, first)
            seen, last_at = count, now
            light.append(float(frame[::8, ::8].mean()))
            if now - begin >= seconds:
                break
    if first is None:
        return
    end = max(time.monotonic(), last_at)
    report.longest_gap_sec = max(report.longest_gap_sec, end - last_at)
    report.ok = True
    report.frames = seen - base + 1
    report.fps = (seen - base) / max(0.001, end - begin)
    report.resolution = (first.shape[1], first.shape[0])
    report.brightness = statistics.fmean(light)
    if frozen and report.frames > 1:
        report.add("Görüntü donmuş: bütün kareler birbirinin aynısı.", "Kamerayı veya telefondaki uygulamayı yeniden başlatın.")
    elif report.frames == 1:
        report.add("Tek kare geldi, ardından yayın durdu.", "Kamerayı veya telefondaki uygulamayı yeniden başlatın.")


def check(source: Union[str, int], seconds: float = TEST_SEC, wait: float = FIRST_FRAME_SEC) -> Report:
    source = normalise(source)
    report = Report(without_password(source))
    live_url = isinstance(source, str) and is_stream_url(source)
    if live_url and not _check_network(str(source), report):
        return report
    if isinstance(source, str) and not live_url and not Path(source).is_file():
        report.add(f"Dosya bulunamadı: {source}", "Webcam için 0, telefon için ekranındaki adresi yazın.")
        return report
    _measure(source, seconds, wait, report)
    if not report.ok:
        if isinstance(source, int):
            report.add(
                f"{source} numaralı webcam görüntü vermiyor.",
                "Kamerayı kullanan başka program varsa kapatın (Zoom, Teams, Kamera). Windows Ayarları > Gizlilik > Kamera "
                "bölümünde masaüstü uygulamalarına izin verin. Birden çok kamera varsa 1 veya 2 deneyin.",
            )
        elif not report.problems:
            report.add("Bağlantı kuruldu ama görüntü çözülemedi.", "Kamerada H.264 veya MJPEG seçin, adresin sonunu kontrol edin.")
        return report

    if report.fps < MIN_FPS and report.frames > 1:
        report.add(f"Kare hızı düşük ({report.fps:.1f} FPS).", "Uygulamada çözünürlüğü 1280x720'ye düşürün. Karanlıkta kameralar da yavaşlar.")
    if min(report.resolution) < MIN_SHORT_SIDE:
        report.add("Çözünürlük düşük, küçük aletler seçilemeyebilir.", "Kamerayı en az 1280x720 yapın.")
    if report.longest_gap_sec > MAX_GAP_SEC and report.frames > 1:
        report.add(f"Yayın {report.longest_gap_sec:.1f} saniye takıldı.", "Wi-Fi sinyalini güçlendirin.")
    if report.brightness < DARK_LEVEL:
        report.add("Görüntü çok karanlık.", "Merceğin önünü açın, ışığı artırın.")
    return report


def describe(report: Report) -> str:
    def row(name: str, value: str) -> str:
        return f"  {name:<22} {value}"

    lines = ["", f"Kamera testi: {report.source}"]
    if report.connect_ms is not None:
        lines.append(row("Ağ gecikmesi", f"{report.connect_ms:.0f} ms"))
    if report.ok:
        lines += [
            row("Çözünürlük", f"{report.resolution[0]} x {report.resolution[1]}"),
            row("Kare hızı", f"{report.fps:.1f} FPS ({report.frames} kare)"),
            row("İlk görüntü", f"{report.first_frame_sec:.1f} sn sonra geldi"),
            row("En uzun duraksama", f"{report.longest_gap_sec * 1000:.0f} ms"),
            row("Parlaklık", f"%{report.brightness / 2.55:.0f}"),
        ]
    title = {0: "SONUÇ: Kamera hazır.", 1: "SONUÇ: Görüntü geliyor ama düzeltilmesi gerekenler var.", 2: "SONUÇ: Görüntü alınamadı."}
    lines += ["", title[report.exit_code]]
    lines += [f"  Sorun: {p}" for p in report.problems] + [f"  Öneri: {a}" for a in report.advice]
    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Kamera bağlantısını dener, sorunu ve çözümünü yazar.")
    parser.add_argument("source", nargs="?", default="0", help="Webcam numarası (0), telefonun adresi veya RTSP adresi")
    parser.add_argument("--seconds", type=float, default=TEST_SEC, help="Ölçüm süresi")
    args = parser.parse_args(argv)
    print(f"{without_password(args.source)} deneniyor, {args.seconds:g} saniye sürer…", flush=True)
    report = check(args.source, args.seconds)
    print(describe(report))
    return report.exit_code


if __name__ == "__main__":
    sys.exit(main())
