"""The read-only web panel and the camera check, both against real local servers."""

from __future__ import annotations

import contextlib
import io
import json
import re
import sqlite3
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.handheld import HandheldSession
from src.logger import EventLogger
from src.models import EventType, ItemEvent
from src.vision.stream_check import check, describe, main, normalise, without_password
from src.web_panel import PAGE, create_server, read_state

NOW = datetime(2026, 1, 5, 17, 0, 0)


class WebPanelTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.logger = EventLogger(log_dir=tmp.name)
        self.addCleanup(self.logger.close)
        self.session = HandheldSession(stock={"izeltas_tornavida": 4})
        self.server = create_server("127.0.0.1", 0, lambda: read_state(self.logger.db_path, 120, {"izeltas_tornavida": 4}, NOW))
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def log(self, cls: str, kind: EventType, minutes: float, who: str = "") -> None:
        self.session.borrower = who
        self.logger.log_events([self.session.record(cls, kind, NOW - timedelta(minutes=minutes))])

    def state(self) -> Any:
        with urllib.request.urlopen(f"{self.url}/api/state", timeout=5) as answer:
            self.assertEqual(answer.headers["Content-Type"], "application/json; charset=utf-8")
            return json.loads(answer.read().decode("utf-8"))

    def test_shows_what_is_out_while_the_app_keeps_writing(self) -> None:
        self.assertEqual((self.state()["out"], self.state()["events"]), ([], []))
        self.log("izeltas_tornavida", EventType.TAKEN, 10, "Şule Öğüt")
        self.log("izeltas_tornavida", EventType.TAKEN, 150, "Ali")
        self.log("makas", EventType.TAKEN, 60)
        self.log("makas", EventType.RETURNED, 30)
        state = self.state()
        self.assertEqual([(r["name"], r["borrower"], r["overdue"]) for r in state["out"]],
                         [("İzeltaş Tornavida", "Ali", True), ("İzeltaş Tornavida", "Şule Öğüt", False)])
        self.assertEqual((state["out"][1]["out_sec"], state["total"]), (600, 49))
        self.assertEqual([(e["name"], e["label"]) for e in state["events"]][:2], [("İzeltaş Tornavida", "Alındı"), ("Makas", "Geri kondu")])

    def test_board_events_do_not_mix_into_the_list_of_tools_out(self) -> None:
        self.logger.log_events([ItemEvent(NOW, "cekic", "Çekiç", EventType.TAKEN, 0.9)])
        state = self.state()
        self.assertEqual((state["out"], len(state["events"])), ([], 1))

    def test_only_reading_is_possible(self) -> None:
        for path, method, code in (("/", "GET", 200), ("/", "HEAD", 200), ("/api/state", "POST", 501), ("/api/state", "DELETE", 501),
                                   ("/../main.py", "GET", 404), ("/inventory.db", "GET", 404)):
            request = urllib.request.Request(self.url + path, method=method, data=b"x" if method == "POST" else None)
            try:
                with urllib.request.urlopen(request, timeout=5) as answer:
                    got = answer.status
            except urllib.error.HTTPError as exc:
                got = exc.code
                exc.close()
            self.assertEqual(got, code, (method, path))

    def test_a_missing_database_is_an_answer_not_a_crash(self) -> None:
        with self.assertRaises(sqlite3.Error):
            read_state(Path(self.logger.log_dir) / "yok.db", 120, {}, NOW)
        self.assertFalse((Path(self.logger.log_dir) / "yok.db").exists())

    def test_page_never_inserts_names_as_html(self) -> None:
        page = PAGE.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"innerHTML|insertAdjacentHTML|document\.write|https?://", page))
        self.assertIn('<html lang="tr">', page)


class PhoneCamera(BaseHTTPRequestHandler):
    """A phone that streams MJPEG at /video, a still picture at /donmus and wants a password at /sifreli."""

    def do_GET(self) -> None:
        if self.path not in ("/video", "/donmus"):
            self.send_error(401 if self.path == "/sifreli" else 404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
        self.end_headers()
        rng = np.random.default_rng(0)
        picture = rng.integers(60, 200, (720, 1280, 3), dtype=np.uint8)
        with contextlib.suppress(OSError):
            for i in range(400):
                if self.path == "/video":
                    cv2.rectangle(picture, (i % 200, 0), (i % 200 + 50, 50), (i % 255, 0, 200), -1)
                data = cv2.imencode(".jpg", picture)[1].tobytes()
                self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n" % (len(data), data))
                time.sleep(0.04)

    def log_message(self, *args: Any) -> None:
        pass


class StreamCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), PhoneCamera)
        cls.server.daemon_threads = True
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"
        threading.Thread(target=cls.server.serve_forever, args=(0.02,), daemon=True).start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_good_camera(self) -> None:
        report = check(self.url, seconds=1.5)
        self.assertEqual((report.exit_code, report.problems, report.resolution), (0, [], (1280, 720)))
        self.assertGreater(report.fps, 8)
        self.assertLess(report.connect_ms, 100)
        text = describe(report)
        for wanted in ("1280 x 720", "FPS", "Ağ gecikmesi", "Kamera hazır"):
            self.assertIn(wanted, text)

    def test_frozen_camera(self) -> None:
        report = check(f"{self.url}/donmus", seconds=1.0)
        self.assertEqual(report.exit_code, 1)
        self.assertIn("donmuş", report.problems[0])

    def test_wrong_address_and_password(self) -> None:
        for path, wanted in (("/yok/yayin", "bu adreste yayın yok"), ("/sifreli", "şifre istiyor")):
            report = check(self.url + path, seconds=0.2, wait=0.5)
            self.assertEqual(report.exit_code, 2)
            self.assertIn(wanted, report.problems[0])
            self.assertTrue(report.advice)

    def test_nothing_at_the_address(self) -> None:
        with contextlib.closing(ThreadingHTTPServer(("127.0.0.1", 0), PhoneCamera).socket) as unused:
            port = unused.getsockname()[1]
        started = time.monotonic()
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            code = main([f"rtsp://ali:gizli@127.0.0.1:{port}/akis"])
        self.assertEqual(code, 2)
        self.assertLess(time.monotonic() - started, 4)
        self.assertIn(f"{port} numaralı portta yayın yok", printed.getvalue())
        self.assertNotIn("gizli", printed.getvalue())

    def test_addresses_as_people_type_them(self) -> None:
        self.assertEqual(normalise("192.168.1.35:8080"), "http://192.168.1.35:8080/video")
        self.assertEqual(normalise("192.168.1.35"), "http://192.168.1.35:8080/video")
        self.assertEqual(normalise("http://192.168.1.35:4747/"), "http://192.168.1.35:4747/video")
        self.assertEqual(normalise("http://192.168.1.35:8080/shot.jpg"), "http://192.168.1.35:8080/shot.jpg")
        self.assertEqual(normalise("0"), 0)
        self.assertEqual(without_password("rtsp://ali:gizli@10.0.0.2/a"), "rtsp://ali:***@10.0.0.2/a")
        self.assertIn("bulunamadı", check("yok.mp4").problems[0])


if __name__ == "__main__":
    unittest.main()
