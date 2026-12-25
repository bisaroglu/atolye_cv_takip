"""Read-only page for phones on the same Wi-Fi: which tools are out, who has them, what happened last.

    python main.py web --port 8080

It reads the event database next to the running app and cannot change anything. Anyone on the network who knows
the address can open it, so it only shows tool names, the person or bench, and times.
"""

from __future__ import annotations

import json
import logging
import socket
import sqlite3
from contextlib import closing
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List

from src.borrowers import who_has_what
from src.handheld import HAND_NOTE
from src.logger import open_borrows, recent_events
from src.palette import EVENT_STYLE
from src.tool_catalog import CLASS_NAMES, display_name

logger = logging.getLogger(__name__)

PAGE = Path(__file__).with_name("web_panel.html")
RECENT = 30


def read_state(db_path: Path, overdue_minutes: float, stock: Dict[str, int], now: datetime) -> Dict[str, Any]:
    """Everything the page shows, straight from the database, which is opened read-only."""
    with closing(sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        units = [(display_name(unit.class_id), unit) for unit in open_borrows(conn, HAND_NOTE)]
        events = recent_events(conn, RECENT)
    rows = who_has_what(units, now, overdue_minutes)
    return {
        "now": now.isoformat(timespec="seconds"),
        "total": sum(stock.get(cls, 1) for cls in CLASS_NAMES),
        "overdue_minutes": overdue_minutes,
        "out": sorted(rows, key=lambda r: (not r["overdue"], r["taken_at"])),
        "events": [
            {
                "at": ev.timestamp.isoformat(timespec="seconds"),
                "name": ev.item_name,
                "event": ev.event_type.value,
                "label": EVENT_STYLE[ev.event_type][1],
                "borrower": ev.borrower,
            }
            for ev in events
        ],
    }


class _Handler(BaseHTTPRequestHandler):
    server_version = "AtolyeCVTakip"
    sys_version = ""
    timeout = 10  # a phone that went to sleep does not keep a thread
    read: Callable[[], Dict[str, Any]]

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.read_bytes())
        elif path == "/api/state":
            try:
                state = self.read()
            except sqlite3.Error as exc:
                logger.warning("Kayıtlar okunamadı: %s", exc)
                self._send_json(503, {"error": "Kayıtlar şu an okunamıyor."})
            else:
                self._send_json(200, state)
        else:
            self._send_json(404, {"error": "Sayfa yok."})

    do_HEAD = do_GET

    def _send_json(self, code: int, value: Dict[str, Any]) -> None:
        self._send(code, "application/json; charset=utf-8", json.dumps(value, ensure_ascii=False).encode("utf-8"))

    def _send(self, code: int, kind: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; img-src data:; frame-ancestors 'none'",
        )
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("%s %s", self.address_string(), format % args)


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows this option would let two programs share the port without an error
    allow_reuse_address = not hasattr(socket, "SO_EXCLUSIVEADDRUSE")


def create_server(host: str, port: int, read: Callable[[], Dict[str, Any]]) -> ThreadingHTTPServer:
    handler = type("Handler", (_Handler,), {"read": staticmethod(read)})
    return _Server((host, port), handler)


def lan_addresses() -> List[str]:
    """This computer's address on the local network, as other devices see it."""
    with closing(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)) as probe:
        try:
            probe.connect(("192.0.2.1", 9))  # sends nothing, only picks the network card
            address = probe.getsockname()[0]
        except OSError:
            return []
    return [] if address.startswith(("127.", "0.")) else [address]
