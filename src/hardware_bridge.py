"""Optional serial link to a small display with LED and buzzer (src/firmware/display_serial.ino).

One JSON object per line, UTF-8, 115200 baud:
    {"out":2,"last":"DeWalt Matkap","event":"ALINDI"}
`out` is the number of tools that are out. `event` is ALINDI or GERI_KONDU right after something happened and
empty in the lines that only repeat the state every few seconds. Those let a display that was plugged in later
catch up, and let it notice when the PC is gone.

Needs pyserial (pip install pyserial). Try a display without a camera:
    python -m src.hardware_bridge            finds the port by itself
    python -m src.hardware_bridge COM3
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, List, Optional

logger = logging.getLogger(__name__)

BAUD = 115200
AUTO = "auto"
REPEAT_SEC = 5.0  # the display reports a lost link after 15 seconds of silence
RETRY_SEC = 3.0
BOOT_SEC = 2.0  # opening the port restarts most boards
MAX_NAME_BYTES = 60  # the firmware reads lines of up to 160 bytes
USB_SERIAL_VENDORS = {0x10C4, 0x1A86, 0x0403, 0x2341, 0x2A03, 0x303A}  # CP210x, CH340, FTDI, Arduino (2), Espressif


def encode_line(out: int, last: str = "", event: str = "") -> bytes:
    name = last.encode("utf-8")[:MAX_NAME_BYTES].decode("utf-8", "ignore")  # never half a letter
    return (json.dumps({"out": int(out), "last": name, "event": event}, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def find_port() -> Optional[str]:
    """First port that looks like an Arduino or ESP32 board."""
    from serial.tools import list_ports

    return next((p.device for p in sorted(list_ports.comports()) if p.vid in USB_SERIAL_VENDORS), None)


def _open_serial(port: str) -> Any:
    try:
        import serial
    except ImportError as exc:
        raise OSError("pyserial kurulu değil (pip install pyserial)") from exc
    name = find_port() if port.lower() == AUTO else port
    if name is None:
        raise OSError("Arduino veya ESP32 bulunamadı")
    try:
        return serial.Serial(name, BAUD, timeout=0, write_timeout=1.0)
    except serial.SerialException as exc:
        logger.debug("%s", exc)
        if "PermissionError" in str(exc) or "Errno 13" in str(exc):
            raise OSError(f"{name} başka bir programda açık (Arduino IDE seri monitörü olabilir)") from exc
        raise OSError(f"{name} açılamadı, kablo takılı mı?") from exc


class HardwareBridge:
    """Sends the state on its own thread and reconnects when the cable was pulled. Never blocks the caller."""

    def __init__(
        self,
        port: str = AUTO,
        open_port: Callable[[str], Any] = _open_serial,
        repeat_sec: float = REPEAT_SEC,
        retry_sec: float = RETRY_SEC,
        boot_sec: float = BOOT_SEC,
    ) -> None:
        self.port = port
        self.connected = False
        self.problem = ""  # why there is no connection, for the user
        self._open_port = open_port
        self._repeat, self._retry, self._boot = repeat_sec, retry_sec, boot_sec
        self._out, self._last = 0, ""
        self._events: Deque[bytes] = deque(maxlen=8)  # while unplugged only the newest ones are worth showing
        self._changed = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="SeriEkran", daemon=True)
        self._thread.start()

    def show(self, out: int, last: str = "", event: str = "") -> None:
        """Tell the display how many tools are out, and what just happened if anything did."""
        if out == self._out and not event:
            return
        self._out, self._last = out, last or self._last
        if event:
            self._events.append(encode_line(out, self._last, event))
        self._changed.set()

    def close(self) -> None:
        self._stop.set()
        self._changed.set()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                link = self._open_port(self.port)
            except Exception as exc:  # pyserial raises several kinds, and none of them may stop the app
                self._failed(str(exc))
                self._stop.wait(self._retry)
                continue
            try:
                self._stop.wait(self._boot)
                self._events.clear()  # what happened before is history, the state line says how things are
                self.connected, self.problem = True, ""
                while not self._stop.is_set():
                    self._changed.clear()
                    lines: List[bytes] = []
                    while self._events:
                        lines.append(self._events.popleft())
                    for line in lines or [encode_line(self._out, self._last)]:
                        link.write(line)
                    self._changed.wait(self._repeat)
            except Exception as exc:
                logger.debug("%s", exc)
                self._failed("ekranla bağlantı koptu")
                self._stop.wait(self._retry)
            finally:
                self.connected = False
                try:
                    link.close()
                except Exception:
                    pass

    def _failed(self, problem: str) -> None:
        if problem != self.problem:
            logger.warning("Seri ekran bağlantısı yok (%s): %s", self.port, problem)
        self.connected, self.problem = False, problem


def main(argv: Optional[List[str]] = None) -> int:
    """Play a short scenario on the display."""
    args = sys.argv[1:] if argv is None else argv
    bridge = HardwareBridge(args[0] if args else AUTO)
    try:
        deadline = time.monotonic() + 10
        while not bridge.connected and time.monotonic() < deadline:
            time.sleep(0.1)
        if not bridge.connected:
            print(f"[HATA] Ekrana bağlanılamadı: {bridge.problem}")
            return 1
        for out, last, event in (
            (1, "DeWalt Akülü Matkap", "ALINDI"),
            (2, "Bosch Sıcak Hava Tabancası", "ALINDI"),
            (1, "DeWalt Akülü Matkap", "GERI_KONDU"),
            (0, "Bosch Sıcak Hava Tabancası", "GERI_KONDU"),
        ):
            print(encode_line(out, last, event).decode("utf-8").strip())
            bridge.show(out, last, event)
            time.sleep(3)
        if not bridge.connected:
            print(f"[HATA] Bağlantı koptu: {bridge.problem}")
            return 1
        print("[OK] Ekranda sayı değiştiyse, LED yanıp söndüyse ve ses duyduysanız bağlantı çalışıyor.")
        return 0
    finally:
        bridge.close()


if __name__ == "__main__":
    sys.exit(main())
