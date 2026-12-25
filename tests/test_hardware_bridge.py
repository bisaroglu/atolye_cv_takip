"""The serial link to the small display, with a pretend port."""

from __future__ import annotations

import json
import threading
import time
import unittest
from typing import Any, Callable, List

from src.hardware_bridge import MAX_NAME_BYTES, HardwareBridge, encode_line
from src.paths import PROJECT_ROOT
from src.sound import TONES
from src.tool_catalog import CLASS_NAMES, display_name


class Port:
    """Collects what is written; `broken` behaves like a pulled cable."""

    def __init__(self) -> None:
        self.data, self.broken, self.closed = b"", False, False
        self.new = threading.Condition()

    def write(self, line: bytes) -> None:
        if self.broken:
            raise OSError("Aygıt çıkarıldı")
        with self.new:
            self.data += line
            self.new.notify_all()

    def close(self) -> None:
        self.closed = True

    def lines(self) -> List[Any]:
        return [json.loads(line) for line in self.data.decode("utf-8").splitlines()]


def wait_for(condition: Callable[[], bool]) -> bool:
    end = time.monotonic() + 5
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.005)
    return False


class HardwareBridgeTests(unittest.TestCase):
    def bridge(self, open_port: Callable[[str], Any], repeat: float = 60.0) -> HardwareBridge:
        bridge = HardwareBridge("COM9", open_port, repeat_sec=repeat, retry_sec=0.01, boot_sec=0.0)
        self.addCleanup(bridge.close)
        return bridge

    def test_line_is_the_agreed_protocol(self) -> None:
        self.assertEqual(
            encode_line(2, "DeWalt Matkap", "ALINDI"), b'{"out":2,"last":"DeWalt Matkap","event":"ALINDI"}\n'
        )
        self.assertIn("İzeltaş".encode("utf-8"), encode_line(1, "İzeltaş Tornavida"))
        long_name = json.loads(encode_line(1, "ğ" * 80))["last"]
        self.assertEqual(long_name, "ğ" * (MAX_NAME_BYTES // 2))
        self.assertEqual(json.loads(encode_line(1, 'a"b\nc'))["last"], 'a"b\nc')

    def test_every_tool_fits_the_firmware(self) -> None:
        for cls in CLASS_NAMES:
            name = display_name(cls)
            self.assertLessEqual(len(name.encode("utf-8")), MAX_NAME_BYTES)
            self.assertLess(len(encode_line(99, name, "GERI_KONDU")), 160)

    def test_events_and_state(self) -> None:
        port = Port()
        bridge = self.bridge(lambda _name: port)
        self.assertTrue(wait_for(lambda: len(port.lines()) == 1))
        self.assertEqual(port.lines(), [{"out": 0, "last": "", "event": ""}])
        self.assertTrue(bridge.connected)
        bridge.show(1, "Makas", "ALINDI")
        self.assertTrue(wait_for(lambda: len(port.lines()) == 2))
        bridge.show(1)  # nothing new
        bridge.show(0)  # the user took the entry back
        self.assertTrue(wait_for(lambda: len(port.lines()) == 3))
        self.assertEqual(port.lines()[1:], [{"out": 1, "last": "Makas", "event": "ALINDI"}, {"out": 0, "last": "Makas", "event": ""}])

    def test_state_is_repeated_without_the_event(self) -> None:
        port = Port()
        bridge = self.bridge(lambda _name: port, repeat=0.02)
        bridge.show(3, "Çekiç", "GERI_KONDU")
        self.assertTrue(wait_for(lambda: len(port.lines()) > 5))
        self.assertLessEqual(sum(bool(line["event"]) for line in port.lines()), 1)
        self.assertEqual(port.lines()[-1], {"out": 3, "last": "Çekiç", "event": ""})

    def test_reconnects_after_the_cable_was_pulled(self) -> None:
        ports: List[Port] = []

        def open_port(_name: str) -> Port:
            if len(ports) == 1 and not ports[0].closed:
                raise AssertionError("eski bağlantı kapatılmadı")
            ports.append(Port())
            return ports[-1]

        bridge = self.bridge(open_port)
        self.assertTrue(wait_for(lambda: bool(ports) and bool(ports[0].data)))
        ports[0].broken = True
        with self.assertLogs("src.hardware_bridge", "WARNING"):
            bridge.show(2, "Makas", "ALINDI")
            self.assertTrue(wait_for(lambda: len(ports) == 2 and bool(ports[1].data)))
        self.assertEqual(ports[1].lines()[0], {"out": 2, "last": "Makas", "event": ""})

    def test_no_board_is_only_reported(self) -> None:
        def missing(_name: str) -> Port:
            raise OSError("Arduino veya ESP32 bulunamadı")

        with self.assertLogs("src.hardware_bridge", "WARNING") as logs:
            bridge = self.bridge(missing)
            time.sleep(0.1)
            bridge.show(1, "Makas", "ALINDI")
        self.assertEqual(len(logs.output), 1)  # not once per attempt
        self.assertEqual((bridge.connected, bridge.problem), (False, "Arduino veya ESP32 bulunamadı"))

    def test_firmware_speaks_the_same_protocol(self) -> None:
        sketch = (PROJECT_ROOT / "src/firmware/display_serial.ino").read_text(encoding="utf-8")
        for word in ('message["out"]', 'message["last"]', 'message["event"]', "Serial.begin(115200)", "LINE_SIZE = 160"):
            self.assertIn(word, sketch)
        for event in ("ALINDI", "GERI_KONDU"):
            self.assertIn(f'"{event}"', sketch)
            self.assertIn("{" + ", ".join("{%d, %d}" % tone for tone in TONES[event]) + "}", sketch)


if __name__ == "__main__":
    unittest.main()
