"""UTF-8-SIG CSV, SQLite, snapshot, and daily Turkish Markdown event logger.

SQLite is the source of truth. The CSV files are a copy for Excel: when a day's file cannot be
written (Excel keeps it locked while it is open), the events are safe in SQLite and the file
catches up with the next event.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import sqlite3
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from src.borrowers import units_of, who_has_what
from src.models import BorrowRecord, EventType, ItemEvent, ItemState, TrackedItemStatus
from src.palette import format_duration
from src.paths import resolve_path

log = logging.getLogger(__name__)

CSV_COLUMNS = [
    "timestamp",
    "session",
    "item_id",
    "item_name",
    "event_type",
    "confidence",
    "duration_sec",
    "zone_bbox",
    "notes",
    "borrower",
]
_CSV_KEY = [CSV_COLUMNS.index(c) for c in ("timestamp", "item_id", "event_type", "borrower")]
# Columns added after the first release: old databases get them on the first start
_ADDED_COLUMNS = {"borrower": "TEXT DEFAULT ''", "record_id": "TEXT DEFAULT ''"}
_EVENT_COLUMNS = (
    "timestamp, session, item_id, item_name, event_type, confidence, duration_sec, zone_bbox, notes, borrower, record_id"
)


def _format_bbox(bbox: Optional[Tuple[int, int, int, int]]) -> str:
    if bbox is None:
        return ""
    return ",".join(str(int(v)) for v in bbox)


def _parse_bbox(raw: Optional[str]) -> Optional[Tuple[int, int, int, int]]:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 4:
        return None
    try:
        return (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]))
    except ValueError:
        return None


def _event_type_str(event_type: Union[EventType, str]) -> str:
    if isinstance(event_type, EventType):
        return event_type.value
    return str(event_type)


def _parse_event_type(raw: str) -> EventType:
    for member in EventType:
        if member.value == raw or member.name == raw:
            return member
    return EventType(raw)


def _state_str(state: Union[ItemState, str]) -> str:
    if isinstance(state, ItemState):
        return state.value
    return str(state)


def _write_atomically(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Replace a file in one step: a crash or power cut leaves the old or the new file, never half of one."""
    handle, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding=encoding, newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _csv_text(rows: Iterable[Sequence[Any]]) -> str:
    buffer = io.StringIO(newline="")
    csv.writer(buffer).writerows(rows)
    return buffer.getvalue()


def _as_text(value: str) -> str:
    """Typed text that Excel shows as it is instead of running it as a formula."""
    return f"'{value}" if value[:1] in "=+-@" and value else value


def _csv_row(row: Dict[str, Any]) -> List[Any]:
    """One event the way it is written to the CSV."""
    duration = row["duration_sec"]
    return [
        row["timestamp"],
        row["session"],
        row["item_id"],
        row["item_name"],
        row["event_type"],
        f"{float(row['confidence']):.4f}",
        "" if duration is None else f"{float(duration):.2f}",
        row["zone_bbox"] or "",
        row["notes"] or "",
        _as_text(row["borrower"] or ""),
    ]


def _event_from_row(row: sqlite3.Row) -> ItemEvent:
    return ItemEvent(
        timestamp=datetime.fromisoformat(row["timestamp"]),
        item_id=str(row["item_id"]),
        item_name=str(row["item_name"]),
        event_type=_parse_event_type(str(row["event_type"])),
        confidence=float(row["confidence"]),
        duration_sec=None if row["duration_sec"] is None else float(row["duration_sec"]),
        zone_bbox=_parse_bbox(row["zone_bbox"]),
        notes=str(row["notes"] or ""),
        borrower=str(row["borrower"] or ""),
        record_id=str(row["record_id"] or ""),
    )


def recent_events(conn: sqlite3.Connection, limit: int) -> List[ItemEvent]:
    """Newest first."""
    rows = conn.execute(f"SELECT {_EVENT_COLUMNS} FROM events ORDER BY timestamp DESC, id DESC LIMIT ?", (limit,))
    return [_event_from_row(row) for row in rows]


def open_borrows(conn: sqlite3.Connection, note_prefix: str = "") -> List[BorrowRecord]:
    """Units that are out according to the taken/returned events, oldest first.

    Only events whose notes start with `note_prefix` count, so tools logged by hand are not
    mixed up with the ones tracked on the board.
    """
    rows = conn.execute(
        """
        SELECT id, item_id, event_type, timestamp, borrower, record_id FROM events
        WHERE event_type IN (?, ?) AND substr(notes, 1, ?) = ?
        ORDER BY timestamp ASC, id ASC
        """,
        (EventType.TAKEN.value, EventType.RETURNED.value, len(note_prefix), note_prefix),
    )
    out: List[BorrowRecord] = []
    for row in rows:
        cls, borrower, record_id = str(row["item_id"]), str(row["borrower"] or ""), str(row["record_id"] or "")
        if row["event_type"] == EventType.TAKEN.value:
            taken_at = datetime.fromisoformat(row["timestamp"])
            out.append(BorrowRecord(record_id or f"db{row['id']}", cls, taken_at, borrower))
            continue
        same = [r for r in out if r.class_id == cls]
        # Events of older versions have no record id: the unit that has been out longest came back
        match = next((r for r in same if r.record_id == record_id), None) or next(iter(same), None)
        if match is not None:
            out.remove(match)
    return out


class EventLogger:
    """Persists inventory events to UTF-8-SIG CSV, SQLite, snapshots, and daily reports."""

    def __init__(
        self,
        log_dir: Union[str, Path] = "data/logs",
        session_name: Optional[str] = None,
    ) -> None:
        self.log_dir = resolve_path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.session_name = session_name or datetime.now().strftime("session_%Y%m%d_%H%M%S")
        self.db_path = self.log_dir / "inventory.db"

        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._closed = False
        self._csv_queue: Dict[str, List[Tuple[bool, List[Any]]]] = {}  # day -> (delete?, row) still to be written
        self._init_db()

    def __enter__(self) -> "EventLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _init_db(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            # WAL keeps the file intact through a power cut and lets the web panel read while we write
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    event_date TEXT NOT NULL,
                    session TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    item_name TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    duration_sec REAL,
                    zone_bbox TEXT,
                    notes TEXT,
                    borrower TEXT DEFAULT '',
                    record_id TEXT DEFAULT ''
                )
                """
            )
            present = {row["name"] for row in cur.execute("PRAGMA table_info(events)")}
            for column, kind in _ADDED_COLUMNS.items():
                if column not in present:
                    cur.execute(f"ALTER TABLE events ADD COLUMN {column} {kind}")
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_events_date ON events(event_date)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_events_ts ON events(timestamp)"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS check_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    snapshot_date TEXT NOT NULL,
                    session TEXT NOT NULL,
                    missing_count INTEGER NOT NULL,
                    missing_items_json TEXT NOT NULL,
                    snapshot_path TEXT
                )
                """
            )
            self._conn.commit()

    def _csv_path_for_date(self, date_str: str) -> Path:
        return self.log_dir / f"events_{date_str}.csv"

    def _queue_csv(self, record: Dict[str, Any], delete: bool = False) -> None:
        self._csv_queue.setdefault(record["event_date"], []).append((delete, _csv_row(record)))

    def _flush_csv(self) -> None:
        """Bring the day files up to date. What cannot be written stays queued. The caller holds the lock."""
        for date_str in sorted(self._csv_queue):
            csv_path = self._csv_path_for_date(date_str)
            try:
                self._apply_to_csv(csv_path, self._csv_queue[date_str])
                del self._csv_queue[date_str]
            except OSError as exc:  # Excel locks a file while it is open
                log.warning("CSV yazılamadı, kayıtlar veritabanında: %s (%s)", csv_path.name, exc)

    @staticmethod
    def _apply_to_csv(csv_path: Path, changes: List[Tuple[bool, List[Any]]]) -> None:
        rows: List[List[Any]] = [CSV_COLUMNS]
        if csv_path.exists() and csv_path.stat().st_size > 0:
            only_new = not any(delete for delete, _ in changes)
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.reader(f)
                current = next(reader, []) == CSV_COLUMNS
                if not (only_new and current):
                    # Files of older versions have fewer columns
                    rows += [row + [""] * (len(CSV_COLUMNS) - len(row)) for row in reader]
            if only_new and current:
                with csv_path.open("a", encoding="utf-8", newline="") as f:
                    f.write(_csv_text(row for _, row in changes))
                return
        for delete, row in changes:
            if not delete:
                rows.append(row)
                continue
            for i in range(len(rows) - 1, 0, -1):
                if [rows[i][k] for k in _CSV_KEY] == [row[k] for k in _CSV_KEY]:
                    del rows[i]
                    break
        # The BOM makes Excel read Turkish characters correctly
        _write_atomically(csv_path, _csv_text(rows), "utf-8-sig")

    @property
    def csv_waiting(self) -> List[str]:
        """Names of CSV files that are behind SQLite, usually because Excel has them open."""
        return [self._csv_path_for_date(d).name for d in sorted(self._csv_queue)]

    def _event_record(self, event: ItemEvent) -> Dict[str, Any]:
        ts = event.timestamp if isinstance(event.timestamp, datetime) else datetime.now()
        return {
            "timestamp": ts.isoformat(timespec="seconds"),
            "event_date": ts.strftime("%Y-%m-%d"),
            "session": self.session_name,
            "item_id": event.item_id,
            "item_name": event.item_name,
            "event_type": _event_type_str(event.event_type),
            "confidence": float(event.confidence),
            "duration_sec": None if event.duration_sec is None else float(event.duration_sec),
            "zone_bbox": _format_bbox(event.zone_bbox),
            "notes": event.notes or "",
            "borrower": event.borrower or "",
            "record_id": event.record_id or "",
        }

    def log_event(self, event: ItemEvent) -> None:
        """Persist a single ItemEvent to CSV and SQLite."""
        self.log_events([event])

    def log_events(self, events: List[ItemEvent]) -> None:
        """Persist events: all of them reach SQLite or none does, then the CSV files follow."""
        if not events:
            return
        records = [self._event_record(event) for event in events]
        columns = list(records[0])
        with self._lock:
            if self._closed:
                raise RuntimeError("EventLogger kapatılmış; kayıt yazılamıyor.")
            with self._conn:  # commits, or rolls back when an insert fails
                self._conn.executemany(
                    f"INSERT INTO events ({', '.join(columns)}) VALUES ({', '.join(':' + c for c in columns)})", records
                )
            for record in records:
                self._queue_csv(record)
            self._flush_csv()

    def log_check_snapshot(
        self,
        missing_items: List[TrackedItemStatus],
        now: Optional[datetime] = None,
    ) -> Path:
        """Write an inventory-check snapshot (JSON + UTF-8-SIG CSV + SQLite row)."""
        ts = now or datetime.now()
        date_str = ts.strftime("%Y-%m-%d")
        stamp = ts.strftime("%Y-%m-%d_%H%M%S")
        ts_iso = ts.isoformat(timespec="seconds")

        json_path = self.log_dir / f"check_snapshot_{stamp}.json"
        csv_path = self.log_dir / f"check_snapshot_{stamp}.csv"
        suffix = 1
        while json_path.exists():
            json_path = self.log_dir / f"check_snapshot_{stamp}_{suffix}.json"
            csv_path = self.log_dir / f"check_snapshot_{stamp}_{suffix}.csv"
            suffix += 1

        items_payload: List[Dict[str, Any]] = []
        for item in missing_items:
            items_payload.append(
                {
                    "item_id": item.item_id,
                    "name": item.name,
                    "state": _state_str(item.state),
                    "confidence": round(float(item.confidence), 4),
                    "missing_since": (
                        item.missing_since.isoformat(timespec="seconds")
                        if item.missing_since is not None
                        else None
                    ),
                    "bbox": [int(v) for v in item.bbox] if item.bbox is not None else None,
                    "total_taken_count": int(item.total_taken_count),
                    "total_missing_sec": round(float(item.total_missing_sec), 2),
                    "stock_count": item.stock_count,
                    "units_out": [
                        {"borrower": u.borrower, "taken_at": u.taken_at.isoformat(timespec="seconds")} for u in item.units_out
                    ],
                }
            )

        payload = {
            "timestamp": ts_iso,
            "session": self.session_name,
            "missing_count": len(items_payload),
            "missing_items": items_payload,
        }

        with self._lock:
            if self._closed:
                raise RuntimeError("EventLogger kapatılmış; snapshot yazılamıyor.")

            _write_atomically(json_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            header = [
                "timestamp", "session", "item_id", "name", "state", "confidence", "missing_since", "bbox",
                "total_taken_count", "total_missing_sec", "out_count", "borrowers",
            ]
            table = [
                [
                    ts_iso, self.session_name, row["item_id"], row["name"], row["state"], f"{row['confidence']:.4f}",
                    row["missing_since"] or "", _format_bbox(tuple(row["bbox"])) if row["bbox"] else "",
                    row["total_taken_count"], f"{row['total_missing_sec']:.2f}", len(row["units_out"]) or 1,
                    _as_text(", ".join(u["borrower"] for u in row["units_out"] if u["borrower"])),
                ]
                for row in items_payload
            ]
            _write_atomically(csv_path, _csv_text([header, *table]), "utf-8-sig")

            self._conn.execute(
                """
                INSERT INTO check_snapshots (
                    timestamp, snapshot_date, session, missing_count,
                    missing_items_json, snapshot_path
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    ts_iso,
                    date_str,
                    self.session_name,
                    len(items_payload),
                    json.dumps(items_payload, ensure_ascii=False),
                    str(json_path),
                ),
            )
            self._conn.commit()

        return json_path

    def get_recent_events(self, limit: int = 50) -> List[ItemEvent]:
        """Return up to `limit` most recent events from SQLite (newest first)."""
        lim = max(0, int(limit))
        if lim == 0:
            return []
        with self._lock:
            if self._closed:
                return []
            return recent_events(self._conn, lim)

    def delete_event(self, event: ItemEvent) -> bool:
        """Remove a wrongly logged event from SQLite and the day's CSV; False if it was not found."""
        record = self._event_record(event)
        with self._lock:
            if self._closed:
                raise RuntimeError("EventLogger kapatılmış; kayıt silinemiyor.")
            with self._conn:
                cur = self._conn.execute(
                    """
                    DELETE FROM events WHERE id = (
                        SELECT MAX(id) FROM events
                        WHERE timestamp = :timestamp AND item_id = :item_id AND event_type = :event_type
                          AND record_id = :record_id
                    )
                    """,
                    record,
                )
            if cur.rowcount > 0:
                self._queue_csv(record, delete=True)
                self._flush_csv()
        return cur.rowcount > 0

    def get_open_borrows(self, note_prefix: str = "") -> List[BorrowRecord]:
        """Units that are out according to the taken/returned events, see open_borrows."""
        with self._lock:
            return [] if self._closed else open_borrows(self._conn, note_prefix)

    def get_items_out(self, note_prefix: str) -> Dict[str, datetime]:
        """item_id -> when the unit that has been out longest was taken, for every item that is out."""
        out: Dict[str, datetime] = {}
        for record in self.get_open_borrows(note_prefix):
            out.setdefault(record.class_id, record.taken_at)
        return out

    def generate_daily_summary(
        self,
        statuses: Dict[str, TrackedItemStatus],
        target_date: Optional[str] = None,
        export_markdown: bool = True,
        overdue_minutes: float = 0,
        units_out: Optional[Sequence[Tuple[str, BorrowRecord]]] = None,
    ) -> Dict[str, Any]:
        """Generate daily summary metrics and optionally export Turkish Markdown + JSON.

        `units_out` are the (name, record) pairs that are out now, for callers that have no statuses.
        """
        now = datetime.now()
        date_str = target_date or now.strftime("%Y-%m-%d")
        who = who_has_what(units_of(statuses.values()) if units_out is None else units_out, now, overdue_minutes)

        with self._lock:
            if self._closed:
                raise RuntimeError("EventLogger kapatılmış; özet üretilemiyor.")
            rows = self._conn.execute(
                """
                SELECT item_id, item_name, event_type, duration_sec
                FROM events
                WHERE event_date = ?
                ORDER BY timestamp ASC, id ASC
                """,
                (date_str,),
            ).fetchall()

        total_taken = 0
        total_returned = 0
        total_check_missing = 0
        return_durations: List[float] = []
        item_stats: Dict[str, Dict[str, Any]] = {}

        for row in rows:
            item_id = str(row["item_id"])
            item_name = str(row["item_name"])
            ev_type = str(row["event_type"])
            dur = float(row["duration_sec"]) if row["duration_sec"] is not None else None

            entry = item_stats.setdefault(
                item_id,
                {
                    "item_id": item_id,
                    "item_name": item_name,
                    "taken_count": 0,
                    "returned_count": 0,
                    "total_missing_sec": 0.0,
                },
            )
            if ev_type == EventType.TAKEN.value:
                total_taken += 1
                entry["taken_count"] += 1
            elif ev_type == EventType.RETURNED.value:
                total_returned += 1
                entry["returned_count"] += 1
                if dur is not None and dur >= 0.0:
                    return_durations.append(dur)
                    entry["total_missing_sec"] += dur
            elif ev_type == EventType.CHECK_MISSING.value:
                total_check_missing += 1

        # Enrich total_missing_sec with tracker cumulative data if present
        for item_id, st in statuses.items():
            if item_id in item_stats:
                item_stats[item_id]["total_missing_sec"] = round(
                    max(float(item_stats[item_id]["total_missing_sec"]), float(st.total_missing_sec)),
                    2,
                )

        most_used_items = sorted(
            [
                {
                    "item_id": v["item_id"],
                    "item_name": v["item_name"],
                    "taken_count": int(v["taken_count"]),
                    "returned_count": int(v["returned_count"]),
                    "total_missing_sec": round(float(v["total_missing_sec"]), 2),
                }
                for v in item_stats.values()
                if v["taken_count"] > 0 or v["returned_count"] > 0
            ],
            key=lambda x: (-x["taken_count"], -x["total_missing_sec"], x["item_id"]),
        )

        missing_items_detail: List[Dict[str, Any]] = []
        for st in statuses.values():
            if st.state in (ItemState.MISSING, ItemState.SUSPECT_RETURNED):
                missing_items_detail.append(
                    {
                        "item_id": st.item_id,
                        "name": st.name,
                        "state": _state_str(st.state),
                        "confidence": round(float(st.confidence), 4),
                        "missing_since": (
                            st.missing_since.isoformat(timespec="seconds")
                            if st.missing_since is not None
                            else None
                        ),
                        "bbox": [int(v) for v in st.bbox] if st.bbox is not None else None,
                        "total_taken_count": int(st.total_taken_count),
                        "total_missing_sec": round(float(st.total_missing_sec), 2),
                    }
                )

        avg_missing_sec = (
            round(sum(return_durations) / len(return_durations), 2)
            if return_durations
            else 0.0
        )

        summary: Dict[str, Any] = {
            "date": date_str,
            "session": self.session_name,
            "total_items": len(statuses),
            "currently_missing": len(who) or len(missing_items_detail),
            "overdue_minutes": overdue_minutes,
            "who_has_what": who,
            "total_taken_events": total_taken,
            "total_returned_events": total_returned,
            "total_check_missing_events": total_check_missing,
            "most_used_items": most_used_items,
            "avg_missing_sec": avg_missing_sec,
            "missing_items_detail": missing_items_detail,
            "report_path": None,
            "json_report_path": None,
        }

        if export_markdown:
            md_path = self.log_dir / f"daily_summary_{date_str}.md"
            json_path = self.log_dir / f"daily_summary_{date_str}.json"
            summary["report_path"] = str(md_path)
            summary["json_report_path"] = str(json_path)

            md_text = self._render_markdown_summary(summary)
            _write_atomically(md_path, md_text)
            _write_atomically(json_path, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

        return summary

    def _render_markdown_summary(self, summary: Dict[str, Any]) -> str:
        lines: List[str] = [
            f"# Günlük Atölye Envanter Özeti — {summary['date']}",
            "",
            f"- **Oturum:** `{summary['session']}`",
            f"- **Toplam Takip Edilen Malzeme:** {summary['total_items']}",
            f"- **Şu An Eksik Malzeme:** {summary['currently_missing']}",
            f"- **Toplam Alma (ALINDI) Olayı:** {summary['total_taken_events']}",
            f"- **Toplam İade (GERI_KONDU) Olayı:** {summary['total_returned_events']}",
            f"- **Kontrol Eksik Kaydı:** {summary['total_check_missing_events']}",
            f"- **Ortalama Dışarıda Kalma Süresi:** {summary['avg_missing_sec']:.2f} sn",
            "",
            "## Kimde Ne Var?",
            "",
        ]
        if summary["who_has_what"]:
            lines.append("| Kişi / Masa | Alet | Alındığı Zaman | Geçen Süre | Durum |")
            lines.append("| :--- | :--- | :--- | ---: | :--- |")
            for unit in summary["who_has_what"]:
                person = unit["borrower"].replace("|", "\\|")
                taken = datetime.fromisoformat(unit["taken_at"]).strftime("%d.%m.%Y %H:%M")
                lines.append(
                    f"| {person} | {unit['name']} | {taken} | {format_duration(unit['out_sec'])} | "
                    f"{'**GECİKTİ**' if unit['overdue'] else 'Dışarıda'} |"
                )
            if summary["overdue_minutes"] > 0:
                lines.extend(["", f"Gecikme sınırı: {summary['overdue_minutes']:g} dakika."])
        else:
            lines.append("Şu an kimsede alet görünmüyor.")
        lines.extend(["", "## Şu An Eksik Malzemeler", ""])

        missing = summary["missing_items_detail"]
        if missing:
            lines.append("| Malzeme ID | Ad | Durum | Eksik Başlangıç | Güven | Toplam Eksik (sn) |")
            lines.append("| :--- | :--- | :--- | :--- | :---: | ---: |")
            for item in missing:
                lines.append(
                    f"| `{item['item_id']}` | {item['name']} | {item['state']} | "
                    f"{item['missing_since'] or '-'} | {item['confidence']:.2f} | "
                    f"{item['total_missing_sec']:.2f} |"
                )
        else:
            lines.append("Tüm takip edilen malzemeler yerinde görünüyor.")

        lines.extend(["", "## En Çok Kullanılan Malzemeler", ""])
        used = summary["most_used_items"]
        if used:
            lines.append("| Malzeme ID | Ad | Alma | İade | Toplam Eksik (sn) |")
            lines.append("| :--- | :--- | ---: | ---: | ---: |")
            for item in used:
                lines.append(
                    f"| `{item['item_id']}` | {item['item_name']} | "
                    f"{item['taken_count']} | {item['returned_count']} | "
                    f"{item['total_missing_sec']:.2f} |"
                )
        else:
            lines.append("Bu tarih için henüz alma/iade olayı kaydedilmedi.")

        lines.append("")
        return "\n".join(lines)

    def close(self) -> None:
        """Close the SQLite connection cleanly."""
        with self._lock:
            if not self._closed:
                self._flush_csv()
                self._conn.close()
                self._closed = True
