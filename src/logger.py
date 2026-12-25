"""UTF-8-SIG CSV, SQLite, snapshot, and daily Turkish Markdown event logger."""

from __future__ import annotations

import csv
import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from src.models import EventType, ItemEvent, ItemState, TrackedItemStatus
from src.paths import resolve_path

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
]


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
        self._init_db()

    def __enter__(self) -> "EventLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _init_db(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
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
                    notes TEXT
                )
                """
            )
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

    def _write_csv_rows(self, rows_by_date: Dict[str, List[List[Any]]]) -> None:
        for date_str, rows in rows_by_date.items():
            csv_path = self._csv_path_for_date(date_str)
            is_new = not csv_path.exists() or csv_path.stat().st_size == 0
            # Write UTF-8-SIG BOM only when creating the file; append plain UTF-8 afterwards
            # so Excel detects UTF-8 Turkish characters cleanly with no embedded mid-file BOMs.
            encoding = "utf-8-sig" if is_new else "utf-8"
            mode = "w" if is_new else "a"
            with csv_path.open(mode, encoding=encoding, newline="") as f:
                writer = csv.writer(f)
                if is_new:
                    writer.writerow(CSV_COLUMNS)
                writer.writerows(rows)

    def _event_to_records(
        self, event: ItemEvent
    ) -> Tuple[str, List[Any], Tuple[Any, ...]]:
        ts = event.timestamp if isinstance(event.timestamp, datetime) else datetime.now()
        date_str = ts.strftime("%Y-%m-%d")
        ts_iso = ts.isoformat(timespec="seconds")
        ev_type = _event_type_str(event.event_type)
        bbox_str = _format_bbox(event.zone_bbox)
        dur_val = float(event.duration_sec) if event.duration_sec is not None else None
        dur_csv = f"{dur_val:.2f}" if dur_val is not None else ""
        conf_val = float(event.confidence)
        notes_str = event.notes or ""

        csv_row = [
            ts_iso,
            self.session_name,
            event.item_id,
            event.item_name,
            ev_type,
            f"{conf_val:.4f}",
            dur_csv,
            bbox_str,
            notes_str,
        ]
        db_row = (
            ts_iso,
            date_str,
            self.session_name,
            event.item_id,
            event.item_name,
            ev_type,
            conf_val,
            dur_val,
            bbox_str,
            notes_str,
        )
        return date_str, csv_row, db_row

    def log_event(self, event: ItemEvent) -> None:
        """Persist a single ItemEvent to CSV and SQLite."""
        self.log_events([event])

    def log_events(self, events: List[ItemEvent]) -> None:
        """Persist multiple ItemEvent objects atomically to CSV and SQLite."""
        if not events:
            return
        rows_by_date: Dict[str, List[List[Any]]] = {}
        db_rows: List[Tuple[Any, ...]] = []

        for event in events:
            date_str, csv_row, db_row = self._event_to_records(event)
            rows_by_date.setdefault(date_str, []).append(csv_row)
            db_rows.append(db_row)

        with self._lock:
            if self._closed:
                raise RuntimeError("EventLogger kapatılmış; kayıt yazılamıyor.")
            self._write_csv_rows(rows_by_date)
            self._conn.executemany(
                """
                INSERT INTO events (
                    timestamp, event_date, session, item_id, item_name,
                    event_type, confidence, duration_sec, zone_bbox, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                db_rows,
            )
            self._conn.commit()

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

            json_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "timestamp",
                        "session",
                        "item_id",
                        "name",
                        "state",
                        "confidence",
                        "missing_since",
                        "bbox",
                        "total_taken_count",
                        "total_missing_sec",
                    ]
                )
                for row in items_payload:
                    writer.writerow(
                        [
                            ts_iso,
                            self.session_name,
                            row["item_id"],
                            row["name"],
                            row["state"],
                            f"{row['confidence']:.4f}",
                            row["missing_since"] or "",
                            _format_bbox(tuple(row["bbox"])) if row["bbox"] else "",
                            row["total_taken_count"],
                            f"{row['total_missing_sec']:.2f}",
                        ]
                    )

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
            rows = self._conn.execute(
                """
                SELECT timestamp, item_id, item_name, event_type, confidence,
                       duration_sec, zone_bbox, notes
                FROM events
                ORDER BY timestamp DESC, id DESC
                LIMIT ?
                """,
                (lim,),
            ).fetchall()

        events: List[ItemEvent] = []
        for row in rows:
            events.append(
                ItemEvent(
                    timestamp=datetime.fromisoformat(row["timestamp"]),
                    item_id=str(row["item_id"]),
                    item_name=str(row["item_name"]),
                    event_type=_parse_event_type(str(row["event_type"])),
                    confidence=float(row["confidence"]),
                    duration_sec=(
                        float(row["duration_sec"])
                        if row["duration_sec"] is not None
                        else None
                    ),
                    zone_bbox=_parse_bbox(row["zone_bbox"]),
                    notes=str(row["notes"] or ""),
                )
            )
        return events

    def delete_event(self, event: ItemEvent) -> bool:
        """Remove a wrongly logged event from SQLite and the day's CSV; False if it was not found."""
        date_str, _csv_row, db_row = self._event_to_records(event)
        ts_iso, item_id, ev_type = db_row[0], db_row[3], db_row[5]
        with self._lock:
            if self._closed:
                raise RuntimeError("EventLogger kapatılmış; kayıt silinemiyor.")
            cur = self._conn.execute(
                """
                DELETE FROM events WHERE id = (
                    SELECT MAX(id) FROM events WHERE timestamp = ? AND item_id = ? AND event_type = ?
                )
                """,
                (ts_iso, item_id, ev_type),
            )
            self._conn.commit()

            csv_path = self._csv_path_for_date(date_str)
            if csv_path.is_file():
                with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                    rows = list(csv.reader(f))
                key = [ts_iso, item_id, ev_type]
                for i in range(len(rows) - 1, 0, -1):
                    if len(rows[i]) >= 5 and [rows[i][0], rows[i][2], rows[i][4]] == key:
                        del rows[i]
                        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
                            csv.writer(f).writerows(rows)
                        break
        return cur.rowcount > 0

    def get_items_out(self, note_prefix: str) -> Dict[str, datetime]:
        """Items whose last taken/returned event says they are out: item_id -> when they were taken.

        Only events whose notes start with `note_prefix` count, so tools logged by hand are not
        mixed up with the ones tracked on the board.
        """
        with self._lock:
            if self._closed:
                return {}
            rows = self._conn.execute(
                """
                SELECT item_id, event_type, timestamp FROM events
                WHERE event_type IN (?, ?) AND notes LIKE ?
                ORDER BY timestamp ASC, id ASC
                """,
                (EventType.TAKEN.value, EventType.RETURNED.value, note_prefix + "%"),
            ).fetchall()
        out: Dict[str, datetime] = {}
        for row in rows:
            if row["event_type"] == EventType.TAKEN.value:
                out[str(row["item_id"])] = datetime.fromisoformat(row["timestamp"])
            else:
                out.pop(str(row["item_id"]), None)
        return out

    def generate_daily_summary(
        self,
        statuses: Dict[str, TrackedItemStatus],
        target_date: Optional[str] = None,
        export_markdown: bool = True,
    ) -> Dict[str, Any]:
        """Generate daily summary metrics and optionally export Turkish Markdown + JSON."""
        date_str = target_date or datetime.now().strftime("%Y-%m-%d")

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
            "currently_missing": len(missing_items_detail),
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
            md_path.write_text(md_text, encoding="utf-8")
            json_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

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
            "## Şu An Eksik Malzemeler",
            "",
        ]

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
                self._conn.close()
                self._closed = True
