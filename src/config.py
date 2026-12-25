"""Configuration and zone-definition persistence for Atölye CV Takip."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml

from src.borrowers import clean_name
from src.models import ZoneSpec
from src.paths import resolve_path
from src.tool_catalog import CLASS_NAMES

STOCK_FILE = "configs/inventory_stock.yaml"

logger = logging.getLogger(__name__)


@dataclass
class AppConfig:
    """Runtime configuration for Atölye CV Takip."""

    source: Union[str, int] = "data/demo/mta_demo_scenario.mp4"
    zones_path: str = "configs/demo_zones.json"
    reference_path: str = "data/demo/mta_reference.png"
    detector_mode: str = "roi"
    yolo_weights: str = "models/mta_best.pt"
    runtime: str = "auto"  # "auto", "torch" or "onnx": what runs the models, see scripts/export_onnx.py
    use_aruco: bool = True
    missing_confirm_sec: float = 3.0
    return_confirm_sec: float = 2.0
    log_dir: str = "data/logs"
    target_fps: float = 15.0
    loop_video: bool = False
    none_veto_thresh: float = 0.5  # explained in src/detectors/tool_classifier.py
    min_margin_over_none: float = -0.2
    borrower: str = ""  # person or bench that takes the next tool
    recent_borrowers: List[str] = field(default_factory=list)
    overdue_minutes: float = 120.0  # a tool that is out longer is highlighted; 0 switches this off
    sound: bool = True  # short tones for taken, returned and unsure (Windows only)
    serial_port: str = ""  # small display (src/hardware_bridge.py): "", "auto" or a port such as "COM3"
    save_feedback: bool = True  # keep close-ups of corrected tools for training
    feedback_dir: str = "data/feedback_captures"
    stock: Dict[str, int] = field(default_factory=dict)  # changes made in the app to configs/inventory_stock.yaml


_CONFIG_FIELDS = {f.name for f in fields(AppConfig)}


def _normalize_source(value: Any) -> Union[str, int]:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
        return stripped
    return str(value)


def _normalize_frame_size(value: Any) -> Optional[Tuple[int, int]]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (int(value[0]), int(value[1]))
    raise ValueError(f"Geçersiz frame_size değeri: {value!r} (2 elemanlı liste/tuple bekleniyor)")


def _zone_from_dict(raw: Dict[str, Any]) -> ZoneSpec:
    bbox_raw = raw.get("bbox")
    if not isinstance(bbox_raw, (list, tuple)) or len(bbox_raw) != 4:
        raise ValueError(f"Zone '{raw.get('item_id', '?')}' için geçersiz bbox: {bbox_raw!r}")
    bbox: Tuple[int, int, int, int] = (
        int(bbox_raw[0]),
        int(bbox_raw[1]),
        int(bbox_raw[2]),
        int(bbox_raw[3]),
    )
    return ZoneSpec(
        item_id=str(raw["item_id"]),
        name=str(raw.get("name", raw["item_id"])),
        bbox=bbox,
        category=str(raw.get("category", "genel")),
        yolo_class=raw.get("yolo_class"),
        expected_count=int(raw.get("expected_count", 1)),
        low_thresh=float(raw.get("low_thresh", 0.48)),
        high_thresh=float(raw.get("high_thresh", 0.60)),
    )


def _zone_to_dict(zone: ZoneSpec) -> Dict[str, Any]:
    return {
        "item_id": zone.item_id,
        "name": zone.name,
        "bbox": [int(v) for v in zone.bbox],
        "category": zone.category,
        "yolo_class": zone.yolo_class,
        "expected_count": int(zone.expected_count),
        "low_thresh": float(zone.low_thresh),
        "high_thresh": float(zone.high_thresh),
    }


def load_config(path: Optional[Union[str, Path]] = None) -> AppConfig:
    """Load AppConfig from a YAML or JSON file.

    Returns default AppConfig if path is None or the file does not exist.
    """
    if path is None:
        return AppConfig()

    cfg_path = Path(path)
    if not cfg_path.exists():
        return AppConfig()

    text = cfg_path.read_text(encoding="utf-8")
    if not text.strip():
        return AppConfig()

    suffix = cfg_path.suffix.lower()
    if suffix == ".json":
        data = json.loads(text)
    else:
        data = yaml.safe_load(text)

    if not isinstance(data, dict):
        return AppConfig()

    filtered: Dict[str, Any] = {k: v for k, v in data.items() if k in _CONFIG_FIELDS}
    if "source" in filtered:
        filtered["source"] = _normalize_source(filtered["source"])
    if "use_aruco" in filtered:
        filtered["use_aruco"] = bool(filtered["use_aruco"])
    if "loop_video" in filtered:
        filtered["loop_video"] = bool(filtered["loop_video"])
    for key in ("save_feedback", "sound"):
        if key in filtered:
            filtered[key] = bool(filtered[key])
    if "missing_confirm_sec" in filtered:
        filtered["missing_confirm_sec"] = float(filtered["missing_confirm_sec"])
    if "return_confirm_sec" in filtered:
        filtered["return_confirm_sec"] = float(filtered["return_confirm_sec"])
    if "target_fps" in filtered:
        filtered["target_fps"] = float(filtered["target_fps"])

    for key in ("none_veto_thresh", "min_margin_over_none"):
        if key in filtered:
            filtered[key] = float(filtered[key])
    if "overdue_minutes" in filtered:
        filtered["overdue_minutes"] = max(0.0, float(filtered["overdue_minutes"]))
    if "borrower" in filtered:
        filtered["borrower"] = clean_name(filtered["borrower"] or "")
    if "recent_borrowers" in filtered:
        filtered["recent_borrowers"] = [clean_name(n) for n in filtered["recent_borrowers"] or [] if clean_name(n)]
    if "stock" in filtered:
        filtered["stock"] = _stock_counts(filtered["stock"])

    return AppConfig(**filtered)


def _stock_counts(raw: Any) -> Dict[str, int]:
    """Whole numbers from 1 up for known tools; anything else is ignored with a warning."""
    counts: Dict[str, int] = {}
    for cls, value in (raw.items() if isinstance(raw, dict) else ()):
        if cls in CLASS_NAMES and isinstance(value, int) and not isinstance(value, bool) and value >= 1:
            counts[cls] = value
        else:
            logger.warning("Stok adedi atlandı (tanınmayan alet veya geçersiz sayı): %s: %r", cls, value)
    return counts


def load_stock(overrides: Optional[Dict[str, int]] = None, path: Union[str, Path] = STOCK_FILE) -> Dict[str, int]:
    """How many units of every tool the workshop owns: the stock file, then the user's own changes."""
    stock_path = resolve_path(path)
    data = yaml.safe_load(stock_path.read_text(encoding="utf-8")) if stock_path.is_file() else None
    data = data if isinstance(data, dict) else {}
    default = data.get("default", 1)
    default = default if isinstance(default, int) and default >= 1 else 1
    return {**dict.fromkeys(CLASS_NAMES, default), **_stock_counts(data.get("stock_count")), **_stock_counts(overrides)}


def save_config(cfg: AppConfig, path: Union[str, Path]) -> Path:
    """Save AppConfig to a YAML or JSON file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(cfg)

    if out_path.suffix.lower() == ".json":
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        out_path.write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
    return out_path


def load_zones(path: Union[str, Path]) -> Tuple[List[ZoneSpec], Dict[str, Any]]:
    """Load ZoneSpec definitions and metadata from JSON.

    Supports both:
    - list format: ``[{"item_id": ..., "name": ..., "bbox": [x,y,w,h], ...}, ...]``
    - dict format: ``{"reference_image": ..., "frame_size": [w,h], "aruco_enabled": true, "zones": [...]}``
    """
    zones_path = Path(path)
    if not zones_path.exists():
        raise FileNotFoundError(f"Bölge tanım dosyası bulunamadı: {zones_path}")

    raw_data = json.loads(zones_path.read_text(encoding="utf-8"))

    metadata: Dict[str, Any] = {
        "reference_image": None,
        "frame_size": None,
        "aruco_enabled": True,
    }

    if isinstance(raw_data, list):
        zone_entries = raw_data
    elif isinstance(raw_data, dict):
        zone_entries = raw_data.get("zones", [])
        if not isinstance(zone_entries, list):
            raise ValueError(f"'zones' alanı liste olmalıdır: {zones_path}")
        for key, value in raw_data.items():
            if key == "zones":
                continue
            if key == "frame_size":
                metadata["frame_size"] = _normalize_frame_size(value)
            elif key == "aruco_enabled":
                metadata["aruco_enabled"] = bool(value)
            else:
                metadata[key] = value
    else:
        raise ValueError(f"Desteklenmeyen JSON formatı ({type(raw_data).__name__}): {zones_path}")

    zones = [_zone_from_dict(entry) for entry in zone_entries]
    return zones, metadata


def load_zones_list(path: Union[str, Path]) -> List[ZoneSpec]:
    """Convenience helper returning only the list of ZoneSpec objects."""
    zones, _ = load_zones(path)
    return zones


def save_zones(
    path: Union[str, Path],
    zones: List[ZoneSpec],
    reference_image: Optional[str] = None,
    frame_size: Optional[Tuple[int, int]] = None,
    aruco_enabled: bool = True,
) -> Path:
    """Save ZoneSpec list and metadata to a JSON file in dict format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "reference_image": reference_image,
        "frame_size": [int(frame_size[0]), int(frame_size[1])] if frame_size is not None else None,
        "aruco_enabled": bool(aruco_enabled),
        "zones": [_zone_to_dict(z) for z in zones],
    }

    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path
