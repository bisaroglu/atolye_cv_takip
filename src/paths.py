"""Project-root based path resolution and Unicode-safe image I/O.

Every relative path stored in configs, zone files or passed on the command line is
interpreted relative to the repository root, never the current working directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import cv2
import numpy as np

PathLike = Union[str, Path]

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default_config.yaml"
LOCAL_CONFIG_PATH = PROJECT_ROOT / "configs" / "local_config.yaml"

DEMO_VIDEO = "data/demo/mta_demo_scenario.mp4"
DEMO_ZONES = "configs/demo_zones.json"
DEMO_REFERENCE = "data/demo/mta_reference.png"

CUSTOM_ZONES = "configs/custom_zones.json"
CUSTOM_REFERENCE = "data/reference_custom.png"


def resolve_path(value: PathLike) -> Path:
    """Return an absolute path; relative values are anchored at the project root."""
    p = Path(value).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def is_stream_url(source: Union[str, int]) -> bool:
    return str(source).strip().lower().startswith(("http://", "https://", "rtsp://", "rtsps://"))


def resolve_source(source: Union[str, int]) -> Union[str, int]:
    """Normalise a camera source: webcam index, stream URL, or absolute file path.

    A relative file is looked up in the current directory first (so a path typed in the
    terminal works as expected) and then in the project root.
    """
    if isinstance(source, int):
        return source
    raw = str(source).strip()
    if raw.isdigit():
        return int(raw)
    if is_stream_url(raw):
        return raw
    p = Path(raw).expanduser()
    if not p.is_absolute() and p.is_file():
        return str(p.resolve())
    return str(resolve_path(p))


def to_project_relative(value: PathLike) -> str:
    """Return a portable POSIX path relative to the project root when possible."""
    p = resolve_path(value)
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def protect_demo_file(value: PathLike, demo: str, custom: str) -> str:
    """Redirect writes aimed at a tracked demo file to its user-specific counterpart."""
    return custom if resolve_path(value).resolve() == resolve_path(demo).resolve() else str(value)


def read_image(path: PathLike) -> Optional[np.ndarray]:
    """Read a BGR image. cv2.imread fails on Windows for paths such as 'Masaüstü'."""
    p = Path(path)
    if not p.is_file():
        return None
    data = np.frombuffer(p.read_bytes(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def write_image(path: PathLike, img_bgr: np.ndarray, params: Sequence[int] = ()) -> Path:
    """Write an image, creating parent folders; safe for non-ASCII Windows paths."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(p.suffix or ".png", img_bgr, list(params))
    if not ok:
        raise RuntimeError(f"Görüntü kodlanamadı: {p}")
    p.write_bytes(buf.tobytes())
    return p
