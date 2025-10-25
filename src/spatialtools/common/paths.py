from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
import json
from typing import Optional
import os
import platform
import re


DEFAULT_DATA_DIR = Path(r"C:\Users\jpl263\data")
DEFAULT_REFS_DIR = Path(r"C:\Users\jpl263\refs")


_WIN_DRIVE_RE = re.compile(r"^(?P<drive>[A-Za-z]):\\")


def _is_wsl() -> bool:
    try:
        if platform.system().lower() != "linux":
            return False
        rel = platform.release().lower()
        return ("microsoft" in rel) or ("wsl" in rel)
    except Exception:
        return False


def _win_to_wsl(p: str) -> str:
    """Convert a Windows path like C:\\Users\\... to /mnt/c/Users/... for WSL.

    If the path does not look like a Windows path, returns it unchanged.
    """
    s = p.strip().strip("\"")
    m = _WIN_DRIVE_RE.match(s)
    if not m:
        return s
    drive = m.group("drive").lower()
    rest = s[len(m.group(0)) :].replace("\\", "/")
    return f"/mnt/{drive}/{rest}"


def normalize_path(p: str | Path) -> Path:
    """Normalize a path for the current platform.

    - On WSL, convert Windows-style paths to /mnt/<drive>/...
    - Else, return Path(p)
    """
    if isinstance(p, Path):
        s = str(p)
    else:
        s = str(p)
    if _is_wsl():
        s = _win_to_wsl(s)
    return Path(s)


def default_refs_dir() -> Path:
    # Adapt default to WSL if needed
    return normalize_path(DEFAULT_REFS_DIR)


def default_data_dir() -> Path:
    # Adapt default to WSL if needed
    return normalize_path(DEFAULT_DATA_DIR)


def timestamp_for_path(dt: Optional[datetime] = None) -> str:
    d = dt or datetime.now()
    # Filesystem-safe timestamp: YYYYMMDD-HHMMSS
    return d.strftime("%Y%m%d-%H%M%S")


def resolve_out_dir(
    *,
    input_path: Optional[Path] = None,
    input_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    analysis_tag: Optional[str] = None,
) -> Path:
    """Resolve output directory according to path policy.

    - If out_dir is given, return it (created if needed).
    - Else, derive source_dir from input_dir or input_path.parent.
    - Create source_dir / f"analysis_<timestamp>[_<tag>]".
    """
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    src = None
    if input_dir is not None:
        src = Path(input_dir)
    elif input_path is not None:
        src = Path(input_path).parent
    if src is None:
        raise ValueError("resolve_out_dir requires input_dir or input_path when out_dir is not provided")

    suffix = f"_{analysis_tag}" if analysis_tag else ""
    out = src / f"analysis_{timestamp_for_path()}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    return out


@dataclass
class RunMetadata:
    input_path: Optional[str] = None
    input_dir: Optional[str] = None
    refs_dir: Optional[str] = None
    command: Optional[str] = None
    params: Optional[dict] = None
    timestamp: str = timestamp_for_path()


def write_run_metadata(out_dir: Path, meta: RunMetadata) -> Path:
    """Write a small JSON metadata blob describing the run into out_dir.

    Returns the path to the metadata file.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "run_metadata.json"
    with p.open("w", encoding="utf-8") as f:
        json.dump(asdict(meta), f, indent=2)
    return p
