from __future__ import annotations

from pathlib import Path
from typing import Any, Optional
import os
import yaml

from .paths import normalize_path, default_refs_dir, default_data_dir


def _get(cfg: dict, path: str, default: Any = None) -> Any:
    cur: Any = cfg
    for seg in path.split("."):
        if not isinstance(cur, dict) or seg not in cur:
            return default
        cur = cur[seg]
    return cur


def load_config(path: Optional[Path]) -> dict:
    if path is None:
        return {}
    p = normalize_path(path)
    if not p.exists():
        raise SystemExit(f"[config] YAML not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def resolve_paths(cfg: dict) -> dict:
    # Normalize and fill defaults for common paths
    paths = cfg.get("paths", {}) if isinstance(cfg.get("paths"), dict) else {}
    refs_dir = normalize_path(paths.get("refs_dir", default_refs_dir()))
    data_dir = normalize_path(paths.get("data_dir", default_data_dir()))
    out_dir = paths.get("out_dir")
    out_dir = normalize_path(out_dir) if out_dir else None
    analysis_tag = paths.get("analysis_tag")
    cfg.setdefault("paths", {})
    cfg["paths"]["refs_dir"] = str(refs_dir)
    cfg["paths"]["data_dir"] = str(data_dir)
    if out_dir:
        cfg["paths"]["out_dir"] = str(out_dir)
    if analysis_tag:
        cfg["paths"]["analysis_tag"] = str(analysis_tag)
    # Species config
    species_cfg = _get(cfg, "species.config")
    if species_cfg:
        cfg.setdefault("species", {})
        cfg["species"]["config"] = str(normalize_path(species_cfg))
    return cfg


def cfg_value(cfg: dict, path: str, default: Any = None) -> Any:
    return _get(cfg, path, default)

