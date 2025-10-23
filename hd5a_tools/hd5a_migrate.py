#!/usr/bin/env python
from __future__ import annotations
import json, math, os, re, sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

try:
    import yaml  # PyYAML only
except Exception:
    sys.stderr.write("PyYAML required. Install: conda install -c conda-forge pyyaml\n")
    raise

# -------- YAML -------
def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)

# ----- dotted paths ---
_DOT_SEG = re.compile(r"(?P<key>[^.\[\]]+)|\[(?P<idx>\d+)\]")

def get_by_path(obj: Any, dotted: str, default: Any=None) -> Any:
    if not dotted:
        return obj
    cur = obj
    for m in _DOT_SEG.finditer(dotted):
        if m.group("key") is not None:
            k = m.group("key")
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                return default
        else:
            i = int(m.group("idx"))
            if isinstance(cur, list) and 0 <= i < len(cur):
                cur = cur[i]
            else:
                return default
    return cur

# ----- transforms -----
def _bytes_to_str(x): return x.decode("utf-8","ignore") if isinstance(x,(bytes,bytearray)) else x
def _to_int(x):
    try:
        if x is None: return None
        return int(x)
    except Exception:
        try: return int(float(str(x)))
        except Exception: return None
def _to_float(x):
    try:
        if x is None: return None
        return float(x)
    except Exception: return None

TRANSFORMS = {
    "bytes_to_str": _bytes_to_str,
    "int": _to_int,
    "float": _to_float,
    "lower": lambda x: (str(x).lower() if x is not None else None),
    "upper": lambda x: (str(x).upper() if x is not None else None),
    "str":   lambda x: (None if x is None else str(x)),
    "identity": lambda x: x,
}

def apply_transforms(val, names: List[str] | None):
    v = val
    if not names: return v
    for t in names:
        fn = TRANSFORMS.get(t)
        if not fn:
            raise ValueError(f"Unknown transform: {t}")
        v = fn(v)
    return v

# ----- filters -------
def _iter_records(doc: Any, record_path: str | None) -> Iterable[Any]:
    if record_path in (None, "", "."):
        if isinstance(doc, list): return doc
        if isinstance(doc, dict): return [doc]
        raise ValueError("Top-level JSON must be list or dict when record_path empty.")
    node = get_by_path(doc, record_path, default=None)
    if node is None: raise ValueError(f"record_path '{record_path}' not found")
    if isinstance(node, list): return node
    if isinstance(node, dict): return [node]
    raise ValueError(f"record_path '{record_path}' not list/dict")

def record_passes(rec: dict, filters: List[dict]) -> bool:
    for f in filters or []:
        path, op, val = f.get("path"), f.get("op","eq"), f.get("value")
        cur = get_by_path(rec, path, default=None)
        ok = True
        if   op=="eq":    ok = (cur == val)
        elif op=="ne":    ok = (cur != val)
        elif op=="lt":    ok = (cur is not None and val is not None and cur <  val)
        elif op=="le":    ok = (cur is not None and val is not None and cur <= val)
        elif op=="gt":    ok = (cur is not None and val is not None and cur >  val)
        elif op=="ge":    ok = (cur is not None and val is not None and cur >= val)
        elif op=="in":    ok = (cur in (val or []))
        elif op=="notin": ok = (cur not in (val or []))
        elif op=="regex": ok = (re.search(str(val), str(cur) if cur is not None else "") is not None)
        else: raise ValueError(f"Unknown filter op: {op}")
        if not ok: return False
    return True

def project(rec: dict, mapping: List[dict]) -> dict:
    out = {}
    for m in mapping:
        name = m["name"]
        src  = m.get("path", name)
        default = m.get("default", None)
        trans   = m.get("transforms", [])
        val = get_by_path(rec, src, default)
        out[name] = apply_transforms(val, trans)
    return out

# ----- public: parse → list[dict] ----------
def migrate_rows_from_config(cfg: Dict[str,Any]) -> Tuple[list[dict], dict]:
    input_cfg  = cfg["input"]
    mapping    = cfg["mapping"]
    filters    = cfg.get("filters", [])
    src_path   = input_cfg["path"]
    fmt        = input_cfg.get("format","json")  # json|jsonl
    record_path= input_cfg.get("record_path", None)

    rows: list[dict] = []
    if fmt == "jsonl":
        with open(src_path,"r") as f:
            for line in f:
                if not line.strip(): continue
                rec = json.loads(line)
                if not record_passes(rec, filters): continue
                rows.append(project(rec, mapping))
    else:
        with open(src_path,"r") as f:
            doc = json.load(f)
        for rec in _iter_records(doc, record_path):
            if not record_passes(rec, filters): continue
            rows.append(project(rec, mapping))

    stats = {"rows": len(rows), "source": src_path}
    return rows, stats
