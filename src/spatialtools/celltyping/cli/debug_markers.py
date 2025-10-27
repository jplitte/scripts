#!/usr/bin/env python3
from __future__ import annotations

"""
st-celltyping-debug

Inspect marker gene IDs vs. AnnData var to diagnose mismatches.

Usage examples:
  # Using an explicit combined markers file (Parquet/CSV/TSV)
  st-celltyping-debug --h5ad path/to/data.h5ad --markers path/to/markers.parquet

  # Resolve markers via config/category (uses the same base_dir/categories as st-celltyping)
  st-celltyping-debug --h5ad path/to/data.h5ad --config configs/spatialtools.yml --category human

Outputs:
  - Prints summary of candidate ID columns on both sides
  - Prints intersection counts across combinations (marker id col vs AnnData var id col)
  - Prints top 10 cell types by marker count
  - Writes optional CSVs with matched/unmatched IDs when --write-csv is used
"""

import argparse
from pathlib import Path
from typing import List, Dict

import pandas as pd
import numpy as np
import scanpy as sc

from spatialtools.common.paths import normalize_path
from spatialtools.common.config import load_config, resolve_paths, cfg_value


def _read_markers(path: Path) -> pd.DataFrame:
    p = normalize_path(path)
    if not p.exists():
        raise SystemExit(f"[st-celltyping-debug] markers file not found: {p}")
    if str(p).lower().endswith(".parquet"):
        return pd.read_parquet(p)
    if str(p).lower().endswith(".csv"):
        return pd.read_csv(p)
    if str(p).lower().endswith(".rds"):
        try:
            import pyreadr  # type: ignore
        except Exception:
            raise SystemExit("[st-celltyping-debug] Need 'pyreadr' to read .rds markers. pip install pyreadr")
        res = pyreadr.read_r(p)
        for _, v in res.items():
            if isinstance(v, pd.DataFrame):
                return v
        raise SystemExit(f"[st-celltyping-debug] .rds file does not contain a data.frame: {p}")
    return pd.read_csv(p, sep="\t")


def _gather_tsvs(root: Path) -> List[Path]:
    return [q for q in root.rglob("*.tsv") if q.is_file()]


def _normalize_cols(df: pd.DataFrame) -> Dict[str, str]:
    import re

    def norm(s: str) -> str:
        s2 = re.sub(r"[^0-9a-zA-Z]+", "_", str(s).lower()).strip("_")
        s2 = re.sub(r"__+", "_", s2)
        return s2

    return {norm(c): c for c in df.columns}


def _resolve_markers(markers: Path | None, config: Path | None, category: str | None) -> pd.DataFrame:
    if markers is not None:
        return _read_markers(markers)
    if config is None or category is None:
        raise SystemExit("[st-celltyping-debug] Provide --markers or both --config and --category")
    cfg = resolve_paths(load_config(config))
    base_dir = normalize_path(cfg_value(cfg, "celltyping.base_dir", "/mnt/c/Users/jpl263/data/refs/cell_typing"))
    cat_dir = base_dir / str(category)
    # Prefer combined_file if present
    rules = None
    for item in (cfg_value(cfg, "celltyping.categories", []) or []):
        if str(item.get("name")) == str(category):
            rules = item
            break
    if rules and rules.get("combined_file"):
        cf = normalize_path(rules.get("combined_file"))
        if not cf.exists():
            cf = normalize_path(cat_dir / rules.get("combined_file"))
        if cf.exists():
            return _read_markers(cf)
    # Else prefer .rds if present, otherwise merge TSVs in category folder
    rds_files = list(cat_dir.glob("*.rds"))
    if rds_files:
        return _read_markers(rds_files[0])
    files = _gather_tsvs(cat_dir)
    if not files:
        raise SystemExit(f"[st-celltyping-debug] No TSVs found under {cat_dir}")
    frames = []
    for f in files:
        try:
            frames.append(pd.read_csv(f, sep="\t"))
        except Exception as e:
            print(f"[st-celltyping-debug] WARN: failed to read {f}: {e}")
    if not frames:
        raise SystemExit(f"[st-celltyping-debug] No readable TSVs under {cat_dir}")
    return pd.concat(frames, ignore_index=True)


def _candidate_marker_ids(mdf: pd.DataFrame) -> Dict[str, pd.Series]:
    cols_map = _normalize_cols(mdf)
    candidates = [
        "gene_symbol",
        "symbol",
        "gene",
        "gene_name",
        "hgnc_symbol",
        "ensembl_gene_id",
        "gene_id",
        "ensgid",
        "enstid",
    ]
    out: Dict[str, pd.Series] = {}
    for key in candidates:
        if key in cols_map:
            s = mdf[cols_map[key]].astype(str)
            # Strip version suffix after '.' for Ensembl-like IDs
            out[key] = s.str.replace(r"\..*$", "", regex=True)
    return out


def _candidate_var_ids(adata) -> Dict[str, pd.Series]:
    var = adata.var.copy()
    out: Dict[str, pd.Series] = {}
    out["var_names"] = pd.Series(adata.var_names.astype(str)).str.replace(r"\..*$", "", regex=True)
    for key in [
        "gene_symbol",
        "gene_id",
        "ensembl_gene_id",
        "ensgid",
        "enstid",
    ]:
        if key in var.columns:
            out[key] = var[key].astype(str).str.replace(r"\..*$", "", regex=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect marker IDs vs AnnData genes")
    ap.add_argument("--h5ad", required=True, type=Path)
    ap.add_argument("--markers", default=None, type=Path, help="Markers Parquet/CSV/TSV")
    ap.add_argument("--config", default=None, type=Path)
    ap.add_argument("--category", default=None)
    ap.add_argument("--max-print", type=int, default=20)
    ap.add_argument("--write-csv", action="store_true")
    args = ap.parse_args()

    # Load data
    adata = sc.read_h5ad(str(normalize_path(args.h5ad)), backed=None)
    mdf = _resolve_markers(args.markers, args.config, args.category)

    print(f"[debug] AnnData: {adata.n_obs} cells x {adata.n_vars} genes")
    print(f"[debug] Markers: {len(mdf)} rows, columns={list(mdf.columns)[:10]}{'...' if mdf.shape[1]>10 else ''}")

    # Candidate columns
    mid_cols = _candidate_marker_ids(mdf)
    vid_cols = _candidate_var_ids(adata)
    if not mid_cols:
        print("[debug] No recognized marker ID columns found; check markers schema.")
    if not vid_cols:
        print("[debug] No recognized var ID columns found; check adata.var.")

    # Show candidates
    print("[debug] Marker ID candidates:")
    for k, s in mid_cols.items():
        print(f"  - {k}: non-null={s.notna().sum()} unique={s.nunique()}")
    print("[debug] Var ID candidates:")
    for k, s in vid_cols.items():
        print(f"  - {k}: non-null={s.notna().sum()} unique={s.nunique()}")

    # Intersections
    results = []
    for mk, ms in mid_cols.items():
        mset = set(ms.dropna().astype(str))
        for vk, vs in vid_cols.items():
            vset = set(vs.dropna().astype(str))
            inter = len(mset & vset)
            results.append((mk, vk, inter, len(mset), len(vset)))
    if results:
        print("[debug] Intersections (marker_col vs var_col):")
        for mk, vk, inter, mlen, vlen in sorted(results, key=lambda x: x[2], reverse=True)[:10]:
            print(f"  {mk:16s} vs {vk:16s} -> matches={inter} (markers={mlen}, var={vlen})")

    # Per-cell-type marker counts (from standardized 'cell_type_norm' if present)
    if 'cell_type_norm' in mdf.columns:
        ct_counts = mdf['cell_type_norm'].astype(str).value_counts()
        print("[debug] Top cell types by marker rows:")
        print(ct_counts.head(args.max_print))

    # Optional CSVs
    if args.write_csv and results:
        outdir = normalize_path(Path("debug_markers_out"))
        outdir.mkdir(parents=True, exist_ok=True)
        # Best matching pair
        best = max(results, key=lambda x: x[2])
        mk, vk, *_ = best
        mset = set(mid_cols[mk].dropna().astype(str))
        vset = set(vid_cols[vk].dropna().astype(str))
        matched = sorted(mset & vset)
        unmatched = sorted(mset - vset)
        pd.Series(matched, name="matched").to_csv(outdir / f"matched_{mk}_vs_{vk}.csv", index=False)
        pd.Series(unmatched, name="unmatched").to_csv(outdir / f"unmatched_{mk}_vs_{vk}.csv", index=False)
        print(f"[debug] Wrote CSVs to {outdir}")


if __name__ == "__main__":
    main()
