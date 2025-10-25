#!/usr/bin/env python3
from __future__ import annotations

"""
st-celltyping

Run cluster-based labeling using gene_info markers with a Scanpy fallback
for cluster markers. Writes labels back to the h5ad and optionally writes a
new output .h5ad.
"""

import argparse
from pathlib import Path
import os
from typing import List
import scanpy as sc

from spatialtools.celltyping.gene_info_adapter import run_celltyping_with_gene_info
from spatialtools.common.paths import normalize_path
from spatialtools.common.config import load_config, resolve_paths, cfg_value
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description="Cell typing via gene_info markers")
    ap.add_argument("--h5ad", required=True, type=Path)
    ap.add_argument("--markers", default=None, type=Path, help="Optional explicit markers file (Parquet/CSV/TSV)")
    ap.add_argument("--category", default=None, help="Override category/species name to use from config")
    ap.add_argument("--species", default=None, help="Species label to pass to classifier (defaults to category)")
    ap.add_argument("--n-top-markers", type=int, default=50)
    ap.add_argument("--compute-scores", action="store_true")
    ap.add_argument("--out-h5ad", default=None, type=Path)
    ap.add_argument("--export-markers-parquet", default=None, type=Path, help="If set, write the resolved markers to this Parquet file as a combined atlas")
    ap.add_argument("--config", default=None, type=Path, help="YAML config to locate cell-typing references")
    args = ap.parse_args()

    # Resolve config and category
    cfg = resolve_paths(load_config(args.config)) if args.config else {}
    category = args.category or cfg_value(cfg, "celltyping.active_category", None) or "human"
    species = args.species or category

    # Resolve markers
    markers_df = None
    markers_path = None
    if args.markers is not None:
        markers_path = normalize_path(args.markers)
    else:
        # Use config-driven selection
        base_dir = normalize_path(cfg_value(cfg, "celltyping.base_dir", "/mnt/c/Users/jpl263/data/refs/cell_typing"))
        cat_rules = None
        for item in (cfg_value(cfg, "celltyping.categories", []) or []):
            try:
                if str(item.get("name")) == str(category):
                    cat_rules = item
                    break
            except Exception:
                continue
        cat_dir = base_dir / category
        combined = None
        if cat_rules and cat_rules.get("combined_file"):
            combined = cat_rules.get("combined_file")
            # Absolute or relative to category dir
            combined_path = normalize_path(combined)
            if not combined_path.exists():
                combined_path = normalize_path(cat_dir / combined)
            if combined_path.exists():
                markers_path = combined_path
        if markers_path is None:
            # Collect TSV files with include/exclude rules
            include = (cat_rules.get("include") if cat_rules else None) or []
            exclude = (cat_rules.get("exclude") if cat_rules else None) or []
            candidates: List[Path] = []
            if include:
                for inc in include:
                    p = normalize_path(cat_dir / inc)
                    if p.is_dir():
                        candidates.extend(list(p.rglob("*.tsv")))
                    elif p.is_file() and p.suffix.lower() == ".tsv":
                        candidates.append(p)
                    else:
                        # glob relative pattern
                        candidates.extend(list((cat_dir).rglob(str(inc))))
            else:
                candidates = list(cat_dir.rglob("*.tsv"))
            # Apply exclude filters (substring match or explicit path)
            excl_norm = [str(normalize_path(cat_dir / e)) for e in exclude]
            files: List[Path] = []
            for p in candidates:
                sp = str(p)
                if any(x in sp for x in exclude) or sp in excl_norm:
                    continue
                files.append(p)
            if not files and combined:
                raise SystemExit(f"[st-celltyping] No TSVs found under {cat_dir} and combined_file not found: {combined}")
            # Load TSVs and merge
            frames = []
            for f in files:
                try:
                    df = pd.read_csv(f, sep="\t")
                    frames.append(df)
                except Exception as e:
                    print(f"[st-celltyping] WARN: failed to read TSV: {f}: {e}")
            if not frames and combined:
                # fallback already tried combined when markers_path None. Re-check
                combined_path = normalize_path(cat_dir / combined)
                if combined_path.exists():
                    markers_path = combined_path
                else:
                    raise SystemExit(f"[st-celltyping] No valid markers found for category '{category}'")
            elif frames:
                markers_df = pd.concat(frames, ignore_index=True)
                # Ensure schema
                if "species" not in markers_df.columns:
                    markers_df["species"] = str(category)
                if "weight" not in markers_df.columns:
                    markers_df["weight"] = 1.0
                for col in ("gene_symbol", "cell_type_norm", "species"):
                    if col not in markers_df.columns:
                        raise SystemExit(f"[st-celltyping] missing required column in TSV markers: {col}")
                # Normalize dtypes
                markers_df["gene_symbol"] = markers_df["gene_symbol"].astype(str)
                markers_df["cell_type_norm"] = markers_df["cell_type_norm"].astype(str)
                markers_df["species"] = markers_df["species"].astype(str)
                markers_df["weight"] = markers_df["weight"].astype(float)

    # Optionally export markers selection to Parquet for reuse
    if args.export_markers_parquet is not None:
        export_path = normalize_path(args.export_markers_parquet)
        if markers_df is not None:
            df_to_write = markers_df
        elif markers_path is not None:
            # Read the file and write back in Parquet
            mp = str(markers_path)
            if mp.lower().endswith(".parquet"):
                df_to_write = pd.read_parquet(markers_path)
            elif mp.lower().endswith(".csv"):
                df_to_write = pd.read_csv(markers_path)
            else:
                df_to_write = pd.read_csv(markers_path, sep="\t")
        else:
            raise SystemExit("[st-celltyping] No markers resolved to export")
        export_path.parent.mkdir(parents=True, exist_ok=True)
        df_to_write.to_parquet(export_path, index=False)
        print(f"[st-celltyping] exported markers to {export_path}")

    adata = sc.read_h5ad(str(normalize_path(args.h5ad)), backed=None)
    adata = run_celltyping_with_gene_info(
        adata,
        markers_path=markers_path,
        markers_df=markers_df,
        species=species,
        n_top_markers=args.n_top_markers,
        compute_scores=args.compute_scores,
    )
    if args.out_h5ad:
        adata.write_h5ad(str(args.out_h5ad))
        print(f"[st-celltyping] wrote {args.out_h5ad}")
    else:
        print("[st-celltyping] labeling complete (no output file requested)")


if __name__ == "__main__":
    main()
