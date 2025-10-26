#!/usr/bin/env python3
from __future__ import annotations

"""
st-categories-from-h5ad

Infer categories (e.g., species) from var using a YAML config, then compute
per-cell totals and basic flags. Writes outputs to a timestamped analysis folder
derived from the input path, unless --out-dir is provided.
"""

import argparse
from pathlib import Path

from spatialtools.common.paths import resolve_out_dir, default_refs_dir, RunMetadata, write_run_metadata, normalize_path
from spatialtools.categories.inference import infer_var_categories

import scanpy as sc
import numpy as np
import pandas as pd
import scipy.sparse as sp


def main() -> None:
    ap = argparse.ArgumentParser(description="Infer categories from var and compute per-cell totals (stub)")
    ap.add_argument("--h5ad", required=True, type=Path)
    ap.add_argument("--species-config", default=None, type=Path, help="YAML config; defaults to <refs-dir>/species.yml")
    ap.add_argument("--refs-dir", default=None, type=Path)
    ap.add_argument("--out-dir", default=None, type=Path)
    ap.add_argument("--analysis-tag", default=None)
    ap.add_argument("--save-h5ad", action="store_true", help="Write an annotated copy of the input .h5ad into out-dir")
    ap.add_argument("--config", default=None, type=Path, help="Optional YAML config (paths/species settings)")
    args = ap.parse_args()

    # Normalize paths for WSL/Windows hybrid usage
    from spatialtools.common.config import load_config, resolve_paths, cfg_value

    cfg_dict = resolve_paths(load_config(args.config)) if args.config else {}
    in_path = normalize_path(args.h5ad)
    refs_dir = normalize_path(args.refs_dir) if args.refs_dir else normalize_path(cfg_value(cfg_dict, "paths.refs_dir", default_refs_dir()))
    cfg = normalize_path(args.species_config) if args.species_config else normalize_path(cfg_value(cfg_dict, "species.config", refs_dir / "species.yml"))
    # Validate species config path; try sensible fallbacks if missing
    if not cfg.exists():
        candidates = []
        # repo-local refs/species.yml
        repo_root = Path(__file__).resolve().parents[4]
        candidates.append(repo_root / "refs" / "species.yml")
        # user refs dir default
        candidates.append(normalize_path(default_refs_dir() / "species.yml"))
        used = None
        for c in candidates:
            if c.exists():
                print(f"[st-categories-from-h5ad] NOTE: species config not found at {cfg}. Using {c} instead.")
                cfg = c
                used = c
                break
        if used is None:
            raise SystemExit(f"[st-categories-from-h5ad] species config not found: {cfg}")
    # Output dir and analysis tag can be provided via flags or config
    cfg_out_dir = cfg_value(cfg_dict, "paths.out_dir")
    cfg_analysis_tag = cfg_value(cfg_dict, "paths.analysis_tag")
    out_dir = resolve_out_dir(
        input_path=in_path,
        out_dir=args.out_dir or (normalize_path(cfg_out_dir) if cfg_out_dir else None),
        analysis_tag=args.analysis_tag or cfg_analysis_tag,
    )

    meta = RunMetadata(
        input_path=str(args.h5ad),
        input_dir=str(args.h5ad.parent),
        refs_dir=str(refs_dir),
        command="st-categories-from-h5ad",
        params={"species_config": str(cfg)},
    )
    write_run_metadata(out_dir, meta)

    # Load AnnData
    # Resolve common extension mismatches (hd5a vs h5ad)
    if not in_path.exists():
        alt = None
        if in_path.suffix.lower() == ".hd5a":
            alt = in_path.with_suffix(".h5ad")
        elif in_path.suffix.lower() == ".h5ad":
            alt = in_path.with_suffix(".hd5a")
        if alt is not None and alt.exists():
            print(f"[st-categories-from-h5ad] NOTE: Input not found: {in_path}. Using {alt} instead.")
            in_path = alt
    if not in_path.exists():
        raise SystemExit(f"[st-categories-from-h5ad] Input not found: {in_path}")

    adata = sc.read_h5ad(str(in_path), backed=None)

    # Choose counts matrix (prefer 'counts' layer if present)
    if "counts" in adata.layers:
        X = adata.layers["counts"]
    else:
        X = adata.X
    if not sp.issparse(X):
        X = sp.csr_matrix(X)
    X = X.tocsr()

    # Infer categories per gene
    var_df = adata.var.copy()
    cat = infer_var_categories(var_df, cfg)
    adata.var["category"] = cat

    # Compute per-cell totals per category (UMIs) and detected gene counts
    categories = sorted([c for c in cat.dropna().unique().tolist() if isinstance(c, str)])
    totals: dict[str, np.ndarray] = {}
    gene_counts: dict[str, np.ndarray] = {}
    for c in categories:
        mask = cat.fillna("").astype(str).eq(c).to_numpy()
        if mask.any():
            totals[c] = np.asarray(X[:, mask].sum(axis=1)).ravel()
            # Detected genes per cell for this category: count of nonzero entries
            gene_counts[c] = np.asarray((X[:, mask] > 0).sum(axis=1)).ravel()
        else:
            totals[c] = np.zeros((adata.n_obs,), dtype=float)
            gene_counts[c] = np.zeros((adata.n_obs,), dtype=float)

    # Build output dataframe
    out_df = pd.DataFrame(index=adata.obs_names.astype(str))
    for c in categories:
        out_df[f"total_{c}_umis"] = totals[c]
        out_df[f"{c}_genes"] = gene_counts[c]
        out_df[f"has_{c}"] = (totals[c] > 0).astype(bool)

    # Flags and dominant category where applicable
    if len(categories) >= 2:
        arr = np.vstack([totals[c] for c in categories]).T  # shape (cells, C)
        sums = arr.sum(axis=1, keepdims=True) + 1e-12
        fracs = arr / sums
        dom_idx = np.argmax(fracs, axis=1)
        dom = np.array(categories, dtype=object)[dom_idx]
        out_df["dominant_category"] = dom
        # has_multi: more than one category present
        out_df["has_multi"] = (arr > 0).sum(axis=1) > 1

    # Write outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    counts_parquet = out_dir / "cell_category_counts.parquet"
    counts_csv = out_dir / "cell_category_counts.csv"
    out_df.to_parquet(counts_parquet)
    out_df.to_csv(counts_csv)

    print(f"[st-categories-from-h5ad] OK: wrote {counts_parquet}")
    print(f"[st-categories-from-h5ad] OK: wrote {counts_csv}")

    # Optionally write annotated copy of input h5ad (do not modify source)
    if args.save_h5ad:
        # Add species alias and counts into a copy
        adata_out = adata.copy()
        # Ensure we avoid pandas nullable StringArray to keep AnnData writers happy
        # Use plain Python strings (object) or a categorical with object categories
        species_vals = adata.var["category"].astype(str)
        adata_out.var["species"] = pd.Categorical(species_vals)
        # transfer per-cell metrics to obs
        for c in categories:
            adata_out.obs[f"total_{c}_umis"] = out_df.loc[adata_out.obs_names.astype(str), f"total_{c}_umis"].values
            adata_out.obs[f"{c}_genes"] = out_df.loc[adata_out.obs_names.astype(str), f"{c}_genes"].values
            adata_out.obs[f"has_{c}"] = out_df.loc[adata_out.obs_names.astype(str), f"has_{c}"].values
        if "dominant_category" in out_df.columns:
            adata_out.obs["dominant_category"] = out_df.loc[adata_out.obs_names.astype(str), "dominant_category"].values
        if "has_multi" in out_df.columns:
            adata_out.obs["has_multi"] = out_df.loc[adata_out.obs_names.astype(str), "has_multi"].values
        out_h5ad = out_dir / f"{args.h5ad.stem}_with_species.h5ad"
        adata_out.write_h5ad(str(out_h5ad))
        print(f"[st-categories-from-h5ad] OK: wrote annotated h5ad -> {out_h5ad}")


if __name__ == "__main__":
    main()
