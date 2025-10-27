#!/usr/bin/env python3
from __future__ import annotations

"""
st-ambient-empties

Compare the gene-expression profile of putative empty barcodes (below the cell
calling knee) to the profile of pig cells that contain human signal. A high
similarity suggests the human reads are largely ambient.
"""

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import scanpy as sc

    _HAS_SCANPY = True
except Exception:
    _HAS_SCANPY = False

try:
    import scipy.sparse as sp

    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


def _read_counts(path: Path) -> pd.DataFrame:
    p = Path(path)
    if p.is_dir():
        for name in ("cell_category_counts.parquet", "cell_category_counts.csv"):
            candidate = p / name
            if candidate.exists():
                p = candidate
                break
    if not p.exists():
        raise SystemExit(f"[st-ambient-empties] counts not found: {path}")
    if p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p)
    if "cell_id" in df.columns:
        df = df.set_index("cell_id")
    df.index = df.index.astype(str)
    return df


def _normalize_ids(idx: pd.Index) -> pd.Index:
    return idx.astype(str).str.strip().str.split(":").str[0]


def _summed_profile(X, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.zeros(X.shape[1], dtype=float)
    if _HAS_SCIPY and sp.issparse(X):
        return np.asarray(X[mask].sum(axis=0)).ravel().astype(float)
    return np.asarray(X[mask].sum(axis=0)).ravel().astype(float)


def _plot_top_genes(df: pd.DataFrame, out: Path, top_n: int = 20) -> None:
    top = df.head(top_n)
    plt.figure(figsize=(max(6, top_n * 0.4), 4))
    x = np.arange(len(top))
    width = 0.35
    plt.bar(x - width / 2, top["ambient_frac"], width, label="empties")
    plt.bar(x + width / 2, top["pig_frac"], width, label="pig-with-human")
    plt.xticks(x, top["gene"], rotation=45, ha="right")
    plt.ylabel("fraction")
    plt.title("Top human genes: empties vs pig cells")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare empties vs pig-with-human gene profiles")
    ap.add_argument("--h5ad", required=True, type=Path, help="Annotated h5ad with var['species']")
    ap.add_argument("--counts", required=True, type=Path, help="cell_category_counts parquet/csv")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--pig-cat", default="pig")
    ap.add_argument("--human-cat", default="human")
    ap.add_argument("--cell-flag-column", default=None, help="obs column (bool) marking real cells")
    ap.add_argument("--cell-min-umis", type=float, default=500.0, help="Fallback threshold for calling cells")
    ap.add_argument("--min-human-umis", type=float, default=10.0, help="Minimum human UMIs to consider a pig cell contaminated")
    ap.add_argument("--min-cells", type=int, default=50, help="Minimum cells required per group")
    ap.add_argument("--normalize-ids", action="store_true", help="Normalize barcodes before joining counts<->adata")
    args = ap.parse_args()

    if not _HAS_SCANPY:
        raise SystemExit("[st-ambient-empties] scanpy is required")

    outdir = args.out_dir or args.counts.parent
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    counts_df = _read_counts(args.counts)
    ad = sc.read_h5ad(str(args.h5ad))
    ad.obs_names = ad.obs_names.astype(str)

    if args.normalize_ids:
        counts_df.index = _normalize_ids(counts_df.index)
        ad.obs_names = _normalize_ids(ad.obs_names)

    # Align counts to AnnData obs order
    missing = set(ad.obs_names) - set(counts_df.index)
    if missing:
        print(f"[st-ambient-empties] WARN: {len(missing)} cells missing in counts table; they will be dropped.")
    counts = counts_df.reindex(ad.obs_names)

    total_cols = [c for c in counts.columns if c.startswith("total_") and c.endswith("_umis")]
    if not total_cols:
        raise SystemExit("[st-ambient-empties] counts table lacks total_*_umis columns")
    total_umis = counts[total_cols].sum(axis=1).fillna(0).to_numpy(dtype=float)

    if args.cell_flag_column and args.cell_flag_column in ad.obs:
        is_cell = ad.obs[args.cell_flag_column].astype(bool).to_numpy()
    elif args.cell_flag_column and args.cell_flag_column in counts.columns:
        is_cell = counts[args.cell_flag_column].astype(bool).fillna(False).to_numpy()
    else:
        is_cell = total_umis >= float(args.cell_min_umis)

    empties_mask = ~is_cell

    dom_col = counts.get("dominant_category")
    if dom_col is not None:
        pig_mask = dom_col.astype(str).str.lower() == str(args.pig_cat).lower()
    else:
        pig_mask = counts.get(f"total_{args.pig_cat}_umis", pd.Series(0, index=counts.index)) >= \
            counts.get(f"total_{args.human_cat}_umis", pd.Series(0, index=counts.index))

    human_umi_col = f"total_{args.human_cat}_umis"
    if human_umi_col not in counts.columns:
        raise SystemExit(f"[st-ambient-empties] counts missing {human_umi_col}")
    human_umis = counts[human_umi_col].fillna(0).to_numpy(dtype=float)
    pig_with_human_mask = pig_mask.to_numpy(bool) & (human_umis >= float(args.min_human_umis))

    if empties_mask.sum() < args.min_cells:
        raise SystemExit(f"[st-ambient-empties] Not enough empties ({empties_mask.sum()})")
    if pig_with_human_mask.sum() < args.min_cells:
        raise SystemExit(f"[st-ambient-empties] Not enough pig-with-human cells ({pig_with_human_mask.sum()})")

    if "species" not in ad.var:
        raise SystemExit("[st-ambient-empties] var['species'] missing; rerun categories with --save-h5ad")
    human_gene_mask = ad.var["species"].astype(str).str.lower() == str(args.human_cat).lower()
    if human_gene_mask.sum() == 0:
        raise SystemExit("[st-ambient-empties] No human genes found in var['species']")

    X = ad.X
    if _HAS_SCIPY and sp.issparse(X):
        X = X.tocsr()

    empties_profile = _summed_profile(X[:, human_gene_mask], empties_mask)
    pig_profile = _summed_profile(X[:, human_gene_mask], pig_with_human_mask)

    def _norm(v: np.ndarray) -> np.ndarray:
        s = v.sum()
        if s <= 0:
            return np.zeros_like(v)
        return v / s

    empties_frac = _norm(empties_profile)
    pig_frac = _norm(pig_profile)
    cos_sim = float(np.dot(empties_frac, pig_frac) / (np.linalg.norm(empties_frac) * np.linalg.norm(pig_frac) + 1e-12))

    genes = ad.var_names[human_gene_mask]
    comp_df = pd.DataFrame({
        "gene": genes,
        "ambient_frac": empties_frac,
        "pig_frac": pig_frac,
        "frac_diff": pig_frac - empties_frac,
    }).sort_values("pig_frac", ascending=False)
    comp_df.to_csv(outdir / "ambient_vs_pig_human_profile.csv", index=False)
    _plot_top_genes(comp_df, outdir / "ambient_vs_pig_human_profile.png", top_n=20)

    metrics = {
        "n_cells": int(ad.n_obs),
        "n_empties": int(empties_mask.sum()),
        "n_pig_with_human": int(pig_with_human_mask.sum()),
        "cosine_similarity": cos_sim,
        "median_human_umis_in_pig": float(np.median(human_umis[pig_with_human_mask])),
        "median_total_umis_empties": float(np.median(total_umis[empties_mask])),
    }
    pd.Series(metrics).to_json(outdir / "ambient_vs_pig_metrics.json", indent=2)
    print(f"[st-ambient-empties] cosine similarity (empties vs pig-with-human): {cos_sim:.4f}")
    print(f"[st-ambient-empties] wrote outputs to {outdir}")


if __name__ == "__main__":
    main()
