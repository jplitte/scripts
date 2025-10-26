#!/usr/bin/env python3
from __future__ import annotations

"""
st-orthologs-summary

Summarize per-cell ortholog sums for human/pig pairs using a mapping CSV.
Writes a small per-cell table: ortholog_human_sum, ortholog_pig_sum, ortholog_ratio.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

from spatialtools.orthologs.orthologs import OrthologAnalyzer
from spatialtools.common.paths import normalize_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize per-cell ortholog counts")
    ap.add_argument("--h5ad", required=True, type=Path)
    ap.add_argument("--map-csv", required=True, type=Path, help="CSV with human_ensembl,pig_ensembl[,human_symbol,pig_symbol]")
    ap.add_argument("--counts-layer", default=None, help="Use this AnnData layer instead of X")
    ap.add_argument("--out", required=True, type=Path, help="Output CSV or Parquet path")
    args = ap.parse_args()

    adata = sc.read_h5ad(str(normalize_path(args.h5ad)), backed=None)
    X = adata.layers[args.counts_layer] if (args.counts_layer and args.counts_layer in adata.layers) else adata.X
    if not sp.issparse(X):
        X = sp.csr_matrix(X)
    X = X.tocsr()

    oa = OrthologAnalyzer()
    mapping = oa.load_map(normalize_path(args.map_csv))
    per_cell, _ = oa.summarize_pairs(adata, X, mapping)
    if per_cell is None:
        raise SystemExit("[st-orthologs-summary] No overlapping ortholog pairs found in var names.")

    out = normalize_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".parquet":
        per_cell.to_parquet(out, index=False)
    else:
        per_cell.to_csv(out, index=False)
    print(f"[st-orthologs-summary] wrote {out}")


if __name__ == "__main__":
    main()

