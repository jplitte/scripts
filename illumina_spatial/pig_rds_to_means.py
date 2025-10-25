#!/usr/bin/env python3
"""
pig_rds_to_means.py

Pure-Python converter for a pig atlas RDS into a per-cell-type wide CSV.
- Input:  --rds /ref/pig_atlas_20221014.rds  (from pigatlas portal)
- Output: --out /ref/pig_celltype_means.csv  (rows=gene_symbol, cols='pig|<celltype>')
- Heuristics: tries to discover an expression matrix and a metadata table with a cell-type column.
- Dependencies: pyreadr, pandas, numpy, scipy (optional), pyarrow (only if you later write Parquet).

NOTE: Some Seurat/SCE RDS files are complex S4 objects that pyreadr cannot decode.
If this script fails to find an assay + metadata, please export per-cell-type means
from R *once*, or see if the portal provides H5AD/CSV.
"""

import argparse, sys, re
import numpy as np
import pandas as pd

def log(m): print(f"[pig-rds] {m}", flush=True)

def guess_celltype_col(df):
    for c in df.columns:
        lc = c.lower()
        if "celltype" in lc or "cell_type" in lc or (("type" in lc or "cluster" in lc) and "doublet" not in lc):
            return c
    return None

def normalize_counts(mat):
    """CP10K + log1p normalization for a dense or sparse matrix."""
    try:
        from scipy.sparse import issparse
    except Exception:
        issparse = lambda x: False
    if issparse(mat):
        lib = np.asarray(mat.sum(axis=0)).ravel()
        lib = np.maximum(lib, 1.0)
        mat = mat.multiply(1.0 / lib)
        mat = mat.multiply(1e4)
        mat = mat.log1p() if hasattr(mat, "log1p") else mat
        return mat.toarray()
    else:
        lib = np.maximum(mat.sum(axis=0), 1.0)
        mat = (mat / lib) * 1e4
        return np.log1p(mat)

def collapse_means(expr_df: pd.DataFrame, meta_df: pd.DataFrame, celltype_col: str) -> pd.DataFrame:
    """
    expr_df: genes x cells (index=gene_symbol, columns=cell_id)
    meta_df: rows indexed by cell_id, with 'celltype_col'
    Returns: genes x (pig|celltype) means (float)
    """
    # Align columns
    common = expr_df.columns.intersection(meta_df.index)
    if len(common) == 0:
        raise SystemExit("No overlap between expression columns and metadata index; check cell IDs.")
    expr_df = expr_df.loc[:, common]
    meta_sub = meta_df.loc[common]
    ct = meta_sub[celltype_col].astype(str)
    log(f"Collapsing to {ct.nunique()} cell types over {len(common)} cells")

    # Compute means per cell type
    out_cols = []
    out_blocks = []
    for celltype, idx in ct.groupby(ct).groups.items():
        cols = list(idx)
        block = expr_df.loc[:, cols].mean(axis=1)
        out_blocks.append(block.values.reshape(-1, 1))
        out_cols.append(f"pig|{celltype}")
    M = np.concatenate(out_blocks, axis=1) if out_blocks else np.zeros((expr_df.shape[0], 0))
    out = pd.DataFrame(M, index=expr_df.index, columns=out_cols)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rds", required=True, help="Path to pig atlas .rds")
    ap.add_argument("--out", required=True, help="Output CSV (genes x pig|celltype)")
    ap.add_argument("--celltype-col", default=None, help="Name of the cell-type column in metadata (if known)")
    ap.add_argument("--assay-name", default=None, help="Name hint for the assay matrix inside the RDS (e.g. 'logcounts','counts')")
    ap.add_argument("--assume-logged", action="store_true", help="If set, assume expression already log-normalized")
    args = ap.parse_args()

    try:
        import pyreadr
    except Exception as e:
        raise SystemExit("pyreadr is required (pip install pyreadr).") from e

    log(f"Reading RDS: {args.rds}")
    res = pyreadr.read_r(args.rds)
    log(f"RDS keys: {list(res.keys())}")

    # Strategy:
    # 1) Look for a wide genes x cells DataFrame with many columns (cells) and many rows (genes).
    # 2) Look for a metadata DataFrame with a column matching cell type.
    expr_candidate = None
    meta_candidate = None

    # Collect all DataFrames
    dfs = [(k, v) for k, v in res.items() if isinstance(v, pd.DataFrame)]
    if not dfs:
        raise SystemExit("No DataFrames found in RDS; cannot parse. Export per-type means from R or provide CSV/H5AD.")

    # Heuristics for expression: many rows and many columns, numeric entries
    def is_expr(df: pd.DataFrame):
        if df.empty: return False
        nrow, ncol = df.shape
        if nrow < 100 or ncol < 100:  # likely too small to be full expression
            return False
        num_fraction = np.mean([pd.api.types.is_numeric_dtype(t) for t in df.dtypes])
        return num_fraction > 0.9

    # Heuristics for metadata: reasonable number of columns, includes a likely cell-type column
    def is_meta(df: pd.DataFrame):
        if df.empty: return False
        if df.shape[1] < 1 or df.shape[1] > 200: return False
        return guess_celltype_col(df) is not None

    # Pass 1: try to match by names
    for k, df in dfs:
        lk = str(k).lower()
        if "coldata" in lk or "metadata" in lk or "meta" in lk:
            if is_meta(df): meta_candidate = df.set_index(df.columns[0]) if df.index.name is None else df
        if args.assay_name and args.assay_name.lower() in lk and is_expr(df):
            expr_candidate = df

    # Pass 2: fallback by heuristics
    if expr_candidate is None:
        exprs = [(k, df) for k, df in dfs if is_expr(df)]
        if exprs:
            # pick the widest
            expr_candidate = sorted(exprs, key=lambda kv: kv[1].shape[1], reverse=True)[0][1]
            log(f"Picked expression by heuristic: shape={expr_candidate.shape}")
    if meta_candidate is None:
        metas = [(k, df) for k, df in dfs if is_meta(df)]
        if metas:
            meta_candidate = metas[0][1]
            if meta_candidate.index.name is None:
                # try to set index from first column if unique
                idx_col = meta_candidate.columns[0]
                if meta_candidate[idx_col].is_unique:
                    meta_candidate = meta_candidate.set_index(idx_col)
            log(f"Picked metadata by heuristic: shape={meta_candidate.shape}")

    if expr_candidate is None or meta_candidate is None:
        raise SystemExit("Could not locate both expression and metadata tables within the RDS. "
                         "Provide --assay-name or export pig_celltype_means.csv from R.")

    # Standardize gene index and cell columns
    expr = expr_candidate.copy()
    # If first column looks like gene names and index is integer, move it to index
    if expr.index.name is None or expr.index.dtype.kind in "iuf":
        # try to detect a gene column name
        for cand in ["gene", "gene_symbol", "Gene", "Gene name", "rownames"]:
            if cand in expr.columns:
                expr = expr.set_index(cand)
                break
    expr.index = expr.index.astype(str)
    # columns must be cell IDs
    expr.columns = expr.columns.astype(str)

    meta = meta_candidate.copy()
    meta.index = meta.index.astype(str)
    # ensure overlap
    overlap = expr.columns.intersection(meta.index)
    if len(overlap) < 100:
        log(f"WARN: only {len(overlap)} overlapping cell IDs between expression and metadata.")
    meta = meta.loc[overlap]
    expr = expr.loc[:, overlap]

    # determine celltype column
    ccol = args.celltype_col or guess_celltype_col(meta)
    if not ccol:
        raise SystemExit("Could not guess cell-type column; pass --celltype-col explicitly.")
    log(f"Using cell-type column: {ccol} (n types={meta[ccol].nunique()})")

    # Normalize if counts
    if args.assume_logged:
        X = expr.to_numpy(dtype=float)
    else:
        # Try to infer if already log-like by checking max value
        maxv = np.nanmax(expr.to_numpy(dtype=float))
        if maxv > 50:  # likely raw counts
            log("Counts detected (large values) → CP10K+log1p normalization")
            X = normalize_counts(expr.to_numpy(dtype=float))
        else:
            # assume already log-scale
            X = expr.to_numpy(dtype=float)
    expr_logged = pd.DataFrame(X, index=expr.index, columns=expr.columns)

    # Collapse to per-cell-type means
    out = collapse_means(expr_logged, meta, ccol)
    out.index.name = "gene_symbol"
    out.to_csv(args.out, index=True)
    log(f"Wrote {args.out} shape={out.shape}")

if __name__ == "__main__":
    main()
