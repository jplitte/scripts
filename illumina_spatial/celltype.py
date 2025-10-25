from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import anndata as ad
import numpy as np
import pandas as pd

from gene_info_adapter import run_celltyping_with_gene_info


def _read_h5ad(path: str | Path) -> ad.AnnData:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"[celltype] .h5ad not found: {p}")
    try:
        return ad.read_h5ad(p)
    except Exception as e:
        raise SystemExit(f"[celltype] Failed to read .h5ad: {e}")


def _read_parquet(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"[celltype] Parquet not found: {p}")
    try:
        return pd.read_parquet(p)
    except ImportError as ie:
        raise SystemExit(
            f"[celltype] Reading Parquet requires pyarrow or fastparquet. Install pyarrow.\\nOriginal: {ie}"
        )
    except Exception as e:
        raise SystemExit(f"[celltype] Failed to read Parquet at {p}: {e}")


def _build_adata_from_wide(counts: pd.DataFrame, obs: pd.DataFrame, var: pd.DataFrame) -> ad.AnnData:
    # counts: index=cells, columns=gene symbols (dense); keep as float32
    counts = counts.copy()
    counts.index = counts.index.astype(str)
    counts.columns = counts.columns.astype(str)
    # align obs
    if "cell_id" in obs.columns:
        obs = obs.set_index(obs["cell_id"].astype(str)).drop(columns=["cell_id"])
    obs = obs.reindex(counts.index)
    # align var (gene level)
    if "gene_symbol" in var.columns:
        var = var.set_index(var["gene_symbol"].astype(str), drop=False)
    else:
        var.index = var.index.astype(str)
        var["gene_symbol"] = var.index.astype(str)
    var = var.reindex(counts.columns)
    # build AnnData
    X = counts.values.astype(np.float32, copy=False)
    adata = ad.AnnData(X=X, obs=obs, var=var)
    return adata


def _build_adata_from_long(long_df: pd.DataFrame, obs: pd.DataFrame, var: pd.DataFrame) -> ad.AnnData:
    # long: columns [cell_id, gene_symbol, value]
    required = {"cell_id", "gene_symbol", "value"}
    missing = [c for c in required if c not in long_df.columns]
    if missing:
        raise SystemExit(f"[celltype] --from-parquet-long missing columns: {', '.join(missing)}")
    cell_index = pd.Index(long_df["cell_id"].astype(str).unique(), name="cell_id")
    gene_index = pd.Index(long_df["gene_symbol"].astype(str).unique(), name="gene_symbol")
    cell_to_i = pd.Series(np.arange(cell_index.size), index=cell_index).to_dict()
    gene_to_j = pd.Series(np.arange(gene_index.size), index=gene_index).to_dict()

    rows = long_df["cell_id"].astype(str).map(cell_to_i).values
    cols = long_df["gene_symbol"].astype(str).map(gene_to_j).values
    data = long_df["value"].astype(float).values

    try:
        import scipy.sparse as sp
        X = sp.csr_matrix((data, (rows, cols)), shape=(cell_index.size, gene_index.size), dtype=np.float32)
    except Exception:
        # Fallback to dense (memory heavier)
        X = np.zeros((cell_index.size, gene_index.size), dtype=np.float32)
        X[rows, cols] = data.astype(np.float32)

    # Prepare obs/var tables
    if "cell_id" in obs.columns:
        obs = obs.set_index(obs["cell_id"].astype(str)).drop(columns=["cell_id"])
    obs = obs.reindex(cell_index)
    if "gene_symbol" in var.columns:
        var = var.set_index(var["gene_symbol"].astype(str), drop=False)
    else:
        var.index = gene_index
        var["gene_symbol"] = gene_index.astype(str)
    var = var.reindex(gene_index)

    adata = ad.AnnData(X=X, obs=obs, var=var)
    return adata


def _export_optional(
    adata: ad.AnnData,
    out_dir: Optional[Path],
    export_csv: bool = False,
    export_parquet: bool = False,
) -> None:
    if out_dir is None:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    # Export obs['cluster_label']
    if "cluster_label" in adata.obs.columns:
        df = adata.obs[["cluster_label"]].copy()
        if export_csv:
            df.to_csv(out_dir / "cluster_labels.csv", index=True)
        if export_parquet:
            df.to_parquet(out_dir / "cluster_labels.parquet")
    # Export ct_scores
    if "ct_scores" in adata.obsm and "ct_scores_cols" in adata.uns:
        scores = adata.obsm["ct_scores"]
        cols = list(map(str, adata.uns["ct_scores_cols"]))
        # Build DataFrame
        scores_df = pd.DataFrame(scores, index=adata.obs_names, columns=cols)
        if export_csv:
            scores_df.to_csv(out_dir / "ct_scores.csv", index=True)
        if export_parquet:
            scores_df.to_parquet(out_dir / "ct_scores.parquet")


def main():
    parser = argparse.ArgumentParser(
        description="Cell typing adapter using gene_info (no vendoring)."
    )
    io = parser.add_argument_group("I/O")
    io.add_argument("--in-h5ad", type=str, help="Input AnnData .h5ad file")
    io.add_argument("--out-h5ad", type=str, required=True, help="Output .h5ad path")
    io.add_argument("--markers", type=str, required=True, help="Markers file (.parquet|.csv|.tsv)")
    io.add_argument("--species", type=str, default="human", help="Species (e.g., human, mouse, pig)")

    # Parquet-based construction (mutually exclusive with --in-h5ad)
    mx = parser.add_mutually_exclusive_group()
    mx.add_argument("--from-parquet-wide", type=str, help="Counts wide Parquet (index=cells, columns=genes)")
    mx.add_argument("--from-parquet-long", type=str, help="Counts long Parquet with columns [cell_id, gene_symbol, value]")

    parser.add_argument("--obs", type=str, help="Obs Parquet (required for Parquet modes)")
    parser.add_argument("--var", type=str, help="Var Parquet (required for Parquet modes)")

    parser.add_argument("--n-top-markers", type=int, default=50, help="Top-N markers per cluster (default 50)")

    # Optional exports
    parser.add_argument("--export-dir", type=str, help="Directory to export CSV/Parquet outputs")
    parser.add_argument("--write-csv", action="store_true", help="Write CSV exports to --export-dir")
    parser.add_argument("--write-parquet", action="store_true", help="Write Parquet exports to --export-dir")

    args = parser.parse_args()

    # Validate mutual exclusivity
    parquet_mode = args.from_parquet_wide is not None or args.from_parquet_long is not None
    if (args.in_h5ad is None) == (not parquet_mode):
        # Either in_h5ad OR one parquet mode (but not both/neither)
        pass
    else:
        raise SystemExit("[celltype] Provide either --in-h5ad or one of the --from-parquet-* options (mutually exclusive).")

    # Build or read AnnData
    if args.in_h5ad:
        adata = _read_h5ad(args.in_h5ad)
    else:
        if not args.obs or not args.var:
            raise SystemExit("[celltype] --obs and --var are required when using --from-parquet-* modes.")
        obs = _read_parquet(args.obs)
        var = _read_parquet(args.var)
        if args.from_parquet_wide:
            counts = _read_parquet(args.from_parquet_wide)
            adata = _build_adata_from_wide(counts, obs, var)
        else:
            long_df = _read_parquet(args.from_parquet_long)
            adata = _build_adata_from_long(long_df, obs, var)

    # Run adapter
    adata = run_celltyping_with_gene_info(
        adata,
        markers_path=args.markers,
        species=args.species,
        n_top_markers=args.n_top_markers,
    )

    # Write output .h5ad
    out_path = Path(args.out_h5ad)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_path)

    # Optional exports
    export_dir = Path(args.export_dir) if args.export_dir else None
    _export_optional(adata, export_dir, export_csv=args.write_csv, export_parquet=args.write_parquet)


if __name__ == "__main__":
    main()
