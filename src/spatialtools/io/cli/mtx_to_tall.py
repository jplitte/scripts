#!/usr/bin/env python3
from __future__ import annotations

"""
st-mtx-to-tall

Preferred path for tall Parquet export: stream nonzeros from a MatrixMarket (MTX)
and write (cell_id, gene_id, value) as partitioned Parquet. This avoids touching
potentially dense .X in an h5ad.
"""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pyarrow.dataset as ds
except Exception as e:  # pragma: no cover
    raise SystemExit("[st-mtx-to-tall] Requires pyarrow. Install pyarrow>=14.") from e

try:
    from scipy.io import mmread
    import scipy.sparse as sp
except Exception as e:  # pragma: no cover
    raise SystemExit("[st-mtx-to-tall] Requires scipy (mmread). Install scipy.") from e


def _read_ids_from_parquet(path: Path, cand_cols: list[str], label: str) -> pd.Index:
    t = pq.read_table(path)
    for c in cand_cols:
        if c in t.column_names:
            col = t[c]
            if pa.types.is_dictionary(col.type):
                col = col.cast(pa.string())
            return pd.Index(col.to_pylist(), name=c)
    raise SystemExit(
        f"[st-mtx-to-tall] {label} parquet must contain one of {cand_cols}. Found: {t.column_names}"
    )


def _to_coo(M) -> sp.coo_matrix:
    if sp.issparse(M):
        return M.tocoo(copy=False)
    arr = np.asarray(M)
    return sp.coo_matrix(arr)


def _write_batches(
    *,
    out_dir: Path,
    cell_ids: np.ndarray,
    gene_ids: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    data: np.ndarray,
    batch_nnz: int,
    partition_values: Optional[np.ndarray],
    partition_name: Optional[str],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    value_type = pa.int64() if np.issubdtype(data.dtype, np.integer) else pa.float64()
    nnz = data.shape[0]
    start = 0
    while start < nnz:
        end = min(start + batch_nnz, nnz)
        sl = slice(start, end)
        cell_batch = pa.array(cell_ids[rows[sl]].astype(str)).dictionary_encode()
        gene_batch = pa.array(gene_ids[cols[sl]].astype(str)).dictionary_encode()
        val_batch = pa.array(data[sl], type=value_type)
        table = pa.Table.from_arrays(
            [cell_batch, gene_batch, val_batch], names=["cell_id", "gene_id", "value"]
        )
        if partition_values is not None and partition_name:
            part_batch = pa.array(partition_values[rows[sl]].astype(str)).dictionary_encode()
            table = table.append_column(partition_name, part_batch)
            partitioning = ds.partitioning(pa.schema([(partition_name, part_batch.type)]))
            pq.write_to_dataset(
                table,
                root_path=str(out_dir),
                partitioning=partitioning,
                existing_data_behavior="overwrite_or_ignore",
                compression="zstd",
                use_dictionary=["cell_id", "gene_id", partition_name],
            )
        else:
            file_path = out_dir / f"part-{start:012d}.parquet"
            pq.write_table(
                table,
                str(file_path),
                compression="zstd",
                use_dictionary=["cell_id", "gene_id"],
            )
        start = end


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert MTX to tall Parquet")
    ap.add_argument("--mtx", required=True, type=Path)
    ap.add_argument("--obs", required=True, type=Path)
    ap.add_argument("--var", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--partition-by", default=None, help="obs column to partition by")
    ap.add_argument("--batch-nnz", type=int, default=5_000_000)
    args = ap.parse_args()

    if not args.mtx.exists():
        raise SystemExit(f"[st-mtx-to-tall] MTX not found: {args.mtx}")
    if not args.obs.exists():
        raise SystemExit(f"[st-mtx-to-tall] obs parquet not found: {args.obs}")
    if not args.var.exists():
        raise SystemExit(f"[st-mtx-to-tall] var parquet not found: {args.var}")

    # Load IDs (assume row i <-> obs[i], col j <-> var[j])
    obs_ids = _read_ids_from_parquet(args.obs, ["cell_id", "barcode", "cell"], "obs")
    var_ids = _read_ids_from_parquet(args.var, ["gene_id", "gene_symbol", "gene_ids", "id"], "var")

    print(f"[st-mtx-to-tall] Reading MTX: {args.mtx}")
    M = mmread(str(args.mtx))  # typically returns coo_matrix
    M = _to_coo(M)
    n_cells, n_genes = M.shape
    if n_cells != len(obs_ids) or n_genes != len(var_ids):
        print(
            f"[st-mtx-to-tall] WARN: shape {M.shape} != (len(obs)={len(obs_ids)}, len(var)={len(var_ids)}). Proceeding."
        )

    part_vals = None
    pname = None
    if args.partition_by:
        # Read partition column from obs parquet
        t = pq.read_table(args.obs, columns=[args.partition_by])
        col = t[0]
        if pa.types.is_dictionary(col.type):
            col = col.cast(pa.string())
        part_vals = pd.Series(col.to_pylist(), dtype="string").astype(str).to_numpy()
        pname = args.partition_by

    print(f"[st-mtx-to-tall] Writing tall Parquet to: {args.out_dir}")
    _write_batches(
        out_dir=args.out_dir,
        cell_ids=obs_ids.astype(str).to_numpy(),
        gene_ids=var_ids.astype(str).to_numpy(),
        rows=M.row,
        cols=M.col,
        data=M.data,
        batch_nnz=args.batch_nnz,
        partition_values=part_vals,
        partition_name=pname,
    )
    print("[st-mtx-to-tall] OK: tall dataset written.")


if __name__ == "__main__":
    main()
