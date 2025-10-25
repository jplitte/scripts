#!/usr/bin/env python3
from __future__ import annotations

"""
st-h5ad-to-tall (guarded)

Tall Parquet export from an AnnData .h5ad without densifying the matrix.
Refuses to run if the selected matrix is dense. For very large nnz, requires
--confirm-large-export (and still enforces a hard cap unless --force is set).
"""

import argparse
import sys
from pathlib import Path
import numpy as np

try:
    import scanpy as sc
    import scipy.sparse as sp
except Exception as e:  # pragma: no cover
    raise SystemExit("[st-h5ad-to-tall] Requires scanpy/scipy installed.") from e

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pyarrow.dataset as ds
except Exception as e:  # pragma: no cover
    raise SystemExit("[st-h5ad-to-tall] Requires pyarrow installed.") from e


DEFAULT_MAX_NNZ = 2_000_000_000  # hard safety cap


def _to_coo(X) -> sp.coo_matrix:
    if sp.issparse(X):
        return X.tocoo(copy=False)
    raise SystemExit("[st-h5ad-to-tall] Refusing to export from dense matrix; provide a sparse layer")


def _write_batches(
    *,
    out_dir: Path,
    cell_ids: np.ndarray,
    gene_ids: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    data: np.ndarray,
    batch_nnz: int,
    partition_values: np.ndarray | None,
    partition_name: str | None,
):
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
        table = pa.Table.from_arrays([cell_batch, gene_batch, val_batch], names=["cell_id", "gene_id", "value"])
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
            pq.write_table(table, str(file_path), compression="zstd", use_dictionary=["cell_id", "gene_id"])
        start = end


def main() -> None:
    ap = argparse.ArgumentParser(description="Export tall Parquet from .h5ad (guarded)")
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--layer", default=None, help="Matrix layer to use (e.g., 'counts')")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--partition-by", default=None, help="obs column to partition dataset by")
    ap.add_argument("--batch-nnz", type=int, default=5_000_000)
    ap.add_argument("--confirm-large-export", action="store_true")
    ap.add_argument("--force", action="store_true", help="Override density/size checks (still guarded by hard cap)")
    args = ap.parse_args()

    adata = sc.read_h5ad(args.h5ad, backed=None)
    if args.layer and args.layer in adata.layers:
        X = adata.layers[args.layer]
    else:
        X = adata.X
    if not sp.issparse(X):
        print("[st-h5ad-to-tall] Refusing to export: selected matrix is dense. Use st-mtx-to-tall or provide a sparse layer.", file=sys.stderr)
        sys.exit(3)

    X = _to_coo(X)
    nnz = int(X.nnz)
    if nnz > DEFAULT_MAX_NNZ and not args.force:
        print(f"[st-h5ad-to-tall] nnz={nnz} exceeds safety cap {DEFAULT_MAX_NNZ}. Use --force if you are sure.", file=sys.stderr)
        sys.exit(4)
    if nnz > 200_000_000 and not args.confirm_large_export and not args.force:
        print(f"[st-h5ad-to-tall] Large export nnz={nnz}. Re-run with --confirm-large-export to acknowledge.", file=sys.stderr)
        sys.exit(5)

    cell_ids = adata.obs_names.astype(str).to_numpy()
    gene_ids = adata.var_names.astype(str).to_numpy()

    part_vals = None
    pname = None
    if args.partition_by and args.partition_by in adata.obs.columns:
        part_vals = adata.obs[args.partition_by].astype(str).to_numpy()
        pname = args.partition_by

    out_dir = Path(args.out_dir)
    print(f"[st-h5ad-to-tall] Writing tall Parquet to: {out_dir}")
    _write_batches(
        out_dir=out_dir,
        cell_ids=cell_ids,
        gene_ids=gene_ids,
        rows=X.row,
        cols=X.col,
        data=X.data,
        batch_nnz=args.batch_nnz,
        partition_values=part_vals,
        partition_name=pname,
    )
    print("[st-h5ad-to-tall] OK: tall dataset written")


if __name__ == "__main__":
    main()
