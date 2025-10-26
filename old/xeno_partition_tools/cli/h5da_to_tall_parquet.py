#!/usr/bin/env python3
"""
Convert an AnnData .h5ad (matrix in X or a layer) to a tall Parquet dataset:
  columns: cell_id, gene_id, value
and validate against existing obs/var Parquets.

- Uses AnnData obs/var indices as the canonical ID order for the matrix.
- Verifies that obs.parquet['cell_id'] and var.parquet['gene_id'|'gene_ids'] match by set.
- Writes Parquet in batches with zstd compression and dictionary-encoded IDs.
- Optional: partition by an obs column (e.g., Leiden).

Usage:
  python h5ad_to_tall_parquet.py \
      --h5ad data.h5ad \
      --obs out/obs.parquet \
      --var out/var.parquet \
      --out out/X_long.parquet \
      --layer counts \
      --partition-by Leiden \
      --batch-nnz 5000000
"""

from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset as ds


def eprint(*a, **k):
    print(*a, file=sys.stderr, **k)


def load_ids_from_parquet(
    path: Path, preferred_cols: list[str], label: str
) -> pd.Series:
    t = pq.read_table(path)  # small metadata tables; OK to read all
    for c in preferred_cols:
        if c in t.column_names:
            s = pd.Series(t[c].to_pylist(), name=c, dtype="string")
            return s
    raise ValueError(
        f"{label} parquet must contain one of {preferred_cols}, found {t.column_names}"
    )


def to_coo(matrix):
    # matrix may be scipy.sparse or numpy.ndarray
    try:
        return matrix.tocoo(copy=False)
    except Exception:
        import scipy.sparse as sp

        mat = np.asarray(matrix)
        return sp.coo_matrix(mat)


def write_batches_to_dataset(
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

        # Build plain Arrow arrays, then dictionary-encode them
        cell_batch = pa.array(cell_ids[rows[sl]].astype(str)).dictionary_encode()
        gene_batch = pa.array(gene_ids[cols[sl]].astype(str)).dictionary_encode()
        val_batch = pa.array(data[sl], type=value_type)

        table = pa.Table.from_arrays(
            [cell_batch, gene_batch, val_batch], names=["cell_id", "gene_id", "value"]
        )

        if partition_values is not None and partition_name:
            part_batch = pa.array(
                partition_values[rows[sl]].astype(str)
            ).dictionary_encode()
            table = table.append_column(partition_name, part_batch)
            partitioning = ds.partitioning(
                pa.schema([(partition_name, part_batch.type)])
            )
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
                where=str(file_path),
                compression="zstd",
                use_dictionary=["cell_id", "gene_id"],
            )

        start = end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True, type=Path, help="Path to .h5ad (AnnData)")
    ap.add_argument(
        "--obs",
        required=True,
        type=Path,
        help="Path to obs.parquet (must include cell_id)",
    )
    ap.add_argument(
        "--var",
        required=True,
        type=Path,
        help="Path to var.parquet (must include gene_id or gene_ids)",
    )
    ap.add_argument(
        "--out",
        default="out/X_long.parquet",
        type=Path,
        help="Output Parquet dataset directory",
    )
    ap.add_argument(
        "--layer", default=None, help="Layer name to use instead of X (e.g., 'counts')"
    )
    ap.add_argument(
        "--partition-by",
        dest="partition_by",
        default=None,
        help="obs column to partition by (e.g., Leiden)",
    )
    ap.add_argument(
        "--batch-nnz",
        dest="batch_nnz",
        type=int,
        default=5_000_000,
        help="Nonzeros per write batch",
    )
    args = ap.parse_args()

    # Lazy import to avoid forcing anndata unless used
    import anndata as ad

    if not args.h5ad.exists():
        eprint(f"ERROR: h5ad not found: {args.h5ad}")
        sys.exit(1)
    if not args.obs.exists():
        eprint(f"ERROR: obs parquet not found: {args.obs}")
        sys.exit(1)
    if not args.var.exists():
        eprint(f"ERROR: var parquet not found: {args.var}")
        sys.exit(1)

    eprint(f"[INFO] Reading AnnData: {args.h5ad}")
    adata = ad.read_h5ad(str(args.h5ad), backed=None)

    # Canonical IDs from AnnData (these define matrix order)
    ad_cells = pd.Index(adata.obs_names.astype(str), name="cell_id")
    ad_genes = pd.Index(adata.var_names.astype(str), name="gene_id")

    # Parquet IDs (validate set equality)
    obs_ids = load_ids_from_parquet(args.obs, ["cell_id", "barcode", "cell"], "obs")
    var_ids = load_ids_from_parquet(args.var, ["gene_id", "gene_ids", "id"], "var")

    missing_obs = set(obs_ids) ^ set(ad_cells)
    if missing_obs:
        eprint(
            f"[WARN] obs IDs differ between Parquet and AnnData (|Δ|={len(missing_obs)}). "
            f"Proceeding with AnnData IDs for matrix labeling."
        )

    missing_var = set(var_ids) ^ set(ad_genes)
    if missing_var:
        eprint(
            f"[WARN] var IDs differ between Parquet and AnnData (|Δ|={len(missing_var)}). "
            f"Proceeding with AnnData IDs for matrix labeling."
        )

    # Matrix extraction (X or layer)
    Xmat = (
        adata.layers[args.layer]
        if (args.layer and args.layer in adata.layers)
        else adata.X
    )
    X = to_coo(Xmat)

    n_cells, n_genes = X.shape
    if n_cells != len(ad_cells) or n_genes != len(ad_genes):
        eprint(
            f"ERROR: Matrix shape {X.shape} does not match obs/var lengths "
            f"({len(ad_cells)} x {len(ad_genes)})."
        )
        sys.exit(1)

    # Partition values come from obs; align to AnnData order
    partition_vals = None
    pname = None
    if args.partition_by:
        if args.partition_by in adata.obs.columns:
            # Using AnnData obs as canonical order; just read column from adata
            part_series = adata.obs[args.partition_by].astype(str)
            partition_vals = part_series.to_numpy()
            pname = args.partition_by
        else:
            eprint(
                f"[WARN] partition_by column '{args.partition_by}' not found in AnnData obs; skipping partitioning."
            )

    # Final ID arrays aligned to matrix order
    cell_ids = ad_cells.to_numpy(dtype=str)
    gene_ids = ad_genes.to_numpy(dtype=str)

    eprint(f"[INFO] Writing tall Parquet to: {args.out}")
    write_batches_to_dataset(
        out_dir=args.out,
        cell_ids=cell_ids,
        gene_ids=gene_ids,
        rows=X.row,
        cols=X.col,
        data=X.data,
        batch_nnz=args.batch_nnz,
        partition_values=partition_vals,
        partition_name=pname,
    )
    eprint(f"[OK] Tall Parquet dataset written: {args.out}")
    eprint(
        "      Columns: cell_id (dict<utf8>), gene_id (dict<utf8>), value (int/float)"
    )
    if pname:
        eprint(f"      Partitioned by: {pname}")


if __name__ == "__main__":
    main()
