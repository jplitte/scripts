from __future__ import annotations
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import scipy.sparse as sp
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset as ds
import scanpy as sc


class AnnDataLoader:
    def __init__(self, h5ad_path: Path, counts_layer: Optional[str] = "counts"):
        self.h5ad_path = Path(h5ad_path)
        self.counts_layer = counts_layer
        self.adata = None

    def load(self):
        self.adata = sc.read_h5ad(str(self.h5ad_path), backed=None)
        return self.adata

    def get_matrix(self):
        assert self.adata is not None
        X = (
            self.adata.layers[self.counts_layer]
            if (self.counts_layer and self.counts_layer in self.adata.layers)
            else self.adata.X
        )
        if not sp.issparse(X):
            X = sp.csr_matrix(X)
        return X.tocsr()


class TallParquetWriter:
    """Write COO triplets to partitioned Parquet: (cell_id, gene_id, value)."""

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)

    @staticmethod
    def _to_coo(X) -> sp.coo_matrix:
        try:
            return X.tocoo(copy=False)
        except Exception:
            arr = np.asarray(X)
            return sp.coo_matrix(arr)

    def write(
        self, adata, X, batch_nnz: int = 5_000_000, partition_by: Optional[str] = None
    ):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        X = self._to_coo(X)
        cell_ids = adata.obs_names.astype(str).to_numpy()
        gene_ids = adata.var_names.astype(str).to_numpy()

        value_type = (
            pa.int64() if np.issubdtype(X.data.dtype, np.integer) else pa.float64()
        )
        nnz = X.data.shape[0]
        start = 0

        part_vals = None
        pname = None
        if partition_by and partition_by in adata.obs.columns:
            part_vals = adata.obs[partition_by].astype(str).to_numpy()
            pname = partition_by

        while start < nnz:
            end = min(start + batch_nnz, nnz)
            sl = slice(start, end)

            cell_batch = pa.array(cell_ids[X.row[sl]].astype(str)).dictionary_encode()
            gene_batch = pa.array(gene_ids[X.col[sl]].astype(str)).dictionary_encode()
            val_batch = pa.array(X.data[sl], type=value_type)
            table = pa.Table.from_arrays(
                [cell_batch, gene_batch, val_batch],
                names=["cell_id", "gene_id", "value"],
            )

            if part_vals is not None and pname:
                part_batch = pa.array(
                    part_vals[X.row[sl]].astype(str)
                ).dictionary_encode()
                table = table.append_column(pname, part_batch)
                partitioning = ds.partitioning(pa.schema([(pname, part_batch.type)]))
                pq.write_to_dataset(
                    table,
                    root_path=str(self.out_dir),
                    partitioning=partitioning,
                    existing_data_behavior="overwrite_or_ignore",
                    compression="zstd",
                    use_dictionary=["cell_id", "gene_id", pname],
                )
            else:
                file_path = self.out_dir / f"part-{start:012d}.parquet"
                pq.write_table(
                    table,
                    str(file_path),
                    compression="zstd",
                    use_dictionary=["cell_id", "gene_id"],
                )

            start = end
