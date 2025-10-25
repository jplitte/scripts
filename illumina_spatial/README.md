## Gene Info Adapter for Cell Typing

This adds a lightweight, production-friendly bridge to the external `gene_info` package for cluster labeling and optional per-spot cell‑type scoring.

### Install (no vendoring)

```bash
pip install gene-info  # or conda if available
```

Your project should already include:

- Python 3.11+
- `scanpy`, `anndata`, `pandas`, `numpy` (and `pyarrow` only if reading Parquet inputs)

### Marker file schema

A Parquet/CSV/TSV with columns:

- `gene_symbol` (str)
- `cell_type_norm` (str)
- `species` (str; e.g., `human`, `mouse`, `pig`)
- `weight` (float, optional; defaults to 1.0 if absent)

### What the adapter writes

- `adata.obs["cluster_label"]`: string cluster labels inferred via `gene_info`.
- `adata.uns["cluster_labels_detail"]`: classifier result records.
- `adata.obsm["ct_scores"]`: optional dense matrix of per-cell scores (n_cells × n_celltypes).
- `adata.uns["ct_scores_cols"]`: list of cell‑type names corresponding to `ct_scores` columns.

### API

```python
from gene_info_adapter import run_celltyping_with_gene_info

adata = run_celltyping_with_gene_info(
    adata,
    markers_path="refs/markers.parquet",
    species="human",
    n_top_markers=50,
)
```

- The adapter prefers `adata.uns["rank_genes_groups"]` if present.
- Otherwise it computes neighbors + Leiden and selects `n_top_markers` by mean expression per cluster (sparse‑safe).
- It then calls:
  - `from gene_info.classify import OnlineClassifier`
  - `clf = OnlineClassifier(markers_df)`
  - `labeled_df = clf.label_cluster(marker_table_df, species="human", top_k=2)`
  - `scores_df  = clf.score_genes(symbols_list, species="human")` (for optional cell‑level scoring)

### CLI

```bash
python celltype.py \
  --in-h5ad data/input.h5ad \
  --out-h5ad data/output_celltyped.h5ad \
  --markers refs/markers.parquet \
  --species pig
```

Parquet (wide counts):

```bash
python celltype.py \
  --from-parquet-wide data/X_wide.parquet \
  --obs data/obs.parquet \
  --var data/var.parquet \
  --out-h5ad data/output_celltyped.h5ad \
  --markers refs/markers.csv \
  --species human
```

Parquet (long counts):

```bash
python celltype.py \
  --from-parquet-long data/X_long.parquet \
  --obs data/obs.parquet \
  --var data/var.parquet \
  --out-h5ad data/output_celltyped.h5ad \
  --markers refs/markers.tsv \
  --species human
```

**Mutual exclusivity:** Provide either `--in-h5ad` **or** one of the `--from-parquet-*` options (not both).

**Optional exports:**

```bash
# Also write cluster labels and ct_scores as CSV and/or Parquet
python celltype.py ... --export-dir out/exports --write-csv --write-parquet
```

### Common errors & fixes

- **`Could not import gene_info`** → Install with `pip install gene-info` or add it to `PYTHONPATH`.
- **Markers missing columns** → Ensure `gene_symbol`, `cell_type_norm`, `species` (and optional `weight`) exist.
- **Parquet read error** → Install `pyarrow` (`pip install pyarrow`).
- **Missing `gene_symbol` in `adata.var`** → The adapter falls back to `var_names`.
- **No `rank_genes_groups`** → The adapter computes neighbors + Leiden and derives top markers by cluster mean.
- **Species mismatch** → Pass the correct `--species` (e.g., `human`, `mouse`, `pig`).

### Notes

- The adapter never densifies the full matrix; it only touches rows on demand for scoring/top‑K extraction.
- No GPU assumptions are made.
- Imports are minimal and localized where helpful.
