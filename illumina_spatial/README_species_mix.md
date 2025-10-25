# Species Mix Analysis (Scanpy + AnnSQL/DuckDB)

A fast, memory-aware pipeline for single-cell/spatial data that:

- Loads **either** a single `.h5ad` **or** a Parquet trio (`var.parquet`, `obs.parquet`, `X_long.parquet`)
- Infers species per gene (human vs pig) from `var["gene_ids"]` tokens and `var["gene_id"]` symbols
- Computes per-cell totals and flags dual-species cells
- Registers the data with **AnnSQL** (preferred) or raw **DuckDB** for SQL analytics
- Saves tidy outputs and a human-vs-pig scatter plot
- (Optional) Writes a **persistent AnnSQL `.asql` database** you can reopen later

---

## Install

```bash
pip install scanpy anndata numpy pandas duckdb pyarrow tqdm matplotlib scipy
# Recommended for SQL over AnnData:
pip install AnnSQL
```

> **Note:** Import is `from AnnSQL import AnnSQL` (capitalization matters), per the repo.

---

## Inputs

**Option A — H5AD (preferred)**

- `your_data.h5ad` (can open with `backed="r"`, auto-converted to memory for compute)

**Option B — Parquet trio**

- `var.parquet` — must include columns `gene_id` (symbol) and `gene_ids` (token string)
- `obs.parquet` — must include or derive index `cell_id`
- `X_long.parquet` — long matrix table with columns:
  - `cell_id` (string or dictionary-encoded string)
  - `gene_id` (string or dictionary-encoded string; **symbols**)
  - `value` (double)

Dictionary-encoded Arrow columns are automatically decoded to **string** and never cast to int.

---

## CLI Usage (Examples)

### 1) H5AD → outputs + persistent AnnSQL DB

```bash
python species_mix_scanpy_duckdb.py --h5ad your_data.h5ad   --save-h5ad out/with_species.h5ad   --asql-make-db-dir out/db --asql-db-name species_mix   --run-sql-examples
```

Writes:
- `out/cell_species_counts.parquet`
- `out/cell_species_counts.csv`
- `out/human_vs_pig_counts_scatter.png`
- `out/with_species.h5ad`
- `out/db/species_mix.asql`

### 2) Parquet trio → outputs (subset + streaming)

```bash
python species_mix_scanpy_duckdb.py --parquet-dir out/   --subset-cells 5000 --batch-rows 200000   --prefer genome   --run-sql-examples
```

### 3) Build **gene lists** per cell (memory-heavy)

```bash
python species_mix_scanpy_duckdb.py --parquet-dir out/   --build-gene-lists --prefer ensembl
```

### 4) Re-open **existing** AnnSQL DB (no AnnData needed)

```bash
python species_mix_scanpy_duckdb.py --asql-db out/db/species_mix.asql --run-sql-examples
```

---

## Species Inference Rules

1. Look for hints in `var["gene_ids"]` token first (preferred genome token):
   - **Human**: `ENSG`, `ENST`, `ENSP`, `GRCh37/38`, `NM_`, `NR_`
   - **Pig**: `ENSSSC`, `Sscrofa11.1` (or `Sscrofa` variants), `LOC\d+` (weak hint)
2. Fall back to `var["gene_id"]` (symbol) if token is inconclusive.
3. Conflicts honor `--prefer {genome|ensembl}` (default `genome`).

Result is stored in `var["species"]` as `human` or `pig` (or missing if truly ambiguous).

---

## Outputs

Tidy per-cell table at `out/cell_species_counts.{parquet,csv}` with columns:

- `cell_id`
- `total_human_umis`
- `total_pig_umis`
- `has_human` (total_human_umis > 0)
- `has_pig` (total_pig_umis > 0)
- `has_both` (both > 0)

Plot: `out/human_vs_pig_counts_scatter.png`

Optional: `--save-h5ad out/with_species.h5ad`

---

## SQL with AnnSQL / DuckDB

The script will use **AnnSQL** if installed:
```python
from AnnSQL import AnnSQL
asql = AnnSQL(adata=adata)            # in-memory
# or reopen a persistent DB:
asql = AnnSQL(db="out/db/species_mix.asql")

df = asql.query("SELECT species, COUNT(*) FROM var GROUP BY species")
```

If AnnSQL is *not* installed, the script creates DuckDB views (`obs`, `var`) and a sampled `X_long` view (up to 1e6 nnz) for demo queries.

**Example queries run by `--run-sql-examples`:**

- Dual cells per Leiden cluster (if `obs['leiden']` exists):
```sql
SELECT
  COALESCE(CAST(obs.leiden AS VARCHAR), 'NA') AS leiden,
  SUM(CASE WHEN obs.has_both THEN 1 ELSE 0 END) AS dual_cells,
  COUNT(*) AS total_cells
FROM obs
GROUP BY 1
ORDER BY dual_cells DESC;
```

- Top 20 human genes contributing in dual cells (requires `X_long` view or AnnSQL helper workflow):
```sql
WITH dual AS (SELECT cell_id FROM obs WHERE has_both = TRUE)
SELECT x.gene_id, SUM(x.value) AS total_counts
FROM X_long x
JOIN dual d USING (cell_id)
JOIN var USING (gene_id)
WHERE var.species = 'human'
GROUP BY x.gene_id
ORDER BY total_counts DESC
LIMIT 20;
```

> Tip: In AnnSQL you can also use convenience functions (e.g., `calculate_total_counts`, `expression_normalize`), then join outputs to `var` to filter by species.

---

## Notebook

A minimal notebook `species_mix_demo.ipynb` is included with cells showing both load modes, inference, totals, DuckDB/AnnSQL queries, and saving outputs.

---

## Acceptance Checklist

Running either input mode produces:
- `out/cell_species_counts.parquet` and `.csv`
- `out/human_vs_pig_counts_scatter.png`
- `var["species"]` non-empty where expected

Logs include:
- Parquet schema handling notes (dictionary decoding)
- First-batch preview from `X_long` streaming
- A small QC summary of human-only / pig-only / dual / none

AnnSQL:
- In-memory registration (if installed) or persistent DB creation with `--asql-make-db-dir` + `--asql-db-name`
- Example SQL queries execute without crashing (fallback path uses sampled `X_long`)

Performance:
- `--subset-cells` to reduce scale quickly (e.g., 5k)
- `--batch-rows` controls streaming chunk size (default 100k)

---

## Troubleshooting

- If you see errors about missing `AnnSQL`: install it with `pip install AnnSQL` or run without on-disk DB features.
- If Parquet columns show as integers: they’re probably *dictionary-encoded strings*; this script decodes them to string explicitly.
- If `X_long` is extremely large, increase `--batch-rows` and ensure sufficient disk throughput.
