# spatial-tools (work-in-progress)

This repository is being refactored into a reusable toolkit for spatial transcriptomics workflows.

Goals of the reorg:
- Provide general-purpose modules for IO, category inference, analytics, cell typing, and pipelines.
- Make pig vs human analysis a small, project-specific runner that uses general modules.
- Keep reference data under `C:\Users\jpl263\refs` and datasets under `C:\Users\jpl263\data`.
- Write analysis outputs to a timestamped folder next to the input dataset: `analysis_<YYYYMMDD-HHMMSS>`.

New top-level layout (modules vs project folders):

- `src/spatialtools` — modules (importable Python package)
  - `common` — shared utilities (paths, run metadata)
  - `io` — H5AD/Parquet helpers and guarded tall export CLIs
  - `categories` — general category inference (config-driven)
  - `analytics` — metrics, plots, cluster enrichment, DEG
  - `celltyping` — unified gene_info adapter and scanpy fallback
  - `pipelines` — orchestration entry points
- `packages/spatial_deconvolution` — module (wrap existing decon tools; will import from `spatialtools`)
- `analyses/pig_vs_human` — project folder (thin runners referencing `refs/species.yml`)
- `refs` — project folder (reference tables and configs; read-only in workflows)
- `env` — project folder (conda/pip environment files)
- `docs` — project folder (architecture, CLIs, migration notes)
- `notebooks` — project folder (demos; small inputs only)
- `bin` — project folder (optional thin CLI wrappers)

Path policy:
- Input base: `C:\Users\jpl263\data` (pass `--h5ad` or `--input-dir` under this base)
- References base: `C:\Users\jpl263\refs`
- Output default: `source_dir/analysis_<YYYYMMDD-HHMMSS>` (overridable with `--out-dir`)

Status:
- This branch scaffolds the new structure with stubs and documentation. Existing scripts remain unaffected.

Quickstart (local, without install):
- PowerShell: `$env:PYTHONPATH = (Resolve-Path 'src').Path`
- Inspect H5AD: `python -m spatialtools.io.cli.parse_h5ad --h5ad C:\Users\jpl263\data\Proj\sample.h5ad info`
- MTX → tall Parquet: `python -m spatialtools.io.cli.mtx_to_tall --mtx C:\Users\jpl263\data\Proj\X.mtx --obs C:\Users\jpl263\data\Proj\obs.parquet --var C:\Users\jpl263\data\Proj\var.parquet --out-dir C:\Users\jpl263\data\Proj\analysis_YYYYMMDD-HHMMSS\X_long.parquet`
- Categories from H5AD: `python -m spatialtools.categories.cli.categories_from_h5ad --h5ad C:\Users\jpl263\data\Proj\sample.h5ad`
- Pig vs Human runner: `python analyses\pig_vs_human\run_pipeline.py --h5ad C:\Users\jpl263\data\Proj\sample.h5ad`

Config file (optional):
- Add `--config configs/spatialtools.yml` to use default paths and analytics settings.
  - Paths: data_dir, refs_dir, out_dir (or default analysis_<timestamp>)
  - Species config: refs/species.yml
  - Analytics defaults: x_cat, y_cat, use_genes, log10
