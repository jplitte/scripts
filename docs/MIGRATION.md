# Migration Guide (Old → New)

This guide maps existing scripts to the new spatial-tools modules/CLIs.

- H5AD inspector
  - Old: `hd5a_tools/parse_anndata_hd5a.py`
  - New: `src/spatialtools/io/cli/parse_h5ad.py` (stub for now)

- Tall Parquet export
  - Old: `xeno_partition_tools/cli/h5da_to_tall_parquet.py`, `hd5a_tools/*`
  - New: preferred `src/spatialtools/io/cli/mtx_to_tall.py` (stub)
  - New (guarded): `src/spatialtools/io/cli/h5ad_to_tall.py` (refuses dense/huge by default)

- Species (pig vs human) inference + analytics
  - Old: `illumina_spatial/species_mix_scanpy_duckdb.py`, `species_mix_analytics*.py`
  - New: `src/spatialtools/categories` + `src/spatialtools/analytics` (stubs) with CLI in `categories/cli`
  - Runners: `analyses/pig_vs_human/*`

- Cell typing
  - Old: `illumina_spatial/gene_info_adapter.py`, `RNA_diffusion_deconv/decon/cell_typing_adapters/gene_info_adapter.py`
  - New: unified `src/spatialtools/celltyping/gene_info_adapter.py` (stub) and `celltyping/probabilistic.py` (stub)

- Pipelines
  - Old: `xeno_partition_tools/pipeline.py` + `cli/run_pipeline.py`
  - New: `src/spatialtools/pipelines/general.py` (stub) + project runners

Path policy:
- Inputs: `C:\\Users\\jpl263\\data\...`
- Refs:   `C:\\Users\\jpl263\\refs`
- Output: `<source_dir>\\analysis_<YYYYMMDD-HHMMSS>` by default

This refactor is staged; existing code remains while the new structure is built out.
