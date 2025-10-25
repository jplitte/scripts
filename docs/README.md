# Spatial Tools (Architecture Overview)

- Modules (src/spatialtools)
  - common: path policy, run metadata
  - io: h5ad/parquet helpers; guarded tall exporters
  - categories: config-driven category inference
  - analytics: metrics, plots, enrichment, DEG
  - celltyping: unified gene_info adapter + scanpy fallback
  - pipelines: orchestration

- Project folders
  - analyses/pig_vs_human: thin runners referencing `refs/species.yml`
  - refs: reference datasets and configs (read-only at runtime)
  - env: environment files
  - notebooks: small demos

Path policy:
- Inputs: `C:\\Users\\jpl263\\data\...`
- Refs:   `C:\\Users\\jpl263\\refs`
- Output: `<source_dir>\\analysis_<YYYYMMDD-HHMMSS>` (unless `--out-dir` is set)

Migration notes (old → new):
- hd5a_tools/parse_anndata_hd5a.py → src/spatialtools/io/cli/parse_h5ad.py (stubbed)
- Tall export: prefer src/spatialtools/io/cli/mtx_to_tall.py; h5ad path is guarded
- species_mix_* → src/spatialtools/categories + src/spatialtools/analytics CLIs
- gene_info adapters unified under src/spatialtools/celltyping

This is a WIP scaffold on branch `refactor/spatial-tools-structure`.
