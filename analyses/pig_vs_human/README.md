Pig vs Human Analysis (project runners)
--------------------------------------

Thin scripts that pass `refs/species.yml` to the general spatialtools modules.

Inputs are expected under `C:\Users\jpl263\data\...` and outputs default to a
timestamped folder next to the input dataset: `analysis_<YYYYMMDD-HHMMSS>`.

Examples (planned):
- `python run_pipeline.py --h5ad C:\\Users\\jpl263\\data\\Proj\\sample.h5ad`
- `python run_analytics.py --counts <analysis_dir>\\cell_species_counts.parquet`

