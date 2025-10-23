# + in PipelineConfig
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class PipelineConfig:
    h5ad_path: Path
    out_dir: Path = Path("out")
    counts_layer: Optional[str] = "counts"
    leiden_key: str = "Leiden"
    min_counts_human: int = 10
    min_counts_pig: int = 10
    ratio_eps: float = 1e-9
    n_top_plot_genes: int = 30

    orthologs_csv: Optional[Path] = None
    ortholog_prefix_check: bool = True

    celltypist_model: Optional[Path] = None
    celltypist_min_proba: float = 0.5

    # NEW: tall-parquet (optional)
    generate_tall_parquet: bool = False
    tall_out_dir: Path = Path("out/X_long.parquet")
    tall_partition_by: Optional[str] = None
    tall_batch_nnz: int = 5_000_000
