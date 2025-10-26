from __future__ import annotations

from .io import AnnDataLoader, TallParquetWriter
from xeno_partition_tools.config import PipelineConfig  # absolute import avoids relative-import issues

class DualSpeciesPipeline:
    def __init__(self, cfg: PipelineConfig):
        ...

class DualSpeciesPipeline:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

    def run(self):
        out = self.cfg.out_dir
        out.mkdir(parents=True, exist_ok=True)

        loader = AnnDataLoader(self.cfg.h5ad_path, counts_layer=self.cfg.counts_layer)
        adata = loader.load()
        X = loader.get_matrix()

        # NEW: optional tall Parquet export
        if self.cfg.generate_tall_parquet:
            TallParquetWriter(self.cfg.tall_out_dir).write(
                adata,
                X,
                batch_nnz=self.cfg.tall_batch_nnz,
                partition_by=self.cfg.tall_partition_by,
            )

        # (rest of pipeline unchanged)
        # species masks, per-cell metrics, plots, DEG, orthologs, enrichment, celltypist…
