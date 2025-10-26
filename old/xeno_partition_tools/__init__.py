# xeno_partition_tools/__init__.py
from __future__ import annotations
import importlib

__all__ = [
    "PipelineConfig",
    "AnnDataLoader",
    "TallParquetWriter",
    "SpeciesAnnotator",
    "MetricsComputer",
    "Plotter",
    "DEGAnalyzer",
    "OrthologAnalyzer",
    "ClusterEnrichment",
    "DualSpeciesPipeline",
]

# Map export name -> "submodule:attribute"
_exports = {
    "PipelineConfig":      "config:PipelineConfig",
    "AnnDataLoader":       "io:AnnDataLoader",
    "TallParquetWriter":   "io:TallParquetWriter",
    "SpeciesAnnotator":    "species:SpeciesAnnotator",
    "MetricsComputer":     "metrics:MetricsComputer",
    "Plotter":             "plots:Plotter",
    "DEGAnalyzer":         "deg:DEGAnalyzer",
    "OrthologAnalyzer":    "orthologs:OrthologAnalyzer",
    "ClusterEnrichment":   "cluster:ClusterEnrichment",
    "DualSpeciesPipeline": "pipeline:DualSpeciesPipeline",
}

def __getattr__(name: str):
    target = _exports.get(name)
    if not target:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = target.split(":")
    mod = importlib.import_module(f".{mod_name}", __name__)
    return getattr(mod, attr)
