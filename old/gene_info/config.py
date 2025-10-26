from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any
import yaml


@dataclass
class SourceEnsembl:
    base_url: str = "https://rest.ensembl.org"
    user_agent: str = "gene_info/1.0"
    retries_total: int = 5
    backoff_factor: float = 0.6


@dataclass
class SourceHPA:
    single_cell_tsv_url: str = ""
    user_agent: str = "Mozilla/5.0"
    enable: bool = True
    fields: List[str] = field(default_factory=list)


@dataclass
class SourceRNAcentral:
    api_base: str = "https://rnacentral.org/api/v1"
    search_base: str = "https://www.ebi.ac.uk/ebisearch/ws/rest/rnacentral"
    enable: bool = True


@dataclass
class SourceNCBI:
    eutils_base: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    tool: str = "gene_info"
    email: str = "lab@example.org"
    enable: bool = True


@dataclass
class SourcePanglao:
    csv_url: Optional[str] = None


@dataclass
class SourceCellMarker:
    csv_url: Optional[str] = None


@dataclass
class Sources:
    ensembl: SourceEnsembl = field(default_factory=SourceEnsembl)
    hpa: SourceHPA = field(default_factory=SourceHPA)
    rnacentral: SourceRNAcentral = field(default_factory=SourceRNAcentral)
    ncbi: SourceNCBI = field(default_factory=SourceNCBI)
    panglaodb: SourcePanglao = field(default_factory=SourcePanglao)
    cellmarker: SourceCellMarker = field(default_factory=SourceCellMarker)


@dataclass
class Paths:
    cache_dir: Path = Path("./out/cache")
    resources_dir: Path = Path("./out/resources")


@dataclass
class SpeciesConfig:
    human_prefix: str = "ENSG"
    pig_prefix: str = "ENSSSCG"
    aliases: Dict[str, List[str]] = field(
        default_factory=lambda: {
            "human": ["human", "Homo sapiens", "homo_sapiens"],
            "pig": ["pig", "Sus scrofa", "sus_scrofa"],
        }
    )


@dataclass
class Organs:
    target_tissues: List[str] = field(
        default_factory=lambda: ["liver", "kidney", "heart", "lung"]
    )


@dataclass
class Classification:
    overrides: Dict[str, str] = field(default_factory=dict)
    marker_sources: List[str] = field(
        default_factory=lambda: ["CellMarker", "PanglaoDB", "HPA_single_cell"]
    )


@dataclass
class RuntimeCtls:
    concurrency: Dict[str, int] = field(
        default_factory=lambda: {"ensembl": 5, "hpa": 3, "workers": 8}
    )
    timeouts: Dict[str, int] = field(default_factory=lambda: {"http": 30})


@dataclass
class ProjectConfig:
    project: str = "default"
    paths: Paths = field(default_factory=Paths)
    sources: Sources = field(default_factory=Sources)
    species: SpeciesConfig = field(default_factory=SpeciesConfig)
    organs: Organs = field(default_factory=Organs)
    classification: Classification = field(default_factory=Classification)
    runtime: RuntimeCtls = field(default_factory=RuntimeCtls)

    @staticmethod
    def load(path: str | Path) -> "ProjectConfig":
        with open(path, "r") as f:
            raw = yaml.safe_load(f) or {}

        # shallow merge into dataclasses
        def merge(dc, data):
            for k, v in (data or {}).items():
                if not hasattr(dc, k):
                    continue
                cur = getattr(dc, k)
                if hasattr(cur, "__dict__") and isinstance(v, dict):
                    merge(cur, v)
                else:
                    setattr(dc, k, v)
            return dc

        cfg = ProjectConfig()
        merge(cfg, raw)
        # ensure dirs exist
        cfg.paths.cache_dir.mkdir(parents=True, exist_ok=True)
        cfg.paths.resources_dir.mkdir(parents=True, exist_ok=True)
        # basic validation
        if cfg.sources.hpa.enable and not cfg.sources.hpa.single_cell_tsv_url:
            # not fatal; warn in logs if needed
            pass
        return cfg
