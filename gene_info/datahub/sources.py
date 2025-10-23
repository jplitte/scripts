# --- provider base & registry -----------------------------------------------
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Type, Optional, Any, List
from pathlib import Path


@dataclass
class ProviderContext:
    cache_dir: Path
    resources_dir: Path


class Provider(ABC):
    """Pluggable data source provider."""

    NAME: str  # unique identifier, e.g., "HPA_single_cell"

    def __init__(self, ctx: ProviderContext, params: Optional[Dict[str, Any]] = None):
        self.ctx = ctx
        self.params = params or {}

    # Implement the capabilities you need; all are optional.
    def fetch_markers(self) -> Optional[Path]:
        return None

    def fetch_gene_metadata(self) -> Optional[Path]:
        return None

    def fetch_ncRNA(self) -> Optional[Path]:
        return None

    def fetch_pathways(self) -> Optional[Path]:
        return None


# simple registry
_REGISTRY: Dict[str, Type[Provider]] = {}


def register_provider(cls: Type[Provider]):
    name = getattr(cls, "NAME", None)
    if not name:
        raise ValueError("Provider class must define NAME")
    if name in _REGISTRY:
        raise ValueError(f"Provider '{name}' already registered")
    _REGISTRY[name] = cls
    return cls


def get_provider_names() -> List[str]:
    return sorted(_REGISTRY.keys())


def make_provider(
    name: str, ctx: ProviderContext, params: Optional[Dict[str, Any]] = None
) -> Provider:
    cls = _REGISTRY.get(name)
    if not cls:
        raise KeyError(
            f"Unknown provider: {name}. Available: {', '.join(get_provider_names())}"
        )
    return cls(ctx, params=params)


# --- concrete providers ------------------------------------------------------
@register_provider
class HPAProvider(Provider):
    NAME = "HPA_single_cell"

    def fetch_markers(self) -> Optional[Path]:
        out_dir = self.ctx.resources_dir / "hpa"
        sf = SourceFetcher(out_dir)
        res = sf.fetch_hpa_single_cell()
        return res.path


@register_provider
class PanglaoProvider(Provider):
    NAME = "PanglaoDB"

    def fetch_markers(self) -> Optional[Path]:
        url = self.params.get("csv_url")  # optional project override
        if not url:
            raise ValueError(
                "PanglaoDB provider requires params.csv_url (project yaml)."
            )
        out_dir = self.ctx.resources_dir / "panglao"
        sf = SourceFetcher(out_dir)
        res = sf.fetch_panglao_markers(url)
        return res.path


@register_provider
class CellMarkerProvider(Provider):
    NAME = "CellMarker"

    def fetch_markers(self) -> Optional[Path]:
        url = self.params.get("csv_url")
        if not url:
            raise ValueError(
                "CellMarker provider requires params.csv_url (project yaml)."
            )
        out_dir = self.ctx.resources_dir / "cellmarker"
        sf = SourceFetcher(out_dir)
        res = sf.fetch_cellmarker_table(url)
        return res.path


@register_provider
class CLOntologyProvider(Provider):
    NAME = "CellOntology"

    def fetch_markers(self) -> Optional[Path]:
        # example: fetch a few CL terms if params.iris provided, else skip
        iris = self.params.get("iris", [])
        if not iris:
            return None
        out_dir = self.ctx.resources_dir / "cl"
        sf = SourceFetcher(out_dir)
        res = sf.fetch_ols_cl_terms(iris)
        return res.path


# --- YAML → providers --------------------------------------------------------
def build_providers_from_yaml(cfg: dict) -> dict:
    """
    Expect cfg like:
    sources:
      markers:
        - name: CellMarker
          params: { csv_url: "https://..." }
        - name: PanglaoDB
          params: { csv_url: "https://..." }
      gene_meta:
        - name: Ensembl
      pathways:
        - name: Reactome
    paths:
      cache_dir: ./out/cache
      resources_dir: ./out/resources
    """
    paths = cfg.get("paths", {})
    ctx = ProviderContext(
        cache_dir=Path(paths.get("cache_dir", "./out/cache")),
        resources_dir=Path(paths.get("resources_dir", "./out/resources")),
    )
    ctx.cache_dir.mkdir(parents=True, exist_ok=True)
    ctx.resources_dir.mkdir(parents=True, exist_ok=True)

    out = {}
    for group in ("markers", "ncRNA", "gene_meta", "pathways"):
        items = cfg.get("sources", {}).get(group, []) or []
        out[group] = [
            make_provider(item["name"], ctx, params=item.get("params"))
            for item in items
        ]
    return out


class SourceFetcher:
    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def _download_binary(self, url: str) -> bytes:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        return r.content

    def fetch_hpa_single_cell(self) -> FetchResult: ...
