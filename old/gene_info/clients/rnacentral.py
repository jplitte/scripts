from __future__ import annotations
from dataclasses import dataclass
from urllib.parse import quote
from ..config import ApiConfig
from ..http import cached_get_json


@dataclass
class RNAcentralClient:
    cfg: ApiConfig

    def search(self, q: str, size: int = 5):
        url = f"{self.cfg.rnacentral_search}?query={quote(q)}&format=json&size={size}"
        data = cached_get_json(url, "rnacentral-UA")
        out = []
        for e in (data or {}).get("entries", []):
            out.append(
                {
                    "rnacentral_id": (e.get("id") or ""),
                    "fields": e.get("fields") or {},
                }
            )
        return out

    def details(self, urs: str):
        core = str(urs).split("_")[0]
        url = f"{self.cfg.rnacentral_base}/rna/{core}/?flat=true"
        xurl = f"{self.cfg.rnacentral_base}/rna/{core}/xrefs/?page_size=200"
        base = cached_get_json(url, "rnacentral-UA") or {}
        xrefs = cached_get_json(xurl, "rnacentral-UA")
        if isinstance(xrefs, dict):
            xrefs = xrefs.get("results")
        return base, (xrefs if isinstance(xrefs, list) else [])
