from __future__ import annotations
from dataclasses import dataclass
from urllib.parse import quote
from ..config import ApiConfig
from ..http import cached_get_json


@dataclass
class NCBIClient:
    cfg: ApiConfig

    @staticmethod
    def _taxid(species: str) -> int:
        s = (species or "").strip().lower()
        return 9823 if "sus" in s or "pig" in s else 9606

    def resolve_loc(self, symbol: str, species: str):
        taxid = self._taxid(species)
        term = f"{symbol}[Gene Name] AND txid{taxid}[Organism:exp]"
        esearch = cached_get_json(
            f"{self.cfg.ncbi_base}/esearch.fcgi?db=gene&retmode=json&term={quote(term)}&tool={self.cfg.ncbi_tool}&email={self.cfg.ncbi_email}",
            self.cfg.user_agent,
        )
        ids = ((esearch or {}).get("esearchresult") or {}).get("idlist") or []
        if not ids:
            return None
        gid = ids[0]
        esum = cached_get_json(
            f"{self.cfg.ncbi_base}/esummary.fcgi?db=gene&retmode=json&id={gid}&tool={self.cfg.ncbi_tool}&email={self.cfg.ncbi_email}",
            self.cfg.user_agent,
        )
        doc = ((esum or {}).get("result") or {}).get(str(gid)) or {}
        return {
            "gene_id": str(gid),
            "symbol": doc.get("name") or symbol,
            "description": (doc.get("description") or ""),
            "url": f"https://www.ncbi.nlm.nih.gov/gene/{gid}",
        }
