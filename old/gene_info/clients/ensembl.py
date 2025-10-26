from __future__ import annotations
from dataclasses import dataclass
from urllib.parse import quote
from ..config import ApiConfig
from ..http import cached_get_json


@dataclass
class EnsemblClient:
    cfg: ApiConfig

    def ping(self) -> bool:
        url = f"{self.cfg.ensembl_base}/info/ping?content-type=application/json"
        return cached_get_json(url, self.cfg.user_agent) is not None

    @staticmethod
    def _species_key(s: str) -> str:
        s = (s or "").strip().lower()
        return (
            "sus_scrofa" if s in {"sus scrofa", "sus_scrofa", "pig"} else "homo_sapiens"
        )

    def lookup_symbol(self, species: str, symbol: str):
        sp = self._species_key(species)
        sym = quote((symbol or "").strip())
        url1 = f"{self.cfg.ensembl_base}/lookup/symbol/{sp}/{sym}?content-type=application/json"
        data1 = cached_get_json(url1, self.cfg.user_agent)
        if isinstance(data1, dict) and data1.get("id"):
            return data1["id"], url1

        url2 = f"{self.cfg.ensembl_base}/xrefs/symbol/{sp}/{sym}?content-type=application/json"
        data2 = cached_get_json(url2, self.cfg.user_agent)
        if isinstance(data2, list):
            for hit in data2:
                if (hit or {}).get("type", "").lower() == "gene" and hit.get("id"):
                    return hit["id"], url2
            if data2 and data2[0].get("id"):
                return data2[0]["id"], url2
        return None, url2

    def homology_by_id(self, gene_id: str, species: str):
        sp = self._species_key(species)
        target = "sus_scrofa" if sp == "homo_sapiens" else "homo_sapiens"
        url = (
            f"{self.cfg.ensembl_base}/homology/id/{sp}/{gene_id}"
            f"?target_species={target};type=orthologues;aligned=0;content-type=application/json"
        )
        data = cached_get_json(url, self.cfg.user_agent)
        hits = []
        if isinstance(data, dict) and data.get("data"):
            entry = data["data"][0]
            for h in entry.get("homologies", []):
                tgt = h.get("target", {}) or {}
                src = h.get("source", {}) or {}
                hits.append(
                    (
                        h.get("type"),
                        tgt.get("id"),
                        src.get("perc_id"),
                        tgt.get("perc_id"),
                        tgt.get("display_id"),
                    )
                )
        return hits, url

    def lookup_meta(self, gene_id: str):
        url = (
            f"{self.cfg.ensembl_base}/lookup/id/{gene_id}?content-type=application/json"
        )
        data = cached_get_json(url, self.cfg.user_agent) or {}
        disp = (data.get("display_name") or "") if isinstance(data, dict) else ""
        desc = data.get("description") or ""
        gene_name = desc.split(" [Source:")[0] if desc else ""
        return disp, gene_name

    def count_transcripts(self, gene_id: str) -> int:
        url = f"{self.cfg.ensembl_base}/overlap/id/{gene_id}?feature=transcript;content-type=application/json"
        data = cached_get_json(url, self.cfg.user_agent)
        if isinstance(data, list):
            return len(data)
        # fallback
        url2 = f"{self.cfg.ensembl_base}/lookup/id/{gene_id}?expand=1;content-type=application/json"
        data2 = cached_get_json(url2, self.cfg.user_agent)
        if isinstance(data2, dict):
            arr = data2.get("Transcript") or data2.get("transcript") or []
            return len(arr) if isinstance(arr, list) else 0
        return 0
