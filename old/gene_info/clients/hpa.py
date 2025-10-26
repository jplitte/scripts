from __future__ import annotations
from dataclasses import dataclass
import json, re
from ..config import ApiConfig, Behavior
from ..http import cached_get_json


@dataclass
class HPAClient:
    cfg: ApiConfig
    beh: Behavior

    @staticmethod
    def gene_url(hint: str) -> str:
        return f"https://www.proteinatlas.org/{hint}"

    def fetch(self, ensembl_gene_id: str | None, symbol: str | None):
        urls = []
        if ensembl_gene_id:
            urls.append(f"https://www.proteinatlas.org/{ensembl_gene_id}.json")
        if symbol:
            urls.append(f"https://www.proteinatlas.org/{symbol}.json")
        for u in urls:
            data = cached_get_json(u, self.cfg.hpa_user_agent)
            if data:
                return data
        return None

    # --- extraction helpers (condensed versions of your logic) ---
    @staticmethod
    def _get_top(obj, key):
        if not isinstance(obj, dict):
            return None
        k = str(key).lower()
        for kk, vv in obj.items():
            if str(kk).lower() == k:
                return vv
        return None

    def extract_overview(self, hpa_json: dict) -> dict:
        def list_to_str(v):
            return (
                "; ".join(v)
                if isinstance(v, list)
                else ("" if v in (None, "", "NA") else str(v))
            )

        def compact(d):
            return (
                json.dumps(d, separators=(",", ":"), sort_keys=True)
                if isinstance(d, dict)
                else ""
            )

        get = lambda k: self._get_top(hpa_json, k)
        return {
            "rna_tissue_specificity": list_to_str(get("RNA tissue specificity")),
            "rna_tissue_distribution": list_to_str(get("RNA tissue distribution")),
            "rna_tissue_specificity_score": list_to_str(
                get("RNA tissue specificity score")
            ),
            "rna_tissue_specific_ntpm_json": compact(get("RNA tissue specific nTPM")),
            "rna_single_cell_type_specificity": list_to_str(
                get("RNA single cell type specificity")
            ),
            "rna_single_cell_type_distribution": list_to_str(
                get("RNA single cell type distribution")
            ),
            "rna_single_cell_type_specificity_score": list_to_str(
                get("RNA single cell type specificity score")
            ),
            "rna_single_cell_type_specific_ntpm_json": compact(
                get("RNA single cell type specific nTPM")
            ),
            "rna_tissue_cell_type_enrichment": list_to_str(
                get("RNA tissue cell type enrichment")
            ),
        }

    def extract_tissue_strengths(self, hpa_json: dict) -> dict:
        targets = set(self.beh.target_tissues)
        strengths = {}
        flat = self._get_top(hpa_json, "RNA tissue specific nTPM")
        if isinstance(flat, dict):
            for k, v in flat.items():
                name = (k or "").strip().lower()
                if name in targets:
                    try:
                        val = float(v)
                        strengths[name] = max(val, strengths.get(name, 0.0))
                    except Exception:
                        pass
        return strengths
