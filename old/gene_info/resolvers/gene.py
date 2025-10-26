# resolvers/gene.py
from __future__ import annotations
from dataclasses import dataclass
import re
from ..models import PanelRow, ResultRow
from ..clients.ensembl import EnsemblClient
from ..clients.hpa import HPAClient
from ..clients.ncbi import NCBIClient
from ..classify import classify

LOC_RE = re.compile(r"(?i)^LOC\d{3,}$")


@dataclass
class GeneResolver:
    ensembl: EnsemblClient
    hpa: HPAClient
    ncbi: NCBIClient

    @staticmethod
    def species_key(s: str) -> str:
        s = (s or "").strip().lower()
        return (
            "sus_scrofa" if s in {"sus scrofa", "sus_scrofa", "pig"} else "homo_sapiens"
        )

    def resolve(self, row: PanelRow, skip_cell_types: bool = False) -> ResultRow:
        r = ResultRow()
        r.set(
            symbol=row.symbol,
            species=row.species,
            probe_set=row.probe_set,
            category=row.category,
        )

        spkey = self.species_key(row.species)
        gene_id, lookup_url = self.ensembl.lookup_symbol(row.species, row.symbol)
        if lookup_url:
            r.set(evidence_url=lookup_url)

        # LOC fallback
        if not gene_id and LOC_RE.match(row.symbol or ""):
            ncbi = self.ncbi.resolve_loc(row.symbol, row.species)
            if ncbi:
                r.set(
                    ncbi_gene_id=ncbi["gene_id"],
                    ncbi_gene_symbol=ncbi["symbol"],
                    ncbi_gene_desc=ncbi["description"],
                    ncbi_gene_url=ncbi["url"],
                    evidence_url=ncbi["url"],
                )
                r.set(caution_note="Resolved via NCBI Gene (LOC placeholder).")

        if spkey == "sus_scrofa":
            r.set(pig_ensembl_gene_id=gene_id or "")
        else:
            r.set(human_ensembl_gene_id=gene_id or "")

        hits, hom_url = ([], "")
        if gene_id:
            hits, hom_url = self.ensembl.homology_by_id(gene_id, row.species)
            r.set(evidence_url=hom_url)

        if hits:
            r.set(ortholog_count=len(hits))
            best = max(hits, key=lambda h: (float(h[2]) if h[2] is not None else -1.0))
            typ, tgt, p12, p21, _ = best
            r.set(
                orthology_type=typ,
                perc_id_human_to_pig=p12 or "",
                perc_id_pig_to_human=p21 or "",
            )
            if spkey == "sus_scrofa":
                r.set(human_ensembl_gene_id=tgt)
            else:
                r.set(pig_ensembl_gene_id=tgt)

        # Meta + splice counts
        if r.values["human_ensembl_gene_id"]:
            disp, gname = self.ensembl.lookup_meta(r.values["human_ensembl_gene_id"])
            r.set(
                gene_name=gname,
                splice_variant_count=self.ensembl.count_transcripts(
                    r.values["human_ensembl_gene_id"]
                ),
            )
        if r.values["pig_ensembl_gene_id"]:
            r.set(
                pig_splice_variant_count=self.ensembl.count_transcripts(
                    r.values["pig_ensembl_gene_id"]
                )
            )

        # HPA & category
        hpa_hint = r.values["human_ensembl_gene_id"] or row.symbol
        r.set(hpa_gene_url=self.hpa.gene_url(hpa_hint))
        hpa_json = (
            self.hpa.fetch(r.values["human_ensembl_gene_id"], row.symbol)
            if hpa_hint
            else None
        )
        if hpa_json:
            meta = self.hpa.extract_overview(hpa_json)
            r.set(**meta)
            strengths = self.hpa.extract_tissue_strengths(hpa_json)
            for t, val in strengths.items():
                r.set(**{f"{t}_strength (nTPM/NX)": val})
            if not r.values["category"]:
                hk = (
                    meta.get("rna_tissue_distribution", "").lower() == "detected in all"
                )
                r.set(category=classify(row.symbol, looks_housekeeping=hk))
        else:
            if not r.values["category"]:
                r.set(category=classify(row.symbol, looks_housekeeping=False))

        # pig-specific flag
        tag = (row.symbol or "").lower().startswith
        pig_tagged = any(
            (row.symbol or "").lower().startswith(p) for p in self.hpa.beh.pig_prefixes
        )
        r.set(
            pig_specific_flag=("Yes" if pig_tagged else ("No" if hits else "Unknown"))
        )
        return r
