# resolvers/mirna.py
from __future__ import annotations
from dataclasses import dataclass
import re
from ..models import PanelRow, ResultRow
from ..clients.rnacentral import RNAcentralClient
from ..clients.hpa import HPAClient
from ..clients.ensembl import EnsemblClient
from ..classify import classify

MIR_LIKE_RE = re.compile(
    r"(?i)^(?:[a-z]{3}-)?(?:mir|mirna|let)-\d+[a-z]?(?:-\d+)?(?:-(?:5p|3p))?$|^MIR\d+$"
)


@dataclass
class MiRNAResolver:
    rc: RNAcentralClient
    hpa: HPAClient
    ensembl: EnsemblClient

    def looks_like_mirna(self, sym: str) -> bool:
        return bool(sym) and bool(MIR_LIKE_RE.match(sym.strip()))

    def resolve(self, row: PanelRow, skip_cell_types: bool = False) -> ResultRow:
        r = ResultRow()
        r.set(
            symbol=row.symbol,
            species=row.species,
            probe_set=row.probe_set,
            category=row.category or "miRNA",
        )
        hits = self.rc.search(row.symbol, size=8)
        best = None
        for h in hits:
            fields = h.get("fields") or {}
            org = (
                (fields.get("organism") or [""])[0].lower()
                if isinstance(fields.get("organism"), list)
                else ""
            )
            rnat = (
                (fields.get("rna_type") or [""])[0].lower()
                if isinstance(fields.get("rna_type"), list)
                else ""
            )
            score = (10 if "mirna" in rnat else 0) + (
                5 if ("sus" in org or "homo" in org) else 0
            )
            if best is None or score > best[0]:
                best = (score, h)
        if not best:
            r.set(caution_note="miRNA-like symbol but no RNAcentral match")
            return r

        urs = best[1].get("rnacentral_id", "")
        base, xrefs = self.rc.details(urs)
        r.set(
            ncRNA_type=((base or {}).get("rna_type") or ""),
            rnacentral_id=urs,
            rnacentral_url=f"https://rnacentral.org/rna/{str(urs).split('_')[0]}",
            evidence_url=f"https://rnacentral.org/rna/{str(urs).split('_')[0]}",
        )

        # extract miRBase and Ensembl from xrefs (same logic as your script)
        mirbase_primary, mirbase_all, mirbase_url = "", "", ""
        h_ensg, p_ensg = "", ""
        for xf in xrefs or []:
            db = (xf.get("database") or "").lower()
            if db == "mirbase":
                acc = xf.get("accession") or xf.get("external_id") or xf.get("id")
                if acc:
                    if not mirbase_primary and str(acc).startswith(("MIMAT", "MI")):
                        mirbase_primary = str(acc)
                    mirbase_all = ";".join(filter(None, [mirbase_all, str(acc)]))
            if db == "ensembl":
                acc = xf.get("accession") or xf.get("external_id") or xf.get("id") or ""
                if acc.startswith("ENSG"):
                    h_ensg = acc
                if acc.startswith("ENSSSCG"):
                    p_ensg = acc
        if mirbase_primary:
            mirbase_url = f"https://www.mirbase.org/search/?query={mirbase_primary}"
        r.set(
            mirbase_primary=mirbase_primary,
            mirbase_accessions=mirbase_all,
            mirbase_url=mirbase_url,
            miRNA_human_ensembl_from_xref=h_ensg,
            miRNA_pig_ensembl_from_xref=p_ensg,
            miRNA_orthology_via_family=(
                "human+pig"
                if h_ensg and p_ensg
                else "human_only"
                if h_ensg
                else "pig_only"
                if p_ensg
                else ""
            ),
        )

        # HPA (try human hint if we have it)
        hint = h_ensg or row.symbol
        r.set(hpa_gene_url=self.hpa.gene_url(hint))
        hpa_json = self.hpa.fetch(h_ensg, row.symbol) if hint else None
        if hpa_json:
            r.set(**self.hpa.extract_overview(hpa_json))
            strengths = self.hpa.extract_tissue_strengths(hpa_json)
            for t in self.hpa.beh.target_tissues:
                if t in strengths:
                    r.set(**{f"{t}_strength (nTPM/NX)": strengths[t]})
        r.set(
            caution_note="miRNA via RNAcentral/miRBase; Ensembl-compara homology may not apply."
        )
        return r
