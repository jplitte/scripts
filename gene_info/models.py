from dataclasses import dataclass, field
from typing import Dict

OUTPUT_FIELDS = [
    "symbol",
    "species",
    "probe_set",
    "category",
    "gene_name",
    "human_ensembl_gene_id",
    "pig_ensembl_gene_id",
    "splice_variant_count",
    "pig_splice_variant_count",
    "orthology_type",
    "ortholog_count",
    "perc_id_human_to_pig",
    "perc_id_pig_to_human",
    "pig_specific_flag",
    "rna_tissue_specificity_score",
    "liver_strength (nTPM/NX)",
    "kidney_strength (nTPM/NX)",
    "heart_strength (nTPM/NX)",
    "lung_strength (nTPM/NX)",
    "rna_tissue_specificity",
    "rna_tissue_cell_type_enrichment",
    "rna_tissue_distribution",
    "rna_tissue_specific_ntpm_json",
    "liver_cell_types",
    "kidney_cell_types",
    "heart_cell_types",
    "lung_cell_types",
    "rna_single_cell_type_specificity",
    "rna_single_cell_type_distribution",
    "rna_single_cell_type_specificity_score",
    "rna_single_cell_type_specific_ntpm_json",
    "hpa_gene_url",
    "evidence_url",
    "caution_note",
    "ncRNA_type",
    "rnacentral_id",
    "mirbase_accessions",
    "mirbase_primary",
    "rnacentral_url",
    "mirbase_url",
    "rfam_accession",
    "rfam_description",
    "rfam_url",
    "mirna_length",
    "miRNA_human_ensembl_from_xref",
    "miRNA_pig_ensembl_from_xref",
    "miRNA_orthology_via_family",
    "ncbi_gene_id",
    "ncbi_gene_symbol",
    "ncbi_gene_desc",
    "ncbi_gene_url",
]


@dataclass
class PanelRow:
    symbol: str
    species: str
    probe_set: str = ""
    category: str = ""


@dataclass
class ResultRow:
    values: Dict[str, str] = field(
        default_factory=lambda: {k: "" for k in OUTPUT_FIELDS}
    )

    def set(self, **kwargs):
        for k, v in kwargs.items():
            self.values[k] = "" if v is None else str(v)
