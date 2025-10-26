import pandas as pd
from .normalize import normalize_cell_type


def unify_markers(
    cellmarker_df: pd.DataFrame | None,
    panglao_df: pd.DataFrame | None,
    hpa_sc: pd.DataFrame | None,
) -> pd.DataFrame:
    # Expect frames with at least: gene (symbol/ensembl), cell_type, species, tissue (optional)
    frames = []
    if cellmarker_df is not None:
        cm = cellmarker_df.rename(columns=str.lower)
        # heuristics for standard columns
        g = (
            "gene"
            if "gene" in cm.columns
            else ("marker" if "marker" in cm.columns else None)
        )
        ct = (
            "celltype"
            if "celltype" in cm.columns
            else ("cell_type" if "cell_type" in cm.columns else None)
        )
        if g and ct:
            frames.append(
                pd.DataFrame(
                    {
                        "gene_symbol": cm[g].astype(str),
                        "cell_type": cm[ct].astype(str),
                        "species": (cm.get("species") or "human"),
                        "source": "CellMarker",
                        "weight": 1.0,
                    }
                )
            )
    if panglao_df is not None:
        pg = panglao_df.rename(columns=str.lower)
        g = (
            "official gene symbol"
            if "official gene symbol" in pg.columns
            else ("gene" if "gene" in pg.columns else None)
        )
        ct = (
            "cell type"
            if "cell type" in pg.columns
            else ("cell_type" if "cell_type" in pg.columns else None)
        )
        if g and ct:
            frames.append(
                pd.DataFrame(
                    {
                        "gene_symbol": pg[g].astype(str),
                        "cell_type": pg[ct].astype(str),
                        "species": (pg.get("species") or "human"),
                        "source": "PanglaoDB",
                        "weight": 0.8,
                    }
                )
            )
    if hpa_sc is not None:
        hp = hpa_sc.rename(columns=str.lower)
        if {"gene name", "cell type", "nptm"}.issubset(hp.columns) or {
            "gene name",
            "cell type",
            "ntpm",
        }.issubset(hp.columns):
            nt = "nptm" if "nptm" in hp.columns else "ntpm"
            frames.append(
                pd.DataFrame(
                    {
                        "gene_symbol": hp["gene name"].astype(str),
                        "cell_type": hp["cell type"].astype(str),
                        "species": "human",
                        "source": "HPA_single_cell",
                        "weight": hp[nt].astype(float).clip(lower=0.0),
                    }
                )
            )

    if not frames:
        return pd.DataFrame(
            columns=[
                "gene_symbol",
                "cell_type",
                "species",
                "source",
                "weight",
                "cell_type_norm",
            ]
        )
    merged = pd.concat(frames, ignore_index=True)
    merged["cell_type_norm"] = merged["cell_type"].map(normalize_cell_type)
    # basic dedupe; keep max weight across sources
    merged = merged.groupby(
        ["gene_symbol", "cell_type_norm", "species"], as_index=False
    ).agg({"weight": "max"})
    return merged
