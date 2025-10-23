#'obs' data are org'd like this:
# cell100000
# obs columns: ['Total count', 'Expressed genes', 'Lib size', 'Leiden', 'UMAP1', 'UMAP2']
# data are numerical values per cell

#'var' data are org'd like this:


# do the dual reads tend to cluster?
# do dual read numbers correlate with gene variance?
# do dual read numbers correlate with homology?

# plot human vs pig gene counts on a cell by call basis


# plot ratio of human to pig reads per cell by variance/homology

# DEG analysis for pig vs human genes in the dual expressing cells vs single expressing cells

# differential cell tyope analysis for dual expressing cells vs single expressing cells


# dual label prediction based on neighboring spots and on other data

#!/usr/bin/env python3
"""
Analyze cross-species (human/pig) signal per cell from parquet exports.

Expected files (default):
- out/var.parquet                  : gene metadata (one row per gene)
- out/<expressed_genes>.parquet    : tall table with columns like [cell_id, gene_id, counts]

What you get:
- out/cell_species_counts.parquet + .csv : per-cell totals and gene lists
- out/human_vs_pig_counts_scatter.png    : scatter plot of total human vs pig counts per cell
"""

from pathlib import Path
import sys
import re
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------- CONFIG -------------------------
OUT_DIR = Path("out")
VAR_PATH = OUT_DIR / "var.parquet"

# If you know the exact filename, set it here:
EXPRESSED_PARQUET = None  # e.g., Path("out/Expressed genes.parquet")

# Fallback search: first parquet whose name contains both "express" and "gene"
SEARCH_EXPRESSED = True

# Which columns to try for gene symbol / ensembl / IDs / counts
CAND_GENE_ID_COLS = ["gene_id", "feature_id", "gene_ids", "id"]
CAND_SYMBOL_COLS = ["gene_symbol", "symbol", "gene_name", "name"]
CAND_ENSEMBL_COLS = ["gene_ensembl", "ensembl_id", "ensembl", "gene_ensembl_id"]
CAND_CELL_ID_COLS = ["cell_id", "barcode", "cell"]
CAND_COUNT_COLS = ["count", "counts", "umi", "umis", "n", "value"]

# ----------------------------------------------------------


def fail(msg: str):
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(1)


def find_first_existing(df: pd.DataFrame, candidates: list[str], what: str) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    fail(
        f"Could not find a column for {what}. Tried: {candidates}. "
        f"Columns present: {list(df.columns)}"
    )


def infer_species_from_ensembl(gene_id: str) -> str | None:
    """
    Returns 'human', 'pig', or None if unknown.
    Human genes typically start with ENSG.
    Pig (Sus scrofa) genes typically start with ENSSSCG.
    """
    if not isinstance(gene_id, str):
        return None
    gid = gene_id.upper()
    if gid.startswith("ENSG"):
        return "human"
    if gid.startswith("ENSSSCG"):
        return "pig"
    return None


def main():
    if not VAR_PATH.exists():
        fail(f"Missing var parquet: {VAR_PATH}")

    # Load var metadata
    var_df = pd.read_parquet(VAR_PATH)

    # Identify key columns in var
    gene_id_col = find_first_existing(var_df, CAND_GENE_ID_COLS, "gene_id")
    symbol_col = find_first_existing(var_df, CAND_SYMBOL_COLS, "gene symbol")
    ensg_col = None
    for c in CAND_ENSEMBL_COLS:
        if c in var_df.columns:
            ensg_col = c
            break
    # If no explicit ensembl column, use the gene_id column as the ensembl identifier
    if ensg_col is None:
        ensg_col = gene_id_col

    var_map = var_df[[gene_id_col, symbol_col, ensg_col]].drop_duplicates()
    var_map = var_map.rename(
        columns={
            gene_id_col: "gene_id",
            symbol_col: "gene_symbol",
            ensg_col: "gene_ensembl",
        }
    )

    # Load "Expressed genes" tall table
    if EXPRESSED_PARQUET is not None:
        expr_path = Path(EXPRESSED_PARQUET)
        if not expr_path.exists():
            fail(f"Configured expressed genes parquet does not exist: {expr_path}")
    else:
        expr_path = None
        if SEARCH_EXPRESSED:
            for p in sorted(OUT_DIR.glob("*.parquet")):
                name = p.name.lower()
                if (
                    ("express" in name)
                    and ("gene" in name)
                    and ("var" not in name)
                    and ("obs" not in name)
                ):
                    expr_path = p
                    break
        if expr_path is None:
            fail(
                "Could not find an 'Expressed genes' parquet. "
                "Please set EXPRESSED_PARQUET to the exact file path."
            )

    expr_df = pd.read_parquet(expr_path)

    # Identify columns in expressed table
    cell_col = find_first_existing(expr_df, CAND_CELL_ID_COLS, "cell_id")
    eg_gene_col = find_first_existing(expr_df, CAND_GENE_ID_COLS, "gene_id")
    count_col = find_first_existing(expr_df, CAND_COUNT_COLS, "counts")

    # Merge to get symbols/ensembl and infer species
    merged = (
        expr_df[[cell_col, eg_gene_col, count_col]]
        .rename(
            columns={cell_col: "cell_id", eg_gene_col: "gene_id", count_col: "count"}
        )
        .merge(var_map, on="gene_id", how="left")
    )

    # If gene_ensembl missing, fill with gene_id; if gene_symbol missing, set to gene_id
    merged["gene_ensembl"] = merged["gene_ensembl"].fillna(merged["gene_id"])
    merged["gene_symbol"] = merged["gene_symbol"].fillna(merged["gene_id"])

    # Species inference
    merged["species"] = merged["gene_ensembl"].map(infer_species_from_ensembl)

    # Aggregate totals per cell x species
    totals = (
        merged.dropna(subset=["species"])
        .groupby(["cell_id", "species"], as_index=False)["count"]
        .sum()
    )

    wide = totals.pivot(index="cell_id", columns="species", values="count").fillna(0)
    # Ensure both columns exist
    for col in ["human", "pig"]:
        if col not in wide.columns:
            wide[col] = 0
    wide = wide.reset_index().rename(
        columns={"human": "total_human_counts", "pig": "total_pig_counts"}
    )

    # Per-cell gene lists by species: "SYMBOL|ENSEMBL" items
    merged["symbol_ens"] = (
        merged["gene_symbol"].astype(str) + "|" + merged["gene_ensembl"].astype(str)
    )

    def mk_list(df: pd.DataFrame) -> str:
        return ",".join(sorted(set(df["symbol_ens"].tolist())))

    human_lists = (
        merged[merged["species"] == "human"]
        .groupby("cell_id")
        .apply(mk_list)
        .rename("human_genes")
        .reset_index()
    )

    pig_lists = (
        merged[merged["species"] == "pig"]
        .groupby("cell_id")
        .apply(mk_list)
        .rename("pig_genes")
        .reset_index()
    )

    # Combine everything
    out_df = wide.merge(human_lists, on="cell_id", how="left").merge(
        pig_lists, on="cell_id", how="left"
    )

    out_df["has_human"] = out_df["total_human_counts"] > 0
    out_df["has_pig"] = out_df["total_pig_counts"] > 0
    out_df["has_both"] = out_df["has_human"] & out_df["has_pig"]

    # Save results
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_parquet = OUT_DIR / "cell_species_counts.parquet"
    out_csv = OUT_DIR / "cell_species_counts.csv"
    out_df.to_parquet(out_parquet, index=False)
    out_df.to_csv(out_csv, index=False)
    print(
        f"[OK] Saved per-cell species totals and gene lists to:\n  - {out_parquet}\n  - {out_csv}"
    )

    # Plot human vs pig counts per cell
    fig, ax = plt.subplots()
    ax.scatter(out_df["total_human_counts"], out_df["total_pig_counts"], s=10)
    ax.set_xlabel("Total human counts per cell")
    ax.set_ylabel("Total pig counts per cell")
    ax.set_title("Human vs Pig gene counts per cell")
    plot_path = OUT_DIR / "human_vs_pig_counts_scatter.png"
    plt.tight_layout()
    fig.savefig(plot_path, dpi=150)
    print(f"[OK] Saved scatter plot: {plot_path}")

    # Quick summary
    n_cells = len(out_df)
    n_both = int(out_df["has_both"].sum())
    print(
        f"[SUMMARY] Cells analyzed: {n_cells} | Cells with BOTH human & pig: {n_both}"
    )


if __name__ == "__main__":
    main()
