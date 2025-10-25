#!/usr/bin/env python3
import argparse
from pathlib import Path
from datetime import datetime
import sys
import numpy as np
import pandas as pd


def log(msg: str) -> None:
    print(f"[build-atlas {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------
# Generic helpers
# ---------------------------


def _find_single_tsv_in_dir(dir_path: Path) -> Path:
    """
    Your refs/ layout stores a single .tsv file inside a folder named like the file.
    Return the path to that inner TSV.
    """
    if dir_path.is_file() and dir_path.suffix.lower() == ".tsv":
        return dir_path
    if not dir_path.exists() or not dir_path.is_dir():
        raise FileNotFoundError(f"Missing directory: {dir_path}")
    candidates = sorted([p for p in dir_path.glob("*.tsv") if p.is_file()])
    if not candidates:
        # also look one level deeper, sometimes they zip-unpack into subdirs
        candidates = sorted([p for p in dir_path.rglob("*.tsv") if p.is_file()])
    if not candidates:
        raise FileNotFoundError(f"No .tsv found inside {dir_path}")
    if len(candidates) > 1:
        log(f"WARN: multiple TSVs in {dir_path}, taking first: {candidates[0].name}")
    return candidates[0]


def _read_tsv_flex(path: Path) -> pd.DataFrame:
    log(f"READ {path.name}")
    df = pd.read_csv(path, sep="\t")
    log(f"  shape={df.shape}, head cols={list(df.columns)[:8]}")
    return df


def _pick_col(df: pd.DataFrame, candidates, required=True, ctx="") -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise SystemExit(f"{ctx}: none of {candidates} found in columns")
    return None


def _pivot_log1p(
    df: pd.DataFrame, gene_col: str, label_col: str, value_col: str, prefix: str
) -> pd.DataFrame:
    df = df[[gene_col, label_col, value_col]].copy()
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce").fillna(0.0)
    df["__col__"] = prefix + df[label_col].astype(str)
    wide = df.pivot_table(
        index=gene_col, columns="__col__", values=value_col, aggfunc="mean"
    ).fillna(0.0)
    wide = np.log1p(wide)  # log1p transforms like in your original
    wide.index.name = "gene_symbol"
    log(f"  → wide {wide.shape} (prefix={prefix})")
    return wide


# ---------------------------
# Human (HPA) readers
# ---------------------------


def read_human_single_cell_types(
    tsv_path: Path, label_prefix: str = ""
) -> pd.DataFrame:
    """
    HPA Single Cell Types (human).
    Expect columns roughly: 'Gene name', 'Cell type' (or 'Cell type cluster'), 'nTPM'
    """
    df = _read_tsv_flex(tsv_path)
    gene_col = _pick_col(df, ["Gene name", "Gene", "gene"], ctx="HPA single_cell_types")
    label_col = _pick_col(
        df,
        ["Cell type", "Cell type cluster", "Cell type Cluster"],
        ctx="HPA single_cell_types",
    )
    value_col = _pick_col(
        df, ["nTPM", "TPM", "pTPM", "NX"], ctx="HPA single_cell_types"
    )
    return _pivot_log1p(
        df, gene_col, label_col, value_col, prefix="human|" + label_prefix
    )


def read_human_single_cell_type_tissue(
    tsv_path: Path, label_prefix: str = "tissue|"
) -> pd.DataFrame:
    """
    HPA Single Cell Type Tissue (human).
    """
    df = _read_tsv_flex(tsv_path)
    gene_col = _pick_col(
        df, ["Gene name", "Gene", "gene"], ctx="HPA single_cell_type_tissue"
    )
    label_col = _pick_col(
        df,
        ["Cell type tissue", "Tissue", "tissue", "Organ"],
        ctx="HPA single_cell_type_tissue",
    )
    value_col = _pick_col(
        df, ["nTPM", "TPM", "pTPM", "NX"], ctx="HPA single_cell_type_tissue"
    )
    return _pivot_log1p(
        df, gene_col, label_col, value_col, prefix="human|" + label_prefix
    )


def read_human_tissue_consensus(
    tsv_path: Path, label_prefix: str = "tissue_consensus|"
) -> pd.DataFrame:
    """
    HPA Tissue Consensus (human).
    Typical columns: 'Gene name', 'Tissue', 'nTPM' (exact names vary; handle flexibly).
    """
    df = _read_tsv_flex(tsv_path)
    gene_col = _pick_col(df, ["Gene name", "Gene", "gene"], ctx="HPA tissue_consensus")
    label_col = _pick_col(df, ["Tissue", "tissue", "Organ"], ctx="HPA tissue_consensus")
    value_col = _pick_col(df, ["nTPM", "TPM", "pTPM", "NX"], ctx="HPA tissue_consensus")
    return _pivot_log1p(
        df, gene_col, label_col, value_col, prefix="human|" + label_prefix
    )


# ---------------------------
# Pig (Protein/Pig RNA Atlas) readers
# ---------------------------


def read_pig_transcript_tissue(
    tsv_path: Path, label_prefix: str = "tissue|"
) -> pd.DataFrame:
    """
    Pig transcript tissue expression (e.g., Pig RNA Atlas / Protein Atlas).
    Expected columns (flexible): gene name, tissue label, expression value.
    """
    df = _read_tsv_flex(tsv_path)
    gene_col = _pick_col(
        df,
        ["Gene name", "Gene", "gene", "Gene symbol", "Gene Symbol"],
        ctx="pig transcript tissue",
    )
    label_col = _pick_col(
        df, ["Tissue", "tissue", "Organ", "Sample"], ctx="pig transcript tissue"
    )
    value_col = _pick_col(
        df, ["TPM", "nTPM", "pTPM", "NX"], ctx="pig transcript tissue"
    )
    return _pivot_log1p(
        df, gene_col, label_col, value_col, prefix="pig|" + label_prefix
    )


def read_pig_to_human_orthologs(tsv_path: Path) -> pd.DataFrame:
    """
    Returns a two-column DataFrame for mapping pig gene symbol -> human gene symbol.
    We try flexible column names and return columns: ['pig_gene','human_gene']
    """
    df = _read_tsv_flex(tsv_path)
    pig_col = _pick_col(
        df, ["Pig gene name", "Pig gene", "pig_gene", "Gene name"], ctx="orthologs"
    )
    hum_col = _pick_col(
        df, ["Human gene name", "Human gene", "human_gene"], ctx="orthologs"
    )
    map_df = df[[pig_col, hum_col]].dropna().copy()
    map_df.columns = ["pig_gene", "human_gene"]
    map_df["pig_gene"] = map_df["pig_gene"].astype(str)
    map_df["human_gene"] = map_df["human_gene"].astype(str)
    log(f"Ortholog map size: {map_df.shape[0]} pairs")
    return map_df


# ---------------------------
# Build
# ---------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--refdir",
        default="refs",
        help="Directory with the downloaded references (folders containing the TSVs).",
    )
    ap.add_argument(
        "--out",
        default="refs/pig_human_reference_wide.parquet",
        help="Output Parquet path for the combined reference matrix.",
    )
    ap.add_argument(
        "--map-pig-to-human",
        action="store_true",
        help="If set, map pig gene symbols to human symbols using orthologs before joining.",
    )
    args = ap.parse_args()

    refdir = Path(args.refdir)

    # Your described layout (folders with one .tsv inside)
    # 1) pig_to_human_orthologs.tsv/  (Pig → Human mapping)   [pig/proteinatlas]
    # 2) rna_single_cell_types.tsv/    (Human HPA SC types)    [human/proteinatlas]
    # 3) rna_single_cell_type_tissue.tsv/ (Human HPA SC tissue)[human/proteinatlas]
    # 4) rna_tissue_consesus.tsv/      (Human HPA consensus)   [human/proteinatlas]
    # 5) transcript_rna_pigtissue/     (Pig transcript tissue) [pig/proteinatlas]
    # 6) grouped_tissue_heirarchy.tsv  (Pig tissue hierarchy)  [pig/proteinatlas] (optional)

    # Resolve inner TSV paths (be lenient about typos in folder names)
    path_orth = (
        _find_single_tsv_in_dir(refdir / "pig_to_human_orthologs.tsv")
        if (refdir / "pig_to_human_orthologs.tsv").exists()
        else None
    )
    path_h_sc = (
        _find_single_tsv_in_dir(refdir / "rna_single_cell_types.tsv")
        if (refdir / "rna_single_cell_types.tsv").exists()
        else None
    )
    path_h_sct = (
        _find_single_tsv_in_dir(refdir / "rna_single_cell_type_tissue.tsv")
        if (refdir / "rna_single_cell_type_tissue.tsv").exists()
        else None
    )
    # handle 'consesus' typo
    path_h_cons = (
        _find_single_tsv_in_dir(refdir / "rna_tissue_consesus.tsv")
        if (refdir / "rna_tissue_consesus.tsv").exists()
        else None
    )
    # pig tissue transcripts folder
    path_p_tiss = (
        _find_single_tsv_in_dir(refdir / "transcript_rna_pigtissue")
        if (refdir / "transcript_rna_pigtissue").exists()
        else None
    )
    # grouped hierarchy might be a plain TSV at top-level
    path_hier = refdir / "grouped_tissue_heirarchy.tsv"
    if not path_hier.exists():
        path_hier = None

    # --- Read Human blocks ---
    human_blocks = []
    if path_h_sc is not None:
        human_blocks.append(read_human_single_cell_types(path_h_sc, label_prefix=""))
    else:
        log("WARN: missing human single_cell_types; skipping")
    if path_h_sct is not None:
        human_blocks.append(
            read_human_single_cell_type_tissue(path_h_sct, label_prefix="tissue|")
        )
    else:
        log("WARN: missing human single_cell_type_tissue; skipping")
    if path_h_cons is not None:
        human_blocks.append(
            read_human_tissue_consensus(path_h_cons, label_prefix="tissue_consensus|")
        )
    else:
        log("WARN: missing human tissue consensus; skipping")

    if not human_blocks:
        raise SystemExit("No human HPA TSVs found (expected folders in refs/).")

    human = human_blocks[0]
    for b in human_blocks[1:]:
        human = human.join(b, how="outer").fillna(0.0)
    log(f"Human combined: {human.shape}")

    # --- Read Pig blocks ---
    if path_p_tiss is None:
        raise SystemExit(
            "Missing pig transcript tissue TSV (folder 'transcript_rna_pigtissue')."
        )
    pig_tissue = read_pig_transcript_tissue(
        path_p_tiss, label_prefix="tissue|"
    )  # columns like pig|tissue|Kidney, etc.

    # Map pig → human gene symbols (optional but recommended)
    if args.map_pig_to_human and path_orth is not None:
        orth = read_pig_to_human_orthologs(path_orth)
        mapper = dict(zip(orth["pig_gene"].astype(str), orth["human_gene"].astype(str)))
        before = pig_tissue.index.size
        pig_tissue = pig_tissue.rename(index=mapper)
        pig_tissue.index.name = "gene_symbol"
        after = pig_tissue.index.size
        log(
            f"Mapped pig gene symbols to human (rows: {before} -> {after}). "
            f"Unmapped pig genes retain original names."
        )

    if path_hier is not None:
        # not used in the wide build, but you might want it in a separate output later
        _ = _read_tsv_flex(path_hier)
        log("Loaded grouped tissue hierarchy (not used directly in wide table).")

    # --- Join Human + Pig ---
    ref = human.join(pig_tissue, how="outer").fillna(0.0)
    ref = ref[~ref.index.duplicated(keep="first")]
    log(f"Joined reference shape: {ref.shape}")

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    ref.to_parquet(outp)
    log(f"WROTE {outp} shape={ref.shape}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"ERROR: {e}")
        sys.exit(1)
