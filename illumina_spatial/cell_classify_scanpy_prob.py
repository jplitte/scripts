#!/usr/bin/env python3
"""
cell_classify_scanpy_prob.py

Pure-Scanpy probabilistic classifier for (species | cell_type) using either:
  A) marker gene sets (markers file), or
  B) a WIDE reference (rows=gene_symbol, cols="<species>|<cell_type>") converted to markers on the fly.

Outputs (default: ./out):
  - out/cell_class_probs.parquet      (wide: "<species>|<cell_type>" probabilities, rows sum to 1)
  - out/cell_class_summary.csv        (best_label, best_species, best_cell_type, entropy, species_prob_*)
  - Optional: if --out-h5ad is provided, embeds probs into obsm['class_probs'] & uns['class_probs_cols'].

Notes:
  - Uses scanpy.tl.score_genes to score each (species|cell_type) set; converts scores to probabilities via softmax.
  - Provide balanced marker lists per (species, cell_type) for best behavior.

Usage examples:
1) Using markers file:
python -u cell_classify_scanpy_prob.py \
  --in-h5ad out/with_species.h5ad \
  --reference /ref/pig_human_reference_wide.parquet \
  --top-n-from-ref 50 \
  --outdir out \
  --ctrl-size 50 \
  --out-h5ad out/with_species_and_class.h5ad

2) Using wide reference directly:
python -u cell_classify_scanpy_prob.py \
  --in-h5ad out/with_species.h5ad \
  --reference /ref/pig_human_reference_wide.parquet \
  --top-n-from-ref 50 \
  --outdir out \
  --ctrl-size 50 \
  --out-h5ad out/with_species_and_class.h5ad
"""

from __future__ import annotations
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc


# ---------------------------
# I/O helpers
# ---------------------------
def _read_h5ad(path: str | Path) -> ad.AnnData:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"[scanpy-classify] .h5ad not found: {p}")
    try:
        return ad.read_h5ad(p)
    except Exception as e:
        raise SystemExit(f"[scanpy-classify] Failed to read .h5ad: {e}")


def _read_parquet(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"[scanpy-classify] Parquet not found: {p}")
    try:
        return pd.read_parquet(p)
    except ImportError as ie:
        raise SystemExit(
            "[scanpy-classify] Reading Parquet requires pyarrow or fastparquet. Install pyarrow.\n"
            f"Original: {ie}"
        )
    except Exception as e:
        raise SystemExit(f"[scanpy-classify] Failed to read Parquet at {p}: {e}")


def _build_adata_from_wide(
    counts: pd.DataFrame, obs: pd.DataFrame, var: pd.DataFrame
) -> ad.AnnData:
    counts = counts.copy()
    counts.index = counts.index.astype(str)
    counts.columns = counts.columns.astype(str)

    if "cell_id" in obs.columns:
        obs = obs.set_index(obs["cell_id"].astype(str)).drop(columns=["cell_id"])
    obs = obs.reindex(counts.index)

    if "gene_symbol" in var.columns:
        var = var.set_index(var["gene_symbol"].astype(str), drop=False)
    else:
        var.index = var.index.astype(str)
        var["gene_symbol"] = var.index.astype(str)
    var = var.reindex(counts.columns)

    X = counts.values.astype(np.float32, copy=False)
    return ad.AnnData(X=X, obs=obs, var=var)


def _build_adata_from_long(
    long_df: pd.DataFrame, obs: pd.DataFrame, var: pd.DataFrame
) -> ad.AnnData:
    required = {"cell_id", "gene_symbol", "value"}
    missing = [c for c in required if c not in long_df.columns]
    if missing:
        raise SystemExit(
            f"[scanpy-classify] --from-parquet-long missing columns: {', '.join(missing)}"
        )

    cell_index = pd.Index(long_df["cell_id"].astype(str).unique(), name="cell_id")
    gene_index = pd.Index(
        long_df["gene_symbol"].astype(str).unique(), name="gene_symbol"
    )
    cell_to_i = pd.Series(np.arange(cell_index.size), index=cell_index).to_dict()
    gene_to_j = pd.Series(np.arange(gene_index.size), index=gene_index).to_dict()
    rows = long_df["cell_id"].astype(str).map(cell_to_i).values
    cols = long_df["gene_symbol"].astype(str).map(gene_to_j).values
    data = long_df["value"].astype(float).values

    try:
        import scipy.sparse as sp

        X = sp.csr_matrix(
            (data, (rows, cols)),
            shape=(cell_index.size, gene_index.size),
            dtype=np.float32,
        )
    except Exception:
        X = np.zeros((cell_index.size, gene_index.size), dtype=np.float32)
        X[rows, cols] = data.astype(np.float32)

    if "cell_id" in obs.columns:
        obs = obs.set_index(obs["cell_id"].astype(str)).drop(columns=["cell_id"])
    obs = obs.reindex(cell_index)

    if "gene_symbol" in var.columns:
        var = var.set_index(var["gene_symbol"].astype(str), drop=False)
    else:
        var.index = gene_index
        var["gene_symbol"] = gene_index.astype(str)
    var = var.reindex(gene_index)

    return ad.AnnData(X=X, obs=obs, var=var)


# ---------------------------
# Markers / reference loaders
# ---------------------------
def _load_markers(markers_path: str | Path) -> pd.DataFrame:
    p = Path(markers_path)
    if not p.exists():
        raise SystemExit(f"[scanpy-classify] Markers file not found: {p}")

    try:
        if p.suffix.lower() == ".parquet":
            df = pd.read_parquet(p)
        elif p.suffix.lower() == ".csv":
            df = pd.read_csv(p)
        elif p.suffix.lower() in {".tsv", ".txt"}:
            df = pd.read_csv(p, sep="\t")
        else:
            raise SystemExit(
                f"[scanpy-classify] Unsupported markers extension '{p.suffix}'. "
                "Use .parquet, .csv, or .tsv"
            )
    except Exception as e:
        raise SystemExit(f"[scanpy-classify] Failed to read markers at {p}: {e}")

    required = {"gene_symbol", "cell_type_norm", "species"}
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(
            "[scanpy-classify] Markers file missing required columns: "
            + ", ".join(missing)
        )

    if "weight" not in df.columns:
        df["weight"] = 1.0

    # normalize types
    df["gene_symbol"] = df["gene_symbol"].astype(str)
    df["cell_type_norm"] = df["cell_type_norm"].astype(str)
    df["species"] = df["species"].astype(str)
    df["weight"] = df["weight"].astype(float)
    return df


def _load_reference_as_markers(reference_path: str | Path, top_n: int) -> pd.DataFrame:
    """
    Convert a WIDE reference (rows=gene_symbol, cols='<species>|<cell_type>') into a markers table
    by taking the top-N genes per column.
    Returns columns: gene_symbol, cell_type_norm, species, weight
    """
    p = Path(reference_path)
    if not p.exists():
        raise SystemExit(f"[scanpy-classify] Reference file not found: {p}")

    if p.suffix.lower() == ".parquet":
        ref = pd.read_parquet(p)
    else:
        ref = pd.read_csv(p)
        if "gene_symbol" in ref.columns:
            ref = ref.set_index("gene_symbol")

    ref.index = ref.index.astype(str)

    rows = []
    for col in ref.columns:
        col_s = str(col)
        if "|" in col_s:
            sp, ct = col_s.split("|", 1)
        else:
            sp, ct = "human", col_s  # default to human if not tagged
        v = ref[col].astype(float).sort_values(ascending=False).head(top_n)
        for g, w in v.items():
            rows.append((g, ct, sp, float(w)))

    mk = pd.DataFrame(
        rows, columns=["gene_symbol", "cell_type_norm", "species", "weight"]
    )
    # deduplicate within triplets by max weight
    mk = mk.groupby(["gene_symbol", "cell_type_norm", "species"], as_index=False)[
        "weight"
    ].max()
    return mk


# ---------------------------
# Scoring + softmax
# ---------------------------
def _resolve_symbol_vector(adata: ad.AnnData) -> np.ndarray:
    if "gene_symbol" in adata.var.columns:
        return adata.var["gene_symbol"].astype(str).values
    return adata.var_names.astype(str).values


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64, copy=False)
    if x.size:
        x = x - np.max(x)
        ex = np.exp(x, dtype=np.float64)
        s = ex.sum()
        return (
            (ex / s).astype(np.float32) if s > 0 else np.zeros_like(x, dtype=np.float32)
        )
    return np.zeros_like(x, dtype=np.float32)


def _score_all_sets_with_scanpy(
    adata: ad.AnnData,
    marker_sets: Dict[str, List[str]],
    ctrl_size: Optional[int],
) -> pd.DataFrame:
    """
    For each gene set key in marker_sets, run scanpy.tl.score_genes and collect resulting scores.
    Returns a DataFrame [n_obs x n_sets] of raw scores.
    """
    symbols = _resolve_symbol_vector(adata)
    sym_index = pd.Index(symbols)
    scores = {}

    for key, genes in marker_sets.items():
        genes_present = sym_index.intersection(
            pd.Index([str(g) for g in genes])
        ).tolist()
        if len(genes_present) == 0:
            scores[key] = np.zeros((adata.n_obs,), dtype=np.float32)
            continue
        col = f"sc_score__{key}"
        sc.tl.score_genes(
            adata,
            gene_list=genes_present,
            score_name=col,
            ctrl_size=ctrl_size,
            use_raw=False,
        )
        scores[key] = adata.obs[col].to_numpy(dtype=np.float32, copy=True)
        # clean obs
        try:
            del adata.obs[col]
        except Exception:
            pass

    return pd.DataFrame(scores, index=adata.obs_names.astype(str))


def compute_probabilistic_labels_scanpy(
    adata: ad.AnnData,
    markers_df: pd.DataFrame,
    species: Optional[List[str]] = None,
    ctrl_size: Optional[int] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      probs_wide: DataFrame (index=cell_id, columns='<species>|<cell_type_norm>', values in [0,1], rows sum to 1)
      summary:    DataFrame (index=cell_id) with best_label, best_species, best_cell_type, entropy, species_totals...
    """
    df = markers_df.copy()
    if species:
        allowed = set(map(str, species))
        df = df[df["species"].isin(allowed)].copy()
        if df.empty:
            raise SystemExit(
                "[scanpy-classify] None of the requested --species are present in markers/reference."
            )

    # Build gene sets dict keyed by "<species>|<cell_type>"
    marker_sets: Dict[str, List[str]] = {}
    for (sp, ct), sub in df.groupby(["species", "cell_type_norm"], sort=True):
        key = f"{sp}|{ct}"
        marker_sets[key] = sub["gene_symbol"].astype(str).tolist()

    # Score each set via scanpy
    score_df = _score_all_sets_with_scanpy(
        adata, marker_sets, ctrl_size=ctrl_size
    )  # [cells x sets]

    # Convert to probabilities row-wise
    probs = np.zeros_like(score_df.values, dtype=np.float32)
    for i, row in enumerate(score_df.values):
        probs[i, :] = _softmax(row)
    probs_wide = pd.DataFrame(probs, index=score_df.index, columns=score_df.columns)

    # Summary
    best_idx = (
        np.argmax(probs, axis=1) if probs.size else np.zeros((adata.n_obs,), dtype=int)
    )
    best_cols = probs_wide.columns.to_numpy()[best_idx]
    best_species = pd.Series(best_cols).str.split("|", n=1, expand=True)[0].values
    best_cell_type = pd.Series(best_cols).str.split("|", n=1, expand=True)[1].values

    # Species totals
    species_used = sorted(df["species"].unique().tolist())
    species_totals = {
        sp: probs_wide[[c for c in probs_wide.columns if c.startswith(sp + "|")]]
        .sum(axis=1)
        .astype(np.float32)
        for sp in species_used
    }

    with np.errstate(divide="ignore", invalid="ignore"):
        p = probs.copy()
        p[p <= 0] = 1e-12
        entropy = -(p * np.log(p)).sum(axis=1).astype(np.float32)

    summary = pd.DataFrame(index=probs_wide.index)
    summary["best_label"] = best_cols
    summary["best_species"] = best_species
    summary["best_cell_type"] = best_cell_type
    summary["entropy"] = entropy
    for sp, ser in species_totals.items():
        summary[f"species_prob_{sp}"] = ser.values.astype(np.float32)

    return probs_wide, summary


# ---------------------------
# CLI
# ---------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Pure-Scanpy probabilistic (species|cell_type) classification using markers or a wide reference."
    )

    io = ap.add_argument_group("I/O")
    io.add_argument("--in-h5ad", type=str, help="Input .h5ad (preferred)")
    io.add_argument(
        "--out-h5ad", type=str, help="Optional: write class probs into this .h5ad"
    )
    io.add_argument("--markers", type=str, help="Markers file (.parquet|.csv|.tsv)")
    io.add_argument(
        "--reference",
        type=str,
        help="Wide reference (Parquet/CSV) rows=gene_symbol, cols='<species>|<cell_type>'",
    )
    io.add_argument(
        "--top-n-from-ref",
        type=int,
        default=50,
        help="Top-N genes per reference column when using --reference",
    )
    io.add_argument(
        "--outdir", type=str, default="out", help="Dir to write outputs (parquet/csv)"
    )

    pmx = ap.add_mutually_exclusive_group()
    pmx.add_argument(
        "--from-parquet-wide",
        type=str,
        help="Counts wide Parquet (index=cells, columns=genes)",
    )
    pmx.add_argument(
        "--from-parquet-long",
        type=str,
        help="Counts long Parquet [cell_id, gene_symbol, value]",
    )
    ap.add_argument("--obs", type=str, help="Obs Parquet (required for Parquet modes)")
    ap.add_argument("--var", type=str, help="Var Parquet (required for Parquet modes)")

    ap.add_argument(
        "--species",
        nargs="*",
        help="Subset of species to consider (default: all in markers/reference)",
    )
    ap.add_argument(
        "--ctrl-size",
        type=int,
        default=None,
        help="scanpy.tl.score_genes ctrl_size (default None)",
    )

    args = ap.parse_args()

    # Ensure we have some source of gene sets
    if not args.markers and not args.reference:
        raise SystemExit("[scanpy-classify] Provide either --markers OR --reference.")

    # Build/read AnnData
    parquet_mode = (
        args.from_parquet_wide is not None or args.from_parquet_long is not None
    )
    if (args.in_h5ad is None) == (not parquet_mode):
        pass
    else:
        raise SystemExit(
            "[scanpy-classify] Provide either --in-h5ad OR one of --from-parquet-wide/--from-parquet-long."
        )

    if args.in_h5ad:
        adata = _read_h5ad(args.in_h5ad)
    else:
        obs = _read_parquet(args.obs) if args.obs else None
        var = _read_parquet(args.var) if args.var else None
        if obs is None or var is None:
            raise SystemExit(
                "[scanpy-classify] --obs and --var are required for Parquet modes."
            )
        if args.from_parquet_wide:
            counts = _read_parquet(args.from_parquet_wide)
            adata = _build_adata_from_wide(counts, obs, var)
        else:
            long_df = _read_parquet(args.from_parquet_long)
            adata = _build_adata_from_long(long_df, obs, var)

    # Prepare markers (either directly or from wide reference)
    if args.reference:
        markers_df = _load_reference_as_markers(args.reference, args.top_n_from_ref)
    else:
        markers_df = _load_markers(args.markers)

    probs_wide, summary = compute_probabilistic_labels_scanpy(
        adata,
        markers_df=markers_df,
        species=args.species,
        ctrl_size=args.ctrl_size,
    )

    # Write outputs
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    probs_path = outdir / "cell_class_probs.parquet"
    summary_path = outdir / "cell_class_summary.csv"
    probs_wide.to_parquet(probs_path)
    summary.to_csv(summary_path)

    # Optional: embed into AnnData + write
    if args.out_h5ad:
        adata.obsm["class_probs"] = probs_wide.values.astype(np.float32, copy=False)
        adata.uns["class_probs_cols"] = list(probs_wide.columns.astype(str))
        adata.obs["best_label"] = summary["best_label"].astype(str)
        adata.obs["best_species"] = summary["best_species"].astype(str)
        adata.obs["best_cell_type"] = summary["best_cell_type"].astype(str)
        out_h5ad = Path(args.out_h5ad)
        out_h5ad.parent.mkdir(parents=True, exist_ok=True)
        adata.write_h5ad(out_h5ad)

    print(f"[scanpy-classify] Wrote: {probs_path}")
    print(f"[scanpy-classify] Wrote: {summary_path}")
    if args.out_h5ad:
        print(f"[scanpy-classify] Wrote: {args.out_h5ad}")


if __name__ == "__main__":
    main()
