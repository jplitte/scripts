#!/usr/bin/env python3
from __future__ import annotations

"""
st-analytics-specmix

Rich analytics for multi-category species-mix counts produced by
st-categories-from-h5ad (cell_category_counts.{parquet,csv}).  Extends the legacy
species_mix_analytics_plus flow with:

  * Preview schemas/head CSVs for counts and optional class summaries/probabilities
  * Optional gene-count backfill from an annotated h5ad (var['species'])
  * Detailed metrics CSV + Markdown summary + NaN report
  * Per-category UMI/gene stats, pairwise correlations, and human-fraction histograms
  * Class-distribution Markdown tables + entropy histogram when class summaries exist
"""

from pathlib import Path
from typing import Iterable, Sequence
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import scanpy as sc

    _HAS_SCANPY = True
except Exception:
    _HAS_SCANPY = False


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def _write_markdown_table(df: pd.DataFrame, path: Path) -> None:
    if df.empty:
        return
    lines = ["| " + " | ".join(df.columns.astype(str)) + " |"]
    lines.append("| " + " | ".join(["---"] * len(df.columns)) + " |")
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(x) if pd.notna(x) else "" for x in row.values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _preview_table(df: pd.DataFrame, outdir: Path, stem: str, source: str) -> None:
    schema_md = outdir / f"_preview_{stem}_schema.md"
    head_csv = outdir / f"_preview_{stem}_head.csv"
    outdir.mkdir(parents=True, exist_ok=True)
    with schema_md.open("w", encoding="utf-8") as f:
        f.write(f"**{stem} source:** `{source}`\n\n")
        f.write("**Columns & dtypes:**\n\n")
        for c in df.columns:
            f.write(f"- `{c}`: `{df[c].dtype}`\n")
        f.write(f"\n**Index name:** {df.index.name}\n")
        f.write(f"**Rows:** {len(df)}\n")
    df.head(50).to_csv(head_csv)


def _normalize_ids(idx: pd.Index) -> pd.Index:
    return idx.astype(str).str.strip().str.split(":").str[0]


def _read_counts(path: Path, outdir: Path) -> pd.DataFrame:
    p = Path(path)
    if p.is_dir():
        for name in ("cell_category_counts.parquet", "cell_category_counts.csv"):
            candidate = p / name
            if candidate.exists():
                p = candidate
                break
    if not p.exists():
        raise FileNotFoundError(f"[st-analytics-specmix] counts not found: {path}")
    if p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p)
    if "cell_id" in df.columns:
        df = df.set_index("cell_id")
    df.index = df.index.astype(str)
    _preview_table(df, outdir, "counts", str(p))
    return df


def _read_class_summary(path: Path, outdir: Path, normalize_ids: bool) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "cell_id" in df.columns:
        df = df.set_index("cell_id")
    else:
        df = df.set_index(df.columns[0])
        df.index.name = "cell_id"
    df.index = df.index.astype(str)
    if normalize_ids:
        df.index = _normalize_ids(df.index)
    _preview_table(df, outdir, "class_summary", str(path))
    return df


def _read_class_probs(path: Path, outdir: Path, normalize_ids: bool) -> pd.Index:
    df = pd.read_parquet(path)
    if "cell_id" in df.columns:
        df = df.set_index("cell_id")
    df.index = df.index.astype(str)
    if normalize_ids:
        df.index = _normalize_ids(df.index)
    _preview_table(df.head(50), outdir, "class_probs", str(path))
    return df.index


# ---------------------------------------------------------------------------
# Gene metrics from h5ad
# ---------------------------------------------------------------------------
def _load_h5ad(path: Path, backed: bool, subset_cells: int | None, debug: bool):
    if not _HAS_SCANPY:
        raise SystemExit("[st-analytics-specmix] scanpy is required for --h5ad gene metrics")
    mode = "r" if backed else None
    ad = sc.read_h5ad(str(path), backed=mode)
    if subset_cells and subset_cells > 0 and subset_cells < ad.n_obs:
        ad = ad[:subset_cells, :].copy()
    if backed:
        ad = ad.to_memory()
    if debug:
        print(f"[st-analytics-specmix][dbg] loaded h5ad {path} -> {ad.n_obs} cells, {ad.n_vars} genes")
    return ad


def _gene_counts_from_h5ad(
    adata,
    categories: Sequence[str],
    species_col: str,
    debug: bool,
) -> pd.DataFrame:
    if species_col not in adata.var:
        raise SystemExit(f"[st-analytics-specmix] var['{species_col}'] missing; cannot compute gene counts")
    import scipy.sparse as sp

    var_species = adata.var[species_col].astype(str)
    X = adata.X
    if sp.issparse(X):
        X = X.tocsr()
    data: dict[str, np.ndarray] = {}
    for cat in categories:
        mask = var_species == cat
        if not mask.any():
            continue
        Ms = X[:, mask]
        if sp.issparse(Ms):
            genes_detected = np.diff(Ms.tocsr().indptr)
        else:
            genes_detected = (Ms > 0).sum(axis=1)
        data[f"{cat}_genes"] = np.asarray(genes_detected).ravel()
    if not data:
        raise SystemExit("[st-analytics-specmix] No matching genes found in h5ad for the requested categories")
    df = pd.DataFrame(data, index=adata.obs_names.astype(str))
    if debug:
        print(f"[st-analytics-specmix][dbg] computed gene counts from h5ad -> shape={df.shape}")
    return df


# ---------------------------------------------------------------------------
# Metrics + diagnostics
# ---------------------------------------------------------------------------
def _detect_categories(df: pd.DataFrame) -> list[str]:
    cats = []
    for c in df.columns:
        if c.startswith("total_") and c.endswith("_umis"):
            cats.append(c[len("total_") : -len("_umis")])
    return sorted(set(cats))


def _metrics(
    df: pd.DataFrame,
    cats: Sequence[str],
    x_cat: str,
    y_cat: str,
) -> pd.DataFrame:
    out: dict[str, float] = {"n_cells": float(len(df))}
    for cat in cats:
        has_col = f"has_{cat}"
        total_col = f"total_{cat}_umis"
        genes_col = f"{cat}_genes"
        out[f"n_cells_has_{cat}"] = float(df.get(has_col, (df.get(total_col, 0) > 0)).sum())
        if total_col in df:
            out[f"mean_total_{cat}_umis"] = float(df[total_col].mean())
            out[f"median_total_{cat}_umis"] = float(df[total_col].median())
        if genes_col in df:
            out[f"mean_{cat}_genes"] = float(df[genes_col].mean())
            out[f"median_{cat}_genes"] = float(df[genes_col].median())
    if x_cat and y_cat:
        x = df.get(f"total_{x_cat}_umis", pd.Series(dtype=float)).to_numpy(dtype=float)
        y = df.get(f"total_{y_cat}_umis", pd.Series(dtype=float)).to_numpy(dtype=float)
        if x.size and y.size:
            if np.std(x) > 0 and np.std(y) > 0:
                out[f"pearson_total_{x_cat}_{y_cat}_umis"] = float(np.corrcoef(x, y)[0, 1])
            out[f"pct_zero_{x_cat}_umis"] = float(np.mean(x == 0))
            out[f"pct_zero_{y_cat}_umis"] = float(np.mean(y == 0))
        frac_col = f"fraction_{y_cat}"
        if frac_col in df:
            out[f"mean_fraction_{y_cat}"] = float(df[frac_col].mean())
            out[f"median_fraction_{y_cat}"] = float(df[frac_col].median())
    return pd.DataFrame([out])


def _nan_report(
    df: pd.DataFrame,
    cats: Sequence[str],
    x_cat: str,
    y_cat: str,
    out_path: Path,
    merged_from_h5ad: bool,
    sources: dict[str, str | None],
) -> None:
    with out_path.open("w", encoding="utf-8") as f:
        f.write("# Analytics NaN Report\n\n")
        for label, src in sources.items():
            if src:
                f.write(f"- {label}: `{src}`\n")
        f.write(f"- merged_from_h5ad: {merged_from_h5ad}\n\n")
        umi_cols = [f"total_{cat}_umis" for cat in cats if f"total_{cat}_umis" in df.columns]
        if umi_cols:
            f.write("## NaNs in UMI columns\n\n")
            f.write(df[umi_cols].isna().sum().to_frame("n_nans").to_markdown() + "\n\n")
        gene_cols = [f"{cat}_genes" for cat in cats if f"{cat}_genes" in df.columns]
        if gene_cols:
            f.write("## NaNs in gene columns\n\n")
            f.write(df[gene_cols].isna().sum().to_frame("n_nans").to_markdown() + "\n\n")
        cls_cols = [c for c in ("best_label", "best_species", "best_cell_type", "entropy") if c in df.columns]
        if cls_cols:
            f.write("## NaNs in class summary columns\n\n")
            f.write(df[cls_cols].isna().sum().to_frame("n_nans").to_markdown() + "\n\n")


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------
def _scatter(df, x_col: str, y_col: str, out: Path, log10: bool, title: str) -> None:
    x = df.get(x_col, pd.Series(0, index=df.index)).to_numpy(dtype=float)
    y = df.get(y_col, pd.Series(0, index=df.index)).to_numpy(dtype=float)
    if log10:
        x = np.log10(x + 1.0)
        y = np.log10(y + 1.0)
    plt.figure(figsize=(6, 6))
    plt.scatter(x, y, s=6, alpha=0.6)
    plt.xlabel(f"{x_col}{' (log10)' if log10 else ''}")
    plt.ylabel(f"{y_col}{' (log10)' if log10 else ''}")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close()


def _hexbin(df, x_col: str, y_col: str, out: Path, log10: bool, title: str) -> None:
    x = df.get(x_col, pd.Series(0, index=df.index)).to_numpy(dtype=float)
    y = df.get(y_col, pd.Series(0, index=df.index)).to_numpy(dtype=float)
    if log10:
        x = np.log10(x + 1.0)
        y = np.log10(y + 1.0)
    plt.figure(figsize=(6, 6))
    hb = plt.hexbin(x, y, gridsize=60, bins="log")
    plt.xlabel(f"{x_col}{' (log10)' if log10 else ''}")
    plt.ylabel(f"{y_col}{' (log10)' if log10 else ''}")
    plt.title(title)
    plt.colorbar(hb, label="log10(count)")
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close()


def _ratio_hist(df, x_col: str, y_col: str, out: Path) -> None:
    x = df.get(x_col, pd.Series(0, index=df.index)).to_numpy(dtype=float)
    y = df.get(y_col, pd.Series(0, index=df.index)).to_numpy(dtype=float)
    eps = 1e-9
    plt.figure(figsize=(8, 3))
    plt.hist(np.log10((y + eps) / (x + eps)), bins=60, alpha=0.8, label=f"log10({y_col}/{x_col})")
    plt.hist(np.log10((x + eps) / (y + eps)), bins=60, alpha=0.5, label=f"log10({x_col}/{y_col})")
    plt.xlabel("log10 ratio")
    plt.ylabel("cells")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close()


def _hist(series: pd.Series, title: str, xlabel: str, out: Path, bins: int = 100) -> None:
    values = series.astype(float).to_numpy()
    values = values[np.isfinite(values)]
    if not values.size:
        return
    plt.figure(figsize=(6, 4))
    plt.hist(values, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("cells")
    plt.tight_layout()
    plt.savefig(out, dpi=170)
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Analytics for species/category counts table")
    ap.add_argument("--counts", required=True, type=Path, help="Counts Parquet/CSV or directory containing cell_category_counts.*")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--x-cat", default=None, help="Category name for X axis (default: first detected)")
    ap.add_argument("--y-cat", default=None, help="Category name for Y axis (default: second detected)")
    ap.add_argument("--fraction-cat", default=None, help="Category to compute fraction histogram for (default: y-cat)")
    ap.add_argument("--class-summary", type=Path, help="Optional cell_class_summary.csv to join")
    ap.add_argument("--class-probs", type=Path, help="Optional cell_class_probs.parquet for schema preview")
    ap.add_argument("--h5ad", type=Path, help="Optional annotated h5ad to backfill gene counts")
    ap.add_argument("--species-col", default="species", help="Column in adata.var with category labels")
    ap.add_argument("--subset-cells-gene", type=int, default=None, help="Limit cells when computing gene metrics from h5ad")
    ap.add_argument("--backed", action="store_true", help="Use backed='r' when opening h5ad (then copy slice to memory)")
    ap.add_argument("--normalize-ids", action="store_true", help="Normalize cell IDs (split on ':' ) when joining extra tables")
    ap.add_argument("--plot-max-cells", type=int, default=100000, help="Downsample scatter/hexbin to N cells (0=all)")
    ap.add_argument("--log10", action="store_true", help="Use log10 axes for default scatter (still outputs linear variant)")
    ap.add_argument("--use-genes", action="store_true", help="Legacy flag (kept for compatibility; plots genes when available)")
    ap.add_argument("--all-plots", action="store_true", default=True, help="Generate full set of plots (scatter, hexbin, ratio, histograms)")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    outdir = args.out_dir or (args.counts if args.counts.is_dir() else args.counts.parent)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    counts_df = _read_counts(args.counts, outdir)
    cats = _detect_categories(counts_df)
    if not cats:
        raise SystemExit("[st-analytics-specmix] No total_*_umis columns detected in counts table")

    x_cat = args.x_cat or (cats[0] if cats else None)
    y_cat = args.y_cat or (cats[1] if len(cats) > 1 else None)
    if x_cat not in cats or (y_cat and y_cat not in cats):
        raise SystemExit(f"[st-analytics-specmix] Requested categories not found. Available: {cats}")
    frac_cat = args.fraction_cat or y_cat

    merged_from_h5ad = False
    if args.h5ad:
        adata = _load_h5ad(args.h5ad, args.backed, args.subset_cells_gene, args.debug)
        gene_df = _gene_counts_from_h5ad(adata, cats, args.species_col, args.debug)
        if args.normalize_ids:
            gene_df.index = _normalize_ids(gene_df.index)
            counts_df.index = _normalize_ids(counts_df.index)
        counts_df = counts_df.join(gene_df, how="left")
        merged_from_h5ad = True

    if args.class_summary and args.class_summary.exists():
        extra = _read_class_summary(args.class_summary, outdir, args.normalize_ids)
        counts_df = counts_df.join(extra, how="left")

    if args.class_probs and args.class_probs.exists():
        _read_class_probs(args.class_probs, outdir, args.normalize_ids)

    if args.plot_max_cells and args.plot_max_cells > 0 and len(counts_df) > args.plot_max_cells:
        plot_df = counts_df.sample(n=args.plot_max_cells, random_state=0)
    else:
        plot_df = counts_df

    # Derived columns: total UMIs per cell & fraction for specified cat
    total_umis = np.zeros(len(counts_df), dtype=float)
    for cat in cats:
        total_umis += counts_df.get(f"total_{cat}_umis", pd.Series(0, index=counts_df.index)).to_numpy(dtype=float)
    if frac_cat and f"total_{frac_cat}_umis" in counts_df.columns:
        denom = np.clip(total_umis, 1e-9, None)
        frac = counts_df[f"total_{frac_cat}_umis"].to_numpy(dtype=float) / denom
        counts_df[f"fraction_{frac_cat}"] = frac

    metrics_df = _metrics(counts_df, cats, x_cat, y_cat)
    metrics_csv = outdir / "analytics_metrics.csv"
    metrics_md = outdir / "analytics_metrics.md"
    metrics_df.to_csv(metrics_csv, index=False)
    _write_markdown_table(metrics_df, metrics_md)

    _nan_report(
        counts_df,
        cats,
        x_cat,
        y_cat,
        outdir / "analytics_nan_report.md",
        merged_from_h5ad,
        {
            "counts source": str(args.counts),
            "h5ad source": str(args.h5ad) if args.h5ad else None,
            "class summary": str(args.class_summary) if args.class_summary else None,
            "class probs": str(args.class_probs) if args.class_probs else None,
        },
    )

    # Plots
    if args.all_plots and y_cat:
        _scatter(
            plot_df,
            f"total_{x_cat}_umis",
            f"total_{y_cat}_umis",
            outdir / f"scatter_{y_cat}_vs_{x_cat}_umis_lin.png",
            False,
            f"{y_cat} vs {x_cat} UMIs per cell",
        )
        _scatter(
            plot_df,
            f"total_{x_cat}_umis",
            f"total_{y_cat}_umis",
            outdir / f"scatter_{y_cat}_vs_{x_cat}_umis_log.png",
            True,
            f"{y_cat} vs {x_cat} UMIs per cell (log10)",
        )
        if f"{x_cat}_genes" in plot_df.columns and f"{y_cat}_genes" in plot_df.columns:
            _scatter(
                plot_df,
                f"{x_cat}_genes",
                f"{y_cat}_genes",
                outdir / f"scatter_{y_cat}_vs_{x_cat}_genes_lin.png",
                False,
                f"{y_cat} vs {x_cat} genes per cell",
            )
            _scatter(
                plot_df,
                f"{x_cat}_genes",
                f"{y_cat}_genes",
                outdir / f"scatter_{y_cat}_vs_{x_cat}_genes_log.png",
                True,
                f"{y_cat} vs {x_cat} genes per cell (log10)",
            )
            _hexbin(
                plot_df,
                f"{x_cat}_genes",
                f"{y_cat}_genes",
                outdir / f"hexbin_{y_cat}_vs_{x_cat}_genes_lin.png",
                False,
                f"{y_cat} vs {x_cat} genes (hexbin)",
            )
            _hexbin(
                plot_df,
                f"{x_cat}_genes",
                f"{y_cat}_genes",
                outdir / f"hexbin_{y_cat}_vs_{x_cat}_genes_log.png",
                True,
                f"{y_cat} vs {x_cat} genes (hexbin, log10)",
            )
        _hexbin(
            plot_df,
            f"total_{x_cat}_umis",
            f"total_{y_cat}_umis",
            outdir / f"hexbin_{y_cat}_vs_{x_cat}_umis_lin.png",
            False,
            f"{y_cat} vs {x_cat} UMIs (hexbin)",
        )
        _hexbin(
            plot_df,
            f"total_{x_cat}_umis",
            f"total_{y_cat}_umis",
            outdir / f"hexbin_{y_cat}_vs_{x_cat}_umis_log.png",
            True,
            f"{y_cat} vs {x_cat} UMIs (hexbin, log10)",
        )
        _ratio_hist(plot_df, f"total_{x_cat}_umis", f"total_{y_cat}_umis", outdir / f"ratio_hist_{y_cat}_vs_{x_cat}_umis.png")

    if y_cat:
        _hist(
            counts_df[f"total_{y_cat}_umis"],
            f"{y_cat} UMIs per cell",
            f"total_{y_cat}_umis",
            outdir / f"{y_cat}_umis_hist.png",
        )
    if frac_cat and f"fraction_{frac_cat}" in counts_df:
        _hist(
            pd.Series(counts_df[f"fraction_{frac_cat}"], index=counts_df.index),
            f"Fraction {frac_cat} UMIs per cell",
            f"fraction_{frac_cat}",
            outdir / f"fraction_{frac_cat}_hist.png",
        )

    if "best_species" in counts_df.columns:
        bs = counts_df["best_species"].value_counts(dropna=False).rename_axis("best_species").to_frame("n")
        bs["frac"] = bs["n"] / max(1, len(counts_df))
        _write_markdown_table(bs.reset_index(), outdir / "class_distribution_best_species.md")
    if "best_cell_type" in counts_df.columns:
        bc = counts_df["best_cell_type"].value_counts(dropna=False).rename_axis("best_cell_type").to_frame("n")
        bc["frac"] = bc["n"] / max(1, len(counts_df))
        _write_markdown_table(bc.reset_index(), outdir / "class_distribution_best_cell_type.md")
    if "entropy" in counts_df.columns:
        _hist(counts_df["entropy"], "Class entropy histogram", "entropy", outdir / "class_entropy_hist.png")

    print(f"[st-analytics-specmix] OK: wrote analytics to {outdir}")


if __name__ == "__main__":
    main()
