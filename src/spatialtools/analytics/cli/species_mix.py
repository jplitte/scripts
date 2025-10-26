#!/usr/bin/env python3
from __future__ import annotations

"""
st-analytics-specmix

Compute simple analytics and plots from a per-cell counts table produced by
st-categories-from-h5ad (cell_category_counts.{parquet,csv}). Supports any number
of categories; for plotting a scatter, specify which two categories to use.
"""

import argparse
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read_counts(path: Path) -> pd.DataFrame:
    p = Path(path)
    if p.is_dir():
        for name in ("cell_category_counts.parquet", "cell_category_counts.csv"):
            if (p / name).exists():
                p = p / name
                break
    if p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p)
    if "cell_id" in df.columns:
        df = df.set_index("cell_id")
    df.index = df.index.astype(str)
    return df


def _detect_categories(df: pd.DataFrame) -> list[str]:
    cats = []
    for c in df.columns:
        if c.startswith("total_") and c.endswith("_umis"):
            name = c[len("total_") : -len("_umis")]
            cats.append(name)
    return sorted(set(cats))


def _metrics(df: pd.DataFrame, cats: list[str]) -> pd.DataFrame:
    out = {"n_cells": len(df)}
    for c in cats:
        out[f"n_cells_has_{c}"] = int(df.get(f"has_{c}", False).sum())
        out[f"mean_total_{c}_umis"] = float(df.get(f"total_{c}_umis", 0.0).mean())
        out[f"median_total_{c}_umis"] = float(df.get(f"total_{c}_umis", 0.0).median())
    if "has_multi" in df.columns:
        out["n_cells_has_multi"] = int(df["has_multi"].sum())
    return pd.DataFrame([out])


def _scatter(df: pd.DataFrame, x_cat: str, y_cat: str, outdir: Path, log10: bool, use_genes: bool) -> None:
    if use_genes:
        x = df.get(f"{x_cat}_genes", pd.Series(0, index=df.index)).to_numpy()
        y = df.get(f"{y_cat}_genes", pd.Series(0, index=df.index)).to_numpy()
    else:
        x = df.get(f"total_{x_cat}_umis", pd.Series(0, index=df.index)).to_numpy()
        y = df.get(f"total_{y_cat}_umis", pd.Series(0, index=df.index)).to_numpy()
    if log10:
        x = np.log10(x + 1.0)
        y = np.log10(y + 1.0)
    fig, ax = plt.subplots()
    ax.scatter(x, y, s=6, alpha=0.6)
    xlabel = (f"{x_cat} genes" if use_genes else f"total {x_cat} UMIs") + (" (log10)" if log10 else "")
    ylabel = (f"{y_cat} genes" if use_genes else f"total {y_cat} UMIs") + (" (log10)" if log10 else "")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title((f"{y_cat} vs {x_cat} genes per cell") if use_genes else (f"{y_cat} vs {x_cat} UMIs per cell"))
    suffix = "genes" if use_genes else "umis"
    out = outdir / f"scatter_{y_cat}_vs_{x_cat}_{suffix}.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _hexbin(df: pd.DataFrame, x_key: str, y_key: str, outdir: Path, log10: bool, suffix: str) -> None:
    x = df.get(x_key, pd.Series(0, index=df.index)).to_numpy()
    y = df.get(y_key, pd.Series(0, index=df.index)).to_numpy()
    if log10:
        x = np.log10(x + 1.0)
        y = np.log10(y + 1.0)
    fig, ax = plt.subplots()
    hb = ax.hexbin(x, y, gridsize=50, bins='log')
    ax.set_xlabel(x_key + (" (log10)" if log10 else ""))
    ax.set_ylabel(y_key + (" (log10)" if log10 else ""))
    ax.set_title(f"Hexbin: {y_key} vs {x_key}")
    plt.colorbar(hb, ax=ax, label='log10(count)')
    plt.tight_layout()
    out = outdir / f"hexbin_{y_key}_vs_{x_key}_{suffix}.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _ratio_hist(df: pd.DataFrame, x_cat: str, y_cat: str, outdir: Path) -> None:
    # log10 ratio human/pig and pig/human for symmetry
    x = df.get(f"total_{x_cat}_umis", pd.Series(0, index=df.index)).to_numpy()
    y = df.get(f"total_{y_cat}_umis", pd.Series(0, index=df.index)).to_numpy()
    eps = 1e-9
    r1 = np.log10((y + eps) / (x + eps))
    r2 = np.log10((x + eps) / (y + eps))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    axes[0].hist(r1, bins=60)
    axes[0].set_title(f"log10({y_cat}/{x_cat}) UMIs")
    axes[1].hist(r2, bins=60)
    axes[1].set_title(f"log10({x_cat}/{y_cat}) UMIs")
    for ax in axes:
        ax.set_ylabel('cells')
    plt.tight_layout()
    out = outdir / f"ratio_hist_{y_cat}_vs_{x_cat}_umis.png"
    fig.savefig(out, dpi=160, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Analytics for multi-category counts table")
    ap.add_argument("--counts", required=True, type=Path)
    ap.add_argument("--out-dir", required=False, type=Path)
    ap.add_argument("--x-cat", default=None)
    ap.add_argument("--y-cat", default=None)
    ap.add_argument("--log10", action="store_true")
    ap.add_argument("--use-genes", action="store_true", help="Plot detected gene counts instead of UMI totals")
    ap.add_argument("--all-plots", action="store_true", default=True, help="Generate full set of UMIs and genes plots in linear and log scales")
    args = ap.parse_args()

    df = _read_counts(args.counts)
    cats = _detect_categories(df)
    outdir = args.out_dir or (args.counts if args.counts.is_dir() else Path(args.counts).parent)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    m = _metrics(df, cats)
    m.to_csv(outdir / "analytics_metrics.csv", index=False)

    # Plots
    def _do_plots(xc: str, yc: str):
        # UMIs linear + log
        _scatter(df, xc, yc, outdir, False, False)
        _scatter(df, xc, yc, outdir, True, False)
        # Genes linear + log (if available)
        if f"{xc}_genes" in df.columns and f"{yc}_genes" in df.columns:
            _scatter(df, xc, yc, outdir, False, True)
            _scatter(df, xc, yc, outdir, True, True)
            _hexbin(df, f"{xc}_genes", f"{yc}_genes", outdir, False, "genes_lin")
            _hexbin(df, f"{xc}_genes", f"{yc}_genes", outdir, True, "genes_log")
        # Hexbin UMIs
        _hexbin(df, f"total_{xc}_umis", f"total_{yc}_umis", outdir, False, "umis_lin")
        _hexbin(df, f"total_{xc}_umis", f"total_{yc}_umis", outdir, True, "umis_log")
        # Ratio histograms (UMIs)
        _ratio_hist(df, xc, yc, outdir)

    if args.all_plots:
        if args.x_cat and args.y_cat and (args.x_cat in cats and args.y_cat in cats):
            _do_plots(args.x_cat, args.y_cat)
        elif len(cats) >= 2:
            _do_plots(cats[0], cats[1])
        else:
            print("[st-analytics-specmix] not enough categories to plot")
    else:
        # Only single scatter as per flags
        if args.x_cat and args.y_cat:
            if args.x_cat in cats and args.y_cat in cats:
                _scatter(df, args.x_cat, args.y_cat, outdir, args.log10, args.use_genes)
            else:
                print(f"[st-analytics-specmix] requested x/y cats not found: {args.x_cat}, {args.y_cat}")
        elif len(cats) >= 2:
            _scatter(df, cats[0], cats[1], outdir, args.log10, args.use_genes)

    print(f"[st-analytics-specmix] OK: wrote analytics to {outdir}")


if __name__ == "__main__":
    main()
