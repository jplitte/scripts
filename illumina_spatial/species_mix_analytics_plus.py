#!/usr/bin/env python3
"""
species_mix_analytics_plus.py

Efficient analytics & plots for human/pig species-mix QC **with optional probabilistic
species+cell-type integration**.

New features vs. original:
  - --class-probs  : path to cell_class_probs.parquet (from cell_classify_probabilistic.py)
  - --class-summary: path to cell_class_summary.csv  (same)
  - Joins summary columns (best_label, best_species, best_cell_type, entropy, species_prob_*)
    into core analytics, writes class distribution tables, and an entropy histogram.
  - Writes joined preview files for quick inspection.

Inputs still supported:
  - Prefer:  out/cell_species_counts.parquet
  - Fallback: out/cell_species_counts.csv
  - Optional: --h5ad only if we need gene-level counts and they are not already in counts file.

Outputs (default to ./out) — superset of original:
  - out/analytics_metrics.csv
  - out/analytics_metrics.md
  - out/analytics_nan_report.md
  - out/human_vs_pig_umis_scatter.png
  - (if gene counts available) out/human_pig_genes_hexbin.png
  - (if gene counts available) out/species_score_hist.png
  - out/_preview_counts_head.csv
  - out/_preview_counts_schema.md
  - ---- NEW class-aware outputs ----
  - out/_preview_class_summary_head.csv
  - out/_preview_class_probs_schema.md
  - out/class_distribution_best_species.md
  - out/class_distribution_best_cell_type.md
  - out/class_entropy_hist.png

Example:
  python species_mix_analytics_plus.py \
    --outdir out \
    --counts out/cell_species_counts.parquet \
    --class-summary out/cell_class_summary.csv \
    --class-probs out/cell_class_probs.parquet \
    --h5ad out/with_species.h5ad \
    --log10 --plot-max-cells 50000 --backed --subset-cells-gene 10000 --debug
"""

from __future__ import annotations
import argparse
import os
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import anndata as ad
import scanpy as sc
from scipy.sparse import csr_matrix


def debug_print(enabled: bool, msg: str):
    if enabled:
        print(msg)


def write_markdown_table(df: pd.DataFrame, path: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(df.columns.astype(str)) + " |\n")
        f.write("| " + " | ".join(["---"] * len(df.columns)) + " |\n")
        for _, row in df.iterrows():
            f.write(
                "| "
                + " | ".join(str(x) if x is not None else "" for x in row.values)
                + " |\n"
            )


def read_counts(path: str, debug: bool = False, outdir: str = "out") -> pd.DataFrame:
    orig_path = path
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    elif path.endswith(".csv"):
        df = pd.read_csv(path)
    else:
        if os.path.exists(os.path.join(path, "cell_species_counts.parquet")):
            path = os.path.join(path, "cell_species_counts.parquet")
            df = pd.read_parquet(path)
        elif os.path.exists(os.path.join(path, "cell_species_counts.csv")):
            path = os.path.join(path, "cell_species_counts.csv")
            df = pd.read_csv(path)
        else:
            raise FileNotFoundError(
                f"Could not resolve counts file from: {orig_path} "
                "(expected a .parquet or .csv file, or a directory containing one)."
            )

    if "cell_id" in df.columns:
        df = df.set_index("cell_id")

    df.index = df.index.astype(str)

    schema_md = os.path.join(outdir, "_preview_counts_schema.md")
    head_csv = os.path.join(outdir, "_preview_counts_head.csv")
    os.makedirs(outdir, exist_ok=True)
    with open(schema_md, "w", encoding="utf-8") as f:
        f.write(f"**Counts path:** `{path}`\n\n")
        f.write("**Columns & dtypes**:\n\n")
        for c in df.columns:
            f.write(f"- `{c}`: `{df[c].dtype}`\n")
        f.write("\n**Index name:** " + str(df.index.name) + "\n")
        f.write(f"\n**Rows:** {len(df)}\n")
    df.head(50).to_csv(head_csv)

    debug_print(debug, f"[DEBUG] Loaded counts from: {path}")
    debug_print(debug, f"[DEBUG] Counts shape: {df.shape}")
    debug_print(debug, f"[DEBUG] Preview schema written: {schema_md}")
    debug_print(debug, f"[DEBUG] Preview head written:   {head_csv}")

    return df


def read_class_summary(path: str, outdir: str, debug: bool = False) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "cell_id" in df.columns:
        df = df.set_index("cell_id")
    else:
        first = df.columns[0]
        if first.lower().startswith("unnamed"):
            df = df.set_index(first)
            df.index.name = "cell_id"
    df.index = df.index.astype(str)
    head_csv = os.path.join(outdir, "_preview_class_summary_head.csv")
    df.head(50).to_csv(head_csv)
    debug_print(debug, f"[DEBUG] Loaded class summary from: {path} (shape={df.shape})")
    return df


def read_class_probs(path: str, outdir: str, debug: bool = False) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "cell_id" in df.columns:
        df = df.set_index("cell_id")
    df.index = df.index.astype(str)
    schema_md = os.path.join(outdir, "_preview_class_probs_schema.md")
    with open(schema_md, "w", encoding="utf-8") as f:
        f.write(f"**Class probs path:** `{path}`\n\n")
        f.write("**Columns & dtypes**:\n\n")
        for c in df.columns:
            f.write(f"- `{c}`: `{df[c].dtype}`\n")
        f.write("\n**Index name:** " + str(df.index.name) + "\n")
        f.write(f"\n**Rows:** {len(df)}\n")
    debug_print(debug, f"[DEBUG] Loaded class probs from: {path} (shape={df.shape})")
    return df


def load_h5ad(
    h5ad_path: str,
    backed: bool = False,
    subset_cells: int | None = None,
    debug: bool = False,
) -> ad.AnnData:
    if backed and subset_cells:
        b = sc.read_h5ad(h5ad_path, backed="r")
        n = min(subset_cells, b.n_obs)
        adata = b[:n, :].to_memory()
        debug_print(
            debug,
            f"[DEBUG] h5ad backed slice -> memory: {h5ad_path} (n_obs={adata.n_obs}, n_vars={adata.n_vars})",
        )
        return adata
    adata = sc.read_h5ad(h5ad_path, backed=None)
    if subset_cells and subset_cells > 0 and subset_cells < adata.n_obs:
        adata = adata[:subset_cells, :].copy()
    debug_print(
        debug,
        f"[DEBUG] h5ad loaded into memory: {h5ad_path} (n_obs={adata.n_obs}, n_vars={adata.n_vars})",
    )
    return adata


from scipy.sparse import csr_matrix


def _to_csr(X):
    if isinstance(X, csr_matrix):
        return X
    try:
        return X.tocsr()
    except Exception:
        return csr_matrix(X)


def _norm_ids(idx: pd.Index) -> pd.Index:
    return idx.astype(str).str.strip().str.split(":").str[0]


def compute_species_gene_counts_from_h5ad(
    adata: ad.AnnData, debug: bool = False
) -> pd.DataFrame:
    if "species" not in adata.var.columns:
        raise ValueError("Expected var['species'] in the annotated .h5ad.")
    species = adata.var["species"].astype("string")
    human_mask = (species == "human").to_numpy(dtype=bool)
    pig_mask = (species == "pig").to_numpy(dtype=bool)
    X = _to_csr(adata.X)
    total_genes = np.asarray((X > 0).sum(axis=1)).ravel()
    human_genes = np.asarray((X[:, human_mask] > 0).sum(axis=1)).ravel()
    pig_genes = np.asarray((X[:, pig_mask] > 0).sum(axis=1)).ravel()
    gdf = pd.DataFrame(
        {
            "cell_id": adata.obs_names.astype(str),
            "human_genes": human_genes,
            "pig_genes": pig_genes,
            "total_genes": total_genes,
        }
    ).set_index("cell_id")
    debug_print(debug, f"[DEBUG] Computed gene counts from h5ad: shape={gdf.shape}")
    return gdf


def compute_metrics(df: pd.DataFrame, has_gene_cols: bool) -> pd.DataFrame:
    has_human = df.get("has_human", (df.get("total_human_umis", 0) > 0)).astype(bool)
    has_pig = df.get("has_pig", (df.get("total_pig_umis", 0) > 0)).astype(bool)
    has_both = df.get("has_both", (has_human & has_pig)).astype(bool)
    human_only = has_human & ~has_pig
    pig_only = has_pig & ~has_human
    dual = has_both
    none = ~has_human & ~has_pig
    out = {}
    out["n_cells_total"] = int(len(df))
    out["n_cells_human_only"] = int(human_only.sum())
    out["n_cells_pig_only"] = int(pig_only.sum())
    out["n_cells_dual"] = int(dual.sum())
    out["n_cells_none"] = int(none.sum())
    out["frac_dual"] = float(out["n_cells_dual"] / max(1, out["n_cells_total"]))
    for lab, mask in [
        ("all", slice(None)),
        ("human_only", human_only),
        ("pig_only", pig_only),
        ("dual", dual),
    ]:
        sub = df.loc[mask] if isinstance(mask, pd.Series) else df
        if len(sub) == 0:
            out[f"{lab}_mean_total_human_umis"] = np.nan
            out[f"{lab}_median_total_human_umis"] = np.nan
            out[f"{lab}_mean_total_pig_umis"] = np.nan
            out[f"{lab}_median_total_pig_umis"] = np.nan
        else:
            out[f"{lab}_mean_total_human_umis"] = float(sub["total_human_umis"].mean())
            out[f"{lab}_median_total_human_umis"] = float(
                sub["total_human_umis"].median()
            )
            out[f"{lab}_mean_total_pig_umis"] = float(sub["total_pig_umis"].mean())
            out[f"{lab}_median_total_pig_umis"] = float(sub["total_pig_umis"].median())
    x = df["total_human_umis"].to_numpy()
    y = df["total_pig_umis"].to_numpy()
    out["pearson_human_pig_umis"] = (
        float(np.corrcoef(x, y)[0, 1])
        if len(df) > 1 and np.std(x) > 0 and np.std(y) > 0
        else np.nan
    )
    out["pct_zero_human_umis"] = float(np.mean(x == 0.0))
    out["pct_zero_pig_umis"] = float(np.mean(y == 0.0))
    if has_gene_cols:
        for lab, mask in [
            ("all", slice(None)),
            ("human_only", human_only),
            ("pig_only", pig_only),
            ("dual", dual),
        ]:
            sub = df.loc[mask] if isinstance(mask, pd.Series) else df
            if len(sub) == 0:
                out[f"{lab}_mean_human_genes"] = np.nan
                out[f"{lab}_median_human_genes"] = np.nan
                out[f"{lab}_mean_pig_genes"] = np.nan
                out[f"{lab}_median_pig_genes"] = np.nan
                out[f"{lab}_mean_total_genes"] = np.nan
                out[f"{lab}_median_total_genes"] = np.nan
            else:
                out[f"{lab}_mean_human_genes"] = float(sub["human_genes"].mean())
                out[f"{lab}_median_human_genes"] = float(sub["human_genes"].median())
                out[f"{lab}_mean_pig_genes"] = float(sub["pig_genes"].mean())
                out[f"{lab}_median_pig_genes"] = float(sub["pig_genes"].median())
                out[f"{lab}_mean_total_genes"] = float(sub["total_genes"].mean())
                out[f"{lab}_median_total_genes"] = float(sub["total_genes"].median())
    if "best_species" in df.columns:
        for sp in sorted(df["best_species"].dropna().unique().tolist()):
            out[f"n_best_species_{sp}"] = int((df["best_species"] == sp).sum())
        for c in df.columns:
            if c.startswith("species_prob_"):
                out[f"mean_{c}"] = float(df[c].mean())
    return pd.DataFrame([out])


def scatter_human_vs_pig_umis(
    df: pd.DataFrame, out_png: str, log10: bool, max_points: int | None
):
    x = df["total_human_umis"].to_numpy()
    y = df["total_pig_umis"].to_numpy()
    if max_points and len(x) > max_points:
        idx = np.random.RandomState(0).choice(len(x), size=max_points, replace=False)
        x, y = x[idx], y[idx]
    if log10:
        x, y = np.log10(x + 1.0), np.log10(y + 1.0)
        xlabel, ylabel = "log10(Human UMIs + 1)", "log10(Pig UMIs + 1)"
    else:
        xlabel, ylabel = "Human UMIs per cell", "Pig UMIs per cell"
    plt.figure(figsize=(6, 6))
    plt.scatter(x, y, s=2, alpha=0.5)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title("Human vs Pig UMIs per cell")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def hexbin_human_pig_genes(
    df: pd.DataFrame,
    out_png: str,
    log10: bool = False,
    gridsize: int = 75,
    max_points: int | None = None,
    debug: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
):
    x = df["human_genes"].to_numpy()
    y = df["pig_genes"].to_numpy()
    if max_points and len(x) > max_points:
        idx = np.random.RandomState(0).choice(len(x), size=max_points, replace=False)
        x, y = x[idx], y[idx]
    finite_mask = np.isfinite(x) & np.isfinite(y)
    x = x[finite_mask]
    y = y[finite_mask]
    if x.size == 0:
        print("[WARN hexbin] No finite points available for hexbin; skipping plot.")
        return
    if log10:
        x = np.log10(x + 1.0)
        y = np.log10(y + 1.0)
        xlabel = "log10(Human detected genes + 1)"
        ylabel = "log10(Pig detected genes + 1)"
    else:
        xlabel = "Human detected genes per cell"
        ylabel = "Pig detected genes per cell"
    x_min, x_max = np.nanmin(x), np.nanmax(x)
    y_min, y_max = np.nanmin(y), np.nanmax(y)
    if x_min == x_max:
        x_max = x_min + 1e-9
    if y_min == y_max:
        y_max = y_min + 1e-9
    plt.figure(figsize=(6, 6))
    hb = plt.hexbin(x, y, gridsize=gridsize, bins="log", vmin=vmin, vmax=vmax)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title("Human vs Pig detected genes (hexbin)")
    try:
        cb = plt.colorbar(hb)
        cb.set_label("log10(count)")
    except Exception:
        pass
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def species_score_hist(
    df: pd.DataFrame, out_png: str, bins: int, log10: bool, max_points: int | None
):
    xh = df["human_genes"].to_numpy()
    xp = df["pig_genes"].to_numpy()
    if max_points and len(xh) > max_points:
        idx = np.random.RandomState(0).choice(len(xh), size=max_points, replace=False)
        xh, xp = xh[idx], xp[idx]
    if log10:
        h = np.log10(xh + 1.0)
        p = np.log10(xp + 1.0)
        label = "Species score (human − pig) [log10 genes]"
    else:
        h = xh.astype(float)
        p = xp.astype(float)
        label = "Species score (human − pig) [genes]"
    score = h - p
    plt.figure(figsize=(7, 4))
    plt.hist(score, bins=bins)
    plt.xlabel(label)
    plt.ylabel("Cell count")
    plt.title("Species score histogram")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def class_entropy_hist(df: pd.DataFrame, out_png: str, bins: int = 50):
    if "entropy" not in df.columns:
        return
    v = df["entropy"].astype(float).to_numpy()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return
    plt.figure(figsize=(7, 4))
    plt.hist(v, bins=bins)
    plt.xlabel("Class probability entropy")
    plt.ylabel("Cell count")
    plt.title("Uncertainty over (species|cell_type) probabilities")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser(
        description="Species-mix analytics & plots (with class probs integration)"
    )
    ap.add_argument("--outdir", default="out", help="Where to write outputs")
    ap.add_argument(
        "--counts",
        default=None,
        help="Path to cell_species_counts.parquet/csv (or a dir containing it). If omitted, will look in --outdir.",
    )
    ap.add_argument(
        "--h5ad",
        default=None,
        help="Annotated .h5ad (only needed to compute gene-level metrics if not in counts)",
    )
    ap.add_argument(
        "--class-summary", default=None, help="Path to cell_class_summary.csv"
    )
    ap.add_argument(
        "--class-probs", default=None, help="Path to cell_class_probs.parquet"
    )
    ap.add_argument("--log10", action="store_true", help="Use log10 axes/score")
    ap.add_argument(
        "--plot-max-cells",
        type=int,
        default=100_000,
        help="Cap plotted points for speed",
    )
    ap.add_argument(
        "--backed",
        action="store_true",
        help="Use backed='r' when opening h5ad (gene metrics only)",
    )
    ap.add_argument(
        "--subset-cells-gene",
        type=int,
        default=None,
        help="If computing gene metrics from h5ad, subset to first N cells for speed/memory",
    )
    ap.add_argument("--debug", action="store_true", help="Print debug info")
    ap.add_argument(
        "--normalize-ids",
        action="store_true",
        help="Normalize cell IDs (split on ':' and take first token) for robust joins",
    )
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    counts_path = args.counts
    if counts_path is None:
        pqt = os.path.join(args.outdir, "cell_species_counts.parquet")
        csv = os.path.join(args.outdir, "cell_species_counts.csv")
        if os.path.exists(pqt):
            counts_path = pqt
        elif os.path.exists(csv):
            counts_path = csv
        else:
            raise FileNotFoundError(
                "Could not find counts in --outdir. Specify --counts explicitly."
            )
    df = read_counts(counts_path, debug=args.debug, outdir=args.outdir)
    required = {"total_human_umis", "total_pig_umis"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Counts file is missing required columns: {missing}")
    have_gene_cols = {"human_genes", "pig_genes"}.issubset(df.columns)
    merged_from_h5ad = False
    if not have_gene_cols and args.h5ad:
        adata = load_h5ad(
            args.h5ad,
            backed=args.backed,
            subset_cells=args.subset_cells_gene,
            debug=args.debug,
        )
        gdf = compute_species_gene_counts_from_h5ad(adata, debug=args.debug)
        if args.normalize_ids:
            df.index = _norm_ids(df.index)
            gdf.index = _norm_ids(gdf.index)
        df = df.join(gdf, how="left")
        merged_from_h5ad = True
    if args.class_summary is not None and os.path.exists(args.class_summary):
        cs = read_class_summary(
            args.class_summary, outdir=args.outdir, debug=args.debug
        )
        if args.normalize_ids:
            df.index = _norm_ids(df.index)
            cs.index = _norm_ids(cs.index)
        df = df.join(cs, how="left")
    if args.class_probs is not None and os.path.exists(args.class_probs):
        cp = read_class_probs(args.class_probs, outdir=args.outdir, debug=args.debug)
        # If desired, uncomment to join full matrix (can be large):
        # if args.normalize_ids: cp.index = _norm_ids(cp.index)
        # df = df.join(cp, how="left")

    nan_report_path = os.path.join(args.outdir, "analytics_nan_report.md")
    with open(nan_report_path, "w", encoding="utf-8") as f:
        f.write("# Analytics NaN Report\n\n")
        f.write(f"- counts source: `{args.counts}`\n")
        if args.h5ad:
            f.write(f"- h5ad source: `{args.h5ad}`\n")
        if args.class_summary:
            f.write(f"- class summary: `{args.class_summary}`\n")
        if args.class_probs:
            f.write(f"- class probs: `{args.class_probs}`\n")
        f.write(f"- merged_from_h5ad: {merged_from_h5ad}\n\n")
        core_nan = df[["total_human_umis", "total_pig_umis"]].isna().sum()
        f.write("## NaNs in UMI columns\n\n")
        f.write(core_nan.to_frame("n_nans").to_markdown() + "\n\n")
        if {"human_genes", "pig_genes"}.issubset(df.columns):
            gene_nan = df[["human_genes", "pig_genes"]].isna().sum()
            f.write("## NaNs in gene columns\n\n")
            f.write(gene_nan.to_frame("n_nans").to_markdown() + "\n\n")
        if "best_label" in df.columns:
            cls_nan = (
                df[["best_label", "best_species", "best_cell_type", "entropy"]]
                .isna()
                .sum()
            )
            f.write("## NaNs in class-summary columns\n\n")
            f.write(cls_nan.to_frame("n_nans").to_markdown() + "\n\n")

    have_gene_cols = {"human_genes", "pig_genes"}.issubset(df.columns) and not df[
        ["human_genes", "pig_genes"]
    ].dropna(how="all").empty
    metrics_df = compute_metrics(df, has_gene_cols=have_gene_cols)
    metrics_csv = os.path.join(args.outdir, "analytics_metrics.csv")
    metrics_md = os.path.join(args.outdir, "analytics_metrics.md")
    metrics_df.to_csv(metrics_csv, index=False)
    write_markdown_table(metrics_df, metrics_md)

    max_pts = (
        args.plot_max_cells
        if (getattr(args, "plot_max_cells", None) and args.plot_max_cells > 0)
        else None
    )
    out_scatter = os.path.join(args.outdir, "human_vs_pig_umis_scatter.png")
    scatter_human_vs_pig_umis(
        df, out_scatter, log10=getattr(args, "log10", False), max_points=max_pts
    )
    if have_gene_cols:
        if "total_genes" not in df.columns:
            df["total_genes"] = (
                df["human_genes"].fillna(0) + df["pig_genes"].fillna(0)
            ).astype(float)
        out_hex = os.path.join(args.outdir, "human_pig_genes_hexbin.png")
        hexbin_human_pig_genes(
            df,
            out_png=out_hex,
            log10=getattr(args, "log10", False),
            gridsize=75,
            max_points=max_pts,
            debug=getattr(args, "debug", False),
        )
        out_hist = os.path.join(args.outdir, "species_score_hist.png")
        species_score_hist(
            df,
            out_hist,
            bins=100,
            log10=getattr(args, "log10", False),
            max_points=max_pts,
        )
    else:
        debug_print(
            True,
            "[INFO] Skipping gene-level plots (human_genes/pig_genes not available; pass --h5ad to compute).",
        )

    if "best_label" in df.columns:
        bs = (
            df["best_species"]
            .value_counts(dropna=False)
            .rename_axis("best_species")
            .to_frame("n")
        )
        bs["frac"] = bs["n"] / max(1, len(df))
        write_markdown_table(
            bs.reset_index(),
            os.path.join(args.outdir, "class_distribution_best_species.md"),
        )
        bc = (
            df["best_cell_type"]
            .value_counts(dropna=False)
            .rename_axis("best_cell_type")
            .to_frame("n")
        )
        bc["frac"] = bc["n"] / max(1, len(df))
        write_markdown_table(
            bc.reset_index(),
            os.path.join(args.outdir, "class_distribution_best_cell_type.md"),
        )
        class_entropy_hist(df, os.path.join(args.outdir, "class_entropy_hist.png"))


if __name__ == "__main__":
    main()
