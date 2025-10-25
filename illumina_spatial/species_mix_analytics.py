#!/usr/bin/env python3
"""
species_mix_analytics.py

Efficient analytics & plots for human/pig species-mix QC.

Uses small per-cell summaries if present:
  - Prefer:  out/cell_species_counts.parquet
  - Fallback: out/cell_species_counts.csv

Only opens .h5ad if we need gene-level metrics/plots and the counts file lacks
'human_genes' / 'pig_genes'. In that case, it computes those fast using CSR
and var["species"]. Supports backed reading and subsampling.

Outputs (default to ./out):
  - out/analytics_metrics.csv
  - out/analytics_metrics.md               (markdown table, easy to view in VS Code)
  - out/analytics_nan_report.md            (debug summary for NaNs/overlaps)
  - out/human_vs_pig_umis_scatter.png
  - (if gene counts available) out/human_pig_genes_hexbin.png
  - (if gene counts available) out/species_score_hist.png
  - out/_preview_counts_head.csv           (first 50 rows for quick inspection)
  - out/_preview_counts_schema.md          (columns & dtypes)

Example:
  python species_mix_analytics.py \
    --outdir out \
    --counts out/cell_species_counts.parquet \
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


# ---------------------------
# Debug helpers
# ---------------------------
def debug_print(enabled: bool, msg: str):
    if enabled:
        print(msg)


def write_markdown_table(df: pd.DataFrame, path: str):
    # simple markdown writer; avoids extra deps
    with open(path, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(df.columns.astype(str)) + " |\n")
        f.write("| " + " | ".join(["---"] * len(df.columns)) + " |\n")
        for _, row in df.iterrows():
            f.write(
                "| "
                + " | ".join(str(x) if x is not None else "" for x in row.values)
                + " |\n"
            )


# ---------------------------
# IO helpers
# ---------------------------
def read_counts(path: str, debug: bool = False, outdir: str = "out") -> pd.DataFrame:
    orig_path = path
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    elif path.endswith(".csv"):
        df = pd.read_csv(path)
    else:
        # Try both if user passed a directory or ambiguous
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

    # Normalize index to string
    df.index = df.index.astype(str)

    # Debug schema & preview (write to files)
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


def _to_csr(X):
    if isinstance(X, csr_matrix):
        return X
    try:
        return X.tocsr()
    except Exception:
        return csr_matrix(X)


# ---------------------------
# Gene-level metrics (if needed)
# ---------------------------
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
    debug_print(debug, f"[DEBUG] gene columns -> dtypes: {gdf.dtypes.to_dict()}")

    return gdf


# ---------------------------
# Metrics table
# ---------------------------
def compute_metrics(df: pd.DataFrame, has_gene_cols: bool) -> pd.DataFrame:
    # Define masks (robust to missing cols)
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

    # Basic UMI stats
    for lab, mask in [
        ("all", slice(None)),
        ("human_only", human_only),
        ("pig_only", pig_only),
        ("dual", dual),
    ]:
        sub = df.loc[mask] if isinstance(mask, pd.Series) else df
        if len(sub) == 0:
            for k in ["total_human_umis", "total_pig_umis"]:
                out[f"{lab}_mean_{k}"] = np.nan
                out[f"{lab}_median_{k}"] = np.nan
        else:
            out[f"{lab}_mean_total_human_umis"] = float(sub["total_human_umis"].mean())
            out[f"{lab}_median_total_human_umis"] = float(
                sub["total_human_umis"].median()
            )
            out[f"{lab}_mean_total_pig_umis"] = float(sub["total_pig_umis"].mean())
            out[f"{lab}_median_total_pig_umis"] = float(sub["total_pig_umis"].median())

    # Useful extras
    x = df["total_human_umis"].to_numpy()
    y = df["total_pig_umis"].to_numpy()
    out["pearson_human_pig_umis"] = (
        float(np.corrcoef(x, y)[0, 1])
        if len(df) > 1 and np.std(x) > 0 and np.std(y) > 0
        else np.nan
    )
    out["pct_zero_human_umis"] = float(np.mean(x == 0.0))
    out["pct_zero_pig_umis"] = float(np.mean(y == 0.0))

    # Gene-level stats if present
    if has_gene_cols:
        for lab, mask in [
            ("all", slice(None)),
            ("human_only", human_only),
            ("pig_only", pig_only),
            ("dual", dual),
        ]:
            sub = df.loc[mask] if isinstance(mask, pd.Series) else df
            if len(sub) == 0:
                for k in ["human_genes", "pig_genes", "total_genes"]:
                    out[f"{lab}_mean_{k}"] = np.nan
                    out[f"{lab}_median_{k}"] = np.nan
            else:
                out[f"{lab}_mean_human_genes"] = float(sub["human_genes"].mean())
                out[f"{lab}_median_human_genes"] = float(sub["human_genes"].median())
                out[f"{lab}_mean_pig_genes"] = float(sub["pig_genes"].mean())
                out[f"{lab}_median_pig_genes"] = float(sub["pig_genes"].median())
                out[f"{lab}_mean_total_genes"] = float(sub["total_genes"].mean())
                out[f"{lab}_median_total_genes"] = float(sub["total_genes"].median())

    return pd.DataFrame([out])


# ---------------------------
# Plots
# ---------------------------
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def scatter_human_pig_genes_colored(
    df: pd.DataFrame,
    out_png: str,
    *,
    log10_color: bool = True,
    log10_axes: bool = False,
    max_points: int | None = None,
    rng_seed: int = 0,
    debug: bool = False,
):
    """
    Scatter plot of human vs pig detected genes per cell,
    with each point color-coded by log10(total expression).

    Args:
        df: DataFrame containing 'human_genes' and 'pig_genes' columns.
        out_png: Path to save the figure.
        log10_color: Whether to color by log10(total genes + 1).
        log10_axes: Whether to also log10-transform the axes.
        max_points: Optional subsample limit.
        rng_seed: Random seed for deterministic subsampling.
        debug: Print debug info to stdout.
    """

    def dprint(*a, **k):
        if debug:
            print(*a, **k)

    # --- Validate columns ---
    required = {"human_genes", "pig_genes"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing required columns: {required - set(df.columns)}")

    # --- Extract and clean ---
    x = df["human_genes"].to_numpy()
    y = df["pig_genes"].to_numpy()
    finite_mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite_mask], y[finite_mask]

    # --- Optional subsample ---
    if max_points and len(x) > max_points:
        rs = np.random.RandomState(rng_seed)
        idx = rs.choice(len(x), size=max_points, replace=False)
        x, y = x[idx], y[idx]

    # --- Color by total genes ---
    color = x + y
    if log10_color:
        color = np.log10(color + 1.0)

    # --- Axis transform ---
    if log10_axes:
        x = np.log10(x + 1.0)
        y = np.log10(y + 1.0)
        xlabel, ylabel = "log10(Human genes + 1)", "log10(Pig genes + 1)"
    else:
        xlabel, ylabel = "Human genes per cell", "Pig genes per cell"

    # --- Debug info ---
    dprint(
        f"[DEBUG] n_points={len(x)} min_color={np.nanmin(color):.3f} max_color={np.nanmax(color):.3f}"
    )
    if len(x) == 0:
        print("[WARN] No finite points found for scatter_human_pig_genes_colored.")
        return

    # --- Plot ---
    plt.figure(figsize=(6, 6))
    sc = plt.scatter(x, y, c=color, cmap="viridis", s=2, alpha=0.7)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title("Human vs Pig detected genes (colored by log10 total expression)")

    cb = plt.colorbar(sc)
    cb_label = (
        "log10(total detected genes + 1)" if log10_color else "Total detected genes"
    )
    cb.set_label(cb_label)

    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()

    dprint(f"[DEBUG] Saved scatter with color coding → {out_png}")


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
    # Helper to avoid noisy prints if you pass debug=False
    def _dprint(*a, **k):
        if debug:
            print(*a, **k)

    # Pull vectors
    x = df["human_genes"].to_numpy()
    y = df["pig_genes"].to_numpy()

    # Subsample for plotting if requested
    if max_points and len(x) > max_points:
        idx = np.random.RandomState(0).choice(len(x), size=max_points, replace=False)
        x, y = x[idx], y[idx]

    # Debug raw stats
    finite_mask = np.isfinite(x) & np.isfinite(y)
    n_all = len(x)
    n_finite = int(finite_mask.sum())
    n_nan_x = int(np.isnan(x).sum())
    n_nan_y = int(np.isnan(y).sum())
    n_inf_x = int(np.isinf(x).sum())
    n_inf_y = int(np.isinf(y).sum())
    _dprint(
        f"[DEBUG hexbin] n_points={n_all} n_finite={n_finite} "
        f"nan(x)={n_nan_x} nan(y)={n_nan_y} inf(x)={n_inf_x} inf(y)={n_inf_y}"
    )

    # scatter version of hexbin
    scatter_human_pig_genes_colored(
        df,
        out_png="out/human_pig_genes_colored_scatter.png",
        log10_color=True,
        log10_axes=False,
    )

    # Keep only finite
    x = x[finite_mask]
    y = y[finite_mask]

    # If nothing to plot, bail early
    if x.size == 0:
        print("[WARN hexbin] No finite points available for hexbin; skipping plot.")
        return

    # Apply log10 transform if requested
    if log10:
        x = np.log10(x + 1.0)
        y = np.log10(y + 1.0)
        xlabel = "log10(Human detected genes + 1)"
        ylabel = "log10(Pig detected genes + 1)"
        pre = "[DEBUG hexbin log10]"
    else:
        xlabel = "Human detected genes per cell"
        ylabel = "Pig detected genes per cell"
        pre = "[DEBUG hexbin]"

    # Debug ranges
    x_min = np.nanmin(x)
    x_max = np.nanmax(x)
    y_min = np.nanmin(y)
    y_max = np.nanmax(y)
    _dprint(
        f"{pre} x.min={x_min:.6g} x.max={x_max:.6g} ; y.min={y_min:.6g} y.max={y_max:.6g}"
    )

    # Guard non-finite or collapsed ranges
    if (
        (not np.isfinite(x_min))
        or (not np.isfinite(x_max))
        or (not np.isfinite(y_min))
        or (not np.isfinite(y_max))
    ):
        print("[WARN hexbin] Non-finite axis bounds detected; skipping plot.")
        return
    if x_min == x_max:
        x_max = x_min + 1e-9
        _dprint(f"{pre} adjusted x_max to {x_max:.6g} (collapsed axis)")
    if y_min == y_max:
        y_max = y_min + 1e-9
        _dprint(f"{pre} adjusted y_max to {y_max:.6g} (collapsed axis)")

    # Plot
    plt.figure(figsize=(6, 6))
    hb = plt.hexbin(x, y, gridsize=gridsize, bins="log", vmin=vmin, vmax=vmax)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title("Human vs Pig detected genes (hexbin)")

    # Inspect color array and clim
    arr = hb.get_array()
    arr_size = int(getattr(arr, "size", 0))
    arr_min = float(np.nanmin(arr)) if arr_size > 0 else np.nan
    arr_max = float(np.nanmax(arr)) if arr_size > 0 else np.nan
    clim = hb.get_clim() if hasattr(hb, "get_clim") else (None, None)
    used_vmin, used_vmax = clim if isinstance(clim, tuple) else (None, None)

    _dprint(f"{pre} bins array size={arr_size} min={arr_min:.6g} max={arr_max:.6g}")
    _dprint(
        f"{pre} requested vmin={vmin} vmax={vmax} ; used clim vmin={used_vmin} vmax={used_vmax}"
    )

    if arr_size == 0 or (not np.isfinite(arr_min) and not np.isfinite(arr_max)):
        print(
            "[WARN hexbin] Hexbin produced empty/invalid color array; skipping colorbar & save."
        )
        plt.close()
        return

    # Avoid vmin == vmax colorbar errors
    if used_vmin is not None and used_vmax is not None and used_vmin == used_vmax:
        eps = 1e-9 if used_vmin == 0 else abs(used_vmin) * 1e-6
        hb.set_clim(used_vmin - eps, used_vmax + eps)
        _dprint(f"{pre} adjusted clim to avoid equal vmin/vmax")

    # Colorbar (guarded)
    try:
        cb = plt.colorbar(hb)
        cb.set_label("log10(count)")
    except Exception as e:
        print(f"[WARN hexbin] colorbar failed: {e}; saving plot without colorbar.")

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

    score = h / p
    plt.figure(figsize=(7, 4))
    plt.hist(score, bins=bins)
    plt.xlabel(label)
    plt.ylabel("Cell count")
    plt.title("Species score histogram (bimodality ⇒ better separation)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def _norm_ids(idx: pd.Index) -> pd.Index:
    """Trim whitespace and take the first token before ':' to normalize cell_ids."""
    return idx.astype(str).str.strip().str.split(":").str[0]


# ---------------------------
# Main
# ---------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Species-mix analytics & plots (efficient + debuggable)"
    )
    ap.add_argument("--outdir", default="out", help="Where to write outputs")
    ap.add_argument(
        "--counts",
        default=None,
        help="Path to cell_species_counts.parquet/csv (or a dir containing it). "
        "If omitted, will look in --outdir.",
    )
    ap.add_argument(
        "--h5ad",
        default=None,
        help="Annotated .h5ad (only needed to compute gene-level metrics if not in counts)",
    )
    ap.add_argument("--log10", action="store_true", help="Use  axes/score")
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
        help="If computing gene metrics from h5ad, optionally subset to first N cells for speed/memory",
    )
    ap.add_argument(
        "--debug",
        action="store_true",
        help="Print debug info about IO, columns, NaNs, overlaps",
    )
    # ap.add_argument(
    #    "--plot-max-cells",
    #    type=int,
    #    default=None,
    #    help="Maximum number of cells to include in hexbin plots (for speed).",
    # )

    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Resolve counts path
    counts_path = args.counts
    if counts_path is None:
        # Try default files under outdir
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

    # Load counts (fast, no .h5ad)
    df = read_counts(counts_path, debug=args.debug, outdir=args.outdir)

    # load cell type
    probs_path = os.path.join(args.outdir, "cell_class_probs.parquet")
    summary_path = os.path.join(args.outdir, "cell_class_summary.csv")

    if os.path.exists(summary_path):
        class_summary = pd.read_csv(summary_path).set_index(
            "Unnamed: 0"
            if "Unnamed: 0" in pd.read_csv(summary_path, nrows=1).columns
            else None
        )
        if class_summary.index.name is None and "cell_id" in class_summary.columns:
            class_summary = class_summary.set_index("cell_id")
        # Normalize IDs like your counts
        class_summary.index = _norm_ids(class_summary.index)
        df.index = _norm_ids(df.index)
        df = df.join(class_summary, how="left")  # adds best_label, species_prob_* etc.

    # Ensure required columns for UMI scatter & metrics
    required = {"total_human_umis", "total_pig_umis"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Counts file is missing required columns: {missing}")

    # quick NaN report for counts core columns
    nan_core = df[["total_human_umis", "total_pig_umis"]].isna().sum().to_dict()
    debug_print(args.debug, f"[DEBUG] NaNs in core UMI columns: {nan_core}")

    # If gene-level metrics present, great; else compute from h5ad if provided
    # -------------------- Merge gene counts from h5ad if missing --------------------
    have_gene_cols = {"human_genes", "pig_genes"}.issubset(df.columns)
    merged_from_h5ad = False

    if not have_gene_cols and args.h5ad:
        debug_print(
            args.debug,
            "[DEBUG] human_genes/pig_genes not in counts — computing from h5ad",
        )

        adata = load_h5ad(
            args.h5ad,
            backed=args.backed,
            subset_cells=args.subset_cells_gene,
            debug=args.debug,
        )
        gdf = compute_species_gene_counts_from_h5ad(
            adata, debug=args.debug
        )  # index=cell_id

        # --- Normalize BEFORE comparing overlap ---
        if args.debug:
            print("[DEBUG] counts index sample (pre):", df.index[:5].tolist())
            print("[DEBUG] gdf index sample (pre):   ", gdf.index[:5].tolist())

        df = df.copy()
        gdf = gdf.copy()
        df.index = _norm_ids(df.index)
        gdf.index = _norm_ids(gdf.index)

        # Collapse duplicates in gdf after normalization (sum fits “#genes detected”)
        dup_count = int(gdf.index.duplicated().sum())
        if dup_count and args.debug:
            print(
                f"[DEBUG] gdf duplicates after norm: {dup_count} — aggregating by sum()"
            )
        gdf = gdf.groupby(level=0).sum()

        if args.debug:
            print("[DEBUG] counts index sample (post):", df.index[:5].tolist())
            print("[DEBUG] gdf index sample (post):   ", gdf.index[:5].tolist())

        # Overlap after normalization
        overlap = df.index.intersection(gdf.index)
        debug_print(
            args.debug,
            f"[DEBUG] Index overlap (counts ∩ h5ad gene df): {len(overlap)} / counts={len(df)} ; h5ad={len(gdf)}",
        )
        if len(overlap) == 0:
            debug_print(
                True,
                "[WARN] No overlapping cell_ids after normalization — check tokenization rules!",
            )

        # Join on normalized index
        df = df.join(gdf, how="left")
        merged_from_h5ad = True

        # Post-merge sanity
        if args.debug:
            miss_h = (
                int(df["human_genes"].isna().sum())
                if "human_genes" in df.columns
                else -1
            )
            miss_p = (
                int(df["pig_genes"].isna().sum()) if "pig_genes" in df.columns else -1
            )
            print(f"[DEBUG] Post-merge missing human_genes: {miss_h} rows")
            print(f"[DEBUG] Post-merge missing pig_genes  : {miss_p} rows")

    # Gate gene plots (must exist AND not be all-NaN)
    have_gene_cols = {"human_genes", "pig_genes"}.issubset(df.columns) and not df[
        ["human_genes", "pig_genes"]
    ].dropna(how="all").empty

    # -------------------- NaN report --------------------
    nan_report_path = os.path.join(args.outdir, "analytics_nan_report.md")
    with open(nan_report_path, "w", encoding="utf-8") as f:
        f.write("# Analytics NaN Report\n\n")
        f.write(f"- counts source: `{args.counts}`\n")
        if args.h5ad:
            f.write(f"- h5ad source: `{args.h5ad}`\n")
        f.write(f"- have_gene_cols: {have_gene_cols}\n")
        f.write(f"- merged_from_h5ad: {merged_from_h5ad}\n\n")

        core_nan = df[["total_human_umis", "total_pig_umis"]].isna().sum()
        f.write("## NaNs in UMI columns\n\n")
        f.write(core_nan.to_frame("n_nans").to_markdown() + "\n\n")

        if {"human_genes", "pig_genes"}.issubset(df.columns):
            gene_nan = df[["human_genes", "pig_genes"]].isna().sum()
            f.write("## NaNs in gene columns\n\n")
            f.write(gene_nan.to_frame("n_nans").to_markdown() + "\n\n")

        # Small sample of rows that have any NaNs
        problematic = df[df.isna().any(axis=1)].head(50)
        if len(problematic) > 0:
            f.write("## Example rows with NaNs (top 50)\n\n")
            f.write(problematic.reset_index().to_markdown(index=False) + "\n")
        else:
            f.write("## Example rows with NaNs\n\nNone detected in first pass.\n")

    debug_print(args.debug, f"[DEBUG] Wrote NaN report: {nan_report_path}")

    # -------------------- Metrics table (no terminal dump) --------------------
    metrics_df = compute_metrics(df, has_gene_cols=have_gene_cols)
    metrics_csv = os.path.join(args.outdir, "analytics_metrics.csv")
    metrics_md = os.path.join(args.outdir, "analytics_metrics.md")
    metrics_df.to_csv(metrics_csv, index=False)
    write_markdown_table(metrics_df, metrics_md)
    debug_print(args.debug, f"[DEBUG] Wrote metrics CSV: {metrics_csv}")
    debug_print(args.debug, f"[DEBUG] Wrote metrics MD : {metrics_md}")

    # -------------------- Plots --------------------
    max_pts = (
        args.plot_max_cells
        if (getattr(args, "plot_max_cells", None) and args.plot_max_cells > 0)
        else None
    )

    # UMI scatter (always available)
    out_scatter = os.path.join(args.outdir, "human_vs_pig_umis_scatter.png")
    scatter_human_vs_pig_umis(
        df, out_scatter, log10=getattr(args, "log10", False), max_points=max_pts
    )
    debug_print(args.debug, f"[DEBUG] Wrote {out_scatter}")

    # Gene-level plots only if we have gene columns
    if have_gene_cols:
        # Ensure a total genes column (used by some summaries)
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
        debug_print(args.debug, f"[DEBUG] Wrote {out_hex}")

        out_hist = os.path.join(args.outdir, "species_score_hist.png")
        species_score_hist(
            df,
            out_hist,
            bins=100,
            log10=getattr(args, "log10", False),
            max_points=max_pts,
        )
        debug_print(args.debug, f"[DEBUG] Wrote {out_hist}")
    else:
        debug_print(
            True,
            "[INFO] Skipping gene-level plots (human_genes/pig_genes not available; pass --h5ad to compute them).",
        )


if __name__ == "__main__":
    main()
