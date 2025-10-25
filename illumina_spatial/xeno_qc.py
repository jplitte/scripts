# xeno_qc.py
from __future__ import annotations
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt

try:
    from sklearn.mixture import GaussianMixture

    _HAS_SK = True
except Exception:
    _HAS_SK = False

import scanpy as sc
from xeno_qc import xeno_qc_dashboard

"""
xeno_qc.py — Xenotranscriptome Quality Control and Visualization Suite
=======================================================================

This module provides a set of Scanpy-compatible analysis and plotting tools
for datasets containing probabilistic species assignments (e.g., human vs pig)
and cell-type classifications. It helps distinguish true cross-species biology
from technical artifacts such as ambient RNA, cross-mapping, or barcode swapping.

Functions
----------
Core metrics
-------------
- ensure_cols(...)              : Utility to check that required obs columns exist.
- add_species_entropy(...)      : Computes Shannon entropy of species probabilities per cell.
- add_complexity_ratios(...)    : Calculates per-species UMI/gene ratios to detect overamplification.

Probability and distribution plots
----------------------------------
- prob_scatter_hexbin(...)      : Joint scatter + hexbin of p(human) vs p(pig), optionally colored by cell type or QC metric.
- prob_marginals_by_celltype(...): Violin plot of species probability (e.g., p(human)) across cell-type groups.

Expression-level validation
---------------------------
- umi_scatter_colored_by_prob(...): Scatter of total human vs pig UMIs per cell, colored by p(human).
- complexity_vs_prob(...)        : Plots log10(UMI/gene) ratio vs species probability for artifact detection.
- detected_genes_hexbin(...)     : Hexbin plot comparing number of detected pig vs human genes per cell.

Marker gene validation
-----------------------
- marker_heatmap_sorted_by_prob(...): Heatmap of marker genes sorted by species probability, to visualize expression transitions.

Dimensional / cluster structure
-------------------------------
- umap_by_prob(...)              : UMAP embedding colored by species probabilities (computes UMAP if missing).
- cluster_probability_bars(...)  : Stacked bar plot of mean species probabilities per cluster (e.g., per Leiden cluster).

Mixture-model diagnostics
-------------------------
- gmm_on_log_umis(...)           : Gaussian Mixture Model fit on log10 human/pig UMIs to estimate contamination components.

Dashboard orchestration
------------------------
- xeno_qc_dashboard(...)         : Runs the full suite of above analyses (non-spatial), producing a comprehensive QC summary.

Usage
-----
Import this module and run:

    from xeno_qc import xeno_qc_dashboard
    adata = sc.read_h5ad("sample.h5ad")
    xeno_qc_dashboard(adata, markers=my_markers)

Expected adata.obs columns:
    p_human, p_pig,
    total_human_umis, total_pig_umis,
    human_genes, pig_genes,
    (optional: cell_type, leiden)

This module ignores spatial plots by design; those can be added later.
"""


# ----------------------------
# Helpers & derived metrics
# ----------------------------
def ensure_cols(adata, cols: Sequence[str]) -> List[str]:
    missing = [c for c in cols if c not in adata.obs.columns]
    if missing:
        print(f"[xeno_qc] Missing columns in adata.obs: {missing}")
    return missing


def add_species_entropy(
    adata,
    species_prob_cols: Sequence[str] = ("p_human", "p_pig"),
    out_col: str = "species_entropy",
):
    """Shannon entropy over provided probability columns."""
    missing = ensure_cols(adata, species_prob_cols)
    if missing:
        return
    P = np.clip(adata.obs.loc[:, species_prob_cols].to_numpy(dtype=float), 1e-12, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    H = -(P * np.log(P)).sum(axis=1)
    adata.obs[out_col] = H


def add_complexity_ratios(
    adata,
    human_umis_col="total_human_umis",
    human_genes_col="human_genes",
    pig_umis_col="total_pig_umis",
    pig_genes_col="pig_genes",
):
    for umis_col, genes_col, out_col in [
        (human_umis_col, human_genes_col, "human_umi_per_gene"),
        (pig_umis_col, pig_genes_col, "pig_umi_per_gene"),
    ]:
        if umis_col in adata.obs and genes_col in adata.obs:
            umis = adata.obs[umis_col].to_numpy(dtype=float)
            genes = np.maximum(adata.obs[genes_col].to_numpy(dtype=float), 1.0)
            adata.obs[out_col] = umis / genes
        else:
            print(f"[xeno_qc] Skipping ratio: need {umis_col} and {genes_col}")


# ----------------------------
# Plots
# ----------------------------
def prob_scatter_hexbin(
    adata,
    p_human_col="p_human",
    p_pig_col="p_pig",
    color_by: Optional[str] = None,
    gridsize: int = 40,
):
    missing = ensure_cols(adata, [p_human_col, p_pig_col])
    if missing:
        return
    x = adata.obs[p_pig_col].to_numpy()
    y = adata.obs[p_human_col].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    sc1 = ax.scatter(
        x, y, s=4, alpha=0.6, c=adata.obs[color_by] if color_by in adata.obs else None
    )
    ax.set_xlabel("p(pig)")
    ax.set_ylabel("p(human)")
    ax.set_title("Species probability scatter")
    if color_by in adata.obs:
        cb = plt.colorbar(sc1, ax=ax)
        cb.set_label(color_by)

    ax = axes[1]
    hb = ax.hexbin(x, y, gridsize=gridsize, bins="log")
    ax.set_xlabel("p(pig)")
    ax.set_ylabel("p(human)")
    ax.set_title("Species prob hexbin (log density)")
    plt.colorbar(hb, ax=ax, label="log10(count)")
    plt.tight_layout()


def prob_marginals_by_celltype(
    adata,
    p_human_col="p_human",
    groupby="cell_type",
):
    if p_human_col not in adata.obs:
        print(f"[xeno_qc] Missing {p_human_col}")
        return
    if groupby not in adata.obs:
        print(f"[xeno_qc] Missing {groupby} for grouping")
        return
    sc.pl.violin(
        adata,
        keys=p_human_col,
        groupby=groupby,
        rotation=45,
        stripplot=True,
        jitter=0.2,
        multi_panel=False,
        show=True,
    )


def umi_scatter_colored_by_prob(
    adata,
    human_umis_col="total_human_umis",
    pig_umis_col="total_pig_umis",
    color_prob_col="p_human",
    log10=True,
    s=4,
):
    missing = ensure_cols(adata, [human_umis_col, pig_umis_col, color_prob_col])
    if missing:
        return
    x = adata.obs[pig_umis_col].to_numpy(dtype=float)
    y = adata.obs[human_umis_col].to_numpy(dtype=float)
    if log10:
        x = np.log10(x + 1.0)
        y = np.log10(y + 1.0)
        xlabel, ylabel = "log10(pig UMIs + 1)", "log10(human UMIs + 1)"
    else:
        xlabel, ylabel = "pig UMIs", "human UMIs"

    c = adata.obs[color_prob_col].to_numpy(dtype=float)
    plt.figure(figsize=(5, 5))
    sc1 = plt.scatter(x, y, s=s, c=c, alpha=0.7)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(f"UMI scatter colored by {color_prob_col}")
    cb = plt.colorbar(sc1)
    cb.set_label(color_prob_col)
    plt.tight_layout()


def complexity_vs_prob(
    adata,
    species: str = "human",
    prob_col: str = "p_human",
):
    ratio_col = f"{species}_umi_per_gene"
    if ratio_col not in adata.obs or prob_col not in adata.obs:
        print(f"[xeno_qc] Need {ratio_col} and {prob_col}")
        return
    x = adata.obs[prob_col].to_numpy(dtype=float)
    y = adata.obs[ratio_col].to_numpy(dtype=float)
    plt.figure(figsize=(5, 4))
    plt.scatter(x, np.log10(y + 1.0), s=4, alpha=0.6)
    plt.xlabel(prob_col)
    plt.ylabel(f"log10({ratio_col} + 1)")
    plt.title(f"Complexity vs {prob_col}")
    plt.tight_layout()


def detected_genes_hexbin(
    adata,
    pig_genes_col="pig_genes",
    human_genes_col="human_genes",
    gridsize=50,
):
    missing = ensure_cols(adata, [pig_genes_col, human_genes_col])
    if missing:
        return
    x = adata.obs[pig_genes_col].to_numpy(dtype=float)
    y = adata.obs[human_genes_col].to_numpy(dtype=float)
    plt.figure(figsize=(5, 5))
    hb = plt.hexbin(x, y, gridsize=gridsize, bins="log")
    plt.xlabel("Pig detected genes")
    plt.ylabel("Human detected genes")
    plt.title("Detected genes per cell (hexbin, log density)")
    plt.colorbar(hb, label="log10(count)")
    plt.tight_layout()


def marker_heatmap_sorted_by_prob(
    adata,
    markers: Dict[str, List[str]],
    prob_col: str = "p_human",
    n_cells: int = 3000,
    layer: Optional[str] = None,
    standard_scale: Optional[str] = "var",  # standardize genes
):
    """Plot a heatmap of supplied markers, columns sorted by p(human)."""
    if prob_col not in adata.obs:
        print(f"[xeno_qc] Missing {prob_col}")
        return
    # Build gene list present in var_names
    present = [g for ks in markers.values() for g in ks if g in adata.var_names]
    if not present:
        print("[xeno_qc] None of the marker genes were found in adata.var_names")
        return

    # Subsample columns by probability sort to keep rendering reasonable
    order = np.argsort(adata.obs[prob_col].to_numpy())
    if n_cells is not None and len(order) > n_cells:
        # take evenly spaced indices along the sorted order
        idx = np.linspace(0, len(order) - 1, n_cells).astype(int)
        order = order[idx]

    ad_sub = adata[order, present].copy()
    # Use matrixplot for nicer grouping
    groups = []
    for label, genes in markers.items():
        genes = [g for g in genes if g in ad_sub.var_names]
        if genes:
            groups.append((label, genes))
    if not groups:
        print("[xeno_qc] No marker groups present after filtering.")
        return

    sc.pl.matrixplot(
        ad_sub,
        var_names=[g for _, genes in groups for g in genes],
        groupby=None,  # columns already sorted; no groupby buckets
        use_raw=False,
        layer=layer,
        standard_scale=standard_scale,
        cmap="viridis",
        swap_axes=True,  # genes as rows
        dendrogram=False,
        figsize=(8, 6),
    )
    plt.suptitle(f"Marker heatmap sorted by {prob_col}", y=1.02)


def umap_by_prob(
    adata,
    prob_cols: Sequence[str] = ("p_human", "p_pig"),
    min_cells: int = 2,
    n_neighbors: int = 15,
    n_pcs: int = 30,
):
    # Compute UMAP if needed
    if "X_umap" not in adata.obsm_keys():
        sc.pp.filter_genes(adata, min_cells=min_cells)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.pp.highly_variable_genes(adata, n_top_genes=3000, subset=True)
        sc.pp.scale(adata, max_value=10)
        sc.tl.pca(adata, n_comps=n_pcs, svd_solver="arpack")
        sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs)
        sc.tl.umap(adata)

    for c in prob_cols:
        if c in adata.obs:
            sc.pl.umap(adata, color=c, cmap="viridis")
        else:
            print(f"[xeno_qc] Skipping UMAP color: missing {c}")


def cluster_probability_bars(
    adata,
    cluster_col="leiden",
    prob_cols: Sequence[str] = ("p_pig", "p_human"),
):
    if cluster_col not in adata.obs:
        print(f"[xeno_qc] Missing cluster column {cluster_col}")
        return
    miss = [c for c in prob_cols if c not in adata.obs]
    if miss:
        print(f"[xeno_qc] Missing prob cols {miss}")
        return

    df = adata.obs[[cluster_col, *prob_cols]].copy()
    means = df.groupby(cluster_col).mean(numeric_only=True)
    means = means.sort_index()
    ax = means.plot(kind="bar", stacked=True, figsize=(8, 4))
    ax.set_ylabel("Mean probability")
    ax.set_title(f"Mean species probabilities by {cluster_col}")
    plt.tight_layout()


def gmm_on_log_umis(
    adata,
    human_umis_col="total_human_umis",
    pig_umis_col="total_pig_umis",
    n_components=3,
    random_state=0,
):
    if not _HAS_SK:
        print("[xeno_qc] sklearn not available; skipping GMM.")
        return
    missing = ensure_cols(adata, [human_umis_col, pig_umis_col])
    if missing:
        return
    X = adata.obs[[pig_umis_col, human_umis_col]].to_numpy(dtype=float)
    X = np.log10(X + 1.0)
    gmm = GaussianMixture(
        n_components=n_components, covariance_type="full", random_state=random_state
    )
    labs = gmm.fit_predict(X)
    adata.obs["gmm_component"] = labs

    plt.figure(figsize=(5, 5))
    sc1 = plt.scatter(X[:, 0], X[:, 1], s=4, c=labs, alpha=0.7)
    plt.xlabel("log10(pig UMIs + 1)")
    plt.ylabel("log10(human UMIs + 1)")
    plt.title("GMM components on log UMIs")
    cb = plt.colorbar(sc1)
    cb.set_label("component")
    plt.tight_layout()


# ----------------------------
# Orchestrator
# ----------------------------
def xeno_qc_dashboard(
    adata,
    markers: Optional[Dict[str, List[str]]] = None,
    cluster_col: str = "leiden",
    do_gmm: bool = True,
):
    """Run a set of non-spatial QC/diagnostic plots for xenotranscriptome data."""
    add_species_entropy(adata)
    add_complexity_ratios(adata)

    # 1) Probabilities
    prob_scatter_hexbin(adata)
    if "cell_type" in adata.obs:
        prob_marginals_by_celltype(adata)

    # 2) Expression-level checks
    umi_scatter_colored_by_prob(adata)
    complexity_vs_prob(adata, species="human", prob_col="p_human")
    complexity_vs_prob(adata, species="pig", prob_col="p_pig")
    detected_genes_hexbin(adata)

    # 3) Marker sanity checks
    if markers:
        marker_heatmap_sorted_by_prob(adata, markers=markers)

    # 4) Embedding structure
    umap_by_prob(adata)

    # 5) Cluster summaries
    if cluster_col in adata.obs:
        cluster_probability_bars(adata, cluster_col=cluster_col)

    # 6) Optional mixture model
    if do_gmm:
        gmm_on_log_umis(adata)

    print("[xeno_qc] Done.")
