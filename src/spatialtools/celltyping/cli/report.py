#!/usr/bin/env python3
from __future__ import annotations

"""
st-celltyping-report

Generate standard cell typing plots from an H5AD with typing outputs:
 - UMAP colored by cluster_label (if present)
 - UMAP colored by celltypist_label (if present)
 - Barplot of mean ct_scores per cell type (if obsm['ct_scores'] present)

All figures are saved with a 'typing_' prefix.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import scanpy as sc


def main() -> None:
    ap = argparse.ArgumentParser(description="Build standard cell typing plots")
    ap.add_argument("--h5ad", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--prefix", default="typing_", help="Filename prefix for generated figures")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    adata = sc.read_h5ad(str(args.h5ad), backed=None)
    # UMAP colored by labels if present
    if "cluster_label" in adata.obs:
        try:
            sc.pl.umap(adata, color="cluster_label", show=False, save=None)
            plt.savefig(out / f"{args.prefix}umap_cluster_label.png", dpi=180, bbox_inches="tight")
            plt.close()
        except Exception as e:
            print(f"[st-celltyping-report] WARN: UMAP cluster_label plot failed: {e}")
    if "celltypist_label" in adata.obs:
        try:
            sc.pl.umap(adata, color="celltypist_label", show=False, save=None)
            plt.savefig(out / f"{args.prefix}umap_celltypist_label.png", dpi=180, bbox_inches="tight")
            plt.close()
        except Exception as e:
            print(f"[st-celltyping-report] WARN: UMAP celltypist_label plot failed: {e}")
    # Mean ct_scores per cell type
    if ("ct_scores" in adata.obsm) and ("ct_scores_cols" in adata.uns):
        try:
            S = np.asarray(adata.obsm["ct_scores"])  # shape n_obs x n_ct
            names = list(adata.uns.get("ct_scores_cols", []))
            if S.size > 0 and names:
                means = S.mean(axis=0)
                order = np.argsort(-means)
                names_ord = [names[i] for i in order]
                vals = means[order]
                plt.figure(figsize=(max(6, len(names_ord) * 0.3), 4))
                plt.bar(range(len(names_ord)), vals)
                plt.xticks(range(len(names_ord)), names_ord, rotation=90)
                plt.ylabel("mean score")
                plt.title("Mean ct_scores per cell type")
                plt.tight_layout()
                plt.savefig(out / f"{args.prefix}ct_scores_mean.png", dpi=160)
                plt.close()
        except Exception as e:
            print(f"[st-celltyping-report] WARN: ct_scores bar plot failed: {e}")

    # Overall cell type counts
    if "cluster_label" in adata.obs:
        try:
            counts = adata.obs["cluster_label"].astype(str).value_counts()
            plt.figure(figsize=(max(6, len(counts) * 0.3), 4))
            counts.plot(kind='bar')
            plt.xticks(rotation=90)
            plt.ylabel('cells')
            plt.title('Counts per cluster_label')
            plt.tight_layout()
            plt.savefig(out / f"{args.prefix}counts_cluster_label.png", dpi=160)
            plt.close()
        except Exception as e:
            print(f"[st-celltyping-report] WARN: counts per cluster_label failed: {e}")
    if "celltypist_label" in adata.obs:
        try:
            counts = adata.obs["celltypist_label"].astype(str).value_counts()
            plt.figure(figsize=(max(6, len(counts) * 0.3), 4))
            counts.plot(kind='bar')
            plt.xticks(rotation=90)
            plt.ylabel('cells')
            plt.title('Counts per celltypist_label')
            plt.tight_layout()
            plt.savefig(out / f"{args.prefix}counts_celltypist_label.png", dpi=160)
            plt.close()
        except Exception as e:
            print(f"[st-celltyping-report] WARN: counts per celltypist_label failed: {e}")

    # By-region stacked bar (if region-like columns exist)
    region_cols = [c for c in ["grouped_tissue", "region", "organ", "tissue"] if c in adata.obs.columns]
    region_col = region_cols[0] if region_cols else None
    if region_col and ("cluster_label" in adata.obs or "celltypist_label" in adata.obs):
        try:
            label_col = "celltypist_label" if "celltypist_label" in adata.obs else "cluster_label"
            dfc = adata.obs[[region_col, label_col]].astype(str).copy()
            tab = pd.crosstab(dfc[region_col], dfc[label_col])
            tab = tab.loc[sorted(tab.index), tab.sum(axis=0).sort_values(ascending=False).index]
            plt.figure(figsize=(max(8, tab.shape[1] * 0.4), max(4, tab.shape[0] * 0.4)))
            tab.plot(kind='bar', stacked=True, ax=plt.gca())
            plt.xticks(rotation=90)
            plt.ylabel('cells')
            plt.title(f'{label_col} counts by {region_col}')
            plt.tight_layout()
            plt.savefig(out / f"{args.prefix}{label_col}_by_{region_col}.png", dpi=160)
            plt.close()
        except Exception as e:
            print(f"[st-celltyping-report] WARN: stacked bar by {region_col} failed: {e}")


if __name__ == "__main__":
    main()
