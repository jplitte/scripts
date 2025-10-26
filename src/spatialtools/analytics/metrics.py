from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp


class MetricsComputer:
    """Per-cell metrics for two-category (e.g., human/pig) analysis.

    This is a direct port of prior logic, kept for compatibility. For
    multi-category workflows, prefer computing totals via categories CLI and
    using analytics helpers on the resulting table.
    """

    def __init__(self, min_counts_a=10, min_counts_b=10, ratio_eps=1e-9, a_label="human", b_label="pig"):
        self.min_a = min_counts_a
        self.min_b = min_counts_b
        self.eps = ratio_eps
        self.a_label = a_label
        self.b_label = b_label

    def add_per_cell_metrics(self, adata, X, a_mask, b_mask):
        a_counts = np.asarray(X[:, a_mask].sum(axis=1)).ravel()
        b_counts = np.asarray(X[:, b_mask].sum(axis=1)).ravel()
        adata.obs[f"{self.a_label}_counts"] = a_counts
        adata.obs[f"{self.b_label}_counts"] = b_counts
        adata.obs[f"{self.a_label}_{self.b_label}_ratio"] = (a_counts + self.eps) / (b_counts + self.eps)
        adata.obs["dual_expressing"] = (a_counts >= self.min_a) & (b_counts >= self.min_b)
        adata.obs["single_category"] = ~adata.obs["dual_expressing"]
        return adata


def compute_basic_metrics(df: pd.DataFrame, categories) -> pd.DataFrame:
    out = {"n_cells": len(df)}
    cats = list(categories)
    for c in cats:
        out[f"n_cells_has_{c}"] = int(df.get(f"has_{c}", False).sum())
        umis = df.get(f"total_{c}_umis", 0.0)
        try:
            umis = umis.astype(float)
        except Exception:
            pass
        out[f"sum_total_{c}_umis"] = float(umis.sum())
        out[f"mean_total_{c}_umis"] = float(umis.mean())
        out[f"median_total_{c}_umis"] = float(umis.median())
        # Transcripts per category (alias for UMIs in most pipelines)
        out[f"sum_total_{c}_transcripts"] = out[f"sum_total_{c}_umis"]
        out[f"mean_total_{c}_transcripts"] = out[f"mean_total_{c}_umis"]
        out[f"median_total_{c}_transcripts"] = out[f"median_total_{c}_umis"]
        if f"{c}_genes" in df.columns:
            genes = df[f"{c}_genes"]
            try:
                genes = genes.astype(float)
            except Exception:
                pass
            out[f"sum_{c}_genes"] = float(genes.sum())
            out[f"mean_{c}_genes"] = float(genes.mean())
            out[f"median_{c}_genes"] = float(genes.median())
    if "has_multi" in df.columns:
        out["n_cells_has_multi"] = int(df["has_multi"].sum())
    return pd.DataFrame([out])
