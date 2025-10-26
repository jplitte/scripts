import numpy as np
import pandas as pd
import scipy.sparse as sp


class MetricsComputer:
    def __init__(self, min_counts_human=10, min_counts_pig=10, ratio_eps=1e-9):
        self.min_h = min_counts_human
        self.min_p = min_counts_pig
        self.eps = ratio_eps

    def add_per_cell_metrics(self, adata, X, human_mask, pig_mask):
        human_counts = np.asarray(X[:, human_mask].sum(axis=1)).ravel()
        pig_counts = np.asarray(X[:, pig_mask].sum(axis=1)).ravel()
        adata.obs["human_counts"] = human_counts
        adata.obs["pig_counts"] = pig_counts
        adata.obs["human_pig_ratio"] = (human_counts + self.eps) / (
            pig_counts + self.eps
        )
        adata.obs["dual_expressing"] = (human_counts >= self.min_h) & (
            pig_counts >= self.min_p
        )
        adata.obs["single_species"] = ~adata.obs["dual_expressing"]
        return adata
