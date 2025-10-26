from __future__ import annotations

import scanpy as sc
import pandas as pd


class DEGAnalyzer:
    def __init__(self, n_top_plot_genes=30):
        self.n_top = n_top_plot_genes

    def dual_vs_single(self, adata, gene_mask, label, out_csv):
        a = adata[:, gene_mask].copy()
        a.obs["grp"] = a.obs["dual_expressing"].map({True: "dual", False: "single"})
        sc.tl.rank_genes_groups(
            a,
            groupby="grp",
            groups=["dual"],
            reference="single",
            method="wilcoxon",
            n_genes=a.n_vars,
        )
        df = sc.get.rank_genes_groups_df(a, group="dual")
        df["category_space"] = label
        df.to_csv(out_csv, index=False)
        return df

    def dual_only_by_cluster(self, adata, gene_mask, cluster_key, out_dir):
        res = {}
        dual = adata[adata.obs["dual_expressing"]].copy()
        if dual.n_obs == 0 or cluster_key not in dual.obs:
            return res
        dual.obs[cluster_key] = dual.obs[cluster_key].astype(str)
        for cl in sorted(dual.obs[cluster_key].unique()):
            d_cl = dual[:, gene_mask].copy()
            d_cl.obs["grp"] = (d_cl.obs[cluster_key] == cl).map({True: cl, False: "other"})
            sc.tl.rank_genes_groups(
                d_cl,
                groupby="grp",
                groups=[cl],
                reference="other",
                method="wilcoxon",
                n_genes=d_cl.n_vars,
            )
            df = sc.get.rank_genes_groups_df(d_cl, group=cl)
            df.to_csv(out_dir / f"deg_dual_only_by_cluster_{cl}.csv", index=False)
            res[cl] = df
        return res
