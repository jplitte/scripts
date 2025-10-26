from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


class ClusterEnrichment:
    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)

    def dual_vs_single(self, adata, cluster_key="Leiden") -> pd.DataFrame:
        if cluster_key not in adata.obs:
            return pd.DataFrame()
        df = adata.obs[[cluster_key, "dual_expressing"]].copy()
        clusters = sorted(df[cluster_key].astype(str).unique())
        rows = []
        for c in clusters:
            in_c = df[cluster_key].astype(str) == c
            dual_in = int((in_c & df["dual_expressing"]).sum())
            single_in = int((in_c & (~df["dual_expressing"])).sum())
            dual_out = int((~in_c & df["dual_expressing"]).sum())
            single_out = int((~in_c & (~df["dual_expressing"])).sum())
            table = np.array([[dual_in, single_in], [dual_out, single_out]])
            if (table == 0).any():
                table = table + 0.5
            odds, p = fisher_exact(table, alternative="two-sided")
            rows.append(
                {
                    "cluster": c,
                    "dual_in": dual_in,
                    "single_in": single_in,
                    "dual_out": dual_out,
                    "single_out": single_out,
                    "odds_ratio": odds,
                    "p_value": p,
                }
            )
        res = pd.DataFrame(rows).sort_values("p_value")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        res.to_csv(self.out_dir / "cluster_enrichment_dual_vs_single.csv", index=False)
        return res
