from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import scipy.sparse as sp


class OrthologAnalyzer:
    def __init__(self, ratio_eps=1e-9, strict_prefix=True):
        self.eps = ratio_eps
        self.strict = strict_prefix

    def load_map(self, csv_path: Optional[Path]) -> Optional[pd.DataFrame]:
        if not csv_path or not Path(csv_path).exists():
            return None
        df = pd.read_csv(csv_path)
        cols = {c.lower(): c for c in df.columns}

        def get(k, fallback_contains=None):
            if k in cols:
                return cols[k]
            if fallback_contains:
                for c in cols:
                    if all(w in c for w in fallback_contains):
                        return cols[c]
            return None

        he = get("human_ensembl", ("human", "ensembl"))
        pe = get("pig_ensembl", ("pig", "ensembl"))
        if he is None or pe is None:
            raise ValueError(
                "Ortholog CSV must include human_ensembl and pig_ensembl columns."
            )
        out = pd.DataFrame(
            {
                "human_ensembl": df[he].astype(str),
                "pig_ensembl": df[pe].astype(str),
            }
        )
        for k in ("human_symbol", "pig_symbol"):
            c = get(k)
            if c:
                out[k] = df[c].astype(str)
        if self.strict:
            mask = out["human_ensembl"].str.upper().str.startswith("ENSG") & out[
                "pig_ensembl"
            ].str.upper().str.startswith("ENSSSCG")
            out = out[mask]
        return out.drop_duplicates()

    def summarize_pairs(self, adata, X: sp.csr_matrix, orth: pd.DataFrame):
        if orth is None or orth.empty:
            return None, None
        varnames = pd.Index(adata.var_names.astype(str))
        hidx = varnames.get_indexer(orth["human_ensembl"])
        pidx = varnames.get_indexer(orth["pig_ensembl"])
        valid = (hidx >= 0) & (pidx >= 0)
        orth = orth.loc[valid].reset_index(drop=True)
        hidx = hidx[valid]
        pidx = pidx[valid]
        if len(orth) == 0:
            return None, None

        hc = X[:, hidx].tocsr()
        pc = X[:, pidx].tocsr()
        human_sum = np.asarray(hc.sum(axis=1)).ravel()
        pig_sum = np.asarray(pc.sum(axis=1)).ravel()

        per_cell = pd.DataFrame(
            {
                "cell_id": adata.obs_names.astype(str).to_numpy(),
                "ortholog_human_sum": human_sum,
                "ortholog_pig_sum": pig_sum,
                "ortholog_ratio": (human_sum + self.eps) / (pig_sum + self.eps),
            }
        )

        # Long per-pair, per-cell table can be large; return lazy generator or small sample
        # Here we return None to avoid gigantic outputs; callers can request a subset later.
        return per_cell, None
