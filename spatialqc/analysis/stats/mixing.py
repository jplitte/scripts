"""
xenoqc.stats.mixing
-------------------
Purpose:
    Compute per-cell neighborhood species mixing (fraction of neighbors with different hard species).

Requires:
    - obs['p_human'], obs['p_pig']
    - neighbors graph (will be computed if missing)

API:
    >>> from xenoqc.stats.mixing import neighbor_species_mismatch
    >>> res = neighbor_species_mismatch(adata); ad = res.updated; ad.obs['species_mixing'].head()
"""

import numpy as np
import scanpy as sc
from anndata import AnnData
from ..core.types import RunResult, FigureResult, TableResult


def neighbor_species_mismatch(adata: AnnData) -> RunResult:
    if "neighbors" not in adata.uns or "connectivities" not in adata.obsp:
        sc.pp.neighbors(
            adata, n_neighbors=15, use_rep="X_pca" if "X_pca" in adata.obsm else None
        )
    C = adata.obsp["connectivities"].tocsr()
    ph = adata.obs["p_human"].to_numpy(float)
    pp = adata.obs["p_pig"].to_numpy(float)
    hard = (ph > pp).astype(int)
    indptr, idx = C.indptr, C.indices
    mm = []
    for i in range(C.shape[0]):
        nb = idx[indptr[i] : indptr[i + 1]]
        mm.append((hard[nb] != hard[i]).mean() if len(nb) > 0 else 0.0)
    adata.obs["species_mixing"] = mm
    return RunResult(FigureResult([]), TableResult({}), adata)
