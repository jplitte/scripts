"""
xenoqc.qc.metrics
-----------------
Purpose:
    Compute QC-style derived metrics:
      - species_entropy (from obs['p_human'], obs['p_pig'])
      - per-species complexity ratios (UMIs / detected genes)

API:
    >>> from xenoqc.qc.metrics import compute_entropy, add_complexity_ratios
    >>> compute_entropy(adata)
    >>> add_complexity_ratios(adata)

CLI:
    $ xenoqc qc entropy --h5ad sample.h5ad --out-h5ad sample_entropy.h5ad
"""

from anndata import AnnData
import numpy as np
from ..core.types import RunResult, FigureResult, TableResult
from ..core.utils import ensure_cols


def compute_entropy(adata: AnnData, cols=("p_human", "p_pig")) -> RunResult:
    if ensure_cols(adata.obs, list(cols)):
        return RunResult(FigureResult([]), TableResult({}), adata)
    P = np.clip(adata.obs.loc[:, cols].to_numpy(float), 1e-12, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    H = -(P * np.log(P)).sum(axis=1)
    adata.obs["species_entropy"] = H
    return RunResult(FigureResult([]), TableResult({}), adata)


def add_complexity_ratios(adata: AnnData) -> RunResult:
    for spc in ["human", "pig"]:
        ucol = f"total_{spc}_umis"
        gcol = f"{spc}_genes"
        if ucol in adata.obs and gcol in adata.obs:
            u = adata.obs[ucol].to_numpy(float)
            g = np.maximum(adata.obs[gcol].to_numpy(float), 1.0)
            adata.obs[f"{spc}_umi_per_gene"] = u / g
    return RunResult(FigureResult([]), TableResult({}), adata)
