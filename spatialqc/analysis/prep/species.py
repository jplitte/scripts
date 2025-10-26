"""
spatialqc.prep.categories
-------------------
Purpose:
    Compute per-category UMI and detected-gene counts and store in `adata.obs`.

Inputs:
    - adata.var['categories'] must exist with values like "human"/"pig".
Outputs:
    - obs['total_<category 1 name>_umis'], obs['total_<category 2 name>_umis']
    - obs[<category 1 name>], obs[<category 2 name>]

API:
    >>> from spatial.prep.categories import add_counts
    >>> res = add_counts(adata); ad = res.updated

CLI idea (with our Typer CLI):
    $ spatialqc prep species-counts --h5ad sample.h5ad --out-h5ad sample_counts.h5ad
"""

from anndata import AnnData
import numpy as np
import scipy.sparse as sp
from ..core.types import RunResult, FigureResult, TableResult


def add_counts(adata: AnnData, species_col: str = "category") -> RunResult:
    if species_col not in adata.var:
        raise ValueError(f"need var['{species_col}']")
    X = adata.X.tocsr() if sp.issparse(adata.X) else adata.X
    # TODO: generalize to >2 categories with free naming
    for spc in ["human", "pig"]:
        mask = adata.var[species_col].values == spc
        Ms = X[:, mask]
        if sp.issparse(Ms):
            sums = np.asarray(Ms.sum(axis=1)).ravel()
            nz = np.diff(Ms.tocsr().indptr)
        else:
            sums = Ms.sum(axis=1)
            nz = (Ms > 0).sum(axis=1)
        adata.obs[f"total_{spc}_umis"] = sums
        adata.obs[f"{spc}_genes"] = nz
    return RunResult(FigureResult([]), TableResult({}), adata)
