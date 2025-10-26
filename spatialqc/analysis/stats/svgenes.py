"""
xenoqc.stats.svgenes
--------------------
Purpose:
    Spatially variable gene detection using SpatialDE (Python).

Requires:
    - obsm['spatial'] or obs[['x','y']]

Outputs:
    - Table 'spatialde' with results; optional volcano figure if outdir provided.

API:
    >>> from xenoqc.stats.svgenes import spatialde
    >>> res = spatialde(adata, outdir=Path("out")); res.tables['spatialde'].head()

CLI:
    $ xenoqc stats spatialde --h5ad spatial.h5ad --outdir out/spatialde
"""

import pandas as pd
import numpy as np
import scanpy as sc
from anndata import AnnData
from ..core.types import RunResult, FigureResult, TableResult
from ..core.plotting import savefig


def spatialde(adata: AnnData, outdir=None) -> RunResult:
    try:
        import spatialde as sde
    except Exception as e:
        raise ImportError("Install spatialde") from e
    # coordinates
    if "spatial" in adata.obsm:
        coords = pd.DataFrame(
            adata.obsm["spatial"], columns=["x", "y"], index=adata.obs_names
        )
    elif all(k in adata.obs for k in ["x", "y"]):
        coords = adata.obs[["x", "y"]].copy()
    else:
        raise ValueError("need obsm['spatial'] or obs['x','y']")
    adp = adata.copy()
    sc.pp.normalize_total(adp, target_sum=1e4)
    sc.pp.log1p(adp)
    expr = pd.DataFrame(
        adp.X.A if hasattr(adp.X, "A") else adp.X,
        index=adp.obs_names,
        columns=adp.var_names,
    )
    res = sde.run(coords, expr)
    figs = []
    if outdir is not None:
        import matplotlib.pyplot as plt

        q = -np.log10(res["qval"].clip(1e-300))
        plt.figure(figsize=(6, 4))
        plt.scatter(res["l"], q, s=3, alpha=0.4)
        figs.append(savefig(outdir, "spatialde_volcano.png"))
    return RunResult(FigureResult(figs), TableResult({"spatialde": res}), adp)
