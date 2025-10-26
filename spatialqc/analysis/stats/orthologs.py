"""
xenoqc.stats.orthologs
----------------------
Purpose:
    Ortholog symmetry check: mean human vs pig expression over ortholog pairs (per cell).

Requires:
    - var['species'] in {'human','pig'}
    - var['ortholog_id'] mapping human/pig genes into pairs/groups

Output:
    - Scatter figure (optional) and updated AnnData passthrough.

API:
    >>> from xenoqc.stats.orthologs import symmetry_scatter
    >>> symmetry_scatter(adata, outdir=Path("out"))
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
from anndata import AnnData
from ..core.types import RunResult, FigureResult, TableResult
from ..core.plotting import savefig


def symmetry_scatter(adata: AnnData, outdir=None) -> RunResult:
    if "species" not in adata.var or "ortholog_id" not in adata.var:
        raise ValueError("need var['species'] and var['ortholog_id']")
    human_mask = adata.var["species"].values == "human"
    pig_mask = adata.var["species"].values == "pig"
    df = pd.DataFrame(
        {
            "ortholog_id": adata.var["ortholog_id"].astype(str),
            "is_human": human_mask,
            "is_pig": pig_mask,
        },
        index=adata.var_names,
    )
    h = df[df.is_human]
    p = df[df.is_pig]
    common = np.intersect1d(h["ortholog_id"].values, p["ortholog_id"].values)
    h_keep = h[h.ortholog_id.isin(common)]
    p_keep = p[p.ortholog_id.isin(common)]
    X = adata.X.tocsr() if sp.issparse(adata.X) else adata.X
    H = X[:, adata.var_names.get_indexer(h_keep.index)]
    P = X[:, adata.var_names.get_indexer(p_keep.index)]
    he = np.asarray(H.mean(axis=1)).ravel()
    pe = np.asarray(P.mean(axis=1)).ravel()
    plt.figure(figsize=(5, 5))
    plt.scatter(np.log1p(pe), np.log1p(he), s=3, alpha=0.3)
    plt.xlabel("log1p(mean pig ortholog expr)")
    plt.ylabel("log1p(mean human ortholog expr)")
    plt.title("Ortholog expression symmetry")
    figs = []
    if outdir is not None:
        figs.append(savefig(outdir, "ortholog_symmetry.png"))
    return RunResult(FigureResult(figs), TableResult({}), adata)
