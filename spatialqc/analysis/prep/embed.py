"""
spatialqc.prep.embed
-----------------
Purpose:
    Produce a basic embedding pipeline:
      total-count normalize → log1p → HVGs → scale → PCA → neighbors → UMAP.

Outputs:
    - adata.obsm['X_pca'], adata.obsm['X_umap'], adata.uns/obsp neighbors structures

API:
    >>> from spatialqc.prep.embed import compute
    >>> res = compute(adata, n_pcs=30, neighbors=15); ad = res.updated

CLI:
    $ xenoqc prep compute-embedding --h5ad sample.h5ad --out-h5ad sample_emb.h5ad
"""

from anndata import AnnData
import scanpy as sc
from ..core.types import RunResult, FigureResult, TableResult


def compute(
    adata: AnnData, n_pcs: int = 30, neighbors: int = 15, force: bool = False
) -> RunResult:
    if "X_umap" in adata.obsm and not force:
        return RunResult(FigureResult([]), TableResult({}), adata)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=3000, subset=True)
    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, n_comps=n_pcs, svd_solver="arpack")
    sc.pp.neighbors(adata, n_neighbors=neighbors, n_pcs=n_pcs)
    sc.tl.umap(adata)
    return RunResult(FigureResult([]), TableResult({}), adata)
