"""
xenoqc.stats.cluster
--------------------
Purpose:
    Summarize species entropy by clusters (e.g., obs['leiden']) as a boxplot.

Requires:
    - obs['species_entropy'] computed beforehand
    - cluster key present (default 'leiden')

API:
    >>> from xenoqc.stats.cluster import entropy_by_cluster
    >>> res = entropy_by_cluster(adata, cluster="leiden", outdir=Path("out"))
"""

import matplotlib.pyplot as plt
from anndata import AnnData
from ..core.types import RunResult, FigureResult, TableResult
from ..core.plotting import savefig


def entropy_by_cluster(
    adata: AnnData, cluster: str = "leiden", outdir=None
) -> RunResult:
    if "species_entropy" not in adata.obs:
        raise ValueError("compute species_entropy first")
    if cluster not in adata.obs:
        raise ValueError(f"need obs['{cluster}']")
    df = adata.obs[[cluster, "species_entropy"]]
    ax = df.boxplot(by=cluster, column="species_entropy", rot=45, figsize=(10, 4))
    plt.suptitle("")
    plt.title(f"Species entropy by {cluster}")
    figs = []
    if outdir is not None:
        figs.append(savefig(outdir, "cluster_entropy.png"))
    return RunResult(FigureResult(figs), TableResult({}), adata)
