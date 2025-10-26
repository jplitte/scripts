"""
xenoqc.qc.plots
---------------
Purpose:
    Ready-made QC visuals:
      - umi_scatter: log10 pig vs human UMIs (colored by a column)
      - genes_hexbin: pig vs human detected genes (hexbin)
      - complexity_vs_prob: log10(UMI/gene) vs species probability

API:
    >>> from xenoqc.qc.plots import umi_scatter, genes_hexbin, complexity_vs_prob
    >>> umi_scatter(adata, color="p_human", outdir=Path("out"))
    >>> genes_hexbin(adata, outdir=Path("out"))
    >>> complexity_vs_prob(adata, species="human", prob="p_human", outdir=Path("out"))

CLI:
    $ xenoqc qc umi-scatter --h5ad sample.h5ad --outdir out/
    $ xenoqc qc genes-hexbin --h5ad sample.h5ad --outdir out/
    $ xenoqc qc complexity --h5ad sample.h5ad --outdir out/
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from anndata import AnnData
from ..core.plotting import savefig
from ..core.types import RunResult, FigureResult, TableResult


def umi_scatter(
    adata: AnnData, color: str = None, outdir: Path | None = None
) -> RunResult:
    x = adata.obs.get("total_pig_umis")
    y = adata.obs.get("total_human_umis")
    if x is None or y is None:
        raise ValueError("Need 'total_pig_umis' and 'total_human_umis' in obs")
    plt.figure(figsize=(5, 5))
    c = adata.obs[color] if (color and color in adata.obs) else None
    sc1 = plt.scatter(np.log10(x + 1), np.log10(y + 1), s=4, c=c, alpha=0.7)
    plt.xlabel("log10(pig UMIs+1)")
    plt.ylabel("log10(human UMIs+1)")
    plt.title("UMI scatter")
    if c is not None:
        cb = plt.colorbar(sc1)
        cb.set_label(color)
    figs = []
    if outdir is not None:
        figs.append(savefig(outdir, "umi_scatter.png"))
    return RunResult(FigureResult(figs), TableResult({}), adata)


def genes_hexbin(adata: AnnData, outdir: Path | None = None) -> RunResult:
    x = adata.obs.get("pig_genes")
    y = adata.obs.get("human_genes")
    if x is None or y is None:
        raise ValueError("Need 'pig_genes' and 'human_genes' in obs")
    plt.figure(figsize=(5, 5))
    hb = plt.hexbin(x, y, gridsize=50, bins="log")
    plt.xlabel("Pig detected genes")
    plt.ylabel("Human detected genes")
    plt.title("Detected genes (hexbin)")
    plt.colorbar(hb, label="log10(count)")
    figs = []
    if outdir is not None:
        figs.append(savefig(outdir, "genes_hexbin.png"))
    return RunResult(FigureResult(figs), TableResult({}), adata)


def complexity_vs_prob(
    adata: AnnData,
    species: str = "human",
    prob: str = "p_human",
    outdir: Path | None = None,
) -> RunResult:
    ratio = adata.obs.get(f"{species}_umi_per_gene")
    p = adata.obs.get(prob)
    if ratio is None or p is None:
        raise ValueError("Missing ratio or probability columns")
    plt.figure(figsize=(5, 4))
    plt.scatter(p, np.log10(ratio + 1.0), s=4, alpha=0.6)
    plt.xlabel(prob)
    plt.ylabel(f"log10({species}_UMI/gene+1)")
    plt.title(f"Complexity vs {prob}")
    figs = []
    if outdir is not None:
        figs.append(savefig(outdir, f"complexity_{species}.png"))
    return RunResult(FigureResult(figs), TableResult({}), adata)
