"""
xenoqc.qc.wordmap
-----------------
Purpose:
    “Wordmap”/text-cloud for cell types:
      - position by UMAP/PCA centroid
      - size by average assignment confidence
      - color by broad cell-type group (naive heuristic or user map)

Inputs:
    - obsm['celltype_probs'] as a pandas DataFrame with columns = fine cell types
    - obs['best_cell_type'] (optional; will be inferred if missing)

API:
    >>> from xenoqc.qc.wordmap import text_cloud
    >>> text_cloud(adata, probs_key="celltype_probs", outdir=Path("out"))

CLI:
    $ xenoqc qc wordmap --h5ad sample.h5ad --outdir out/
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from ..core.types import RunResult, FigureResult, TableResult
from ..core.plotting import savefig


def text_cloud(
    adata,
    probs_key: str = "celltype_probs",
    assign_col: str = "best_cell_type",
    mode: str = "global_mean",
    min_cells: int = 30,
    min_font: int = 10,
    max_font: int = 60,
    alpha: float = 0.9,
    seed: int = 0,
    outdir: Path | None = None,
) -> RunResult:
    P = adata.obsm.get(probs_key, None)
    if P is None:
        raise ValueError(f"need obsm['{probs_key}'] as a DataFrame")
    if assign_col not in adata.obs:
        celltypes = list(P.columns)
        argmax = np.asarray(P.values).argmax(axis=1)
        adata.obs[assign_col] = [celltypes[i] for i in argmax]
    if "X_umap" in adata.obsm:
        X2 = adata.obsm["X_umap"]
        xlab, ylab = "UMAP-1", "UMAP-2"
    elif "X_pca" in adata.obsm:
        X2 = adata.obsm["X_pca"][:, :2]
        xlab, ylab = "PC1", "PC2"
    else:
        raise ValueError("need X_umap or X_pca")
    df = adata.obs.copy()
    df["_x"] = np.asarray(X2)[:, 0]
    df["_y"] = np.asarray(X2)[:, 1]
    celltypes = list(P.columns)
    sizes, counts = {}, {}
    for ct in celltypes:
        p_ct = P[ct].to_numpy(float)
        if mode == "assigned_mean":
            m = (adata.obs[assign_col] == ct).to_numpy()
            sizes[ct] = p_ct[m].mean() if m.any() else 0.0
            counts[ct] = int(m.sum())
        else:
            sizes[ct] = p_ct.mean()
            counts[ct] = int((adata.obs[assign_col] == ct).sum())
    keep = [ct for ct in celltypes if counts.get(ct, 0) >= min_cells and sizes[ct] > 0]
    vals = np.array([sizes[ct] for ct in keep]) if keep else np.array([0.0])
    if vals.max() == vals.min():
        scaled = np.full_like(vals, (min_font + max_font) / 2.0)
    else:
        scaled = min_font + (vals - vals.min()) / (vals.max() - vals.min()) * (
            max_font - min_font
        )
    rng = np.random.default_rng(seed)
    # naive broad colors
    bmap = {ct: ct.split("/")[0].split()[0] for ct in keep}
    btypes = sorted({bmap.get(ct, "other") for ct in keep})
    cmap = plt.get_cmap("tab20")
    pal = {bt: cmap(i / max(1, len(btypes))) for i, bt in enumerate(btypes)}
    colors = [pal.get(bmap.get(ct, "other"), "gray") for ct in keep]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(df["_x"], df["_y"], s=2, alpha=0.05, color="k")
    for ct, fs, col in zip(keep, scaled, colors):
        m = (adata.obs[assign_col] == ct).to_numpy()
        if m.any():
            x = float(df.loc[m, "_x"].mean())
            y = float(df.loc[m, "_y"].mean())
        else:
            w = P[ct].to_numpy(float)
            w = w / (w.sum() + 1e-12)
            x = float((w * df["_x"].to_numpy()).sum())
            y = float((w * df["_y"].to_numpy()).sum())
        x += rng.normal(0, 0.01)
        y += rng.normal(0, 0.01)
        ax.text(
            x,
            y,
            ct,
            fontsize=float(fs),
            color=col,
            alpha=alpha,
            ha="center",
            va="center",
        )
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(f"Cell-type wordmap (size={mode.replace('_', ' ')})")
    figs = []
    if outdir is not None:
        figs.append(savefig(outdir, "wordmap.png"))
    return RunResult(FigureResult(figs), TableResult({}), adata)
