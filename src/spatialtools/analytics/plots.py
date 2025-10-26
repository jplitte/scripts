from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import get_cmap
from pathlib import Path
import scanpy as sc
import squidpy as sq


class Plotter:
    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        sc.settings.figdir = str(self.out_dir)

    def scatter_two_categories(self, df, x_key: str, y_key: str, log10=False, fname: str | None = None):
        x = df[x_key].to_numpy()
        y = df[y_key].to_numpy()
        if log10:
            x = np.log10(x + 1.0)
            y = np.log10(y + 1.0)
        fig, ax = plt.subplots()
        ax.scatter(x, y, s=8, alpha=0.6)
        ax.set_xlabel(x_key + (" (log10)" if log10 else ""))
        ax.set_ylabel(y_key + (" (log10)" if log10 else ""))
        ax.set_title(f"{y_key} vs {x_key} per cell")
        plt.tight_layout()
        out = self.out_dir / (fname or f"scatter_{y_key}_vs_{x_key}.png")
        fig.savefig(out, dpi=160)
        plt.close(fig)

    def ratio_hist(self, adata, ratio_key: str, fname: str = "hist_ratio.png"):
        fig, ax = plt.subplots()
        ax.hist(np.log10(adata.obs[ratio_key] + 1e-12), bins=60)
        ax.set_xlabel(f"log10({ratio_key})")
        ax.set_ylabel("Cells")
        ax.set_title(f"Distribution of {ratio_key}")
        plt.tight_layout()
        fig.savefig(self.out_dir / fname, dpi=160)
        plt.close(fig)

    def umap_overlays(self, adata, keys, vmax_keys=None, fname: str = "umap_overlays.png", leiden_key: str | None = None):
        vmax = None
        if vmax_keys:
            vmax = {k: float(np.percentile(adata.obs[k], 99)) for k in vmax_keys if k in adata.obs}
        sc.pl.umap(
            adata,
            color=keys + ([leiden_key] if (leiden_key and leiden_key in adata.obs) else []),
            vmax=vmax,
            wspace=0.4,
            show=False,
            save=None,
        )
        plt.savefig(self.out_dir / fname, dpi=180, bbox_inches="tight")
        plt.close()

    def spatial_overlays(self, adata, keys=("human_pig_ratio", "dual_expressing"), fname: str = "spatial_overlays.png"):
        if "spatial" in adata.obsm_keys():
            sq.pl.spatial_scatter(
                adata,
                shape=None,
                color=list(keys),
                img=None,
                figsize=(6, 6),
                dpi=180,
                show=False,
            )
            plt.savefig(self.out_dir / fname, dpi=180, bbox_inches="tight")
            plt.close()


"""
Text 'wordmap' of cell types:
    - position: centroid of cells (UMAP if present, else PCA)
    - size: mean probability for that cell type (mode='global_mean' across all cells,
            or mode='assigned_mean' among cells assigned to that type)
    - color: broad lineage/category (via broad_map); auto-colors if not provided
Requires:
    - adata.obsm[probs_key]: 2D (n_cells x n_celltypes) with columns for cell-type names.
    - adata.obsm['X_umap'] or adata.obsm['X_pca'] for positioning.

MINIMAL EXAMPLE USAGE:
Build probs in obsm (example)

data.obsm["celltype_probs"] = pd.DataFrame(P, columns=["CD4 T", "CD8 T", "B cell", "Endothelial"], index=adata.obs_names)

adata.obs["best_cell_type"] = adata.obsm["celltype_probs"].idxmax(1)

broad = {
    "CD4 T": "immune", "CD8 T": "immune", "B cell": "immune",
    "Endothelial": "endothelial", "Fibroblast": "stromal",
    "Epithelial": "epithelial",
}
""
plot_celltype_wordmap(
    adata,
    probs_key="celltype_probs",
    assign_col="best_cell_type",
    broad_map=broad,
    mode="global_mean",
)
"""


def plot_celltype_wordmap(
    adata,
    probs_key: str = "celltype_probs",  # adata.obsm key: DataFrame-like, columns = cell types
    assign_col: str = "best_cell_type",  # per-cell hard call (argmax). If missing, derived from probs.
    broad_map: dict
    | None = None,  # dict: cell_type -> broad_type (e.g., "T cell" -> "immune")
    palette: dict | None = None,  # dict: broad_type -> color (hex or named)
    mode: str = "global_mean",  # "global_mean" or "assigned_mean"
    min_font: int = 10,
    max_font: int = 60,  # font size bounds
    min_cells: int = 30,  # hide tiny categories (fewer assigned cells)
    alpha: float = 0.9,  # text alpha
    seed: int = 0,
):
    try:
        from adjustText import adjust_text

        _has_adjust = True
    except Exception:
        _has_adjust = False
        print(
            "[xeno_qc] install 'adjustText' for nicer label placement: pip install adjustText"
        )

    rng = np.random.default_rng(seed)

    # ---- probabilities matrix
    if probs_key not in adata.obsm:
        raise ValueError(
            f"[xeno_qc] Expected adata.obsm['{probs_key}'] with per-cell probabilities."
        )
    P = adata.obsm[probs_key]
    if isinstance(P, np.ndarray):
        raise ValueError(
            "[xeno_qc] adata.obsm['{probs_key}'] must be a pandas DataFrame with named columns (cell types)."
        )
    celltypes = list(P.columns)

    # ---- obtain hard assignments if missing
    if assign_col not in adata.obs:
        argmax_idx = np.asarray(P.values).argmax(axis=1)
        adata.obs[assign_col] = [celltypes[i] for i in argmax_idx]

    # ---- coordinates (UMAP -> PCA fallback)
    if "X_umap" in adata.obsm:
        X2 = adata.obsm["X_umap"]
    elif "X_pca" in adata.obsm:
        X2 = adata.obsm["X_pca"][:, :2]
        print("[xeno_qc] Using first two PCA components for layout (no UMAP found).")
    else:
        raise ValueError(
            "[xeno_qc] Need 'X_umap' or 'X_pca' in adata.obsm for positioning."
        )

    df = adata.obs.copy()
    df["_x"] = np.asarray(X2)[:, 0]
    df["_y"] = np.asarray(X2)[:, 1]

    # ---- compute size metric per cell type
    sizes = {}
    counts_assigned = {}
    for ct in celltypes:
        p_ct = P[ct].to_numpy(float)
        if mode == "assigned_mean":
            mask = (adata.obs[assign_col] == ct).to_numpy()
            val = p_ct[mask].mean() if mask.any() else 0.0
            counts_assigned[ct] = int(mask.sum())
        elif mode == "global_mean":
            val = p_ct.mean()
            # also track assigned counts for filtering
            counts_assigned[ct] = int((adata.obs[assign_col] == ct).sum())
        else:
            raise ValueError("mode must be 'global_mean' or 'assigned_mean'")
        sizes[ct] = float(val)

    # filter sparse types to reduce clutter
    keep = [
        ct
        for ct in celltypes
        if counts_assigned.get(ct, 0) >= min_cells and sizes[ct] > 0
    ]
    if not keep:
        print("[xeno_qc] No cell types pass filtering; consider lowering 'min_cells'.")
        return

    # ---- normalize sizes to font range
    vals = np.array([sizes[ct] for ct in keep])
    if vals.max() == vals.min():
        scaled = np.full_like(vals, (min_font + max_font) / 2.0)
    else:
        scaled = min_font + (vals - vals.min()) / (vals.max() - vals.min()) * (
            max_font - min_font
        )

    # ---- centroids at assigned cells
    centroids = {}
    for ct in keep:
        m = (adata.obs[assign_col] == ct).to_numpy()
        x = df.loc[m, "_x"].to_numpy()
        y = df.loc[m, "_y"].to_numpy()
        if len(x) == 0:
            # fallback: weighted centroid using probabilities
            w = P[ct].to_numpy(float)
            w = w / (w.sum() + 1e-12)
            cx = float((w * df["_x"].to_numpy()).sum())
            cy = float((w * df["_y"].to_numpy()).sum())
        else:
            cx, cy = float(x.mean()), float(y.mean())
        centroids[ct] = (cx, cy)

    # ---- colors by broad type
    if broad_map is None:
        # auto-map: infer broad type as first token before space/‘/’ for a crude default
        broad_map = {ct: ct.split("/")[0].split()[0] for ct in keep}
    broad_types = sorted({broad_map.get(ct, "other") for ct in keep})

    if palette is None:
        # assign distinct colors across broad types
        cmap = get_cmap("tab20")
        palette = {
            bt: cmap(i / max(1, len(broad_types))) for i, bt in enumerate(broad_types)
        }

    colors = [palette.get(broad_map.get(ct, "other"), "gray") for ct in keep]

    # ---- plot
    fig, ax = plt.subplots(figsize=(8, 6))
    # faint background of all cells for context
    ax.scatter(df["_x"], df["_y"], s=2, alpha=0.05, color="k")

    texts = []
    for ct, fs, col in zip(keep, scaled, colors):
        x, y = centroids[ct]
        # small random jitter to reduce perfect overlap of close centroids
        x += rng.normal(0, 0.01)
        y += rng.normal(0, 0.01)
        t = ax.text(
            x,
            y,
            ct,
            fontsize=float(fs),
            color=col,
            alpha=alpha,
            ha="center",
            va="center",
        )
        texts.append(t)

    if _has_adjust:
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", lw=0.5, alpha=0.3))

    # legend for broad types
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=palette[bt],
            label=bt,
            markersize=8,
        )
        for bt in broad_types
    ]
    ax.legend(handles=handles, title="Broad type", loc="best", frameon=False)

    ax.set_title(f"Cell-type text map (size = {mode.replace('_', ' ')})")
    ax.set_xlabel("UMAP-1" if "X_umap" in adata.obsm else "PC1")
    ax.set_ylabel("UMAP-2" if "X_umap" in adata.obsm else "PC2")
    plt.tight_layout()
