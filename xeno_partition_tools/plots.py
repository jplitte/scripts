from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import scanpy as sc
import squidpy as sq


class Plotter:
    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        sc.settings.figdir = str(self.out_dir)

    def scatter_human_vs_pig(self, adata):
        fig, ax = plt.subplots()
        ax.scatter(adata.obs["human_counts"], adata.obs["pig_counts"], s=8, alpha=0.6)
        ax.set_xlabel("Total human counts per cell")
        ax.set_ylabel("Total pig counts per cell")
        ax.set_title("Human vs Pig counts per cell")
        plt.tight_layout()
        fig.savefig(self.out_dir / "scatter_human_vs_pig_counts.png", dpi=160)
        plt.close(fig)

    def ratio_hist(self, adata):
        fig, ax = plt.subplots()
        ax.hist(np.log10(adata.obs["human_pig_ratio"] + 1e-12), bins=60)
        ax.set_xlabel("log10(human/pig ratio)")
        ax.set_ylabel("Cells")
        ax.set_title("Distribution of human/pig ratio per cell")
        plt.tight_layout()
        fig.savefig(self.out_dir / "hist_ratio_human_pig.png", dpi=160)
        plt.close(fig)

    def umap_overlays(self, adata, leiden_key="Leiden"):
        sc.pl.umap(
            adata,
            color=[
                "human_counts",
                "pig_counts",
                "human_pig_ratio",
                "dual_expressing",
                leiden_key,
            ],
            vmax={
                "human_counts": float(np.percentile(adata.obs["human_counts"], 99)),
                "pig_counts": float(np.percentile(adata.obs["pig_counts"], 99)),
            },
            wspace=0.4,
            show=False,
            save=None,
        )
        plt.savefig(self.out_dir / "umap_overlays.png", dpi=180, bbox_inches="tight")
        plt.close()

    def spatial_overlays(self, adata):
        if "spatial" in adata.obsm_keys():
            sq.pl.spatial_scatter(
                adata,
                shape=None,
                color=["human_pig_ratio", "dual_expressing"],
                img=None,
                figsize=(6, 6),
                dpi=180,
                show=False,
            )
            plt.savefig(
                self.out_dir / "spatial_ratio_dual.png", dpi=180, bbox_inches="tight"
            )
            plt.close()
