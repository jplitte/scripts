"""
xenoqc.deconv.cell2location
---------------------------
Purpose:
    Bayesian deconvolution (cell2location) from scRNA reference to spatial.

Requires:
    - reference.obs['cell_type'] label
    - cell2location installed

Outputs:
    - Table 'cell2location' with estimated abundances (q05)
    - Optional bar plot of mean abundance per cell type

API:
    >>> from xenoqc.deconv.cell2location import run
    >>> res = run(spatial_adata, reference_adata, outdir=Path("out"))
"""

from anndata import AnnData
import pandas as pd
from ..core.types import RunResult, FigureResult, TableResult
from ..core.plotting import savefig
import matplotlib.pyplot as plt


def run(
    spatial: AnnData,
    reference: AnnData,
    ref_epochs: int = 300,
    spatial_epochs: int = 300,
    n_cells_per_loc: int = 30,
    outdir=None,
) -> RunResult:
    try:
        import cell2location as c2l
    except Exception as e:
        raise ImportError("Install cell2location") from e
    if "cell_type" not in reference.obs:
        raise ValueError("reference needs obs['cell_type']")
    c2l.models.RegressionModel.setup_anndata(reference, labels_key="cell_type")
    mod_ref = c2l.models.RegressionModel(reference)
    mod_ref.train(max_epochs=ref_epochs)
    reference = mod_ref.export_posterior(
        reference, sample_kwargs={"num_samples": 1000, "batch_size": 2500}
    )
    W = mod_ref.varm["means_per_cluster_mu_fg"]
    c2l.models.Cell2location.setup_anndata(spatial, batch_key=None)
    mod_sp = c2l.models.Cell2location(
        spatial, cell_state_df=W, N_cells_per_location=n_cells_per_loc
    )
    mod_sp.train(max_epochs=spatial_epochs)
    spatial = mod_sp.export_posterior(
        spatial, sample_kwargs={"num_samples": 1000, "batch_size": 2500}
    )
    post = pd.DataFrame(
        spatial.obsm["q05_cell_abundance_w_sf"],
        index=spatial.obs_names,
        columns=W.index,
    )
    figs = []
    if outdir is not None:
        post.mean(0).sort_values(ascending=False).plot(kind="bar", figsize=(8, 4))
        figs.append(savefig(outdir, "cell2location_mean_abundance.png"))
    return RunResult(FigureResult(figs), TableResult({"cell2location": post}), spatial)
