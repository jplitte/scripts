"""
xenoqc.deconv.destvi
--------------------
Purpose:
    Deep generative deconvolution (DestVI) using scvi-tools.

Requires:
    - reference.obs['cell_type']
    - scvi-tools installed

Outputs:
    - Table 'destvi' with per-spot proportions
    - Optional bar plot of mean proportions

API:
    >>> from xenoqc.deconv.destvi import run
    >>> res = run(spatial_adata, reference_adata, outdir=Path("out"))
"""

from anndata import AnnData
import matplotlib.pyplot as plt
from ..core.types import RunResult, FigureResult, TableResult
from ..core.plotting import savefig


def run(
    spatial: AnnData,
    reference: AnnData,
    ref_epochs: int = 200,
    spatial_epochs: int = 250,
    outdir=None,
) -> RunResult:
    try:
        import scvi
        from scvi.external import DestVI
    except Exception as e:
        raise ImportError("Install scvi-tools") from e
    if "cell_type" not in reference.obs:
        raise ValueError("reference needs obs['cell_type']")
    scvi.model.SCVI.setup_anndata(reference, labels_key="cell_type")
    ref_model = scvi.model.SCVI(reference)
    ref_model.train(max_epochs=ref_epochs)
    DestVI.setup_anndata(spatial)
    destvi = DestVI(spatial, ref_model)
    destvi.train(max_epochs=spatial_epochs)
    props = destvi.get_proportions(spatial)
    figs = []
    if outdir is not None:
        props.mean(0).sort_values(ascending=False).plot(kind="bar", figsize=(8, 4))
        figs.append(savefig(outdir, "destvi_mean_props.png"))
    return RunResult(FigureResult(figs), TableResult({"destvi": props}), spatial)
