"""
xenoqc.deconv.stereoscope
-------------------------
Purpose:
    Negative-binomial regression deconvolution (Stereoscope) via scvi-tools external.

Requires:
    - reference.obs['cell_type']
    - scvi-tools external available

Outputs:
    - Table 'stereoscope' with per-spot proportions
    - Optional bar plot of mean proportions

API:
    >>> from xenoqc.deconv.stereoscope import run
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
    spatial_epochs: int = 200,
    outdir=None,
) -> RunResult:
    try:
        from scvi.external import RNAStereoscope
    except Exception as e:
        raise ImportError("Install scvi-tools (external)") from e
    if "cell_type" not in reference.obs:
        raise ValueError("reference needs obs['cell_type']")
    RNAStereoscope.setup_anndata(reference, labels_key="cell_type")
    ref_model = RNAStereoscope(reference)
    ref_model.train(max_epochs=ref_epochs)
    RNAStereoscope.setup_anndata(spatial)
    sp_model = RNAStereoscope.from_rna_model(spatial, ref_model=ref_model)
    sp_model.train(max_epochs=spatial_epochs)
    q = sp_model.get_proportions(spatial)
    figs = []
    if outdir is not None:
        q.mean(0).sort_values(ascending=False).plot(kind="bar", figsize=(8, 4))
        figs.append(savefig(outdir, "stereoscope_mean_props.png"))
    return RunResult(FigureResult(figs), TableResult({"stereoscope": q}), spatial)
