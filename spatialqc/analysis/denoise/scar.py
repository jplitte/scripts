"""
xenoqc.denoise.scar
-------------------
Purpose:
    Hook for scAR (ambient RNA denoising). This provides a clear error if missing and
    a placeholder to integrate your favorite configuration.

Usage:
    >>> from xenoqc.denoise.scar import run
    >>> run(adata)  # prints guidance; integrate with scAR configs as needed
"""

from anndata import AnnData
from ..core.types import RunResult, FigureResult, TableResult


def run(adata: AnnData, **kwargs) -> RunResult:
    try:
        import scar  # scarpy
    except Exception as e:
        raise ImportError("Install scarpy") from e
    print("[info] scAR denoising requires configuration; see scarpy docs.")
    return RunResult(FigureResult([]), TableResult({}), adata)
