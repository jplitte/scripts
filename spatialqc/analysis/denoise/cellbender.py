"""
xenoqc.denoise.cellbender
-------------------------
Purpose:
    Provide guidance to run CellBender (Python CLI) and import results later.

Usage:
    >>> from xenoqc.denoise.cellbender import guide
    >>> guide()
"""

from ..core.types import RunResult, FigureResult, TableResult


def guide():
    print(
        """CellBender (Python CLI) example:
cellbender remove-background --input raw_feature_bc_matrix.h5 --output cb_out.h5 --cuda
Then import results back into AnnData as needed (outside of this helper)."""
    )
    return RunResult(FigureResult([]), TableResult({}), None)
