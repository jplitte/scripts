"""
spatialqc.core.plotting
--------------------
Purpose:
    Centralized `savefig` helper to write matplotlib figures with consistent settings.

Examples:
    >>> from spatialqc.core.plotting import savefig
    >>> p = savefig(Path("out"), "plot.png")
"""

from pathlib import Path
import matplotlib.pyplot as plt


def savefig(outdir: Path, name: str, tight: bool = True) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    if tight:
        plt.tight_layout()
    p = outdir / name
    plt.savefig(p, dpi=300)
    return p
