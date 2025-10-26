"""
xenoqc.cli.denoise
------------------
Commands:
    - cellbender-help: print guidance for running CellBender
    - scar-run: placeholder hook to run scAR (requires configuration)

Examples:
    $ xenoqc denoise cellbender-help
    $ xenoqc denoise scar-run --h5ad sample.h5ad
"""

import typer
from pathlib import Path
from ..core.io import read_h5ad
from ..denoise import cellbender, scar

app = typer.Typer()


@app.command("cellbender-help")
def cellbender_help():
    cellbender.guide()


@app.command("scar-run")
def scar_run(h5ad: Path):
    ad = read_h5ad(str(h5ad))
    scar.run(ad)
