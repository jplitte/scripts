"""
xenoqc.cli.deconv
-----------------
Commands:
    - c2l: cell2location
    - destvi-run: DestVI
    - stereoscope-run: Stereoscope

Examples:
    $ xenoqc deconv c2l --h5ad spatial.h5ad --ref-h5ad scrna.h5ad --outdir out/c2l
"""

import typer
from pathlib import Path
from ..core.io import read_h5ad
from ..deconv import cell2location, destvi, stereoscope

app = typer.Typer()


@app.command("c2l")
def c2l(h5ad: Path, ref_h5ad: Path, outdir: Path = Path("out")):
    ad = read_h5ad(str(h5ad))
    ref = read_h5ad(str(ref_h5ad))
    outdir.mkdir(parents=True, exist_ok=True)
    cell2location.run(ad, ref, outdir=outdir)


@app.command("destvi-run")
def destvi_run(h5ad: Path, ref_h5ad: Path, outdir: Path = Path("out")):
    ad = read_h5ad(str(h5ad))
    ref = read_h5ad(str(ref_h5ad))
    outdir.mkdir(parents=True, exist_ok=True)
    destvi.run(ad, ref, outdir=outdir)


@app.command("stereoscope-run")
def stereoscope_run(h5ad: Path, ref_h5ad: Path, outdir: Path = Path("out")):
    ad = read_h5ad(str(h5ad))
    ref = read_h5ad(str(ref_h5ad))
    outdir.mkdir(parents=True, exist_ok=True)
    stereoscope.run(ad, ref, outdir=outdir)
