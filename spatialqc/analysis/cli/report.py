"""
xenoqc.cli.report
-----------------
Command:
    - build: stitch all PNGs in an outdir into an HTML report.

Example:
    $ xenoqc report build --outdir out/
"""

import typer
from pathlib import Path
from ..reports.html import stitch

app = typer.Typer()


@app.command("build")
def build(outdir: Path = Path("out")):
    figs = list(outdir.glob("*.png"))
    fp = stitch(outdir, figs)
    typer.echo(f"report: {fp}")
