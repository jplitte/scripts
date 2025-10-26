"""
xenoqc.cli.qc
-------------
Commands:
    - entropy: compute species entropy and write updated h5ad (optional)
    - umi-scatter, genes-hexbin, complexity: save figures to outdir
    - wordmap: cell-type text cloud

Examples:
    $ xenoqc qc entropy --h5ad sample.h5ad --out-h5ad sample_entropy.h5ad
    $ xenoqc qc umi-scatter --h5ad sample.h5ad --outdir out/
    $ xenoqc qc complexity --h5ad sample.h5ad --outdir out/
    $ xenoqc qc wordmap --h5ad sample.h5ad --outdir out/
"""

import typer
from pathlib import Path
from ..core.io import read_h5ad
from ..qc import metrics, plots, wordmap

app = typer.Typer()


@app.command()
def entropy(h5ad: Path, out_h5ad: Path = None):
    ad = read_h5ad(str(h5ad))
    res = metrics.compute_entropy(ad)
    if out_h5ad:
        ad.write(out_h5ad)
        typer.echo(f"wrote: {out_h5ad}")


@app.command("umi-scatter")
def umi_scatter(h5ad: Path, outdir: Path = Path("out")):
    ad = read_h5ad(str(h5ad))
    outdir.mkdir(parents=True, exist_ok=True)
    plots.umi_scatter(ad, color="p_human", outdir=outdir)


@app.command("genes-hexbin")
def genes_hexbin(h5ad: Path, outdir: Path = Path("out")):
    ad = read_h5ad(str(h5ad))
    outdir.mkdir(parents=True, exist_ok=True)
    plots.genes_hexbin(ad, outdir=outdir)


@app.command()
def complexity(h5ad: Path, outdir: Path = Path("out")):
    ad = read_h5ad(str(h5ad))
    metrics.add_complexity_ratios(ad)
    plots.complexity_vs_prob(ad, species="human", prob="p_human", outdir=outdir)
    plots.complexity_vs_prob(ad, species="pig", prob="p_pig", outdir=outdir)


@app.command()
def wordmap(h5ad: Path, outdir: Path = Path("out")):
    ad = read_h5ad(str(h5ad))
    outdir.mkdir(parents=True, exist_ok=True)
    wordmap.text_cloud(ad, outdir=outdir)
