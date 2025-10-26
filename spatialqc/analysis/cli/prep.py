"""
xenoqc.cli.prep
---------------
Commands:
    - species-counts: compute per-species UMIs & detected genes
    - compute-embedding: PCA/Neighbors/UMAP

Examples:
    $ xenoqc prep species-counts --h5ad sample.h5ad --out-h5ad sample_counts.h5ad
    $ xenoqc prep compute-embedding --h5ad sample_counts.h5ad --out-h5ad sample_emb.h5ad
"""

import typer
from pathlib import Path
from ..core.io import read_h5ad, write_h5ad
from ..prep import species, embed

app = typer.Typer()


@app.command("species-counts")
def species_counts(h5ad: Path, out_h5ad: Path = None):
    ad = read_h5ad(str(h5ad))
    res = species.add_counts(ad)
    if out_h5ad:
        write_h5ad(res.updated, str(out_h5ad))
        typer.echo(f"wrote: {out_h5ad}")


@app.command("compute-embedding")
def compute_embedding(h5ad: Path, out_h5ad: Path = None):
    ad = read_h5ad(str(h5ad))
    res = embed.compute(ad)
    if out_h5ad:
        write_h5ad(res.updated, str(out_h5ad))
        typer.echo(f"wrote: {out_h5ad}")
