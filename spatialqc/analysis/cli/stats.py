"""
xenoqc.cli.stats
----------------
Commands:
    - mixing-score: neighbor species mismatch
    - spatialde: SpatialDE runner with figure
    - cluster-entropy: entropy boxplot by cluster
    - ortholog-symmetry: human vs pig ortholog scatter

Examples:
    $ xenoqc stats spatialde --h5ad spatial.h5ad --outdir out/spatialde
    $ xenoqc stats cluster-entropy --h5ad sample.h5ad --outdir out/ --cluster-key leiden
"""

import typer
from pathlib import Path
from ..core.io import read_h5ad
from ..stats import mixing, svgenes, cluster, orthologs

app = typer.Typer()


@app.command("mixing-score")
def mixing_score(h5ad: Path):
    ad = read_h5ad(str(h5ad))
    mixing.neighbor_species_mismatch(ad)


@app.command()
def spatialde(h5ad: Path, outdir: Path = Path("out")):
    ad = read_h5ad(str(h5ad))
    outdir.mkdir(parents=True, exist_ok=True)
    svgenes.spatialde(ad, outdir=outdir)


@app.command("cluster-entropy")
def cluster_entropy(
    h5ad: Path, outdir: Path = Path("out"), cluster_key: str = "leiden"
):
    ad = read_h5ad(str(h5ad))
    outdir.mkdir(parents=True, exist_ok=True)
    cluster.entropy_by_cluster(ad, cluster=cluster_key, outdir=outdir)


@app.command("ortholog-symmetry")
def ortholog_symmetry(h5ad: Path, outdir: Path = Path("out")):
    ad = read_h5ad(str(h5ad))
    outdir.mkdir(parents=True, exist_ok=True)
    orthologs.symmetry_scatter(ad, outdir=outdir)
