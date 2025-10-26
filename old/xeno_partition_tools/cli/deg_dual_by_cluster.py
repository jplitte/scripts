from pathlib import Path
import argparse
import scanpy as sc
from xeno_partition_tools.species import SpeciesAnnotator
from xeno_partition_tools.deg import DEGAnalyzer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True, type=Path)
    ap.add_argument("--counts-layer", default="counts")
    ap.add_argument("--cluster-key", default="Leiden")
    args = ap.parse_args()

    adata = sc.read_h5ad(str(args.h5ad))
    if args.counts_layer in adata.layers:
        adata.X = adata.layers[args.counts_layer]

    human_mask, pig_mask = SpeciesAnnotator().masks_from_varnames(adata)
    deg = DEGAnalyzer()
    deg.dual_only_by_cluster(adata, human_mask, args.cluster_key, Path("out"))
    deg.dual_only_by_cluster(adata, pig_mask, args.cluster_key, Path("out"))


if __name__ == "__main__":
    main()
