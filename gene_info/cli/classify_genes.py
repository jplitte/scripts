#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
from gene_info.classify import OnlineClassifier


def main():
    ap = argparse.ArgumentParser(
        description="Classify genes into cell types using web-sourced marker DB."
    )
    ap.add_argument(
        "--markers", type=Path, default=Path("out/resources/unified_markers.parquet")
    )
    ap.add_argument(
        "--genes", type=Path, required=True, help="CSV with column 'gene_symbol'"
    )
    ap.add_argument("--species", default="human")
    ap.add_argument("--out", type=Path, default=Path("out/celltype_scores.csv"))
    args = ap.parse_args()

    markers = pd.read_parquet(args.markers)
    genes = pd.read_csv(args.genes)
    clf = OnlineClassifier(markers)
    scored = clf.score_genes(
        genes["gene_symbol"].astype(str).tolist(), species=args.species
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.out, index=False)
    print(f"[OK] wrote {args.out}")


if __name__ == "__main__":
    main()
