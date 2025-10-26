#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
from gene_info.classify import OnlineClassifier


def main():
    ap = argparse.ArgumentParser(description="Annotate clusters using marker DB.")
    ap.add_argument(
        "--markers", type=Path, default=Path("out/resources/unified_markers.parquet")
    )
    ap.add_argument(
        "--cluster-markers",
        type=Path,
        required=True,
        help="CSV long table: cluster,gene_symbol (multiple rows per cluster)",
    )
    ap.add_argument("--species", default="human")
    ap.add_argument("--out", type=Path, default=Path("out/cluster_labels.csv"))
    args = ap.parse_args()

    markers = pd.read_parquet(args.markers)
    cl = pd.read_csv(args.cluster_markers)
    clf = OnlineClassifier(markers)
    res = clf.label_cluster(cl, species=args.species, top_k=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    print(f"[OK] wrote {args.out}")


if __name__ == "__main__":
    main()
