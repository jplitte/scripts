#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
from gene_info.datahub.sources import SourceFetcher
from gene_info.datahub.unify import unify_markers


def main():
    ap = argparse.ArgumentParser(
        description="Fetch & cache cell-type knowledge bases (CellMarker, PanglaoDB, HPA)."
    )
    ap.add_argument("--out", type=Path, default=Path("out/resources"))
    ap.add_argument(
        "--cellmarker-csv",
        type=str,
        default=None,
        help="Direct CSV export URL for CellMarker markers.",
    )
    ap.add_argument(
        "--panglao-csv",
        type=str,
        default=None,
        help="Direct CSV export URL for PanglaoDB markers.",
    )
    ap.add_argument("--skip-hpa", action="store_true")
    args = ap.parse_args()

    fx = SourceFetcher(args.out)
    cm = pg = hp = None
    if args.cellmarker_csv:
        res = fx.fetch_cellmarker_table(args.cellmarker_csv)
        print(f"[OK] {res}")
        cm = pd.read_parquet(res.path)
    if args.panglao_csv:
        res = fx.fetch_panglao_markers(args.panglao_csv)
        print(f"[OK] {res}")
        pg = pd.read_parquet(res.path)
    if not args.skip_hpa:
        res = fx.fetch_hpa_single_cell()
        print(f"[OK] {res}")
        hp = pd.read_parquet(res.path)

    unified = unify_markers(cm, pg, hp)
    out = args.out / "unified_markers.parquet"
    unified.to_parquet(out, index=False)
    print(f"[OK] Unified markers: {len(unified)} rows -> {out}")


if __name__ == "__main__":
    main()
