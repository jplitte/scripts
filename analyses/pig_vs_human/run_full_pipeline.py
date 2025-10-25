#!/usr/bin/env python3
from __future__ import annotations

"""
End-to-end runner:
 - Infer categories from an H5AD and write analysis_<timestamp> outputs
 - Generate basic analytics plot (human vs pig gene counts)
 - Build Parquet marker atlases for specified categories (default: human, pig)
 - Run cell typing for each category and write typed H5ADs

This script calls the spatialtools CLI entrypoints directly in-process.
"""

import argparse
import sys
from pathlib import Path


def _ensure_src_on_path():
    root = Path(__file__).resolve().parents[2]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def main() -> None:
    _ensure_src_on_path()
    # Deferred imports so PYTHONPATH injection applies first
    from spatialtools.common.paths import normalize_path, resolve_out_dir
    from spatialtools.categories.cli.categories_from_h5ad import main as categories_main
    from spatialtools.analytics.cli.species_mix import main as analytics_main
    from spatialtools.celltyping.cli.celltyping import main as celltyping_main

    ap = argparse.ArgumentParser(description="Run categories+analytics+celltyping pipeline")
    ap.add_argument("--h5ad", required=True, type=Path)
    ap.add_argument("--out-dir", default=None, type=Path)
    ap.add_argument("--config", default=None, type=Path, help="YAML config for paths/species/celltyping")
    ap.add_argument("--categories", nargs="+", default=["human", "pig"], help="Categories/species to cell-type")
    ap.add_argument("--log10", action="store_true", help="Use log10 scale for analytics plots")
    ap.add_argument("--use-genes", action="store_true", default=True, help="Plot gene counts for analytics scatter")
    args = ap.parse_args()

    in_path = normalize_path(args.h5ad)
    out_dir = resolve_out_dir(input_path=in_path, out_dir=args.out_dir)
    print(f"[runner] input: {in_path}")
    print(f"[runner] out_dir: {out_dir}")

    # 1) Categories from H5AD (writes counts + annotated copy)
    sys.argv = [
        "st-categories-from-h5ad",
        "--h5ad",
        str(in_path),
        "--out-dir",
        str(out_dir),
        "--save-h5ad",
    ]
    if args.config:
        sys.argv += ["--config", str(args.config)]
    categories_main()

    # 2) Analytics (human vs pig gene counts scatter)
    sys.argv = [
        "st-analytics-specmix",
        "--counts",
        str(out_dir),
        "--x-cat",
        "pig",
        "--y-cat",
        "human",
    ]
    if args.use_genes:
        sys.argv.append("--use-genes")
    if args.log10:
        sys.argv.append("--log10")
    analytics_main()

    # 3) Cell typing for each requested category
    stem = Path(in_path).stem
    for cat in args.categories:
        out_h5 = out_dir / f"{stem}_typed_{cat}.h5ad"
        parquet_out = out_dir / f"{cat}_markers.parquet"
        sys.argv = [
            "st-celltyping",
            "--h5ad",
            str(in_path),
            "--category",
            str(cat),
            "--out-h5ad",
            str(out_h5),
            "--export-markers-parquet",
            str(parquet_out),
        ]
        if args.config:
            sys.argv += ["--config", str(args.config)]
        # species defaults to category; override from config within CLI as needed
        celltyping_main()
        print(f"[runner] typed ({cat}) -> {out_h5}")

    print("[runner] All done.")


if __name__ == "__main__":
    main()

