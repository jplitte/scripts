#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _ensure_src_on_path():
    root = Path(__file__).resolve().parents[3]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def main() -> None:
    _ensure_src_on_path()
    from spatialtools.common.paths import normalize_path, resolve_out_dir
    from spatialtools.categories.cli.categories_from_h5ad import main as categories_main
    from spatialtools.analytics.cli.species_mix import main as analytics_main
    from spatialtools.celltyping.cli.celltyping import main as celltyping_main

    ap = argparse.ArgumentParser(description="Run categories+analytics+celltyping pipeline")
    ap.add_argument("--h5ad", required=True, type=Path)
    ap.add_argument("--out-dir", default=None, type=Path)
    ap.add_argument("--config", default=None, type=Path)
    ap.add_argument("--categories", nargs="+", default=["human", "pig"])
    ap.add_argument("--log10", action="store_true")
    ap.add_argument("--use-genes", action="store_true", default=True)
    args = ap.parse_args()

    in_path = normalize_path(args.h5ad)
    out_dir = resolve_out_dir(input_path=in_path, out_dir=args.out_dir)

    # Categories
    sys.argv = ["st-categories-from-h5ad", "--h5ad", str(in_path), "--out-dir", str(out_dir), "--save-h5ad"]
    if args.config:
        sys.argv += ["--config", str(args.config)]
    categories_main()
    # Analytics
    sys.argv = ["st-analytics-specmix", "--counts", str(out_dir), "--x-cat", "pig", "--y-cat", "human"]
    if args.use_genes:
        sys.argv.append("--use-genes")
    if args.log10:
        sys.argv.append("--log10")
    analytics_main()
    # Celltyping per category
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
        celltyping_main()


if __name__ == "__main__":
    main()

