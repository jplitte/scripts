#!/usr/bin/env python3
from __future__ import annotations

"""
st-run-pipeline

Simple pipeline: categories from h5ad, then analytics (scatter with first two categories).
Writes outputs under analysis_<timestamp> if --out-dir not provided.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from spatialtools.common.paths import resolve_out_dir, default_refs_dir
from spatialtools.categories.cli.categories_from_h5ad import main as run_categories
from spatialtools.analytics.cli.species_mix import main as run_analytics


def main() -> None:
    ap = argparse.ArgumentParser(description="Run simple categories+analytics pipeline")
    ap.add_argument("--h5ad", required=True, type=Path)
    ap.add_argument("--refs-dir", default=None, type=Path)
    ap.add_argument("--out-dir", default=None, type=Path)
    ap.add_argument("--analysis-tag", default=None)
    ap.add_argument("--log10", action="store_true")
    args = ap.parse_args()

    refs_dir = args.refs_dir or default_refs_dir()
    cfg = refs_dir / "species.yml"
    out = resolve_out_dir(input_path=args.h5ad, out_dir=args.out_dir, analysis_tag=args.analysis_tag)

    # Run categories
    sys.argv = [
        "st-categories-from-h5ad",
        "--h5ad",
        str(args.h5ad),
        "--species-config",
        str(cfg),
        "--out-dir",
        str(out),
    ]
    run_categories()

    # Run analytics (scatter for first two categories if present)
    sys.argv = [
        "st-analytics-specmix",
        "--counts",
        str(out),
    ] + (["--log10"] if args.log10 else [])
    run_analytics()

    print(f"[st-run-pipeline] Done. Outputs at: {out}")


if __name__ == "__main__":
    main()

