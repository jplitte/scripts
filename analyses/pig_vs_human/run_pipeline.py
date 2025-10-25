#!/usr/bin/env python3
from __future__ import annotations

"""Pig vs Human runner.

Delegates to spatialtools categories CLI with `refs/species.yml` and writes
outputs under an analysis_<timestamp> folder.
"""

import argparse
from pathlib import Path
import sys

# Ensure local src/ is on path for imports when running from repo
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from spatialtools.common.paths import resolve_out_dir, default_refs_dir, normalize_path
from spatialtools.categories.cli.categories_from_h5ad import main as run_categories
from spatialtools.analytics.cli.species_mix import main as run_analytics


def main() -> None:
    ap = argparse.ArgumentParser(description="Run pig vs human analysis (categories + gene-count scatter)")
    ap.add_argument("--h5ad", required=True, type=Path)
    ap.add_argument("--refs-dir", default=None, type=Path)
    ap.add_argument("--out-dir", default=None, type=Path)
    ap.add_argument("--analysis-tag", default=None)
    ap.add_argument("--log10", action="store_true")
    ap.add_argument("--config", default=None, type=Path, help="Optional YAML config to set paths and defaults")
    args = ap.parse_args()

    from spatialtools.common.config import load_config, resolve_paths, cfg_value

    cfg_dict = resolve_paths(load_config(args.config)) if args.config else {}
    in_path = normalize_path(args.h5ad)
    refs_dir = normalize_path(args.refs_dir) if args.refs_dir else normalize_path(cfg_value(cfg_dict, "paths.refs_dir", default_refs_dir()))
    cfg = refs_dir / "species.yml"
    out = resolve_out_dir(
        input_path=in_path,
        out_dir=args.out_dir or (normalize_path(cfg_value(cfg_dict, "paths.out_dir")) if cfg_value(cfg_dict, "paths.out_dir") else None),
        analysis_tag=args.analysis_tag or cfg_value(cfg_dict, "paths.analysis_tag"),
    )

    # Reinvoke the categories CLI entrypoint with resolved paths
    import sys
    sys.argv = [
        "st-categories-from-h5ad",
        "--h5ad",
        str(in_path),
        "--species-config",
        str(cfg),
        "--out-dir",
        str(out),
        "--save-h5ad",
    ] + (["--config", str(args.config)] if args.config else [])
    run_categories()
    # Analytics settings
    x_cat = cfg_value(cfg_dict, "analytics.x_cat", "pig")
    y_cat = cfg_value(cfg_dict, "analytics.y_cat", "human")
    use_genes = cfg_value(cfg_dict, "analytics.use_genes", True)
    log10 = args.log10 or bool(cfg_value(cfg_dict, "analytics.log10", False))
    sys.argv = [
        "st-analytics-specmix",
        "--counts",
        str(out),
        "--x-cat",
        str(x_cat),
        "--y-cat",
        str(y_cat),
    ]
    if use_genes:
        sys.argv.append("--use-genes")
    if log10:
        sys.argv.append("--log10")
    run_analytics()
    print(f"[pig_vs_human] Done. Outputs under: {out}")


if __name__ == "__main__":
    main()
