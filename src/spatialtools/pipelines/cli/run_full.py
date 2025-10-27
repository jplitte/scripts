#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


def _load_counts(out_dir: Path) -> pd.DataFrame:
    parquet_path = out_dir / "cell_category_counts.parquet"
    csv_path = out_dir / "cell_category_counts.csv"
    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        return pd.DataFrame()
    if "cell_id" in df.columns:
        df = df.set_index("cell_id")
    df.index = df.index.astype(str)
    return df


def _inject_probabilities(h5_path: Path, counts: pd.DataFrame, categories: Sequence[str]) -> None:
    try:
        import scanpy as sc  # type: ignore
    except Exception:
        return
    if not h5_path.exists():
        return
    ad = sc.read_h5ad(str(h5_path))
    index = ad.obs_names.astype(str)
    df = counts.reindex(index)
    total = np.zeros(ad.n_obs, dtype=float)
    for cat in categories or []:
        col = f"total_{cat}_umis"
        if col in df.columns:
            values = df[col].to_numpy(dtype=float)
            total += np.nan_to_num(values, nan=0.0)
            ad.obs[col] = values
    total = np.clip(total, 1e-9, None)
    if "human" in categories and f"total_human_umis" in ad.obs:
        ad.obs["p_human"] = ad.obs[f"total_human_umis"].to_numpy(dtype=float) / total
    if "pig" in categories and f"total_pig_umis" in ad.obs:
        ad.obs["p_pig"] = ad.obs[f"total_pig_umis"].to_numpy(dtype=float) / total
    ad.write_h5ad(str(h5_path))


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
    # QC subcommands from diffusion_deconv/qc_cli.py via st-qc wrapper
    ap.add_argument("--run-qc-lanes", action="store_true", help="Run st-qc lanes summary after celltyping")
    ap.add_argument("--run-qc-doublet", action="store_true", help="Run st-qc doublet_overlay after celltyping")
    ap.add_argument("--run-qc-ambient", action="store_true", help="Run st-qc ambient_compare after celltyping")
    ap.add_argument("--qc-h5ad", type=Path, default=None, help="Optional h5ad for QC subcommands (default: annotated output if available)")
    ap.add_argument("--qc-out-dir", type=Path, default=None, help="Optional QC output directory (default: main out dir)")
    # External QC artefacts (Kraken/SoupX/CellBender pre/post counts)
    ap.add_argument("--external-qc-kraken", type=Path, help="Kraken/Bracken report for species composition")
    ap.add_argument("--external-qc-bracken", type=Path, help="Bracken report (alternative to --external-qc-kraken)")
    ap.add_argument("--external-qc-pre-counts", type=Path, help="Pre-decontamination counts parquet/csv")
    ap.add_argument("--external-qc-post-counts", type=Path, help="Post-decontamination counts parquet/csv")
    ap.add_argument("--external-qc-out-dir", type=Path, help="Override output dir for external QC summary")
    args = ap.parse_args()

    in_path = normalize_path(args.h5ad)
    out_dir = resolve_out_dir(input_path=in_path, out_dir=args.out_dir)
    annotated_h5 = out_dir / f"{Path(in_path).stem}_with_species.h5ad"
    typed_paths: dict[str, Path] = {}
    counts_df = pd.DataFrame()

    # Categories
    sys.argv = ["st-categories-from-h5ad", "--h5ad", str(in_path), "--out-dir", str(out_dir), "--save-h5ad"]
    if args.config:
        sys.argv += ["--config", str(args.config)]
    categories_main()
    counts_df = _load_counts(out_dir)
    if not counts_df.empty:
        _inject_probabilities(annotated_h5, counts_df, args.categories)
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
        typed_paths[str(cat)] = out_h5
        if not counts_df.empty:
            _inject_probabilities(out_h5, counts_df, args.categories)

    # QC subcommands (lanes / doublet_overlay / ambient_compare)
    qc_requested = args.run_qc_lanes or args.run_qc_doublet or args.run_qc_ambient
    if qc_requested:
        from spatialtools.analytics.cli.qc import main as qc_main

        preferred_qc = (
            args.qc_h5ad
            or typed_paths.get("human")
            or (next(iter(typed_paths.values())) if typed_paths else None)
            or (annotated_h5 if annotated_h5.exists() else None)
            or in_path
        )
        qc_h5 = normalize_path(preferred_qc)
        qc_out = normalize_path(args.qc_out_dir or out_dir)

        def _run_qc(subcmd: str) -> None:
            sys.argv = ["st-qc", subcmd, "--h5ad", str(qc_h5)]
            if qc_out:
                sys.argv += ["--outdir", str(qc_out)]
            try:
                qc_main()
            except Exception as exc:
                print(f"[run_full] WARN: qc {subcmd} failed: {exc}")

        if args.run_qc_lanes:
            _run_qc("lanes")
        if args.run_qc_doublet:
            _run_qc("doublet_overlay")
        if args.run_qc_ambient:
            _run_qc("ambient_compare")

    # External QC artefacts (Kraken + pre/post counts)
    if any(
        [
            args.external_qc_kraken,
            args.external_qc_bracken,
            args.external_qc_pre_counts,
            args.external_qc_post_counts,
        ]
    ):
        from spatialtools.analytics.cli.external_qc import main as external_qc_main

        sys.argv = ["st-external-qc"]
        if args.external_qc_kraken:
            sys.argv += ["--kraken-report", str(args.external_qc_kraken)]
        if args.external_qc_bracken:
            sys.argv += ["--bracken-report", str(args.external_qc_bracken)]
        if args.external_qc_pre_counts:
            sys.argv += ["--pre-counts", str(args.external_qc_pre_counts)]
        if args.external_qc_post_counts:
            sys.argv += ["--post-counts", str(args.external_qc_post_counts)]
        if args.external_qc_out_dir:
            sys.argv += ["--out-dir", str(args.external_qc_out_dir)]
        try:
            external_qc_main()
        except Exception as exc:
            print(f"[run_full] WARN: external QC summary failed: {exc}")


if __name__ == "__main__":
    main()
