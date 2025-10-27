#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

"""
Very simple parameter preset for the full pipeline.

Edit the variables in the PARAMS dict below and run:
  python analyses/pig_vs_human/run_full_preset.py

This script injects src/ on sys.path and calls the installed runner
spatialtools.pipelines.cli.run_full with those parameters.
"""


# ---------- Edit these parameters ----------
PARAMS = {
    # Input H5AD (Windows-style path OK; converted on WSL)
    "h5ad": r"C:\Users\jpl263\data\illumina\CXKLTD\CXKLTD01_2ndRUN_2025July\CL01\CL01_cell_binned.h5ad",
    # Optional: explicit output dir. Use None to write analysis_<timestamp> next to the input
    "out_dir": None,
    # YAML with paths/species/celltyping config
    "config": "configs/spatialtools.yml",
    # Categories options (applies when run_categories=True)
    "run_categories": True,
    "categories": {
        # Write annotated copy with species + per-cell metrics
        "save_h5ad": True,
        # Optional overrides (usually provided via top-level config)
        "species_config": None,  # e.g., "/mnt/c/Users/jpl263/refs/species.yml"
        "refs_dir": None,  # e.g., "/mnt/c/Users/jpl263/refs"
        "analysis_tag": None,  # suffix for analysis_<timestamp> folder name
    },
    # Analytics options (applies when run_analytics=True)
    "run_analytics": True,
    "analytics": {
        "x_cat": "pig",
        "y_cat": "human",
        "use_genes": True,
        "log10": True,
        # Optional: override counts source; default is the categories output folder
        # Example: "/mnt/c/.../some_previous_analysis_dir"
        "counts": None,
        # Optional: force outputs to a different folder than counts (default: same folder)
        "out_dir": None,
    },
    # Celltyping options (applies when run_celltyping=True)
    "run_celltyping": True,
    "celltyping": {
        # Categories/species to type
        "categories": ["human", "pig"],
        # Labeling strategy: cluster | cell | none | external
        "label_mode": "cell",
        # Speed-ups / re-use
        "neighbors_from_h5ad": None,  # e.g., "/mnt/c/.../neighbors_source.h5ad"
        "clusters_from": None,  # e.g., "/mnt/c/.../clusters_source.h5ad" or .csv
        "cluster_key": None,  # e.g., "leiden"
        # External engine for clustering-based labeling
        "external_engine": None,  # e.g., "celltypist"
        "celltypist_model": None,  # e.g., "/mnt/c/.../Immune_All_Low.pkl"
        # Whether to compute per-cell score matrix in gene_info path
        "compute_scores": False,
        # Generate per-category typing plots
        "typing_report": True,
    },
    # QC subcommands from diffusion_deconv/qc_cli (via st-qc wrapper)
    "qc_checks": {
        # Each entry can override h5ad/out_dir; default is annotated categories output
        "lanes": {"enabled": False, "h5ad": None, "out_dir": None},
        "doublet_overlay": {"enabled": False, "h5ad": None, "out_dir": None},
        "ambient_compare": {"enabled": False, "h5ad": None, "out_dir": None},
    },
    # SpatialQC options (applies when run_spatialqc=True)
    "run_spatialqc": True,
    "spatialqc": {
        # Optionally run QC on a different h5ad; default: same input
        "h5ad": None,
        # Force QC outputs into this dir; default: main out dir
        "out_dir": None,
    },
    # Reports options
    "reports": {
        # Build PDF reports (analytics, spatialqc, typing)
        "build_pdfs": True,
        # Merge into master_report.pdf (requires PyPDF2)
        "make_master": True,
    },
    # External QC artefacts (Kraken / pre/post counts)
    "external_qc": {
        "enabled": False,
        "kraken_report": None,
        "bracken_report": None,
        "pre_counts": None,
        "post_counts": None,
        "out_dir": None,
    },
}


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
    repo_root = Path(__file__).resolve().parents[2]
    src = repo_root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    # Also add repo root so local packages (e.g., spatialqc) are importable
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def main() -> None:
    _ensure_src_on_path()
    from spatialtools.common.paths import normalize_path, resolve_out_dir
    from spatialtools.categories.cli.categories_from_h5ad import main as categories_main
    from spatialtools.analytics.cli.species_mix import main as analytics_main
    from spatialtools.celltyping.cli.celltyping import main as celltyping_main
    from spatialtools.analytics.cli.qc import main as qc_main
    from spatialtools.analytics.cli.external_qc import main as external_qc_main

    h5 = PARAMS.get("h5ad")
    if not h5:
        raise SystemExit("[preset] Please set PARAMS['h5ad'] to the input .h5ad path")
    h5 = str(h5)
    out_dir = PARAMS.get("out_dir")
    cfg = PARAMS.get("config")

    in_path = normalize_path(h5)
    out = resolve_out_dir(
        input_path=in_path, out_dir=normalize_path(out_dir) if out_dir else None
    )
    annotated_h5 = out / f"{Path(in_path).stem}_with_species.h5ad"
    typed_outputs: dict[str, Path] = {}
    counts_df = pd.DataFrame()
    ct_params = PARAMS.get("celltyping", {}) or {}
    an_params = PARAMS.get("analytics", {}) or {}
    prob_categories: list[str] = []
    for cat in ct_params.get("categories", []):
        if cat and cat not in prob_categories:
            prob_categories.append(str(cat))
    for cat in [an_params.get("x_cat"), an_params.get("y_cat")]:
        if cat and cat not in prob_categories:
            prob_categories.append(str(cat))
    if not prob_categories:
        prob_categories = ["human", "pig"]
    print(f"[preset] input: {in_path}")
    print(f"[preset] out_dir: {out}")

    # 1) Categories
    if PARAMS.get("run_categories", True):
        catp = PARAMS.get("categories", {}) or {}
        sys.argv = [
            "st-categories-from-h5ad",
            "--h5ad",
            str(in_path),
            "--out-dir",
            str(out),
            "--save-h5ad",
        ]
        if catp.get("save_h5ad", True):
            sys.argv.append("--save-h5ad")
        if cfg:
            sys.argv += ["--config", str(cfg)]
        if catp.get("species_config"):
            sys.argv += ["--species-config", str(catp.get("species_config"))]
        if catp.get("refs_dir"):
            sys.argv += ["--refs-dir", str(catp.get("refs_dir"))]
        if catp.get("analysis_tag"):
            sys.argv += ["--analysis-tag", str(catp.get("analysis_tag"))]
        categories_main()
        counts_df = _load_counts(out)
        if not counts_df.empty:
            _inject_probabilities(annotated_h5, counts_df, prob_categories)

    # 2) Analytics
    if PARAMS.get("run_analytics", True):
        an = PARAMS.get("analytics", {}) or {}
        x_cat = an.get("x_cat", "pig")
        y_cat = an.get("y_cat", "human")
        use_genes = bool(an.get("use_genes", True))
        log10 = bool(an.get("log10", False))
        counts_src = an.get("counts")
        counts_path = str(normalize_path(counts_src)) if counts_src else str(out)
        out_dir_override = an.get("out_dir")
        if counts_df.empty:
            counts_dir = Path(counts_path)
            if counts_dir.is_file():
                counts_dir = counts_dir.parent
            counts_df = _load_counts(counts_dir)
        sys.argv = [
            "st-analytics-specmix",
            "--counts",
            counts_path,
            "--x-cat",
            str(x_cat),
            "--y-cat",
            str(y_cat),
        ]
        if out_dir_override:
            sys.argv += ["--out-dir", str(out_dir_override)]
        if use_genes:
            sys.argv.append("--use-genes")
        if log10:
            sys.argv.append("--log10")
        analytics_main()

    # 3) Celltyping for requested categories
    if PARAMS.get("run_celltyping", True):
        ct = PARAMS.get("celltyping", {}) or {}
        cats = ct.get("categories", ["human", "pig"]) or []
        label_mode = ct.get("label_mode", "cluster")
        neighbors_from = ct.get("neighbors_from_h5ad")
        clusters_from = ct.get("clusters_from")
        cluster_key = ct.get("cluster_key")
        external_engine = ct.get("external_engine")
        celltypist_model = ct.get("celltypist_model")
        compute_scores = bool(ct.get("compute_scores", False))
        markers_override = ct.get("markers")  # explicit markers file
        species_override = ct.get("species")  # override classifier species label
        n_top_markers = ct.get("n_top_markers", None)
        wide_top_k = ct.get("wide_top_k", None)
        wide_min_value = ct.get("wide_min_value", None)

        # Use normalized path for stem to avoid backslashes in filenames
        stem = Path(in_path).stem
        for cat in cats:
            out_h5 = out / f"{stem}_typed_{cat}.h5ad"
            parquet_out = out / f"{cat}_markers.parquet"
            argv = [
                "st-celltyping",
                "--h5ad",
                str(in_path),
                "--category",
                str(cat),
                "--out-h5ad",
                str(out_h5),
                "--export-markers-parquet",
                str(parquet_out),
                "--label-mode",
                str(label_mode),
            ]
            if cfg:
                argv += ["--config", str(cfg)]
            if markers_override:
                argv += ["--markers", str(markers_override)]
            if species_override:
                argv += ["--species", str(species_override)]
            if isinstance(n_top_markers, int) and n_top_markers > 0:
                argv += ["--n-top-markers", str(n_top_markers)]
            if neighbors_from:
                argv += ["--neighbors-from-h5ad", str(neighbors_from)]
            if clusters_from:
                argv += ["--clusters-from", str(clusters_from)]
            if cluster_key:
                argv += ["--cluster-key", str(cluster_key)]
            if external_engine:
                argv += ["--external-engine", str(external_engine)]
            if celltypist_model:
                argv += ["--celltypist-model", str(celltypist_model)]
            if compute_scores:
                argv.append("--compute-scores")
            if isinstance(wide_top_k, int) and wide_top_k > 0:
                argv += ["--wide-top-k", str(wide_top_k)]
            if wide_min_value is not None:
                argv += ["--wide-min-value", str(wide_min_value)]

            sys.argv = argv
            celltyping_main()
            print(f"[preset] typed ({cat}) -> {out_h5}")
            typed_outputs[str(cat)] = out_h5
            if not counts_df.empty:
                _inject_probabilities(out_h5, counts_df, prob_categories)
            # Generate typing plots for this category
            if ct.get("typing_report", True):
                try:
                    from spatialtools.celltyping.cli.report import main as typing_report_main
                    sys.argv = [
                        "st-celltyping-report",
                        "--h5ad",
                        str(out_h5),
                        "--out-dir",
                        str(out),
                        "--prefix",
                        f"typing_{cat}_",
                    ]
                    typing_report_main()
                except Exception as e:
                    print(f"[preset] WARN: typing report failed for {cat}: {e}")

    # 4) QC subcommands (lanes / doublet_overlay / ambient_compare)
    qc_checks = PARAMS.get("qc_checks", {}) or {}
    preferred_qc = (
        qc_checks.get("default_h5ad")
        or typed_outputs.get("human")
        or (next(iter(typed_outputs.values())) if typed_outputs else None)
        or (annotated_h5 if annotated_h5.exists() else None)
        or in_path
    )
    default_qc_h5 = normalize_path(preferred_qc)

    def _run_qc_subcmd(name: str) -> None:
        cfg = qc_checks.get(name, {}) or {}
        if not cfg.get("enabled"):
            return
        h5_src = normalize_path(cfg.get("h5ad") or default_qc_h5)
        out_override = cfg.get("out_dir")
        qc_out = normalize_path(out_override) if out_override else out
        sys.argv = ["st-qc", name, "--h5ad", str(h5_src)]
        if qc_out:
            sys.argv += ["--outdir", str(qc_out)]
        try:
            qc_main()
        except Exception as e:
            print(f"[preset] WARN: qc {name} failed: {e}")

    for subcmd in ("lanes", "doublet_overlay", "ambient_compare"):
        _run_qc_subcmd(subcmd)

    # 5) External QC artefacts (Kraken / pre/post counts)
    ext = PARAMS.get("external_qc", {}) or {}
    if ext.get("enabled"):
        argv = ["st-external-qc"]
        if ext.get("kraken_report"):
            argv += ["--kraken-report", str(ext["kraken_report"])]
        if ext.get("bracken_report"):
            argv += ["--bracken-report", str(ext["bracken_report"])]
        if ext.get("pre_counts"):
            argv += ["--pre-counts", str(ext["pre_counts"])]
        if ext.get("post_counts"):
            argv += ["--post-counts", str(ext["post_counts"])]
        if ext.get("out_dir"):
            argv += ["--out-dir", str(ext["out_dir"])]
        sys.argv = argv
        try:
            external_qc_main()
        except Exception as e:
            print(f"[preset] WARN: external QC summary failed: {e}")

    # 6) SpatialQC (optional)
    if PARAMS.get("run_spatialqc", True):
        sqc = PARAMS.get("spatialqc", {}) or {}
        preferred_spatial_h5 = (
            sqc.get("h5ad")
            or typed_outputs.get("human")
            or (next(iter(typed_outputs.values())) if typed_outputs else None)
            or (annotated_h5 if annotated_h5.exists() else None)
            or in_path
        )
        qc_h5 = str(normalize_path(preferred_spatial_h5))
        qc_out = str(normalize_path(sqc.get("out_dir") or out))
        try:
            from spatialtools.analytics.cli.spatialqc_run import main as spatialqc_main
            sys.argv = ["st-spatialqc", "--h5ad", qc_h5, "--out-dir", qc_out]
            spatialqc_main()
        except Exception as e:
            print(f"[preset] WARN: spatialqc run failed or not available: {e}")
        # Build PDF reports (analytics + spatialqc + typing)
        rep = PARAMS.get("reports", {}) or {}
        if rep.get("build_pdfs", True):
            try:
                from spatialtools.analytics.cli.build_reports import main as build_reports_main
                argv = ["st-build-reports", "--out-dir", qc_out]
                if rep.get("make_master", True):
                    argv.append("--make-master")
                sys.argv = argv
                build_reports_main()
            except Exception as e:
                print(f"[preset] WARN: report build failed: {e}")


if __name__ == "__main__":
    main()
