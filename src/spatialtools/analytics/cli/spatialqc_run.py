#!/usr/bin/env python3
from __future__ import annotations

"""
st-spatialqc

Lightweight runner that calls selected spatialqc analytics:
 - QC metrics: species entropy, complexity ratios
 - Species mixing: neighbor species mismatch
 - QC plots: UMI scatter, genes hexbin, complexity vs prob (if available)
 - Report: stitch PNGs in outdir into a simple HTML report

All steps are optional and only run if the spatialqc package is importable.
"""

import argparse
from pathlib import Path
import sys

try:
    import scanpy as sc
except Exception as e:
    sc = None  # type: ignore


def main() -> None:
    ap = argparse.ArgumentParser(description="Run spatialqc metrics/plots and stitch a QC report")
    ap.add_argument("--h5ad", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Attempt to import spatialqc; if not found, add repo root to sys.path and retry
    def _import_spatialqc():
        try:
            from spatialqc.analysis.qc.metrics import compute_entropy, add_complexity_ratios  # type: ignore
            from spatialqc.analysis.stats.mixing import neighbor_species_mismatch  # type: ignore
            # Import stitcher directly to avoid Typer (CLI) dependency
            from spatialqc.analysis.reports.html import stitch  # type: ignore
            return (compute_entropy, add_complexity_ratios, neighbor_species_mismatch, stitch)
        except Exception:
            # add repo root to sys.path and retry
            root = Path(__file__).resolve().parents[4]
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            try:
                from spatialqc.analysis.qc.metrics import compute_entropy, add_complexity_ratios  # type: ignore
                from spatialqc.analysis.stats.mixing import neighbor_species_mismatch  # type: ignore
                from spatialqc.analysis.reports.html import stitch  # type: ignore
                return (compute_entropy, add_complexity_ratios, neighbor_species_mismatch, stitch)
            except Exception as e2:
                print(f"[st-spatialqc] WARN: spatialqc not available: {e2}")
                return None

    _imports = _import_spatialqc()
    _has_spatialqc = _imports is not None

    if sc is None:
        raise SystemExit("[st-spatialqc] scanpy is required to read .h5ad")

    adata = sc.read_h5ad(str(args.h5ad), backed=None)
    if not _has_spatialqc:
        print("[st-spatialqc] skipping QC metrics/plots (spatialqc not installed)")
        return

    # Run QC metrics
    compute_entropy, add_complexity_ratios, neighbor_species_mismatch, stitch = _imports  # type: ignore
    try:
        compute_entropy(adata)
    except Exception as e:
        print(f"[st-spatialqc] WARN: compute_entropy failed: {e}")
    try:
        add_complexity_ratios(adata)
    except Exception as e:
        print(f"[st-spatialqc] WARN: add_complexity_ratios failed: {e}")
    try:
        neighbor_species_mismatch(adata)
    except Exception as e:
        print(f"[st-spatialqc] WARN: neighbor_species_mismatch failed: {e}")

    # Save updated AnnData in out_dir
    qc_h5ad = out / (Path(args.h5ad).stem + "_spatialqc.h5ad")
    try:
        adata.write_h5ad(str(qc_h5ad))
        print(f"[st-spatialqc] wrote {qc_h5ad}")
    except Exception as e:
        print(f"[st-spatialqc] WARN: failed to write QC h5ad: {e}")

    # Build a simple report by stitching PNGs in the out-dir
    try:
        figs = list(out.glob("*.png"))
        if figs:
            fp = stitch(out, figs)  # type: ignore
            print(f"[st-spatialqc] report: {fp}")
        else:
            print("[st-spatialqc] No PNGs found to stitch into a report.")
    except Exception as e:
        print(f"[st-spatialqc] WARN: report build failed: {e}")


if __name__ == "__main__":
    main()
