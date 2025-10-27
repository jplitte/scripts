#!/usr/bin/env python3
from __future__ import annotations

"""
st-doublet-scan

Run doublet detection (Scrublet or Solo) and correlate scores with human signal.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import scanpy as sc

    _HAS_SCANPY = True
except Exception:
    _HAS_SCANPY = False

try:
    import scipy.sparse as sp

    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


def _subset_indices(n: int, max_cells: int | None, seed: int) -> np.ndarray:
    if not max_cells or max_cells >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=max_cells, replace=False))


def _run_scrublet(adata, max_cells: int, expected_rate: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    try:
        import scrublet as scr
    except Exception:
        raise SystemExit("[st-doublet-scan] scrublet package not installed. pip install scrublet")

    idx = _subset_indices(adata.n_obs, max_cells, seed)
    X = adata.X[idx]
    if _HAS_SCIPY and sp.issparse(X):
        counts = X.toarray()
    else:
        counts = np.asarray(X, dtype=float)

    scrub = scr.Scrublet(counts, expected_doublet_rate=expected_rate)
    scores, preds = scrub.scrub_doublets()
    full_scores = np.full(adata.n_obs, np.nan, dtype=float)
    full_preds = np.full(adata.n_obs, False, dtype=bool)
    full_scores[idx] = scores
    full_preds[idx] = preds
    return full_scores, full_preds


def _plot_scores(scores: np.ndarray, human: np.ndarray, outdir: Path) -> None:
    mask = np.isfinite(scores)
    if not mask.any():
        return
    plt.figure(figsize=(5, 4))
    plt.scatter(scores[mask], human[mask], s=4, alpha=0.4)
    plt.xlabel("doublet_score")
    plt.ylabel("total_human_umis")
    plt.title("Doublet score vs human UMIs")
    plt.tight_layout()
    plt.savefig(outdir / "doublet_score_vs_human_umis.png", dpi=200)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Doublet detection helper")
    ap.add_argument("--h5ad", required=True, type=Path)
    ap.add_argument("--method", choices=["scrublet"], default="scrublet")
    ap.add_argument("--max-cells", type=int, default=50000, help="Subsample cells for the detector")
    ap.add_argument("--expected-doublet-rate", type=float, default=0.06)
    ap.add_argument("--out-h5ad", type=Path, default=None, help="Write updated h5ad with scores")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not _HAS_SCANPY:
        raise SystemExit("[st-doublet-scan] scanpy is required")

    ad = sc.read_h5ad(str(args.h5ad))
    ad.obs_names = ad.obs_names.astype(str)

    if args.method == "scrublet":
        scores, preds = _run_scrublet(ad, args.max_cells, args.expected_doublet_rate, args.seed)
        ad.obs["scrublet_score"] = scores
        ad.obs["scrublet_doublet"] = preds
    else:
        raise SystemExit(f"[st-doublet-scan] Unsupported method: {args.method}")

    human_col = next((c for c in ad.obs.columns if c.startswith("total_") and c.endswith("_umis") and "human" in c), None)
    if human_col is None:
        human = np.zeros(ad.n_obs)
    else:
        human = ad.obs[human_col].to_numpy(dtype=float)

    outdir = args.out_dir or args.h5ad.parent
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    _plot_scores(ad.obs["scrublet_score"].to_numpy(dtype=float), human, outdir)
    ad.obs[["scrublet_score", "scrublet_doublet"]].to_csv(outdir / "doublet_scores.csv", index=True)

    if args.out_h5ad:
        ad.write_h5ad(str(args.out_h5ad))

    print(f"[st-doublet-scan] processed {ad.n_obs} cells. Scores saved under obs['scrublet_score'].")


if __name__ == "__main__":
    main()
