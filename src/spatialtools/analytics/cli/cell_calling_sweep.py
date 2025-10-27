#!/usr/bin/env python3
from __future__ import annotations

"""
st-cell-calling-sweep

Explore how tightening the cell-calling threshold (based on total UMIs) impacts
cell counts and human signal.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read_counts(path: Path) -> pd.DataFrame:
    p = Path(path)
    if p.is_dir():
        for name in ("cell_category_counts.parquet", "cell_category_counts.csv"):
            candidate = p / name
            if candidate.exists():
                p = candidate
                break
    if not p.exists():
        raise SystemExit(f"[st-cell-calling-sweep] counts not found: {path}")
    if p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p)
    if "cell_id" in df.columns:
        df = df.set_index("cell_id")
    df.index = df.index.astype(str)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Threshold sweep on total UMIs")
    ap.add_argument("--counts", required=True, type=Path)
    ap.add_argument("--human-cat", default="human")
    ap.add_argument("--pig-cat", default="pig")
    ap.add_argument("--min-threshold", type=float, default=100.0)
    ap.add_argument("--max-threshold", type=float, default=5000.0)
    ap.add_argument("--num-steps", type=int, default=15)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    counts = _read_counts(args.counts)
    outdir = args.out_dir or args.counts.parent
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    total_cols = [c for c in counts.columns if c.startswith("total_") and c.endswith("_umis")]
    if not total_cols:
        raise SystemExit("[st-cell-calling-sweep] counts missing total_*_umis columns")
    total = counts[total_cols].sum(axis=1).fillna(0).to_numpy(dtype=float)
    human = counts.get(f"total_{args.human_cat}_umis", pd.Series(0, index=counts.index)).fillna(0).to_numpy(dtype=float)

    thresholds = np.geomspace(args.min_threshold, args.max_threshold, num=args.num_steps)
    records = []
    for thr in thresholds:
        mask = total >= thr
        if not mask.any():
            continue
        frac_human = human[mask] / np.clip(total[mask], 1e-9, None)
        records.append(
            {
                "threshold": float(thr),
                "n_cells": int(mask.sum()),
                "median_human_umis": float(np.median(human[mask])),
                "median_total_umis": float(np.median(total[mask])),
                "median_human_fraction": float(np.median(frac_human)),
                "pct_human_frac_gt5pct": float(np.mean(frac_human >= 0.05) * 100.0),
            }
        )
    if not records:
        raise SystemExit("[st-cell-calling-sweep] No cells remain at provided thresholds")
    sweep_df = pd.DataFrame(records)
    sweep_df.to_csv(outdir / "cell_calling_sweep.csv", index=False)

    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(sweep_df["threshold"], sweep_df["n_cells"], marker="o", label="n_cells")
    ax1.set_xscale("log")
    ax1.set_xlabel("UMI threshold (log10)")
    ax1.set_ylabel("Cells retained")

    ax2 = ax1.twinx()
    ax2.plot(
        sweep_df["threshold"],
        sweep_df["median_human_fraction"],
        color="orange",
        marker="s",
        label="median human fraction",
    )
    ax2.set_ylabel("Median human fraction")

    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper right")
    plt.title("Cell-calling sweep")
    plt.tight_layout()
    plt.savefig(outdir / "cell_calling_sweep.png", dpi=200)
    plt.close()

    print(f"[st-cell-calling-sweep] wrote results to {outdir}")


if __name__ == "__main__":
    main()
