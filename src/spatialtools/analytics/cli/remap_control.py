#!/usr/bin/env python3
from __future__ import annotations

"""
st-remap-control

Summarize human-alignment “competitive remap” runs conducted on pig-only data.
This helps quantify cross-mapping background (e.g., expect ~5–10 human UMIs per cell).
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
        raise SystemExit(f"[st-remap-control] counts not found: {path}")
    if p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p)
    if "cell_id" in df.columns:
        df = df.set_index("cell_id")
    df.index = df.index.astype(str)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize pig→human remap control counts")
    ap.add_argument("--counts", required=True, type=Path)
    ap.add_argument("--human-cat", default="human", help="Column prefix (default: human)")
    ap.add_argument("--pig-cat", default="pig")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--label", default="pig_only_remap", help="Label added to outputs")
    args = ap.parse_args()

    counts = _read_counts(args.counts)
    outdir = args.out_dir or args.counts.parent
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    human_col = f"total_{args.human_cat}_umis"
    pig_col = f"total_{args.pig_cat}_umis"
    if human_col not in counts.columns:
        raise SystemExit(f"[st-remap-control] counts missing {human_col}")
    human = counts[human_col].fillna(0).to_numpy(dtype=float)
    pig = counts.get(pig_col, pd.Series(0, index=counts.index)).fillna(0).to_numpy(dtype=float)
    total = human + pig
    frac = np.divide(human, np.clip(total, 1e-9, None))

    metrics = {
        "label": args.label,
        "n_cells": int(len(counts)),
        "mean_human_umis": float(human.mean()),
        "median_human_umis": float(np.median(human)),
        "max_human_umis": float(human.max(initial=0)),
        "mean_human_fraction": float(frac.mean()),
        "median_human_fraction": float(np.median(frac)),
        "pct_cells_gt10_human_umis": float(np.mean(human >= 10) * 100.0),
        "pct_cells_gt50_human_umis": float(np.mean(human >= 50) * 100.0),
    }
    metrics_path = outdir / f"remap_control_metrics_{args.label}.json"
    pd.Series(metrics).to_json(metrics_path, indent=2)

    plt.figure(figsize=(6, 4))
    plt.hist(human, bins=100)
    plt.xlabel(f"{args.human_cat} UMIs per cell")
    plt.ylabel("Cell count")
    plt.title(f"Remap control: {args.label}")
    plt.tight_layout()
    plt.savefig(outdir / f"remap_control_{args.label}_umis_hist.png", dpi=200)
    plt.close()

    print(f"[st-remap-control] wrote metrics to {metrics_path}")


if __name__ == "__main__":
    main()
