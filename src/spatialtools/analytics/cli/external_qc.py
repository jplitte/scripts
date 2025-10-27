#!/usr/bin/env python3
from __future__ import annotations

"""
st-external-qc

Aggregate external QC artefacts (Kraken/Bracken species composition reports and
pre/post counts from decontamination tools such as SoupX/CellBender) and emit a
compact summary for downstream pipelines.
"""

import argparse
from pathlib import Path
from typing import Sequence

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
        raise SystemExit(f"[st-external-qc] counts not found: {path}")
    if p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p)
    if "cell_id" in df.columns:
        df = df.set_index("cell_id")
    df.index = df.index.astype(str)
    return df


def _kraken_columns(line: str) -> list[str]:
    # Kraken standard report: fraction, clade_reads, taxon_reads, rank_code, tax_id, name
    columns = ["fraction", "clade_reads", "taxon_reads", "rank_code", "tax_id", "name"]
    if "\t" in line:
        return columns
    return columns  # fallback, though whitespace delim also works


def _read_tax_report(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"[st-external-qc] tax report not found: {path}")
    sample_line = path.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    cols = _kraken_columns(sample_line)
    df = pd.read_csv(path, sep="\t", header=None, names=cols, engine="python")
    # Some Kraken reports indent the name column with spaces (leading spaces encode rank depth)
    df["name"] = df["name"].astype(str).str.strip()
    return df


def _species_fraction(df: pd.DataFrame, names: Sequence[str]) -> float:
    if "fraction" not in df.columns or "name" not in df.columns:
        return float("nan")
    mask = df["name"].astype(str).str.lower().isin([n.lower() for n in names])
    if not mask.any():
        return 0.0
    return float(df.loc[mask, "fraction"].sum())


def _compare_counts(pre_df: pd.DataFrame, post_df: pd.DataFrame, cat: str) -> dict[str, float]:
    pre_col = f"total_{cat}_umis"
    post_col = pre_col
    out: dict[str, float] = {}
    if pre_col in pre_df.columns:
        out[f"pre_mean_{cat}_umis"] = float(pre_df[pre_col].mean())
        out[f"pre_median_{cat}_umis"] = float(pre_df[pre_col].median())
    if post_col in post_df.columns:
        out[f"post_mean_{cat}_umis"] = float(post_df[post_col].mean())
        out[f"post_median_{cat}_umis"] = float(post_df[post_col].median())
    if pre_col in pre_df.columns and post_col in post_df.columns:
        diff = pre_df[pre_col].fillna(0).to_numpy(dtype=float) - post_df[post_col].fillna(0).to_numpy(dtype=float)
        out[f"mean_delta_{cat}_umis"] = float(diff.mean())
        out[f"median_delta_{cat}_umis"] = float(np.median(diff))
    return out


def _plot_pre_post(pre_df: pd.DataFrame, post_df: pd.DataFrame, cat: str, outdir: Path) -> None:
    pre_col = f"total_{cat}_umis"
    if pre_col not in pre_df.columns or pre_col not in post_df.columns:
        return
    plt.figure(figsize=(6, 4))
    plt.hist(pre_df[pre_col], bins=100, alpha=0.5, label="pre")
    plt.hist(post_df[pre_col], bins=100, alpha=0.5, label="post")
    plt.xlabel(f"{cat} UMIs per cell")
    plt.ylabel("Cell count")
    plt.title(f"{cat} UMIs pre vs post")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / f"{cat}_umis_pre_post.png", dpi=200)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize external QC artefacts")
    ap.add_argument("--kraken-report", type=Path, help="Kraken-style report for species fractions")
    ap.add_argument("--bracken-report", type=Path, help="Bracken report (same format as Kraken)")
    ap.add_argument("--human-names", nargs="+", default=["Homo sapiens"])
    ap.add_argument("--pig-names", nargs="+", default=["Sus scrofa"])
    ap.add_argument("--pre-counts", type=Path, help="Pre-decontamination counts (cell_category_counts)")
    ap.add_argument("--post-counts", type=Path, help="Post-decontamination counts")
    ap.add_argument("--human-cat", default="human")
    ap.add_argument("--pig-cat", default="pig")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    outdir = args.out_dir or (
        args.post_counts.parent if args.post_counts else (args.pre_counts.parent if args.pre_counts else Path.cwd())
    )
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, float] = {}

    # Kraken/Bracken species composition
    report_path = args.kraken_report or args.bracken_report
    if report_path:
        tax_df = _read_tax_report(report_path)
        human_frac = _species_fraction(tax_df, args.human_names)
        pig_frac = _species_fraction(tax_df, args.pig_names)
        other_frac = max(0.0, 1.0 - (human_frac + pig_frac))
        summary.update(
            {
                "kraken_report": str(report_path),
                "kraken_human_fraction": human_frac,
                "kraken_pig_fraction": pig_frac,
                "kraken_other_fraction": other_frac,
            }
        )
        plt.figure(figsize=(4, 4))
        plt.pie(
            [human_frac, pig_frac, other_frac],
            labels=["human", "pig", "other"],
            autopct="%1.1f%%",
        )
        plt.title("Kraken species fractions")
        plt.tight_layout()
        plt.savefig(outdir / "kraken_species_pie.png", dpi=200)
        plt.close()

    # Pre/post counts comparison
    if args.pre_counts and args.post_counts:
        pre_df = _read_counts(args.pre_counts)
        post_df = _read_counts(args.post_counts)
        summary.update(_compare_counts(pre_df, post_df, args.human_cat))
        summary.update(_compare_counts(pre_df, post_df, args.pig_cat))
        _plot_pre_post(pre_df, post_df, args.human_cat, outdir)
        _plot_pre_post(pre_df, post_df, args.pig_cat, outdir)
    elif args.pre_counts or args.post_counts:
        print("[st-external-qc] WARN: provide both --pre-counts and --post-counts for delta metrics.")

    if not summary:
        raise SystemExit("[st-external-qc] Provide at least a Kraken/Bracken report or pre/post counts.")

    (outdir / "external_qc_summary.json").write_text(pd.Series(summary).to_json(indent=2), encoding="utf-8")
    print(f"[st-external-qc] wrote summary to {outdir / 'external_qc_summary.json'}")


if __name__ == "__main__":
    main()
