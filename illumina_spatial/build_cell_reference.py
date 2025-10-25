#!/usr/bin/env python3
import argparse, io, os, zipfile, numpy as np, pandas as pd
from pathlib import Path


def debug(msg):
    print(f"[build-ref] {msg}", flush=True)


def _read_hpa_celltype_zip(url_or_path: str) -> pd.DataFrame:
    import requests

    debug(f"Loading HPA single-cell reference from: {url_or_path}")
    p = Path(url_or_path)
    if p.exists():
        data = p.read_bytes()
    else:
        r = requests.get(url_or_path, timeout=120)
        r.raise_for_status()
        data = r.content
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        inner = [n for n in zf.namelist() if n.endswith(".tsv")]
        debug(f"Contents of zip: {inner}")
        if not inner:
            raise SystemExit("HPA zip did not contain a .tsv")
        df = pd.read_csv(zf.open(inner[0]), sep="\t")
    debug(f"HPA table loaded: shape={df.shape}, cols={list(df.columns)[:6]}...")
    req = {"Gene name", "Cell type", "nTPM"}
    miss = req - set(df.columns)
    if miss:
        raise SystemExit(f"HPA table missing columns: {miss}")
    df["nTPM"] = pd.to_numeric(df["nTPM"], errors="coerce").fillna(0.0)
    df["col"] = "human|" + df["Cell type"].astype(str)
    wide = df.pivot_table(
        index="Gene name", columns="col", values="nTPM", aggfunc="mean"
    ).fillna(0.0)
    wide = np.log1p(wide)
    wide.index.name = "gene_symbol"
    debug(f"HPA wide matrix ready: {wide.shape}")
    return wide


def _apply_ortholog_map(
    df: pd.DataFrame, map_csv: str, pig_prefix="pig|"
) -> pd.DataFrame:
    debug(f"Applying ortholog map: {map_csv}")
    m = pd.read_csv(map_csv)
    req = {"pig_symbol", "human_symbol"}
    if req - set(m.columns):
        raise SystemExit(f"Ortholog CSV must contain columns: {req}")
    m = m.dropna()
    human_cols = [c for c in df.columns if not c.startswith(pig_prefix)]
    pig_cols = [c for c in df.columns if c.startswith(pig_prefix)]
    if not pig_cols:
        debug("No pig columns found; skipping mapping.")
        return df
    P = df[pig_cols].copy()
    P = P.reset_index().rename(columns={"index": "pig_symbol"})
    P = P.merge(m, on="pig_symbol", how="inner")
    P = P.drop(columns=["pig_symbol"]).set_index("human_symbol")
    P = P.groupby(level=0).mean()
    H = df[human_cols].copy() if human_cols else pd.DataFrame()
    out = H.join(P, how="outer").fillna(0.0)
    out.index.name = "gene_symbol"
    debug(f"After ortholog mapping: {out.shape}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output Parquet wide reference")
    ap.add_argument(
        "--hpa-zip",
        default="https://v22.proteinatlas.org/download/rna_single_cell_type.tsv.zip",
    )
    ap.add_argument("--ortholog-csv", help="Optional pig→human map (CSV)")
    args = ap.parse_args()

    debug("Starting build_reference_from_public")
    human = _read_hpa_celltype_zip(args.hpa_zip)

    # (For now we’re doing human-only)
    ref = human
    debug(f"Reference built (human-only): shape={ref.shape}")

    if args.ortholog_csv:
        ref = _apply_ortholog_map(ref, args.ortholog_csv)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    ref.to_parquet(args.out)
    debug(f"Wrote {args.out} with shape {ref.shape}")
    debug("Done.")


if __name__ == "__main__":
    main()
