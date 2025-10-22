#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
from json_migrate import load_yaml, migrate_rows_from_config
import dask


def build_ddf(rows):
    import pandas as pd
    import dask.dataframe as dd

    df = pd.DataFrame.from_records(rows)
    # choose partitions based on cores / size heuristic
    nparts = max(1, (len(df) // 250_000) or 1)
    return dd.from_pandas(df, npartitions=nparts)


def write_output(ddf, out):
    fmt = out.get("format", "parquet")
    path = Path(out["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "parquet":
        ddf.to_parquet(path, write_index=False)
    elif fmt == "csv":
        ddf.to_csv(path, index=False, single_file=True)
    else:
        raise ValueError("output.format must be parquet or csv")


def main():
    ap = argparse.ArgumentParser(description="JSON→Dask migrator (config-driven).")
    ap.add_argument("-c", "--config", required=True)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    rows, stats = migrate_rows_from_config(cfg)

    ddf = build_ddf(rows)
    out_cfg = cfg.get("output")
    if out_cfg:
        write_output(ddf, out_cfg)
        print(
            f"[ok] dask wrote ~{len(rows)} rows → {out_cfg['format']} @ {out_cfg['path']}"
        )
    else:
        print(f"[ok] dask built ~{len(rows)} rows (no output)")


if __name__ == "__main__":
    main()
