#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
from json_migrate import load_yaml, migrate_rows_from_config


def build_df(rows):
    import pandas as pd

    return pd.DataFrame.from_records(rows)


def write_output(df, out):
    fmt = out.get("format", "parquet")
    path = Path(out["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "parquet":
        df.to_parquet(path, index=False)
    elif fmt == "csv":
        df.to_csv(path, index=False)
    else:
        raise ValueError("output.format must be parquet or csv")


def main():
    ap = argparse.ArgumentParser(description="JSON→Pandas migrator (config-driven).")
    ap.add_argument("-c", "--config", required=True)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    rows, stats = migrate_rows_from_config(cfg)

    df = build_df(rows)

    # optional dtype enforcement
    dtypes = cfg.get("dtypes", {})
    if dtypes:
        df = df.astype(dtypes)

    out_cfg = cfg.get("output")
    if out_cfg:
        write_output(df, out_cfg)
        print(
            f"[ok] pandas wrote {len(df)} rows → {out_cfg['format']} @ {out_cfg['path']}"
        )
    else:
        print(f"[ok] pandas built {len(df)} rows (no output)")


if __name__ == "__main__":
    main()
