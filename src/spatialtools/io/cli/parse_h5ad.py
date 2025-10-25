#!/usr/bin/env python3
from __future__ import annotations

"""
st-parse-h5ad

Minimal inspector for an AnnData .h5ad file with three subcommands:
- info: print dataset-level info
- list <store>: list keys/columns for obs|var|layers|obsm|varm|obsp|varp|uns
- head --what obs|var --n 10: show top rows

This is a lightweight version; additional exports will be added incrementally.
"""

import argparse
import sys
from typing import Any

import scanpy as sc


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect parts of an .h5ad")
    ap.add_argument("--h5ad", required=True, help="Path to .h5ad")
    sub = ap.add_subparsers(dest="cmd", required=False)

    ap_info = sub.add_parser("info")
    ap_list = sub.add_parser("list")
    ap_list.add_argument("store", choices=["obs", "var", "layers", "obsm", "varm", "obsp", "varp", "uns"], help="Which store to list")
    ap_head = sub.add_parser("head")
    ap_head.add_argument("--what", required=True, choices=["obs", "var"]) 
    ap_head.add_argument("--n", type=int, default=10)

    ap_eobs = sub.add_parser("export-obs")
    ap_eobs.add_argument("--out", required=True, help="Output CSV path")
    ap_eobs.add_argument("--cols", default=None, help="Comma-separated list of obs columns (default: all)")
    ap_eobs.add_argument("--id-header", default="cell_id", help="Header name for the index column")

    ap_evar = sub.add_parser("export-var")
    ap_evar.add_argument("--out", required=True, help="Output CSV path")
    ap_evar.add_argument("--cols", default=None, help="Comma-separated list of var columns (default: all)")
    ap_evar.add_argument("--id-header", default="gene_id", help="Header name for the index column")

    ap_x = sub.add_parser("export-X")
    ap_x.add_argument("--out", required=True, help="Output file path (.mtx)")
    ap_x.add_argument("--fmt", choices=["mtx"], default="mtx")
    ap_x.add_argument("--layer", default=None, help="Matrix layer to export (default: X)")
    ap_x.add_argument("--include-ids", action="store_true", help="Also write obs/var indices alongside the MTX")

    args = ap.parse_args()

    adata = sc.read_h5ad(args.h5ad, backed=None)
    cmd = args.cmd or "info"
    if cmd == "info":
        print(f"path: {args.h5ad}")
        print(f"shape: {adata.n_obs} x {adata.n_vars}")
        print(f"obs columns: {list(adata.obs.columns)}")
        print(f"var columns: {list(adata.var.columns)}")
        print(f"layers: {list(adata.layers.keys())}")
        print(f"obsm: {list(adata.obsm.keys())}")
        print(f"varm: {list(adata.varm.keys())}")
        print(f"obsp: {list(adata.obsp.keys())}")
        print(f"varp: {list(adata.varp.keys())}")
        print(f"uns keys: {list(adata.uns.keys())}")
        return
    if cmd == "list":
        store = args.store
        if store == "obs":
            print("\n".join(map(str, adata.obs.columns.tolist())))
        elif store == "var":
            print("\n".join(map(str, adata.var.columns.tolist())))
        elif store == "layers":
            print("\n".join(map(str, list(adata.layers.keys()))))
        elif store == "obsm":
            print("\n".join(map(str, list(adata.obsm.keys()))))
        elif store == "varm":
            print("\n".join(map(str, list(adata.varm.keys()))))
        elif store == "obsp":
            print("\n".join(map(str, list(adata.obsp.keys()))))
        elif store == "varp":
            print("\n".join(map(str, list(adata.varp.keys()))))
        elif store == "uns":
            print("\n".join(map(str, list(adata.uns.keys()))))
        return
    if cmd == "head":
        if args.what == "obs":
            print(adata.obs.head(args.n).to_csv(index=True))
        else:
            print(adata.var.head(args.n).to_csv(index=True))
        return
    if cmd == "export-obs":
        cols = None
        if args.cols:
            cols = [c.strip() for c in args.cols.split(",") if c.strip()]
        df = adata.obs.copy()
        if cols:
            missing = [c for c in cols if c not in df.columns]
            if missing:
                print(f"[warn] missing obs cols: {missing}")
            cols = [c for c in cols if c in df.columns]
        else:
            cols = list(df.columns)
        out = df[cols].copy()
        out.insert(0, args.id_header, adata.obs_names.astype(str))
        out.to_csv(args.out, index=False)
        print(f"[export-obs] wrote {args.out}")
        return
    if cmd == "export-var":
        cols = None
        if args.cols:
            cols = [c.strip() for c in args.cols.split(",") if c.strip()]
        df = adata.var.copy()
        if cols:
            missing = [c for c in cols if c not in df.columns]
            if missing:
                print(f"[warn] missing var cols: {missing}")
            cols = [c for c in cols if c in df.columns]
        else:
            cols = list(df.columns)
        out = df[cols].copy()
        out.insert(0, args.id_header, adata.var_names.astype(str))
        out.to_csv(args.out, index=False)
        print(f"[export-var] wrote {args.out}")
        return
    if cmd == "export-X":
        if args.fmt != "mtx":
            print("[export-X] only .mtx format is supported at this time", file=sys.stderr)
            sys.exit(2)
        try:
            import scipy.sparse as sp
            from scipy.io import mmwrite
        except Exception as e:
            print("[export-X] requires scipy installed", file=sys.stderr)
            sys.exit(2)
        X = adata.layers[args.layer] if (args.layer and args.layer in adata.layers) else adata.X
        if not sp.issparse(X):
            # Avoid accidental densification
            print("[export-X] refusing to write dense matrix; convert to MTX externally or provide a sparse layer", file=sys.stderr)
            sys.exit(3)
        mmwrite(args.out, X)
        print(f"[export-X] wrote {args.out}")
        if args.include_ids:
            base = args.out
            obs_path = base + ".obs_ids.txt"
            var_path = base + ".var_ids.txt"
            with open(obs_path, "w", encoding="utf-8") as f:
                for i in adata.obs_names.astype(str):
                    f.write(str(i) + "\n")
            with open(var_path, "w", encoding="utf-8") as f:
                for j in adata.var_names.astype(str):
                    f.write(str(j) + "\n")
            print(f"[export-X] wrote {obs_path} and {var_path}")
        return
    print(f"Unknown command: {cmd}")
    sys.exit(2)


if __name__ == "__main__":
    main()
