#!/usr/bin/env python
"""
AnnData CLI — a small, dependency-light command-line parser for AnnData (.h5ad) files.

This tool inspects and exports parts of an AnnData object WITHOUT requiring pandas.
It understands all standard AnnData containers: .X, .obs, .var, .layers, .obsm, .varm, .obsp, .varp, and .uns.

Key commands:
  info              Summarize shapes, dtypes, and keys (optionally JSON)
  list              List keys/columns from obs|var|layers|obsm|varm|obsp|varp|uns
  head              Show top rows of obs/var or a printable uns value
  export-obs        Export obs columns to CSV (customizable ID header)
  export-var        Export var columns to CSV (customizable ID header)
  export-X          Export X or a named layer to MatrixMarket (.mtx) or CSV
  export-mapping    Export a matrix from obsm/varm/obsp/varp (fully configurable)
  export-uns        Export a value under .uns (or a dotted path) to JSON
  var-json-keys     Discover nested/dotted key paths in JSON-like var columns

Examples:
  ./anndata_cli.py -i data.h5ad info
  ./anndata_cli.py -i data.h5ad info --json > summary.json
  ./anndata_cli.py -i data.h5ad list var
  ./anndata_cli.py -i data.h5ad head --what obs --n 10
  ./anndata_cli.py -i data.h5ad export-obs --cols sample,cluster --id-header cell_id -o obs.csv
  ./anndata_cli.py -i data.h5ad export-X --fmt mtx -o matrix.mtx
  ./anndata_cli.py -i data.h5ad export-mapping --store obsm --key X_umap --axis obs --col-prefix umap --id-header cell_id -o umap.csv
  ./anndata_cli.py -i data.h5ad export-uns --key neighbors.params -o neighbors.json
  ./anndata_cli.py -i data.h5ad var-json-keys --cols gene_ids,feature_types --dump var_schema.yaml
"""

import argparse, sys, json, csv, re
from typing import Any, Optional, Set, List, Iterable
from pprint import pprint

# --- imports (guarded for clearer error) --------------------------------------
try:
    import scanpy as sc
    import anndata as ad  # noqa: F401
    import numpy as np
    from scipy import sparse
    from scipy.io import mmwrite
except Exception as e:
    sys.stderr.write(f"[ImportError] {e}\n")
    sys.stderr.write("Ensure your environment has: scanpy, anndata, numpy, scipy\n")
    sys.exit(1)


# --- basic IO -----------------------------------------------------------------
def load_anndata(path: str):
    try:
        return sc.read_h5ad(path)
    except Exception as e:
        sys.stderr.write(f"[ERROR] Failed to read AnnData (.h5ad) at {path}: {e}\n")
        sys.exit(2)


# --- small utilities ----------------------------------------------------------
def is_sparse(x) -> bool:
    return sparse.issparse(x)


def _decode_if_bytes(x: Any) -> Any:
    return x.decode("utf-8", "ignore") if isinstance(x, (bytes, bytearray)) else x


def write_csv_matrix_dense(
    out_path: str,
    arr,
    header: Optional[List[str]] = None,
    index: Optional[List[str]] = None,
):
    """Write a dense 2D array to CSV with optional header row and index column."""
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        if header is not None:
            w.writerow(([""] if index is not None else []) + list(header))
        n_rows = arr.shape[0]
        for i in range(n_rows):
            row = np.asarray(arr[i]).ravel().tolist()
            if index is not None:
                w.writerow([index[i]] + row)
            else:
                w.writerow(row)


def _validate_columns(frame, cols: Optional[Iterable[str]], label: str) -> List[str]:
    """Return a validated list of columns from a dataframe-like object; warn for missing."""
    available = set(frame.columns)
    if cols is None:
        return list(frame.columns)
    clean = []
    for c in cols:
        if c in available:
            clean.append(c)
        else:
            sys.stderr.write(f"[warn] {label} column missing: {c}\n")
    return clean


# --- JSON-ish schema discovery -----------------------------------------------
def _parse_jsonish(x: Any) -> Any:
    """
    Accept dict/list as-is; if string looks like JSON, try json.loads; else return original scalar/string.
    """
    x = _decode_if_bytes(x)
    if isinstance(x, (dict, list)):
        return x
    if isinstance(x, str):
        s = x.strip()
        if (s.startswith("{") and s.endswith("}")) or (
            s.startswith("[") and s.endswith("]")
        ):
            try:
                return json.loads(s)
            except Exception:
                return x
    return x


_DOT_SAFE = re.compile(r"[^.\[\]]+")


def _flatten_keys(
    obj: Any, prefix: str = "", out: Optional[Set[str]] = None
) -> Set[str]:
    """
    Collect dotted key paths from nested dicts/lists.
      dict → prefix.key
      list → prefix[] (and recurse into a few elements)
    """
    if out is None:
        out = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            k2 = k if _DOT_SAFE.fullmatch(str(k)) else repr(k)
            p = f"{prefix}.{k2}" if prefix else str(k2)
            out.add(p)
            _flatten_keys(v, p, out)
    elif isinstance(obj, list):
        if not obj:
            return out
        out.add(f"{prefix}[]" if prefix else "[]")
        for v in obj[:5]:
            _flatten_keys(v, f"{prefix}[]" if prefix else "[]", out)
    return out


# --- summaries ----------------------------------------------------------------
def _matrix_summary(M):
    """Summarize a 2D array/sparse matrix without materializing data."""
    from scipy import sparse as sp

    s = {}
    try:
        shape = tuple(getattr(M, "shape", (None, None)))
    except Exception:
        shape = (None, None)
    s["shape"] = shape
    try:
        s["dtype"] = str(getattr(M, "dtype", None))
    except Exception:
        s["dtype"] = None
    if sp.issparse(M):
        s["format"] = getattr(M, "format", "sparse")
        nnz = int(getattr(M, "nnz", 0))
        s["nnz"] = nnz
        total = (shape[0] or 0) * (shape[1] or 0)
        s["density"] = (nnz / total) if total else None
    else:
        s["format"] = "dense"
    return s


def _frame_summary(df, sample_values=True):
    """Summarize a dataframe-like (obs/var) without reading full data."""
    cols = []
    try:
        names = list(df.columns)
    except Exception:
        names = []
    for name in names:
        item = {"name": str(name)}
        try:
            item["dtype"] = str(df[name].dtype)
        except Exception:
            item["dtype"] = None
        try:
            na = (
                int(getattr(df[name], "isna", lambda: None)().sum())
                if hasattr(df[name], "isna")
                else None
            )
            item["na_count"] = na
        except Exception:
            pass
        if sample_values:
            try:
                val = df[name].iloc[0]
                if isinstance(val, (bytes, bytearray)):
                    val = val.decode("utf-8", "ignore")
                item["example"] = str(val)
            except Exception:
                pass
        cols.append(item)
    out = {
        "n_rows": int(getattr(df, "shape", (0, 0))[0]),
        "n_cols": int(getattr(df, "shape", (0, 0))[1]),
        "columns": cols,
    }
    return out


def _mapping_store_summary(store):
    """Summarize a mapping-like store (layers/obsm/varm/obsp/varp)."""
    out = {}
    try:
        keys = list(store.keys())
    except Exception:
        keys = []
    for k in keys:
        try:
            out[str(k)] = _matrix_summary(store[k])
        except Exception:
            out[str(k)] = {"error": "unavailable"}
    return out


def _uns_summary(uns):
    """Lightweight type/shape summary of .uns (unstructured metadata)."""
    out = {}
    if not isinstance(uns, dict):
        return out
    for k, v in uns.items():
        entry = {"type": type(v).__name__}
        try:
            if hasattr(v, "shape"):
                entry["shape"] = tuple(v.shape)
            elif isinstance(v, dict):
                entry["n_keys"] = len(v)
            elif isinstance(v, (list, tuple)):
                entry["length"] = len(v)
        except Exception:
            pass
        out[str(k)] = entry
    return out


# --- commands -----------------------------------------------------------------
def cmd_info(adata, return_dict=True, print_json=False):
    """
    AnnData-aware summary with NO hard-coded keys.
    Returns a dict (for programmatic use) or prints JSON when --json is set.
    """
    try:
        n_obs = int(getattr(adata, "n_obs", adata.shape[0]))
    except Exception:
        n_obs = int(adata.shape[0])
    try:
        n_vars = int(getattr(adata, "n_vars", adata.shape[1]))
    except Exception:
        n_vars = int(adata.shape[1])

    info = {
        "format": "AnnData",
        "shape": {"n_obs": n_obs, "n_vars": n_vars},
        "X": _matrix_summary(adata.X),
        "layers": _mapping_store_summary(getattr(adata, "layers", {})),
        "obs": _frame_summary(getattr(adata, "obs", None))
        if hasattr(adata, "obs")
        else {},
        "var": _frame_summary(getattr(adata, "var", None))
        if hasattr(adata, "var")
        else {},
        "obsm": _mapping_store_summary(getattr(adata, "obsm", {})),
        "varm": _mapping_store_summary(getattr(adata, "varm", {})),
        "obsp": _mapping_store_summary(getattr(adata, "obsp", {})),
        "varp": _mapping_store_summary(getattr(adata, "varp", {})),
        "uns": _uns_summary(getattr(adata, "uns", {})),
        "keys": {
            "layers": list(getattr(adata, "layers", {}).keys()),
            "obs_columns": list(getattr(adata, "obs", {}).columns)
            if hasattr(adata, "obs")
            else [],
            "var_columns": list(getattr(adata, "var", {}).columns)
            if hasattr(adata, "var")
            else [],
            "obsm": list(getattr(adata, "obsm", {}).keys()),
            "varm": list(getattr(adata, "varm", {}).keys()),
            "obsp": list(getattr(adata, "obsp", {}).keys()),
            "varp": list(getattr(adata, "varp", {}).keys()),
            "uns": list(getattr(adata, "uns", {}).keys())
            if isinstance(getattr(adata, "uns", {}), dict)
            else [],
        },
    }

    if print_json:
        print(json.dumps(info, indent=2))
    return info if return_dict else None


def cmd_list(adata, what: str):
    lookups = {
        "obs": lambda: adata.obs.columns,
        "var": lambda: adata.var.columns,
        "layers": lambda: adata.layers.keys(),
        "obsm": lambda: adata.obsm.keys(),
        "varm": lambda: adata.varm.keys(),
        "obsp": lambda: adata.obsp.keys(),
        "varp": lambda: adata.varp.keys(),
        "uns": lambda: adata.uns.keys(),
    }
    if what not in lookups:
        sys.stderr.write(
            "list WHAT must be one of: obs,var,layers,obsm,varm,obsp,varp,uns\n"
        )
        sys.exit(5)
    for k in lookups[what]():
        print(k)


def cmd_head(adata, what="obs", n=5):
    """Print first N rows of obs/var, or pretty-print a value under uns:<key>."""
    if what == "obs":
        df = adata.obs
    elif what == "var":
        df = adata.var
    elif what.startswith("uns:"):
        key = what.split(":", 1)[1]
        val = adata.uns.get(key)
        if hasattr(val, "head"):
            print(val.head(n))  # pandas DF inside .uns
        else:
            pprint(val)
        return
    else:
        print(f"[ERROR] unknown target: {what}")
        return

    cols = list(df.columns)
    print(f"{what} columns: {cols}")
    idx = list(df.index[:n])
    arr = df.iloc[:n].to_numpy(dtype=object)
    print(f"\nTop {n} rows:")
    for i, row in zip(idx, arr):
        row_str = "\t".join(str(_decode_if_bytes(x)) for x in row)
        print(f"{i}\t{row_str}")


def export_table(
    frame,
    ids: List[str],
    out_path: str,
    id_header: str,
    cols: Optional[Iterable[str]],
    label: str,
):
    """Generic CSV exporter for obs/var frames (no hard-coded headers)."""
    keep = _validate_columns(frame, cols, label)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([id_header] + keep)
        data = frame[keep].to_numpy(dtype=object)
        for _id, row in zip(ids, data):
            w.writerow(
                [str(_id)]
                + ["" if x is None else str(_decode_if_bytes(x)) for x in row]
            )


def cmd_export_obs(adata, out_path: str, cols: Optional[Iterable[str]], id_header: str):
    export_table(adata.obs, list(adata.obs_names), out_path, id_header, cols, "obs")


def cmd_export_var(adata, out_path: str, cols: Optional[Iterable[str]], id_header: str):
    export_table(adata.var, list(adata.var_names), out_path, id_header, cols, "var")


def cmd_export_X(
    adata, out_path: str, layer: Optional[str], fmt: str, include_ids: bool
):
    M = adata.layers[layer] if layer else adata.X
    if fmt.lower() == "mtx":
        mmwrite(out_path, M)
    elif fmt.lower() == "csv":
        A = M.toarray() if is_sparse(M) else np.asarray(M)
        header = list(adata.var_names) if include_ids else None
        index = list(adata.obs_names) if include_ids else None
        write_csv_matrix_dense(out_path, A, header=header, index=index)
    else:
        sys.stderr.write("export-X: fmt must be 'mtx' or 'csv'\n")
        sys.exit(3)


def cmd_export_mapping_generic(
    adata,
    *,
    store: str,
    key: str,
    axis: str,
    out_path: str,
    col_prefix: str | None,
    id_header: str | None,
):
    """
    Export a matrix-like payload from obsm/varm/obsp/varp to CSV (no hard-coded assumptions).
    store:  obsm|varm|obsp|varp
    key:    key within the chosen store
    axis:   obs|var  (which index to use for row IDs)
    """
    container = getattr(adata, store, None)
    if container is None:
        sys.stderr.write(
            f"[ERROR] unknown store '{store}' (expected obsm|varm|obsp|varp)\n"
        )
        sys.exit(4)

    # Some stores are dict-like with .get(); others may behave like mappings.
    m = container.get(key) if hasattr(container, "get") else None
    if m is None:
        # fallback: try subscripting (e.g., numpy arrays keyed differently)
        try:
            m = container[key]  # type: ignore[index]
        except Exception:
            sys.stderr.write(f"[ERROR] {store} key not found: {key}\n")
            sys.exit(4)

    if axis == "obs":
        ids = list(adata.obs_names)
        default_id_header = "obs_id"
    elif axis == "var":
        ids = list(adata.var_names)
        default_id_header = "var_id"
    else:
        sys.stderr.write("[ERROR] axis must be 'obs' or 'var'\n")
        sys.exit(4)

    A = m.toarray() if is_sparse(m) else np.asarray(m)
    prefix = col_prefix if col_prefix is not None else key
    header = [f"{prefix}_{i}" for i in range(A.shape[1])]
    write_csv_matrix_dense(out_path, A, header=header, index=ids)

    # Patch first header cell for custom id header
    desired = id_header if id_header else default_id_header
    with open(out_path, "r", newline="") as f:
        rows = list(csv.reader(f))
    if rows:
        rows[0] = [desired] + rows[0][1:]
    with open(out_path, "w", newline="") as f:
        csv.writer(f).writerows(rows)


def get_uns_path(uns, dotted: str):
    """Resolve dotted path inside .uns (e.g., 'neighbors.params')."""
    cur = uns
    if dotted.strip() == "":
        return cur
    parts = dotted.split(".")
    for p in parts:
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        else:
            raise KeyError(f"uns path not found: {dotted}")
    return cur


def cmd_export_uns(adata, dotted: str, out_path: str):
    try:
        val = get_uns_path(adata.uns, dotted)
    except KeyError as e:
        sys.stderr.write(str(e) + "\n")
        sys.exit(6)

    def to_py(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if is_sparse(o):
            return o.toarray().tolist()
        if isinstance(o, (bytes, bytearray)):
            return o.decode("utf-8", "ignore")
        if isinstance(o, dict):
            return {k: to_py(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [to_py(v) for v in o]
        return o

    with open(out_path, "w") as f:
        json.dump(to_py(val), f, indent=2)


def cmd_var_json_keys(
    adata, columns: Optional[List[str]], max_rows: int, dump_path: Optional[str]
):
    """
    Inspect one or more adata.var columns. If entries are JSON-like (dict/list or JSON strings),
    collect the union of dotted keys. Prints keys only, not values.
    columns: list of var column names to inspect; if None/empty → ALL var columns.
    """
    if not columns:
        columns = list(adata.var.columns)

    requested = columns
    columns = [c for c in requested if c in adata.var.columns]
    missing = [c for c in requested if c not in adata.var.columns]
    for m in missing:
        sys.stderr.write(f"[warn] var column not found: {m}\n")
    if not columns:
        print("[error] no valid var columns to inspect")
        return

    all_out = {}
    lim = min(adata.n_vars, int(max_rows))

    for col in columns:
        keys: Set[str] = set()
        seen_json = 0
        scalars = 0
        colvals = adata.var[col].to_numpy(dtype=object)
        for v in colvals[:lim]:
            obj = _parse_jsonish(v)
            if isinstance(obj, (dict, list)):
                seen_json += 1
                _flatten_keys(obj, "", keys)
            else:
                scalars += 1

        print(f"\n=== var['{col}'] ===")
        if keys:
            print(
                f"discovered {len(keys)} key paths (scanned {lim}; json-like {seen_json}, scalars {scalars})"
            )
            for k in sorted(keys):
                print(f"  {k}")
            all_out[col] = sorted(keys)
        else:
            dtype = getattr(adata.var[col], "dtype", "unknown")
            print(f"No nested keys found; values look scalar (dtype={dtype}).")
            all_out[col] = []

    if dump_path:
        try:
            if dump_path.endswith((".yml", ".yaml")):
                import yaml  # optional

                with open(dump_path, "w") as f:
                    yaml.safe_dump(all_out, f, sort_keys=True)
            else:
                with open(dump_path, "w") as f:
                    json.dump(all_out, f, indent=2)
            print(f"\n[ok] schema written to {dump_path}")
        except Exception as e:
            print(f"[warn] could not write schema to {dump_path}: {e}")


# --- argparse / main ----------------------------------------------------------
def build_parser():
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument(
        "-i", "--input", required=True, help="Path to AnnData .h5ad file"
    )

    p = argparse.ArgumentParser(
        description="AnnData CLI — parse and export AnnData (.h5ad) contents."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("info", parents=[parent], help="Summarize AnnData object")
    pi.add_argument(
        "--json", action="store_true", help="Print JSON summary instead of text"
    )

    phead = sub.add_parser(
        "head", parents=[parent], help="Show first few rows of obs/var/uns"
    )
    phead.add_argument(
        "--what", default="obs", help="Target: obs | var | uns:<key> (default: obs)"
    )
    phead.add_argument("--n", type=int, default=5, help="Number of rows to show")

    pl = sub.add_parser("list", parents=[parent], help="List keys/columns")
    pl.add_argument("what", help="obs|var|layers|obsm|varm|obsp|varp|uns")

    peo = sub.add_parser(
        "export-obs", parents=[parent], help="Export obs columns to CSV"
    )
    peo.add_argument("--cols", default="", help="Comma-separated list (default: all)")
    peo.add_argument(
        "--id-header", default="obs_id", help="Header for first (ID) column"
    )
    peo.add_argument("-o", "--out", required=True)

    pev = sub.add_parser(
        "export-var", parents=[parent], help="Export var columns to CSV"
    )
    pev.add_argument("--cols", default="", help="Comma-separated list (default: all)")
    pev.add_argument(
        "--id-header", default="var_id", help="Header for first (ID) column"
    )
    pev.add_argument("-o", "--out", required=True)

    pex = sub.add_parser("export-X", parents=[parent], help="Export X or a named layer")
    pex.add_argument("--layer", default="", help="Layer name (optional)")
    pex.add_argument("--fmt", choices=["mtx", "csv"], default="mtx")
    pex.add_argument(
        "--include-ids",
        action="store_true",
        help="Include obs/var ids in CSV header/index",
    )
    pex.add_argument("-o", "--out", required=True)

    pem = sub.add_parser(
        "export-mapping",
        parents=[parent],
        help="Export a matrix from obsm/varm/obsp/varp (fully configurable)",
    )
    pem.add_argument(
        "--store",
        required=True,
        choices=["obsm", "varm", "obsp", "varp"],
        help="Which store to pull from",
    )
    pem.add_argument("--key", required=True, help="Key within the store")
    pem.add_argument(
        "--axis",
        default="obs",
        choices=["obs", "var"],
        help="Which axis to use for row IDs",
    )
    pem.add_argument(
        "--col-prefix",
        default=None,
        help="Prefix for column headers (default: the key)",
    )
    pem.add_argument(
        "--id-header",
        default=None,
        help="Override first-column header (default: obs_id/var_id)",
    )
    pem.add_argument("-o", "--out", required=True)

    peuns = sub.add_parser(
        "export-uns", parents=[parent], help="Export a value from .uns to JSON"
    )
    peuns.add_argument(
        "--key", default="", help="Dotted path into .uns (empty = whole .uns)"
    )
    peuns.add_argument("-o", "--out", required=True)

    pkeys = sub.add_parser(
        "var-json-keys",
        parents=[parent],
        help="Discover nested key names inside var columns (JSON-like values)",
    )
    pkeys.add_argument(
        "--cols",
        default="",
        help="Comma-separated var columns (default: ALL var columns)",
    )
    pkeys.add_argument(
        "--max-rows",
        type=int,
        default=10000,
        help="Max var rows to scan (default: 10000)",
    )
    pkeys.add_argument(
        "--dump",
        default="",
        help="Optional path to write discovered keys (.json or .yaml)",
    )

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    adata = load_anndata(args.input)

    if args.cmd == "info":
        cmd_info(adata, return_dict=not args.json, print_json=args.json)

    elif args.cmd == "list":
        cmd_list(adata, args.what)

    elif args.cmd == "head":
        cmd_head(adata, args.what, args.n)

    elif args.cmd == "export-obs":
        cols = [c for c in args.cols.split(",") if c.strip()] if args.cols else None
        cmd_export_obs(adata, args.out, cols, args.id_header)

    elif args.cmd == "export-var":
        cols = [c for c in args.cols.split(",") if c.strip()] if args.cols else None
        cmd_export_var(adata, args.out, cols, args.id_header)

    elif args.cmd == "export-X":
        layer = args.layer or None
        cmd_export_X(adata, args.out, layer, args.fmt, args.include_ids)

    elif args.cmd == "export-mapping":
        cmd_export_mapping_generic(
            adata,
            store=args.store,
            key=args.key,
            axis=args.axis,
            out_path=args.out,
            col_prefix=args.col_prefix,
            id_header=args.id_header,
        )

    elif args.cmd == "export-uns":
        cmd_export_uns(adata, args.key, args.out)

    elif args.cmd == "var-json-keys":
        cols = (
            [c.strip() for c in args.cols.split(",") if c.strip()]
            if args.cols
            else None
        )
        dump_path = args.dump if args.dump else None
        cmd_var_json_keys(
            adata, columns=cols, max_rows=args.max_rows, dump_path=dump_path
        )

    else:
        sys.exit(7)


if __name__ == "__main__":
    main()
