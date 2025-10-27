#!/usr/bin/env python3
from __future__ import annotations

"""
st-celltyping

Run cluster-based labeling using gene_info markers with a Scanpy fallback
for cluster markers. Writes labels back to the h5ad and optionally writes a
new output .h5ad.
"""

import argparse
from pathlib import Path
import os
from typing import List, Tuple, Optional
import scanpy as sc
import numpy as np

from spatialtools.celltyping.gene_info_adapter import run_celltyping_with_gene_info
from spatialtools.common.paths import normalize_path
from spatialtools.common.config import load_config, resolve_paths, cfg_value
import pandas as pd


def main() -> None:
    def _read_markers_file(p: Path) -> pd.DataFrame:
        s = str(p).lower()
        if s.endswith(".parquet"):
            return pd.read_parquet(p)
        if s.endswith(".csv"):
            return pd.read_csv(p)
        if s.endswith(".tsv") or s.endswith(".txt"):
            return pd.read_csv(p, sep="\t")
        if s.endswith(".rds"):
            try:
                import pyreadr  # type: ignore
            except Exception:
                raise SystemExit("[st-celltyping] Need 'pyreadr' to read .rds markers. pip install pyreadr")
            res = pyreadr.read_r(p)
            obj = None
            for _, v in res.items():
                obj = v
                break
            if obj is None:
                raise SystemExit(f"[st-celltyping] .rds file empty or unreadable: {p}")
            if not isinstance(obj, pd.DataFrame):
                raise SystemExit(f"[st-celltyping] .rds does not contain a data.frame: {p}")
            return obj
        raise SystemExit(f"[st-celltyping] Unsupported markers file: {p}")
    ap = argparse.ArgumentParser(description="Cell typing via gene_info markers")
    ap.add_argument("--h5ad", required=True, type=Path)
    ap.add_argument(
        "--markers",
        default=None,
        type=Path,
        help="Optional explicit markers file (Parquet/CSV/TSV)",
    )
    ap.add_argument(
        "--category",
        default=None,
        help="Override category/species name to use from config",
    )
    ap.add_argument(
        "--species",
        default=None,
        help="Species label to pass to classifier (defaults to category)",
    )
    ap.add_argument("--n-top-markers", type=int, default=50)
    ap.add_argument("--compute-scores", action="store_true")
    ap.add_argument("--out-h5ad", default=None, type=Path)
    ap.add_argument(
        "--export-markers-parquet",
        default=None,
        type=Path,
        help="If set, write the resolved markers to this Parquet file as a combined atlas",
    )
    ap.add_argument(
        "--config",
        default=None,
        type=Path,
        help="YAML config to locate cell-typing references",
    )
    ap.add_argument("--debug", action="store_true", help="Verbose debug logging of typing steps")
    # Labeling strategy and speed-ups
    ap.add_argument(
        "--engine",
        default="scanpy",
        choices=["scanpy", "gene_info"],
        help="Typing engine to use for cluster mode (default: scanpy)",
    )
    ap.add_argument(
        "--label-mode",
        default="cluster",
        choices=["cluster", "cell", "none", "external"],
        help="How to assign labels: cluster (default), per-cell only (cell/none), or external (e.g., CellTypist)",
    )
    ap.add_argument(
        "--cluster-key",
        default=None,
        help="Use this obs column as an existing cluster key (e.g., 'leiden')",
    )
    ap.add_argument(
        "--clusters-from",
        default=None,
        type=Path,
        help="Path to H5AD or CSV with cluster assignments to import",
    )
    ap.add_argument(
        "--neighbors-from-h5ad",
        default=None,
        type=Path,
        help="Path to H5AD that contains precomputed neighbors graphs to reuse",
    )
    # External engines
    ap.add_argument(
        "--external-engine",
        default=None,
        choices=["celltypist"],
        help="External typing engine to use when --label-mode=external",
    )
    ap.add_argument(
        "--celltypist-model",
        default=None,
        type=Path,
        help="Path to CellTypist model if using external engine",
    )
    # Wide-table marker parsing controls
    ap.add_argument(
        "--wide-top-k",
        type=int,
        default=50,
        help="When parsing wide TSVs (genes x cell_types), take top-K genes per cell_type column",
    )
    ap.add_argument(
        "--wide-min-value",
        type=float,
        default=None,
        help="Optional minimum value threshold to include a gene as a marker in wide TSVs",
    )
    args = ap.parse_args()

    # Resolve config and category
    cfg = resolve_paths(load_config(args.config)) if args.config else {}
    category = (
        args.category or cfg_value(cfg, "celltyping.active_category", None) or "human"
    )
    species = args.species or category
    if args.debug:
        print(f"[st-celltyping][dbg] category={category} species={species}")

    # Resolve markers
    markers_df = None
    markers_path = None
    if args.markers is not None:
        markers_path = normalize_path(args.markers)
    else:
        # Use config-driven selection
        base_dir = normalize_path(
            cfg_value(
                cfg, "celltyping.base_dir", "/mnt/c/Users/jpl263/data/refs/cell_typing"
            )
        )
        cat_rules = None
        for item in cfg_value(cfg, "celltyping.categories", []) or []:
            try:
                if str(item.get("name")) == str(category):
                    cat_rules = item
                    break
            except Exception:
                continue
        cat_dir = base_dir / category
        combined = None
        if cat_rules and cat_rules.get("combined_file"):
            combined = cat_rules.get("combined_file")
            # Absolute or relative to category dir
            combined_path = normalize_path(combined)
            if not combined_path.exists():
                combined_path = normalize_path(cat_dir / combined)
            if combined_path.exists():
                markers_path = combined_path
        # If no explicit combined file, but an RDS is present in the category dir, prefer it
        if markers_path is None:
            try:
                rds_files = sorted([p for p in cat_dir.glob("*.rds") if p.is_file()])
                if rds_files:
                    markers_path = normalize_path(rds_files[0])
                    if args.debug:
                        print(f"[st-celltyping][dbg] using RDS markers: {markers_path}")
            except Exception:
                pass
        if markers_path is None:
            # Collect TSV files with include/exclude rules
            include = (cat_rules.get("include") if cat_rules else None) or []
            exclude = (cat_rules.get("exclude") if cat_rules else None) or []

            def _gather_tsvs(root: Path, patterns: List[str]) -> List[Path]:
                out: List[Path] = []
                if not patterns:
                    out = list(root.rglob("*.tsv"))
                else:
                    for inc in patterns:
                        p = normalize_path(root / inc)
                        if p.exists() and p.is_dir():
                            out.extend(list(p.rglob("*.tsv")))
                        elif p.exists() and p.is_file() and p.suffix.lower() == ".tsv":
                            out.append(p)
                        else:
                            # treat as glob relative to root (could match files or dirs)
                            out.extend(
                                [
                                    x
                                    for x in root.rglob(inc)
                                    if x.suffix.lower() == ".tsv" and x.is_file()
                                ]
                            )
                # Filter to files only; avoid directories that happen to end with .tsv
                out = [q for q in out if q.is_file() and q.suffix.lower() == ".tsv"]
                # Dedupe while preserving order
                seen = set()
                uniq: List[Path] = []
                for q in out:
                    if q not in seen:
                        uniq.append(q)
                        seen.add(q)
                return uniq

            candidates: List[Path] = _gather_tsvs(cat_dir, include)
            # Apply exclude filters (substring match or explicit path)
            excl_norm = [str(normalize_path(cat_dir / e)) for e in exclude]
            files: List[Path] = []
            for p in candidates:
                spath = str(p)
                if any(x in spath for x in exclude) or spath in excl_norm:
                    continue
                files.append(p)
            if not files and combined:
                raise SystemExit(
                    f"[st-celltyping] No TSVs found under {cat_dir} and combined_file not found: {combined}"
                )
            # Load TSVs and merge
            frames = []
            for f in files:
                try:
                    df = pd.read_csv(f, sep="\t")
                    frames.append(df)
                except Exception as e:
                    print(f"[st-celltyping] WARN: failed to read TSV: {f}: {e}")
            if not frames and combined:
                # fallback already tried combined when markers_path None. Re-check
                combined_path = normalize_path(cat_dir / combined)
                if combined_path.exists():
                    markers_path = combined_path
                else:
                    raise SystemExit(
                        f"[st-celltyping] No valid markers found for category '{category}'"
                    )
            elif frames:
                raw_df = pd.concat(frames, ignore_index=True)
                # Normalize/standardize marker columns robustly
                import re

                def _norm(s: str) -> str:
                    # normalize names: lowercase, non-alnum -> underscore, dedupe underscores
                    s2 = re.sub(r"[^0-9a-zA-Z]+", "_", s.lower()).strip("_")
                    s2 = re.sub(r"__+", "_", s2)
                    return s2

                def _standardize_markers(
                    df: pd.DataFrame, default_species: str
                ) -> pd.DataFrame:
                    cols = {_norm(c): c for c in df.columns}
                    # gene_symbol candidates
                    # Prefer human-readable symbols over generic 'gene' IDs when both exist.
                    # This improves matching to AnnData var_names which are commonly symbols.
                    gene_candidates = [
                        "gene_symbol",
                        "symbol",
                        "gene_name",
                        "hgnc_symbol",
                        "gene",
                        "gene_id",
                        "ensembl_gene_id",
                        "ensgid",
                        "enstid",
                        "geneid",
                    ]
                    ct_candidates = [
                        "cell_type_norm",
                        "cell_type",
                        "celltype",
                        "cell_type_display",
                        "celltype_norm",
                        "ct",
                    ]
                    sp_candidates = ["species", "organism"]
                    wt_candidates = ["weight", "score", "marker_weight"]

                    gene_col = next(
                        (cols[c] for c in gene_candidates if c in cols), None
                    )
                    ct_col = next((cols[c] for c in ct_candidates if c in cols), None)
                    sp_col = next((cols[c] for c in sp_candidates if c in cols), None)
                    wt_col = next((cols[c] for c in wt_candidates if c in cols), None)

                    if gene_col is None or ct_col is None:
                        return pd.DataFrame(
                            columns=["_NO_MARKERS_"]
                        )  # signal to try wide parsing

                    out = pd.DataFrame(
                        {
                            "gene_symbol": df[gene_col].astype(str),
                            "cell_type_norm": df[ct_col].astype(str),
                            "species": (
                                df[sp_col].astype(str) if sp_col else default_species
                            ),
                        }
                    )
                    if wt_col:
                        out["weight"] = (
                            pd.to_numeric(df[wt_col], errors="coerce")
                            .fillna(1.0)
                            .astype(float)
                        )
                    else:
                        out["weight"] = 1.0
                    return out

                std = _standardize_markers(raw_df, str(category))
                if "_NO_MARKERS_" in std.columns:
                    # Attempt wide-table parsing: treat df as genes x cell_types matrix
                    id_candidates = [
                        "gene_symbol",
                        "gene_name",
                        "symbol",
                        "hgnc_symbol",
                        "gene",
                        "gene_id",
                        "ensembl_gene_id",
                        "ensgid",
                    ]
                    cols_norm = {_norm(c): c for c in raw_df.columns}
                    id_col = next((cols_norm[c] for c in id_candidates if c in cols_norm), None)
                    if id_col is None:
                        print(
                            f"[st-celltyping] WARN: wide TSV detected but no gene id/symbol column found. Columns: {list(raw_df.columns)[:8]}..."
                        )
                        std = pd.DataFrame()
                    else:
                        val_cols = [
                            c
                            for c in raw_df.columns
                            if c != id_col
                            and c.lower()
                            not in ("species", "organism", "human_orthologs")
                        ]
                        # assemble long markers by top-K per column or threshold
                        long_rows = []
                        top_k = int(max(1, args.wide_top_k))
                        min_val = args.wide_min_value
                        # Optional: build a map from Ensembl IDs to human ortholog symbols (pig -> human)
                        id_to_symbol = None
                        if str(category).lower() == "pig" and "human_orthologs" in raw_df.columns:
                            # Choose a gene ID column present in the mapping
                            gid_key = None
                            for cand in ("ensembl_gene_id", "ensgid", "gene_id"):
                                if cand in raw_df.columns:
                                    gid_key = cand
                                    break
                            if gid_key is not None:
                                # Prepare cleaned mapping (strip Ensembl version suffix)
                                import re as _re
                                def _first_token(x: str) -> str:
                                    parts = [p for p in _re.split(r"[;|,\s]+", str(x)) if p]
                                    return parts[0] if parts else str(x)
                                mdf = raw_df[[gid_key, "human_orthologs"]].dropna().copy()
                                mdf[gid_key] = mdf[gid_key].astype(str).str.replace(r"\..*$", "", regex=True)
                                mdf["human_orthologs"] = mdf["human_orthologs"].astype(str).map(_first_token)
                                id_to_symbol = dict(zip(mdf[gid_key].astype(str), mdf["human_orthologs"].astype(str)))

                        for vc in val_cols:
                            series = pd.to_numeric(raw_df[vc], errors="coerce")
                            if min_val is not None:
                                mask = series.fillna(0) >= float(min_val)
                                genes = raw_df.loc[mask, id_col].astype(str).tolist()
                            else:
                                # take top-K values
                                svals = series.fillna(-1e30).to_numpy()
                                if svals.size == 0:
                                    continue
                                k = min(top_k, svals.size)
                                idx = np.argpartition(svals, -k)[-k:]
                                genes = raw_df.iloc[idx][id_col].astype(str).tolist()
                            # Clean the column name to a concise cell_type
                            ct_name = str(vc).split(".")[0].strip()
                            for g in genes:
                                # If mapping is available (pig), remap Ensembl IDs to human symbols
                                if id_to_symbol is not None:
                                    g_clean = str(g).split(".")[0]
                                    g = id_to_symbol.get(g_clean, g_clean)
                                long_rows.append(
                                    {
                                        "gene_symbol": g,
                                        "cell_type_norm": ct_name,
                                        "species": str(category),
                                        "weight": 1.0,
                                    }
                                )
                        std = pd.DataFrame(long_rows)
                else:
                    # Drop empties from skipped files
                    std = std.dropna(subset=["gene_symbol", "cell_type_norm"])  # type: ignore[arg-type]
                if std.empty and combined is None and markers_path is None:
                    raise SystemExit(
                        f"[st-celltyping] No usable markers after parsing TSVs under {cat_dir}. Provide a combined_file or adjust include/exclude."
                    )
                markers_df = std
        else:
            # An explicit markers_path was found. If it is an RDS, attempt to read and standardize now.
            mp = str(markers_path)
            if mp.lower().endswith(".rds"):
                try:
                    rdf: pd.DataFrame | None = None
                    # First attempt: pyreadr (fast for data.frames)
                    try:
                        import pyreadr  # type: ignore
                        res = pyreadr.read_r(markers_path)
                        obj = None
                        for _, v in res.items():
                            obj = v
                            break
                        if isinstance(obj, pd.DataFrame):
                            rdf = obj
                    except Exception:
                        rdf = None
                    # Second attempt: rpy2 (can read non-data.frame RDS)
                    if rdf is None:
                        try:
                            from rpy2.robjects import r as _r  # type: ignore
                            from rpy2.robjects import pandas2ri as _p2r  # type: ignore
                            _p2r.activate()
                            robj = _r['readRDS'](str(markers_path))
                            # Try direct conversion
                            try:
                                conv = _p2r.rpy2py(robj)
                                if isinstance(conv, pd.DataFrame):
                                    rdf = conv
                                else:
                                    rdf = None
                            except Exception:
                                rdf = None
                            # If object is a list-like, probe elements
                            if rdf is None and hasattr(robj, 'names'):
                                try:
                                    for nm in list(robj.names):
                                        try:
                                            elem = robj.rx2(nm)
                                            conv = _p2r.rpy2py(elem)
                                            if isinstance(conv, pd.DataFrame):
                                                rdf = conv
                                                break
                                        except Exception:
                                            continue
                                except Exception:
                                    pass
                        except Exception:
                            pass
                    if rdf is None:
                        raise SystemExit(
                            "[st-celltyping] Could not parse .rds markers. Install 'pyreadr' or 'rpy2', or provide TSV/Parquet."
                        )
                    # Apply the same standardization as TSV path
                    import re as _re
                    def _norm(s: str) -> str:
                        s2 = _re.sub(r"[^0-9a-zA-Z]+", "_", str(s).lower()).strip("_")
                        s2 = _re.sub(r"__+", "_", s2)
                        return s2
                    cols = {_norm(c): c for c in rdf.columns}
                    gene_candidates = [
                        "gene_symbol",
                        "symbol",
                        "gene_name",
                        "hgnc_symbol",
                        "gene",
                        "gene_id",
                        "ensembl_gene_id",
                        "ensgid",
                        "enstid",
                        "geneid",
                    ]
                    ct_candidates = [
                        "cell_type_norm",
                        "cell_type",
                        "celltype",
                        "cell_type_display",
                        "celltype_norm",
                        "ct",
                        "cluster",
                        "cluster_label",
                        "label",
                    ]
                    sp_candidates = ["species", "organism"]
                    wt_candidates = ["weight", "score", "marker_weight"]
                    gene_col = next((cols[c] for c in gene_candidates if c in cols), None)
                    ct_col = next((cols[c] for c in ct_candidates if c in cols), None)
                    sp_col = next((cols[c] for c in sp_candidates if c in cols), None)
                    wt_col = next((cols[c] for c in wt_candidates if c in cols), None)
                    if gene_col is not None and ct_col is not None:
                        std = pd.DataFrame({
                            "gene_symbol": rdf[gene_col].astype(str),
                            "cell_type_norm": rdf[ct_col].astype(str),
                            "species": (rdf[sp_col].astype(str) if sp_col else str(category)),
                        })
                        std["weight"] = (
                            pd.to_numeric(rdf[wt_col], errors="coerce").fillna(1.0).astype(float)
                        ) if wt_col else 1.0
                        markers_df = std.dropna(subset=["gene_symbol", "cell_type_norm"])  # type: ignore[arg-type]
                    else:
                        # Attempt wide parsing (genes x cell_types)
                        id_candidates = [
                            "gene_symbol",
                            "gene_name",
                            "symbol",
                            "hgnc_symbol",
                            "gene",
                            "gene_id",
                            "ensembl_gene_id",
                            "ensgid",
                        ]
                        id_col = next((cols[c] for c in id_candidates if c in cols), None)
                        if id_col is None:
                            raise SystemExit(
                                f"[st-celltyping] .rds markers wide-table lacks a gene id column. Columns: {list(rdf.columns)[:12]}"
                            )
                        val_cols = [c for c in rdf.columns if c != id_col and str(c).lower() not in ("species", "organism", "human_orthologs")]
                        top_k = int(max(1, args.wide_top_k))
                        min_val = args.wide_min_value
                        long_rows = []
                        import numpy as _np
                        # Optional mapping from ID -> human symbols if provided
                        id_to_symbol = None
                        if "human_orthologs" in rdf.columns:
                            import re as _re
                            def _first_token(x: str) -> str:
                                parts = [p for p in _re.split(r"[;|,\s]+", str(x)) if p]
                                return parts[0] if parts else str(x)
                            mdf = rdf[[id_col, "human_orthologs"]].dropna().copy()
                            mdf[id_col] = mdf[id_col].astype(str).str.replace(r"\..*$", "", regex=True)
                            mdf["human_orthologs"] = mdf["human_orthologs"].astype(str).map(_first_token)
                            id_to_symbol = dict(zip(mdf[id_col].astype(str), mdf["human_orthologs"].astype(str)))
                        for vc in val_cols:
                            series = pd.to_numeric(rdf[vc], errors="coerce")
                            if min_val is not None:
                                mask = series.fillna(0) >= float(min_val)
                                genes = rdf.loc[mask, id_col].astype(str).tolist()
                            else:
                                svals = series.fillna(-1e30).to_numpy()
                                if svals.size == 0:
                                    continue
                                k = min(top_k, svals.size)
                                idx = _np.argpartition(svals, -k)[-k:]
                                genes = rdf.iloc[idx][id_col].astype(str).tolist()
                            ct_name = str(vc).split(".")[0].strip()
                            for g in genes:
                                g_clean = str(g).split(".")[0]
                                if id_to_symbol is not None:
                                    g_clean = id_to_symbol.get(g_clean, g_clean)
                                long_rows.append({
                                    "gene_symbol": g_clean,
                                    "cell_type_norm": ct_name,
                                    "species": str(category),
                                    "weight": 1.0,
                                })
                        markers_df = pd.DataFrame(long_rows)
                except Exception as e:
                    raise SystemExit(f"[st-celltyping] Failed to read/process RDS markers: {e}")
    # Debug markers summary
    if args.debug:
        if markers_df is not None and not markers_df.empty:
            try:
                n_ct = markers_df["cell_type_norm"].nunique()
            except Exception:
                n_ct = "?"
            print(f"[st-celltyping][dbg] resolved markers_df shape={markers_df.shape} unique_ct={n_ct}")
        elif markers_path is not None:
            print(f"[st-celltyping][dbg] using markers_path={markers_path}")
        else:
            print("[st-celltyping][dbg] WARN: no markers resolved")

    # Optionally export markers selection to Parquet for reuse
    if args.export_markers_parquet is not None:
        export_path = normalize_path(args.export_markers_parquet)
        if markers_df is not None:
            df_to_write = markers_df
        elif markers_path is not None:
            # Read the file and write back in Parquet
            mp = str(markers_path)
            if mp.lower().endswith(".parquet"):
                df_to_write = pd.read_parquet(markers_path)
            elif mp.lower().endswith(".csv"):
                df_to_write = pd.read_csv(markers_path)
            else:
                df_to_write = pd.read_csv(markers_path, sep="\t")
        else:
            raise SystemExit("[st-celltyping] No markers resolved to export")
        export_path.parent.mkdir(parents=True, exist_ok=True)
        df_to_write.to_parquet(export_path, index=False)
        print(f"[st-celltyping] exported markers to {export_path}")

    # Resolve and validate input path (.h5ad/.hd5a)
    in_path = normalize_path(args.h5ad)
    if not in_path.exists():
        alt = None
        if in_path.suffix.lower() == ".hd5a":
            alt = in_path.with_suffix(".h5ad")
        elif in_path.suffix.lower() == ".h5ad":
            alt = in_path.with_suffix(".hd5a")
        if alt is not None and alt.exists():
            if args.debug:
                print(f"[st-celltyping][dbg] input not found: {in_path}. Using alternate: {alt}")
            in_path = alt
    if not in_path.exists():
        raise SystemExit(f"[st-celltyping] Input .h5ad not found: {in_path}")

    adata = sc.read_h5ad(str(in_path), backed=None)
    if args.debug:
        print(f"[st-celltyping][dbg] adata shape: {adata.n_obs} cells x {adata.n_vars} genes")
    # Optionally import neighbors (precomputed) for faster Leiden
    if args.neighbors_from_h5ad:
        try:
            src = sc.read_h5ad(
                str(normalize_path(args.neighbors_from_h5ad)), backed="r"
            )
            if "neighbors" in src.uns and "connectivities" in src.obsp:
                adata.uns["neighbors"] = src.uns["neighbors"]
                adata.obsp["connectivities"] = src.obsp["connectivities"]
                if "distances" in src.obsp:
                    adata.obsp["distances"] = src.obsp["distances"]
                print(
                    "[st-celltyping] Reused precomputed neighbors from --neighbors-from-h5ad"
                )
        except Exception as e:
            print(
                f"[st-celltyping] WARN: failed to import neighbors from {args.neighbors_from_h5ad}: {e}"
            )
    # Optionally import clusters from H5AD/CSV
    imported_cluster_key = None
    if args.clusters_from:
        p = normalize_path(args.clusters_from)
        try:
            if p.suffix.lower() == ".h5ad":
                src = sc.read_h5ad(str(p), backed="r")
                cand = [args.cluster_key] if args.cluster_key else []
                cand += ["leiden", "louvain", "cluster"]
                imported_cluster_key = next(
                    (k for k in cand if k and k in src.obs), None
                )
                if imported_cluster_key:
                    adata.obs[imported_cluster_key] = src.obs.reindex(
                        adata.obs_names.astype(str)
                    )[imported_cluster_key]
                    print(
                        f"[st-celltyping] Imported clusters '{imported_cluster_key}' from {p}"
                    )
            else:
                import pandas as _pd

                dfc = _pd.read_csv(p)
                cols = {c.lower(): c for c in dfc.columns}
                cell_col = cols.get("cell_id", list(dfc.columns)[0])
                ckey = (
                    args.cluster_key
                    or cols.get("leiden")
                    or cols.get("louvain")
                    or cols.get("cluster")
                    or list(dfc.columns)[1]
                )
                m = dfc.set_index(dfc[cell_col].astype(str))[ckey]
                adata.obs[ckey] = m.reindex(adata.obs_names.astype(str))
                imported_cluster_key = ckey
                print(f"[st-celltyping] Imported clusters '{ckey}' from CSV {p}")
        except Exception as e:
            print(f"[st-celltyping] WARN: failed to import clusters from {p}: {e}")

    # Try gene_info engine first; if unavailable, fall back to pure-Scanpy scoring
    def _score_with_scanpy(adata, assign_clusters: bool = True):
        import scanpy as sc
        import numpy as np

        # Build marker sets dict from markers_df or markers_path
        mdf = None
        if markers_df is not None:
            mdf = markers_df.copy()
        elif markers_path is not None:
            mdf = _read_markers_file(markers_path)
        if mdf is None or mdf.empty:
            raise SystemExit(
                "[st-celltyping] No marker data available for Scanpy fallback"
            )

        # Filter to requested species if column exists
        if "species" in mdf.columns:
            mdf = mdf[
                mdf["species"].astype(str).str.lower() == str(species).lower()
            ].copy()
        # Build map: key = cell_type_norm, value = list of gene symbols
        if "gene_symbol" not in mdf.columns or "cell_type_norm" not in mdf.columns:
            raise SystemExit(
                "[st-celltyping] Markers missing required columns for Scanpy fallback"
            )
        marker_sets = {
            ct: sub["gene_symbol"].astype(str).tolist()
            for ct, sub in mdf.groupby("cell_type_norm")
        }
        if args.debug:
            print(f"[st-celltyping][dbg] marker_sets={len(marker_sets)}")
        # Resolve symbols present in adata
        syms = (
            adata.var["gene_symbol"].astype(str).values
            if "gene_symbol" in adata.var.columns
            else adata.var_names.astype(str).values
        )
        sym_index = pd.Index(syms)
        score_names: list[str] = []
        score_arrays: list[np.ndarray] = []
        zero_sets = 0
        present_counts: dict[str, int] = {}
        for ct, genes in marker_sets.items():
            genes_present = sym_index.intersection(
                pd.Index([str(g) for g in genes])
            ).tolist()
            present_counts[str(ct)] = len(genes_present)
            score_names.append(str(ct))
            if not genes_present:
                # keep zeros without touching adata.obs
                score_arrays.append(np.zeros((adata.n_obs,), dtype=float))
                zero_sets += 1
                continue
            tmp_col = f"sc_tmp__{hash(ct) & 0xFFFF:x}"
            sc.tl.score_genes(
                adata, gene_list=genes_present, score_name=tmp_col, use_raw=False
            )
            # capture values then remove the temp column to limit fragmentation
            vals = adata.obs[tmp_col].to_numpy(dtype=float, copy=True)
            score_arrays.append(vals)
            try:
                del adata.obs[tmp_col]
            except Exception:
                pass
        # Assemble matrix once
        import pandas as _pd

        scores_df = _pd.DataFrame(
            np.column_stack(score_arrays),
            index=adata.obs_names.astype(str),
            columns=score_names,
        )
        adata.obsm["ct_scores"] = scores_df.to_numpy(dtype=float)
        adata.uns["ct_scores_cols"] = score_names
        # Per-cell best label for debug/inspection
        try:
            best = scores_df.idxmax(axis=1).astype(str)
            adata.obs["cell_label"] = best
            if args.debug:
                print(f"[st-celltyping][dbg] ct_scores shape={adata.obsm['ct_scores'].shape} zero_sets={zero_sets}")
                # Show top-10 cell types by number of marker genes present
                try:
                    top_ct = sorted(present_counts.items(), key=lambda x: x[1], reverse=True)[:10]
                    print("[st-celltyping][dbg] top cell types by matched markers:")
                    for name, cnt in top_ct:
                        print(f"  {name}: {cnt}")
                except Exception:
                    pass
                print("[st-celltyping][dbg] top cell_label counts:")
                print(adata.obs["cell_label"].value_counts().head(10))
        except Exception as e:
            if args.debug:
                print(f"[st-celltyping][dbg] WARN: per-cell label assignment failed: {e}")

        if assign_clusters:
            # Assign cluster labels by highest mean score per cluster
            # Ensure clustering key exists
            key = None
            for k in ("leiden", "louvain", "cluster"):
                if k in adata.obs:
                    key = k
                    break
            if key is None:
                # Prefer existing neighbors if present
                if "neighbors" not in adata.uns:
                    # Choose PCA solver based on sparsity to avoid warnings and slow densification
                    try:
                        import scipy.sparse as _sp

                        is_sparse = _sp.issparse(adata.X)
                    except Exception:
                        is_sparse = False
                    solver = "arpack" if is_sparse else "randomized"
                    sc.pp.pca(adata, n_comps=min(50, adata.n_vars), svd_solver=solver)
                    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=min(50, adata.n_vars))
                try:
                    sc.tl.leiden(
                        adata,
                        key_added="leiden",
                        resolution=1.0,
                        flavor="igraph",
                        n_iterations=2,
                        directed=False,
                    )
                except Exception:
                    sc.tl.leiden(adata, key_added="leiden", resolution=1.0)
                key = "leiden"
            if args.debug:
                ncl = adata.obs[key].astype(str).nunique()
                print(f"[st-celltyping][dbg] using clusters key={key} n_clusters={ncl}")
            scores_df.index = adata.obs_names.astype(str)
            adata.obs[key] = adata.obs[key].astype(str)
            clabels = {}
            # Use integer positions for robustness
            name_index = adata.obs_names.astype(str)
            for cl, idx_labels in adata.obs.groupby(key).groups.items():
                pos = name_index.get_indexer(list(idx_labels))
                pos = pos[pos >= 0]
                if pos.size == 0:
                    continue
                mean_scores = scores_df.iloc[pos].mean(axis=0)
                if mean_scores.empty:
                    continue
                top_ct = mean_scores.idxmax()
                clabels[str(cl)] = top_ct
            adata.obs["cluster_label"] = (
                adata.obs[key].astype(str).map(clabels).fillna("unlabeled")
            )
            if args.debug:
                print("[st-celltyping][dbg] cluster_label counts:")
                print(adata.obs["cluster_label"].value_counts().head(15))
        return adata

    if args.label_mode in ("none", "cell"):
        adata = _score_with_scanpy(adata, assign_clusters=False)
    elif args.label_mode == "external":
        if args.external_engine == "celltypist":
            try:
                from celltypist import models, annotate  # type: ignore
            except Exception:
                raise SystemExit(
                    "[st-celltyping] celltypist not installed. pip install celltypist"
                )
            model = None
            if args.celltypist_model:
                model = str(normalize_path(args.celltypist_model))
            res = annotate(adata, model=model, majority_voting=True)
            adata.obs["celltypist_label"] = res.predicted_labels
        else:
            raise SystemExit(
                "[st-celltyping] --external-engine must be set (e.g., celltypist)"
            )
    else:
        # cluster-based default: engine selection (default scanpy)
        if args.engine == "scanpy":
            adata = _score_with_scanpy(adata, assign_clusters=True)
        else:
            # engine == gene_info
            try:
                adata = run_celltyping_with_gene_info(
                    adata,
                    markers_path=markers_path,
                    markers_df=markers_df,
                    species=species,
                    n_top_markers=args.n_top_markers,
                    compute_scores=args.compute_scores,
                )
            except SystemExit as e:
                msg = str(e)
                if "Could not import gene_info" in msg:
                    print(
                        "[st-celltyping] WARN: engine=gene_info not available; using scanpy engine instead."
                    )
                    adata = _score_with_scanpy(adata, assign_clusters=True)
                else:
                    raise
    if args.out_h5ad:
        out_path = normalize_path(args.out_h5ad)
        # Guard against placeholders like '...' or '<ts>' that won't be expanded
        if '...' in str(out_path) or '<' in str(out_path) or '>' in str(out_path):
            raise SystemExit(f"[st-celltyping] Invalid --out-h5ad path contains placeholders: {out_path}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        adata.write_h5ad(str(out_path))
        print(f"[st-celltyping] wrote {out_path}")
    else:
        print("[st-celltyping] labeling complete (no output file requested)")


if __name__ == "__main__":
    main()
