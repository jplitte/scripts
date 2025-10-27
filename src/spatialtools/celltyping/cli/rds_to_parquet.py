#!/usr/bin/env python3
from __future__ import annotations

"""
st-celltyping-rds-to-parquet

Convert a markers atlas stored as an .rds file into the long-form Parquet schema
expected by st-celltyping (gene_symbol, cell_type_norm, species, weight).

Example:
  st-celltyping-rds-to-parquet --rds refs/cell_typing/pig/pig_atlas_20221014.rds \
      --out refs/cell_typing/pig/pig_markers.parquet --category pig --wide-top-k 100
"""

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from spatialtools.common.paths import normalize_path


def _read_rds(path: Path) -> pd.DataFrame:
    """
    Try pyreadr first (fast, no R dependency). If unavailable or unable to parse,
    attempt rpy2 to load complex R objects.
    """
    p = normalize_path(path)
    if not p.exists():
        raise SystemExit(f"[st-celltyping-rds-to-parquet] File not found: {p}")

    # Attempt pyreadr
    pyreadr_err: str | None = None
    try:
        import pyreadr  # type: ignore

        res = pyreadr.read_r(p)
        for _, val in res.items():
            if isinstance(val, pd.DataFrame):
                return val
    except Exception as e:
        pyreadr_err = str(e)

    # Attempt rpy2 (handles Seurat or other complex objects)
    try:
        return _read_rds_via_rpy2(p)
    except ModuleNotFoundError:
        details = f" (pyreadr error: {pyreadr_err})" if pyreadr_err else ""
        raise SystemExit(
            "[st-celltyping-rds-to-parquet] Could not parse .rds via rpy2: "
            "rpy2 not installed" + details
        )
    except Exception as e:
        details = f" (pyreadr error: {pyreadr_err})" if pyreadr_err else ""
        raise SystemExit(
            "[st-celltyping-rds-to-parquet] Could not parse .rds via rpy2: "
            f"{e}{details}"
        )


def _read_rds_via_rpy2(path: Path) -> pd.DataFrame:
    from rpy2.robjects import r as _r  # type: ignore
    from rpy2.robjects import pandas2ri as _p2r  # type: ignore
    from rpy2.robjects.conversion import localconverter  # type: ignore

    robj = _r["readRDS"](str(path))
    classes = list(_r["class"](robj))

    # Direct conversion if already a data.frame
    if "data.frame" in classes:
        with localconverter(_p2r.converter):
            return _p2r.rpy2py(robj)

    # Handle Seurat objects by collapsing to per-celltype averages
    if "Seurat" in classes:
        seurat_to_wide = _r(
            """
            function(obj) {
                suppressMessages(library(SeuratObject))
                suppressMessages(library(Matrix))
                meta <- obj@meta.data
                if (!'Celltype' %in% colnames(meta)) {
                    stop("Seurat object missing 'Celltype' column in meta.data")
                }
                groups <- as.character(meta$Celltype)
                keep <- !is.na(groups)
                groups <- groups[keep]
                data_mat <- SeuratObject::GetAssayData(obj, slot = 'data')[, keep, drop = FALSE]
                uniq <- sort(unique(groups))
                if (length(uniq) == 0) {
                    stop("No Celltype groups found in meta.data")
                }
                res_list <- lapply(uniq, function(ct) {
                    idx <- groups == ct
                    Matrix::rowMeans(data_mat[, idx, drop = FALSE])
                })
                res_mat <- do.call(cbind, res_list)
                colnames(res_mat) <- uniq
                df <- as.data.frame(res_mat, stringsAsFactors = FALSE)
                df$gene_symbol <- rownames(res_mat)
                df
            }
            """
        )
        rdf = seurat_to_wide(robj)
        with localconverter(_p2r.converter):
            pdf = _p2r.rpy2py(rdf)
        if isinstance(pdf, pd.DataFrame):
            cols = list(pdf.columns)
            if "gene_symbol" in cols:
                ordered = ["gene_symbol"] + [c for c in cols if c != "gene_symbol"]
                pdf = pdf.loc[:, ordered]
            return pdf

    raise SystemExit(
        "[st-celltyping-rds-to-parquet] Unsupported R object classes: "
        f"{classes}. Provide a data.frame RDS."
    )


def _normalize_columns(df: pd.DataFrame) -> Dict[str, str]:
    import re

    def norm(name: str) -> str:
        s = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).lower()).strip("_")
        s = re.sub(r"__+", "_", s)
        return s

    return {norm(c): c for c in df.columns}


def _standardize_long(
    df: pd.DataFrame,
    category: str,
    top_k: int,
    min_value: float | None,
) -> pd.DataFrame:
    cols = _normalize_columns(df)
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

    if gene_col and ct_col:
        out = pd.DataFrame(
            {
                "gene_symbol": df[gene_col].astype(str),
                "cell_type_norm": df[ct_col].astype(str),
                "species": (df[sp_col].astype(str) if sp_col else str(category)),
            }
        )
        if wt_col:
            out["weight"] = (
                pd.to_numeric(df[wt_col], errors="coerce").fillna(1.0).astype(float)
            )
        else:
            out["weight"] = 1.0
        return out.dropna(subset=["gene_symbol", "cell_type_norm"])

    # Wide-table path: genes x cell_types matrix
    id_candidates = [
        "gene_symbol",
        "gene_name",
        "symbol",
        "hgnc_symbol",
        "gene",
        "gene_id",
        "ensembl_gene_id",
        "ensgid",
        "enstid",
    ]
    id_col = next((cols[c] for c in id_candidates if c in cols), None)
    if id_col is None:
        raise SystemExit(
            "[st-celltyping-rds-to-parquet] Unable to find a gene ID column. "
            f"Columns seen: {list(df.columns)[:12]}"
        )

    val_cols = [
        c
        for c in df.columns
        if c != id_col
        and str(c).lower() not in ("species", "organism", "human_orthologs")
    ]
    if not val_cols:
        raise SystemExit(
            "[st-celltyping-rds-to-parquet] No candidate cell-type columns found."
        )

    long_rows: List[dict] = []
    for col in val_cols:
        series = pd.to_numeric(df[col], errors="coerce")
        if min_value is not None:
            mask = series.fillna(0) >= float(min_value)
            genes = df.loc[mask, id_col].astype(str).tolist()
        else:
            values = series.fillna(-1e30).to_numpy()
            if values.size == 0:
                continue
            k = min(int(max(1, top_k)), values.size)
            idx = np.argpartition(values, -k)[-k:]
            genes = df.iloc[idx][id_col].astype(str).tolist()

        ct_name = str(col).split(".")[0].strip()
        for g in genes:
            long_rows.append(
                {
                    "gene_symbol": str(g).split(".")[0],
                    "cell_type_norm": ct_name,
                    "species": str(category),
                    "weight": 1.0,
                }
            )

    out_df = pd.DataFrame(long_rows)
    if out_df.empty:
        raise SystemExit(
            "[st-celltyping-rds-to-parquet] Wide-table conversion produced no markers."
        )
    return out_df


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert RDS markers atlas to Parquet.")
    ap.add_argument("--rds", required=True, type=Path, help="Input .rds file.")
    ap.add_argument("--out", required=True, type=Path, help="Output Parquet path.")
    ap.add_argument(
        "--category",
        default="human",
        help="Species/category label to embed when not present in the data.",
    )
    ap.add_argument(
        "--wide-top-k",
        type=int,
        default=50,
        help="Top-K genes per column when converting wide matrices.",
    )
    ap.add_argument(
        "--wide-min-value",
        type=float,
        default=None,
        help="Optional minimum value threshold for wide-table inclusion.",
    )
    args = ap.parse_args()

    df = _read_rds(args.rds)
    markers = _standardize_long(
        df=df,
        category=args.category,
        top_k=max(1, args.wide_top_k),
        min_value=args.wide_min_value,
    )
    out_path = normalize_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    markers.to_parquet(out_path, index=False)
    print(
        f"[st-celltyping-rds-to-parquet] wrote {len(markers):,} marker rows -> {out_path}"
    )


if __name__ == "__main__":
    main()
