from __future__ import annotations

"""Unified gene_info adapter.

Runs cluster-based labeling via OnlineClassifier from the external `gene_info`
package. Falls back to light Scanpy comp to compute Leiden and top markers if
`rank_genes_groups` is not present. Adds cluster labels to obs and optional
cell-level score matrix to obsm.
"""

from pathlib import Path
from typing import Optional, List

import numpy as np
import pandas as pd
import scanpy as sc


def _load_markers(markers_path: str | Path) -> pd.DataFrame:
    p = Path(markers_path)
    if not p.exists():
        raise SystemExit(f"[celltyping] Marker file not found: {p}")
    if p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p)
    elif p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
    else:
        df = pd.read_csv(p, sep="\t")
    required = {"gene_symbol", "cell_type_norm", "species"}
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit("[celltyping] markers missing columns: " + ", ".join(missing))
    if "weight" not in df.columns:
        df["weight"] = 1.0
    df["gene_symbol"] = df["gene_symbol"].astype(str)
    df["cell_type_norm"] = df["cell_type_norm"].astype(str)
    df["species"] = df["species"].astype(str)
    df["weight"] = df["weight"].astype(float)
    return df


def _ensure_leiden(adata) -> str:
    for k in ("leiden", "louvain", "cluster"):
        if k in adata.obs:
            return k
    sc.pp.pca(adata, n_comps=min(50, adata.n_vars), svd_solver="arpack")
    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=min(50, adata.n_vars))
    # Future-proof Leiden call: prefer igraph flavor with directed=False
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
        # Fallback for older Scanpy/without igraph
        sc.tl.leiden(adata, key_added="leiden", resolution=1.0)
    return "leiden"


def _extract_cluster_markers(adata, n_top: int = 50) -> pd.DataFrame:
    if "gene_symbol" in adata.var.columns:
        gene_symbols = pd.Index(adata.var["gene_symbol"].astype(str).values, name="gene_symbol")
    else:
        gene_symbols = pd.Index(adata.var_names.astype(str).values, name="gene_symbol")
    rgg = adata.uns.get("rank_genes_groups")
    if rgg is not None and {"names"}.issubset(rgg.keys()):
        groups = list(rgg["names"].dtype.names) if hasattr(rgg["names"], "dtype") and rgg["names"].dtype.names else list(rgg["names"].keys())
        rows = []
        for g in groups:
            try:
                names_g = np.array(rgg["names"][g]).astype(str).tolist()
            except Exception:
                names_g = np.array(rgg["names"][g] if isinstance(rgg["names"], dict) else rgg["names"][:, g]).astype(str).tolist()
            top = names_g[: int(n_top)]
            rows.extend([{"cluster": str(g), "gene_symbol": s, "score": i} for i, s in enumerate(top)])
        return pd.DataFrame(rows)
    # fallback by cluster mean
    key = _ensure_leiden(adata)
    groups = adata.obs[key].astype(str)
    unique = groups.unique().tolist()
    rows = []
    try:
        import scipy.sparse as sp
        is_sparse = sp.issparse(adata.X)
    except Exception:
        is_sparse = False
    if is_sparse:
        X = adata.X.tocsr(copy=False)
        for g in unique:
            idx = np.where(groups.values == g)[0]
            if idx.size == 0:
                continue
            sub = X[idx, :]
            mean_vec = np.asarray(sub.mean(axis=0)).ravel()
            if mean_vec.size == 0:
                continue
            k = min(n_top, len(mean_vec))
            top_idx = np.argpartition(-mean_vec, kth=k - 1)[:k]
            top_genes = gene_symbols.take(top_idx, fill_value=None).tolist()
            for rank, s in enumerate(top_genes):
                rows.append({"cluster": str(g), "gene_symbol": str(s), "score": float(rank)})
    else:
        X = np.asarray(adata.X)
        for g in unique:
            idx = np.where(groups.values == g)[0]
            if idx.size == 0:
                continue
            mean_vec = X[idx, :].mean(axis=0)
            if mean_vec.size == 0:
                continue
            k = min(n_top, mean_vec.size)
            top_idx = np.argpartition(-mean_vec, kth=k - 1)[:k]
            top_genes = gene_symbols.take(top_idx, fill_value=None).tolist()
            for rank, s in enumerate(top_genes):
                rows.append({"cluster": str(g), "gene_symbol": str(s), "score": float(rank)})
    return pd.DataFrame(rows)


def run_celltyping_with_gene_info(
    adata,
    *,
    markers_path: str | Path | None = None,
    markers_df: pd.DataFrame | None = None,
    species: str = "human",
    n_top_markers: int = 50,
    compute_scores: bool = False,
):
    try:
        from gene_info.classify import OnlineClassifier  # type: ignore
    except Exception as e:
        raise SystemExit(
            "[celltyping] Could not import gene_info. Install `gene-info` or add to PYTHONPATH."
        ) from e

    if markers_df is not None:
        markers = markers_df.copy()
    else:
        if markers_path is None:
            raise SystemExit("[celltyping] markers_path or markers_df must be provided")
        markers = _load_markers(markers_path)
    clf = OnlineClassifier(markers)

    # Build cluster marker table
    marker_df = _extract_cluster_markers(adata, n_top=n_top_markers)
    labeled = clf.label_cluster(marker_df, species=species, top_k=2)
    key = _ensure_leiden(adata)
    cl_map = dict(zip(labeled["cluster"].astype(str), labeled["label"]))
    adata.obs["cluster_label"] = adata.obs[key].astype(str).map(cl_map).fillna("unlabeled")
    adata.uns["cluster_labels_detail"] = labeled.to_dict(orient="records")

    if not compute_scores:
        return adata

    # Optional per-cell scores: top-K expressed genes scored per cell
    if "gene_symbol" in adata.var.columns:
        symbols = adata.var["gene_symbol"].astype(str).values
    else:
        symbols = adata.var_names.astype(str).values
    scores = []
    ct_names: Optional[List[str]] = None
    try:
        import scipy.sparse as sp
        is_sparse = sp.issparse(adata.X)
    except Exception:
        is_sparse = False
    if is_sparse:
        X = adata.X.tocsr(copy=False)
        for i in range(adata.n_obs):
            row = X.getrow(i)
            if row.nnz == 0:
                scores.append(pd.Series(dtype=float))
                continue
            k = min(n_top_markers, row.data.size)
            top_local = np.argpartition(-row.data, kth=k - 1)[:k]
            syms = [symbols[j] for j in row.indices[top_local]]
            df = clf.score_genes(syms, species=species)
            s = pd.Series(df["score"].to_numpy(), index=df["cell_type_norm"].astype(str).to_numpy())
            scores.append(s)
    else:
        X = np.asarray(adata.X)
        for i in range(adata.n_obs):
            row = X[i, :]
            if not np.any(row):
                scores.append(pd.Series(dtype=float))
                continue
            k = min(n_top_markers, row.size)
            top_idx = np.argpartition(-row, kth=k - 1)[:k]
            syms = [symbols[j] for j in top_idx]
            df = clf.score_genes(syms, species=species)
            s = pd.Series(df["score"].to_numpy(), index=df["cell_type_norm"].astype(str).to_numpy())
            scores.append(s)

    all_ct = sorted(set().union(*[set(s.index.tolist()) for s in scores if not s.empty]))
    if not all_ct:
        return adata
    mat = np.zeros((adata.n_obs, len(all_ct)), dtype=np.float32)
    for i, s in enumerate(scores):
        if s.empty:
            continue
        s = s.reindex(all_ct).fillna(0.0)
        mat[i, :] = s.values.astype(np.float32, copy=False)
    adata.obsm["ct_scores"] = mat
    adata.uns["ct_scores_cols"] = all_ct
    return adata
