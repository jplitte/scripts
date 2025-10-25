from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

# Minimal imports per constraints; import scipy.sparse lazily where needed.


@dataclass
class _ClusterKeys:
    candidate_keys: Tuple[str, ...] = ("leiden", "louvain", "cluster")

    @staticmethod
    def pick(adata: ad.AnnData) -> Optional[str]:
        for k in _ClusterKeys.candidate_keys:
            if k in adata.obs.columns:
                return k
        return None


def _load_markers(markers_path: str | Path) -> pd.DataFrame:
    p = Path(markers_path)
    if not p.exists():
        raise SystemExit(f"[gene-info-adapter] Marker file not found: {p}")
    try:
        if p.suffix.lower() == ".parquet":
            df = pd.read_parquet(p)
        elif p.suffix.lower() in {".csv"}:
            df = pd.read_csv(p)
        elif p.suffix.lower() in {".tsv", ".txt"}:
            df = pd.read_csv(p, sep="\\t")
        else:
            raise SystemExit(
                f"[gene-info-adapter] Unsupported markers extension '{p.suffix}'. "
                "Use .parquet, .csv, or .tsv"
            )
    except Exception as e:
        raise SystemExit(f"[gene-info-adapter] Failed to read markers at {p}: {e}")

    required = {"gene_symbol", "cell_type_norm", "species"}
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(
            "[gene-info-adapter] Markers file missing required columns: "
            + ", ".join(missing)
            + ". Expected columns: gene_symbol, cell_type_norm, species, [weight]."
        )
    if "weight" not in df.columns:
        df["weight"] = 1.0
    # Normalize dtypes
    df["gene_symbol"] = df["gene_symbol"].astype(str)
    df["cell_type_norm"] = df["cell_type_norm"].astype(str)
    df["species"] = df["species"].astype(str)
    df["weight"] = df["weight"].astype(float)
    return df


def _ensure_leiden(adata: ad.AnnData, n_neighbors: int = 15, resolution: float = 1.0) -> str:
    key = _ClusterKeys.pick(adata)
    if key is not None:
        return key
    # Compute neighbors + Leiden if missing
    if "neighbors" not in adata.uns:
        sc.pp.pca(adata, n_comps=min(50, adata.n_vars), svd_solver="arpack")
        sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=min(50, adata.n_vars))
    sc.tl.leiden(adata, key_added="leiden", resolution=resolution)
    return "leiden"


def _extract_cluster_markers(adata: ad.AnnData, n_top: int = 50) -> pd.DataFrame:
    """
    Prefer adata.uns['rank_genes_groups'] if present.
    Else compute cluster means per group and select top n by mean (sparse-safe).
    Returns DataFrame with columns: ['cluster', 'gene_symbol', 'score'].
    """
    # Choose gene symbols
    if "gene_symbol" in adata.var.columns:
        gene_symbols = pd.Index(adata.var["gene_symbol"].astype(str).values, name="gene_symbol")
    else:
        gene_symbols = pd.Index(adata.var_names.astype(str).values, name="gene_symbol")

    # 1) Prefer rank_genes_groups
    rgg = adata.uns.get("rank_genes_groups")
    if rgg is not None and {"names"}.issubset(rgg.keys()):
        # Scanpy stores per-group arrays in a structured form
        groups = list(rgg["names"].dtype.names) if hasattr(rgg["names"], "dtype") and rgg["names"].dtype.names else list(rgg["names"].keys())
        rows = []
        for g in groups:
            try:
                names_g = np.array(rgg["names"][g]).astype(str).tolist()
            except Exception:
                # Handle dict-like or array-like
                names_g = np.array(rgg["names"][g] if isinstance(rgg["names"], dict) else rgg["names"][:, g]).astype(str).tolist()
            top = names_g[: int(n_top)]
            rows.extend([{"cluster": str(g), "gene_symbol": s, "score": i} for i, s in enumerate(top)])
        return pd.DataFrame(rows)

    # 2) Fallback: compute top-n by mean within clusters (sparse-safe)
    cluster_key = _ensure_leiden(adata)
    groups = adata.obs[cluster_key].astype(str)
    unique_groups = groups.unique().tolist()

    # Prepare sparse/dense handling
    try:
        import scipy.sparse as sp
    except Exception:
        sp = None

    rows: List[dict] = []
    if sp is not None and sp.issparse(adata.X):
        X = adata.X.tocsr(copy=False)
        for g in unique_groups:
            idx = np.where(groups.values == g)[0]
            if idx.size == 0:
                continue
            # Mean per gene within group: (sum / n)
            sub = X[idx, :]
            mean_vec = np.asarray(sub.mean(axis=0)).ravel()
            # Top-n indices
            if mean_vec.size == 0:
                continue
            top_idx = np.argpartition(-mean_vec, kth=min(n_top, len(mean_vec)-1))[:n_top]
            top_genes = gene_symbols.take(top_idx, fill_value=None).tolist()
            top_scores = mean_vec[top_idx]
            order = np.argsort(-top_scores)
            for rank in order:
                rows.append({"cluster": str(g), "gene_symbol": str(top_genes[rank]), "score": float(top_scores[rank])})
    else:
        X = np.asarray(adata.X)
        for g in unique_groups:
            idx = np.where(groups.values == g)[0]
            if idx.size == 0:
                continue
            mean_vec = X[idx, :].mean(axis=0)
            if mean_vec.size == 0:
                continue
            top_idx = np.argpartition(-mean_vec, kth=min(n_top, len(mean_vec)-1))[:n_top]
            top_genes = gene_symbols.take(top_idx, fill_value=None).tolist()
            top_scores = mean_vec[top_idx]
            order = np.argsort(-top_scores)
            for rank in order:
                rows.append({"cluster": str(g), "gene_symbol": str(top_genes[rank]), "score": float(top_scores[rank])})
    return pd.DataFrame(rows)


def _compute_ct_scores(adata: ad.AnnData, species: str, topk: int = 50):
    \"\"\"For each cell, take top-K expressed genes (by raw counts), call score_genes(symbols, species).
    Assemble dense [n_cells x n_celltypes] matrix plus list of column names.\"\"\"
    # Import classifier
    try:
        from gene_info.classify import OnlineClassifier  # type: ignore
    except Exception:
        # If scoring isn't possible due to missing package, surface as empty.
        return np.zeros((adata.n_obs, 0), dtype=np.float32), []

    clf = OnlineClassifier(pd.DataFrame({\"gene_symbol\": [], \"cell_type_norm\": [], \"species\": [], \"weight\": []}))

    # Select symbols
    if \"gene_symbol\" in adata.var.columns:
        symbols = adata.var[\"gene_symbol\"].astype(str).values
    else:
        symbols = adata.var_names.astype(str).values

    try:
        import scipy.sparse as sp
        is_sparse = sp.issparse(adata.X)
    except Exception:
        sp = None  # type: ignore
        is_sparse = False

    # Iterate rows; never densify the whole matrix.
    scores_per_cell = []
    if is_sparse:
        X = adata.X.tocsr(copy=False)
        for i in range(adata.n_obs):
            row = X.getrow(i)
            if row.nnz == 0:
                scores_per_cell.append(pd.Series(dtype=float))
                continue
            # take topk non-zero entries
            data = row.data
            idx = row.indices
            k = min(topk, data.size)
            top_local = np.argpartition(-data, kth=k-1)[:k]
            gene_syms = [symbols[j] for j in idx[top_local]]
            try:
                df = clf.score_genes(gene_syms, species=species)
            except Exception:
                df = pd.DataFrame(columns=[\"cell_type_norm\", \"score\"])
            s = pd.Series(df[\"score\"].values, index=df[\"cell_type_norm\"].astype(str).values, dtype=np.float32)
            scores_per_cell.append(s)
    else:
        X = np.asarray(adata.X)
        for i in range(adata.n_obs):
            row = X[i, :]
            if np.all(row == 0):
                scores_per_cell.append(pd.Series(dtype=float))
                continue
            k = min(topk, row.size)
            top_idx = np.argpartition(-row, kth=k-1)[:k]
            gene_syms = [symbols[j] for j in top_idx]
            try:
                df = clf.score_genes(gene_syms, species=species)
            except Exception:
                df = pd.DataFrame(columns=[\"cell_type_norm\", \"score\"])
            s = pd.Series(df[\"score\"].values, index=df[\"cell_type_norm\"].astype(str).values, dtype=np.float32)
            scores_per_cell.append(s)

    # Union of all cell types
    all_ct = sorted(set().union(*[set(s.index.tolist()) for s in scores_per_cell if len(s) > 0]))
    if not all_ct:
        return np.zeros((adata.n_obs, 0), dtype=np.float32), []
    mat = np.zeros((adata.n_obs, len(all_ct)), dtype=np.float32)
    for i, s in enumerate(scores_per_cell):
        if s.empty:
            continue
        # align
        s = s.reindex(all_ct).fillna(0.0)
        mat[i, :] = s.values.astype(np.float32, copy=False)
    return mat, all_ct


def run_celltyping_with_gene_info(
    adata: ad.AnnData,
    *,
    markers_path: str | Path,
    species: str = "human",
    n_top_markers: int = 50,
) -> ad.AnnData:
    \"\"\"
    - Load markers (Parquet/CSV/TSV).
    - Build per-cluster marker table:
        * Prefer adata.uns['rank_genes_groups'] if present.
        * Else compute neighbors+Leiden and select n_top_markers by mean expression (sparse-safe).
    - Call OnlineClassifier(markers_df).
    - Call label_cluster(..., species=..., top_k=2) → write labels back:
        * choose cluster key from ('leiden','louvain','cluster'); if none, ensure Leiden exists.
        * write adata.obs['cluster_label'] (string labels).
        * write adata.uns['cluster_labels_detail'] (records from classifier output).
    - Optionally compute per-spot scores:
        * For each cell, take top-K expressed genes (K ≤ 50), call score_genes(symbols, species).
        * Assemble dense matrix → adata.obsm['ct_scores'], and names → adata.uns['ct_scores_cols'].
    - Be defensive and user-friendly:
        * If `gene_info` not importable → `SystemExit` with actionable message.
        * If markers missing required columns → `SystemExit` listing missing columns.
        * If var lacks `gene_symbol`, fall back to `var_names`.
        * Handle sparse `adata.X` without densifying the whole matrix when possible.
    - Return the modified AnnData.
    \"\"\"
    # 1) Load markers
    markers_df = _load_markers(markers_path)

    # 2) Extract cluster markers from the AnnData
    cluster_markers = _extract_cluster_markers(adata, n_top=n_top_markers)
    if cluster_markers.empty:
        raise SystemExit("[gene-info-adapter] Could not extract cluster markers from AnnData.")

    # 3) Import OnlineClassifier defensively
    try:
        from gene_info.classify import OnlineClassifier  # type: ignore
    except Exception as e:
        raise SystemExit(
            "[gene-info-adapter] Could not import gene_info. "
            "Install with `pip install gene-info` (or conda if available), "
            f"or ensure it's on PYTHONPATH. Original error: {e}"
        )

    clf = OnlineClassifier(markers_df)

    # 4) Ensure we know the cluster key
    cluster_key = _ClusterKeys.pick(adata)
    if cluster_key is None:
        cluster_key = _ensure_leiden(adata)

    # 5) Call label_cluster
    try:
        labeled_df = clf.label_cluster(cluster_markers, species=species, top_k=2)
    except Exception as e:
        raise SystemExit(f"[gene-info-adapter] gene_info.label_cluster failed: {e}")

    # Map cluster -> label
    cluster_to_label = (
        labeled_df[[\"cluster\", \"label\"]]
        .dropna()
        .astype({\"cluster\": str, \"label\": str})
        .drop_duplicates(subset=[\"cluster\"])
        .set_index(\"cluster\")[\"label\"]
        .to_dict()
    )

    # Write labels to obs
    adata.obs[\"cluster_label\"] = (
        adata.obs[cluster_key].astype(str).map(cluster_to_label).fillna(\"unknown\").astype(str)
    )

    # Store details
    adata.uns[\"cluster_labels_detail\"] = labeled_df.to_dict(orient=\"records\")

    # 6) Optionally compute per-spot scores (top-K=50)
    scores_mat, ct_cols = _compute_ct_scores(adata, species=species, topk=50)
    if scores_mat.shape[1] > 0:
        adata.obsm[\"ct_scores\"] = scores_mat
        adata.uns[\"ct_scores_cols\"] = list(ct_cols)

    return adata
