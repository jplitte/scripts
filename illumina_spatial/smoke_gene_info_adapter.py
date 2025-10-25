# Tiny smoke test for the adapter and CLI.
# Run with: python -m tests.smoke_gene_info_adapter
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from gene_info_adapter import run_celltyping_with_gene_info


def _make_synthetic_adata(n_cells: int = 100, n_genes: int = 50, seed: int = 0) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    X = rng.poisson(lam=1.5, size=(n_cells, n_genes)).astype(np.float32)
    obs = pd.DataFrame(index=[f"cell_{i}" for i in range(n_cells)])
    var = pd.DataFrame({"gene_symbol": [f"G{i}" for i in range(n_genes)]}, index=[f"G{i}" for i in range(n_genes)])
    adata = ad.AnnData(X=X, obs=obs, var=var)
    return adata


def _make_markers(tmpdir: Path) -> tuple[Path, Path]:
    # Create simple marker lists mapping some genes to fake cell types
    markers = pd.DataFrame(
        {
            "gene_symbol": [f"G{i}" for i in range(10)] + [f"G{i}" for i in range(10, 20)],
            "cell_type_norm": ["TypeA"] * 10 + ["TypeB"] * 10,
            "species": ["human"] * 20,
            "weight": [1.0] * 20,
        }
    )
    p_csv = tmpdir / "markers.csv"
    p_parq = tmpdir / "markers.parquet"
    markers.to_csv(p_csv, index=False)
    markers.to_parquet(p_parq)
    return p_csv, p_parq


def test_in_memory_adapter(tmp_path: Path):
    adata = _make_synthetic_adata()
    markers_csv, _ = _make_markers(tmp_path)
    out = run_celltyping_with_gene_info(adata, markers_path=str(markers_csv), species="human", n_top_markers=25)
    # Assertions
    assert "cluster_label" in out.obs.columns
    assert "cluster_labels_detail" in out.uns and len(out.uns["cluster_labels_detail"]) > 0
    # Scores are optional; if present, check shapes
    if "ct_scores" in out.obsm:
        assert "ct_scores_cols" in out.uns
        assert out.obsm["ct_scores"].shape[0] == out.n_obs


def test_cli_h5ad(tmp_path: Path):
    adata = _make_synthetic_adata()
    in_h5ad = tmp_path / "in.h5ad"
    out_h5ad = tmp_path / "out.h5ad"
    markers_csv, _ = _make_markers(tmp_path)
    adata.write_h5ad(in_h5ad)

    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "celltype.py"),
        "--in-h5ad",
        str(in_h5ad),
        "--out-h5ad",
        str(out_h5ad),
        "--markers",
        str(markers_csv),
        "--species",
        "human",
        "--n-top-markers",
        "25",
    ]
    subprocess.run(cmd, check=True)
    assert out_h5ad.exists()

    out = ad.read_h5ad(out_h5ad)
    assert "cluster_label" in out.obs.columns
    assert "cluster_labels_detail" in out.uns and len(out.uns["cluster_labels_detail"]) > 0
    if "ct_scores" in out.obsm:
        assert "ct_scores_cols" in out.uns


if __name__ == "__main__":
    # Run the tests directly
    try:
        import pytest  # If pytest available, run it
        raise SystemExit(pytest.main([__file__]))
    except Exception:
        # Fallback: run simple functions
        tmp = Path("./_tmp_test")
        tmp.mkdir(parents=True, exist_ok=True)
        test_in_memory_adapter(tmp)
        print("Smoke test (in-memory) passed.")
