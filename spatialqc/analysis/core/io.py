"""
spatialqc.core.io
--------------
Purpose:
    Thin wrappers for reading/writing AnnData.

Examples:
    >>> from spatialqc.core.io import read_h5ad, write_h5ad
    >>> ad = read_h5ad("input.h5ad")
    >>> write_h5ad(ad, "output.h5ad")
"""

from pathlib import Path
import scanpy as sc


def read_h5ad(path: str):
    return sc.read_h5ad(path)


def write_h5ad(adata, path: str):
    adata.write(Path(path))
