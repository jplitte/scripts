"""
spatialqc.core.types
-----------------
Purpose:
    Shared lightweight result containers used across spatialqc functions.

How to use:
    - Functions return a RunResult with (optional) figures, tables, and an updated AnnData.
    - Callers can decide to persist the updates or just use the returned tables/plots.

Examples:
    >>> from xenoqc.core.types import RunResult, FigureResult, TableResult
    >>> r = RunResult(FigureResult([]), TableResult({}))
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
from anndata import AnnData


@dataclass
class FigureResult:
    paths: List[Path]


@dataclass
class TableResult:
    tables: Dict[str, pd.DataFrame]


@dataclass
class RunResult:
    figs: FigureResult
    tables: TableResult
    updated: Optional[AnnData] = None
