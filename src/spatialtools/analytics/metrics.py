from __future__ import annotations

"""Basic metrics for N categories (stub)."""

import pandas as pd
from typing import Sequence


def compute_basic_metrics(df: pd.DataFrame, categories: Sequence[str]) -> pd.DataFrame:
    """Stub: compute counts per category and simple ratios.

    Expects df to contain columns like f"total_{cat}_umis" for each category.
    """
    _ = (df, categories)
    return pd.DataFrame({"metric": ["n_cells"], "value": [len(df)]})

