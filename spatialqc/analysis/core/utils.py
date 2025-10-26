"""
spatialqc.core.utils
-----------------
Purpose:
    Small helper utilities used across modules.

How to use:
    - ensure_cols(df, cols): log missing column names and return the missing list.

Examples:
    >>> from xenoqc.core.utils import ensure_cols
    >>> ensure_cols(df, ["p_human", "p_pig"])
"""

from typing import Sequence, List
import sys


def ensure_cols(df, cols: Sequence[str], where: str = "obs") -> List[str]:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"[warn] Missing {where} columns: {missing}", file=sys.stderr)
    return missing
