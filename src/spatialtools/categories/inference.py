from __future__ import annotations

"""Config-driven category inference from var dataframe (stub).

Expected YAML structure (example):

categories:
  - name: human
    token_patterns: ["ENSG", "ENST", "ENSP", "GRCh", "NM_", "NR_"]
    symbol_patterns: ["ENSG", "NM_", "NR_"]
  - name: pig
    token_patterns: ["ENSSSC", "Sscrofa", "SSC", "LOC[0-9]+"]
    symbol_patterns: ["ENSSSC", "SSC", "LOC[0-9]+"]
prefer: genome  # or 'ensembl'
thresholds:
  min_counts_per_category: 10
  dominant_frac: 0.9
"""

from pathlib import Path
from typing import Optional, Dict, List, Tuple

import pandas as pd
import re
import yaml


def _select_symbol_series(var_df: pd.DataFrame) -> Tuple[pd.Series, str]:
    if "gene_id" in var_df.columns:
        return var_df["gene_id"].astype("string"), "var['gene_id']"
    if "gene_symbol" in var_df.columns:
        return var_df["gene_symbol"].astype("string"), "var['gene_symbol']"
    # fallback to index
    return pd.Series(var_df.index, index=var_df.index, name="gene_id").astype("string"), "var.index"


def _select_token_series(var_df: pd.DataFrame, symbol_series: pd.Series, symbol_src: str) -> Tuple[pd.Series, str]:
    if "gene_ids" in var_df.columns:
        return var_df["gene_ids"].astype("string"), "var['gene_ids']"
    return symbol_series, f"{symbol_src} (fallback)"


def _compile_patterns(cfg: dict) -> List[Tuple[str, List[re.Pattern], List[re.Pattern]]]:
    out = []
    for item in cfg.get("categories", []) or []:
        name = str(item.get("name"))
        toks = [re.compile(p, flags=re.IGNORECASE) for p in item.get("token_patterns", [])]
        syms = [re.compile(p, flags=re.IGNORECASE) for p in item.get("symbol_patterns", [])]
        out.append((name, toks, syms))
    return out


def _match_any(patterns: List[re.Pattern], text: str) -> bool:
    return any(p.search(text or "") is not None for p in patterns)


def infer_var_categories(var_df: pd.DataFrame, config_path: Path) -> pd.Series:
    """Infer categorical label for each gene based on regex patterns in a YAML config.

    Returns a Series named 'category' aligned to var_df.index with category names or None.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    rules = _compile_patterns(cfg)
    prefer = str(cfg.get("prefer", "genome")).lower()

    symbol_series, symbol_src = _select_symbol_series(var_df)
    token_series, token_src = _select_token_series(var_df, symbol_series, symbol_src)

    out: List[Optional[str]] = []
    for tok, sym in zip(token_series.astype(str).fillna(""), symbol_series.astype(str).fillna("")):
        matches_tok = [name for name, toks, _ in rules if _match_any(toks, tok)]
        matches_sym = [name for name, _, syms in rules if _match_any(syms, sym)]

        decided: Optional[str] = None
        # If exactly one source yields a single category
        if len(matches_tok) == 1 and len(matches_sym) == 0:
            decided = matches_tok[0]
        elif len(matches_sym) == 1 and len(matches_tok) == 0:
            decided = matches_sym[0]
        # If both match but disagree, use 'prefer'
        elif matches_tok and matches_sym:
            if prefer == "genome" and len(set(matches_tok)) == 1:
                decided = matches_tok[0]
            elif prefer != "genome" and len(set(matches_sym)) == 1:
                decided = matches_sym[0]
        # If both match and agree
        if decided is None:
            both = set(matches_tok).intersection(matches_sym)
            if len(both) == 1:
                decided = list(both)[0]
        out.append(decided)

    s = pd.Series(out, index=var_df.index, name="category")
    # Fallback: if config is missing and var_names are Ensembl-like, assign quick prefixes
    if s.isna().all():
        # Simple prefix rule: ENSG -> human, ENSSSC* -> pig
        names = pd.Index(var_df.index.astype(str))
        mask_h = names.str.upper().str.startswith("ENSG")
        mask_p = names.str.upper().str.startswith("ENSSSC")
        s.loc[mask_h] = "human"
        s.loc[mask_p] = "pig"
    return s
