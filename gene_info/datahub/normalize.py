import re
import pandas as pd


def normalize_cell_type(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = re.sub(r"[_\-]+", " ", name.strip().lower())
    s = re.sub(r"\s+", " ", s)
    return s


def attach_cl_synonyms(
    df: pd.DataFrame, col="cell_type", cl_map: dict[str, list[str]] | None = None
):
    # cl_map: { normalized_name: [syn1,syn2,...] }
    if not cl_map:
        df["cell_type_norm"] = df[col].map(normalize_cell_type)
        return df

    def best_match(n):
        nrm = normalize_cell_type(n)
        return nrm

    df["cell_type_norm"] = df[col].map(best_match)
    return df
