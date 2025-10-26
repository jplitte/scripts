from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class OnlineClassifier:
    markers: (
        pd.DataFrame
    )  # unified, columns: gene_symbol, cell_type_norm, species, weight

    def score_genes(self, symbols: list[str], species: str = "human") -> pd.DataFrame:
        df = self.markers[
            self.markers["species"].astype(str).str.lower().eq(species.lower())
        ]
        sub = df[df["gene_symbol"].isin(symbols)]
        if sub.empty:
            return pd.DataFrame(columns=["cell_type_norm", "score", "genes"])
        # sum normalized weights per cell type
        agg = (
            sub.groupby("cell_type_norm")
            .agg(
                score=("weight", "sum"),
                genes=("gene_symbol", lambda x: ",".join(sorted(set(map(str, x))))),
            )
            .reset_index()
            .sort_values("score", ascending=False)
        )
        return agg

    def label_cluster(
        self, marker_table: pd.DataFrame, species="human", top_k=1
    ) -> pd.DataFrame:
        # marker_table: columns ['cluster','gene_symbol'] (long)
        out = []
        for cl, chunk in marker_table.groupby("cluster"):
            scored = self.score_genes(chunk["gene_symbol"].tolist(), species=species)
            label = scored.head(top_k)["cell_type_norm"].tolist()
            out.append(
                {
                    "cluster": cl,
                    "label": "; ".join(label),
                    "top_celltypes": scored.head(10).to_dict(orient="records"),
                }
            )
        return pd.DataFrame(out)
