#!/usr/bin/env python3
"""
species_mix_scanpy_duckdb.py

A fast, memory-aware pipeline to:
- Load single-cell/spatial data from either .h5ad or a Parquet trio (var/obs/X_long)
- Infer per-gene species (human vs pig) from var fields
- Compute per-cell human & pig UMI totals (sparse-aware)
- Flag dual-species cells and save tidy outputs
- Register the AnnData with AnnSQL (preferred) or raw DuckDB for SQL analytics
- Produce an HxP scatter plot and optional h5ad output with annotations
- (Optional) Materialize a persistent AnnSQL database on disk and re-open it

Requirements (install as needed):
  pip install scanpy anndata numpy pandas duckdb pyarrow tqdm matplotlib scipy
  # Optional but recommended:
  pip install AnnSQL  # AnnSQL: exposes AnnData to DuckDB with a SQL API
"""

from __future__ import annotations
import argparse, logging, os, re
from typing import Optional, Tuple, Dict, List, Union
import numpy as np, pandas as pd
from tqdm import tqdm
import scanpy as sc, anndata as ad

try:
    import pyarrow as pa
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
except Exception as e:
    raise RuntimeError("pyarrow is required for Parquet I/O") from e
from scipy.sparse import coo_matrix, csr_matrix

# Optional AnnSQL integration
_HAS_ANNSQL = False
try:
    from AnnSQL import AnnSQL  # type: ignore
    from AnnSQL.MakeDb import MakeDb  # type: ignore

    _HAS_ANNSQL = True
except Exception:
    _HAS_ANNSQL = False

import duckdb

# ---------------------------
# Logging (guard against duplicate handlers & tqdm clashes)
# ---------------------------
log = logging.getLogger("species_mix")
log.setLevel(logging.INFO)
if not log.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    log.addHandler(handler)
log.propagate = False

# ---------------------------
# Species inference patterns
# ---------------------------
HUMAN_PATTERNS = [
    r"(^|[^A-Z])ENSG",
    r"(^|[^A-Z])ENST",
    r"(^|[^A-Z])ENSP",
    r"GRCh(?:37|38)?",
    r"\bNM_\d+",
    r"\bNR_\d+",
]
PIG_PATTERNS = [
    r"(^|[^A-Z])ENSSSC",
    r"Sscrofa\d*(?:\.\d+)?",
    r"\bSscrofa\b",
    r"\bSSC\b",
    r"\bLOC\d+\b",
]
HUMAN_RE = re.compile("|".join(HUMAN_PATTERNS), flags=re.IGNORECASE)
PIG_RE = re.compile("|".join(PIG_PATTERNS), flags=re.IGNORECASE)


def _infer_species_row(
    token: str, symbol: str
) -> Tuple[Optional[str], Dict[str, bool]]:
    flags = {
        "human_token": bool(HUMAN_RE.search(token or "")),
        "pig_token": bool(PIG_RE.search(token or "")),
        "human_symbol": bool(HUMAN_RE.search(symbol or "")),
        "pig_symbol": bool(PIG_RE.search(symbol or "")),
    }
    species = None
    if flags["human_token"] and not flags["pig_token"]:
        species = "human"
    elif flags["pig_token"] and not flags["human_token"]:
        species = "pig"
    elif flags["human_token"] and flags["pig_token"]:
        species = None
    if species is None:
        if flags["human_symbol"] and not flags["pig_symbol"]:
            species = "human"
        elif flags["pig_symbol"] and not flags["human_symbol"]:
            species = "pig"
        else:
            species = None
    return species, flags


def infer_species(var_df: pd.DataFrame, prefer: str = "genome") -> pd.Series:
    """
    Species inference with graceful fallbacks:
    - token: var['gene_ids'] if present else fall back to symbol
    - symbol: var['gene_id'] if present else fall back to var.index
    """
    # ---- Proof-level debug for presence of gene_id ----
    col_list = list(var_df.columns)
    print(
        "\n[DEBUG] infer_species(): raw var_df.columns (repr) =>",
        [repr(c) for c in col_list],
    )
    print(
        "[DEBUG] infer_species(): 'gene_id' in columns? =>",
        ("gene_id" in var_df.columns),
    )
    # also show case/trim-insensitive matches
    lower_strip_map = {
        c: c.strip().lower() if isinstance(c, str) else c for c in col_list
    }
    similar = [c for c, norm in lower_strip_map.items() if norm == "gene_id"]
    print(
        "[DEBUG] infer_species(): columns equivalent to 'gene_id' (case/space-insensitive) =>",
        similar,
    )
    # ---------------------------------------------------

    # Choose symbol source (fallback to index if needed)
    if "gene_id" in var_df.columns:
        symbol_series = var_df["gene_id"]
        symbol_src = "var['gene_id']"
    else:
        symbol_series = pd.Series(var_df.index, index=var_df.index, name="gene_id")
        symbol_src = "var.index"

    # Choose token source
    if "gene_ids" in var_df.columns:
        token_series = var_df["gene_ids"]
        token_src = "var['gene_ids']"
    else:
        token_series = symbol_series
        token_src = f"{symbol_src} (fallback)"

    # Minimal debug heads
    print(
        "[DEBUG] infer_species(): token source:",
        token_src,
        "| symbol source:",
        symbol_src,
    )
    try:
        print(
            "[DEBUG] infer_species(): head (first 5 rows):\n",
            var_df.head(5).to_string(index=False),
        )
    except Exception as e:
        print("[DEBUG] infer_species(): could not print var_df head:", e)

    token = token_series.astype("string").fillna("")
    symbol = symbol_series.astype("string").fillna("")
    out = []

    for t, s in zip(token, symbol):
        sp, _ = _infer_species_row(str(t), str(s))
        if sp is None:
            has_h = bool(HUMAN_RE.search(str(t))) or bool(HUMAN_RE.search(str(s)))
            has_p = bool(PIG_RE.search(str(t))) or bool(PIG_RE.search(str(s)))
            if has_h and has_p:
                if prefer == "genome":
                    if bool(HUMAN_RE.search(str(t))) and not bool(
                        PIG_RE.search(str(t))
                    ):
                        sp = "human"
                    elif bool(PIG_RE.search(str(t))) and not bool(
                        HUMAN_RE.search(str(t))
                    ):
                        sp = "pig"
                else:  # prefer == 'ensembl'
                    if bool(HUMAN_RE.search(str(s))) and not bool(
                        PIG_RE.search(str(s))
                    ):
                        sp = "human"
                    elif bool(PIG_RE.search(str(s))) and not bool(
                        HUMAN_RE.search(str(s))
                    ):
                        sp = "pig"
        out.append(sp)

    species = pd.Series(out, index=var_df.index, name="species")
    print("[DEBUG] infer_species(): value_counts =>")
    try:
        print(species.value_counts(dropna=False))
    except Exception:
        pass
    return species


# ---------------------------
# Parquet helpers
# ---------------------------
def _read_parquet_table(path: str, columns: Optional[List[str]] = None) -> pd.DataFrame:
    table = pq.read_table(path, columns=columns)
    casted = []
    for col in table.columns:
        if pa.types.is_dictionary(col.type):
            casted.append(col.cast(pa.string()))
        else:
            casted.append(col)
    table = pa.table(casted, names=table.schema.names)
    df = table.to_pandas()  # IMPORTANT: no positional args / no types_mapper dict
    return df


def load_parquet_trio(
    parquet_dir: str,
    batch_rows: int = 100_000,
    subset_cells: Optional[int] = None,
) -> ad.AnnData:
    """
    Build AnnData from Parquet trio:
      - var.parquet (must contain 'gene_id' and/or 'gene_ids')
      - obs.parquet (must contain 'cell_id' as index or column)
      - X_long.parquet with columns: cell_id (dict string), gene_id (dict string), value (double)
    """
    var_path = os.path.join(parquet_dir, "var.parquet")
    obs_path = os.path.join(parquet_dir, "obs.parquet")
    xlong_path = os.path.join(parquet_dir, "X_long.parquet")
    if not (
        os.path.exists(var_path)
        and os.path.exists(obs_path)
        and os.path.exists(xlong_path)
    ):
        raise FileNotFoundError(
            "Expected var.parquet, obs.parquet, X_long.parquet under --parquet-dir"
        )

    log.info("Reading var.parquet and obs.parquet")
    var_df = _read_parquet_table(var_path)
    obs_df = _read_parquet_table(obs_path)

    # Minimal debug prints for parquet metadata
    try:
        print("[DEBUG] var.parquet columns (repr):", [repr(c) for c in var_df.columns])
        print("[DEBUG] obs.parquet columns (repr):", [repr(c) for c in obs_df.columns])
        print("[DEBUG] var head:\n", var_df.head(3).to_string(index=False))
        print("[DEBUG] obs head:\n", obs_df.head(3).to_string(index=False))
    except Exception:
        pass

    # Normalize/make required columns if missing
    if "gene_id" not in var_df.columns and "gene_ids" in var_df.columns:
        print("[DEBUG] var.parquet missing 'gene_id' — creating from index")
        var_df["gene_id"] = var_df.index.astype("string")
    if "gene_ids" not in var_df.columns and "gene_id" in var_df.columns:
        print("[DEBUG] var.parquet missing 'gene_ids' — copying from 'gene_id'")
        var_df["gene_ids"] = var_df["gene_id"].astype("string")
    if ("gene_id" not in var_df.columns) and ("gene_ids" not in var_df.columns):
        raise ValueError(
            "var.parquet must include at least one of 'gene_id' or 'gene_ids'"
        )

    var_df = var_df.copy()
    var_df["gene_id"] = var_df["gene_id"].astype("string")
    var_df["gene_ids"] = var_df["gene_ids"].astype("string")
    var_df.index = var_df["gene_id"]  # matrix uses symbols/tokens

    if "cell_id" in obs_df.columns:
        obs_df = obs_df.copy()
        obs_df["cell_id"] = obs_df["cell_id"].astype("string")
        obs_df.index = obs_df["cell_id"]
        obs_df = obs_df.drop(columns=[c for c in ["cell_id"] if c in obs_df.columns])

    # Optional cell subset before heavy work
    if subset_cells is not None and subset_cells > 0 and subset_cells < len(obs_df):
        log.info(f"Subsetting to first {subset_cells} cells before matrix construction")
        obs_df = obs_df.iloc[:subset_cells].copy()

    # Build index maps
    cell_ids = obs_df.index.to_numpy(dtype=str)
    gene_syms = var_df.index.to_numpy(dtype=str)
    print(f"[DEBUG] obs cells: {len(cell_ids)}; var genes: {len(gene_syms)}")
    cell_map: Dict[str, int] = {cid: i for i, cid in enumerate(cell_ids)}
    gene_map: Dict[str, int] = {g: j for j, g in enumerate(gene_syms)}

    log.info("Scanning X_long.parquet into sparse COO -> CSR")

    # If we have a subset of cells, use Arrow predicate pushdown to reduce I/O.
    dataset = ds.dataset(xlong_path, format="parquet")
    cols = ["cell_id", "gene_id", "value"]

    arrow_filter = None
    if subset_cells is not None and subset_cells > 0 and subset_cells <= len(cell_ids):
        arrow_filter = ds.field("cell_id").isin(list(cell_ids))
        print(f"[DEBUG] Applying Arrow filter for {len(cell_ids)} cell_ids")

    rows_all: List[np.ndarray] = []
    cols_all: List[np.ndarray] = []
    data_all: List[np.ndarray] = []

    # Determine total rows for tqdm if available (respecting filter where possible)
    total_rows = None
    try:
        if arrow_filter is None:
            total_rows = dataset.count_rows()
        else:
            total_rows = dataset.count_rows(
                filter=arrow_filter
            )  # may raise on older pyarrow
    except Exception:
        total_rows = None

    pbar = tqdm(
        total=total_rows if isinstance(total_rows, (int, np.integer)) else None,
        desc="Reading X_long",
        unit="rows",
    )

    # Build a scanner with optional filter to avoid reading irrelevant rows
    scanner = dataset.scanner(columns=cols, filter=arrow_filter, batch_size=batch_rows)

    seen_batches = 0
    for scan_batch in scanner.to_batches():
        # Decode dict-encoded arrays (portable cast via array method)
        rb = []
        for arr in scan_batch.columns:
            rb.append(
                arr.cast(pa.string()) if pa.types.is_dictionary(arr.type) else arr
            )
        batch_tbl = pa.table(rb, names=cols)
        bdf = batch_tbl.to_pandas()  # IMPORTANT: no positional args

        if seen_batches == 0 and len(bdf) > 0:
            print(
                "[DEBUG] X_long first batch preview:\n",
                bdf.head(5).to_string(index=False),
            )

        # Map to indices, filter for present ids
        if len(bdf) > 0:
            r = bdf["cell_id"].map(cell_map).to_numpy()
            c = bdf["gene_id"].map(gene_map).to_numpy()
            v = bdf["value"].to_numpy(dtype="float64")

            mask = (~pd.isna(r)) & (~pd.isna(c))
            if np.any(mask):
                rows_all.append(r[mask].astype(int, copy=False))
                cols_all.append(c[mask].astype(int, copy=False))
                data_all.append(v[mask])

        pbar.update(len(bdf))
        seen_batches += 1

    pbar.close()

    if len(data_all) == 0:
        raise ValueError(
            "No overlapping (cell_id, gene_id) pairs between X_long and obs/var"
        )

    rows_arr = np.concatenate(rows_all)
    cols_arr = np.concatenate(cols_all)
    data_arr = np.concatenate(data_all)
    print(f"[DEBUG] COO parts: blocks={len(data_all)}; nnz={data_arr.size}")

    X_coo = coo_matrix(
        (data_arr, (rows_arr, cols_arr)), shape=(len(cell_ids), len(gene_syms))
    )
    X = X_coo.tocsr()

    adata = ad.AnnData(X=X, obs=obs_df, var=var_df)
    print(
        f"[DEBUG] Built AnnData from parquet: n_obs={adata.n_obs} n_vars={adata.n_vars}, nnz={X.nnz}"
    )
    return adata


# ---------------------------
# h5ad loader
# ---------------------------
def load_h5ad(
    h5ad_path: str, subset_cells: Optional[int] = None, use_backed: bool = False
) -> ad.AnnData:
    if use_backed and subset_cells:
        log.info(f"Reading h5ad (backed) for efficient subsampling: {h5ad_path}")
        b = sc.read_h5ad(h5ad_path, backed="r")
        n = min(subset_cells, b.n_obs)
        log.info(
            f"Subsetting to first {n} cells via backed slicing, then materializing to memory"
        )
        adata = b[:n, :].to_memory()
        print(
            f"[DEBUG] H5AD subset via backed: n_obs={adata.n_obs} n_vars={adata.n_vars}"
        )
        return adata
    else:
        log.info(f"Reading h5ad into memory: {h5ad_path}")
        adata = sc.read_h5ad(h5ad_path, backed=None)
        if subset_cells is not None and subset_cells > 0 and subset_cells < adata.n_obs:
            log.info(f"Subsetting to first {subset_cells} cells (in-memory)")
            adata = adata[:subset_cells, :].copy()
        print(
            f"[DEBUG] H5AD loaded: n_obs={adata.n_obs} n_vars={adata.n_vars} (backed=False)"
        )
        return adata


# ---------------------------
# Aggregations & flags
# ---------------------------
def compute_species_totals(adata: ad.AnnData) -> pd.DataFrame:
    if "species" not in adata.var.columns:
        raise ValueError("adata.var['species'] missing. Run species inference first.")
    X = adata.X
    if not isinstance(X, csr_matrix):
        try:
            X = X.tocsr()
        except Exception:
            X = csr_matrix(X)
    var_species = adata.var["species"].astype("string")
    human_mask = (var_species == "human").to_numpy(dtype=bool)
    pig_mask = (var_species == "pig").to_numpy(dtype=bool)
    human_sums = np.array(X[:, human_mask].sum(axis=1)).ravel()
    pig_sums = np.array(X[:, pig_mask].sum(axis=1)).ravel()
    df = pd.DataFrame(
        {
            "cell_id": adata.obs_names.astype(str),
            "total_human_umis": human_sums,
            "total_pig_umis": pig_sums,
        }
    ).set_index("cell_id")
    df["has_human"] = df["total_human_umis"] > 0
    df["has_pig"] = df["total_pig_umis"] > 0
    df["has_both"] = df["has_human"] & df["has_pig"]
    return df


# ---------------------------
# AnnSQL / DuckDB integration
# ---------------------------
class QueryHandle:
    def __init__(
        self,
        asql: Optional["AnnSQL"] = None,
        con: Optional["duckdb.DuckDBPyConnection"] = None,
    ):
        self.asql = asql
        self.con = con

    def query(self, sql: str) -> pd.DataFrame:
        if self.asql is not None:
            return self.asql.query(sql)
        return self.con.execute(sql).fetchdf()  # type: ignore


def get_query_handle_from_adata(adata: ad.AnnData) -> QueryHandle:
    if _HAS_ANNSQL:
        log.info("Registering AnnData via AnnSQL (in-memory)")
        asql = AnnSQL(adata=adata)
        print(
            f"[DEBUG] AnnSQL registered (in-memory): obs={adata.n_obs}, var={adata.n_vars}"
        )
        return QueryHandle(asql=asql)
    else:
        log.warning("AnnSQL not installed; using raw DuckDB fallback")
        con = duckdb.connect(database=":memory:")
        con.register("obs_df", adata.obs.reset_index(names="cell_id"))
        con.register("var_df", adata.var.reset_index(names="gene_id"))
        con.execute("CREATE OR REPLACE VIEW obs AS SELECT * FROM obs_df;")
        con.execute("CREATE OR REPLACE VIEW var AS SELECT * FROM var_df;")
        X = adata.X if isinstance(adata.X, csr_matrix) else csr_matrix(adata.X)
        limit = min(X.nnz, 1_000_000)
        rows, cols = X.nonzero()
        rows, cols = rows[:limit], cols[:limit]
        vals = np.array(X[rows, cols]).ravel()
        long_df = pd.DataFrame(
            {
                "cell_id": adata.obs_names.to_numpy()[rows],
                "gene_id": adata.var_names.to_numpy()[cols],
                "value": vals,
            }
        )
        con.register("X_long_sample", long_df)
        con.execute("CREATE OR REPLACE VIEW X_long AS SELECT * FROM X_long_sample;")
        print(
            f"[DEBUG] DuckDB fallback views registered: obs, var, X_long_sample (n={len(long_df)})"
        )
        return QueryHandle(con=con)


def get_query_handle_from_asql_path(asql_path: str) -> QueryHandle:
    if not _HAS_ANNSQL:
        raise RuntimeError(
            "Opening a persistent AnnSQL DB requires AnnSQL (pip install AnnSQL)"
        )
    if not os.path.exists(asql_path):
        raise FileNotFoundError(f"AnnSQL DB not found: {asql_path}")
    log.info(f"Opening AnnSQL database: {asql_path}")
    asql = AnnSQL(db=asql_path)
    print(f"[DEBUG] AnnSQL opened from disk: {asql_path}")
    return QueryHandle(asql=asql)


def run_example_queries(qh: QueryHandle) -> None:
    """
    Run example SQL queries and print their heads, defensively:
      - Try 'leiden' then 'louvain' for cluster column
      - Only run top-genes if X_long exists
    """
    log.info("Running example SQL queries")

    # ---------- Dual cells per cluster (leiden or louvain) ----------
    cluster_col = None
    for cand in ("leiden", "louvain"):
        try:
            qh.query(f"SELECT {cand} FROM obs LIMIT 1")
            cluster_col = cand
            break
        except Exception as e:
            pass

    if cluster_col:
        try:
            q2 = f"""
            SELECT
              CAST({cluster_col} AS VARCHAR) AS cluster,
              SUM(CASE WHEN has_both THEN 1 ELSE 0 END) AS dual_cells,
              COUNT(*) AS total_cells
            FROM obs
            GROUP BY 1
            ORDER BY dual_cells DESC
            """
            res2 = qh.query(q2)
            log.info(
                "Dual cells per cluster (using %s):\n%s",
                cluster_col,
                res2.head(10).to_string(index=False),
            )
        except Exception as e:
            log.warning("Cluster summary query failed: %s", e)
    else:
        log.warning(
            "No cluster column found (tried: 'leiden', 'louvain'). Skipping cluster summary."
        )

    # ---------- Top human genes in dual cells (requires X_long) ----------
    has_x_long = True
    try:
        qh.query("SELECT * FROM X_long LIMIT 1")
    except Exception:
        has_x_long = False

    if has_x_long:
        try:
            q1 = """
            WITH dual AS (SELECT cell_id FROM obs WHERE has_both)
            SELECT x.gene_id, SUM(x.value) AS total_counts
            FROM X_long x
            JOIN dual d USING (cell_id)
            JOIN var v USING (gene_id)
            WHERE v.species = 'human'
            GROUP BY x.gene_id
            ORDER BY total_counts DESC
            LIMIT 20
            """
            res1 = qh.query(q1)
            log.info(
                "Top genes in dual cells (human species):\n%s",
                res1.to_string(index=False),
            )
        except Exception as e:
            log.warning("Top-genes query failed: %s", e)
    else:
        log.info(
            "Skipping top-genes SQL example: X_long view not available in this backend."
        )


# ---------------------------
# Plot
# ---------------------------
def save_scatter(df: pd.DataFrame, out_png: str) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 6))
    plt.scatter(df["total_human_umis"], df["total_pig_umis"], s=3, alpha=0.5)
    plt.xlabel("Human UMIs per cell")
    plt.ylabel("Pig UMIs per cell")
    plt.title("Human vs Pig counts per cell")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


# ---------------------------
# Gene lists (optional; memory heavy)
# ---------------------------
def build_gene_lists(adata: ad.AnnData) -> Tuple[pd.Series, pd.Series]:
    X = adata.X.tocsr()
    species = adata.var["species"].astype("string")
    human_cols = np.where(species == "human")[0]
    pig_cols = np.where(species == "pig")[0]
    human_syms = adata.var_names.to_numpy()[human_cols]
    pig_syms = adata.var_names.to_numpy()[pig_cols]
    human_lists, pig_lists = [], []
    for i in tqdm(range(adata.n_obs), desc="Building gene lists"):
        row = X.getrow(i)
        cols_nz = row.indices
        h_mask = np.isin(cols_nz, human_cols)
        p_mask = np.isin(cols_nz, pig_cols)
        h_syms = human_syms[np.searchsorted(human_cols, cols_nz[h_mask])]
        p_syms = pig_syms[np.searchsorted(pig_cols, cols_nz[p_mask])]
        human_lists.append(",".join(map(str, h_syms)))
        pig_lists.append(",".join(map(str, p_syms)))
    return (
        pd.Series(human_lists, index=adata.obs_names, name="human_genes"),
        pd.Series(pig_lists, index=adata.obs_names, name="pig_genes"),
    )


# ---------------------------
# Main
# ---------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Species mixture analysis with Scanpy + AnnSQL/DuckDB"
    )
    g_in = ap.add_mutually_exclusive_group(required=False)
    g_in.add_argument("--h5ad", type=str, help="Path to .h5ad file")
    g_in.add_argument(
        "--parquet-dir",
        type=str,
        help="Directory containing var.parquet, obs.parquet, X_long.parquet",
    )
    ap.add_argument(
        "--backed",
        action="store_true",
        help="Use backed='r' when reading h5ad for efficient subsampling",
    )
    ap.add_argument(
        "--asql-db",
        type=str,
        default=None,
        help="Path to an existing AnnSQL .asql database to open",
    )
    ap.add_argument(
        "--subset-cells",
        type=int,
        default=None,
        help="Subset to N cells before heavy work",
    )
    ap.add_argument(
        "--batch-rows",
        type=int,
        default=100000,
        help="Parquet streaming batch size (X_long)",
    )
    ap.add_argument(
        "--build-gene-lists",
        action="store_true",
        help="Also emit human_genes/pig_genes per cell (memory heavy)",
    )
    ap.add_argument(
        "--prefer",
        choices=["genome", "ensembl"],
        default="genome",
        help="On conflict, prefer token(genome) or symbol(ensembl)",
    )
    ap.add_argument("--outdir", type=str, default="out", help="Output directory")
    ap.add_argument(
        "--save-h5ad",
        type=str,
        default=None,
        help="Optional path to save annotated h5ad",
    )
    ap.add_argument(
        "--run-sql-examples",
        action="store_true",
        help="Execute example SQL queries after setup",
    )
    ap.add_argument(
        "--asql-make-db-dir",
        type=str,
        default=None,
        help="Directory to write a persistent AnnSQL DB",
    )
    ap.add_argument(
        "--asql-db-name",
        type=str,
        default=None,
        help="Name for the AnnSQL DB (requires --asql-make-db-dir)",
    )

    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # Case: Open existing AnnSQL DB only
    if args.asql_db and not (args.h5ad or args.parquet_dir):
        qh = get_query_handle_from_asql_path(args.asql_db)
        if args.run_sql_examples:
            run_example_queries(qh)
        return

    # Load AnnData
    if args.h5ad:
        adata = load_h5ad(
            args.h5ad, subset_cells=args.subset_cells, use_backed=args.backed
        )
    elif args.parquet_dir:
        adata = load_parquet_trio(
            args.parquet_dir, batch_rows=args.batch_rows, subset_cells=args.subset_cells
        )
    else:
        raise SystemExit("You must provide either --h5ad, --parquet-dir, or --asql-db")

    # --- Proof-level debug BEFORE inference ---
    print("\n[DEBUG] Before infer_species()")
    print("[DEBUG] var columns (repr):", [repr(c) for c in adata.var.columns])
    print(
        "[DEBUG] 'gene_id' in adata.var.columns? =>", ("gene_id" in adata.var.columns)
    )
    # show case/space-insensitive candidates
    lower_strip_map = {
        c: c.strip().lower() if isinstance(c, str) else c for c in adata.var.columns
    }
    similar = [c for c, norm in lower_strip_map.items() if norm == "gene_id"]
    print(
        "[DEBUG] columns equivalent to 'gene_id' (case/space-insensitive) =>", similar
    )
    try:
        cols_to_show = [c for c in ["gene_id", "gene_ids"] if c in adata.var.columns]
        if cols_to_show:
            print(
                "[DEBUG] var[['gene_id','gene_ids']] head:\n",
                adata.var[cols_to_show].head(5).to_string(index=False),
            )
        else:
            print("[DEBUG] var head:\n", adata.var.head(5).to_string(index=False))
    except Exception as e:
        print("[DEBUG] Could not print pre-infer var preview:", e)

    # Species inference
    log.info("Inferring species from var")
    adata.var["species"] = infer_species(adata.var, prefer=args.prefer)

    print("[DEBUG] After infer_species() — species counts:")
    try:
        print(adata.var["species"].value_counts(dropna=False))
    except Exception as e:
        print("[DEBUG] Could not print species counts:", e)

    # Totals
    log.info("Computing per-cell human/pig totals")
    counts_df = compute_species_totals(adata)
    for col in counts_df.columns:
        adata.obs[col] = counts_df[col].values

    # Optional gene lists
    if args.build_gene_lists:
        log.warning("Building gene lists per cell: this may be memory heavy.")
        human_list, pig_list = build_gene_lists(adata)
        counts_df = counts_df.join(human_list).join(pig_list)
        adata.obs["human_genes"] = human_list
        adata.obs["pig_genes"] = pig_list

    # Outputs
    out_parquet = os.path.join(args.outdir, "cell_species_counts.parquet")
    out_csv = os.path.join(args.outdir, "cell_species_counts.csv")
    counts_df.reset_index().to_parquet(out_parquet, index=False)
    counts_df.reset_index().to_csv(out_csv, index=False)
    log.info(f"Wrote {out_parquet} and {out_csv}")

    out_png = os.path.join(args.outdir, "human_vs_pig_counts_scatter.png")
    save_scatter(counts_df, out_png)
    log.info(f"Wrote {out_png}")

    if args.save_h5ad:
        save_path = args.save_h5ad
        adata.write(save_path)
        log.info(f"Wrote {save_path}")

    # AnnSQL / DuckDB registration
    qh: Union[QueryHandle, None] = None
    if args.asql_make_db_dir and args.asql_db_name:
        if not _HAS_ANNSQL:
            log.error(
                "AnnSQL is not installed; cannot create a persistent .asql DB. pip install AnnSQL"
            )
        else:
            os.makedirs(args.asql_make_db_dir, exist_ok=True)
            log.info(
                f"Creating AnnSQL DB: dir={args.asql_make_db_dir}, name={args.asql_db_name}"
            )
            MakeDb(
                adata=adata, db_name=args.asql_db_name, db_path=args.asql_make_db_dir
            )
            asql_path = os.path.join(args.asql_make_db_dir, f"{args.asql_db_name}.asql")
            log.info(f"AnnSQL DB written to: {asql_path}")
            qh = get_query_handle_from_asql_path(asql_path)

    if qh is None:
        qh = get_query_handle_from_adata(adata)

    if args.run_sql_examples:
        run_example_queries(qh)

    # QC summary
    n_human_only = int((counts_df["has_human"] & ~counts_df["has_pig"]).sum())
    n_pig_only = int((counts_df["has_pig"] & ~counts_df["has_human"]).sum())
    n_dual = int((counts_df["has_both"]).sum())
    n_none = int((~counts_df["has_human"] & ~counts_df["has_pig"]).sum())
    log.info(
        f"QC: human-only={n_human_only}, pig-only={n_pig_only}, dual={n_dual}, none={n_none}"
    )


if __name__ == "__main__":
    main()
