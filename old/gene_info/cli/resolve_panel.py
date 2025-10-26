#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from gene_info.config import ApiConfig, Behavior
from gene_info.clients.ensembl import EnsemblClient
from gene_info.clients.hpa import HPAClient
from gene_info.clients.rnacentral import RNAcentralClient
from gene_info.clients.ncbi import NCBIClient
from gene_info.resolvers.mirna import MiRNAResolver
from gene_info.resolvers.gene import GeneResolver
from gene_info.models import PanelRow, ResultRow, OUTPUT_FIELDS


def looks_like_mirna(sym: str) -> bool:
    import re

    return bool(
        re.match(
            r"(?i)^(?:[a-z]{3}-)?(?:mir|mirna|let)-\d+[a-z]?(?:-\d+)?(?:-(?:5p|3p))?$|^MIR\d+$",
            sym or "",
        )
    )


def main():
    ap = argparse.ArgumentParser(
        description="Resolve human↔pig panel CSV using Ensembl/HPA/RNAcentral/NCBI."
    )
    ap.add_argument(
        "--in",
        dest="inp",
        required=True,
        help="Input CSV: symbol,species,probe_set,category",
    )
    ap.add_argument("--out", dest="outp", required=True, help="Output CSV path")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-cell-types", action="store_true")
    args = ap.parse_args()

    cfg = ApiConfig()
    beh = Behavior(max_workers=args.workers)

    ens = EnsemblClient(cfg)
    hpa = HPAClient(cfg, beh)
    rna = RNAcentralClient(cfg)
    ncbi = NCBIClient(cfg)

    # warmup ping (non-fatal)
    ens.ping()

    # load & de-dup
    with open(args.inp, newline="") as fh:
        rdr = csv.DictReader(fh)
        need = {"symbol", "species", "probe_set", "category"}
        if not need.issubset(set(rdr.fieldnames or [])):
            sys.exit(f"Missing columns. Need: {', '.join(sorted(need))}")
        seen, rows = set(), []
        for row in rdr:
            key = (
                (row.get("symbol") or "").strip().lower(),
                (row.get("species") or "").strip().lower(),
            )
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                PanelRow(
                    symbol=(row.get("symbol") or "").strip(),
                    species=(row.get("species") or "").strip(),
                    probe_set=(row.get("probe_set") or "").strip(),
                    category=(row.get("category") or "").strip(),
                )
            )

    mi = MiRNAResolver(rna, hpa, ens)
    ge = GeneResolver(ens, hpa, ncbi)

    out_rows = [None] * len(rows)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        for i, pr in enumerate(rows):
            if looks_like_mirna(pr.symbol):
                futs[ex.submit(mi.resolve, pr, args.no_cell_types)] = i
            else:
                futs[ex.submit(ge.resolve, pr, args.no_cell_types)] = i

        for fut in tqdm(
            as_completed(futs), total=len(futs), desc="Resolving", unit="gene"
        ):
            idx = futs[fut]
            try:
                out_rows[idx] = fut.result().values
            except Exception as e:
                # fail-soft: emit stub row with error note
                pr = rows[idx]
                stub = ResultRow().values
                stub["symbol"] = pr.symbol
                stub["species"] = pr.species
                stub["caution_note"] = f"row failed: {e}"
                out_rows[idx] = stub

    with open(args.outp, "w", newline="") as oh:
        w = csv.DictWriter(oh, fieldnames=OUTPUT_FIELDS)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)


if __name__ == "__main__":
    main()
