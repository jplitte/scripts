from pathlib import Path
import argparse
from xeno_parition_tools import PipelineConfig, DualSpeciesPipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True, type=Path)
    ap.add_argument("--out", default=Path("out"), type=Path)
    ap.add_argument("--counts-layer", default="counts")
    ap.add_argument("--leiden-key", default="Leiden")
    ap.add_argument("--min-human", type=int, default=10)
    ap.add_argument("--min-pig", type=int, default=10)
    ap.add_argument("--orthologs", type=Path, default=None)
    ap.add_argument("--celltypist-model", type=Path, default=None)

    # NEW: optional tall-parquet flags
    ap.add_argument(
        "--write-tall",
        action="store_true",
        help="If set, also write tall Parquet (cell_id,gene_id,value). Off by default.",
    )
    ap.add_argument(
        "--tall-out",
        type=Path,
        default=Path("out/X_long.parquet"),
        help="Output dir for tall Parquet dataset.",
    )
    ap.add_argument(
        "--tall-partition-by",
        type=str,
        default=None,
        help="obs column to partition tall Parquet (e.g., Leiden).",
    )
    ap.add_argument(
        "--tall-batch-nnz",
        type=int,
        default=5_000_000,
        help="Nonzeros per write batch for tall Parquet.",
    )

    args = ap.parse_args()

    cfg = PipelineConfig(
        h5ad_path=args.h5ad,
        out_dir=args.out,
        counts_layer=args.counts_layer,
        leiden_key=args.leiden_key,
        min_counts_human=args.min_human,
        min_counts_pig=args.min_pig,
        orthologs_csv=args.orthologs,
        celltypist_model=args.celltypist_model,
        # NEW:
        generate_tall_parquet=args.write_tall,
        tall_out_dir=args.tall_out,
        tall_partition_by=args.tall_partition_by,
        tall_batch_nnz=args.tall_batch_nnz,
    )
    DualSpeciesPipeline(cfg).run()


if __name__ == "__main__":
    main()
