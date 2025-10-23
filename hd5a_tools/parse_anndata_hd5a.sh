#!/usr/bin/env bash
set -euo pipefail

#EXAMPLES
# Show dataset summary
#./scripts/h5ad.sh info -i data/sample.h5ad
#
# List obs columns
#./scripts/h5ad.sh list obs -i data/sample.h5ad
#
# Export the expression matrix as CSV
#./scripts/h5ad.sh export-X -i data/sample.h5ad --fmt csv -o data/X.csv --include-ids
#
# Export UMAP embedding
#./scripts/h5ad.sh export-obsm -i data/sample.h5ad --key X_umap -o data/umap.csv
#
# Export obs metadata
#./scripts/h5ad.sh export-obs -i data/sample.h5ad --cols cluster,cell_type -o data/obs.csv

# --- Configuration ---
ENV_NAME="spatial"    # change to your conda env name
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLI="${SCRIPT_DIR}/parse_anndata_hd5a.py"

if [[ ! -f "$CLI" ]]; then
  echo "Error: parse_hd5a.py not found at $CLI"
  exit 1
fi

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 [subcommand] [options...]"
  echo "Example: $0 info -i data/sample.h5ad"
  exit 1
fi

# --- Execute ---
conda run -n "$ENV_NAME" python "$CLI" "$@"
