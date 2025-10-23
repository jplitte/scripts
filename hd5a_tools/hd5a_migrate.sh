#!/usr/bin/env bash
set -euo pipefail

ENV_NAME=""
CONFIG=""
INPUT_PATH=""
BACKEND="pandas"   # or dask

# NEW: optional MTX -> tall Parquet settings
MTX_PATH=""
MTX_OUT="out/X_long.parquet"
MTX_PARTITION_BY=""
MTX_BATCH_NNZ="5000000"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLI_PANDAS="${SCRIPT_DIR}/json_to_pandas.py"
CLI_DASK="${SCRIPT_DIR}/json_to_dask.py"
MTX_CONVERTER="${SCRIPT_DIR}/mtx_to_tall_parquet.py"   # <-- from earlier

usage() {
  cat <<EOF
Usage: $(basename "$0") -e ENV -c CONFIG.yml -i INPUT_FILE [-b pandas|dask]
       [--mtx PATH] [--mtx-out DIR] [--partition-by COL] [--batch-nnz N]
       [-- <extra args>]

This reads an integrated migration YAML (WITHOUT input.path),
injects the required input file path, and runs the selected backend.
Optionally, if --mtx is provided, it will also convert MTX to a tall Parquet dataset.

Required:
  -e, --env         Conda environment name
  -c, --config      YAML config path
  -i, --input       Input data file (e.g., out/obs.csv or out/obs.jsonl)

Optional:
  -b, --backend     pandas|dask  (default: pandas)

MTX -> Tall Parquet (optional):
      --mtx PATH            Path to X.mtx (cells x genes). If provided, converter runs.
      --mtx-out DIR         Output Parquet dataset directory (default: out/X_long.parquet)
      --partition-by COL    obs column name to partition by (e.g., Leiden, batch)
      --batch-nnz N         Nonzeros per write batch (default: 5000000)

Everything after '--' is passed through to the backend script.

Examples:
  $(basename "$0") -e spatial -c configs/obs_migrate.yml -i out/obs.csv
  $(basename "$0") -e spatial -c configs/var_migrate.yml -i out/var.jsonl -b dask
  $(basename "$0") -e spatial -c configs/all.yml -i out/obs.csv --mtx out/X.mtx --partition-by Leiden
EOF
}

# --- parse args ---
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -e|--env) ENV_NAME="$2"; shift 2;;
    -c|--config) CONFIG="$2"; shift 2;;
    -i|--input) INPUT_PATH="$2"; shift 2;;
    -b|--backend) BACKEND="$2"; shift 2;;

    # NEW: MTX flags
    --mtx) MTX_PATH="$2"; shift 2;;
    --mtx-out) MTX_OUT="$2"; shift 2;;
    --partition-by) MTX_PARTITION_BY="$2"; shift 2;;
    --batch-nnz) MTX_BATCH_NNZ="$2"; shift 2;;

    -h|--help) usage; exit 0;;
    --) shift; EXTRA_ARGS+=("$@"); break;;
    *) echo "Unknown arg: $1"; usage; exit 1;;
  esac
done

# --- validations ---
[[ -n "${ENV_NAME}"    ]] || { echo "ERROR: --env is required"; exit 1; }
[[ -n "${CONFIG}"      ]] || { echo "ERROR: --config is required"; exit 1; }
[[ -n "${INPUT_PATH}"  ]] || { echo "ERROR: --input is required"; exit 1; }
[[ -f "${CONFIG}"      ]] || { echo "ERROR: config not found: ${CONFIG}"; exit 1; }
[[ -f "${INPUT_PATH}"  ]] || { echo "ERROR: input file not found: ${INPUT_PATH}"; exit 1; }

case "$BACKEND" in
  pandas) CLI="$CLI_PANDAS";;
  dask)   CLI="$CLI_DASK";;
  *) echo "ERROR: backend must be pandas or dask"; exit 1;;
esac

[[ -f "${CLI}" ]] || { echo "ERROR: backend script not found: ${CLI}"; exit 1; }
command -v conda >/dev/null 2>&1 || { echo "ERROR: conda not found in PATH"; exit 1; }

echo "[info] env=${ENV_NAME} backend=${BACKEND}"
echo "[info] config=${CONFIG}"
echo "[info] input=${INPUT_PATH}"
if [[ -n "${MTX_PATH}" ]]; then
  echo "[info] mtx=${MTX_PATH}"
  echo "[info] mtx_out=${MTX_OUT}"
  [[ -f "${MTX_PATH}" ]] || { echo "ERROR: --mtx file not found: ${MTX_PATH}"; exit 1; }
  [[ -f "${MTX_CONVERTER}" ]] || { echo "ERROR: converter not found: ${MTX_CONVERTER}"; exit 1; }
fi
if [[ -n "${MTX_PARTITION_BY}" ]]; then
  echo "[info] partition_by=${MTX_PARTITION_BY}"
fi
echo "[info] batch_nnz=${MTX_BATCH_NNZ}"
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  printf '[info] extra args:'; printf ' %q' "${EXTRA_ARGS[@]}"; echo
fi

# --- create a temp config with input.path injected ---
TMP_CFG="$(mktemp -t jmigrate_XXXXXX.yml)"
cleanup() { rm -f "${TMP_CFG}"; }
trap cleanup EXIT

# Use python inside the target conda env to avoid host dependency issues
conda run -n "${ENV_NAME}" python - <<'PY' "$CONFIG" "$INPUT_PATH" "$TMP_CFG"
import sys, yaml, os
cfg_path, input_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]

with open(cfg_path, "r") as f:
    cfg = yaml.safe_load(f)

# Ensure 'input' section exists and inject the path (absolute)
cfg.setdefault("input", {})
cfg["input"]["path"] = os.path.abspath(input_path)

with open(out_path, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

print(f"[info] temp config written: {out_path}")
PY

# --- run backend with the temp config ---
conda run -n "${ENV_NAME}" python "${CLI}" -c "${TMP_CFG}" "${EXTRA_ARGS[@]}"

# --- OPTIONAL: MTX -> tall Parquet step ---
if [[ -n "${MTX_PATH}" ]]; then
  echo "[info] running MTX -> tall Parquet converter…"
  # Defaults assume your YAML exported obs/var to 'out/obs.parquet' and 'out/var.parquet'
  OBS_PQ="out/obs.parquet"
  VAR_PQ="out/var.parquet"
  [[ -f "${OBS_PQ}" ]] || { echo "ERROR: obs parquet not found at ${OBS_PQ}"; exit 1; }
  [[ -f "${VAR_PQ}" ]] || { echo "ERROR: var parquet not found at ${VAR_PQ}"; exit 1; }

  MTX_ARGS=( "--obs" "${OBS_PQ}" "--var" "${VAR_PQ}" "--mtx" "${MTX_PATH}" "--out" "${MTX_OUT}" "--batch-nnz" "${MTX_BATCH_NNZ}" )
  if [[ -n "${MTX_PARTITION_BY}" ]]; then
    MTX_ARGS+=( "--partition-by" "${MTX_PARTITION_BY}" )
  fi

  conda run -n "${ENV_NAME}" python "${MTX_CONVERTER}" "${MTX_ARGS[@]}"
  echo "[ok] tall Parquet written to: ${MTX_OUT}"
fi
