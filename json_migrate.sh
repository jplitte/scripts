#!/usr/bin/env bash
set -euo pipefail

ENV_NAME=""
CONFIG=""
INPUT_PATH=""
BACKEND="pandas"   # or dask

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLI_PANDAS="${SCRIPT_DIR}/json_to_pandas.py"
CLI_DASK="${SCRIPT_DIR}/json_to_dask.py"

usage() {
  cat <<EOF
Usage: $(basename "$0") -e ENV -c CONFIG.yml -i INPUT_FILE [-b pandas|dask] [-- <extra args>]

This reads an integrated migration YAML (WITHOUT input.path),
injects the required input file path, and runs the selected backend.

Options:
  -e, --env       Conda environment name (required)
  -c, --config    YAML config path (required)
  -i, --input     Input data file (required)  # e.g., out/obs.csv or out/obs.jsonl
  -b, --backend   pandas|dask  (default: pandas)

Everything after '--' is passed through to the backend script.

Examples:
  $(basename "$0") -e spatial -c configs/obs_migrate.yml -i out/obs.csv
  $(basename "$0") -e spatial -c configs/var_migrate.yml -i out/var.jsonl -b dask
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
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  printf '[info] extra args:'; printf ' %q' "${EXTRA_ARGS[@]}"; echo
fi

# --- create a temp config with input.path injected ---
TMP_CFG="$(mktemp -t jmigrate_XXXXXX.yml)"

# Use python inside the target conda env to avoid host dependency issues
conda run -n "${ENV_NAME}" python - <<PY "$CONFIG" "$INPUT_PATH" "$TMP_CFG"
import sys, yaml, os
cfg_path, input_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]

with open(cfg_path, "r") as f:
    cfg = yaml.safe_load(f)

# Ensure 'input' section exists and inject the path
if "input" not in cfg or cfg["input"] is None:
    cfg["input"] = {}
cfg["input"]["path"] = os.path.abspath(input_path)

# Write temp config
with open(out_path, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

print(f"[info] temp config written: {out_path}")
PY

# --- run backend with the temp config ---
conda run -n "${ENV_NAME}" python "${CLI}" -c "${TMP_CFG}" "${EXTRA_ARGS[@]}"

# Clean up temp config
rm -f "${TMP_CFG}"
