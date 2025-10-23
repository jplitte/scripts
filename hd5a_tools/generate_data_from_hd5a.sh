#!/usr/bin/env bash
set -euo pipefail

# --- Force conda run to execute from this repo ---
REPO_ROOT="$(pwd)"
RUN_CONDA() {
  local env="$1"; shift
  conda run -n "$env" bash -lc "cd \"$REPO_ROOT\" && $*"
}

# Unified pipeline:
#   1) Export from .h5ad → CSV/MTX (based on YAML)
#   2) Migrate CSVs → Parquet via json_migrate.sh (no input paths inside YAML)
#
# Usage:
#   ./run_from_unified_yaml.sh -i /path/file.h5ad -c illumina_spatial_full.yml
# Optional:
#   --only exports     (skip migration)
#   --only migrate     (assumes exports already done)
#
# Requires:
#   - yq (https://github.com/mikefarah/yq)
#   - ./parse_anndata_hd5a.py (executable)
#   - ./json_migrate.sh (your modified version that REQUIRES -i)

H5AD=""
CFG=""
ONLY="all"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -i|--input) H5AD="$2"; shift 2;;
    -c|--config) CFG="$2"; shift 2;;
    --only) ONLY="$2"; shift 2;;
    -h|--help)
      echo "Usage: $(basename "$0") -i INPUT.h5ad -c CONFIG.yml [--only exports|migrate]"
      exit 0;;
    *) echo "[ERR] unknown arg: $1"; exit 1;;
  esac
done

[[ -n "$H5AD" && -f "$H5AD" ]] || { echo "[ERR] -i/--input .h5ad required"; exit 1; }
[[ -n "$CFG"  && -f "$CFG"  ]] || { echo "[ERR] -c/--config YAML required"; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLI_PARSE="${SCRIPT_DIR}/parse_anndata_hd5a.py"
CLI_MIGRATE="${SCRIPT_DIR}/json_migrate.sh"

command -v yq >/dev/null || { echo "[ERR] yq not found"; exit 1; }
[[ -x "$CLI_PARSE" ]]   || { echo "[ERR] not executable: $CLI_PARSE"; exit 1; }
[[ -x "$CLI_MIGRATE" ]] || { echo "[ERR] not executable: $CLI_MIGRATE"; exit 1; }

yqget(){ yq -r "$1" "$CFG"; }

MIG_ENV="$(yqget '.migration.env')"
MIG_BACKEND="$(yqget '.migration.backend')"

echo "[info] h5ad=$H5AD"
echo "[info] env=$MIG_ENV backend=$MIG_BACKEND"

mkdir -p "$(yqget '.output_dir // "out"')"

# ---------------- 1) EXPORTS ----------------
if [[ "$ONLY" == "all" || "$ONLY" == "exports" ]]; then
  # obs
  if yq -e '.exports.obs? // empty' "$CFG" >/dev/null; then
    OBS_COLS="$(yqget '.exports.obs.columns | join(",")')"
    OBS_ID="$(yqget '.exports.obs.id_header')"
    OBS_CSV="$(yqget '.exports.obs.out_csv')"
    mkdir -p "$(dirname "$OBS_CSV")"
    echo "[info] export obs → $OBS_CSV"
    "$CLI_PARSE" export-obs -i "$H5AD" --cols "$OBS_COLS" --id-header "$OBS_ID" -o "$OBS_CSV"
  fi

  # var
  if yq -e '.exports.var? // empty' "$CFG" >/dev/null; then
    VAR_COLS="$(yqget '.exports.var.columns | join(",")')"
    VAR_ID="$(yqget '.exports.var.id_header')"
    VAR_CSV="$(yqget '.exports.var.out_csv')"
    mkdir -p "$(dirname "$VAR_CSV")"
    echo "[info] export var → $VAR_CSV"
    "$CLI_PARSE" export-var -i "$H5AD" --cols "$VAR_COLS" --id-header "$VAR_ID" -o "$VAR_CSV"
  fi

  # obsm list
  if yq -e '.exports.obsm? // empty' "$CFG" >/dev/null; then
    N="$(yqget '.exports.obsm | length')"
    for (( i=0; i<N; i++ )); do
      KEY="$(yqget ".exports.obsm[$i].key")"
      AXIS="$(yqget ".exports.obsm[$i].axis")"
      PREF="$(yqget ".exports.obsm[$i].col_prefix")"
      IDH="$(yqget ".exports.obsm[$i].id_header")"
      OUTCSV="$(yqget ".exports.obsm[$i].out_csv")"
      mkdir -p "$(dirname "$OUTCSV")"
      echo "[info] export obsm[$i] key=$KEY → $OUTCSV"
      "$CLI_PARSE" export-mapping -i "$H5AD" --store obsm --key "$KEY" --axis "$AXIS" --col-prefix "$PREF" --id-header "$IDH" -o "$OUTCSV"
    done
  fi

  # X (optional)
  if yq -e '.exports.X? // empty' "$CFG" >/dev/null; then
    X_ENABLED="$(yqget '.exports.X.enabled // "false"')"
    if [[ "$X_ENABLED" == "true" ]]; then
      X_FMT="$(yqget '.exports.X.fmt')"
      X_OUT="$(yqget '.exports.X.out')"
      X_IDS="$(yqget '.exports.X.include_ids // "false"')"
      mkdir -p "$(dirname "$X_OUT")"
      echo "[info] export X (fmt=$X_FMT) → $X_OUT"
      if [[ "$X_IDS" == "true" ]]; then
        "$CLI_PARSE" export-X -i "$H5AD" --fmt "$X_FMT" --include-ids -o "$X_OUT"
      else
        "$CLI_PARSE" export-X -i "$H5AD" --fmt "$X_FMT" -o "$X_OUT"
      fi
    fi
  fi
fi

# ---------------- 2) MIGRATIONS ----------------
if [[ "$ONLY" == "all" || "$ONLY" == "migrate" ]]; then
  COUNT="$(yq -r '.migration.datasets | length' "$CFG")"
  [[ "$COUNT" =~ ^[0-9]+$ ]] || COUNT=0
  echo "[info] migrate datasets=$COUNT"

  for (( d=0; d<COUNT; d++ )); do
    NAME="$(yq -r ".migration.datasets[$d].name" "$CFG")"
    IN_FMT="$(yq -r ".migration.datasets[$d].input.format" "$CFG")"
    IN_REC="$(yq -r ".migration.datasets[$d].input.record_path // \"\"" "$CFG")"
    OUT_FMT="$(yq -r ".migration.datasets[$d].output.format" "$CFG")"
    OUT_PATH="$(yq -r ".migration.datasets[$d].output.path" "$CFG")"
    mkdir -p "$(dirname "$OUT_PATH")"

    # Resolve input path from exports by dataset name / key
    case "$NAME" in
      obs) IN_PATH="$(yq -r '.exports.obs.out_csv' "$CFG")" ;;
      var) IN_PATH="$(yq -r '.exports.var.out_csv' "$CFG")" ;;
      *)
        N_OBSM="$(yq -r '.exports.obsm | length' "$CFG")"
        IN_PATH=""
        for (( i=0; i<N_OBSM; i++ )); do
          K="$(yq -r ".exports.obsm[$i].key" "$CFG")"
          O="$(yq -r ".exports.obsm[$i].out_csv" "$CFG")"
          if [[ "$K" == "$NAME" ]]; then IN_PATH="$O"; break; fi
        done
        [[ -n "$IN_PATH" ]] || { echo "[ERR] cannot resolve input for dataset '$NAME'"; exit 1; }
        ;;
    esac

    echo "[info] migrate[$d] $NAME : $IN_PATH → $OUT_PATH"

    TMP_CFG="$(mktemp -t mig_XXXXXX.yml)"
    {
      echo "input:"
      echo "  path: \"$IN_PATH\""
      echo "  format: \"$IN_FMT\""
      echo "  record_path: \"$IN_REC\""
      echo "mapping:"
    } > "$TMP_CFG"

    # Convert mapping (JSON) -> YAML and indent under 'mapping:'
    yq -r ".migration.datasets[$d].mapping" "$CFG" \
    | RUN_CONDA -n "$MIG_ENV" python - "$TMP_CFG" <<'PY'
import sys, json, yaml, io
tmp_cfg = sys.argv[1]
data = json.load(sys.stdin)
y = yaml.safe_dump(data, sort_keys=False, default_flow_style=False)
indented = "\n".join(("  " + line) if line.strip() else line for line in y.splitlines())
with open(tmp_cfg, "a") as f:
    f.write(indented + "\n")
PY

    {
      echo "output:"
      echo "  format: \"$OUT_FMT\""
      echo "  path: \"$OUT_PATH\""
    } >> "$TMP_CFG"

    # Validate temp YAML
    yq -r '.' "$TMP_CFG" >/dev/null || { echo "[ERR] temp config invalid: $TMP_CFG"; cat "$TMP_CFG"; exit 1; }

    # Run migration (backend sees full {input, mapping, output})
    ./json_migrate.sh -e "$MIG_ENV" -c "$TMP_CFG" -b "$MIG_BACKEND" -i "$IN_PATH"

    rm -f "$TMP_CFG"
  done
fi



echo "[ok] pipeline complete."
