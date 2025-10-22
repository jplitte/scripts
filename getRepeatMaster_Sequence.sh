#!/usr/bin/env bash
# Grab squences of repeat elements from a genome based on RepeatMasker annotations.
# Optionally build a consensus sequence using MAFFT and EMBOSS cons.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
./getRepeatMaster_Sequence.sh \
  --download-fasta http://hgdownload.soe.ucsc.edu/goldenPath/susScr11/bigZips/susScr11.fa.gz \
  --download-rmsk susScr11 \
  --pattern 'Pre0_SS|PRE1|PRE-1|PRE1a' \
  --out-prefix pig_PRE1 \
  --min-length 260 \
  --max-length 400 \
  --consensus


Options:
  --genome-fasta    Path to genome FASTA (already downloaded).
  --download-fasta  URL to genome FASTA (.fa.gz or .fa).
  --rmsk            Path to UCSC rmsk.txt or rmsk.txt.gz.
  --download-rmsk   UCSC assembly (e.g., susScr11, hg38).
  --pattern         Regex for repeat names.
  --min-length      Minimum repeat length (default 260).
  --max-length      Maximum repeat length (default 400).
  --out-prefix      Output prefix (default: repeats).
  --consensus       Build consensus sequence (requires mafft + EMBOSS cons).
  --help            Show this help.
USAGE
}

GENOME_FASTA=""
DOWNLOAD_FASTA=""
RMSK_PATH=""
DOWNLOAD_ASM=""
PATTERN=""
OUT_PREFIX="repeats"
MIN_LEN=260
MAX_LEN=400
DO_CONSENSUS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --genome-fasta) GENOME_FASTA=$2; shift 2 ;;
    --download-fasta) DOWNLOAD_FASTA=$2; shift 2 ;;
    --rmsk) RMSK_PATH=$2; shift 2 ;;
    --download-rmsk) DOWNLOAD_ASM=$2; shift 2 ;;
    --pattern) PATTERN=$2; shift 2 ;;
    --out-prefix) OUT_PREFIX=$2; shift 2 ;;
    --min-length) MIN_LEN=$2; shift 2 ;;
    --max-length) MAX_LEN=$2; shift 2 ;;
    --consensus) DO_CONSENSUS=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1"; usage; exit 1 ;;
  esac
done

if [[ -z "${PATTERN}" ]]; then
  echo "ERROR: Must provide --pattern"; exit 1
fi
if [[ -z "${RMSK_PATH}" && -z "${DOWNLOAD_ASM}" ]]; then
  echo "ERROR: Must provide either --rmsk or --download-rmsk"; exit 1
fi
if [[ -z "${GENOME_FASTA}" && -z "${DOWNLOAD_FASTA}" ]]; then
  echo "ERROR: Must provide either --genome-fasta or --download-fasta"; exit 1
fi

command -v bedtools >/dev/null || { echo "bedtools required"; exit 1; }

# Download genome FASTA if requested
if [[ -n "${DOWNLOAD_FASTA}" ]]; then
  echo "Downloading genome FASTA from ${DOWNLOAD_FASTA} ..."
  FNAME=$(basename "${DOWNLOAD_FASTA}")
  curl -L "${DOWNLOAD_FASTA}" -o "${FNAME}" || wget -O "${FNAME}" "${DOWNLOAD_FASTA}"
  if [[ "${FNAME}" == *.gz ]]; then
    gunzip -f "${FNAME}"
    GENOME_FASTA="${FNAME%.gz}"
  else
    GENOME_FASTA="${FNAME}"
  fi
fi

if [[ ! -f "${GENOME_FASTA}" ]]; then
  echo "ERROR: Genome FASTA ${GENOME_FASTA} not found or failed to download"
  exit 1
fi

# Download rmsk if requested
WORKDIR=$(mktemp -d)
trap 'rm -rf "${WORKDIR}"' EXIT

RMSK_TXT="${WORKDIR}/rmsk.txt"
if [[ -n "${DOWNLOAD_ASM}" ]]; then
  URL="http://hgdownload.soe.ucsc.edu/goldenPath/${DOWNLOAD_ASM}/database/rmsk.txt.gz"
  echo "Downloading RepeatMasker table from ${URL} ..."
  curl -fsSL "${URL}" -o "${WORKDIR}/rmsk.txt.gz" || wget -qO "${WORKDIR}/rmsk.txt.gz" "${URL}"
  gunzip -c "${WORKDIR}/rmsk.txt.gz" > "${RMSK_TXT}"
else
  if [[ "${RMSK_PATH}" == *.gz ]]; then
    gunzip -c "${RMSK_PATH}" > "${RMSK_TXT}"
  else
    cp "${RMSK_PATH}" "${RMSK_TXT}"
  fi
fi

echo "Filtering RepeatMasker table for pattern '${PATTERN}' ..."
FILTERED="${WORKDIR}/filtered.tsv"
awk -v pat="${PATTERN}" -F'\t' '$12 ~ /^SINE/ && ($11 ~ pat || $13 ~ pat) {print}' "${RMSK_TXT}" > "${FILTERED}"

BED="${OUT_PREFIX}.bed"
awk -F'\t' -v min="${MIN_LEN}" -v max="${MAX_LEN}" 'BEGIN{OFS="\t"} {len=$8-$7; if(len>=min && len<=max) print $6,$7,$8,$11,".",$10}' "${FILTERED}" > "${BED}"

echo "Extracting sequences with bedtools ..."
FASTA="${OUT_PREFIX}.fa"
bedtools getfasta -s -fi "${GENOME_FASTA}" -bed "${BED}" -name -fo "${FASTA}"

echo "Sequences saved to ${FASTA}"

# Build consensus if requested and tools are available
if [[ "${DO_CONSENSUS}" -eq 1 ]]; then
  if command -v mafft >/dev/null && command -v cons >/dev/null; then
    echo "Building consensus (MAFFT + EMBOSS cons) ..."
    ALN="${OUT_PREFIX}.aligned.fa"
    CONS="${OUT_PREFIX}.consensus.fa"
    mafft --quiet --auto "${FASTA}" > "${ALN}"
    # EMBOSS cons may use -out or positional outfile; try -out first
    if cons "${ALN}" -out "${CONS}" >/dev/null 2>&1; then
      :
    else
      cons "${ALN}" "${CONS}"
    fi
    echo "Consensus written to ${CONS}"
  else
    echo "Consensus requested but 'mafft' and/or 'cons' not found. Skipping consensus."
  fi
fi
