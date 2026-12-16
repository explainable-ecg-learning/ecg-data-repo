#!/usr/bin/env bash
# Download Harvard-Emory ECG Database (HEEDB) v5.0 from BDSP AWS S3.
#
# HEEDB v5.0 is a credentialed-access dataset hosted on the Brain Data Science
# Platform (BDSP):
#   Portal : https://bdsp.io/content/heedb/5.0/
#   DOI    : https://doi.org/10.60508/rv6h-7d10
#
# Usage:
#   # After obtaining BDSP access + AWS S3 endpoint/URI from your BDSP dashboard:
#   BDSP_S3_URI="s3://<assigned-bdsp-bucket>/ECG" ./datasets/heedb/download.sh
#
#   # Optional filters:
#   ./datasets/heedb/download.sh --s3-uri s3://<bucket>/ECG --site I0006 --metadata-only
#   ./datasets/heedb/download.sh --s3-uri s3://<bucket>/ECG --site I0006 --year 2018

set -euo pipefail

DEST_DIR="$(cd "$(dirname "$0")" && pwd)/data"
S3_URI="${BDSP_S3_URI:-}"
SITE="all"
METADATA_ONLY=false
YEAR=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --s3-uri)
            S3_URI="$2"
            shift 2
            ;;
        --site)
            SITE="$2"
            shift 2
            ;;
        --year)
            YEAR="$2"
            shift 2
            ;;
        --metadata-only)
            METADATA_ONLY=true
            shift
            ;;
        -h|--help)
            sed -n '2,18p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [ -d "${DEST_DIR}/ECG/I0001/metadata" ] || [ -d "${DEST_DIR}/ECG/I0006/metadata" ] || \
   [ -d "${DEST_DIR}/I0001/metadata" ] || [ -d "${DEST_DIR}/I0006/metadata" ]; then
    echo "HEEDB data already present at ${DEST_DIR}, skipping download."
    exit 0
fi

if [ -z "${S3_URI}" ]; then
    echo "=================================================================="
    echo "  HEEDB v5.0 (Harvard-Emory ECG Database) — Credentialed Access"
    echo "=================================================================="
    echo "  Portal : https://bdsp.io/content/heedb/5.0/"
    echo "  DOI    : https://doi.org/10.60508/rv6h-7d10"
    echo "  Scale  : 11,607,261 header refs across MGH (I0001) & EUH (I0006)"
    echo ""
    echo "  To download via AWS CLI after completing CITI training + BDSP DUA:"
    echo "    1. Copy your credentialed S3 URI/Access Point from bdsp.io"
    echo "    2. Run:"
    echo "       BDSP_S3_URI=\"s3://<assigned-bdsp-bucket>/ECG\" ./datasets/heedb/download.sh"
    echo ""
    echo "  Skipping HEEDB download cleanly (no BDSP_S3_URI configured)."
    exit 0
fi

if ! command -v aws >/dev/null 2>&1; then
    echo "Error: 'aws' CLI is not installed. Install awscli to sync HEEDB from BDSP S3." >&2
    exit 1
fi

mkdir -p "${DEST_DIR}/ECG"
S3_BASE="${S3_URI%/}"

sync_site() {
    local site="$1"
    local target="${DEST_DIR}/ECG/${site}"
    mkdir -p "${target}"

    echo "Syncing HEEDB site ${site} metadata, 12SL_diagnoses & ICD_codes ..."
    for sub in "12SL_diagnoses" "ICD_codes" "metadata"; do
        aws s3 sync "${S3_BASE}/${site}/${sub}/" "${target}/${sub}/"
    done

    if [ "${METADATA_ONLY}" = false ]; then
        if [ -n "${YEAR}" ]; then
            echo "Syncing ${site} WFDB waveforms for year ${YEAR} ..."
            if [ "${site}" = "I0006" ]; then
                aws s3 sync "${S3_BASE}/${site}/WFDB/${YEAR}/" "${target}/WFDB/${YEAR}/"
            else
                aws s3 sync "${S3_BASE}/${site}/WFDB/" "${target}/WFDB/" \
                    --exclude "*" --include "*/${YEAR}/*"
            fi
        else
            echo "Syncing full ${site} WFDB waveforms (multi-TB; consider --year YYYY) ..."
            aws s3 sync "${S3_BASE}/${site}/WFDB/" "${target}/WFDB/"
        fi
    fi
}

if [ "${SITE}" = "all" ]; then
    sync_site "I0001"
    sync_site "I0006"
elif [ "${SITE}" = "I0001" ] || [ "${SITE}" = "I0006" ]; then
    sync_site "${SITE}"
else
    echo "Invalid --site '${SITE}' (expected I0001, I0006, or all)" >&2
    exit 1
fi

echo "HEEDB v5.0 sync complete -> ${DEST_DIR}"
