#!/usr/bin/env bash
# Download all ECG datasets.

set -euo pipefail

SCRIPT_DIR="$(dirname "$0")"

echo "=== Downloading all ECG datasets ==="
echo ""

bash "${SCRIPT_DIR}/datasets/ptbxl/download.sh"
echo ""

bash "${SCRIPT_DIR}/datasets/mimic_iv_ecg/download.sh"
echo ""

bash "${SCRIPT_DIR}/datasets/chapman_shaoxing/download.sh"
echo ""

bash "${SCRIPT_DIR}/datasets/georgia_ecg/download.sh"
echo ""

bash "${SCRIPT_DIR}/datasets/code15/download.sh"
echo ""

bash "${SCRIPT_DIR}/datasets/heedb/download.sh"
echo ""

echo "=== All downloads complete ==="
