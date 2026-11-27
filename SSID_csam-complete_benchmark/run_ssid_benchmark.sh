#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG="${SCRIPT_DIR}/ssid_benchmark_config.json"
CUDA_DEVICE="${CUDA_DEVICE:-0}"

cd "${CODE_ROOT}"

CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" python -u \
  "${SCRIPT_DIR}/evaluate_ssid_benchmarks.py" \
  --config "${CONFIG}" \
  --stage all \
  --resume \
  "$@"
