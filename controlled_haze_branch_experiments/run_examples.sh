#!/usr/bin/env bash
set -euo pipefail

# Run from SSID/Code or edit INPUTS and OUTPUT_ROOT below.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INPUTS=("${1:-./examples/input/RRSHID/thin_fog/test/clear}")
OUTPUT_ROOT="${2:-./examples/output/controlled_haze_branch_experiments}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"

unset PYTORCH_CUDA_ALLOC_CONF || true

CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" python -u \
  "$SCRIPT_DIR/controlled_haze_branch_experiments.py" \
  --inputs "${INPUTS[@]}" \
  --output-root "$OUTPUT_ROOT" \
  --device cuda \
  --seed 12001 \
  --haze-level medium \
  --color-strengths 1.0 \
  --fixed-airlight-tint random \
  --fixed-airlight-color-strength 1.0
