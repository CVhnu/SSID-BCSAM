#!/usr/bin/env bash
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SSID_CODE_ROOT="$(cd "$BUNDLE_DIR/.." && pwd)"
CUDA_DEVICE="${CUDA_DEVICE:-0}"

PYTHON_SCRIPT="$BUNDLE_DIR/evaluate_ssid_cab_ablation_benchmarks.py"
CONFIG="$BUNDLE_DIR/ssid_cab_ablation_benchmark_config.json"
ADAPTER="$BUNDLE_DIR/ssid_cab_ablation_adapter.py"
CHECK_SCRIPT="$BUNDLE_DIR/check_ssid_cab_ablation_setup.py"
OUTPUT_ROOT="$SSID_CODE_ROOT/examples/output/SSID_CAB_ablation_gen2381_complete_benchmark_no_fid"
LOG_DIR="$OUTPUT_ROOT/logs"
LOG_FILE="$LOG_DIR/evaluation_$(date +%Y%m%d_%H%M%S).log"
CHECKPOINT="$SSID_CODE_ROOT/examples/output/training_runs/checkpoints/SSID_original_CAB_ablation/checkpoints/gen_00002381.pt"
MODEL_CONFIG="$SSID_CODE_ROOT/configs/latest.yaml"

mkdir -p "$LOG_DIR"
python -m py_compile "$PYTHON_SCRIPT" "$ADAPTER" "$CHECK_SCRIPT"
python -m json.tool "$CONFIG" >/dev/null

cd "$SSID_CODE_ROOT"

CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" \
python -u "$CHECK_SCRIPT" \
  --checkpoint "$CHECKPOINT" \
  --config "$MODEL_CONFIG" \
  --device cuda \
  --smoke-test

CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" \
python -u "$PYTHON_SCRIPT" \
  --config "$CONFIG" \
  --stage all \
  --resume \
  2>&1 | tee "$LOG_FILE"
