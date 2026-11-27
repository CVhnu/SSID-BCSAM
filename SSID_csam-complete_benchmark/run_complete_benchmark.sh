#!/usr/bin/env bash
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SSID_CODE_ROOT="$(cd "$BUNDLE_DIR/.." && pwd)"
CUDA_DEVICE="${CUDA_DEVICE:-1}"

PYTHON_SCRIPT="$BUNDLE_DIR/evaluate_dehazing_benchmarks.py"
CONFIG="$BUNDLE_DIR/dehaze_benchmark_config.json"
MODEL="$BUNDLE_DIR/model_cab_csam_l1_evalfix.py"
OUTPUT_ROOT="$SSID_CODE_ROOT/examples/output/dehazing_complete_benchmark_no_fid"
LOG_DIR="$OUTPUT_ROOT/logs"
LOG_FILE="$LOG_DIR/evaluation_$(date +%Y%m%d_%H%M%S).log"

mkdir -p "$LOG_DIR"

python -m py_compile "$PYTHON_SCRIPT" "$MODEL"
python -m json.tool "$CONFIG" >/dev/null

cd "$SSID_CODE_ROOT"

CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" python -u "$PYTHON_SCRIPT"   --config "$CONFIG"   --stage all   --resume   2>&1 | tee "$LOG_FILE"
