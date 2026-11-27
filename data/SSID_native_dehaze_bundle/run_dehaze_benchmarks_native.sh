#!/usr/bin/env bash
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SSID_CODE_ROOT="$(cd "$BUNDLE_DIR/../.." && pwd)"
CUDA_DEVICE="${CUDA_DEVICE:-1}"

cd "$SSID_CODE_ROOT"
mkdir -p examples/output/dehazing_real_benchmarks_native/logs

python -m py_compile   "$BUNDLE_DIR/evaluate_dehazing_benchmarks_native.py"   "$BUNDLE_DIR/model_cab_csam_l1_evalfix.py"

CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" python -u   "$BUNDLE_DIR/evaluate_dehazing_benchmarks_native.py"   --config "$BUNDLE_DIR/dehaze_benchmark_config_native.json"   --stage all   --resume   2>&1 | tee examples/output/dehazing_real_benchmarks_native/logs/evaluation.log
