#!/usr/bin/env bash
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SSID_CODE_ROOT="${SSID_CODE_ROOT:-$(cd "$BUNDLE_DIR/.." && pwd)}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
BENCHMARK_DIR="$SSID_CODE_ROOT/SSID_CAB_ablation_complete_benchmark"
CONFIG="$BUNDLE_DIR/ssid_cab_ablation_gen9521_rrshid_lhid_config.json"
OUTPUT_ROOT="$SSID_CODE_ROOT/examples/output/SSID_CAB_ablation_gen9521_RRSHID_LHID_benchmark_no_fid"
LOG_DIR="$OUTPUT_ROOT/logs"
LOG_FILE="$LOG_DIR/evaluation_$(date +%Y%m%d_%H%M%S).log"

mkdir -p "$LOG_DIR"
unset PYTORCH_CUDA_ALLOC_CONF || true
cd "$SSID_CODE_ROOT"

CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" python -u "$BENCHMARK_DIR/evaluate_ssid_cab_ablation_benchmarks.py"   --config "$CONFIG"   --stage all   --only-checkpoints ssid-cab-ablation-gen9521   --only-datasets RRSHID_thin RRSHID_moderate RRSHID_thick LHID_TestA LHID_TestB   --overwrite   2>&1 | tee "$LOG_FILE"
