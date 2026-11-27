#!/usr/bin/env bash
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "$BUNDLE_DIR/.." && pwd)"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
RUN_CHECK="${RUN_CHECK:-1}"

EVALUATOR="$BUNDLE_DIR/evaluate_csam_benchmarks.py"
CONFIG="$BUNDLE_DIR/ssid_cab_csam_22weights_rrshid_lhid_config.json"
CHECKER="$BUNDLE_DIR/check_csam_checkpoints.py"
OUTPUT_ROOT="$CODE_ROOT/examples/output/SSID_CAB_CSAM_h24_g005_22weights_RRSHID_LHID_no_fid"
LOG_DIR="$OUTPUT_ROOT/logs"

CHECKPOINTS=(
  gen_00002471 gen_00002560 gen_00002718 gen_00002965
  gen_00003200 gen_00003212 gen_00003459 gen_00003706
  gen_00003840 gen_00003953 gen_00004200 gen_00004447
  gen_00004480 gen_00004694 gen_00004941 gen_00005120
  gen_00005188 gen_00005435 gen_00005682 gen_00005760
  gen_00005929 gen_00006176
)

DATASETS=(
  RRSHID_thin RRSHID_moderate RRSHID_thick
  LHID_TestA LHID_TestB
)

mkdir -p "$LOG_DIR"
unset PYTORCH_CUDA_ALLOC_CONF || true
python -m py_compile "$EVALUATOR" "$BUNDLE_DIR/model_cab_csam_l1_evalfix.py" "$CHECKER"
python -m json.tool "$CONFIG" >/dev/null

cd "$CODE_ROOT"

if [[ "$RUN_CHECK" == "1" ]]; then
  echo "[1/2] Strictly checking all SSID+CSAM checkpoints..."
  python -u "$CHECKER" --benchmark-config "$CONFIG" \
    2>&1 | tee "$LOG_DIR/check_all_checkpoints.log"
fi

echo "[2/2] Running 22 checkpoints on RRSHID and LHID..."
for label in "${CHECKPOINTS[@]}"; do
  echo
  echo "================================================================================"
  echo "Checkpoint: $label"
  echo "================================================================================"
  CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" python -u "$EVALUATOR" \
    --config "$CONFIG" \
    --stage all \
    --only-checkpoints "$label" \
    --only-datasets "${DATASETS[@]}" \
    --resume \
    2>&1 | tee "$LOG_DIR/${label}.log"
done

echo
printf 'Completed. Summary: %s\n' "$OUTPUT_ROOT/metrics/summary_metrics.csv"
