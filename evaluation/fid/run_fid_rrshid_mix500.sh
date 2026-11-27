#!/usr/bin/env bash
set -e

BASE=./examples/output/fid_rrshid_mix500_seed2029
LOG=${BASE}/fid_results.log
DEVICE=${1:-cpu}

rm -f "${LOG}"

run_fid () {
    NAME="$1"
    A="$2"
    B="$3"

    echo "================ ${NAME} ================" | tee -a "${LOG}"

    python -m pytorch_fid \
        "${A}" \
        "${B}" \
        --device "${DEVICE}" \
        --batch-size 16 \
        --num-workers 4 2>&1 | tee -a "${LOG}"

    echo "" | tee -a "${LOG}"
}

run_fid \
    "Ours RRSHID-style vs Real RRSHID" \
    "${BASE}/ours_rrshid_mix500" \
    "${BASE}/real_rrshid_mix500"

run_fid \
    "LHID hazy vs Real RRSHID" \
    "${BASE}/lhid_hazy_500" \
    "${BASE}/real_rrshid_mix500"

run_fid \
    "DHID hazy vs Real RRSHID" \
    "${BASE}/dhid_hazy_500" \
    "${BASE}/real_rrshid_mix500"

echo "FID results saved to: ${LOG}"
