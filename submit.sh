#!/usr/bin/env bash
# Like LeetGPU "Submit": all functional tests, then the performance test, then resource usage.
# Usage: ./submit.sh solutions/v1.cu [submit|functional|perf]
#   submit (default) everything; functional or perf runs only that part
# The output is also saved to results/<name>-<timestamp>.txt.
set -uo pipefail
if [[ $# -lt 1 || ! -f $1 ]]; then
    echo "usage: $(basename "$0") <solution.cu> [submit|functional|perf]   (e.g. solutions/v1.cu)" >&2
    exit 64
fi
src=$(realpath "$1")
mode=${2:-submit}
case $mode in submit | functional | perf) ;; *) echo "unknown mode: $mode" >&2; exit 64 ;; esac
cd "$(dirname "$0")"
source harness/common.sh
build "$src"

name=$(basename "${src%.cu}")
mkdir -p results
out=results/$name-$(date +%Y%m%d-%H%M%S).txt
{
    echo "== $name  ($(nvcc --version | grep -o 'release [0-9.]*'), flags: $NVCC_FLAGS, mode: $mode)"
    "$BIN" "$mode"
    status=$?
    echo
    echo "Resource usage (ptxas -v):"
    python3 harness/resource_usage.py "$PTXAS_LOG"
    echo
    if [[ $status -eq 0 ]]; then echo "Result: Success"; else echo "Result: Failed"; fi
    echo "Note: LeetGPU runs on an A100 80GB. This test is compute-bound, so SM count and clock under load matter,"
    echo "      not memory bandwidth: every A100 / A800 has 108 SMs at up to 1410 MHz, but a PCIe card (250-300 W)"
    echo "      may hold lower clocks than an SXM card (400 W) under sustained tensor-core load."
    exit $status
} 2>&1 | tee "$out"
exit "${PIPESTATUS[0]}"
