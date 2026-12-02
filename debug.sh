#!/usr/bin/env bash
# Run a solution under compute-sanitizer to find the faulting source line.
# Usage: ./debug.sh solutions/v1.cu [example|functional|perf] [memcheck|racecheck|synccheck|initcheck]
#   memcheck  (default) out-of-bounds and misaligned accesses
#   racecheck shared-memory data races (e.g. a missing __syncthreads)
#   synccheck __syncthreads() reached by only some threads of a block
#   initcheck reads of uninitialized global memory
set -euo pipefail
if [[ $# -lt 1 || ! -f $1 ]]; then
    echo "usage: $(basename "$0") <solution.cu> [example|functional|perf] [memcheck|racecheck|synccheck|initcheck]" >&2
    exit 64
fi
src=$(realpath "$1")
mode=${2:-functional}
tool=${3:-memcheck}
cd "$(dirname "$0")"
source harness/common.sh
name=$(basename "${src%.cu}")
mkdir -p build
# shellcheck disable=SC2086
nvcc $NVCC_FLAGS -lineinfo -o "build/$name.debug" harness/harness.cu "$src" $HARNESS_LIBS
# Guards off: their padding would hide out-of-bounds reads from compute-sanitizer.
HARNESS_GUARDS=0 compute-sanitizer --tool "$tool" --show-backtrace device "build/$name.debug" "$mode"
