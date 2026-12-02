#!/usr/bin/env bash
# Like LeetGPU "Run": compile and check the example test only.
# Usage: ./run.sh solutions/v1.cu
set -euo pipefail
if [[ $# -lt 1 || ! -f $1 ]]; then
    echo "usage: $(basename "$0") <solution.cu>   (e.g. solutions/v1.cu)" >&2
    exit 64
fi
src=$(realpath "$1")
cd "$(dirname "$0")"
source harness/common.sh
build "$src"
"$BIN" example
