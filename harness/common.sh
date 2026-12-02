# Shared by run.sh and submit.sh. Sourced from the repository root.
export PATH=/usr/local/cuda-12.8/bin:$PATH
NVCC_FLAGS=${NVCC_FLAGS:-"-O3 -arch=sm_80 -rdc=true"}
# CUPTI (launch tracing for the occupancy report); only the harness uses it.
HARNESS_LIBS="-lcupti -Xlinker -rpath -Xlinker /usr/local/cuda-12.8/targets/x86_64-linux/lib"

# build <absolute path to solution.cu>: sets BIN and PTXAS_LOG, exits on compile error.
build() {
    local src=$1 name
    name=$(basename "${src%.cu}")
    mkdir -p build
    BIN=build/$name
    PTXAS_LOG=build/$name.ptxas.log
    # shellcheck disable=SC2086
    if ! nvcc $NVCC_FLAGS -Xptxas -v -o "$BIN" harness/harness.cu "$src" $HARNESS_LIBS 2> "$PTXAS_LOG"; then
        grep -v "^ptxas info" "$PTXAS_LOG" >&2
        echo "Compile error" >&2
        exit 1
    fi
    grep -i "warning" "$PTXAS_LOG" >&2 || true
}
