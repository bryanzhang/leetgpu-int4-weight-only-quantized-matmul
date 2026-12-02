// Harness self-check only, not a GPU solution: copies the inputs to the host and computes y there
// in FP32. It must pass the example and every functional test:
//   ./submit.sh solutions/sanity_host.cu functional
// It leaves y unwritten for the performance test (4096^3 multiply-adds would take minutes per call
// on one CPU core), so that test fails quickly instead.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <vector>

extern "C" void solve(const __half* x, const uint8_t* w_q, const __half* scales, __half* y, int M, int N, int K,
                      int group_size) {
    if (1.0 * M * N * K > 1e9) return;
    const int groups = K / group_size;
    std::vector<__half> hx(static_cast<size_t>(M) * K), hs(static_cast<size_t>(N) * groups), hy(static_cast<size_t>(M) * N);
    std::vector<uint8_t> hw(static_cast<size_t>(N) * (K / 2));
    cudaMemcpy(hx.data(), x, hx.size() * sizeof(__half), cudaMemcpyDeviceToHost);
    cudaMemcpy(hw.data(), w_q, hw.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(hs.data(), scales, hs.size() * sizeof(__half), cudaMemcpyDeviceToHost);
    std::vector<float> w(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) {
            const uint8_t b = hw[static_cast<size_t>(n) * (K / 2) + k / 2];
            const int nibble = (k & 1) ? (b & 0xF) : (b >> 4);
            w[static_cast<size_t>(n) * K + k] = (nibble - 8) * __half2float(hs[static_cast<size_t>(n) * groups + k / group_size]);
        }
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            float acc = 0;
            for (int k = 0; k < K; ++k) acc += __half2float(hx[static_cast<size_t>(m) * K + k]) * w[static_cast<size_t>(n) * K + k];
            hy[static_cast<size_t>(m) * N + n] = __float2half(acc);
        }
    cudaMemcpy(y, hy.data(), hy.size() * sizeof(__half), cudaMemcpyHostToDevice);
}
