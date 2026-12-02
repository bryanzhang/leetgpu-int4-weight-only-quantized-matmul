// Local stand-in for the LeetGPU "INT4 Weight-Only Quantized MatMul" judge (challenges/medium/81_int4_matmul).
//
// Mirrors challenge.py:
//   signature   extern "C" void solve(const __half* x, const uint8_t* w_q, const __half* scales, __half* y,
//                                     int M, int N, int K, int group_size)
//               x is M x K fp16, w_q is N x K/2 bytes, scales is N x K/group_size fp16, y is M x N fp16,
//               all row-major.
//   packing     w_q[n][i] holds w[n][2i] in the high nibble and w[n][2i+1] in the low nibble, each stored as
//               w + 8, so w = nibble - 8 is in [-8, 7].
//   reference   W[n][k] = (nibble - 8) * scales[n][k / group_size] in FP32; y = half(float(x) @ W^T).
//   tolerance   every element: |got - ref| <= atol + rtol * |ref|, atol = rtol = 0.01 (torch.allclose).
//   output      allocated with torch.empty in every test: never assume it starts at 0.
//               Here it is filled with NaN before every call, so an element that is never written fails.
//   tests       the example, the 10 functional tests and the performance test (M = N = K = 4096,
//               group_size = 128). Random values come from std::mt19937_64, not torch, so they differ from
//               LeetGPU's exact numbers but follow the same distributions and sizes.
//
// Reference values: the example and the functional tests are computed on the CPU in double precision.
// The performance test (6.9e10 multiply-adds) uses the simple FP32 GPU kernels below, spot-checked
// against the CPU.
//
// Out-of-bounds guards (turned off by ./debug.sh so compute-sanitizer sees the real bounds):
//   - x and scales are each followed by 1 MB of fp16 NaN, so using a value read past their end puts NaN
//     into y. w_q is followed by 1 MB of 0xFF bytes (weights 7, 7), so reading past it gives wrong values.
//   - y is followed by 255 sentinel halves, checked after every call, so writing past its end is reported.
//
// Usage: harness example | functional | perf | submit

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cupti.h>
#include <cxxabi.h>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const __half* x, const uint8_t* w_q, const __half* scales, __half* y, int M, int N, int K,
                      int group_size);

// Reference kernels for the performance test. resource_usage.py leaves harness_* kernels out of its table.
__global__ void harness_dequantize(const uint8_t* w_q, const __half* scales, float* w, int N, int K, int group_size) {
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i >= static_cast<size_t>(N) * K) return;
    const int n = static_cast<int>(i / K), k = static_cast<int>(i % K);
    const uint8_t b = w_q[static_cast<size_t>(n) * (K / 2) + k / 2];
    const int nibble = (k & 1) ? (b & 0xF) : (b >> 4);
    w[i] = static_cast<float>(nibble - 8) * __half2float(scales[static_cast<size_t>(n) * (K / group_size) + k / group_size]);
}

// y[m][n] = sum over k of x[m][k] * w[n][k], in FP32 with 16 x 16 shared-memory tiles.
__global__ void harness_matmul(const __half* x, const float* w, float* y, int M, int N, int K) {
    __shared__ float xs[16][17], ws[16][17];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int m = blockIdx.y * 16 + ty, n = blockIdx.x * 16 + tx;
    const int wn = blockIdx.x * 16 + ty;  // the row of w this thread loads
    float acc = 0;
    for (int k0 = 0; k0 < K; k0 += 16) {
        const int k = k0 + tx;
        xs[ty][tx] = m < M && k < K ? __half2float(x[static_cast<size_t>(m) * K + k]) : 0.0f;
        ws[ty][tx] = wn < N && k < K ? w[static_cast<size_t>(wn) * K + k] : 0.0f;
        __syncthreads();
        for (int kk = 0; kk < 16; ++kk) acc += xs[ty][kk] * ws[tx][kk];
        __syncthreads();
    }
    if (m < M && n < N) y[static_cast<size_t>(m) * N + n] = acc;
}

namespace {

constexpr double kAtol = 0.01;
constexpr double kRtol = 0.01;
constexpr int kPerfM = 4096, kPerfN = 4096, kPerfK = 4096, kPerfGroup = 128;
constexpr int kWarmup = 5;
constexpr int kRuns = 20;
constexpr size_t kInputGuardBytes = 1 << 20;  // after x, w_q and scales
constexpr size_t kOutputGuard = 255;          // sentinel halves after y
constexpr uint16_t kHalfNaN = 0x7e00;
constexpr uint16_t kSentinel = 0x7ead;  // an fp16 quiet NaN with a recognizable payload
constexpr double kCpuReferenceLimit = 1e9;  // multiply-adds; larger tests use the GPU reference

bool g_guards = true;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

float h2f(__half h) { return __half2float(h); }
__half f2h(float f) { return __float2half_rn(f); }
__half from_bits(uint16_t b) {
    __half_raw r;
    r.x = b;
    return __half(r);
}

struct Test {
    std::string name;
    int M = 0, N = 0, K = 0, group_size = 0;
    std::vector<__half> x;       // M x K
    std::vector<uint8_t> w_q;    // N x K/2
    std::vector<__half> scales;  // N x K/group_size
};

// Like _make_test_case: x ~ N(0, 1), w_q bytes uniform in [0, 255], scales = rand(fp16) * 0.1 + 0.01.
Test make_test(int M, int N, int K, int group_size, uint64_t seed, bool zero_x = false) {
    Test t;
    t.name = (zero_x ? "zero_x " : "") + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K) +
             " g" + std::to_string(group_size);
    t.M = M, t.N = N, t.K = K, t.group_size = group_size;
    std::mt19937_64 gen(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    t.x.resize(static_cast<size_t>(M) * K);
    for (auto& v : t.x) v = f2h(zero_x ? 0.0f : normal(gen));
    t.w_q.resize(static_cast<size_t>(N) * (K / 2));
    for (auto& b : t.w_q) b = static_cast<uint8_t>(byte(gen));
    t.scales.resize(static_cast<size_t>(N) * (K / group_size));
    for (auto& s : t.scales) s = f2h(h2f(f2h(h2f(f2h(unit(gen))) * 0.1f)) + 0.01f);  // each step rounded to fp16
    return t;
}

Test example_test() {
    Test t;
    t.name = "example";
    t.M = 2, t.N = 4, t.K = 4, t.group_size = 2;
    for (float v : {1, 0, 1, 0, 0, 1, 0, 1}) t.x.push_back(f2h(v));
    t.w_q = {153, 153, 170, 170, 119, 119, 136, 136};  // weights 1, 2, -1, 0 per row
    t.scales.assign(8, f2h(0.5f));
    return t;
}

std::vector<Test> functional_tests() {
    struct Case {
        int M, N, K, group_size;
        bool zero_x;
    };
    const Case cases[] = {
        {1, 2, 4, 2, true},     {2, 4, 4, 2, false},     {3, 5, 8, 4, false},       {16, 16, 32, 16, false},
        {32, 64, 64, 32, false}, {64, 128, 128, 64, false}, {30, 50, 64, 32, false},  {100, 200, 128, 64, false},
        {255, 100, 128, 64, false}, {128, 256, 512, 128, false},
    };
    std::vector<Test> t;
    uint64_t seed = 1;
    for (const Case& c : cases) t.push_back(make_test(c.M, c.N, c.K, c.group_size, seed++, c.zero_x));
    return t;
}

int weight(const Test& t, int n, int k) {
    const uint8_t b = t.w_q[static_cast<size_t>(n) * (t.K / 2) + k / 2];
    return ((k & 1) ? (b & 0xF) : (b >> 4)) - 8;
}

float dequantized(const Test& t, int n, int k) {
    return static_cast<float>(weight(t, n, k)) * h2f(t.scales[static_cast<size_t>(n) * (t.K / t.group_size) + k / t.group_size]);
}

// y[m][n] in double precision, before rounding to fp16.
double reference_element(const Test& t, int m, int n) {
    double acc = 0;
    for (int k = 0; k < t.K; ++k) acc += static_cast<double>(h2f(t.x[static_cast<size_t>(m) * t.K + k])) * dequantized(t, n, k);
    return acc;
}

std::vector<__half> reference_cpu(const Test& t) {
    std::vector<float> w(static_cast<size_t>(t.N) * t.K);
    for (int n = 0; n < t.N; ++n)
        for (int k = 0; k < t.K; ++k) w[static_cast<size_t>(n) * t.K + k] = dequantized(t, n, k);
    std::vector<float> xf(t.x.size());
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = h2f(t.x[i]);
    std::vector<__half> y(static_cast<size_t>(t.M) * t.N);
    for (int m = 0; m < t.M; ++m)
        for (int n = 0; n < t.N; ++n) {
            const float* xr = &xf[static_cast<size_t>(m) * t.K];
            const float* wr = &w[static_cast<size_t>(n) * t.K];
            double acc = 0;
            for (int k = 0; k < t.K; ++k) acc += static_cast<double>(xr[k]) * wr[k];
            y[static_cast<size_t>(m) * t.N + n] = f2h(static_cast<float>(acc));
        }
    return y;
}

// Copies v to the GPU, followed (when the guards are on) by kInputGuardBytes of `fill`.
template <typename T>
T* upload(const std::vector<T>& v, T fill, const char* what) {
    const size_t guard = g_guards ? kInputGuardBytes / sizeof(T) : 0;
    T* d = nullptr;
    check(cudaMalloc(&d, (v.size() + guard) * sizeof(T)), what);
    check(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), what);
    if (guard) {
        std::vector<T> g(guard, fill);
        check(cudaMemcpy(d + v.size(), g.data(), guard * sizeof(T), cudaMemcpyHostToDevice), what);
    }
    return d;
}

struct DeviceBuffers {
    __half* x = nullptr;
    uint8_t* w_q = nullptr;
    __half* scales = nullptr;
    __half* y = nullptr;
    int M = 0, N = 0, K = 0, group_size = 0;
    size_t ny = 0;
    explicit DeviceBuffers(const Test& t) : M(t.M), N(t.N), K(t.K), group_size(t.group_size) {
        ny = static_cast<size_t>(M) * N;
        x = upload(t.x, from_bits(kHalfNaN), "upload x");
        w_q = upload(t.w_q, static_cast<uint8_t>(0xff), "upload w_q");
        scales = upload(t.scales, from_bits(kHalfNaN), "upload scales");
        const size_t out_guard = g_guards ? kOutputGuard : 0;
        check(cudaMalloc(&y, (ny + out_guard) * sizeof(__half)), "cudaMalloc(y)");
        if (out_guard) {
            std::vector<uint16_t> s(out_guard, kSentinel);
            check(cudaMemcpy(y + ny, s.data(), out_guard * sizeof(__half), cudaMemcpyHostToDevice), "y guard");
        }
    }
    ~DeviceBuffers() {
        cudaFree(x);
        cudaFree(w_q);
        cudaFree(scales);
        cudaFree(y);
    }
    void poison_output() { check(cudaMemset(y, 0xff, ny * sizeof(__half)), "poison y"); }  // 0xffff is a NaN
    std::vector<__half> read_output() {
        std::vector<__half> v(ny);
        check(cudaMemcpy(v.data(), y, ny * sizeof(__half), cudaMemcpyDeviceToHost), "read y");
        return v;
    }
    // Number of sentinel halves after y that solve() overwrote.
    int output_guard_overwritten() {
        if (!g_guards) return 0;
        std::vector<uint16_t> s(kOutputGuard);
        check(cudaMemcpy(s.data(), y + ny, kOutputGuard * sizeof(__half), cudaMemcpyDeviceToHost), "y guard");
        return static_cast<int>(std::count_if(s.begin(), s.end(), [](uint16_t v) { return v != kSentinel; }));
    }
    void launch() { solve(x, w_q, scales, y, M, N, K, group_size); }
};

// The performance test's reference: dequantize W to FP32, multiply in FP32, then spot-check against the CPU.
std::vector<__half> reference_gpu(const Test& t, const DeviceBuffers& b) {
    float* w = nullptr;
    float* y = nullptr;
    const size_t nw = static_cast<size_t>(t.N) * t.K, ny = static_cast<size_t>(t.M) * t.N;
    check(cudaMalloc(&w, nw * sizeof(float)), "cudaMalloc(reference w)");
    check(cudaMalloc(&y, ny * sizeof(float)), "cudaMalloc(reference y)");
    harness_dequantize<<<static_cast<unsigned>((nw + 255) / 256), 256>>>(b.w_q, b.scales, w, t.N, t.K, t.group_size);
    harness_matmul<<<dim3((t.N + 15) / 16, (t.M + 15) / 16), dim3(16, 16)>>>(b.x, w, y, t.M, t.N, t.K);
    check(cudaGetLastError(), "reference kernels");
    std::vector<float> yf(ny);
    check(cudaMemcpy(yf.data(), y, ny * sizeof(float), cudaMemcpyDeviceToHost), "read reference");
    cudaFree(w);
    cudaFree(y);

    std::mt19937_64 gen(12345);
    for (int i = 0; i < 1024; ++i) {
        const int m = static_cast<int>(gen() % t.M), n = static_cast<int>(gen() % t.N);
        const double expect = reference_element(t, m, n), got = yf[static_cast<size_t>(m) * t.N + n];
        if (!(std::fabs(got - expect) <= 1e-3 + 1e-4 * std::fabs(expect))) {
            std::fprintf(stderr, "Harness bug: GPU reference y[%d][%d] = %.7g, CPU says %.7g\n", m, n, got, expect);
            std::exit(2);
        }
    }
    std::vector<__half> r(ny);
    for (size_t i = 0; i < ny; ++i) r[i] = f2h(yf[i]);
    return r;
}

std::vector<__half> reference(const Test& t, const DeviceBuffers& b) {
    const double mac = 1.0 * t.M * t.N * t.K;
    return mac <= kCpuReferenceLimit ? reference_cpu(t) : reference_gpu(t, b);
}

// torch.allclose, element by element. Reports the element closest to (or furthest past) its tolerance.
struct Check {
    size_t mismatches = 0;
    size_t worst = 0;
    double worst_diff = 0, worst_allowed = 0, worst_ratio = -1;
};

Check compare(const std::vector<__half>& got, const std::vector<__half>& ref) {
    Check c;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = h2f(ref[i]), g = h2f(got[i]);
        const double allowed = kAtol + kRtol * std::fabs(r);
        const double diff = std::isfinite(g) ? std::fabs(g - r) : INFINITY;
        if (!(diff <= allowed)) ++c.mismatches;
        if (diff / allowed > c.worst_ratio) {
            c.worst_ratio = diff / allowed;
            c.worst = i, c.worst_diff = diff, c.worst_allowed = allowed;
        }
    }
    return c;
}

// Calls solve() and surfaces launch and execution errors, which LeetGPU also reports.
bool call_solve(DeviceBuffers& b) {
    b.launch();
    cudaError_t launch = cudaGetLastError();
    cudaError_t exec = cudaDeviceSynchronize();
    if (launch != cudaSuccess || exec != cudaSuccess) {
        cudaError_t e = launch != cudaSuccess ? launch : exec;
        std::printf("  CUDA error: %s\n", cudaGetErrorString(e));
        // Errors such as illegal memory access poison the whole CUDA context: every later
        // CUDA call in this process fails, so the remaining tests cannot run.
        if (cudaPeekAtLastError() != cudaSuccess || e == cudaErrorIllegalAddress || e == cudaErrorLaunchFailure) {
            std::printf("  The CUDA context is now unusable; remaining tests skipped.\n"
                        "  Tip: find the faulting line with ./debug.sh <solution.cu> <test mode>\n");
            std::exit(1);
        }
        return false;
    }
    if (int over = b.output_guard_overwritten()) {
        std::printf("  solve() wrote past the end of y: %d of the %zu halves after it changed.\n"
                    "  Tip: ./debug.sh <solution.cu> <test mode> shows the faulting line.\n",
                    over, kOutputGuard);
        return false;
    }
    return true;
}

void print_halves(const char* label, const std::vector<__half>& v, int rows, int cols) {
    std::printf("  %s (%dx%d):\n", label, rows, cols);
    for (int i = 0; i < rows; ++i) {
        std::printf("    [");
        for (int j = 0; j < cols; ++j) std::printf(j ? ", %g" : "%g", h2f(v[static_cast<size_t>(i) * cols + j]));
        std::printf("]\n");
    }
}

void print_weights(const Test& t) {
    std::printf("  w_q as INT4 weights (%dx%d):\n", t.N, t.K);
    for (int n = 0; n < t.N; ++n) {
        std::printf("    [");
        for (int k = 0; k < t.K; ++k) std::printf(k ? ", %d" : "%d", weight(t, n, k));
        std::printf("]\n");
    }
}

// Prints one PASS/FAIL line. Returns whether the output matches.
bool report(const Test& t, const std::vector<__half>& got, const std::vector<__half>& ref) {
    const Check c = compare(got, ref);
    const bool ok = c.mismatches == 0;
    const int m = static_cast<int>(c.worst / t.N), n = static_cast<int>(c.worst % t.N);
    std::printf("%s  %-26s worst y[%d][%d]: got=%.5g expected=%.5g |diff|=%.3g allowed=%.3g", ok ? "PASS" : "FAIL",
                t.name.c_str(), m, n, h2f(got[c.worst]), h2f(ref[c.worst]), c.worst_diff, c.worst_allowed);
    if (!ok) std::printf("  mismatches=%zu/%zu", c.mismatches, ref.size());
    std::printf("\n");
    static bool hint_shown = false;
    if (!ok && !hint_shown && std::any_of(got.begin(), got.end(), [](__half v) { return std::isnan(h2f(v)); })) {
        hint_shown = true;
        std::printf("  NaN in y: some elements were never written%s.\n",
                    g_guards ? ", or the kernel used values read past the end of x or scales (NaN guards; "
                               "./debug.sh <solution.cu> functional finds the line)"
                             : "");
    }
    return ok;
}

bool run_test(const Test& t, bool verbose) {
    DeviceBuffers b(t);
    const std::vector<__half> ref = reference(t, b);
    b.poison_output();
    if (!call_solve(b)) {
        std::printf("FAIL  %s\n", t.name.c_str());
        return false;
    }
    const std::vector<__half> got = b.read_output();
    const bool ok = report(t, got, ref);
    if (verbose) {
        print_halves("x       ", t.x, t.M, t.K);
        print_weights(t);
        print_halves("scales  ", t.scales, t.N, t.K / t.group_size);
        print_halves("y       ", got, t.M, t.N);
        print_halves("expected", ref, t.M, t.N);
    }
    return ok;
}

struct GpuInfo {
    cudaDeviceProp prop{};
    double peak_gbs = 0;
    double clock_mhz = 0;
    double tensor_tflops = 0;  // FP16 inputs, FP32 accumulate, dense; 0 if not known for this GPU
    double fp32_tflops = 0;    // FP32 FMA on the CUDA cores
};

GpuInfo gpu_info() {
    GpuInfo g;
    check(cudaGetDeviceProperties(&g.prop, 0), "cudaGetDeviceProperties");
    int mem_clock_khz = 0, clock_khz = 0;
    cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0);
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0);
    g.peak_gbs = 2.0 * mem_clock_khz * 1e3 * (g.prop.memoryBusWidth / 8) / 1e9;
    g.clock_mhz = clock_khz / 1e3;
    const int cc = g.prop.major * 10 + g.prop.minor;
    const int tensor_flops_per_clock = cc == 80 ? 2048 : cc == 90 ? 4096 : 0;  // per SM
    const int fp32_flops_per_clock = cc <= 80 ? 128 : 256;                     // per SM: 2 x FP32 lanes
    const double sm_ghz = g.prop.multiProcessorCount * g.clock_mhz / 1e3;
    g.tensor_tflops = tensor_flops_per_clock * sm_ghz / 1e3;
    g.fp32_tflops = fp32_flops_per_clock * sm_ghz / 1e3;
    return g;
}

struct Stats {
    double median, min, max, mean;
};

Stats stats(std::vector<float> ms) {
    std::sort(ms.begin(), ms.end());
    double sum = 0;
    for (float x : ms) sum += x;
    size_t n = ms.size();
    double med = n % 2 ? ms[n / 2] : 0.5 * (ms[n / 2 - 1] + ms[n / 2]);
    return {med, ms.front(), ms.back(), sum / n};
}

// Times solve() with CUDA events on the default stream, like a judge wrapping the call.
// cold = flush L2 before every timed call by writing a buffer larger than L2.
Stats time_solve(DeviceBuffers& b, bool cold, size_t l2_bytes) {
    void* flush = nullptr;
    size_t flush_bytes = std::max<size_t>(l2_bytes * 2, 64 << 20);
    if (cold) check(cudaMalloc(&flush, flush_bytes), "cudaMalloc(flush)");
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");
    for (int i = 0; i < kWarmup; ++i) {
        b.poison_output();
        call_solve(b);
    }
    std::vector<float> ms;
    for (int i = 0; i < kRuns; ++i) {
        b.poison_output();
        if (cold) check(cudaMemsetAsync(flush, i & 0xff, flush_bytes), "flush L2");
        check(cudaEventRecord(start), "record");
        b.launch();
        check(cudaEventRecord(stop), "record");
        check(cudaEventSynchronize(stop), "sync");
        check(cudaGetLastError(), "solve");
        float t;
        check(cudaEventElapsedTime(&t, start, stop), "elapsed");
        ms.push_back(t);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (flush) cudaFree(flush);
    return stats(ms);
}

// ---------------------------------------------------------------------------------------------
// Occupancy report. Achieved occupancy (Nsight Compute) needs GPU performance counters, which
// rented containers usually do not allow. Launch tracing through CUPTI (what nsys uses) does
// work, so for every kernel that solve() launches this records the launch configuration and the
// GPU time, then asks the CUDA occupancy API for the theoretical occupancy.

struct Launch {
    const void* func = nullptr;
    std::string name;
    dim3 grid, block;
    size_t dyn_smem = 0;
    uint32_t correlation = 0;
};

std::vector<Launch> g_launches;
std::map<uint32_t, uint64_t> g_kernel_ns;  // CUPTI correlation id -> kernel GPU time

void CUPTIAPI on_runtime_api(void*, CUpti_CallbackDomain, CUpti_CallbackId cbid, const void* data) {
    const auto* cb = static_cast<const CUpti_CallbackData*>(data);
    if (cb->callbackSite != CUPTI_API_ENTER) return;
    Launch l;
    l.correlation = cb->correlationId;
    switch (cbid) {
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000:
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000: {
            const auto* a = static_cast<const cudaLaunchKernel_v7000_params*>(cb->functionParams);
            l.func = a->func, l.grid = a->gridDim, l.block = a->blockDim, l.dyn_smem = a->sharedMem;
            break;
        }
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000:
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000: {
            const auto* a = static_cast<const cudaLaunchCooperativeKernel_v9000_params*>(cb->functionParams);
            l.func = a->func, l.grid = a->gridDim, l.block = a->blockDim, l.dyn_smem = a->sharedMem;
            break;
        }
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060:
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060: {
            const auto* a = static_cast<const cudaLaunchKernelExC_v11060_params*>(cb->functionParams);
            l.func = a->func, l.grid = a->config->gridDim, l.block = a->config->blockDim;
            l.dyn_smem = a->config->dynamicSmemBytes;
            break;
        }
        default:
            return;
    }
    l.name = cb->symbolName ? cb->symbolName : "?";  // only valid for launch callbacks
    g_launches.push_back(l);
}

void CUPTIAPI buffer_requested(uint8_t** buffer, size_t* size, size_t* max_records) {
    *size = 4 << 20;
    *buffer = static_cast<uint8_t*>(std::aligned_alloc(8, *size));
    *max_records = 0;
}

void CUPTIAPI buffer_completed(CUcontext, uint32_t, uint8_t* buffer, size_t, size_t valid) {
    CUpti_Activity* record = nullptr;
    while (cuptiActivityGetNextRecord(buffer, valid, &record) == CUPTI_SUCCESS) {
        if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || record->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
            const auto* k = reinterpret_cast<const CUpti_ActivityKernel9*>(record);
            g_kernel_ns[k->correlationId] = k->end - k->start;
        }
    }
    std::free(buffer);
}

std::string kernel_name(const std::string& mangled) {
    int status = 0;
    std::unique_ptr<char, void (*)(void*)> d(abi::__cxa_demangle(mangled.c_str(), nullptr, nullptr, &status), std::free);
    std::string n = status == 0 && d ? d.get() : mangled;
    if (n.rfind("void ", 0) == 0) n = n.substr(5);  // template kernels demangle with the return type
    size_t paren = n.find('(');
    return paren == std::string::npos ? n : n.substr(0, paren);
}

std::string dims(dim3 d) {
    if (d.y == 1 && d.z == 1) return std::to_string(d.x);
    if (d.z == 1) return std::to_string(d.x) + "x" + std::to_string(d.y);
    return std::to_string(d.x) + "x" + std::to_string(d.y) + "x" + std::to_string(d.z);
}

void run_occupancy(DeviceBuffers& b, const GpuInfo& g, double solve_ms) {
    constexpr int kCalls = 5;
    g_launches.clear();
    g_kernel_ns.clear();
    CUpti_SubscriberHandle sub;
    CUptiResult r = cuptiSubscribe(&sub, on_runtime_api, nullptr);
    if (r == CUPTI_SUCCESS) r = cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed);
    if (r != CUPTI_SUCCESS) {
        const char* why = nullptr;
        cuptiGetResultString(r, &why);
        std::printf("\nOccupancy report skipped: CUPTI unavailable (%s)\n", why ? why : "?");
        return;
    }
    cuptiEnableDomain(1, sub, CUPTI_CB_DOMAIN_RUNTIME_API);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    for (int i = 0; i < kCalls; ++i) {
        b.poison_output();
        call_solve(b);
    }
    cuptiActivityFlushAll(1);
    cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    cuptiEnableDomain(0, sub, CUPTI_CB_DOMAIN_RUNTIME_API);
    cuptiUnsubscribe(sub);

    // Group identical launches (same kernel and configuration), in launch order.
    struct Group {
        Launch l;
        std::vector<float> us;
        int launches = 0;
    };
    std::vector<Group> groups;
    for (const Launch& l : g_launches) {
        auto it = std::find_if(groups.begin(), groups.end(), [&](const Group& x) {
            return x.l.func == l.func && x.l.grid.x == l.grid.x && x.l.grid.y == l.grid.y && x.l.grid.z == l.grid.z &&
                   x.l.block.x == l.block.x && x.l.block.y == l.block.y && x.l.block.z == l.block.z &&
                   x.l.dyn_smem == l.dyn_smem;
        });
        if (it == groups.end()) it = groups.insert(groups.end(), Group{l, {}, 0});
        it->launches++;
        auto t = g_kernel_ns.find(l.correlation);
        if (t != g_kernel_ns.end()) it->us.push_back(t->second / 1e3f);
    }

    const cudaDeviceProp& p = g.prop;
    const int max_warps = p.maxThreadsPerMultiProcessor / 32;
    std::printf("\nOccupancy (theoretical: launch configuration + CUDA occupancy API; achieved occupancy needs\n"
                "Nsight Compute performance counters, which rented containers usually do not allow; GPU time is L2 warm)\n");
    std::printf("%-26s %6s %9s %6s %8s %5s %9s %-17s %10s %7s %8s %11s\n", "Kernel", "Calls", "Grid", "Block",
                "DynSmem", "Regs", "Blocks/SM", "Limited by", "Occupancy", "Waves", "GPU fill", "GPU time");
    double kernel_ms_per_call = 0;
    for (const Group& x : groups) {
        cudaFuncAttributes a{};
        cudaFuncGetAttributes(&a, x.l.func);
        const int threads = x.l.block.x * x.l.block.y * x.l.block.z;
        const int warps = (threads + 31) / 32;
        int per_sm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, x.l.func, threads, x.l.dyn_smem);

        // Each resource on its own, to name the limiter.
        const int by_blocks = p.maxBlocksPerMultiProcessor;
        const int by_threads = p.maxThreadsPerMultiProcessor / (warps * 32);
        const int regs_per_warp = (a.numRegs * 32 + 255) / 256 * 256;
        const int by_regs = a.numRegs ? p.regsPerMultiprocessor / regs_per_warp / warps : INT_MAX;
        const size_t smem_block = (a.sharedSizeBytes + x.l.dyn_smem + p.reservedSharedMemPerBlock + 127) / 128 * 128;
        const int by_smem = static_cast<int>(p.sharedMemPerMultiprocessor / smem_block);
        std::string limiter;
        auto add = [&](int v, const char* what) {
            if (v == per_sm) limiter += limiter.empty() ? what : std::string("+") + what;
        };
        add(by_threads, "threads");
        add(by_regs, "registers");
        add(by_smem, "shared mem");
        add(by_blocks, "block cap");
        if (per_sm == 0) limiter = "cannot launch";
        if (limiter.empty()) limiter = "?";

        const long long total_blocks = 1LL * x.l.grid.x * x.l.grid.y * x.l.grid.z;
        const long long capacity = 1LL * per_sm * p.multiProcessorCount;
        const double occupancy = 100.0 * per_sm * warps / max_warps;
        const double waves = capacity ? double(total_blocks) / capacity : 0;
        const double fill = capacity ? 100.0 * std::min(total_blocks, capacity) / capacity : 0;
        std::vector<float> us = x.us;
        double med_us = us.empty() ? 0 : stats(us).median;
        kernel_ms_per_call += med_us * 1e-3 * x.launches / kCalls;

        std::string name = kernel_name(x.l.name);
        if (name.size() > 26) name = name.substr(0, 23) + "...";
        std::printf("%-26s %6.0f %9s %6s %6zu B %5d %9d %-17s %9.0f%% %7.2f %7.1f%% %8.4f ms\n", name.c_str(),
                    double(x.launches) / kCalls, dims(x.l.grid).c_str(), dims(x.l.block).c_str(), x.l.dyn_smem,
                    a.numRegs, per_sm, limiter.c_str(), occupancy, waves, fill, med_us * 1e-3);
    }
    if (groups.empty()) {
        std::printf("(no kernel launches recorded)\n");
        return;
    }
    std::printf("Calls = launches per solve() call. Occupancy = resident warps per SM / %d when the SM is full.\n"
                "Waves = blocks / (Blocks/SM x %d SMs). GPU fill = share of the first wave's block slots that are used,\n"
                "so a small grid shows up as low GPU fill even when Occupancy is high.\n",
                max_warps, p.multiProcessorCount);
    std::printf("Kernel GPU time per solve() call: %.4f ms; solve() as timed above (L2 warm): %.4f ms;\n"
                "the difference is launch, memset and synchronization overhead.\n",
                kernel_ms_per_call, solve_ms);
}

bool run_perf() {
    GpuInfo g = gpu_info();
    std::printf("Performance test: M = N = K = 4096, group_size = 128  (%d warmup + %d timed calls each)\n", kWarmup,
                kRuns);
    Test t = make_test(kPerfM, kPerfN, kPerfK, kPerfGroup, 100);
    t.name = "performance (4096^3 g128)";
    DeviceBuffers b(t);
    const std::vector<__half> ref = reference(t, b);
    b.poison_output();
    if (!call_solve(b) || !report(t, b.read_output(), ref)) return false;

    const double flops = 2.0 * kPerfM * kPerfN * kPerfK;  // 137.4 GFLOP
    const double bytes = 2.0 * kPerfM * kPerfK + kPerfN * kPerfK / 2.0 + 2.0 * kPerfN * (kPerfK / kPerfGroup) +
                         2.0 * kPerfM * kPerfN;  // x, w_q, scales read once, y written once: 76 MB
    const char* label[2] = {"L2 warm (repeated calls)", "L2 cold (L2 flushed)  "};
    double warm_ms = 0;
    for (int cold = 0; cold < 2; ++cold) {
        Stats s = time_solve(b, cold, g.prop.l2CacheSize);
        if (!cold) warm_ms = s.median;
        const double tflops = flops / (s.median * 1e-3) / 1e12;
        std::printf("  %s  median %.4f ms  (min %.4f, mean %.4f, max %.4f)  %.1f TFLOPS", label[cold], s.median,
                    s.min, s.mean, s.max, tflops);
        if (g.tensor_tflops > 0) std::printf(" = %.1f%% of tensor-core peak", 100.0 * tflops / g.tensor_tflops);
        std::printf("\n");
    }
    std::printf("  (2*M*N*K = %.1f GFLOP per call. Lower bounds at this GPU's peaks:\n", flops / 1e9);
    if (g.tensor_tflops > 0)
        std::printf("   FP16 tensor cores (FP32 accumulate) %.0f TFLOPS -> %.2f ms;", g.tensor_tflops,
                    flops / g.tensor_tflops / 1e9);
    std::printf(" FP32 CUDA cores %.1f TFLOPS -> %.2f ms;\n"
                "   reading x, w_q, scales and writing y once, %.0f MB at %.0f GB/s -> %.3f ms. So it is compute-bound.)\n",
                g.fp32_tflops, flops / g.fp32_tflops / 1e9, bytes / 1e6, g.peak_gbs, bytes / g.peak_gbs / 1e6);
    run_occupancy(b, g, warm_ms);
    b.poison_output();
    if (!call_solve(b)) return false;
    if (compare(b.read_output(), ref).mismatches) {
        std::printf("FAIL  y after the timing runs is wrong (state leaking between calls?)\n");
        return false;
    }
    return true;
}

void print_gpu() {
    GpuInfo g = gpu_info();
    std::printf("GPU: %s, %d SMs at up to %.0f MHz, L2 %d MB, peak memory bandwidth %.0f GB/s", g.prop.name,
                g.prop.multiProcessorCount, g.clock_mhz, g.prop.l2CacheSize >> 20, g.peak_gbs);
    if (g.tensor_tflops > 0) std::printf(", FP16 tensor-core peak %.0f TFLOPS", g.tensor_tflops);
    std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);  // keep stdout and stderr in order when piped
    std::string mode = argc > 1 ? argv[1] : "submit";
    if (const char* e = std::getenv("HARNESS_GUARDS")) g_guards = std::strcmp(e, "0") != 0;
    print_gpu();
    if (!g_guards) std::printf("Out-of-bounds guards off (HARNESS_GUARDS=0)\n");
    if (mode == "example") return run_test(example_test(), true) ? 0 : 1;
    bool ok = true;
    if (mode == "functional" || mode == "submit") {
        auto tests = functional_tests();
        int passed = 0;
        for (const auto& t : tests) passed += run_test(t, false);
        std::printf("Functional tests: %d/%zu passed\n", passed, tests.size());
        ok = passed == static_cast<int>(tests.size());
        if (!ok) return 1;
    }
    if (mode == "perf" || mode == "submit") ok = run_perf();
    return ok ? 0 : 1;
}
