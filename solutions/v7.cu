// v7: v5 (4 warps of 64 x 64) with a deeper cp.async pipeline and double-buffered ldmatrix fragments.
// Measured on an A100 PCIe 40GB (performance test, GPU clocks warmed up), v5 = 1.041-1.053 ms:
//   STAGES 3, FRAG_DB, w_q in registers (this configuration, 244 registers)   1.033 ms
//   STAGES 2 / 4,      FRAG_DB, w_q in registers                               1.071 / 1.055-1.077 ms
//   STAGES 2 / 3 / 4,  no FRAG_DB, w_q in registers (202-206 registers)        1.07-1.10 ms
//   W_CPASYNC (raw w_q bytes through the cp.async ring), any of the above      1.12-1.25 ms
// The rewrite itself (dynamic shared memory, runtime stage indices) costs ~3%: STAGES 2 without FRAG_DB is the
// same algorithm as v5 and runs 1.07-1.09 ms.
// Block 128 x 128, 4 warps (2 x 2), warp tile 64 x 64, K_TILE 32.
// Weights stay integers (nibble - 8, exact in FP16); the group scale is applied to the FP32 accumulators.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

constexpr int BM = 128, BN = 128, KT = 32, LDS = KT + 8;
constexpr int THREADS = 128, WARPS_N = 2;                            // 4 warps, 2 along M x 2 along N
constexpr int WM = BM / (THREADS / 32 / WARPS_N), WN = BN / WARPS_N;  // warp tile: 64 x 64
constexpr int MI = WM / 16, NI = WN / 8;                             // 4 m16 tiles x 8 n8 tiles per warp
constexpr int ROWS_PER_PASS = THREADS / 4, PASSES = BM / ROWS_PER_PASS;  // a K_TILE row is 4 x 16 bytes  // 40 halves = 80 bytes per row: ldmatrix conflict-free

__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* p) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void mma_16816(float c[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// 4 bytes of one w_q row (8 consecutive k) -> 8 halves (nibble - 8) in k order.
__device__ __forceinline__ uint4 dequant8(uint32_t q) {
    uint32_t h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {  // byte i: k = 2i in the high nibble, k = 2i + 1 in the low nibble
        const uint32_t b = (q >> (8 * i)) & 0xFF;
        uint32_t v = (b >> 4) | ((b & 0xF) << 16) | 0x64006400;  // FP16 1024 + nibble; low 16 bits = first k
        __half2 w = __hsub2(*reinterpret_cast<__half2*>(&v), __float2half2_rn(1032.f));
        h[i] = *reinterpret_cast<uint32_t*>(&w);
    }
    return make_uint4(h[0], h[1], h[2], h[3]);
}

// cp.async (sm_80): global -> shared without going through registers. .cg (16 bytes) caches in L2 only;
// .ca is needed for 4-byte copies.
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int PENDING>  // wait until at most PENDING of this thread's committed groups are still in flight
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(PENDING) : "memory"); }

// Pipeline:
//   - STAGES-deep ring of K_TILEs of x in shared memory ([BM][LDS] halves, read with ldmatrix), filled with
//     cp.async; K_TILE it + STAGES - 1 is issued at the start of iteration it.
//   - w_q, W_CPASYNC true: the raw bytes go through the same ring (cp.async, 4 bytes per thread), and each thread
//     later dequantizes exactly the bytes it copied, so it only waits for its own copies.
//     W_CPASYNC false (as in v5): the next K_TILE's bytes are loaded into registers during this K_TILE.
//     Either way the dequantized weights go to ws, double-buffered: in iteration it the threads dequantize
//     K_TILE it + 1 into ws[(it + 1) % 2] while the tensor cores work on ws[it % 2].
//   - FRAG_DB: the ldmatrix fragments are double-buffered. Before the mma of a k16 step the next k16's fragments
//     are loaded; for the last k16 of a K_TILE that is the first k16 of the next K_TILE, right after the barrier.
//   - One __syncthreads per K_TILE.
constexpr int STAGES = 3;
constexpr bool FRAG_DB = true;
constexpr bool W_CPASYNC = false;
constexpr int KSTEPS = KT / 16, WB = KT / 2;  // k16 steps per K_TILE; w_q bytes per row per K_TILE

template <int GROUPS>
constexpr size_t smem_bytes() {
    return (size_t)(STAGES * BM * LDS + 2 * BN * LDS + BN * GROUPS) * sizeof(__half) + (W_CPASYNC ? (size_t)STAGES * BN * WB : 0);
}

template <int M, int N, int K, int GROUP_SIZE>
__global__ void __launch_bounds__(THREADS, 2) w4a16_mma(const __half* x, const uint8_t* w_q, const __half* scales, __half* y) {
    constexpr int GROUPS = K / GROUP_SIZE, TILES = K / KT;
    static_assert(GROUP_SIZE % KT == 0 && GROUPS % 8 == 0 && KSTEPS % 2 == 0 && STAGES >= 2 && TILES >= STAGES - 1,
                  "unsupported shape");
    extern __shared__ __align__(16) unsigned char smem[];
    __half* xs = reinterpret_cast<__half*>(smem);                   // [STAGES][BM * LDS]
    __half* ws = xs + STAGES * BM * LDS;                             // [2][BN * LDS], dequantized
    __half* ss = ws + 2 * BN * LDS;                                  // [BN][GROUPS]
    uint8_t* wraw = reinterpret_cast<uint8_t*>(ss + BN * GROUPS);    // [STAGES][BN * WB], raw w_q bytes (W_CPASYNC)
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int wm = warp / WARPS_N * WM, wn = warp % WARPS_N * WN;  // warp tile origin inside the block
    const int m_block = blockIdx.y * BM, n_block = blockIdx.x * BN;
    const int g = lane / 4, t = lane % 4;

    // Loads: rows p * ROWS_PER_PASS + warp * 8 + lane % 8 (p < PASSES), 8-k chunk lane / 8 of the K_TILE. Each
    // 8-lane phase of the 16-byte shared-memory stores covers 8 different rows, so 8 different bank groups.
    const int ld_row = warp * 8 + lane % 8, ld_ch = lane / 8;
    const __half* x_src = x + (size_t)(m_block + ld_row) * K + ld_ch * 8;
    const uint8_t* w_src = w_q + (size_t)(n_block + ld_row) * (K / 2) + ld_ch * 4;
    auto issue = [&](int stage, int tile) {
#pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const int row = p * ROWS_PER_PASS + ld_row;
            cp_async16(&xs[stage * BM * LDS + row * LDS + ld_ch * 8], x_src + (size_t)p * ROWS_PER_PASS * K + tile * KT);
            if (W_CPASYNC)
                cp_async4(&wraw[stage * BN * WB + row * WB + ld_ch * 4], w_src + (size_t)p * ROWS_PER_PASS * (K / 2) + tile * WB);
        }
    };
    uint32_t wr[PASSES];  // W_CPASYNC false: the next K_TILE's w_q bytes
    auto load_w = [&](int tile) {
#pragma unroll
        for (int p = 0; p < PASSES; ++p)
            wr[p] = *reinterpret_cast<const uint32_t*>(w_src + (size_t)p * ROWS_PER_PASS * (K / 2) + tile * WB);
    };
    auto dequant = [&](int stage, int buf) {  // this thread's bytes (raw stage or registers) -> ws[buf]
#pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const int row = p * ROWS_PER_PASS + ld_row;
            const uint32_t q = W_CPASYNC ? *reinterpret_cast<const uint32_t*>(&wraw[stage * BN * WB + row * WB + ld_ch * 4]) : wr[p];
            *reinterpret_cast<uint4*>(&ws[buf * BN * LDS + row * LDS + ld_ch * 8]) = dequant8(q);
        }
    };
    // Fragments of one k16 step: MI ldmatrix for A, NI / 2 for B (b[nj][0..1]: n8 tile 2 * nj, b[nj][2..3]: 2 * nj + 1).
    auto load_frags = [&](uint32_t (&a)[MI][4], uint32_t (&b)[NI / 2][4], const __half* xc, const __half* wc, int k0) {
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) ldmatrix_x4(a[mi], &xc[(wm + mi * 16 + lane % 16) * LDS + k0 + lane / 16 * 8]);
#pragma unroll
        for (int nj = 0; nj < NI / 2; ++nj)
            ldmatrix_x4(b[nj], &wc[(wn + nj * 16 + lane % 8 + lane / 16 * 8) * LDS + k0 + lane / 8 % 2 * 8]);
    };
    float c[MI][NI][4] = {};  // [m16 tile][n8 tile][fragment element]
    auto mma_all = [&](const uint32_t (&a)[MI][4], const uint32_t (&b)[NI / 2][4]) {
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) mma_16816(c[mi][ni], a[mi], &b[ni / 2][ni % 2 * 2]);
    };
    // End of a group: c holds y / s_g; multiply by s_g / s_{g+1} (by s_g after the last group).
    // Fragment element e of an n8 tile is in column 2t + (e % 2).
    auto end_of_tile = [&](int it) {
        if ((it + 1) * KT % GROUP_SIZE != 0) return;
        const int gi = (it + 1) * KT / GROUP_SIZE - 1;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int n = wn + ni * 8 + 2 * t + e;  // column inside the block
                const float s = __half2float(ss[n * GROUPS + gi]);
                const float r = gi + 1 < GROUPS ? s / __half2float(ss[n * GROUPS + gi + 1]) : s;
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    c[mi][ni][e] *= r;
                    c[mi][ni][e + 2] *= r;
                }
            }
    };

    // Prologue: the scales (with K_TILE 0's group) and K_TILEs 0 .. STAGES - 2; dequantize K_TILE 0 into ws[0].
    for (int i = tid; i < BN * GROUPS / 8; i += THREADS) {
        const int n = i / (GROUPS / 8), ch = i % (GROUPS / 8);
        cp_async16(&ss[n * GROUPS + ch * 8], scales + (size_t)(n_block + n) * GROUPS + ch * 8);
    }
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue(s, s);
        cp_async_commit();
    }
    if (!W_CPASYNC) load_w(0);
    cp_async_wait<STAGES - 2>();
    dequant(0, 0);
    __syncthreads();

    uint32_t a[2][MI][4], b[2][NI / 2][4];  // two fragment sets (only set 0 is used without FRAG_DB)
    if (FRAG_DB) load_frags(a[0], b[0], xs, ws, 0);
    int st = 0;  // stage of K_TILE it
#pragma unroll 1
    for (int it = 0; it < TILES; ++it) {
        const int buf = it & 1;
        const __half* xc = xs + st * BM * LDS;
        const __half* wc = ws + buf * BN * LDS;
        const int st_next = st + 1 == STAGES ? 0 : st + 1;
        // 1. Refill the stage of K_TILE it - 1: everyone finished reading it before the last barrier.
        {
            const int next = it + STAGES - 1;
            if (next < TILES) issue(st == 0 ? STAGES - 1 : st - 1, next);
            cp_async_commit();  // also when empty, so that the group count per iteration stays the same
        }
        if (!W_CPASYNC && it + 1 < TILES) load_w(it + 1);  // in flight during the mma below
        if (FRAG_DB) {
            // 2. k16 steps 0 .. KSTEPS - 2: load the next k16's fragments, then mma the current ones.
#pragma unroll
            for (int ks = 0; ks + 1 < KSTEPS; ++ks) {
                load_frags(a[(ks + 1) & 1], b[(ks + 1) & 1], xc, wc, (ks + 1) * 16);
                mma_all(a[ks & 1], b[ks & 1]);
            }
            // 3. This thread's copies of K_TILE it + 1 have landed: dequantize its w_q bytes into the other ws.
            if (it + 1 < TILES) {
                cp_async_wait<STAGES - 2>();
                dequant(st_next, buf ^ 1);
            }
            // 4. K_TILE it + 1 is complete and visible; nobody reads K_TILE it's shared memory any more.
            __syncthreads();
            constexpr int last = (KSTEPS - 1) & 1;
            if (it + 1 < TILES) load_frags(a[last ^ 1], b[last ^ 1], xs + st_next * BM * LDS, ws + (buf ^ 1) * BN * LDS, 0);
            mma_all(a[last], b[last]);
            end_of_tile(it);
        } else {
#pragma unroll
            for (int ks = 0; ks < KSTEPS; ++ks) {
                load_frags(a[0], b[0], xc, wc, ks * 16);
                mma_all(a[0], b[0]);
            }
            end_of_tile(it);
            if (it + 1 < TILES) {
                cp_async_wait<STAGES - 2>();
                dequant(st_next, buf ^ 1);
            }
            __syncthreads();
        }
        st = st_next;
    }

    // Store: elements 0, 1 are in row g, elements 2, 3 in row g + 8; columns 2t and 2t + 1.
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            const size_t row = m_block + wm + mi * 16 + g, col = n_block + wn + ni * 8 + 2 * t;
            *reinterpret_cast<__half2*>(&y[row * N + col]) = __floats2half2_rn(c[mi][ni][0], c[mi][ni][1]);
            *reinterpret_cast<__half2*>(&y[(row + 8) * N + col]) = __floats2half2_rn(c[mi][ni][2], c[mi][ni][3]);
        }
}

// Any shape: one thread per output, FP32 throughout.
__global__ void w4a16_naive(const __half* x, const uint8_t* w_q, const __half* scales, __half* y, int M, int N, int K,
                            int GROUP_SIZE) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;
    float acc = 0;
    for (int k = 0; k < K; ++k) {
        const uint8_t b = w_q[(size_t)n * (K / 2) + k / 2];
        const int q = ((k & 1) ? (b & 0xF) : (b >> 4)) - 8;
        acc += __half2float(x[(size_t)m * K + k]) * (q * __half2float(scales[(size_t)n * (K / GROUP_SIZE) + k / GROUP_SIZE]));
    }
    y[(size_t)m * N + n] = __float2half(acc);
}

// x, w_q, scales, y are device pointers
extern "C" void solve(const __half* x, const uint8_t* w_q, const __half* scales, __half* y, int M, int N, int K,
                      int group_size) {
    if (M == 4096 && N == 4096 && K == 4096 && group_size == 128) {
        constexpr size_t smem = smem_bytes<4096 / 128>();  // more than the 48 KB default with 2+ stages
        static bool configured = false;
        if (!configured) {
            cudaFuncSetAttribute(w4a16_mma<4096, 4096, 4096, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            configured = true;
        }
        w4a16_mma<4096, 4096, 4096, 128><<<dim3(N / BN, M / BM), THREADS, smem>>>(x, w_q, scales, y);
    } else {
        w4a16_naive<<<dim3((N + 15) / 16, (M + 15) / 16), dim3(16, 16)>>>(x, w_q, scales, y, M, N, K, group_size);
    }
}
