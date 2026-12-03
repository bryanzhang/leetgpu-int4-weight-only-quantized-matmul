// v5: v4 with a larger warp tile. Block 128 x 128, 4 warps (2 x 2), warp tile 64 x 64, K_TILE 32.
// Per k16 each warp does 4 ldmatrix for A and 4 for B, then 32 mma (v4: 4 + 2 for 16).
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

// cp.async (sm_80): 16 bytes global -> shared without going through registers. .cg caches in L2 only.
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

// Double buffering (as in v4). Two shared-memory stages; while the tensor cores work on stage `cur`, the next
// K_TILE is on its way into stage `cur ^ 1`:
//   - x with cp.async (no registers),
//   - w_q into 2 registers per thread, dequantized and stored after the MMAs of this tile
//     (cp.async can only copy bytes, it cannot unpack nibbles).
// One __syncthreads per K_TILE instead of two. The block's scales are copied into shared memory once.
template <int M, int N, int K, int GROUP_SIZE>
__global__ void __launch_bounds__(THREADS) w4a16_mma(const __half* x, const uint8_t* w_q, const __half* scales, __half* y) {
    constexpr int GROUPS = K / GROUP_SIZE, TILES = K / KT;
    static_assert(GROUP_SIZE % KT == 0 && GROUPS % 8 == 0, "scales are copied in 16-byte chunks");
    __shared__ __align__(16) __half xs[2][BM * LDS], ws[2][BN * LDS];  // 2 stages x (10 KB + 10 KB)
    __shared__ __align__(16) __half ss[BN * GROUPS];                   // [n][group], 8 KB for K = 4096
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int wm = warp / WARPS_N * WM, wn = warp % WARPS_N * WN;  // warp tile origin inside the block
    const int m_block = blockIdx.y * BM, n_block = blockIdx.x * BN;
    const int g = lane / 4, t = lane % 4;

    // Loads: rows p * ROWS_PER_PASS + warp * 8 + lane % 8 (p < PASSES), 8-k chunk lane / 8 of the K_TILE. Each 8-lane phase
    // of the 16-byte shared-memory stores covers 8 different rows, so 8 different bank groups.
    const int ld_row = warp * 8 + lane % 8, ld_ch = lane / 8;
    const __half* x_src = x + (size_t)(m_block + ld_row) * K + ld_ch * 8;
    const uint8_t* w_src = w_q + (size_t)(n_block + ld_row) * (K / 2) + ld_ch * 4;
    auto load_x = [&](int stage, int tile) {  // cp.async into xs[stage]
#pragma unroll
        for (int p = 0; p < PASSES; ++p)
            cp_async16(&xs[stage][(p * ROWS_PER_PASS + ld_row) * LDS + ld_ch * 8],
                       x_src + (size_t)p * ROWS_PER_PASS * K + tile * KT);
    };
    auto load_w = [&](uint32_t (&wr)[PASSES], int tile) {  // 4 bytes = 8 k per row into registers
#pragma unroll
        for (int p = 0; p < PASSES; ++p)
            wr[p] = *reinterpret_cast<const uint32_t*>(w_src + (size_t)p * ROWS_PER_PASS * (K / 2) + tile * (KT / 2));
    };
    auto store_w = [&](int stage, const uint32_t (&wr)[PASSES]) {  // dequantize into ws[stage]
#pragma unroll
        for (int p = 0; p < PASSES; ++p)
            *reinterpret_cast<uint4*>(&ws[stage][(p * ROWS_PER_PASS + ld_row) * LDS + ld_ch * 8]) = dequant8(wr[p]);
    };

    // Prologue: the block's scales (BN rows x GROUPS halves, contiguous per row) and K_TILE 0 into stage 0.
    for (int i = tid; i < BN * GROUPS / 8; i += THREADS) {
        const int n = i / (GROUPS / 8), ch = i % (GROUPS / 8);
        cp_async16(&ss[n * GROUPS + ch * 8], scales + (size_t)(n_block + n) * GROUPS + ch * 8);
    }
    load_x(0, 0);
    cp_async_commit();
    uint32_t wr[PASSES];
    load_w(wr, 0);
    store_w(0, wr);
    cp_async_wait_all();
    __syncthreads();

    float c[MI][NI][4] = {};  // [m16 tile][n8 tile][fragment element]
#pragma unroll 1
    for (int it = 0; it < TILES; ++it) {
        const int cur = it & 1;
        // 1. Start loading the next K_TILE into the other stage; nobody reads it during this iteration.
        if (it + 1 < TILES) {
            load_x(cur ^ 1, it + 1);
            cp_async_commit();
            load_w(wr, it + 1);
        }

        // 2. Two k16 steps on stage cur: MI ldmatrix for A, NI / 2 for B, MI * NI mma.
        const __half* xc = xs[cur];
        const __half* wc = ws[cur];
#pragma unroll
        for (int k0 = 0; k0 < KT; k0 += 16) {
            uint32_t a[MI][4], b[NI / 2][4];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) ldmatrix_x4(a[mi], &xc[(wm + mi * 16 + lane % 16) * LDS + k0 + lane / 16 * 8]);
#pragma unroll
            for (int nj = 0; nj < NI / 2; ++nj)  // b[nj][0..1]: n8 tile 2 * nj, b[nj][2..3]: n8 tile 2 * nj + 1
                ldmatrix_x4(b[nj], &wc[(wn + nj * 16 + lane % 8 + lane / 16 * 8) * LDS + k0 + lane / 8 % 2 * 8]);
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) mma_16816(c[mi][ni], a[mi], &b[ni / 2][ni % 2 * 2]);
        }

        // 3. The w_q registers have arrived by now: dequantize them into the other stage.
        if (it + 1 < TILES) store_w(cur ^ 1, wr);

        // 4. End of a group: c holds y / s_g; multiply by s_g / s_{g+1} (by s_g after the last group).
        //    Fragment element e of an n8 tile is in column 2t + (e % 2).
        if ((it + 1) * KT % GROUP_SIZE == 0) {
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
        }

        // 5. Stage cur ^ 1 complete and visible to everyone; everyone is done reading stage cur, which the
        //    next iteration starts overwriting.
        cp_async_wait_all();
        __syncthreads();
    }

    // 6. Store: elements 0, 1 are in row g, elements 2, 3 in row g + 8; columns 2t and 2t + 1.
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
        w4a16_mma<4096, 4096, 4096, 128><<<dim3(N / BN, M / BM), THREADS>>>(x, w_q, scales, y);
    } else {
        w4a16_naive<<<dim3((N + 15) / 16, (M + 15) / 16), dim3(16, 16)>>>(x, w_q, scales, y, M, N, K, group_size);
    }
}
