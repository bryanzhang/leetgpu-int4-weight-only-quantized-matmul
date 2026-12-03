// Block 128 x 128, 8 warps (2 along M x 4 along N), warp tile 64 x 32, K_TILE 32.
// Weights stay integers (nibble - 8, exact in FP16); the group scale is applied to the FP32 accumulators.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

constexpr int BM = 128, BN = 128, KT = 32, LDS = KT + 8;  // 40 halves = 80 bytes per row: ldmatrix conflict-free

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

template <int M, int N, int K, int GROUP_SIZE>
__global__ void __launch_bounds__(256) w4a16_mma(const __half* x, const uint8_t* w_q, const __half* scales, __half* y) {
    __shared__ __align__(16) __half xs[BM * LDS], ws[BN * LDS];  // 10 KB + 10 KB
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int wm = warp / 4 * 64, wn = warp % 4 * 32;  // warp tile origin inside the block
    const int m_block = blockIdx.y * BM, n_block = blockIdx.x * BN;
    const int g = lane / 4, t = lane % 4;
    const int groups = K / GROUP_SIZE;
    float c[4][4][4] = {};  // [m16 tile][n8 tile][fragment element]

#pragma unroll 1
    for (int kt = 0; kt < K; kt += KT) {
        // 1. x and w_q -> shared memory. Each warp takes 8 rows: lane % 8 picks the row, lane / 8 the 8-k chunk,
        //    so every 8-lane phase of the 16-byte stores hits 8 different bank groups.
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int row = p * 64 + warp * 8 + lane % 8, ch = lane / 8;
            *reinterpret_cast<uint4*>(&xs[row * LDS + ch * 8]) =
                *reinterpret_cast<const uint4*>(&x[(size_t)(m_block + row) * K + kt + ch * 8]);
            *reinterpret_cast<uint4*>(&ws[row * LDS + ch * 8]) =
                dequant8(*reinterpret_cast<const uint32_t*>(&w_q[(size_t)(n_block + row) * (K / 2) + (kt + ch * 8) / 2]));
        }
        __syncthreads();

        // 2. Two k16 steps: 4 ldmatrix for A, 2 for B, 16 mma.
#pragma unroll
        for (int k0 = 0; k0 < KT; k0 += 16) {
            uint32_t a[4][4], b[2][4];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) ldmatrix_x4(a[mi], &xs[(wm + mi * 16 + lane % 16) * LDS + k0 + lane / 16 * 8]);
#pragma unroll
            for (int nj = 0; nj < 2; ++nj)  // b[nj][0..1]: n8 tile 2 * nj, b[nj][2..3]: n8 tile 2 * nj + 1
                ldmatrix_x4(b[nj], &ws[(wn + nj * 16 + lane % 8 + lane / 16 * 8) * LDS + k0 + lane / 8 % 2 * 8]);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) mma_16816(c[mi][ni], a[mi], &b[ni / 2][ni % 2 * 2]);
        }
        __syncthreads();

        // 3. End of a group: c holds y / s_g; multiply by s_g / s_{g+1} (by s_g after the last group).
        //    Fragment element e of an n8 tile is in column 2t + (e % 2).
        if ((kt + KT) % GROUP_SIZE == 0) {
            const int gi = (kt + KT) / GROUP_SIZE - 1;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const size_t n = n_block + wn + ni * 8 + 2 * t + e;
                    const float s = __half2float(scales[n * groups + gi]);
                    const float r = gi + 1 < groups ? s / __half2float(scales[n * groups + gi + 1]) : s;
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        c[mi][ni][e] *= r;
                        c[mi][ni][e + 2] *= r;
                    }
                }
        }
    }

    // 4. Store: elements 0, 1 are in row g, elements 2, 3 in row g + 8; columns 2t and 2t + 1.
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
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
        w4a16_mma<4096, 4096, 4096, 128><<<dim3(N / BN, M / BM), 256>>>(x, w_q, scales, y);
    } else {
        w4a16_naive<<<dim3((N + 15) / 16, (M + 15) / 16), dim3(16, 16)>>>(x, w_q, scales, y, M, N, K, group_size);
    }
}
