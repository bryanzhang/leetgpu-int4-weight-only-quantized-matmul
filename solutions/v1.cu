#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

const int STRIDE_XY = 4;  // 至少是2
const int THREADS_XY = 16;  // 不超过16！只能是2的幂

const int TILE_XY = STRIDE_XY * THREADS_XY;

// asub / bsub 每行 TILE_XY 个 half，不加 padding，用 swizzle 消除 bank conflicts：
// 列按 STRIDE_XY 个 half 分块，块号 XOR ((row / SPAN) % THREADS_XY)。
//   - 写入（转置）：一个 warp 里不同 threadIdx.x 写的是不同的 k 行，SPAN 取每个线程一次写入覆盖的
//     连续 k 行数（x 用 __half2 读，覆盖 2 行；w_q 用 uchar4 读，覆盖 8 行），这样 16 个线程的 XOR 值
//     各不相同，落在不同的 bank。
//   - 读取：XOR 的值是 STRIDE_XY 的倍数，每个线程的 STRIDE_XY 个 half 仍然连续、按 2 * STRIDE_XY 字节
//     对齐，可以一次 vector load（STRIDE_XY = 4 时是 LDS.64）。
template <int SPAN>
__device__ __forceinline__ int swizzle(int row, int col) {
    return col ^ (((row / SPAN) & (THREADS_XY - 1)) * STRIDE_XY);
}

struct alignas(2 * STRIDE_XY) HalfVec {
    __half v[STRIDE_XY];
};

__global__ void matmul_W4A16_naive(const __half* x, const uint8_t* w_q, const __half* scales, __half* y, int M, int N, int K, int group_size) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;

    if (r >= M || c >= N) {
        return;
    }

    float value = (__half)0.0f;
    for (int k = 0; k < K; ++k) {
        uint8_t u8 = w_q[c * K / 2 + (k / 2)];
        u8 = (((k % 2) == 0) ? (u8 >> 4) : u8);
        __half w = (int8_t)(u8 & (uint8_t)0xf) - 8;
        __half scale = scales[c * (K / group_size) + k / group_size];
        value += (float)(x[r * K + k] * w * scale);  // NOTE(junhaozhang): 乘法使用half，但累加使用float以保证精度!
    }
    y[r * N + c] = (__half)value;
}

template <int M, int N, int K, int GROUP_SIZE>
__global__ void matmul_W4A16(const __half* x, const uint8_t* w_q, const __half* scales, __half* y) {
    extern __shared__ __align__(16) char smm[];
    __half* asub = reinterpret_cast<__half*>(smm);  // [group_size][TILE_XY], swizzle<2>
    __half* bsub = reinterpret_cast<__half*>(asub) + TILE_XY * GROUP_SIZE;  // [group_size][TILE_XY], swizzle<8>
    int row_block_start = blockIdx.y * TILE_XY, col_block_start = blockIdx.x * TILE_XY;

    float values[STRIDE_XY][STRIDE_XY] = { 0.0f, };
#pragma unroll
    for (int i = 0; i < K / GROUP_SIZE; ++i) {
        // load and transpose
#pragma unroll
        for (int j = 0; j < STRIDE_XY; ++j) {  // y direction
            int r = (threadIdx.y + j * THREADS_XY);
            // asub totally GROUP_SZIE halfs in k direction
#pragma unroll
            for (int k = 0; k < GROUP_SIZE / THREADS_XY / 2; ++k) {  // k direction, read 4 bytes per time.
                // [threadIdx.y + j * THREADS_XY][threadIdx.x + k * THREADS_XY * 2] and +1, two consecutive halfs
                int c1 = 2 * threadIdx.x + k * THREADS_XY * 2;
                __half2 p = *(__half2*)(x + (row_block_start + r) * K + (i * GROUP_SIZE + c1));
                asub[c1 * TILE_XY + swizzle<2>(c1, r)] = p.x;
                asub[(c1 + 1) * TILE_XY + swizzle<2>(c1 + 1, r)] = p.y;
            }

            // bsub totally GROUP_SIZE / 2 bytes in k direction
#pragma unroll
            for (int k = 0; k < GROUP_SIZE / 2 / THREADS_XY / 4; ++k) {  // k direction, read 4 bytes per time.
                int c2 = threadIdx.x * 4 + k * THREADS_XY * 4;  // 4 consecutive bytes
                uchar4 q = *(uchar4*)(w_q + (col_block_start + r) * K / 2 + (i * GROUP_SIZE / 2 + c2));
                const uint8_t bytes[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int row = 2 * (c2 + b);  // high nibble: k = 2 * byte, low nibble: k = 2 * byte + 1
                    bsub[row * TILE_XY + swizzle<8>(row, r)] = (int8_t)((bytes[b] >> 4) & (uint8_t)0xf) - 8;
                    bsub[(row + 1) * TILE_XY + swizzle<8>(row + 1, r)] = (int8_t)(bytes[b] & (uint8_t)0xf) - 8;
                }
            }
        }
        __syncthreads();

	float ssub[STRIDE_XY];
#pragma unroll
	for (int j = 0; j < STRIDE_XY; ++j) {
	    int c = (threadIdx.x * STRIDE_XY + j);
	    ssub[j] = __half2float(scales[(col_block_start + c) * K / GROUP_SIZE + i]);
	}
	// NOTE(junhaozhang): donot unroll to save registers
        for (int l = 0; l < GROUP_SIZE; ++l) {
            const HalfVec a = *reinterpret_cast<const HalfVec*>(&asub[l * TILE_XY + swizzle<2>(l, threadIdx.y * STRIDE_XY)]);
            const HalfVec b = *reinterpret_cast<const HalfVec*>(&bsub[l * TILE_XY + swizzle<8>(l, threadIdx.x * STRIDE_XY)]);
#pragma unroll
            for (int k = 0; k < STRIDE_XY; ++k) {  // N-dimension
                float product = __half2float(b.v[k]) * ssub[k];
#pragma unroll
                for (int j = 0; j < STRIDE_XY; ++j) {  // M-dimension
                    values[j][k] += __half2float(a.v[j]) * product;
		}
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < STRIDE_XY; ++i) {
#pragma unroll
        for (int j = 0; j < STRIDE_XY; ++j) {
            y[(row_block_start + threadIdx.y * STRIDE_XY + i) * N + (col_block_start + threadIdx.x * STRIDE_XY + j)] = (__half)values[i][j];
        }
    }
}

// x, w_q, scales, y are device pointers
extern "C" void solve(const __half* x, const uint8_t* w_q, const __half* scales, __half* y, int M,
                      int N, int K, int group_size) {
    dim3 dimBlocks(THREADS_XY, THREADS_XY);
    if (M == 4096 && N == 4096 && K == 4096 && group_size == 128) [[likely]] {
        dim3 dimGrids((N + TILE_XY - 1) / TILE_XY, (M + TILE_XY - 1) / TILE_XY);
	const int smm_size = (2 * TILE_XY * group_size) * sizeof(__half);
        if (smm_size > 48 * 1024) {  // STRIDE_XY = 8: 64 KB
            cudaFuncSetAttribute(matmul_W4A16<4096, 4096, 4096, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smm_size);
        }
        matmul_W4A16<4096, 4096, 4096, 128><<<dimGrids, dimBlocks, smm_size>>>(x, w_q, scales, y);
    } else {
        dim3 dimGrids((N + THREADS_XY - 1) / THREADS_XY, (M + THREADS_XY - 1) / THREADS_XY);
        matmul_W4A16_naive<<<dimGrids, dimBlocks>>>(x, w_q, scales, y, M, N, K, group_size);
    }
}
