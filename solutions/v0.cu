#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

const int STRIDE_XY = 2;  // 至少是2
const int THREADS_XY = 16;  // 不超过16！只能是2的幂

const int TILE_XY = STRIDE_XY * THREADS_XY;
const int TILE_XY_WITH_PADDING = TILE_XY + 0;  // TODO: padding size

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
    __half* asub = reinterpret_cast<__half*>(smm);  // [group_size][TILE_XY_WITH_PADDING]
    __half* bsub = reinterpret_cast<__half*>(asub) + TILE_XY_WITH_PADDING * GROUP_SIZE;  // [group_size][TILE_XY_WITH_PADDING]
    __half* ssub = reinterpret_cast<__half*>(bsub) + TILE_XY_WITH_PADDING * GROUP_SIZE;  // TILE_XY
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
                asub[c1 * TILE_XY_WITH_PADDING + r] = p.x;
                asub[(c1 + 1) * TILE_XY_WITH_PADDING + r] = p.y;
            }

            // bsub totally GROUP_SIZE / 2 bytes in k direction
#pragma unroll
            for (int k = 0; k < GROUP_SIZE / 2 / THREADS_XY / 4; ++k) {  // k direction, read 4 bytes per time.
                int c2 = threadIdx.x * 4 + k * THREADS_XY * 4;  // 4 consecutive bytes
                uchar4 q = *(uchar4*)(w_q + (col_block_start + r) * K / 2 + (i * GROUP_SIZE / 2 + c2));
                bsub[(2 * c2 + 0) * TILE_XY_WITH_PADDING + r] = (int8_t)((q.x >> 4) & (uint8_t)0xf) - 8;
                bsub[(2 * c2 + 1) * TILE_XY_WITH_PADDING + r] = (int8_t)(q.x & (uint8_t)0xf) - 8;
                bsub[(2 * c2 + 2) * TILE_XY_WITH_PADDING + r] = (int8_t)((q.y >> 4) & (uint8_t)0xf) - 8;
                bsub[(2 * c2 + 3) * TILE_XY_WITH_PADDING + r] = (int8_t)(q.y & (uint8_t)0xf) - 8;
                bsub[(2 * c2 + 4) * TILE_XY_WITH_PADDING + r] = (int8_t)((q.z >> 4) & (uint8_t)0xf) - 8;
                bsub[(2 * c2 + 5) * TILE_XY_WITH_PADDING + r] = (int8_t)(q.z & (uint8_t)0xf) - 8;
                bsub[(2 * c2 + 6) * TILE_XY_WITH_PADDING + r] = (int8_t)((q.w >> 4) & (uint8_t)0xf) - 8;
                bsub[(2 * c2 + 7) * TILE_XY_WITH_PADDING + r] = (int8_t)(q.w & (uint8_t)0xf) - 8;
            }
        }
#pragma unroll
	for (int j = 0; j < STRIDE_XY; ++j) {
	    int c = (threadIdx.x + j * THREADS_XY);
	    ssub[c] = scales[(col_block_start + c) * K / GROUP_SIZE + i];
	}
        __syncthreads();

#pragma unroll
        for (int l = 0; l < GROUP_SIZE; ++l) {
#pragma unroll
            for (int j = 0; j < STRIDE_XY; ++j) {
#pragma unroll
                for (int k = 0; k < STRIDE_XY; ++k) {
                    // values[j][k] += (float)(asub[l * TILE_XY_WITH_PADDING + threadIdx.y * STRIDE_XY + j] * bsub[l * TILE_XY_WITH_PADDING + threadIdx.x * STRIDE_XY + k] * ssub[threadIdx.x * STRIDE_XY + k]);
                    values[j][k] += __half2float(asub[l * TILE_XY_WITH_PADDING + threadIdx.y * STRIDE_XY + j]) * __half2float(bsub[l * TILE_XY_WITH_PADDING + threadIdx.x * STRIDE_XY + k]) * __half2float(ssub[threadIdx.x * STRIDE_XY + k]);
		    // NOTE(junhaozhang): STRIDE_XY >= 4会有bank-conflicts(读取bsub时)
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
	const int smm_size = (2 * TILE_XY_WITH_PADDING * group_size + TILE_XY) * sizeof(__half);
        matmul_W4A16<4096, 4096, 4096, 128><<<dimGrids, dimBlocks, smm_size>>>(x, w_q, scales, y);
    } else {
        dim3 dimGrids((N + THREADS_XY - 1) / THREADS_XY, (M + THREADS_XY - 1) / THREADS_XY);
        matmul_W4A16_naive<<<dimGrids, dimBlocks>>>(x, w_q, scales, y, M, N, K, group_size);
    }
}
