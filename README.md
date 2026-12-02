# leetgpu-int4-weight-only-quantized-matmul

A local stand-in for the LeetGPU
[INT4 Weight-Only Quantized MatMul](https://leetgpu.com/challenges/int4-weight-only-quantized-matmul)
(W4A16) judge, for iterating without using the daily submission limit.

```bash
./run.sh solutions/v1.cu                 # like "Run": compile + the example test
./submit.sh solutions/v1.cu              # like "Submit": 10 functional tests, the performance test, occupancy, resource usage
./submit.sh solutions/v1.cu functional   # only the functional tests (or perf: only the performance test)
./debug.sh solutions/v1.cu functional memcheck   # compute-sanitizer: faulting source line
```

Put each version of your code in `solutions/`. `submit.sh` also saves its output to
`results/<name>-<timestamp>.txt`.

## What matches LeetGPU

Taken from the challenge definition (`challenges/medium/81_int4_matmul/challenge.py` in
[AlphaGPU/leetgpu-challenges](https://github.com/AlphaGPU/leetgpu-challenges)):

- Signature `extern "C" void solve(const __half* x, const uint8_t* w_q, const __half* scales, __half* y, int M, int N, int K, int group_size)`.
  `x` is `M x K` fp16, `w_q` is `N x K/2` bytes, `scales` is `N x K/group_size` fp16 and `y` is
  `M x N` fp16, all row-major.
- Packing: `w_q[n][i]` holds `w[n][2i]` in the high nibble (bits 7-4) and `w[n][2i+1]` in the low
  nibble, each stored as `w + 8`, so `w = nibble - 8` is in [-8, 7].
- Reference: `W[n][k] = (nibble - 8) * scales[n][k / group_size]` in FP32, then
  `y = half(float(x) @ W^T)`. Every element must pass `|got - ref| <= 0.01 + 0.01 * |ref|`
  (`torch.allclose`). Accumulate in FP32, including in tensor-core instructions: accumulating
  in FP16 already fails the functional tests at K = 128, and about a third of the elements of
  the performance test.
- The 10 functional tests, named `M x N x K` and `g<group_size>`: 1x2x4 g2 with `x` all zero,
  2x4x4 g2, 3x5x8 g4, 16x16x32 g16, 32x64x64 g32, 64x128x128 g64, 30x50x64 g32, 100x200x128 g64,
  255x100x128 g64 and 128x256x512 g128. `x ~ N(0, 1)`, the bytes of `w_q` are uniform in
  [0, 255], `scales = U(0, 1) * 0.1 + 0.01`. K goes down to 4 and `group_size` down to 2, and
  M, N are often not multiples of 16, so a kernel tuned for the performance shape needs a
  general path as well.
- Performance test: M = N = K = 4096, `group_size` = 128. That is 2·M·N·K = 137 GFLOP against
  76 MB of data, so it is compute-bound: at the A100's FP16 tensor-core peak (312 TFLOPS) a call
  takes at least 0.44 ms, on the FP32 CUDA cores (19.5 TFLOPS) at least 7 ms. Tensor cores
  (WMMA or `mma.sync`) count as native features; cuBLAS and other libraries are not allowed.
- CUDA 12.8, compiled with `-O3 -arch=sm_80 -rdc=true`, so register counts match what LeetGPU
  shows. Override with `NVCC_FLAGS="..." ./submit.sh ...`.

## Where it differs

- **GPU**: whatever this machine has (the first line of the output); LeetGPU runs on an A100
  80GB. The performance test is compute-bound, so what matters is the SM count and the clock
  under load, not memory bandwidth. Every A100 / A800 has 108 SMs at up to 1410 MHz, but a PCIe
  card (250-300 W) may hold lower clocks than an SXM card (400 W) under sustained tensor-core
  load.
- **Random values**: generated with `std::mt19937_64`, not torch, so the numbers differ but the
  sizes and distributions are the same.
- **Reference values**: the example and the functional tests are computed on the CPU in double
  precision. The performance test uses two simple FP32 kernels in `harness/harness.cu`
  (dequantize, then a tiled matmul), spot-checked against the CPU on 1,024 elements. They are
  named `harness_*` and left out of the resource usage table.
- **Output**: LeetGPU allocates `y` with `torch.empty`. Here it is set to NaN before every call,
  so an element that is never written always fails. A failing line names the worst element as
  `y[m][n]`.
- **Out-of-bounds guards**: `x` and `scales` are each followed by 1 MB of fp16 NaN, so using a
  value read past their end puts NaN into `y`. `w_q` is followed by 1 MB of `0xFF` (weights 7),
  so reading past it gives wrong values. `y` is followed by 255 sentinel halves that are checked
  after every call, so writing past its end fails too. A tiled kernel that loads past the end of
  `x` and multiplies by a zero weight may pass on LeetGPU but fails here (NaN * 0 = NaN); load 0
  for out-of-range elements instead. `debug.sh` turns the guards off (`HARNESS_GUARDS=0`) so that
  compute-sanitizer sees the real buffer bounds.
- **Timing**: per the LeetGPU README, the score is the median of 15 timed runs, each with fresh
  inputs and an L2 flush, timing `solve()` plus a device sync; that is closest to *L2 cold* here.
  Here each call is timed with CUDA events on the default stream (5 warmup calls, median of
  20), twice: *L2 warm* (repeated calls) and *L2 cold* (L2 flushed before every call). The time
  is also shown as TFLOPS and as a share of the tensor-core peak, computed from SM count x max
  clock x 2048 FLOP per SM per clock (sm_80, FP16 inputs with FP32 accumulate).
- **Shared Mem** in the resource table is static shared memory from ptxas; dynamic shared
  memory requested at launch is not included.
- **Occupancy** (not shown by LeetGPU): after the timing runs, `solve()` is called 5 more times
  with CUPTI launch tracing (what nsys uses). For each kernel it launches, the report shows the
  grid, block and dynamic shared memory, the theoretical occupancy from
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor` and which resource limits it, the number of
  waves, and the kernel's GPU time (L2 warm). Achieved occupancy needs Nsight Compute performance
  counters, which rented containers usually do not allow (`ERR_NVGPUCTRPERM`). The report is
  skipped under compute-sanitizer, which does not allow a second CUPTI subscriber.

## Self-check

```bash
./submit.sh solutions/starter.cu                  # official empty starter: must fail
./submit.sh solutions/sanity_host.cu functional   # computes y on the CPU: must pass every functional test
```

`sanity_host.cu` leaves `y` unwritten for the performance test (4096^3 multiply-adds would take
minutes per call on one CPU core), so it fails that test by design.
