// K3 v2: single-token INT4 x BF16 GEMV that reads the stock Marlin layout.
//
// Marlin stores each 16 (K) x 64 (N) weight tile as 128 contiguous int32
// words, so one warp loads a tile with one 16-byte load per lane. Lane i holds
// words 4i..4i+3, which cover columns i/4 + 8m (m = 0..7) and the K rows
// 2(i%4) + {0, 1, 8, 9}. The eight matching group scales are contiguous.
//
// Each warp reduces whole 128-row groups, so it applies every scale once.
// The warps of a block share one 64-column strip and the block sums their
// partials in shared memory. When several blocks split K, each writes its
// partial strip to a workspace and the last block to finish adds them in a
// fixed order. The result does not depend on scheduling.
#include <cuda_bf16.h>
#include <cstdint>

namespace {

__device__ __forceinline__ uint4 load_stream(const uint4 *p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// 2^23 + nibble as FP32, then remove 2^23 and the symmetric offset 8.
__device__ __forceinline__ float nib(uint32_t w, int i) {
    return __uint_as_float(((w >> (4 * i)) & 0xFu) | 0x4B000000u) - 8388616.0f;
}

template <int WARPS, int GROUPS>
__global__ void __launch_bounds__(WARPS * 32)
gemv(const __nv_bfloat16 *__restrict__ x, const uint4 *__restrict__ w,
     const uint4 *__restrict__ s, __nv_bfloat16 *__restrict__ out,
     float *__restrict__ partial, int *__restrict__ counters, int n, int splits) {
    constexpr int KB = 8 * GROUPS;  // 16-row K blocks per warp
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int strip = blockIdx.x % (n / 64), split = blockIdx.x / (n / 64);
    const int group0 = (split * WARPS + warp) * GROUPS;
    const int row_words = n / 2;  // one 16-row K block: 2N words
    const uint4 *src = w + (size_t)group0 * 8 * row_words + strip * 32 + lane;

    // Issue every weight load for this warp before any arithmetic.
    uint4 q[KB];
#pragma unroll
    for (int b = 0; b < KB; ++b) q[b] = load_stream(src + (size_t)b * row_words);

    const int r = 2 * (lane & 3);
    float acc[8] = {};
#pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
        const int k0 = (group0 + g) * 128;
        float part[8] = {};
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162 *>(x + k0 + 16 * b + r);
            const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162 *>(x + k0 + 16 * b + r + 8);
            // Nibble bit 2 selects the odd row, bit 1 the +8 column, bit 0 the +8 row.
            const float xv[4] = {__low2float(lo), __low2float(hi), __high2float(lo), __high2float(hi)};
            const uint32_t word[4] = {q[8 * g + b].x, q[8 * g + b].y, q[8 * g + b].z, q[8 * g + b].w};
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    part[2 * j + ((i >> 1) & 1)] = fmaf(xv[(i & 1) | ((i >> 1) & 2)], nib(word[j], i),
                                                        part[2 * j + ((i >> 1) & 1)]);
        }
        const uint4 sv = __ldg(s + (size_t)(group0 + g) * (n / 8) + strip * 8 + (lane >> 2));
        const uint32_t sw[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint32_t bits = m & 1 ? sw[m >> 1] & 0xFFFF0000u : sw[m >> 1] << 16;
            acc[m] = fmaf(__uint_as_float(bits), part[m], acc[m]);
        }
    }
    // Lanes with the same lane / 4 share columns and differ only in K rows.
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], 1);
        acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], 2);
    }
    __shared__ float sums[WARPS][64];
    if ((lane & 3) == 0)
#pragma unroll
        for (int m = 0; m < 8; ++m) sums[warp][(lane >> 2) + 8 * m] = acc[m];
    __syncthreads();
    if (threadIdx.x >= 64) return;
    const int col = threadIdx.x;
    float total = 0.f;
#pragma unroll
    for (int v = 0; v < WARPS; ++v) total += sums[v][col];
    if (splits == 1) {
        out[strip * 64 + col] = __float2bfloat16(total);
        return;
    }
    partial[(size_t)split * n + strip * 64 + col] = total;
    __threadfence();
    // Only the first two warps remain, so synchronize them with a named barrier.
    __shared__ bool last;
    asm volatile("bar.sync 1, 64;" ::: "memory");
    if (col == 0) last = atomicAdd(counters + strip, 1) == splits - 1;
    asm volatile("bar.sync 1, 64;" ::: "memory");
    if (!last) return;
    __threadfence();
    total = 0.f;
    for (int v = 0; v < splits; ++v) total += __ldcg(partial + (size_t)v * n + strip * 64 + col);
    out[strip * 64 + col] = __float2bfloat16(total);
    if (col == 0) counters[strip] = 0;  // ready for the next graph replay
}

template <int WARPS, int GROUPS>
int run(int splits, int n, int k, const void *x, const void *w, const void *s, void *out,
        void *partial, int *counters, cudaStream_t stream) {
    if (n % 64 || k % (128 * WARPS * GROUPS * splits) || k / (128 * WARPS * GROUPS) != splits)
        return cudaErrorInvalidValue;
    gemv<WARPS, GROUPS><<<(n / 64) * splits, WARPS * 32, 0, stream>>>(
        (const __nv_bfloat16 *)x, (const uint4 *)w, (const uint4 *)s, (__nv_bfloat16 *)out,
        (float *)partial, counters, n, splits);
    return cudaGetLastError();
}

}  // namespace

#define VARIANT(W, G) if (warps == W && groups == G) \
    return run<W, G>(splits, n, k, x, w, s, out, partial, counters, stream);

extern "C" int launch(int warps, int groups, int splits, int n, int k, const void *x,
                      const void *w, const void *s, void *out, void *partial, int *counters,
                      cudaStream_t stream) {
    VARIANT(2, 1) VARIANT(4, 1) VARIANT(8, 1) VARIANT(16, 1)
    VARIANT(2, 2) VARIANT(4, 2) VARIANT(8, 2) VARIANT(16, 2)
    VARIANT(4, 3) VARIANT(8, 3) VARIANT(4, 4) VARIANT(8, 4)
    return cudaErrorInvalidValue;
}
