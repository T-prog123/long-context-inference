#pragma once
// Specialize the existing SGLang template for group-128 symmetric W4A16.
// Keep FP32 inter-block reduction and use the original packed weights.
#include <sgl_kernel/tensor.h>
#include "gemm/marlin/kernel.h"
#include "gemm/marlin/marlin_template.h"

using namespace sglang;
using namespace device::marlin;

// The dynamic allocation limits the number of resident blocks.
// Tile dimensions are in units of 16. Small M uses an 8-row tile.
#define CONFIG(ID, T, M, N, K, SMALL, STAGES, KB)                            \
    case ID: {                                                              \
        auto fn = Marlin<nv_bfloat16, host::kU4B8.id(), host::kBFloat16.id(),\
                         T, M, N, K, SMALL, STAGES, 8, false>;              \
        constexpr int bytes = KB * 1024;                                    \
        if (bytes > 49152) {                                                \
            auto err = cudaFuncSetAttribute(fn,                             \
                cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);        \
            if (err != cudaSuccess) return err;                             \
        }                                                                   \
        fn<<<grid, T, bytes, stream>>>(x, w, out, tmp, s, nullptr, nullptr,  \
            nullptr, k/128, m, n, k, k, locks, false, true, bytes);         \
        return cudaGetLastError();                                          \
    }
