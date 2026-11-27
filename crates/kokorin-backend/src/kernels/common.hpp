#pragma once

#include "kokorin_hip.h"

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <rocwmma/rocwmma.hpp>

#ifdef KOKORIN_HAVE_HIPBLASLT
#include <hipblaslt/hipblaslt.h>
#include <mutex>
#endif

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>

// Internal helpers shared across kernel compilation units
void set_last_error(const std::string& err);
void set_hip_error(hipError_t err, const char* context);

void track_alloc(void* ptr, size_t bytes);
void track_free(void* ptr);

#ifdef KOKORIN_HAVE_HIPBLASLT
int lt_batch_gemm(const void* a, const void* b, void* c, int m, int n, int k,
                  int batch, bool trans_a, bool trans_b, int64_t a_ld,
                  int64_t a_stride, int64_t b_ld, int64_t b_stride, int64_t c_ld,
                  int64_t c_stride, void* stream);
#endif

__device__ inline void atomic_add_bf16(hip_bfloat16* addr, float val) {
    uintptr_t uaddr = reinterpret_cast<uintptr_t>(addr);
    bool odd = (uaddr & 2) != 0;
    uint32_t* base_addr = reinterpret_cast<uint32_t*>(uaddr & ~2);
    uint32_t old = *base_addr;
    uint32_t assumed;
    do {
        assumed = old;
        hip_bfloat16 old_val;
        if (odd) {
            old_val = *reinterpret_cast<const hip_bfloat16*>(reinterpret_cast<const char*>(&assumed) + 2);
        } else {
            old_val = *reinterpret_cast<const hip_bfloat16*>(&assumed);
        }
        float new_f = float(old_val) + val;
        hip_bfloat16 new_bf = hip_bfloat16(new_f);
        uint32_t next = assumed;
        if (odd) {
            *reinterpret_cast<hip_bfloat16*>(reinterpret_cast<char*>(&next) + 2) = new_bf;
        } else {
            *reinterpret_cast<hip_bfloat16*>(&next) = new_bf;
        }
        old = atomicCAS(base_addr, assumed, next);
    } while (assumed != old);
}

__inline__ __device__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down(val, offset);
    }
    return val;
}

__inline__ __device__ float block_reduce_sum(float val, float* s_mem) {
    int lane = threadIdx.x % warpSize;
    int wid = threadIdx.x / warpSize;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        s_mem[wid] = val;
    }
    __syncthreads();
    float sum = (threadIdx.x < (blockDim.x / warpSize)) ? s_mem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            s_mem[0] = sum;
        }
    }
    __syncthreads();
    const float result = s_mem[0];
    __syncthreads();
    return result;
}
