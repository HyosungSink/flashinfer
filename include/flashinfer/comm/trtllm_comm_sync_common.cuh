/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include <cstdint>

namespace flashinfer {

namespace trtllm_comm_detail {

__device__ __forceinline__ int ld_acquire_gpu(int const* addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  int val;
  asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
  return val;
#else
  return *reinterpret_cast<int const volatile*>(addr);
#endif
}

__device__ __forceinline__ void st_release_gpu(int* addr, int val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.release.gpu.b32 [%1], %0;" ::"r"(val), "l"(addr) : "memory");
#else
  __threadfence();
  *reinterpret_cast<int volatile*>(addr) = val;
#endif
}

template <int NRanks>
struct LamportComm {
  __device__ __forceinline__ LamportComm(void** workspace, int rank) {
    int* control = reinterpret_cast<int*>(workspace[NRanks * 3]);
    counter_ptr = &control[0];
    flag_ptr = &control[2];
    // Size of the previous Lamport kernel's write to its sub-buffer, in 16-bit units. Every
    // Lamport kernel on this workspace reads and writes it whatever its dtype, including the
    // cake kernels (csrc/cake_trtllm_moe_allreduce_union, csrc/cake_moe_finalize_allreduce_fusion),
    // which count bf16 / fp16 elements, so the unit is fixed at 2 bytes; readers round it up to
    // whole 16-byte stores.
    clear_ptr = &control[4];
    __shared__ int shared_flag_value;
    __shared__ int shared_comm_size;
    __shared__ int shared_clear_size;
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
      shared_flag_value = ld_acquire_gpu(flag_ptr);
      shared_comm_size = ld_acquire_gpu(&control[3]);
      shared_clear_size = ld_acquire_gpu(clear_ptr);
    }
    __syncthreads();
    flag_value = shared_flag_value;
    int comm_size = shared_comm_size;
    clear_size = shared_clear_size;
    int data_offset = flag_value % 3;
    int clear_offset = (flag_value + 2) % 3;
    for (int r = 0; r < NRanks; ++r) {
      data_bufs[r] = reinterpret_cast<uint8_t*>(workspace[2 * NRanks + r]) +
                     static_cast<int64_t>(data_offset) * comm_size;
    }
    clear_buf = reinterpret_cast<uint8_t*>(workspace[2 * NRanks + rank]) +
                static_cast<int64_t>(clear_offset) * comm_size;
  }

  __device__ __forceinline__ void update(int new_clear_size) {
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
      // Assumes launch grid fits in signed 32-bit int (bounded by SM count in callers).
      // Relaxed atomicAdd elects a single last-arriving CTA writer without spinning;
      // st_release_gpu orders the control-word writes at GPU scope, while cross-launch
      // visibility of all control words (flag_ptr, clear_ptr, counter_ptr) relies on
      // stream ordering or cudaGridDependencySynchronize() after all CTAs finish.
      int const total_blocks = static_cast<int>(gridDim.x * gridDim.y * gridDim.z);
      if (total_blocks == 1 || atomicAdd(counter_ptr, 1) == total_blocks - 1) {
        st_release_gpu(flag_ptr, (flag_value + 1) % 3);
        st_release_gpu(clear_ptr, new_clear_size);
        if (total_blocks > 1) {
          st_release_gpu(counter_ptr, 0);
        }
      }
    }
  }

  int* counter_ptr;
  int* flag_ptr;
  int* clear_ptr;
  uint8_t* data_bufs[NRanks];
  uint8_t* clear_buf;
  int clear_size;
  int flag_value;
};

}  // namespace trtllm_comm_detail

}  // namespace flashinfer
