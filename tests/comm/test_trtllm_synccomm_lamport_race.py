import pathlib

import pytest
import torch
from torch.utils.cpp_extension import load_inline


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_INCLUDE_PATHS = [
    str(_REPO_ROOT / "include"),
    *[
        str(p)
        for p in (
            _REPO_ROOT / "3rdparty" / "spdlog" / "include",
            _REPO_ROOT / "flashinfer" / "data" / "spdlog" / "include",
            _REPO_ROOT / "3rdparty" / "cutlass" / "include",
            _REPO_ROOT / "flashinfer" / "data" / "cutlass" / "include",
        )
        if p.exists()
    ],
]
_CUDA_FLAGS = [
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
]

_CPP_SOURCE = r"""
void run_synccomm_lamport_stress(
    torch::Tensor workspace_ptrs,
    torch::Tensor control,
    torch::Tensor thrash_buf,
    torch::Tensor error_count,
    int64_t comm_size,
    int64_t grid_x,
    int64_t grid_y,
    int64_t grid_z,
    int64_t block_x,
    int64_t block_y,
    int64_t block_z,
    int64_t iters,
    bool use_pdl,
    int64_t dynamic_smem_words);

void run_pdl_early_trigger_stress(
    torch::Tensor workspace_ptrs,
    torch::Tensor control,
    torch::Tensor error_count,
    int64_t comm_size,
    int64_t grid_x,
    int64_t block_x,
    int64_t iters,
    int64_t spin_cycles);
"""

_CUDA_SOURCE = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <flashinfer/comm/trtllm_allreduce_fusion.cuh>
#include <flashinfer/comm/trtllm_moe_allreduce_fusion.cuh>

namespace {

template <typename CommT, int NRanks>
__global__ void stress_lamport_kernel(
    void** workspace, uint4 const* __restrict__ thrash_buf, size_t thrash_elems,
    int expected_flag, int expected_clear, int new_clear, int comm_size,
    int dyn_words, int* error_count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif
  extern __shared__ unsigned int dyn_smem[];
  int tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  int nthreads = blockDim.x * blockDim.y * blockDim.z;
  int bid = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  for (int i = tid; i < dyn_words; i += nthreads) {
    dyn_smem[i] = 0xA5A50000u ^ static_cast<unsigned int>(i);
  }

  int warp_id = tid >> 5;
  uint32_t sink = 0;
  if (bid > 0 && warp_id > 0) {
    size_t base = (static_cast<size_t>(bid) * nthreads + tid) * 8;
#pragma unroll 8
    for (int k = 0; k < 8; ++k) {
      uint4 v = thrash_buf[(base + static_cast<size_t>(k) * 65537ULL) % thrash_elems];
      sink ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  }

  CommT comm(workspace, 0);

  if (sink == 0xdeadbeefu) {
    atomicAdd(error_count, 1);
  }
  for (int i = tid; i < dyn_words; i += nthreads) {
    if (dyn_smem[i] != (0xA5A50000u ^ static_cast<unsigned int>(i))) {
      atomicAdd(error_count, 1);
    }
  }
  int expected_data_offset = expected_flag % 3;
  int expected_clear_offset = (expected_flag + 2) % 3;
  if (comm.flag_value != expected_flag || comm.clear_size != expected_clear) {
    atomicAdd(error_count, 1);
  }
  for (int r = 0; r < NRanks; ++r) {
    uint8_t* exp_ptr = reinterpret_cast<uint8_t*>(workspace[2 * NRanks + r]) +
                       static_cast<int64_t>(expected_data_offset) * comm_size;
    if (comm.data_bufs[r] != exp_ptr) {
      atomicAdd(error_count, 1);
    }
  }
  uint8_t* exp_clear = reinterpret_cast<uint8_t*>(workspace[2 * NRanks]) +
                       static_cast<int64_t>(expected_clear_offset) * comm_size;
  if (comm.clear_buf != exp_clear) {
    atomicAdd(error_count, 1);
  }

  comm.update(new_clear);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int NRanks>
__global__ void stress_sync_kernel(
    void** workspace, uint4 const* __restrict__ thrash_buf, size_t thrash_elems,
    int expected_flag, int new_flag, int dyn_words, int* error_count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif
  extern __shared__ unsigned int dyn_smem[];
  int tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  int nthreads = blockDim.x * blockDim.y * blockDim.z;
  int bid = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  for (int i = tid; i < dyn_words; i += nthreads) {
    dyn_smem[i] = 0x5A5A0000u ^ static_cast<unsigned int>(i);
  }

  int warp_id = tid >> 5;
  uint32_t sink = 0;
  if (bid > 0 && warp_id > 0) {
    size_t base = (static_cast<size_t>(bid) * nthreads + tid) * 8;
#pragma unroll 8
    for (int k = 0; k < 8; ++k) {
      uint4 v = thrash_buf[(base + static_cast<size_t>(k) * 65537ULL) % thrash_elems];
      sink ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  }

  flashinfer::trtllm_allreduce_fusion::SyncComm<NRanks> comm(workspace);

  if (sink == 0xdeadbeefu) {
    atomicAdd(error_count, 1);
  }
  for (int i = tid; i < dyn_words; i += nthreads) {
    if (dyn_smem[i] != (0x5A5A0000u ^ static_cast<unsigned int>(i))) {
      atomicAdd(error_count, 1);
    }
  }
  if (comm.flag_value != expected_flag) {
    atomicAdd(error_count, 1);
  }
  for (int r = 0; r < NRanks; ++r) {
    if (comm.comm_bufs[r] != workspace[r] || comm.barrier_flags[r] != workspace[NRanks + r]) {
      atomicAdd(error_count, 1);
    }
  }

  comm.update(new_flag);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename CommT, int NRanks>
__global__ void pdl_early_trigger_lamport_producer(
    void** workspace, int expected_flag, int expected_clear, int new_clear,
    int64_t spin_cycles, int* error_count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif
  CommT comm(workspace, 0);
  if (comm.flag_value != expected_flag || comm.clear_size != expected_clear) {
    atomicAdd(error_count, 1);
  }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  // Trigger dependent launch BEFORE spinning and calling comm.update().
  cudaTriggerProgrammaticLaunchCompletion();
#endif
  int64_t start = clock64();
  while (clock64() - start < spin_cycles) {
  }
  comm.update(new_clear);
}

template <typename CommT, int NRanks>
__global__ void pdl_early_trigger_lamport_consumer(
    void** workspace, int expected_flag, int expected_clear, int new_clear,
    int comm_size, int* error_count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif
  CommT comm(workspace, 0);
  int expected_data_offset = expected_flag % 3;
  int expected_clear_offset = (expected_flag + 2) % 3;
  if (comm.flag_value != expected_flag || comm.clear_size != expected_clear) {
    atomicAdd(error_count, 1);
  }
  for (int r = 0; r < NRanks; ++r) {
    uint8_t* exp_ptr = reinterpret_cast<uint8_t*>(workspace[2 * NRanks + r]) +
                       static_cast<int64_t>(expected_data_offset) * comm_size;
    if (comm.data_bufs[r] != exp_ptr) {
      atomicAdd(error_count, 1);
    }
  }
  uint8_t* exp_clear = reinterpret_cast<uint8_t*>(workspace[2 * NRanks]) +
                       static_cast<int64_t>(expected_clear_offset) * comm_size;
  if (comm.clear_buf != exp_clear) {
    atomicAdd(error_count, 1);
  }
  comm.update(new_clear);
}

template <int NRanks>
__global__ void pdl_early_trigger_sync_producer(
    void** workspace, int expected_flag, int new_flag, int64_t spin_cycles, int* error_count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif
  flashinfer::trtllm_allreduce_fusion::SyncComm<NRanks> comm(workspace);
  if (comm.flag_value != expected_flag) {
    atomicAdd(error_count, 1);
  }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
  int64_t start = clock64();
  while (clock64() - start < spin_cycles) {
  }
  comm.update(new_flag);
}

template <int NRanks>
__global__ void pdl_early_trigger_sync_consumer(
    void** workspace, int expected_flag, int new_flag, int* error_count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif
  flashinfer::trtllm_allreduce_fusion::SyncComm<NRanks> comm(workspace);
  if (comm.flag_value != expected_flag) {
    atomicAdd(error_count, 1);
  }
  comm.update(new_flag);
}

}  // namespace

void run_synccomm_lamport_stress(
    torch::Tensor workspace_ptrs,
    torch::Tensor control,
    torch::Tensor thrash_buf,
    torch::Tensor error_count,
    int64_t comm_size,
    int64_t grid_x,
    int64_t grid_y,
    int64_t grid_z,
    int64_t block_x,
    int64_t block_y,
    int64_t block_z,
    int64_t iters,
    bool use_pdl,
    int64_t dynamic_smem_words) {
  constexpr int NRanks = 8;
  void** d_ws = reinterpret_cast<void**>(workspace_ptrs.data_ptr());
  uint4 const* d_thrash = reinterpret_cast<uint4 const*>(thrash_buf.data_ptr());
  size_t thrash_elems = static_cast<size_t>(thrash_buf.numel()) / 4;
  int* d_err = error_count.data_ptr<int>();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid_x, grid_y, grid_z);
  cfg.blockDim = dim3(block_x, block_y, block_z);
  cfg.dynamicSmemBytes = static_cast<size_t>(dynamic_smem_words) * sizeof(unsigned int);
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = (use_pdl && major >= 9) ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = (use_pdl && major >= 9) ? 1 : 0;

  int l_flag = 0;
  int l_clear = 0;
  int s_flag = 0;
  int dyn_words = static_cast<int>(dynamic_smem_words);
  int csize = static_cast<int>(comm_size);

  for (int i = 0; i < iters; ++i) {
    int next_clear = (i + 1) * 8;
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg,
        stress_lamport_kernel<flashinfer::trtllm_allreduce_fusion::LamportComm<NRanks>, NRanks>,
        d_ws, d_thrash, thrash_elems, l_flag, l_clear, next_clear, csize, dyn_words, d_err));
    l_flag = (l_flag + 1) % 3;
    l_clear = next_clear;

    next_clear = (i + 1) * 16;
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg,
        stress_lamport_kernel<flashinfer::trtllm_moe_allreduce_fusion::LamportComm<NRanks>, NRanks>,
        d_ws, d_thrash, thrash_elems, l_flag, l_clear, next_clear, csize, dyn_words, d_err));
    l_flag = (l_flag + 1) % 3;
    l_clear = next_clear;

    int next_s_flag = (s_flag + 2) % 3;
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg,
        stress_sync_kernel<NRanks>,
        d_ws, d_thrash, thrash_elems, s_flag, next_s_flag, dyn_words, d_err));
    s_flag = next_s_flag;
  }
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));

  auto ctrl_cpu = control.cpu();
  auto ctrl_acc = ctrl_cpu.accessor<int, 1>();
  TORCH_CHECK(ctrl_acc[0] == 0, "counter_ptr != 0: ", ctrl_acc[0]);
  TORCH_CHECK(ctrl_acc[1] == s_flag, "sync flag mismatch: ", ctrl_acc[1], " vs ", s_flag);
  TORCH_CHECK(ctrl_acc[2] == l_flag, "lamport flag mismatch: ", ctrl_acc[2], " vs ", l_flag);
  TORCH_CHECK(ctrl_acc[3] == csize, "comm_size mismatch: ", ctrl_acc[3], " vs ", csize);
  TORCH_CHECK(ctrl_acc[4] == l_clear, "clear_size mismatch: ", ctrl_acc[4], " vs ", l_clear);
}

void run_pdl_early_trigger_stress(
    torch::Tensor workspace_ptrs,
    torch::Tensor control,
    torch::Tensor error_count,
    int64_t comm_size,
    int64_t grid_x,
    int64_t block_x,
    int64_t iters,
    int64_t spin_cycles) {
  constexpr int NRanks = 8;
  void** d_ws = reinterpret_cast<void**>(workspace_ptrs.data_ptr());
  int* d_err = error_count.data_ptr<int>();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid_x, 1, 1);
  cfg.blockDim = dim3(block_x, 1, 1);
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = (major >= 9) ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = (major >= 9) ? 1 : 0;

  int l_flag = 0;
  int l_clear = 0;
  int s_flag = 0;
  int csize = static_cast<int>(comm_size);

  for (int i = 0; i < iters; ++i) {
    int nc1 = (i + 1) * 8;
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg,
        pdl_early_trigger_lamport_producer<
            flashinfer::trtllm_allreduce_fusion::LamportComm<NRanks>, NRanks>,
        d_ws, l_flag, l_clear, nc1, spin_cycles, d_err));
    l_flag = (l_flag + 1) % 3;
    l_clear = nc1;

    int nc2 = (i + 1) * 16;
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg,
        pdl_early_trigger_lamport_consumer<
            flashinfer::trtllm_moe_allreduce_fusion::LamportComm<NRanks>, NRanks>,
        d_ws, l_flag, l_clear, nc2, csize, d_err));
    l_flag = (l_flag + 1) % 3;
    l_clear = nc2;

    int sf1 = (s_flag + 2) % 3;
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg,
        pdl_early_trigger_sync_producer<NRanks>,
        d_ws, s_flag, sf1, spin_cycles, d_err));
    s_flag = sf1;

    int sf2 = (s_flag + 2) % 3;
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg,
        pdl_early_trigger_sync_consumer<NRanks>,
        d_ws, s_flag, sf2, d_err));
    s_flag = sf2;
  }
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));

  auto ctrl_cpu = control.cpu();
  auto ctrl_acc = ctrl_cpu.accessor<int, 1>();
  TORCH_CHECK(ctrl_acc[0] == 0, "counter_ptr != 0: ", ctrl_acc[0]);
  TORCH_CHECK(ctrl_acc[1] == s_flag, "sync flag mismatch: ", ctrl_acc[1], " vs ", s_flag);
  TORCH_CHECK(ctrl_acc[2] == l_flag, "lamport flag mismatch: ", ctrl_acc[2], " vs ", l_flag);
  TORCH_CHECK(ctrl_acc[3] == csize, "comm_size mismatch: ", ctrl_acc[3], " vs ", csize);
  TORCH_CHECK(ctrl_acc[4] == l_clear, "clear_size mismatch: ", ctrl_acc[4], " vs ", l_clear);
}
"""


@pytest.fixture(scope="module")
def comm_race_module():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    major, minor = torch.cuda.get_device_capability()
    gencode = f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
    return load_inline(
        name="test_trtllm_synccomm_lamport_race",
        cpp_sources=[_CPP_SOURCE],
        cuda_sources=[_CUDA_SOURCE],
        extra_include_paths=_INCLUDE_PATHS,
        extra_cuda_cflags=[*_CUDA_FLAGS, gencode],
        functions=[
            "run_synccomm_lamport_stress",
            "run_pdl_early_trigger_stress",
        ],
        verbose=False,
    )


def _make_single_rank_workspace(nranks: int = 8, comm_size: int = 4096):
    bufs = [
        torch.empty(comm_size * 3, dtype=torch.uint8, device="cuda")
        for _ in range(nranks * 3)
    ]
    ctrl = torch.tensor([0, 0, 0, comm_size, 0], dtype=torch.int32, device="cuda")
    ws_ptrs = torch.tensor(
        [b.data_ptr() for b in bufs] + [ctrl.data_ptr()],
        dtype=torch.int64,
        device="cuda",
    )
    return ws_ptrs, ctrl, bufs


@pytest.mark.parametrize(
    "grid,block,iters,use_pdl,dyn_smem_words",
    [
        ((1, 1, 1), (256, 1, 1), 200, True, 256),
        ((128, 1, 1), (256, 1, 1), 500, True, 512),
        ((512, 1, 1), (1024, 1, 1), 100, True, 256),
        ((1504, 1, 1), (256, 1, 1), 100, True, 256),
        ((4, 2, 2), (32, 2, 2), 200, False, 256),
    ],
)
def test_synccomm_and_lamport_comm_stress(
    comm_race_module, grid, block, iters, use_pdl, dyn_smem_words
):
    comm_size = 4096
    ws_ptrs, ctrl, _bufs = _make_single_rank_workspace(nranks=8, comm_size=comm_size)
    thrash_buf = torch.ones(16 * 1024 * 1024, dtype=torch.int32, device="cuda")
    error_count = torch.zeros(1, dtype=torch.int32, device="cuda")

    comm_race_module.run_synccomm_lamport_stress(
        ws_ptrs,
        ctrl,
        thrash_buf,
        error_count,
        comm_size,
        *grid,
        *block,
        iters,
        use_pdl,
        dyn_smem_words,
    )
    assert error_count.item() == 0


def test_pdl_early_trigger_ordering(comm_race_module):
    major, _ = torch.cuda.get_device_capability()
    if major < 9:
        pytest.skip("SM90+ required for Programmatic Dependent Launch")

    comm_size = 4096
    ws_ptrs, ctrl, _bufs = _make_single_rank_workspace(nranks=8, comm_size=comm_size)
    error_count = torch.zeros(1, dtype=torch.int32, device="cuda")

    comm_race_module.run_pdl_early_trigger_stress(
        ws_ptrs,
        ctrl,
        error_count,
        comm_size,
        64,
        256,
        100,
        250_000,
    )
    assert error_count.item() == 0
