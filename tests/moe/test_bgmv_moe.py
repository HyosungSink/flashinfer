"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import os

os.environ.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")

import pytest
import torch


# ============================================================
# PyTorch Reference Implementation
# ============================================================


def reference_moe_bgmv_shrink(
    x: torch.Tensor,  # [num_tokens, hidden_dim] or [num_pairs, hidden_dim]
    lora_a_weights: list,  # list of [max_loras, num_experts, rank, hidden_dim]
    sorted_token_ids: torch.Tensor,  # [num_pairs]
    expert_ids: torch.Tensor,  # [num_pairs]
    lora_indices: torch.Tensor,  # [num_tokens]
    per_pair_input: bool = False,
) -> torch.Tensor:
    """
    Reference shrink: for each (token, expert) pair, compute x @ lora_a^T.

    Returns: [num_slices, num_pairs, rank]
    """
    num_slices = len(lora_a_weights)
    num_pairs = sorted_token_ids.size(0)
    num_tokens = lora_indices.size(0)
    rank = lora_a_weights[0].size(2)
    device = x.device
    dtype = x.dtype

    y = torch.zeros(num_slices, num_pairs, rank, dtype=dtype, device=device)

    for pair_idx in range(num_pairs):
        token_idx = sorted_token_ids[pair_idx].item()
        if token_idx < 0 or token_idx >= num_tokens:
            continue
        lora_id = lora_indices[token_idx].item()
        if lora_id < 0:
            continue
        expert_id = expert_ids[pair_idx].item()
        x_tok = x[pair_idx if per_pair_input else token_idx]  # [hidden_dim]

        for s in range(num_slices):
            # lora_a shape: [max_loras, num_experts, rank, hidden_dim]
            w_a = lora_a_weights[s][lora_id, expert_id]  # [rank, hidden_dim]
            # y[s, pair, :] = x_tok @ w_a^T
            y[s, pair_idx] = x_tok @ w_a.t()

    return y


def reference_moe_bgmv_expand(
    shrink_out: torch.Tensor,  # [num_slices, num_pairs, rank]
    lora_b_weights: list,  # list of [max_loras, num_experts, feat_out, rank]
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    lora_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """
    Reference expand: for each (token, expert) pair, compute shrink_out @ lora_b^T * topk_weight.

    Returns: [num_tokens, total_feat_out]
    """
    num_slices = len(lora_b_weights)
    num_pairs = sorted_token_ids.size(0)
    device = shrink_out.device

    feat_out_per_slice = [lora_b_weights[s].size(2) for s in range(num_slices)]
    total_feat_out = sum(feat_out_per_slice)

    y = torch.zeros(num_tokens, total_feat_out, dtype=torch.float32, device=device)

    for pair_idx in range(num_pairs):
        token_idx = sorted_token_ids[pair_idx].item()
        if token_idx < 0 or token_idx >= num_tokens:
            continue
        lora_id = lora_indices[token_idx].item()
        if lora_id < 0:
            continue
        expert_id = expert_ids[pair_idx].item()
        topk_w = topk_weights[pair_idx].item()

        col_offset = 0
        for s in range(num_slices):
            # lora_b shape: [max_loras, num_experts, feat_out, rank]
            w_b = lora_b_weights[s][lora_id, expert_id]  # [feat_out, rank]
            x_s = shrink_out[s, pair_idx]  # [rank]
            # y[token, col_offset:col_offset+feat_out] += topk_w * (x_s @ w_b^T)
            y[token_idx, col_offset : col_offset + feat_out_per_slice[s]] += topk_w * (
                x_s @ w_b.t()
            )
            col_offset += feat_out_per_slice[s]

    return y


def reference_bgmv_moe(
    x: torch.Tensor,
    lora_a_weights: list,
    lora_b_weights: list,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    lora_indices: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Full reference: shrink + expand."""
    shrink_out = reference_moe_bgmv_shrink(
        x, lora_a_weights, sorted_token_ids, expert_ids, lora_indices
    )
    y = reference_moe_bgmv_expand(
        shrink_out,
        lora_b_weights,
        sorted_token_ids,
        expert_ids,
        lora_indices,
        topk_weights,
        x.size(0),
    )
    return y


# ============================================================
# Test Fixtures
# ============================================================


def generate_test_data(
    num_tokens: int,
    hidden_size: int,
    rank: int,
    num_experts: int,
    top_k: int,
    num_loras: int,
    num_slices: int,
    dtype: torch.dtype,
    device: str = "cuda",
):
    """Generate random test data for BGMV MoE kernels."""
    # Input activations
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device) * 0.1

    # LoRA weights: [max_loras, num_experts, rank, hidden_dim] for A
    #               [max_loras, num_experts, feat_out, rank] for B
    max_loras = num_loras
    feat_out = hidden_size  # For simplicity, same as hidden_size

    lora_a_weights = [
        torch.randn(
            max_loras, num_experts, rank, hidden_size, dtype=dtype, device=device
        )
        * 0.01
        for _ in range(num_slices)
    ]
    lora_b_weights = [
        torch.randn(max_loras, num_experts, feat_out, rank, dtype=dtype, device=device)
        * 0.01
        for _ in range(num_slices)
    ]

    # Routing: each token is routed to top_k experts
    # sorted_token_ids: flattened token indices (repeated for each expert)
    # expert_ids: which expert each pair goes to
    num_pairs = num_tokens * top_k

    # Simple routing: token i goes to experts [i*top_k % num_experts, ...]
    sorted_token_ids = torch.arange(
        num_tokens, device=device, dtype=torch.int64
    ).repeat_interleave(top_k)
    expert_ids = torch.randint(
        0, num_experts, (num_pairs,), device=device, dtype=torch.int64
    )
    topk_weights = (
        torch.softmax(torch.randn(num_tokens, top_k, device=device), dim=-1)
        .view(-1)
        .to(torch.float32)
    )

    # LoRA indices: assign each token a random LoRA adapter (some may be -1 = no LoRA)
    lora_indices = torch.randint(
        -1, max_loras, (num_tokens,), device=device, dtype=torch.int64
    )
    # Ensure at least some tokens have valid LoRA
    lora_indices[: num_tokens // 2] = torch.randint(
        0, max_loras, (num_tokens // 2,), device=device, dtype=torch.int64
    )

    return {
        "x": x,
        "lora_a_weights": lora_a_weights,
        "lora_b_weights": lora_b_weights,
        "sorted_token_ids": sorted_token_ids,
        "expert_ids": expert_ids,
        "topk_weights": topk_weights,
        "lora_indices": lora_indices,
        "num_experts": num_experts,
        "num_pairs": num_pairs,
        "rank": rank,
        "num_slices": num_slices,
        "feat_out": hidden_size,
    }


# ============================================================
# Tests
# ============================================================

# BGMV MoE kernels are validated on Hopper (SM90), datacenter Blackwell/Rubin
# (SM100/103/107), and SM120 (RTX PRO 6000 Blackwell / RTX 5090).
_SUPPORTED_SM = {90, 100, 103, 107, 120}


def _skip_if_unsupported_sm():
    """Skip test if current GPU SM version is not in the supported set."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    capability = torch.cuda.get_device_capability()
    sm = capability[0] * 10 + capability[1]
    if sm not in _SUPPORTED_SM:
        pytest.skip(
            f"BGMV MoE kernel not validated on SM{sm} "
            f"(device: {torch.cuda.get_device_name()}). "
            f"Supported: {sorted(_SUPPORTED_SM)}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestBgmvMoeShrink:
    """Test the shrink kernel against reference."""

    def setup_method(self):
        _skip_if_unsupported_sm()

    @pytest.mark.parametrize("num_tokens", [1, 4, 32])
    @pytest.mark.parametrize("hidden_size", [768, 2048])
    @pytest.mark.parametrize("rank", [16, 32])
    @pytest.mark.parametrize("num_experts", [8, 64])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_shrink_correctness(
        self, num_tokens, hidden_size, rank, num_experts, dtype
    ):
        from flashinfer.fused_moe.bgmv_moe import bgmv_moe_shrink, fill_w_ptr

        top_k = 2
        num_loras = 4
        num_slices = 1

        data = generate_test_data(
            num_tokens,
            hidden_size,
            rank,
            num_experts,
            top_k,
            num_loras,
            num_slices,
            dtype,
        )

        # Reference
        ref_out = reference_moe_bgmv_shrink(
            data["x"],
            data["lora_a_weights"],
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
        )

        # CUDA kernel
        num_pairs = data["num_pairs"]
        w_ptr = torch.zeros(num_slices, num_experts, dtype=torch.int64, device="cuda")
        lora_stride = fill_w_ptr(w_ptr, data["lora_a_weights"][0], num_experts, 0)

        cuda_out = torch.zeros(num_slices, num_pairs, rank, dtype=dtype, device="cuda")
        bgmv_moe_shrink(
            cuda_out,
            data["x"],
            w_ptr,
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
            lora_stride,
        )

        # Compare
        torch.testing.assert_close(
            cuda_out.float(),
            ref_out.float(),
            atol=1e-2,
            rtol=1e-2,
            msg=f"Shrink mismatch: tokens={num_tokens}, hidden={hidden_size}, "
            f"rank={rank}, experts={num_experts}, dtype={dtype}",
        )

    @pytest.mark.parametrize("num_tokens", [1, 4, 32])
    @pytest.mark.parametrize("hidden_size", [768, 2048])
    @pytest.mark.parametrize("rank", [16, 32])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_shrink_correctness_multislice(self, num_tokens, hidden_size, rank, dtype):
        """num_slices=2 (gate_up packing). Exercises the kernel's blockIdx.z / grid-z
        slice path, which the num_slices=1 tests above do not cover. num_pairs in {2, 8}
        hit the decode path; 64 hits the prefill path."""
        from flashinfer.fused_moe.bgmv_moe import bgmv_moe_shrink, fill_w_ptr

        top_k = 2
        num_loras = 4
        num_slices = 2
        num_experts = 64

        data = generate_test_data(
            num_tokens,
            hidden_size,
            rank,
            num_experts,
            top_k,
            num_loras,
            num_slices,
            dtype,
        )

        ref_out = reference_moe_bgmv_shrink(
            data["x"],
            data["lora_a_weights"],
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
        )

        num_pairs = data["num_pairs"]
        w_ptr = torch.zeros(num_slices, num_experts, dtype=torch.int64, device="cuda")
        lora_stride = 0
        for s_idx in range(num_slices):
            lora_stride = fill_w_ptr(
                w_ptr, data["lora_a_weights"][s_idx], num_experts, s_idx
            )

        cuda_out = torch.zeros(num_slices, num_pairs, rank, dtype=dtype, device="cuda")
        bgmv_moe_shrink(
            cuda_out,
            data["x"],
            w_ptr,
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
            lora_stride,
        )

        torch.testing.assert_close(
            cuda_out.float(),
            ref_out.float(),
            atol=1e-2,
            rtol=1e-2,
            msg=f"Multi-slice shrink mismatch: tokens={num_tokens}, "
            f"hidden={hidden_size}, rank={rank}, slices={num_slices}, dtype={dtype}",
        )

    @staticmethod
    def _assert_shrink_matches_reference(
        x: torch.Tensor,
        lora_a_weights: list,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        lora_indices: torch.Tensor,
        num_experts: int,
        rank: int,
        dtype: torch.dtype,
        *,
        per_pair_input: bool,
        atol: float = 1e-2,
        rtol: float = 1e-2,
        require_nonzero: bool = True,
    ) -> None:
        from flashinfer.fused_moe.bgmv_moe import bgmv_moe_shrink, fill_w_ptr

        num_slices = len(lora_a_weights)
        num_pairs = sorted_token_ids.size(0)
        ref_out = reference_moe_bgmv_shrink(
            x,
            lora_a_weights,
            sorted_token_ids,
            expert_ids,
            lora_indices,
            per_pair_input=per_pair_input,
        )
        if require_nonzero:
            assert ref_out.abs().max().item() > 0.0

        w_ptr = torch.zeros(num_slices, num_experts, dtype=torch.int64, device="cuda")
        lora_stride = 0
        for s_idx in range(num_slices):
            lora_stride = fill_w_ptr(w_ptr, lora_a_weights[s_idx], num_experts, s_idx)

        cuda_out = torch.zeros(num_slices, num_pairs, rank, dtype=dtype, device="cuda")
        bgmv_moe_shrink(
            cuda_out,
            x,
            w_ptr,
            sorted_token_ids,
            expert_ids,
            lora_indices,
            lora_stride,
            per_pair_input=per_pair_input,
        )

        torch.testing.assert_close(
            cuda_out.float(),
            ref_out.float(),
            atol=atol,
            rtol=rtol,
        )

    @pytest.mark.parametrize("num_tokens", [1, 4, 16])
    @pytest.mark.parametrize("hidden_size", [384, 1344, 2048])
    @pytest.mark.parametrize("rank", [16, 32])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_shrink_per_pair_input_decode(self, num_tokens, hidden_size, rank, dtype):
        """Regression test for per_pair_input=True in decode regime (num_pairs <= 32).

        Covers feat_in % 256 == 0 (2048 -> 221,696B decode smem),
        feat_in % 128 == 0 (384 -> 111,104B decode smem), and
        feat_in % 64 == 0 (1344 -> 55,808B decode smem), ensuring GPUs with
        smaller opt-in shared memory limits (e.g. SM120 at 101,376B) fall back
        cleanly instead of failing kernel launch.
        """
        torch.manual_seed(42)
        top_k, num_experts, num_loras, num_slices = 2, 8, 4, 1
        data = generate_test_data(
            num_tokens,
            hidden_size,
            rank,
            num_experts,
            top_k,
            num_loras,
            num_slices,
            dtype,
        )
        # Deterministically assign active LoRA IDs across non-zero row offsets.
        data["lora_indices"] = (
            torch.arange(num_tokens, device="cuda", dtype=torch.int64) % num_loras
        )
        x_per_pair = (
            torch.randn(data["num_pairs"], hidden_size, dtype=dtype, device="cuda")
            * 0.1
        )
        self._assert_shrink_matches_reference(
            x_per_pair,
            data["lora_a_weights"],
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
            num_experts,
            rank,
            dtype,
            per_pair_input=True,
        )

    @pytest.mark.parametrize("num_pairs", [1, 33])
    @pytest.mark.parametrize("hidden_size", [8192, 16384])
    @pytest.mark.parametrize("rank", [8, 64])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_shrink_per_pair_input_large_pow2_hidden(
        self, num_pairs, hidden_size, rank, dtype
    ):
        """Regression test for power-of-2 feat_in >= 8192 with per_pair_input=True.

        Exercises both decode (num_pairs=1) and prefill (num_pairs=33) across
        16-bit dtypes and rank={8, 64}, guarding against ptxas 64-bit pointer
        truncation on large power-of-2 row strides (feat_in * sizeof(T) >= 2^14).
        """
        torch.manual_seed(43)
        top_k, num_experts, num_loras, num_slices = 1, 8, 4, 1
        data = generate_test_data(
            num_pairs,
            hidden_size,
            rank,
            num_experts,
            top_k,
            num_loras,
            num_slices,
            dtype,
        )
        # Deterministic active adapter (non-zero when num_pairs > 1, valid ID=1 for single pair).
        data["lora_indices"] = (
            torch.arange(num_pairs, device="cuda", dtype=torch.int64) + 1
        ) % num_loras
        x_per_pair = (
            torch.randn(num_pairs, hidden_size, dtype=dtype, device="cuda") * 0.1
        )
        self._assert_shrink_matches_reference(
            x_per_pair,
            data["lora_a_weights"],
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
            num_experts,
            rank,
            dtype,
            per_pair_input=True,
            atol=2e-2,
            rtol=2e-2,
        )

    @pytest.mark.parametrize("hidden_size", [8192, 16384])
    @pytest.mark.parametrize("per_pair_input", [False, True])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_shrink_large_pow2_topk_sliced_prefill(
        self, hidden_size, per_pair_input, dtype
    ):
        """Large power-of-2 widths with top_k > 1 across pre-fill sliced paths."""
        torch.manual_seed(44)
        num_tokens, top_k, rank, num_experts, num_loras, num_slices = 20, 2, 16, 8, 4, 1
        data = generate_test_data(
            num_tokens,
            hidden_size,
            rank,
            num_experts,
            top_k,
            num_loras,
            num_slices,
            dtype,
        )
        data["lora_indices"] = (
            torch.arange(num_tokens, device="cuda", dtype=torch.int64) % num_loras
        )
        x = (
            torch.randn(data["num_pairs"], hidden_size, dtype=dtype, device="cuda")
            * 0.1
            if per_pair_input
            else data["x"]
        )
        self._assert_shrink_matches_reference(
            x,
            data["lora_a_weights"],
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
            num_experts,
            rank,
            dtype,
            per_pair_input=per_pair_input,
            atol=2e-2,
            rtol=2e-2,
        )

    @pytest.mark.parametrize("hidden_size", [384, 8192])
    def test_shrink_per_pair_input_invalid_and_inactive_indices(self, hidden_size):
        """Negative/out-of-range sorted_token_ids and lora_indices=-1 must be zero."""
        from flashinfer.fused_moe.bgmv_moe import bgmv_moe_shrink, fill_w_ptr

        torch.manual_seed(45)
        num_tokens, rank, num_experts, num_loras = 4, 16, 8, 4
        dtype = torch.bfloat16
        lora_a = [
            torch.randn(
                num_loras, num_experts, rank, hidden_size, dtype=dtype, device="cuda"
            )
            * 0.02
        ]
        # Pairs 0,1,4 are skipped (token -1, OOB token 4, and token 0 with lora_id=-1);
        # pairs 2,3,5,6,7 are active at non-zero row offsets.
        sorted_token_ids = torch.tensor(
            [-1, num_tokens, 1, 2, 0, 3, 2, 1], device="cuda", dtype=torch.int64
        )
        num_pairs = sorted_token_ids.size(0)
        expert_ids = torch.tensor(
            [0, 1, 2, 3, 4, 5, 6, 7], device="cuda", dtype=torch.int64
        )
        lora_indices = torch.tensor([-1, 0, 2, 3], device="cuda", dtype=torch.int64)
        x_per_pair = (
            torch.randn(num_pairs, hidden_size, dtype=dtype, device="cuda") * 0.1
        )

        ref_out = reference_moe_bgmv_shrink(
            x_per_pair,
            lora_a,
            sorted_token_ids,
            expert_ids,
            lora_indices,
            per_pair_input=True,
        )
        w_ptr = torch.zeros(1, num_experts, dtype=torch.int64, device="cuda")
        stride = fill_w_ptr(w_ptr, lora_a[0], num_experts, 0)
        cuda_out = torch.zeros(1, num_pairs, rank, dtype=dtype, device="cuda")
        bgmv_moe_shrink(
            cuda_out,
            x_per_pair,
            w_ptr,
            sorted_token_ids,
            expert_ids,
            lora_indices,
            stride,
            per_pair_input=True,
        )

        torch.testing.assert_close(
            cuda_out.float(), ref_out.float(), atol=2e-2, rtol=2e-2
        )
        for skipped_idx in (0, 1, 4):
            assert torch.all(cuda_out[0, skipped_idx] == 0)
        for active_idx in (2, 3, 5, 6, 7):
            assert cuda_out[0, active_idx].abs().max().item() > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestBgmvMoeExpand:
    """Test the expand kernel against reference."""

    def setup_method(self):
        _skip_if_unsupported_sm()

    @pytest.mark.parametrize("num_tokens", [1, 4, 32])
    @pytest.mark.parametrize("hidden_size", [768, 2048])
    @pytest.mark.parametrize("rank", [16, 32])
    @pytest.mark.parametrize("num_experts", [8, 64])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_expand_correctness(
        self, num_tokens, hidden_size, rank, num_experts, dtype
    ):
        from flashinfer.fused_moe.bgmv_moe import bgmv_moe_expand, fill_w_ptr

        top_k = 2
        num_loras = 4
        num_slices = 1

        data = generate_test_data(
            num_tokens,
            hidden_size,
            rank,
            num_experts,
            top_k,
            num_loras,
            num_slices,
            dtype,
        )

        # Generate shrink output (use reference for isolation)
        shrink_out = reference_moe_bgmv_shrink(
            data["x"],
            data["lora_a_weights"],
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
        )

        # Reference expand
        ref_out = reference_moe_bgmv_expand(
            shrink_out,
            data["lora_b_weights"],
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
            data["topk_weights"],
            num_tokens,
        )

        # CUDA kernel
        w_ptr = torch.zeros(num_slices, num_experts, dtype=torch.int64, device="cuda")
        lora_stride = fill_w_ptr(w_ptr, data["lora_b_weights"][0], num_experts, 0)

        slice_start_loc = torch.zeros(num_slices, dtype=torch.int64, device="cuda")
        feat_out = hidden_size
        output_slices = [feat_out] * num_slices

        cuda_out = torch.zeros(num_tokens, feat_out, dtype=torch.float32, device="cuda")
        bgmv_moe_expand(
            cuda_out,
            shrink_out,
            w_ptr,
            data["sorted_token_ids"],
            data["expert_ids"],
            data["topk_weights"],
            data["lora_indices"],
            slice_start_loc,
            output_slices,
            lora_stride,
        )

        # Compare
        torch.testing.assert_close(
            cuda_out,
            ref_out,
            atol=1e-2,
            rtol=1e-2,
            msg=f"Expand mismatch: tokens={num_tokens}, hidden={hidden_size}, "
            f"rank={rank}, experts={num_experts}, dtype={dtype}",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestBgmvMoeEndToEnd:
    """End-to-end test: shrink + expand combined."""

    def setup_method(self):
        _skip_if_unsupported_sm()

    @pytest.mark.parametrize("num_tokens", [1, 8, 32])
    @pytest.mark.parametrize("hidden_size", [768, 2048])
    @pytest.mark.parametrize("rank", [16, 32])
    @pytest.mark.parametrize("num_experts", [8, 64])
    @pytest.mark.parametrize("top_k", [2])
    @pytest.mark.parametrize("dtype", [torch.bfloat16])
    def test_end_to_end(self, num_tokens, hidden_size, rank, num_experts, top_k, dtype):
        from flashinfer.fused_moe.bgmv_moe import bgmv_moe

        num_loras = 4
        num_slices = 1

        data = generate_test_data(
            num_tokens,
            hidden_size,
            rank,
            num_experts,
            top_k,
            num_loras,
            num_slices,
            dtype,
        )

        # Reference
        ref_out = reference_bgmv_moe(
            data["x"],
            data["lora_a_weights"],
            data["lora_b_weights"],
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
            data["topk_weights"],
        )

        # CUDA kernel (high-level API)
        cuda_out = bgmv_moe(
            data["x"],
            data["lora_a_weights"],
            data["lora_b_weights"],
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
            data["topk_weights"],
            num_experts,
        )

        # Compare
        torch.testing.assert_close(
            cuda_out.float(),
            ref_out.float(),
            atol=5e-2,
            rtol=5e-2,
            msg=f"E2E mismatch: tokens={num_tokens}, hidden={hidden_size}, "
            f"rank={rank}, experts={num_experts}, top_k={top_k}",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestBgmvMoeEdgeCases:
    """Edge case tests."""

    def setup_method(self):
        _skip_if_unsupported_sm()

    def test_all_tokens_no_lora(self):
        """All tokens have lora_id=-1, output should be zero."""
        from flashinfer.fused_moe.bgmv_moe import bgmv_moe

        num_tokens, hidden_size, rank, num_experts, top_k = 16, 768, 16, 8, 2
        dtype = torch.bfloat16
        num_loras = 4
        num_slices = 1

        data = generate_test_data(
            num_tokens,
            hidden_size,
            rank,
            num_experts,
            top_k,
            num_loras,
            num_slices,
            dtype,
        )
        # Set all lora_indices to -1
        data["lora_indices"].fill_(-1)

        out = bgmv_moe(
            data["x"],
            data["lora_a_weights"],
            data["lora_b_weights"],
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
            data["topk_weights"],
            num_experts,
        )

        assert torch.all(out == 0), "Output should be zero when no LoRA is active"

    def test_single_token_single_expert(self):
        """Minimal case: 1 token, 1 expert, 1 LoRA."""
        from flashinfer.fused_moe.bgmv_moe import bgmv_moe

        num_tokens, hidden_size, rank, num_experts, top_k = 1, 768, 8, 1, 1
        dtype = torch.bfloat16
        num_loras = 1
        num_slices = 1

        data = generate_test_data(
            num_tokens,
            hidden_size,
            rank,
            num_experts,
            top_k,
            num_loras,
            num_slices,
            dtype,
        )
        data["lora_indices"][0] = 0  # Ensure valid LoRA

        ref_out = reference_bgmv_moe(
            data["x"],
            data["lora_a_weights"],
            data["lora_b_weights"],
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
            data["topk_weights"],
        )

        cuda_out = bgmv_moe(
            data["x"],
            data["lora_a_weights"],
            data["lora_b_weights"],
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
            data["topk_weights"],
            num_experts,
        )

        torch.testing.assert_close(
            cuda_out.float(), ref_out.float(), atol=1e-2, rtol=1e-2
        )

    def test_multi_slice_w13(self):
        """Test with 2 slices (simulating gate+up projection)."""
        from flashinfer.fused_moe.bgmv_moe import bgmv_moe

        num_tokens, hidden_size, rank, num_experts, top_k = 8, 2048, 16, 8, 2
        dtype = torch.bfloat16
        num_loras = 4
        num_slices = 2

        data = generate_test_data(
            num_tokens,
            hidden_size,
            rank,
            num_experts,
            top_k,
            num_loras,
            num_slices,
            dtype,
        )

        ref_out = reference_bgmv_moe(
            data["x"],
            data["lora_a_weights"],
            data["lora_b_weights"],
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
            data["topk_weights"],
        )

        cuda_out = bgmv_moe(
            data["x"],
            data["lora_a_weights"],
            data["lora_b_weights"],
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
            data["topk_weights"],
            num_experts,
        )

        torch.testing.assert_close(
            cuda_out.float(), ref_out.float(), atol=5e-2, rtol=5e-2
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestBgmvMoeStreams:
    """The kernels must launch on the caller's current stream: a side stream
    must order correctly and CUDA Graph capture must record both kernels."""

    def setup_method(self):
        _skip_if_unsupported_sm()

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("num_tokens", [4, 64])
    def test_graph_capture_and_side_stream_match_eager(self, dtype, num_tokens):
        from flashinfer.fused_moe.bgmv_moe import (
            bgmv_moe,
            bgmv_moe_expand,
            bgmv_moe_shrink,
            fill_w_ptr,
        )

        hidden_size, rank, num_experts, top_k, num_loras = 768, 16, 8, 2, 4
        data = generate_test_data(
            num_tokens, hidden_size, rank, num_experts, top_k, num_loras, 1, dtype
        )
        data["lora_indices"].fill_(0)
        args = (
            data["x"],
            data["lora_a_weights"],
            data["lora_b_weights"],
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
            data["topk_weights"],
            num_experts,
        )
        eager = bgmv_moe(*args).float()
        torch.cuda.synchronize()
        assert bool((eager.abs().amax(dim=1) > 0).all()), "every token has a LoRA"

        # Eager on a side stream must observe the same ordering guarantees.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            on_side = bgmv_moe(*args).float()
        side.synchronize()
        torch.testing.assert_close(on_side, eager, atol=1e-3, rtol=1e-2)

        # The pointer tables live outside the capture, but `fill_w_ptr` writes
        # them with small device kernels on the current (default) stream. The
        # zero-fills and the two kernels are what a prepared pipeline records.
        device = data["x"].device
        w_ptr_a = torch.zeros(1, num_experts, dtype=torch.int64, device=device)
        w_ptr_b = torch.zeros(1, num_experts, dtype=torch.int64, device=device)
        stride_a = fill_w_ptr(w_ptr_a, data["lora_a_weights"][0], num_experts, 0)
        stride_b = fill_w_ptr(w_ptr_b, data["lora_b_weights"][0], num_experts, 0)
        slice_start_loc = torch.zeros(1, dtype=torch.int64, device=device)
        shrink_out = torch.empty(1, data["num_pairs"], rank, dtype=dtype, device=device)
        y_accum = torch.empty(
            num_tokens, hidden_size, dtype=torch.float32, device=device
        )

        def pipeline():
            shrink_out.zero_()
            y_accum.zero_()
            bgmv_moe_shrink(
                shrink_out,
                data["x"],
                w_ptr_a,
                data["sorted_token_ids"],
                data["expert_ids"],
                data["lora_indices"],
                stride_a,
            )
            bgmv_moe_expand(
                y_accum,
                shrink_out,
                w_ptr_b,
                data["sorted_token_ids"],
                data["expert_ids"],
                data["topk_weights"],
                data["lora_indices"],
                slice_start_loc,
                [hidden_size],
                stride_b,
            )

        graph = torch.cuda.CUDAGraph()
        # `side` is a non-blocking stream: order it behind the pointer-table
        # writes issued on the default stream above, or the warm-up shrink
        # kernel can read a not-yet-written (zero) weight pointer and fault.
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            pipeline()  # warm the JIT module outside capture
            side.synchronize()
            with torch.cuda.graph(graph, stream=side):
                pipeline()
        y_accum.fill_(float("nan"))
        shrink_out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(y_accum, eager, atol=1e-3, rtol=1e-2)

    @pytest.mark.parametrize("hidden_size", [384, 1344, 2048])
    def test_graph_capture_per_pair_input_decode(self, hidden_size):
        """CUDA Graph capture and in-place-updated replay for per_pair_input=True decode.

        Includes hidden_size=1344 (55,808B opt-in cudaFuncSetAttribute) alongside
        fallback widths (384, 2048) on SM120.
        """
        from flashinfer.fused_moe.bgmv_moe import bgmv_moe_shrink, fill_w_ptr

        torch.manual_seed(46)
        num_tokens, rank, num_experts, top_k, num_loras = 4, 16, 8, 2, 4
        dtype = torch.bfloat16
        data = generate_test_data(
            num_tokens, hidden_size, rank, num_experts, top_k, num_loras, 1, dtype
        )
        data["lora_indices"] = (
            torch.arange(num_tokens, device="cuda", dtype=torch.int64) % num_loras
        )
        num_pairs = data["num_pairs"]
        x_per_pair = (
            torch.randn(num_pairs, hidden_size, dtype=dtype, device="cuda") * 0.1
        )
        w_ptr_a = torch.zeros(1, num_experts, dtype=torch.int64, device="cuda")
        stride_a = fill_w_ptr(w_ptr_a, data["lora_a_weights"][0], num_experts, 0)
        eager_out = torch.zeros(1, num_pairs, rank, dtype=dtype, device="cuda")
        bgmv_moe_shrink(
            eager_out,
            x_per_pair,
            w_ptr_a,
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
            stride_a,
            per_pair_input=True,
        )
        torch.cuda.synchronize()
        assert eager_out.abs().max().item() > 0.0

        graph_out = torch.empty(1, num_pairs, rank, dtype=dtype, device="cuda")
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(side):
            graph_out.zero_()
            bgmv_moe_shrink(
                graph_out,
                x_per_pair,
                w_ptr_a,
                data["sorted_token_ids"],
                data["expert_ids"],
                data["lora_indices"],
                stride_a,
                per_pair_input=True,
            )
            side.synchronize()
            with torch.cuda.graph(graph, stream=side):
                graph_out.zero_()
                bgmv_moe_shrink(
                    graph_out,
                    x_per_pair,
                    w_ptr_a,
                    data["sorted_token_ids"],
                    data["expert_ids"],
                    data["lora_indices"],
                    stride_a,
                    per_pair_input=True,
                )
        graph_out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            graph_out.float(), eager_out.float(), atol=1e-2, rtol=1e-2
        )

        # Update input tensor in place and replay to verify graph reads updated storage.
        x_per_pair.copy_(
            torch.randn(num_pairs, hidden_size, dtype=dtype, device="cuda") * 0.1
        )
        ref_updated = reference_moe_bgmv_shrink(
            x_per_pair,
            data["lora_a_weights"],
            data["sorted_token_ids"],
            data["expert_ids"],
            data["lora_indices"],
            per_pair_input=True,
        )
        graph_out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            graph_out.float(), ref_updated.float(), atol=1e-2, rtol=1e-2
        )
        assert not torch.allclose(graph_out.float(), eager_out.float())
