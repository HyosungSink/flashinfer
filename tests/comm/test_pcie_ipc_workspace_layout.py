"""The workspace's byte count, checked against an independent restatement.

The arithmetic is restated rather than imported: deriving the expectation from
the function under test would make this vacuous, and nothing else in the suite
notices a layout that is correct but wasteful -- an oversized copy-engine
region still produces the right answer on every collective.

Single process, one GPU: workspace_size() accounts for the current device's
optional memory-operation flags and needs no collective.
"""

from __future__ import annotations

import pytest
import torch

from flashinfer.comm.pcie_ipc_ar import get_pcie_ipc_comm_module
from flashinfer.comm.pcie_ipc_policy import IpcVariant


def _align128(n: int) -> int:
    return (n + 127) & ~127


def _has_memop_region(world_size: int) -> bool:
    return world_size in (4, 8) and torch.cuda.get_device_capability() == (12, 0)


def _expected_binary_flag_bytes(world_size: int) -> int:
    # SM120 TP4/TP8 append one cache-line-separated flag per flat-ring step.
    return 2 * (world_size - 1) * 128 if _has_memop_region(world_size) else 0


def _expected_piped_bytes(world_size: int, max_payload: int) -> int:
    # Then the pipelined ring: a flag per step and piece, and a landing slot per
    # step sized for twice the even share plus a pack of rounding.
    if not _has_memop_region(world_size):
        return 0
    steps = 2 * (world_size - 1)
    slot = _align128(2 * max_payload // world_size + 16)
    return steps * 4 * 128 + steps * slot


def _expected_total(
    world_size: int, max_numel: int, elem_size: int, max_blocks: int
) -> int:
    """Independent restatement of the base layout and optional binary flags."""
    k_signal_phases, k_regions, k_ce_pieces, k_ce_stride = 8, 2, 4, 128

    signal_slots = (
        max_blocks  # epoch
        + k_signal_phases * max_blocks * world_size  # barrier phases
        + max_blocks  # barrier flags
        + 2 * k_regions  # {epoch, arrival} per region
    )
    signal_bytes = _align128(4 * signal_slots)
    max_payload = _align128(max_numel * elem_size)
    scratch_bytes = _align128(2 * world_size * max_payload)

    ce_slots = 2 * (world_size - 1) * k_ce_pieces + 2
    ce_flag_bytes = _align128(ce_slots * k_ce_stride)
    ce_counter_bytes = _align128(2 * ce_slots * 4)
    flat = 2 * (world_size - 1) * _align128(max_payload // world_size)
    island = 7 * _align128(max_payload // 4) if world_size == 8 else 0
    ce_scratch_bytes = max(flat, island)

    return (
        signal_bytes
        + 2 * scratch_bytes
        + ce_flag_bytes
        + ce_counter_bytes
        + ce_scratch_bytes
        + _expected_binary_flag_bytes(world_size)
        + _expected_piped_bytes(world_size, max_payload)
    )


@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("max_numel", [8 * 1024, 128 * 6144, 8192 * 6144])
def test_workspace_size_matches_the_documented_layout(
    world_size: int, max_numel: int
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU to load the module")
    module = get_pcie_ipc_comm_module()
    got = module.workspace_size(world_size, max_numel, 2, 128)
    assert got == _expected_total(world_size, max_numel, 2, 128)


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_the_copy_engine_region_stays_proportional_to_the_payload(
    world_size: int,
) -> None:
    """The ring stages 2*(N-1) shards of payload/N, i.e. 2*(N-1)/N of the payload.

    Pinned by name because the failure is silent: a copy-engine region sized
    like an SM region (2 x 2 x N x payload) runs correctly and wastes gigabytes.
    At world_size 8 with a 96 MiB payload that is 1.5 GiB against 168 MiB.
    """
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU to load the module")
    module = get_pcie_ipc_comm_module()
    max_numel = 8192 * 6144
    payload = _align128(max_numel * 2)

    ce_slots = 2 * (world_size - 1) * 4 + 2
    ce_flag_bytes = _align128(ce_slots * 128)
    ce_counter_bytes = _align128(2 * ce_slots * 4)
    flat = 2 * (world_size - 1) * _align128(payload // world_size)
    island = 7 * _align128(payload // 4) if world_size == 8 else 0
    ce_scratch = max(flat, island)

    # The whole slab includes the SM part, CE regions, and the optional SM120
    # region: binary flags and the pipelined ring's own flags and slots.
    binary_flag_bytes = _expected_binary_flag_bytes(world_size)
    piped_bytes = _expected_piped_bytes(world_size, payload)
    signal_bytes = _align128(4 * (128 + 8 * 128 * world_size + 128 + 4))
    sm_bytes = signal_bytes + 2 * _align128(2 * world_size * payload)
    assert module.workspace_size(world_size, max_numel, 2, 128) == (
        sm_bytes
        + ce_flag_bytes
        + ce_counter_bytes
        + ce_scratch
        + binary_flag_bytes
        + piped_bytes
    )
    # The pipelined ring stages at most twice what the flat ring does.
    if piped_bytes:
        assert piped_bytes < 2 * flat + 64 * 1024 + 2 * (world_size - 1) * 256

    expected_ratio = 2 * (world_size - 1) / world_size
    ratio = ce_scratch / payload
    assert abs(ratio - expected_ratio) < 0.01, (
        f"world_size={world_size}: staging is {ratio:.3f}x the payload, expected "
        f"{expected_ratio:.3f} = 2*(N-1)/N. Anything near 2*world_size means it "
        f"was sized like an SM region."
    )

    # And the flags/counters must stay negligible next to it -- they are a few
    # KiB, and a layout that made them scale with the payload would be wrong in
    # a way the ratio check above cannot see.
    assert ce_flag_bytes + ce_counter_bytes + binary_flag_bytes < 64 * 1024


@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("max_numel,bad_numel", [(8, 16), (8, 64), (72, 80)])
def test_all_reduce_rejects_numel_above_max_numel_within_aligned_payload(
    world_size: int, dtype: torch.dtype, max_numel: int, bad_numel: int
) -> None:
    """align128 padding in max_payload_bytes must not admit numel > max_numel.

    rank_stride_packs in all_reduce() is derived from max_numel, not from the
    128-byte-aligned max_payload_bytes. When max_numel * elem_size is not
    128-byte aligned, a payload with max_numel < numel <= max_payload_bytes // elem_size
    fits inside the padded byte count and must still be rejected before launch.
    """
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU to load the module")
    elem_size = torch.empty((), dtype=dtype).element_size()
    assert bad_numel > max_numel
    assert bad_numel * elem_size <= _align128(max_numel * elem_size)

    module = get_pcie_ipc_comm_module()
    max_blocks = 1
    ws_bytes = module.workspace_size(world_size, max_numel, elem_size, max_blocks)
    slab = torch.empty(ws_bytes, dtype=torch.uint8, device="cuda")
    handle = module.init(
        [slab.data_ptr()] * world_size, 0, max_numel, elem_size, max_blocks
    )
    try:
        inp = torch.empty(bad_numel, dtype=dtype, device="cuda")
        out = torch.empty(bad_numel, dtype=dtype, device="cuda")
        variant = int(IpcVariant.STAGED if world_size == 2 else IpcVariant.STAGED_RING)
        # Pass blocks=0 (validated after the capacity check) so a capacity-check
        # regression fails immediately instead of launching and spinning on
        # aliased peer pointers.
        with pytest.raises(
            RuntimeError, match="payload exceeds the workspace capacity"
        ):
            module.all_reduce(handle, inp, out, 0, 32, variant, False)
    finally:
        module.dispose(handle)


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_workspace_layout_rejects_overflow_and_pack_index_limits(
    world_size: int,
) -> None:
    """Layout sizing and init must reject size_t, int64, pack, and signal overflows."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU to load the module")
    module = get_pcie_ipc_comm_module()
    elem_size = 2
    pack_elems = 16 // elem_size
    max_int_packs = ((1 << 31) - 1) // (2 * world_size)

    # Boundary pack count still fits in int32 across both epochs and in size_t/int64.
    assert (
        module.workspace_size(world_size, max_int_packs * pack_elems, elem_size, 1) > 0
    )

    tiny = torch.empty(16, dtype=torch.uint8, device="cuda")
    ptrs = [tiny.data_ptr()] * world_size

    # Signal-slot int32 limit: (2 + 8 * world_size) * max_blocks + 4 <= INT_MAX.
    max_int_blocks = ((1 << 31) - 1 - 4) // (2 + 8 * world_size)
    assert module.workspace_size(world_size, 8, elem_size, max_int_blocks) > 0

    # Overflow cases: 32-bit epoch/rank pack index limit, align128 size_t wrap,
    # 32-bit signal/scratch_state_offset limit, and max_blocks > INT_MAX truncation.
    bad_configs = [
        ((max_int_packs + 1) * pack_elems, 1),
        ((1 << 63) - pack_elems, 1),
        (8, max_int_blocks + 1),
        (8, (1 << 32) + 1),
    ]
    if world_size == 8:
        bad_configs.append((8, 1 << 25))
    for bad_max_numel, bad_max_blocks in bad_configs:
        with pytest.raises(RuntimeError):
            module.workspace_size(world_size, bad_max_numel, elem_size, bad_max_blocks)
        with pytest.raises(RuntimeError):
            module.init(ptrs, 0, bad_max_numel, elem_size, bad_max_blocks)
