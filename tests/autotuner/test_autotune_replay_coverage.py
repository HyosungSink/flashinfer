# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coverage must distinguish selected defaults from untuned fallback."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from flashinfer import ReplayCoverage, bmm_fp8
from flashinfer.autotune_cache import autotune_v2
from flashinfer.autotuner import AutoTuner, autotune
from flashinfer.gemm import gemm_base
from flashinfer.utils import is_sm12x_supported

from .test_autotune_cache_scope import (
    _CONFIG,
    _GRAPH,
    _OP,
    _choose,
    _load_legacy,
)
from tests.cpu.autotuner.test_tuning_protocol import RecordingProtocol
from .utils import DummyRunner, make_scoped_tuner


@pytest.fixture
def scoped(tmp_path, monkeypatch):
    return make_scoped_tuner(tmp_path, monkeypatch)


def _strict(**kwargs):
    return autotune_v2(
        mode="replay",
        cache_scope="context",
        measurement_policy=_GRAPH,
        strict_replay=True,
        **kwargs,
    )


def _tune(tuner):
    with autotune_v2(cache_scope="context", measurement_policy=_GRAPH):
        return _choose(tuner)


def test_strict_hit_reports_managed_then_memory(scoped):
    tuner, calls = scoped
    assert _tune(tuner) == 2
    tuner.clear_cache()
    calls.clear()
    with _strict() as report:
        assert _choose(tuner) == 2
        assert _choose(tuner) == 2
    assert (report.hits, report.misses, report.skipped) == (2, 0, 0)
    assert [r["source"] for r in report.records] == ["managed", "memory"]
    assert all(r["selected_tactic"] == "2" for r in report.records)
    assert all(r["requested_policy"] == r["stored_policy"] for r in report.records)
    assert not calls
    json.dumps(report.records)


@pytest.mark.parametrize(
    "op", ["fp4_gemm", "mxfp8_gemm", "bf16_gemm", "fp8_gemm", "fp8_gemm_sm12x"]
)
def test_cutlass_replay_requires_the_tuned_output_dtype(scoped, monkeypatch, op):
    tuner, calls = scoped
    # Keep the real runners and cache path, replacing only the CUDA module.
    module = SimpleNamespace(**{op: lambda *args: None, f"{op}_tactic_num": lambda: 3})

    def stub_spec():
        return SimpleNamespace(build_and_load=lambda: module)

    if op == "fp4_gemm":
        runner = gemm_base._create_cutlass_fp4_gemm_module(
            module, op, op
        ).cutlass_fp4_gemm_runner()
    elif op == "mxfp8_gemm":
        runner = gemm_base._create_cutlass_mxfp8_gemm_module(
            module, op, op
        ).cutlass_mxfp8_gemm_runner()
    elif op == "bf16_gemm":
        # Bypass the cached factories so the stub cannot leak into other tests.
        monkeypatch.setattr(gemm_base, "gen_gemm_sm100_module_cutlass_bf16", stub_spec)
        mod = gemm_base.get_gemm_sm100_module_cutlass_bf16.__wrapped__()
        runner = mod.cutlass_bf16_gemm_runner()
    elif op == "fp8_gemm_sm12x":
        sm120_module = SimpleNamespace(
            gemm_fp8_nt_groupwise=lambda *args: None,
            fp8_decode=lambda *args: None,
        )
        monkeypatch.setattr(gemm_base, "get_gemm_sm120_module", lambda: sm120_module)
        monkeypatch.setattr(gemm_base, "_validate_bmm_fp8_scales", lambda *args: None)
        mod = gemm_base.get_gemm_sm120_module_cutlass_fp8.__wrapped__()
        runner = mod.cutlass_fp8_gemm_runner()
    else:
        monkeypatch.setattr(gemm_base, "gen_gemm_sm100_module_cutlass_fp8", stub_spec)
        mod = gemm_base.get_gemm_sm100_module_cutlass_fp8.__wrapped__()
        runner = mod.cutlass_fp8_gemm_runner()

    def choose(dtype):
        x = torch.zeros(16, 16)
        out = torch.empty_like(x, dtype=dtype)
        inputs = [x, x.T, x, x.T]
        if op == "fp4_gemm":
            inputs.extend([None, dtype, out, 16, True, None])
        elif op == "mxfp8_gemm":
            inputs.extend([dtype, out, None])
        elif op == "bf16_gemm":
            inputs = [x, x.T, None, False, out, None]
        elif op == "fp8_gemm_sm12x":
            a = torch.zeros((1, 4, 128), dtype=torch.float8_e4m3fn)
            b = torch.zeros((1, 128, 128), dtype=torch.float8_e4m3fn).mT
            out_sm12x = torch.empty((1, 4, 128), dtype=dtype)
            inputs = [a, b, torch.ones(1), torch.ones(1), out_sm12x, torch.empty(0)]
        else:
            inputs = [x[None], x.T[None], torch.ones(1), torch.ones(1), out[None], None]
        op_name = "fp8_gemm" if op == "fp8_gemm_sm12x" else op
        return tuner.choose_one(op_name, [runner], _CONFIG, inputs)[1]

    expected = 0 if op == "fp8_gemm_sm12x" else 2
    with autotune_v2(cache_scope="context", measurement_policy=_GRAPH):
        assert choose(torch.bfloat16) == expected
    tuner.clear_cache()
    calls.clear()
    with _strict(), pytest.raises(RuntimeError, match="strict replay miss"):
        choose(torch.float16)
    with _strict():
        assert choose(torch.bfloat16) == expected
    assert not calls


def test_cutlass_fp8_sm12x_and_sm10x_do_not_collide_in_shared_store(
    scoped, monkeypatch
):
    tuner, calls = scoped
    sm120_module = SimpleNamespace(
        gemm_fp8_nt_groupwise=lambda *args: None,
        fp8_decode=lambda *args: None,
    )
    sm100_module = SimpleNamespace(
        fp8_gemm=lambda *args: None,
        fp8_gemm_tactic_num=lambda: 3,
    )
    monkeypatch.setattr(gemm_base, "get_gemm_sm120_module", lambda: sm120_module)
    monkeypatch.setattr(gemm_base, "_validate_bmm_fp8_scales", lambda *args: None)
    monkeypatch.setattr(
        gemm_base,
        "gen_gemm_sm100_module_cutlass_fp8",
        lambda: SimpleNamespace(build_and_load=lambda: sm100_module),
    )
    sm12x_runner = gemm_base.get_gemm_sm120_module_cutlass_fp8.__wrapped__().cutlass_fp8_gemm_runner()
    sm10x_runner = gemm_base.get_gemm_sm100_module_cutlass_fp8.__wrapped__().cutlass_fp8_gemm_runner()

    a = torch.zeros((1, 4, 128), dtype=torch.float8_e4m3fn)
    b = torch.zeros((1, 128, 128), dtype=torch.float8_e4m3fn).mT
    out = torch.empty((1, 4, 128), dtype=torch.bfloat16)
    inputs = [a, b, torch.ones(1), torch.ones(1), out, torch.empty(0)]

    with autotune_v2(cache_scope="context", measurement_policy=_GRAPH):
        assert tuner.choose_one("fp8_gemm", [sm12x_runner], _CONFIG, inputs)[1] == 0

    calls.clear()
    # Both warm in-memory and managed-store strict replay must reject SM10x.
    with _strict(), pytest.raises(RuntimeError, match="strict replay miss"):
        tuner.choose_one("fp8_gemm", [sm10x_runner], _CONFIG, inputs)
    tuner.clear_cache()
    with _strict(), pytest.raises(RuntimeError, match="strict replay miss"):
        tuner.choose_one("fp8_gemm", [sm10x_runner], _CONFIG, inputs)

    with autotune_v2(cache_scope="context", measurement_policy=_GRAPH):
        assert tuner.choose_one("fp8_gemm", [sm10x_runner], _CONFIG, inputs)[1] == 2

    tuner.clear_cache()
    calls.clear()
    with _strict():
        assert tuner.choose_one("fp8_gemm", [sm12x_runner], _CONFIG, inputs)[1] == 0
        assert tuner.choose_one("fp8_gemm", [sm10x_runner], _CONFIG, inputs)[1] == 2
    assert not calls


def test_cutedsl_fp8_replay_requires_tuned_dtypes(scoped, monkeypatch):
    pytest.importorskip("cutlass")
    from flashinfer.gemm.kernels import bmm_fp8_wrapper

    tuner, calls = scoped
    monkeypatch.setattr(
        bmm_fp8_wrapper, "get_valid_sm107_configs", lambda *args: (0, 1, 2)
    )
    monkeypatch.setattr(
        bmm_fp8_wrapper, "bmm_fp8_cute_dsl", lambda *args, **kwargs: None
    )
    runner = gemm_base._cute_dsl_fp8_gemm_runner()

    def choose(in_dtype, out_dtype):
        a = torch.zeros((1, 256, 128), dtype=in_dtype)
        b = torch.zeros((1, 256, 128), dtype=in_dtype).mT
        out = torch.empty((1, 256, 256), dtype=out_dtype)
        inputs = [a, b, torch.ones(1), torch.ones(1), out, torch.empty(0)]
        return tuner.choose_one("fp8_gemm", [runner], _CONFIG, inputs)[1]

    with autotune_v2(cache_scope="context", measurement_policy=_GRAPH):
        assert choose(torch.float8_e4m3fn, torch.bfloat16) == 2
    tuner.clear_cache()
    calls.clear()
    with _strict(), pytest.raises(RuntimeError, match="strict replay miss"):
        choose(torch.float8_e4m3fn, torch.float16)
    with _strict(), pytest.raises(RuntimeError, match="strict replay miss"):
        choose(torch.float8_e5m2, torch.bfloat16)
    with _strict():
        assert choose(torch.float8_e4m3fn, torch.bfloat16) == 2
    assert not calls


def test_tgv_gemm_replay_requires_tuned_pdl(scoped, monkeypatch):
    tuner, calls = scoped
    module = SimpleNamespace(tgv_gemm=lambda *args: None, tgv_gemm_tactic_num=lambda: 3)
    monkeypatch.setattr(
        gemm_base,
        "gen_tgv_gemm_sm10x_module",
        lambda *args, **kwargs: SimpleNamespace(build_and_load=lambda: module),
    )
    runner = gemm_base.get_tgv_gemm_sm10x_module.__wrapped__(
        torch.bfloat16, False
    ).tgv_gemm_runner()

    def choose(*, pdl):
        a = torch.zeros((16, 16), dtype=torch.bfloat16)
        b = torch.zeros((16, 16), dtype=torch.bfloat16).T
        bias = torch.zeros(16, dtype=torch.bfloat16)
        out = torch.empty((16, 16), dtype=torch.bfloat16)
        return tuner.choose_one(
            "bf16_tgv_gemm", [runner], _CONFIG, [a, b, bias, pdl, out]
        )[1]

    with autotune_v2(cache_scope="context", measurement_policy=_GRAPH):
        assert choose(pdl=False) == 2
    tuner.clear_cache()
    calls.clear()
    with _strict(), pytest.raises(RuntimeError, match="strict replay miss"):
        choose(pdl=True)
    with autotune_v2(cache_scope="context", measurement_policy=_GRAPH):
        assert choose(pdl=True) == 2
    tuner.clear_cache()
    calls.clear()
    for pdl in (False, True):
        with _strict():
            assert choose(pdl=pdl) == 2
    assert not calls


def test_bmm_fp8_sm12x_cutlass_replay_requires_tuned_output_dtype(
    tmp_path, monkeypatch
):
    if not torch.cuda.is_available() or not is_sm12x_supported(torch.device("cuda")):
        pytest.skip("SM12x CUTLASS only")
    monkeypatch.setenv("FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "0")
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)

    device = torch.device("cuda")
    torch.manual_seed(0)
    a = torch.randn((1, 4, 256), device=device, dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    b = (
        torch.randn((1, 256, 256), device=device, dtype=torch.bfloat16)
        .to(torch.float8_e4m3fn)
        .mT
    )
    sa = torch.ones(1, device=device, dtype=torch.float32)
    sb = torch.ones(1, device=device, dtype=torch.float32)
    ref = torch.bmm(a.float(), b.float()) * (sa * sb)

    def tune(out_dtype):
        with autotune_v2(
            mode="tune",
            cache_scope="context",
            measurement_policy=_GRAPH,
            tuning_buckets=(4,),
        ):
            out = bmm_fp8(a, b, sa, sb, out_dtype, backend="cutlass")
        torch.testing.assert_close(out, ref.to(out_dtype), rtol=1e-2, atol=1e-2)

    tune(torch.bfloat16)
    tuner.clear_cache()
    with (
        _strict(tuning_buckets=(4,)),
        pytest.raises(RuntimeError, match="strict replay miss"),
    ):
        bmm_fp8(a, b, sa, sb, torch.float16, backend="cutlass")

    tune(torch.float16)
    tuner.clear_cache()
    for out_dtype in (torch.bfloat16, torch.float16):
        report = ReplayCoverage()
        with _strict(tuning_buckets=(4,), replay_report=report):
            out = bmm_fp8(a, b, sa, sb, out_dtype, backend="cutlass")
        assert (report.hits, report.misses) == (1, 0)
        torch.testing.assert_close(out, ref.to(out_dtype), rtol=1e-2, atol=1e-2)


def test_cached_default_is_a_hit_not_fallback(scoped, monkeypatch):
    tuner, _ = scoped
    monkeypatch.setattr(
        tuner,
        "_profile_single_kernel",
        lambda runner, inputs, tactic, config, **kwargs: 1.0 if tactic == -1 else 3.0,
    )
    assert _tune(tuner) == -1
    tuner.clear_cache()
    with _strict() as report:
        assert _choose(tuner) == -1
    assert report.hits == 1
    assert report.misses == 0
    assert report.records[0]["selected_tactic"] == "-1"


def test_strict_miss_does_not_profile_or_leak_context(scoped):
    tuner, calls = scoped
    report = ReplayCoverage()
    with (
        pytest.raises(RuntimeError, match="strict replay miss"),
        _strict(replay_report=report),
    ):
        _choose(tuner)
    assert not calls
    assert report.misses == 1
    assert report.records[0]["reasons"] == ("not_found",)
    assert not tuner._in_v2_context
    assert tuner._v2_local.replay_report is None
    assert _choose(tuner) == -1
    assert report.misses == 1


def test_policy_mismatch_is_reported_without_replacing_winner(scoped, tmp_path):
    tuner, calls = scoped
    _tune(tuner)
    entry = next(tmp_path.glob("v2/*/entries/*.json"))
    before = entry.read_bytes()
    report = ReplayCoverage()
    calls.clear()
    with (
        pytest.raises(RuntimeError, match="policy_mismatch"),
        _strict(replay_report=report),
    ):
        _choose(tuner, replace(_CONFIG, cuda_graph_profile_replays=3))
    assert report.records[0]["reasons"] == ("policy_mismatch",)
    assert report.records[0]["requested_policy"]
    assert entry.read_bytes() == before
    with _strict():
        assert _choose(tuner) == 2
    assert not calls


def test_unknown_disk_policy_remains_usable_only_without_strict(scoped, tmp_path):
    tuner, calls = scoped
    _tune(tuner)
    entry = next(tmp_path.glob("v2/*/entries/*.json"))
    payload = json.loads(entry.read_text())
    payload.pop("profiling_policy")
    entry.write_text(json.dumps(payload))
    tuner.clear_cache()
    calls.clear()
    with autotune_v2(mode="replay", cache_scope="context", measurement_policy=_GRAPH):
        assert _choose(tuner) == 2
    with pytest.raises(RuntimeError, match="policy_mismatch"), _strict():
        _choose(tuner)
    assert not calls


def test_rejected_tactic_is_not_a_strict_hit(scoped, monkeypatch):
    tuner, calls = scoped
    _tune(tuner)
    runner = DummyRunner()
    monkeypatch.setattr(
        runner, "validate_tactic", lambda inputs, tactic: False, raising=False
    )
    calls.clear()
    with pytest.raises(RuntimeError, match="invalid_tactic"), _strict():
        tuner.choose_one(_OP, [runner], _CONFIG, [torch.ones(2)])
    assert not calls


@pytest.mark.parametrize("limit", [0, 2])
def test_report_is_bounded_but_counts_all_lookups(scoped, limit):
    tuner, calls = scoped
    report = ReplayCoverage(max_records=limit)
    with autotune_v2(mode="replay", persistent_cache=False, replay_report=report):
        for _ in range(5):
            assert _choose(tuner) == -1
    assert report.misses == 5
    assert report.hits == 0
    assert len(report.records) == limit
    assert report.dropped_records == 5 - limit
    assert not calls


def test_explicit_skip_is_reported_separately(scoped):
    tuner, calls = scoped
    with _strict(skip_ops={_OP}) as report:
        assert _choose(tuner) == -1
    assert (report.hits, report.misses, report.skipped) == (0, 0, 1)
    assert report.records[0]["reasons"] == ("skip_ops",)
    assert not calls


def test_observation_preserves_legacy_precedence(scoped, tmp_path):
    tuner, calls = scoped
    _load_legacy(tuner, tmp_path)
    report = ReplayCoverage()
    with autotune_v2(mode="replay", measurement_policy=_GRAPH, replay_report=report):
        assert _choose(tuner) == 0
    assert report.records[0]["source"] == "legacy"
    assert report.hits == 1
    assert not calls


def test_observation_reports_bundled_source(scoped, monkeypatch):
    tuner, _ = scoped
    monkeypatch.setenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "1")
    monkeypatch.setattr(
        "flashinfer.autotuner.autotuner.load_from_file",
        lambda key: (True, "DummyRunner", 1, None),
    )
    report = ReplayCoverage()
    with autotune_v2(mode="replay", persistent_cache=False, replay_report=report):
        assert _choose(tuner) == 1
    assert report.records[0]["source"] == "bundled"


def test_reporting_refuses_nested_and_explicit_profiling(scoped):
    tuner, calls = scoped
    with _strict():
        with pytest.raises(RuntimeError, match="forbid tuning"), autotune(True):
            _choose(tuner)
        with pytest.raises(RuntimeError, match="forbid tuning"), autotune(True):
            tuner.rank_tactics(_OP, [DummyRunner()], _CONFIG, [torch.ones(2)], k=2)
        with pytest.raises(RuntimeError, match="forbid profiling"):
            AutoTuner._profile_single_kernel(
                tuner, DummyRunner(), [torch.ones(2)], 0, _CONFIG
            )
    assert not calls


def test_protocol_reports_hits_misses_and_skips(scoped):
    tuner, _ = scoped
    protocol = RecordingProtocol()
    with autotune_v2(cache_scope="context", measurement_policy=_GRAPH):
        assert tuner.choose_with_protocol("coverage.protocol", protocol) == "tuned"
    with _strict() as report:
        assert tuner.choose_with_protocol("coverage.protocol", protocol)["tile"] == [
            128,
            256,
        ]
        with pytest.raises(RuntimeError, match="forbid protocol tuning"):
            tuner.choose_with_protocol("coverage.protocol", protocol, force_tune=True)
        with pytest.raises(RuntimeError, match="strict replay miss for protocol"):
            tuner.choose_with_protocol("coverage.absent", protocol)
    assert (report.hits, report.misses) == (1, 1)
    assert report.records[0]["source"] == "protocol"
    with _strict(skip_ops={"coverage.protocol"}) as skipped:
        assert tuner.choose_with_protocol("coverage.protocol", protocol) == "deferred"
    assert skipped.skipped == 1


@pytest.mark.parametrize("configured_group", [False, True])
def test_strict_replay_rejects_uncoordinated_multirank(
    scoped, monkeypatch, configured_group
):
    tuner, _ = scoped
    if configured_group:
        monkeypatch.setattr(
            "flashinfer.autotuner.get_autotune_process_group", lambda: object()
        )
    else:
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    with pytest.raises(RuntimeError, match="single-rank"), _strict():
        pytest.fail("strict multi-rank replay accepted")
    assert not tuner._managed_stores
    assert not tuner.is_tuning_mode


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"mode": "tune", "replay_report": ReplayCoverage()}, ValueError),
        ({"mode": "replay", "strict_replay": 1}, TypeError),
        ({"mode": "replay", "replay_report": {}}, TypeError),
        ({"mode": "replay", "strict_replay": True}, ValueError),
        (
            {
                "mode": "replay",
                "cache_scope": "context",
                "persistent_cache": False,
                "strict_replay": True,
            },
            ValueError,
        ),
    ],
)
def test_invalid_diagnostics_arguments_have_no_side_effects(scoped, kwargs, error):
    tuner, _ = scoped
    with pytest.raises(error), autotune_v2(**kwargs):
        pytest.fail("invalid arguments accepted")
    assert not tuner._managed_stores
    assert not tuner.is_tuning_mode


def test_reporting_cannot_enter_an_existing_tuning_context(scoped):
    tuner, _ = scoped
    with (
        autotune(True),
        pytest.raises(RuntimeError, match="while tuning is enabled"),
        _strict(),
    ):
        pytest.fail("strict replay inherited tuning")
    assert not tuner._managed_stores


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_invalid_report_limit(value):
    with pytest.raises(ValueError, match="max_records"):
        ReplayCoverage(max_records=value)


def test_replay_shortlist_uses_the_reported_winner(scoped):
    tuner, calls = scoped
    with autotune_v2(cache_scope="context", measurement_policy=_GRAPH):
        assert (
            tuner.rank_tactics(_OP, [DummyRunner()], _CONFIG, [torch.ones(2)], k=2)[0]
            == 2
        )
    calls.clear()
    with _strict() as report:
        assert tuner.rank_tactics(
            _OP, [DummyRunner()], _CONFIG, [torch.ones(2)], k=2
        ) == [2]
    assert report.hits == 1
    assert not calls
