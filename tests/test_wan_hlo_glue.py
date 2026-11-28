# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit and 8-device CPU exactness tests for opt-in Wan2.2 HLO glue cleanups."""

from __future__ import annotations

import functools
import math
from types import SimpleNamespace
from unittest.mock import patch

import jax
import numpy as np
import pytest
import torch
import torch.nn as nn
from jax.sharding import Mesh, PartitionSpec
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline
from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
    WanTransformer3DModel,
)

from vllm_omni_torchtpu import rope as rope_mod
from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import LOG2_E
from vllm_omni_torchtpu.kernels.diffusion_attention.ring_attention import (
    ring_fixed_m_operands_from_stats,
)
from vllm_omni_torchtpu.patches import wan_hlo_glue

_UPSTREAM_MODEL_FORWARD = WanTransformer3DModel.forward
_UPSTREAM_LOAD_WEIGHTS = WanTransformer3DModel.load_weights
_UPSTREAM_DIFFUSE = Wan22Pipeline.diffuse


def _reset_patches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(WanTransformer3DModel, "forward", _UPSTREAM_MODEL_FORWARD)
    monkeypatch.setattr(WanTransformer3DModel, "load_weights", _UPSTREAM_LOAD_WEIGHTS)
    monkeypatch.setattr(Wan22Pipeline, "diffuse", _UPSTREAM_DIFFUSE)


def test_wan_hlo_glue_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_var in (
        wan_hlo_glue.WAN_HLO_GLUE_ENV,
        wan_hlo_glue.WAN_PATCH_EMBED_OPT_ENV,
        wan_hlo_glue.WAN_PREEXPAND_ROPE_ENV,
        wan_hlo_glue.WAN_LANE_PAD_CONTIGUOUS_ENV,
        wan_hlo_glue.WAN_CROSS_ATTN_F32_SCALARS_ENV,
        wan_hlo_glue.WAN_RING_PACKED_STATS_AR_ENV,
    ):
        monkeypatch.delenv(env_var, raising=False)
    _reset_patches(monkeypatch)

    assert not wan_hlo_glue.wan_hlo_glue_enabled()
    assert not wan_hlo_glue.wan_patch_embed_opt_enabled()
    assert not wan_hlo_glue.wan_preexpand_rope_enabled()
    assert not wan_hlo_glue.wan_lane_pad_contiguous_enabled()
    assert not wan_hlo_glue.wan_cross_attn_f32_scalars_enabled()
    assert not wan_hlo_glue.wan_ring_packed_stats_ar_enabled()

    wan_hlo_glue.patch_wan_hlo_glue()
    assert WanTransformer3DModel.forward is _UPSTREAM_MODEL_FORWARD


def test_wan_hlo_glue_master_flag_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, "1")
    assert wan_hlo_glue.wan_patch_embed_opt_enabled()
    assert wan_hlo_glue.wan_preexpand_rope_enabled()
    assert wan_hlo_glue.wan_lane_pad_contiguous_enabled()
    assert wan_hlo_glue.wan_cross_attn_f32_scalars_enabled()
    assert wan_hlo_glue.wan_ring_packed_stats_ar_enabled()

    monkeypatch.setenv(wan_hlo_glue.WAN_PATCH_EMBED_OPT_ENV, "0")
    assert not wan_hlo_glue.wan_patch_embed_opt_enabled()
    assert wan_hlo_glue.wan_preexpand_rope_enabled()


def test_linear_patch_embed_matches_conv3d_and_updates_weight() -> None:
    torch.manual_seed(0)
    conv = nn.Conv3d(16, 64, kernel_size=(1, 2, 2), stride=(1, 2, 2), bias=True).eval()
    x = torch.randn(1, 16, 3, 10, 12, dtype=torch.float32)

    ref = conv(x)
    cand = wan_hlo_glue._run_linear_patch_embed(conv, x)
    assert cand.shape == ref.shape
    torch.testing.assert_close(cand, ref, rtol=1e-5, atol=1e-5)

    # Weight update invalidates cached flattened weight via _version check.
    with torch.no_grad():
        conv.weight.mul_(0.5)
        conv.bias.add_(0.25)
    ref2 = conv(x)
    cand2 = wan_hlo_glue._run_linear_patch_embed(conv, x)
    torch.testing.assert_close(cand2, ref2, rtol=1e-5, atol=1e-5)

    # CPU tensor stays off fast path in _can_use_linear_patch_embed.
    assert not wan_hlo_glue._can_use_linear_patch_embed(conv, x)


def test_preexpanded_rope_parity_across_rotary_paths() -> None:
    torch.manual_seed(7)
    batch, seq, heads, head_dim = 1, 32, 4, 128
    x = torch.randn(batch, seq, heads, head_dim, dtype=torch.bfloat16)
    freqs = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
    pos = torch.arange(seq, dtype=torch.float32).unsqueeze(-1)
    angles = pos * freqs
    freqs_cos = angles.cos().repeat_interleave(2, dim=-1).reshape(1, seq, 1, head_dim)
    freqs_sin = angles.sin().repeat_interleave(2, dim=-1).reshape(1, seq, 1, head_dim)

    cos_half = freqs_cos[..., 0::2].to(torch.bfloat16)
    sin_half = freqs_sin[..., 1::2].to(torch.bfloat16)
    cos_3d = rope_mod._repeat_pairs(
        cos_half.reshape(1, seq, head_dim // 2)
    ).contiguous()
    sin_3d = rope_mod._repeat_pairs(
        sin_half.reshape(1, seq, head_dim // 2)
    ).contiguous()

    # Check _table_3d accepts both half-dim 4D and pre-expanded 3D identically.
    torch.testing.assert_close(
        rope_mod._table_3d(cos_3d, seq, head_dim),
        rope_mod._table_3d(cos_half, seq, head_dim),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        rope_mod._table_3d(sin_3d, seq, head_dim),
        rope_mod._table_3d(sin_half, seq, head_dim),
        rtol=0.0,
        atol=0.0,
    )

    # Check RotaryEmbeddingWan.forward wrapper accepts pre-expanded 3D tables
    # bit-identically to half-dim 4D tables.
    fake_self = SimpleNamespace(
        interleaved=True,
        half_head_dim=True,
        _forward_method=lambda *a: a[0],
    )
    out_half = rope_mod.rotary_embedding_wan_forward(fake_self, x, cos_half, sin_half)
    out_full = rope_mod.rotary_embedding_wan_forward(fake_self, x, cos_3d, sin_3d)
    torch.testing.assert_close(out_full, out_half, rtol=0.0, atol=0.0)


def test_preexpand_rope_caching_and_diffuse_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, "1")
    _reset_patches(monkeypatch)

    seq = 12
    head_dim = 16
    rope_calls = [0]

    class _FakeRope(nn.Module):
        def forward(self, hidden_states: torch.Tensor):
            rope_calls[0] += 1
            cos = torch.ones((1, seq, 1, head_dim), dtype=torch.float32)
            sin = torch.zeros((1, seq, 1, head_dim), dtype=torch.float32)
            return cos, sin

    model = SimpleNamespace(
        config=SimpleNamespace(patch_size=(1, 2, 2)),
        rope=_FakeRope(),
        patch_embedding=None,
        _cached_rope_resolution=None,
        _cached_rope_emb=None,
        _hidden_states_shape=None,
    )
    hidden = SimpleNamespace(
        shape=(1, 4, 3, 4, 4),
        dtype=torch.bfloat16,
        device=SimpleNamespace(type="tpu"),
        ndim=5,
    )

    with (
        patch.object(wan_hlo_glue, "isinstance", lambda o, t: True, create=True),
        patch.object(wan_hlo_glue, "synchronize_tensors"),
    ):
        wan_hlo_glue._maybe_preexpand_rope(model, hidden)
        wan_hlo_glue._maybe_preexpand_rope(model, hidden)
        wan_hlo_glue._maybe_preexpand_rope(model, hidden)

    assert rope_calls[0] == 1
    assert model._cached_rope_resolution == (3, 2, 2)
    cos_3d, sin_3d = model._cached_rope_emb
    assert cos_3d.shape == (1, seq, head_dim)
    assert sin_3d.shape == (1, seq, head_dim)
    assert cos_3d.dtype == torch.bfloat16
    assert cos_3d.is_contiguous()
    assert sin_3d.is_contiguous()

    wan_hlo_glue._clear_hlo_glue_caches(model)
    assert model._cached_rope_emb is None
    assert model._cached_rope_resolution is None


def test_wan_lane_pad_contiguous_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.hooks import sequence_parallel as sp_hooks

    from vllm_omni_torchtpu import wan_lane_pad

    class _DummyCtx:
        sp_original_seq_len = None
        sp_padding_size = 0
        sp_ring_shard_padded = False

    monkeypatch.setenv(wan_lane_pad.WAN_LANE_PAD_ENV, "1")
    monkeypatch.setattr(wan_lane_pad, "_PATCHED", "_test_lp_patched")
    orig_shard = sp_hooks.SequenceParallelSplitHook._shard_with_auto_pad
    try:
        sp_hooks.SequenceParallelSplitHook._shard_with_auto_pad = (
            lambda self, x, dim, sg: x
        )
        wan_lane_pad.patch_wan_lane_pad()
        fn = sp_hooks.SequenceParallelSplitHook._shard_with_auto_pad

        x = torch.randn(1, 300, 16)
        import vllm_omni.diffusion.distributed.parallel_state as ps
        import vllm_omni.diffusion.forward_context as fc

        monkeypatch.setattr(ps, "get_sequence_parallel_world_size", lambda: 2)
        monkeypatch.setattr(ps, "get_ring_parallel_world_size", lambda: 1)
        monkeypatch.setattr(ps, "get_ring_parallel_rank", lambda: 0)
        monkeypatch.setattr(ps, "get_ulysses_parallel_world_size", lambda: 2)
        monkeypatch.setattr(ps, "get_ulysses_parallel_rank", lambda: 0)
        monkeypatch.setattr(fc, "is_forward_context_available", lambda: True)

        monkeypatch.setenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, "1")
        monkeypatch.setattr(fc, "get_forward_context", lambda: _DummyCtx())
        out = fn(None, x, 1, None)
        # chunk(2, dim=1) on shape (1, 512, 16) is non-contiguous unless copied.
        assert out.shape == (1, 256, 16)
        assert out.is_contiguous()
    finally:
        sp_hooks.SequenceParallelSplitHook._shard_with_auto_pad = orig_shard


def _make_packed_stats_runner(mesh: Mesh, spec_st: PartitionSpec, head_dim: int):
    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=spec_st,
        out_specs=(
            PartitionSpec("ring", "uly", None, None),
            PartitionSpec("ring", "uly"),
        ),
        check_vma=False,
    )
    def _fn(st_s):
        mk, ok = ring_fixed_m_operands_from_stats(
            st_s[:, 0, 0],
            head_dim=head_dim,
            score_scale=1.0 / math.sqrt(head_dim) * LOG2_E,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=24,
        )
        return mk[None, None], ok[None, None]

    return _fn


@pytest.mark.parametrize("trigger_outlier", [False, True])
def test_ring_packed_stats_ar_matches_reference(
    monkeypatch: pytest.MonkeyPatch, trigger_outlier: bool
) -> None:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(f"Need >=4 JAX devices, found {len(devs)}")

    rng = np.random.default_rng(123 + int(trigger_outlier))
    ring_size, uly_size = 2, 2
    b, h, d = 1, 8, 32
    cols = d + 3
    stats = rng.normal(0.0, 0.25, (b, ring_size, uly_size, h, cols)).astype(np.float32)
    stats[..., d:] = np.abs(stats[..., d:]) + 0.01
    if trigger_outlier:
        # Rank (ring=1, uly=0) has an outlier V norm that trips v_max_bound.
        stats[:, 1, 0, 3, d + 2] = 500.0

    mesh = Mesh(np.array(devs[:4]).reshape(ring_size, uly_size), ("ring", "uly"))
    spec_st = PartitionSpec(None, "ring", "uly", None, None)

    monkeypatch.delenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, raising=False)
    monkeypatch.setenv(wan_hlo_glue.WAN_RING_PACKED_STATS_AR_ENV, "0")
    mk_ref, ok_ref = _make_packed_stats_runner(mesh, spec_st, d)(jax.device_put(stats))

    monkeypatch.setenv(wan_hlo_glue.WAN_RING_PACKED_STATS_AR_ENV, "1")
    pack_fn = _make_packed_stats_runner(mesh, spec_st, d)
    mk_pack, ok_pack = pack_fn(jax.device_put(stats))

    np.testing.assert_allclose(
        np.asarray(mk_pack), np.asarray(mk_ref), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_array_equal(np.asarray(ok_pack), np.asarray(ok_ref))
    assert bool(np.all(np.asarray(ok_pack)) == (not trigger_outlier))
