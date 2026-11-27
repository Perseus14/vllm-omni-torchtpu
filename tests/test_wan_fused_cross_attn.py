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
"""Unit tests for opt-in VLLM_OMNI_TPU_WAN_FUSED_CROSS_ATTN dispatch."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline
from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
    WanCrossAttention,
    WanTimeTextImageEmbedding,
    WanTransformer3DModel,
)

from vllm_omni_torchtpu import wan_cross_kv_cache, wan_fused_cross_attn

_UPSTREAM_CROSS_FORWARD = WanCrossAttention.forward
_UPSTREAM_MODEL_FORWARD = WanTransformer3DModel.forward
_UPSTREAM_LOAD_WEIGHTS = WanTransformer3DModel.load_weights
_UPSTREAM_EMBED_FORWARD = WanTimeTextImageEmbedding.forward
_UPSTREAM_PREDICT_NOISE = Wan22Pipeline.predict_noise
_UPSTREAM_DIFFUSE = Wan22Pipeline.diffuse


def _reset_patches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(WanCrossAttention, "forward", _UPSTREAM_CROSS_FORWARD)
    monkeypatch.setattr(WanTransformer3DModel, "forward", _UPSTREAM_MODEL_FORWARD)
    monkeypatch.setattr(WanTransformer3DModel, "load_weights", _UPSTREAM_LOAD_WEIGHTS)
    monkeypatch.setattr(WanTimeTextImageEmbedding, "forward", _UPSTREAM_EMBED_FORWARD)
    monkeypatch.setattr(Wan22Pipeline, "predict_noise", _UPSTREAM_PREDICT_NOISE)
    monkeypatch.setattr(Wan22Pipeline, "diffuse", _UPSTREAM_DIFFUSE)


class _FakeTpuTensor:
    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype) -> None:
        self.shape = shape
        self.dtype = dtype
        self.device = SimpleNamespace(type="tpu")

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def to(self, dtype: torch.dtype) -> _FakeTpuTensor:
        return _FakeTpuTensor(self.shape, dtype)

    def unflatten(self, dim: int, sizes: tuple[int, int]) -> _FakeTpuTensor:
        new_shape = self.shape[:dim] + sizes + self.shape[dim + 1 :]
        return _FakeTpuTensor(new_shape, self.dtype)

    def mean(self, dim: int = -1) -> _FakeTpuTensor:
        del dim
        return _FakeTpuTensor(self.shape[:-1], self.dtype)

    def __mul__(self, other: object) -> _FakeTpuTensor:
        del other
        return self

    def __rmul__(self, other: object) -> _FakeTpuTensor:
        del other
        return self

    def __add__(self, other: object) -> _FakeTpuTensor:
        del other
        return self


class _FakeNormQ(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.variance_epsilon = eps


class _FakeToQ(nn.Module):
    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self._events = events

    def forward(self, x: _FakeTpuTensor) -> _FakeTpuTensor:
        self._events.append("to_q_fenced")
        return x

    def _tpu_orig_forward(self, x: _FakeTpuTensor) -> _FakeTpuTensor:
        self._events.append("to_q_orig")
        return x


class _FakeCrossAttn(nn.Module):
    def __init__(
        self,
        events: list[str],
        *,
        num_heads: int = 2,
        head_dim: int = 128,
        causal: bool = False,
        use_ring: bool = False,
        add_k_proj: object | None = None,
        dropout_p: float = 0.0,
        backend_pref: str | None = "TPU_FLASH_ATTN",
    ) -> None:
        super().__init__()
        self._events = events
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.add_k_proj = add_k_proj
        self.to_q = _FakeToQ(events)
        self.norm_q = _FakeNormQ(num_heads * head_dim)
        self.to_k = lambda x: _FakeTpuTensor(
            (x.shape[0], x.shape[1], num_heads * head_dim), x.dtype
        )
        self.to_v = lambda x: _FakeTpuTensor(
            (x.shape[0], x.shape[1], num_heads * head_dim), x.dtype
        )
        self.norm_k = lambda k: k
        self.to_out = lambda x: (events.append("to_out"), x)[1]
        self.dropout = _DropoutSpy(dropout_p, events)
        self.attn = SimpleNamespace(
            causal=causal,
            use_ring=use_ring,
            _has_custom_attention=False,
            _cross_head_limitation=None,
            _cross_mask_limitation=None,
            attention=None,
            backend_pref=backend_pref,
            softmax_scale=1.0 / math.sqrt(head_dim),
            is_paged_kv_active=lambda: False,
            _uses_hsdp_compile_boundary=lambda: False,
            _kv_cache_dtype=None,
        )


class _DropoutSpy:
    def __init__(self, p: float, events: list[str]) -> None:
        self.p = p
        self._events = events

    def __call__(self, x: _FakeTpuTensor) -> _FakeTpuTensor:
        self._events.append("dropout")
        return x


def test_wan_fused_cross_attn_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(wan_fused_cross_attn.WAN_FUSED_CROSS_ATTN_ENV, raising=False)
    _reset_patches(monkeypatch)
    wan_fused_cross_attn.patch_wan_fused_cross_attn()
    assert WanCrossAttention.forward is _UPSTREAM_CROSS_FORWARD


def test_cross_attn_op_fake_tensor_shape_and_dtype() -> None:
    with FakeTensorMode():
        q_raw = torch.empty((1, 256, 256), dtype=torch.bfloat16)
        k = torch.empty((1, 16, 2, 128), dtype=torch.bfloat16)
        v = torch.empty((1, 16, 2, 128), dtype=torch.bfloat16)
        gamma_scale = torch.empty((256,), dtype=torch.float32)
        inv_rms = torch.empty((1, 256), dtype=torch.float32)
        out = wan_fused_cross_attn._cross_attn_op(kv_head_major=False)(
            q_raw, k, v, gamma_scale, inv_rms
        )
        assert out.shape == (1, 256, 256)
        assert out.dtype == torch.bfloat16

        k_hm = torch.empty((1, 2, 16, 128), dtype=torch.bfloat16)
        v_hm = torch.empty((1, 2, 16, 128), dtype=torch.bfloat16)
        out_hm = wan_fused_cross_attn._cross_attn_op(kv_head_major=True)(
            q_raw, k_hm, v_hm, gamma_scale, inv_rms
        )
        assert out_hm.shape == (1, 256, 256)
        assert out_hm.dtype == torch.bfloat16


def test_wan_fused_cross_attn_routing_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(wan_fused_cross_attn.WAN_FUSED_CROSS_ATTN_ENV, "1")
    events: list[str] = []
    op_calls: list[tuple[bool, tuple[int, ...], tuple[int, ...]]] = []

    def _fake_barrier_op():
        def _bar(t):
            events.append("barrier_in")
            return t

        return _bar

    def _fake_cross_op(*, kv_head_major: bool = False):
        def _run(q_raw, k, v, gamma_scale, inv_rms):
            del v, gamma_scale, inv_rms
            op_calls.append((kv_head_major, q_raw.shape, k.shape))
            events.append(f"pallas_hm={kv_head_major}")
            return q_raw

        return _run

    monkeypatch.setattr(
        wan_fused_cross_attn, "_optimization_barrier_op", _fake_barrier_op
    )
    monkeypatch.setattr(wan_fused_cross_attn, "_cross_attn_op", _fake_cross_op)

    cross = _FakeCrossAttn(events)
    x = _FakeTpuTensor((1, 256, 256), torch.bfloat16)
    k = _FakeTpuTensor((1, 16, 2, 128), torch.bfloat16)
    v = _FakeTpuTensor((1, 16, 2, 128), torch.bfloat16)

    with patch.object(torch, "rsqrt", side_effect=lambda t: t):
        out = wan_fused_cross_attn.maybe_run_fused_wan_cross_attn_with_kv(
            cross, x, k, v, None, kv_head_major=False
        )
    assert out is not None
    assert events == ["barrier_in", "to_q_orig", "pallas_hm=False", "to_out", "dropout"]
    assert op_calls == [(False, (1, 256, 256), (1, 16, 2, 128))]

    # Fallbacks return None cleanly without calling to_q/pallas.
    events.clear()
    op_calls.clear()
    assert (
        wan_fused_cross_attn.maybe_run_fused_wan_cross_attn_with_kv(
            _FakeCrossAttn(events, backend_pref="TPU_SDPA"), x, k, v, None
        )
        is None
    )
    assert (
        wan_fused_cross_attn.maybe_run_fused_wan_cross_attn_with_kv(
            _FakeCrossAttn(events, add_k_proj=object()), x, k, v, None
        )
        is None
    )
    assert (
        wan_fused_cross_attn.maybe_run_fused_wan_cross_attn_with_kv(
            cross, x, k, v, SimpleNamespace(attn_mask=object())
        )
        is None
    )
    assert (
        wan_fused_cross_attn.maybe_run_fused_wan_cross_attn_with_kv(
            cross, _FakeTpuTensor((1, 300, 256), torch.bfloat16), k, v, None
        )
        is None
    )
    assert (
        wan_fused_cross_attn.maybe_run_fused_wan_cross_attn_with_kv(
            cross, x, _FakeTpuTensor((1, 520, 2, 128), torch.bfloat16), v, None
        )
        is None
    )
    assert events == [] and op_calls == []


def test_patch_order_with_kv_cache_and_idempotency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _reset_patches(monkeypatch)
    monkeypatch.setenv(wan_fused_cross_attn.WAN_FUSED_CROSS_ATTN_ENV, "1")
    monkeypatch.setenv(wan_cross_kv_cache.WAN_CACHE_CROSS_ATTN_KV_ENV, "1")

    wan_fused_cross_attn.patch_wan_fused_cross_attn()
    first_fused = WanCrossAttention.forward
    wan_fused_cross_attn.patch_wan_fused_cross_attn()
    assert WanCrossAttention.forward is first_fused
    assert getattr(first_fused, wan_fused_cross_attn._PATCHED, False)

    wan_cross_kv_cache.patch_wan_cross_attn_kv_cache()
    cached_outer = WanCrossAttention.forward
    assert getattr(cached_outer, wan_cross_kv_cache._PATCHED, False)
    assert cached_outer is not first_fused

    # Cache hit on cached_outer delegates to maybe_run_fused_wan_cross_attn_with_kv
    # using kv_hm_by_attn and never falls through to uncached to_k/to_v.
    calls: list[tuple[bool, tuple[int, ...]]] = []

    def _fake_maybe_run(cross_attn, hidden, key, val, meta, *, kv_head_major=False):
        del cross_attn, hidden, val, meta
        calls.append((kv_head_major, tuple(key.shape)))
        return torch.zeros((1, 256, 256), dtype=torch.bfloat16)

    monkeypatch.setattr(
        wan_cross_kv_cache, "_precompute_cross_kv", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        wan_fused_cross_attn,
        "maybe_run_fused_wan_cross_attn_with_kv",
        _fake_maybe_run,
    )

    dummy_self = SimpleNamespace(
        add_k_proj=None,
        to_k=lambda *a: pytest.fail("to_k called on KV cache hit"),
        to_v=lambda *a: pytest.fail("to_v called on KV cache hit"),
    )
    emb = torch.empty((1, 16, 256), dtype=torch.bfloat16)
    kv_bshd = torch.empty((1, 16, 2, 128), dtype=torch.bfloat16)
    kv_hm = torch.empty((1, 2, 16, 128), dtype=torch.bfloat16)
    ctx = wan_cross_kv_cache._ActiveCrossKVContext(
        text_embedder_id=0,
        raw_text=emb,
        embedded_text=emb,
        kv_by_attn={id(dummy_self): (kv_bshd, kv_bshd)},
        kv_hm_by_attn={id(dummy_self): (kv_hm, kv_hm)},
    )
    with wan_cross_kv_cache._activate_cross_kv(ctx):
        out = cached_outer(
            dummy_self, torch.empty((1, 256, 256), dtype=torch.bfloat16), emb
        )
    assert out.shape == (1, 256, 256)
    assert calls == [(True, (1, 2, 16, 128))]
