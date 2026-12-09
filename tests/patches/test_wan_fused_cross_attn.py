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
"""CPU unit tests for fused Wan cross-attention and KV-cache composition."""

from __future__ import annotations

import math
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_omni_torchtpu import wan_cross_kv_cache
from vllm_omni_torchtpu.kernels.diffusion_attention.cross_attention import (
    NUM_LANES,
    fused_cross_attn_q_norm,
)
from vllm_omni_torchtpu.patches import wan_fused_cross_attn


class _FakeTpuTensor(torch.Tensor):
    """CPU tensor subclass reporting ``device.type == 'tpu'`` for hook tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor) -> _FakeTpuTensor:
        return torch.Tensor._make_subclass(cls, data, require_grad=data.requires_grad)

    @property
    def device(self) -> Any:
        return SimpleNamespace(type="tpu")

    @classmethod
    def __torch_function__(
        cls,
        func: Any,
        types_: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if (
            func is torch.Tensor.type_as
            and len(args) == 2
            and isinstance(args[0], _FakeTpuTensor)
            and args[0].dtype == args[1].dtype
        ):
            return args[0]

        def _unwrap(v: Any) -> Any:
            if isinstance(v, _FakeTpuTensor):
                return v.as_subclass(torch.Tensor)
            if isinstance(v, (tuple, list)):
                return type(v)(_unwrap(x) for x in v)
            return v

        def _rewrap(v: Any) -> Any:
            if isinstance(v, torch.Tensor) and not isinstance(v, _FakeTpuTensor):
                return _FakeTpuTensor(v)
            if isinstance(v, (tuple, list)):
                return type(v)(_rewrap(x) for x in v)
            return v

        u_args = tuple(_unwrap(a) for a in args)
        u_kwargs = {k: _unwrap(v) for k, v in (kwargs or {}).items()}
        return _rewrap(func(*u_args, **u_kwargs))


class _FakeRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.to(torch.float32)
        inv = torch.rsqrt(
            (x32 * x32).mean(dim=-1, keepdim=True) + self.variance_epsilon
        )
        return (x32 * inv * self.weight.to(torch.float32)).to(x.dtype)


class _FakeWanCrossAttention(nn.Module):
    def __init__(
        self,
        num_heads: int = 4,
        head_dim: int = 128,
        *,
        add_k_proj: Any = None,
        backend_pref: str | None = None,
    ) -> None:
        super().__init__()
        dim = num_heads * head_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.add_k_proj = add_k_proj
        self.to_q = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
        self.to_k = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
        self.to_v = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
        self.norm_q = _FakeRMSNorm(dim)
        self.norm_k = _FakeRMSNorm(dim)
        self.to_out = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
        self.dropout = nn.Dropout(0.0)
        self.orig_calls = 0
        self.to_k_calls = 0
        self.to_v_calls = 0
        self.attn = SimpleNamespace(
            softmax_scale=1.0 / math.sqrt(head_dim),
            causal=False,
            use_ring=False,
            backend_pref=backend_pref,
            attention=None,
            forward=self._sdpa,
        )
        # Allow calling self.attn(q, k, v, meta) like vLLM-Omni Attention.
        self.attn = self._make_attn(head_dim, backend_pref)

    @staticmethod
    def _make_attn(head_dim: int, backend_pref: str | None) -> Any:
        class _Attn:
            softmax_scale = 1.0 / math.sqrt(head_dim)
            causal = False
            use_ring = False
            attention = None

            def __init__(self, pref: str | None) -> None:
                self.backend_pref = pref

            def __call__(
                self,
                q: torch.Tensor,
                k: torch.Tensor,
                v: torch.Tensor,
                meta: Any = None,
            ) -> torch.Tensor:
                del meta
                out = F.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    scale=self.softmax_scale,
                )
                return out.transpose(1, 2)

        return _Attn(backend_pref)

    def _sdpa(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return self.attn(q, k, v)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attn_metadata: Any = None,
    ) -> torch.Tensor:
        self.orig_calls += 1
        q = self.norm_q(self.to_q(hidden_states)).unflatten(
            2, (self.num_heads, self.head_dim)
        )
        k = self.norm_k(self.to_k(encoder_hidden_states)).unflatten(
            2, (self.num_heads, self.head_dim)
        )
        v = self.to_v(encoder_hidden_states).unflatten(
            2, (self.num_heads, self.head_dim)
        )
        out = self.attn(q, k, v, attn_metadata).flatten(2, 3).type_as(q)
        return self.dropout(self.to_out(out))


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.as_subclass(torch.Tensor).to(torch.float32)
    r = ref.as_subclass(torch.Tensor).to(torch.float32)
    return float(torch.linalg.norm(g - r) / torch.linalg.norm(r))


def _torch_to_jax_bf16(t: torch.Tensor) -> jax.Array:
    raw = t.as_subclass(torch.Tensor).detach().cpu()
    if raw.dtype == torch.bfloat16:
        arr = jnp.asarray(raw.view(torch.uint16).numpy()).view(jnp.bfloat16)
        return arr
    return jnp.asarray(raw.numpy())


def _jax_to_torch_bf16(a: jax.Array) -> torch.Tensor:
    u16 = np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint16))
    return torch.from_numpy(u16.copy()).view(torch.bfloat16)


def _install_cpu_interpret_op(
    monkeypatch: pytest.MonkeyPatch, calls: list[tuple[int, int]]
) -> None:
    def _cpu_op(
        q_raw: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gamma: torch.Tensor,
        inv: torch.Tensor,
    ) -> torch.Tensor:
        calls.append((int(q_raw.shape[1]), int(k.shape[1])))
        jq = _torch_to_jax_bf16(q_raw)
        jk = _torch_to_jax_bf16(k)
        jv = _torch_to_jax_bf16(v)
        jg = _torch_to_jax_bf16(gamma)
        jinv = _torch_to_jax_bf16(inv)
        q_len = jq.shape[1]
        pad = (-q_len) % NUM_LANES
        if pad:
            jq = jnp.pad(jq, ((0, 0), (0, pad), (0, 0)))
            jinv = jnp.pad(jinv, ((0, 0), (0, pad)), constant_values=1.0)
        jout = fused_cross_attn_q_norm(
            jq, jk, jv, jg, jinv, kv_head_major=False, interpret=True
        )
        if pad:
            jout = jout[:, :q_len, :]
        return _FakeTpuTensor(_jax_to_torch_bf16(jout))

    monkeypatch.setattr(wan_fused_cross_attn, "_cross_attn_op", lambda: _cpu_op)


def _install_fake_wan_modules(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr(
        _FakeWanCrossAttention, "forward", _FakeWanCrossAttention.forward
    )
    tr_mod = ModuleType("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer")
    tr_mod.WanCrossAttention = _FakeWanCrossAttention  # type: ignore[attr-defined]
    tr_mod.WanTimeTextImageEmbedding = type(
        "WanTimeTextImageEmbedding",
        (),
        {"forward": lambda self, *a, **kw: None},
    )  # type: ignore[attr-defined]
    tr_mod.WanTransformer3DModel = type(
        "WanTransformer3DModel",
        (),
        {
            "forward": lambda self, *a, **kw: None,
            "load_weights": lambda self, *a, **kw: None,
        },
    )  # type: ignore[attr-defined]
    pipe_mod = ModuleType("vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2")
    pipe_mod.Wan22Pipeline = type("Wan22Pipeline", (), {})  # type: ignore[attr-defined]

    for name, mod in (
        ("vllm_omni", ModuleType("vllm_omni")),
        ("vllm_omni.diffusion", ModuleType("vllm_omni.diffusion")),
        ("vllm_omni.diffusion.models", ModuleType("vllm_omni.diffusion.models")),
        (
            "vllm_omni.diffusion.models.wan2_2",
            ModuleType("vllm_omni.diffusion.models.wan2_2"),
        ),
        ("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer", tr_mod),
        ("vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2", pipe_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return tr_mod


def test_flag_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(wan_fused_cross_attn.WAN_FUSED_CROSS_ATTN_ENV, raising=False)
    assert not wan_fused_cross_attn.wan_fused_cross_attn_enabled()
    # Must be a clean no-op when disabled (no vllm_omni import needed).
    wan_fused_cross_attn.patch_wan_fused_cross_attn()

    monkeypatch.setenv(wan_fused_cross_attn.WAN_FUSED_CROSS_ATTN_ENV, "1")
    assert wan_fused_cross_attn.wan_fused_cross_attn_enabled()


@pytest.mark.parametrize("batch,batch_kv", [(1, 1), (2, 1)])
def test_numerical_parity_sq600_skv512_bf16(batch: int, batch_kv: int) -> None:
    torch.manual_seed(42)
    q_len, kv_len, num_heads, head_dim = 600, 512, 4, 128
    inner = num_heads * head_dim
    eps = 1e-6
    scale = 1.0 / math.sqrt(head_dim)

    q_raw = (torch.randn(batch, q_len, inner) * 0.4).to(torch.bfloat16)
    k = (torch.randn(batch_kv, kv_len, num_heads, head_dim) * 0.4).to(torch.bfloat16)
    v = (torch.randn(batch_kv, kv_len, num_heads, head_dim) * 0.4).to(torch.bfloat16)
    gamma = (1.0 + 0.2 * torch.randn(inner)).to(torch.float32)

    q32 = q_raw.to(torch.float32)
    inv_rms = torch.rsqrt((q32 * q32).mean(dim=-1) + eps)
    q_norm = (q32 * inv_rms.unsqueeze(-1) * gamma).to(torch.bfloat16)
    k_ref = k.expand(batch, -1, -1, -1)
    v_ref = v.expand(batch, -1, -1, -1)
    ref_4d = F.scaled_dot_product_attention(
        q_norm.unflatten(2, (num_heads, head_dim)).transpose(1, 2),
        k_ref.transpose(1, 2),
        v_ref.transpose(1, 2),
        scale=scale,
    ).transpose(1, 2)
    ref = ref_4d.flatten(2, 3)

    jq = _torch_to_jax_bf16(q_raw)
    jk = _torch_to_jax_bf16(k)
    jv = _torch_to_jax_bf16(v)
    jinv = _torch_to_jax_bf16(inv_rms)
    jgamma = _torch_to_jax_bf16(gamma * (scale * wan_fused_cross_attn._LOG2_E))
    pad = (-q_len) % NUM_LANES
    assert pad == 40
    jout = fused_cross_attn_q_norm(
        jnp.pad(jq, ((0, 0), (0, pad), (0, 0))),
        jk,
        jv,
        jgamma,
        jnp.pad(jinv, ((0, 0), (0, pad)), constant_values=1.0),
        kv_head_major=False,
        interpret=True,
    )[:, :q_len, :]
    got = _jax_to_torch_bf16(jout)
    assert got.shape == ref.shape == (batch, q_len, inner)
    assert got.dtype == torch.bfloat16
    abs_err = (got.float() - ref.float()).abs()
    assert float(abs_err.max()) <= 1.5e-2
    assert float(abs_err.mean()) <= 5e-4
    assert _rel_l2(got, ref) < 5e-3


def test_dispatch_sq600_and_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_wan_modules(monkeypatch)
    calls: list[tuple[int, int]] = []
    _install_cpu_interpret_op(monkeypatch, calls)
    monkeypatch.setenv(wan_fused_cross_attn.WAN_FUSED_CROSS_ATTN_ENV, "1")
    wan_fused_cross_attn.patch_wan_fused_cross_attn()

    torch.manual_seed(7)
    mod = _FakeWanCrossAttention(num_heads=4, head_dim=128)
    with torch.no_grad():
        hs = _FakeTpuTensor(torch.randn(1, 600, 512, dtype=torch.bfloat16) * 0.4)
        enc = _FakeTpuTensor(torch.randn(1, 512, 512, dtype=torch.bfloat16) * 0.4)
        got = mod(hs, enc)
        ref = _FakeWanCrossAttention._tpu_orig_fused_cross_attn_forward(
            mod, hs.as_subclass(torch.Tensor), enc.as_subclass(torch.Tensor)
        )
    assert calls == [(600, 512)]
    assert mod.orig_calls == 1  # only from explicit _tpu_orig call above
    assert _rel_l2(got, ref) < 5e-3

    # Fallbacks: S=192, add_k_proj, non-bf16, head_dim=64, S_kv=520, attn_mask, SDPA.
    calls.clear()
    mod.orig_calls = 0
    with torch.no_grad():
        hs_192 = _FakeTpuTensor(torch.randn(1, 192, 512, dtype=torch.bfloat16))
        mod(hs_192, enc)
        mod_i2v = _FakeWanCrossAttention(num_heads=4, head_dim=128, add_k_proj=object())
        mod_i2v(hs, enc)
        mod_f32 = _FakeWanCrossAttention(num_heads=4, head_dim=128).to(torch.float32)
        mod_f32(hs.to(torch.float32), enc.to(torch.float32))
        mod_hd64 = _FakeWanCrossAttention(num_heads=4, head_dim=64)
        mod_hd64(
            _FakeTpuTensor(torch.randn(1, 600, 256, dtype=torch.bfloat16)),
            _FakeTpuTensor(torch.randn(1, 512, 256, dtype=torch.bfloat16)),
        )
        mod(hs, _FakeTpuTensor(torch.randn(1, 520, 512, dtype=torch.bfloat16)))
        mod(hs, enc, SimpleNamespace(attn_mask=torch.ones(1)))
        mod_sdpa = _FakeWanCrossAttention(
            num_heads=4, head_dim=128, backend_pref="TPU_SDPA"
        )
        mod_sdpa(hs, enc)
    assert calls == []
    assert mod.orig_calls == 3
    assert mod_i2v.orig_calls == 1
    assert mod_f32.orig_calls == 1
    assert mod_hd64.orig_calls == 1
    assert mod_sdpa.orig_calls == 1


def test_wan_cache_cross_attn_kv_compatibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tr_mod = _install_fake_wan_modules(monkeypatch)
    calls: list[tuple[int, int]] = []
    _install_cpu_interpret_op(monkeypatch, calls)
    monkeypatch.setenv(wan_fused_cross_attn.WAN_FUSED_CROSS_ATTN_ENV, "1")
    monkeypatch.setenv(wan_cross_kv_cache.WAN_CACHE_CROSS_ATTN_KV_ENV, "1")

    wan_fused_cross_attn.patch_wan_fused_cross_attn()
    wan_cross_kv_cache.patch_wan_cross_attn_kv_cache()

    torch.manual_seed(11)
    mod = tr_mod.WanCrossAttention(num_heads=4, head_dim=128)
    with torch.no_grad():
        hs = _FakeTpuTensor(torch.randn(1, 600, 512, dtype=torch.bfloat16) * 0.4)
        enc = _FakeTpuTensor(torch.randn(1, 512, 512, dtype=torch.bfloat16) * 0.4)
        k_cached = _FakeTpuTensor(
            mod.norm_k(mod.to_k(enc.as_subclass(torch.Tensor))).unflatten(2, (4, 128))
        )
        v_cached = _FakeTpuTensor(
            mod.to_v(enc.as_subclass(torch.Tensor)).unflatten(2, (4, 128))
        )

    # Disallow uncached to_k/to_v on KV cache hit.
    monkeypatch.setattr(
        mod.to_k, "forward", lambda *_a: pytest.fail("to_k called on KV cache hit")
    )
    monkeypatch.setattr(
        mod.to_v, "forward", lambda *_a: pytest.fail("to_v called on KV cache hit")
    )

    ctx = wan_cross_kv_cache._ActiveCrossKVContext(
        text_embedder_id=0,
        raw_text=enc,
        embedded_text=enc,
        kv_by_attn={id(mod): (k_cached, v_cached)},
    )
    with torch.no_grad(), wan_cross_kv_cache._activate_cross_kv(ctx):
        got = mod(hs, enc)
        # S=192 still falls back to cached standard attention without calling to_k/to_v.
        hs_192 = _FakeTpuTensor(torch.randn(1, 192, 512, dtype=torch.bfloat16) * 0.4)
        out_192 = mod(hs_192, enc)
    with torch.no_grad():
        q_ref = mod.norm_q(mod.to_q(hs.as_subclass(torch.Tensor))).unflatten(
            2, (4, 128)
        )
        ref = mod.to_out(
            mod.attn(
                q_ref,
                k_cached.as_subclass(torch.Tensor),
                v_cached.as_subclass(torch.Tensor),
            ).flatten(2, 3)
        )
    assert calls == [(600, 512)]
    assert _rel_l2(got, ref) < 5e-3
    assert out_192.shape == (1, 192, 512)
