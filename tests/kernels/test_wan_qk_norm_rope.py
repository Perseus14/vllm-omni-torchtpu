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
"""Numerics and call-site tests for fused Wan q/k RMSNorm + RoPE (+ BHSD)."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_omni_torchtpu import rope as rope_mod
from vllm_omni_torchtpu.kernels.diffusion_attention.qk_norm_rope import (
    qk_norm_rope,
    qk_norm_rope_bhsd,
)


def _on_tpu() -> bool:
    try:
        return any(getattr(d, "platform", "") == "tpu" for d in jax.devices())
    except RuntimeError:
        return False


def _reference(
    qkv: jax.Array,
    wq: jax.Array,
    wk: jax.Array,
    cos_half: jax.Array,
    sin_half: jax.Array,
    eps: float,
    head_dim: int,
) -> list[np.ndarray]:
    """float64 norm (rounded to bf16 like the model) + interleaved RoPE."""
    qkv_f64 = np.asarray(qkv, np.float64)
    dim = qkv_f64.shape[1] // 3
    c = np.asarray(cos_half, np.float64)[:, None, :]
    s = np.asarray(sin_half, np.float64)[:, None, :]
    outs = []
    for j, w in ((0, wq), (1, wk)):
        x = qkv_f64[:, j * dim : (j + 1) * dim]
        y = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
        y = y * np.asarray(w, np.float64)
        y = np.asarray(jnp.asarray(y, jnp.bfloat16), np.float64)
        y = y.reshape(x.shape[0], -1, head_dim // 2, 2)
        y0, y1 = y[..., 0], y[..., 1]
        out = np.stack((y0 * c - y1 * s, y0 * s + y1 * c), -1)
        outs.append(out.reshape(x.shape[0], dim))
    return outs


@pytest.mark.parametrize("rows,heads", [(512, 40), (300, 4), (16, 2)])
def test_qk_norm_rope_matches_reference(rows: int, heads: int) -> None:
    head_dim, eps = 128, 1e-6
    dim = heads * head_dim
    interpret = not _on_tpu()
    kx, kw, kp = jax.random.split(jax.random.PRNGKey(0), 3)
    qkv = (3 * jax.random.normal(kx, (rows, 3 * dim))).astype(jnp.bfloat16)
    wq, wk = (1 + 0.1 * jax.random.normal(kw, (2, dim))).astype(jnp.bfloat16)
    pos = jax.random.randint(kp, (rows, 1), 0, 64).astype(jnp.float32)
    freqs = 1.0 / 10000 ** (jnp.arange(0, head_dim, 2) / head_dim)
    cos_half = jnp.cos(pos * freqs).astype(jnp.bfloat16)
    sin_half = jnp.sin(pos * freqs).astype(jnp.bfloat16)

    q, k = qk_norm_rope(
        qkv,
        wq,
        wk,
        jnp.repeat(cos_half, 2, axis=-1),
        jnp.repeat(sin_half, 2, axis=-1),
        eps=eps,
        head_dim=head_dim,
        interpret=interpret,
    )
    ref = _reference(qkv, wq, wk, cos_half, sin_half, eps, head_dim)
    for out, want in zip((q, k), ref):
        out_f64 = np.asarray(out, np.float64)
        assert out_f64.shape == want.shape and np.all(np.isfinite(out_f64))
        err = np.abs(out_f64 - want)
        assert err.max() <= 2.0 / 64, err.max()
        assert err.mean() < 2e-3, err.mean()


@pytest.mark.parametrize(
    "batch,seq,heads,head_block",
    [
        (1, 512, 40, None),
        (1, 300, 8, None),  # S % 8 == 4 (matches 18,900 % 8 == 4 raggedness)
        (1, 300, 8, 4),  # head_block < num_heads
        (2, 16, 2, None),  # B=2, S < block_rows, broadcast (1, S, D) tables
    ],
)
def test_qk_norm_rope_bhsd_is_bit_identical_to_bshd(
    batch: int, seq: int, heads: int, head_block: int | None
) -> None:
    head_dim, eps = 128, 1e-6
    dim = heads * head_dim
    interpret = not _on_tpu()
    kx, kw, kp = jax.random.split(jax.random.PRNGKey(7), 3)
    qkv = (2.5 * jax.random.normal(kx, (batch, seq, 3 * dim))).astype(jnp.bfloat16)
    wq, wk = (1 + 0.1 * jax.random.normal(kw, (2, dim))).astype(jnp.bfloat16)
    pos = jax.random.randint(kp, (seq, 1), 0, 64).astype(jnp.float32)
    freqs = 1.0 / 10000 ** (jnp.arange(0, head_dim, 2) / head_dim)
    cos_rep = jnp.repeat(jnp.cos(pos * freqs).astype(jnp.bfloat16), 2, axis=-1)
    sin_rep = jnp.repeat(jnp.sin(pos * freqs).astype(jnp.bfloat16), 2, axis=-1)

    q_bhsd, k_bhsd = qk_norm_rope_bhsd(
        qkv,
        wq,
        wk,
        cos_rep[None, :, :],
        sin_rep[None, :, :],
        eps=eps,
        head_dim=head_dim,
        head_block=head_block,
        interpret=interpret,
    )
    cos_flat = jnp.broadcast_to(cos_rep[None, :, :], (batch, seq, head_dim)).reshape(
        batch * seq, head_dim
    )
    sin_flat = jnp.broadcast_to(sin_rep[None, :, :], (batch, seq, head_dim)).reshape(
        batch * seq, head_dim
    )
    q_bshd, k_bshd = qk_norm_rope(
        qkv.reshape(batch * seq, 3 * dim),
        wq,
        wk,
        cos_flat,
        sin_flat,
        eps=eps,
        head_dim=head_dim,
        interpret=interpret,
    )
    want_q = np.asarray(
        q_bshd.reshape(batch, seq, heads, head_dim).transpose(0, 2, 1, 3)
    )
    want_k = np.asarray(
        k_bshd.reshape(batch, seq, heads, head_dim).transpose(0, 2, 1, 3)
    )
    assert q_bhsd.shape == (batch, heads, seq, head_dim)
    assert k_bhsd.shape == (batch, heads, seq, head_dim)
    if head_block is None:
        assert np.array_equal(
            np.asarray(q_bhsd).view(np.uint16), want_q.view(np.uint16)
        )
        assert np.array_equal(
            np.asarray(k_bhsd).view(np.uint16), want_k.view(np.uint16)
        )
    else:
        # On XLA:CPU interpret mode, dynamic_slice (head_block < heads) can
        # alter LLVM FMA contraction by 1 bf16 ULP (~1e-3) at near-zero outputs.
        np.testing.assert_allclose(
            np.asarray(q_bhsd, np.float32),
            np.asarray(want_q, np.float32),
            rtol=1e-2,
            atol=2e-3,
        )
        np.testing.assert_allclose(
            np.asarray(k_bhsd, np.float32),
            np.asarray(want_k, np.float32),
            rtol=1e-2,
            atol=2e-3,
        )


def test_wan_self_attention_fused_bhsd_switch_and_ulysses_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch, seq, heads, head_dim = 1, 16, 4, 128
    dim = heads * head_dim
    qkv_tensor = torch.randn(batch, seq, 3 * dim, dtype=torch.bfloat16)
    cos = torch.randn(1, seq, 1, head_dim // 2, dtype=torch.bfloat16)
    sin = torch.randn(1, seq, 1, head_dim // 2, dtype=torch.bfloat16)

    seen: dict[str, object] = {}

    def fake_bshd_op(qkv, wq, wk, c, s, eps, hd):
        seen["op"] = "bshd"
        seen["c_shape"] = tuple(c.shape)
        return qkv[:, :dim].clone(), qkv[:, dim : 2 * dim].clone()

    def fake_bhsd_op(qkv, wq, wk, c, s, eps, hd):
        seen["op"] = "bhsd"
        seen["c_shape"] = tuple(c.shape)
        q = (
            qkv[:, :, :dim]
            .reshape(batch, seq, heads, head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        k = (
            qkv[:, :, dim : 2 * dim]
            .reshape(batch, seq, heads, head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        return q, k

    monkeypatch.setattr(rope_mod, "_qk_norm_rope_op", lambda: fake_bshd_op)
    monkeypatch.setattr(
        rope_mod,
        "_qk_norm_rope_bhsd_op",
        lambda _br=256, prescaled=False: fake_bhsd_op,
    )

    def run_attn(q, k, v, meta):
        seen["attn_q_shape"] = tuple(q.shape)
        return q + k + v

    attn = SimpleNamespace(
        num_heads=heads,
        num_kv_heads=heads,
        head_dim=head_dim,
        to_qkv=lambda x: (qkv_tensor, None),
        norm_q=SimpleNamespace(
            weight=torch.ones(dim, dtype=torch.bfloat16), variance_epsilon=1e-6
        ),
        norm_k=SimpleNamespace(
            weight=torch.ones(dim, dtype=torch.bfloat16), variance_epsilon=1e-6
        ),
        attn=SimpleNamespace(
            __call__=run_attn,
            attention=SimpleNamespace(softmax_scale=head_dim**-0.5),
            ring_runner=None,
        ),
        to_out=lambda x: x,
        dropout=lambda x: x,
    )
    attn.attn = run_attn  # callable for default path

    # Default (switch off): BSHD op
    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_QKNORM_BHSD", raising=False)
    out_off = rope_mod.wan_self_attention_fused(
        attn, torch.zeros(batch, seq, dim, dtype=torch.bfloat16), (cos, sin)
    )
    assert seen["op"] == "bshd"
    assert seen["attn_q_shape"] == (batch, seq, heads, head_dim)

    # Switch on without ulysses_bhsd: BHSD op, transposed back for attn.attn
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_QKNORM_BHSD", "1")
    out_on = rope_mod.wan_self_attention_fused(
        attn, torch.zeros(batch, seq, dim, dtype=torch.bfloat16), (cos, sin)
    )
    assert seen["op"] == "bhsd"
    assert seen["c_shape"] == (1, seq, head_dim)
    assert seen["attn_q_shape"] == (batch, seq, heads, head_dim)
    assert torch.equal(out_off, out_on)

    # Switch on WITH ulysses_bhsd: passes (B, H, S, D) directly without transpose
    from vllm_omni_torchtpu.patches import ulysses as ulysses_patches

    monkeypatch.setattr(
        ulysses_patches,
        "can_use_ulysses_bhsd",
        lambda a, h, m=None: True,
        raising=False,
    )

    def fake_ulysses_attn(q, k, qkv_in, a, meta=None, **kwargs):
        seen["ulysses_q_shape"] = tuple(q.shape)
        seen["ulysses_kwargs"] = kwargs
        return q.transpose(1, 2).reshape(batch, seq, dim)

    monkeypatch.setattr(
        ulysses_patches, "ulysses_flash_attention", fake_ulysses_attn, raising=False
    )
    out_uly = rope_mod.wan_self_attention_fused(
        attn, torch.zeros(batch, seq, dim, dtype=torch.bfloat16), (cos, sin)
    )
    assert seen["ulysses_q_shape"] == (batch, heads, seq, head_dim)
    assert seen["ulysses_kwargs"] == {"qk_prescaled": False}
    assert out_uly.shape == (batch, seq, dim)
    assert rope_mod.CALLS_ULYSSES_BHSD is True


@pytest.mark.parametrize("rows,heads", [(300, 8), (512, 40)])
def test_qk_norm_rope_prescale_single_bf16_rounding_and_untouched_k(
    rows: int, heads: int
) -> None:
    head_dim, eps = 128, 1e-6
    dim = heads * head_dim
    interpret = not _on_tpu()
    q_scale = (head_dim**-0.5) * rope_mod.LOG2_E
    kx, kw, kp = jax.random.split(jax.random.PRNGKey(19), 3)
    qkv = (3 * jax.random.normal(kx, (1, rows, 3 * dim))).astype(jnp.bfloat16)
    wq, wk = (1 + 0.1 * jax.random.normal(kw, (2, dim))).astype(jnp.bfloat16)
    pos = jax.random.randint(kp, (rows, 1), 0, 64).astype(jnp.float32)
    freqs = 1.0 / 10000 ** (jnp.arange(0, head_dim, 2) / head_dim)
    cos_half = jnp.cos(pos * freqs).astype(jnp.bfloat16)
    sin_half = jnp.sin(pos * freqs).astype(jnp.bfloat16)
    cos_rep = jnp.repeat(cos_half, 2, axis=-1)
    sin_rep = jnp.repeat(sin_half, 2, axis=-1)

    _, k_base = qk_norm_rope(
        qkv.reshape(rows, 3 * dim),
        wq,
        wk,
        cos_rep,
        sin_rep,
        eps=eps,
        head_dim=head_dim,
        interpret=interpret,
    )
    q_ps, k_ps = qk_norm_rope(
        qkv.reshape(rows, 3 * dim),
        wq,
        wk,
        cos_rep,
        sin_rep,
        eps=eps,
        head_dim=head_dim,
        q_scale=q_scale,
        k_scale=1.0,
        interpret=interpret,
    )
    q_bhsd_ps, k_bhsd_ps = qk_norm_rope_bhsd(
        qkv,
        wq,
        wk,
        cos_rep[None, :, :],
        sin_rep[None, :, :],
        eps=eps,
        head_dim=head_dim,
        q_scale=q_scale,
        k_scale=1.0,
        interpret=interpret,
    )

    # K must stay 0-ULP bit-identical to un-prescaled K in both layouts.
    assert np.array_equal(
        np.asarray(k_ps).view(np.uint16), np.asarray(k_base).view(np.uint16)
    )
    assert np.array_equal(
        np.asarray(k_bhsd_ps).view(np.uint16),
        np.asarray(k_base.reshape(1, rows, heads, head_dim).transpose(0, 2, 1, 3)).view(
            np.uint16
        ),
    )
    # Prescaled Q in BHSD must be 0-ULP bit-identical to prescaled Q in BSHD.
    assert np.array_equal(
        np.asarray(q_bhsd_ps).view(np.uint16),
        np.asarray(q_ps.reshape(1, rows, heads, head_dim).transpose(0, 2, 1, 3)).view(
            np.uint16
        ),
    )

    # Check single-BF16-rounding accuracy against float64 reference.
    ref_q_unscaled, _ = _reference(
        qkv.reshape(rows, 3 * dim), wq, wk, cos_half, sin_half, eps, head_dim
    )
    want_q_scaled = ref_q_unscaled * q_scale
    err = np.abs(np.asarray(q_ps, np.float64) - want_q_scaled)
    # Scaled values are <= ~1.0 (since q_scale ~ 0.1275); 1 bf16 ULP at 1.0 is 1/128.
    assert err.max() <= 2.0 / 512, err.max()
    assert err.mean() < 3e-4, err.mean()


def test_wan_self_attention_fused_prescale_handoff_and_cross_attn_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch, seq, heads, head_dim = 1, 16, 4, 128
    dim = heads * head_dim
    qkv_tensor = torch.randn(batch, seq, 3 * dim, dtype=torch.bfloat16)
    cos = torch.randn(1, seq, 1, head_dim // 2, dtype=torch.bfloat16)
    sin = torch.randn(1, seq, 1, head_dim // 2, dtype=torch.bfloat16)

    seen_scales: list[float] = []

    def fake_bshd_ps(qkv, wq, wk, c, s, eps, hd, q_scale):
        seen_scales.append(q_scale)
        return qkv[:, :dim].clone(), qkv[:, dim : 2 * dim].clone()

    def fake_bhsd_ps(qkv, wq, wk, c, s, eps, hd, q_scale):
        seen_scales.append(q_scale)
        q = qkv[:, :, :dim].reshape(batch, seq, heads, head_dim).transpose(1, 2)
        k = (
            qkv[:, :, dim : 2 * dim]
            .reshape(batch, seq, heads, head_dim)
            .transpose(1, 2)
        )
        return q.contiguous(), k.contiguous()

    def fake_bshd_nops(qkv, wq, wk, c, s, eps, hd):
        seen_scales.append(1.0)
        return qkv[:, :dim].clone(), qkv[:, dim : 2 * dim].clone()

    monkeypatch.setattr(rope_mod, "_qk_norm_rope_op", lambda: fake_bshd_nops)
    monkeypatch.setattr(rope_mod, "_qk_norm_rope_prescaled_op", lambda: fake_bshd_ps)
    monkeypatch.setattr(
        rope_mod,
        "_qk_norm_rope_bhsd_op",
        lambda _br=256, prescaled=False: fake_bhsd_ps if prescaled else None,
    )

    class _FakeAttnLayer:
        def __init__(self) -> None:
            self.attention = SimpleNamespace(softmax_scale=head_dim**-0.5)
            self.ring_runner = SimpleNamespace()

        def __call__(self, q, k, v, meta):
            return q + k + v

    attn1_layer = _FakeAttnLayer()
    attn2_layer = _FakeAttnLayer()

    attn1 = SimpleNamespace(
        num_heads=heads,
        num_kv_heads=heads,
        head_dim=head_dim,
        to_qkv=lambda x: (qkv_tensor, None),
        norm_q=SimpleNamespace(
            weight=torch.ones(dim, dtype=torch.bfloat16), variance_epsilon=1e-6
        ),
        norm_k=SimpleNamespace(
            weight=torch.ones(dim, dtype=torch.bfloat16), variance_epsilon=1e-6
        ),
        attn=attn1_layer,
        to_out=lambda x: x,
        dropout=lambda x: x,
    )

    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_PRESCALE_QK", "1")
    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_QKNORM_BHSD", raising=False)
    rope_mod.wan_self_attention_fused(
        attn1, torch.zeros(batch, seq, dim, dtype=torch.bfloat16), (cos, sin)
    )
    expected_scale = (head_dim**-0.5) * rope_mod.LOG2_E
    assert seen_scales[-1] == pytest.approx(expected_scale)
    assert attn1_layer._tpu_qk_prescaled is True
    assert attn1_layer.attention._tpu_qk_prescaled is True
    assert attn1_layer.ring_runner._tpu_qk_prescaled is True
    assert getattr(attn2_layer, "_tpu_qk_prescaled", False) is False
    assert getattr(attn2_layer.attention, "_tpu_qk_prescaled", False) is False

    # Also test BHSD + PRESCALE + ulysses_flash_attention forwarding
    from vllm_omni_torchtpu.patches import ulysses as ulysses_patches

    seen_uly: dict[str, object] = {}
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_QKNORM_BHSD", "1")
    monkeypatch.setattr(
        ulysses_patches,
        "can_use_ulysses_bhsd",
        lambda a, h, m=None: True,
        raising=False,
    )
    monkeypatch.setattr(
        ulysses_patches,
        "ulysses_flash_attention",
        lambda q, k, qkv_in, a, meta=None, **kw: (
            seen_uly.update({"q_shape": tuple(q.shape), "kw": kw})
            or q.transpose(1, 2).reshape(batch, seq, dim)
        ),
        raising=False,
    )
    rope_mod.wan_self_attention_fused(
        attn1, torch.zeros(batch, seq, dim, dtype=torch.bfloat16), (cos, sin)
    )
    assert seen_uly["q_shape"] == (batch, heads, seq, head_dim)
    assert seen_uly["kw"] == {"qk_prescaled": True}
    assert rope_mod.CALLS_RING_ULYSSES_BHSD is True

    # Also test fused 2D ring_ulysses_flash_attention provider hook
    import sys

    import vllm_omni_torchtpu

    seen_ring_uly: dict[str, object] = {}
    monkeypatch.setattr(
        ulysses_patches,
        "can_use_ulysses_bhsd",
        lambda a, h, m=None: False,
        raising=False,
    )
    fake_ring_uly_mod = SimpleNamespace(
        can_use_ring_ulysses_bhsd=lambda a, h, m=None: True,
        ring_ulysses_flash_attention=lambda q, k, qkv_in, a, meta=None, **kw: (
            seen_ring_uly.update({"q_shape": tuple(q.shape), "kw": kw})
            or q.transpose(1, 2).reshape(batch, seq, dim)
        ),
    )
    monkeypatch.setitem(
        sys.modules, "vllm_omni_torchtpu.ring_ulysses_bhsd", fake_ring_uly_mod
    )
    monkeypatch.setattr(
        vllm_omni_torchtpu, "ring_ulysses_bhsd", fake_ring_uly_mod, raising=False
    )
    rope_mod.wan_self_attention_fused(
        attn1, torch.zeros(batch, seq, dim, dtype=torch.bfloat16), (cos, sin)
    )
    assert seen_ring_uly["q_shape"] == (batch, heads, seq, head_dim)
    assert seen_ring_uly["kw"] == {"qk_prescaled": True}
    monkeypatch.delitem(
        sys.modules, "vllm_omni_torchtpu.ring_ulysses_bhsd", raising=False
    )
    monkeypatch.delattr(vllm_omni_torchtpu, "ring_ulysses_bhsd", raising=False)

    # Turning VLLM_OMNI_TPU_WAN_PRESCALE_QK off must reset _tpu_qk_prescaled to False
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_PRESCALE_QK", "0")
    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_QKNORM_BHSD", raising=False)
    monkeypatch.setattr(
        ulysses_patches,
        "can_use_ulysses_bhsd",
        lambda a, h, m=None: False,
        raising=False,
    )
    rope_mod.wan_self_attention_fused(
        attn1, torch.zeros(batch, seq, dim, dtype=torch.bfloat16), (cos, sin)
    )
    assert attn1_layer._tpu_qk_prescaled is False
    assert attn1_layer.attention._tpu_qk_prescaled is False
    assert attn1_layer.ring_runner._tpu_qk_prescaled is False

    # Masked metadata must suppress prescale so SDPA fallbacks never double-scale
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_PRESCALE_QK", "1")
    masked_meta = SimpleNamespace(
        attn_mask=torch.ones(batch, seq, dtype=torch.bool),
        extra={},
    )
    rope_mod.wan_self_attention_fused(
        attn1,
        torch.zeros(batch, seq, dim, dtype=torch.bfloat16),
        (cos, sin),
        masked_meta,
    )
    assert seen_scales[-1] == 1.0
    assert attn1_layer._tpu_qk_prescaled is False


@pytest.mark.parametrize(
    ("batch", "uly_size", "ring_size", "prescale"),
    [
        (1, 2, 2, False),
        (1, 2, 2, True),
        (2, 2, 2, False),
        (1, 1, 4, True),
    ],
)
def test_ulysses_ring_bhsd_is_bit_identical_to_bshd_ulysses_plus_ring(
    monkeypatch: pytest.MonkeyPatch,
    batch: int,
    uly_size: int,
    ring_size: int,
    prescale: bool,
) -> None:
    """BHSD Ulysses+ring handoff must match SeqAllToAll4D + BSHD ring bit-for-bit."""
    from vllm_omni_torchtpu import attention as attn_mod
    from vllm_omni_torchtpu import rope as rope_mod
    from vllm_omni_torchtpu.patches import ulysses as ulysses_patches

    torch.manual_seed(1234 + batch + uly_size * 10 + int(prescale))
    num_heads = 8
    head_dim = 128
    seq_local = 12
    width = num_heads * head_dim

    # Simulate all uly_size ranks in lockstep for exact multi-rank A2A verification.
    qkv_per_rank = [
        torch.randn(batch, seq_local, 3 * width, dtype=torch.bfloat16)
        for _ in range(uly_size)
    ]
    q_bshd_ranks = [
        t[..., :width].reshape(batch, seq_local, num_heads, head_dim).contiguous()
        for t in qkv_per_rank
    ]
    k_bshd_ranks = [
        t[..., width : 2 * width]
        .reshape(batch, seq_local, num_heads, head_dim)
        .contiguous()
        for t in qkv_per_rank
    ]
    v_bshd_ranks = [
        t[..., 2 * width :].reshape(batch, seq_local, num_heads, head_dim).contiguous()
        for t in qkv_per_rank
    ]

    # Reference path on all Ulysses ranks using _ulysses_all_to_all_4d_layout:
    def _multi_rank_a2a(send_bufs: list[torch.Tensor]) -> list[torch.Tensor]:
        # Each send_buf has leading dim uly_size; dst receives chunk dst from src.
        return [
            torch.stack([send_bufs[src][dst] for src in range(uly_size)], dim=0)
            for dst in range(uly_size)
        ]

    def _ref_forward_all_ranks() -> tuple[
        list[torch.Tensor], list[tuple[torch.Tensor, ...]]
    ]:
        if uly_size > 1:
            q_sends = [
                q.reshape(batch, seq_local, uly_size, num_heads // uly_size, head_dim)
                .permute(2, 1, 0, 3, 4)
                .contiguous()
                for q in q_bshd_ranks
            ]
            k_sends = [
                k.reshape(batch, seq_local, uly_size, num_heads // uly_size, head_dim)
                .permute(2, 1, 0, 3, 4)
                .contiguous()
                for k in k_bshd_ranks
            ]
            v_sends = [
                v.reshape(batch, seq_local, uly_size, num_heads // uly_size, head_dim)
                .permute(2, 1, 0, 3, 4)
                .contiguous()
                for v in v_bshd_ranks
            ]
            q_recvs = _multi_rank_a2a(q_sends)
            k_recvs = _multi_rank_a2a(k_sends)
            v_recvs = _multi_rank_a2a(v_sends)
            q_mid = [
                r.reshape(seq_local * uly_size, batch, num_heads // uly_size, head_dim)
                .transpose(0, 1)
                .contiguous()
                for r in q_recvs
            ]
            k_mid = [
                r.reshape(seq_local * uly_size, batch, num_heads // uly_size, head_dim)
                .transpose(0, 1)
                .contiguous()
                for r in k_recvs
            ]
            v_mid = [
                r.reshape(seq_local * uly_size, batch, num_heads // uly_size, head_dim)
                .transpose(0, 1)
                .contiguous()
                for r in v_recvs
            ]
        else:
            q_mid, k_mid, v_mid = q_bshd_ranks, k_bshd_ranks, v_bshd_ranks

        ring_inputs_bhsd = [
            (
                q.transpose(1, 2).contiguous(),
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
            )
            for q, k, v in zip(q_mid, k_mid, v_mid, strict=True)
        ]
        # Deterministic linear combination sensitive to every (b, h, s, d) coordinate:
        out_bhsd = [
            (0.5 * q - 0.25 * k + 0.75 * v).to(torch.bfloat16)
            for q, k, v in ring_inputs_bhsd
        ]
        out_bshd = [o.transpose(1, 2).contiguous() for o in out_bhsd]

        if uly_size > 1:
            o_sends = [
                o.reshape(batch, uly_size, seq_local, num_heads // uly_size, head_dim)
                .permute(1, 3, 2, 0, 4)
                .contiguous()
                for o in out_bshd
            ]
            o_recvs = _multi_rank_a2a(o_sends)
            final = [
                r.reshape(num_heads, seq_local, batch, head_dim)
                .permute(2, 1, 0, 3)
                .contiguous()
                .reshape(batch, seq_local, width)
                for r in o_recvs
            ]
        else:
            final = [o.reshape(batch, seq_local, width) for o in out_bshd]
        return final, ring_inputs_bhsd

    ref_outs, ref_ring_bhsd = _ref_forward_all_ranks()
    assert len(ref_ring_bhsd) == uly_size

    # Drive _ulysses_ring_flash_attention_bhsd across uly_size ranks in lockstep
    # through a shared barrier in threads.
    import threading

    barrier = threading.Barrier(uly_size)
    staged_sends: list[torch.Tensor | None] = [None] * uly_size
    seen_calls: list[dict[str, object] | None] = [None] * uly_size
    cand_outs: list[torch.Tensor | None] = [None] * uly_size

    monkeypatch.setattr(attn_mod, "check_ring_rank_layout", lambda *a, **kw: None)

    def _fake_a2a_single(send_buf: torch.Tensor, group: int) -> torch.Tensor:
        # group carries the ulysses rank index in this test
        u_rank = int(group)
        staged_sends[u_rank] = send_buf
        barrier.wait()
        recv = torch.stack(
            [staged_sends[src][u_rank] for src in range(uly_size)],
            dim=0,  # type: ignore[index]
        )
        barrier.wait()
        return recv

    def _fake_ring_bhsd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float | None,
        *,
        ring_size: int,
        uly_size: int = 1,
        outer_size: int | None = None,
        qk_prescaled: bool = False,
        q_seq_len: int | None = None,
        kv_seq_len: int | None = None,
    ) -> torch.Tensor:
        seen_calls.append(
            {
                "scale": scale,
                "ring_size": ring_size,
                "uly_size": uly_size,
                "qk_prescaled": qk_prescaled,
                "kv_seq_len": kv_seq_len,
                "shapes": (tuple(q.shape), tuple(k.shape), tuple(v.shape)),
            }
        )
        return (0.5 * q - 0.25 * k + 0.75 * v).to(torch.bfloat16)

    monkeypatch.setattr(ulysses_patches, "_eager_all_to_all_single", _fake_a2a_single)
    monkeypatch.setattr(attn_mod, "tpu_ring_flash_attention_bhsd", _fake_ring_bhsd)
    monkeypatch.setattr(
        rope_mod,
        "_ring_padded_kv_seq_len",
        lambda q_s, k_s, *, ring_size: (k_s - 2) if prescale else None,
    )

    errors: list[BaseException] = []

    def _worker(u_rank: int) -> None:
        try:
            sp_group = SimpleNamespace(
                ring_world_size=ring_size,
                ulysses_world_size=uly_size,
                ulysses_group=u_rank,
            )
            strategy = SimpleNamespace(
                name="ulysses" if uly_size > 1 else "ring",
                _scatter_idx=2,
                _gather_idx=1,
                _use_sync=False,
                _ulysses_a2a_permute=False,
            )
            attn_layer = SimpleNamespace(
                use_ring=True,
                causal=False,
                _explicit_cross_contract=False,
                softmax_scale=head_dim**-0.5,
                ring_runner=SimpleNamespace(
                    _sp_group=sp_group,
                    attn_backend_pref=None,
                ),
                _no_parallel_strategy=object(),
                _get_active_parallel_strategy=lambda: strategy,
                is_paged_kv_active=lambda: False,
                _with_kv_cache_dtype=lambda m: m,
            )
            attn = SimpleNamespace(
                num_heads=num_heads,
                num_kv_heads=num_heads,
                head_dim=head_dim,
                attn=attn_layer,
            )
            q_bhsd = q_bshd_ranks[u_rank].transpose(1, 2).contiguous()
            k_bhsd = k_bshd_ranks[u_rank].transpose(1, 2).contiguous()
            assert rope_mod._can_use_ring_bhsd(attn, q_bhsd, k_bhsd, None)
            # Masked metadata must decline the ring BHSD fast path
            masked = SimpleNamespace(
                attn_mask=torch.ones(batch, seq_local, dtype=torch.bool),
                extra={},
            )
            assert not rope_mod._can_use_ring_bhsd(attn, q_bhsd, k_bhsd, masked)
            cand_outs[u_rank] = rope_mod._ulysses_ring_flash_attention_bhsd(
                q_bhsd,
                k_bhsd,
                qkv_per_rank[u_rank],
                attn,
                prescale=prescale,
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(u,)) for u in range(uly_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert not errors, f"Worker failed: {errors[0]}"

    for u_rank in range(uly_size):
        got = cand_outs[u_rank]
        assert got is not None
        assert torch.equal(got.view(torch.uint16), ref_outs[u_rank].view(torch.uint16))

    real_calls = [c for c in seen_calls if c is not None]
    assert len(real_calls) == uly_size
    expected_kv = (seq_local * uly_size - 2) if prescale else None
    for c in real_calls:
        assert c["ring_size"] == ring_size
        assert c["uly_size"] == uly_size
        assert c["qk_prescaled"] is prescale
        assert c["kv_seq_len"] == expected_kv
        assert c["shapes"] == (
            (batch, num_heads // uly_size, seq_local * uly_size, head_dim),
            (batch, num_heads // uly_size, seq_local * uly_size, head_dim),
            (batch, num_heads // uly_size, seq_local * uly_size, head_dim),
        )


def test_qkv_norm_rope_bhsd_matches_qk_and_v_zero_ulp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """qkv_norm_rope_bhsd is 0-ULP identical to qk_norm_rope_bhsd + V transpose."""
    import jax.numpy as jnp

    from vllm_omni_torchtpu import rope as rope_mod
    from vllm_omni_torchtpu.kernels.diffusion_attention.qk_norm_rope import (
        _cap_qkv_block_rows,
        qk_norm_rope_bhsd,
        qkv_norm_rope_bhsd,
    )

    monkeypatch.delenv(rope_mod.WAN_QKV_BHSD_ENV, raising=False)
    assert not rope_mod._wan_qkv_bhsd_enabled()

    # VMEM and seq_len capping safety checks (e.g., dummy_run seq=256 and v6e 32 MiB).
    assert (
        _cap_qkv_block_rows(
            384, seq_len=256, dim=5120, itemsize=2, vmem_limit_bytes=64 * 1024 * 1024
        )
        == 256
    )
    assert (
        _cap_qkv_block_rows(
            384, seq_len=18944, dim=5120, itemsize=2, vmem_limit_bytes=64 * 1024 * 1024
        )
        == 384
    )
    assert (
        _cap_qkv_block_rows(
            384, seq_len=18944, dim=5120, itemsize=2, vmem_limit_bytes=32 * 1024 * 1024
        )
        <= 256
    )

    rng = np.random.default_rng(2026)
    batch, seq, heads, head_dim = 1, 16, 2, 128
    dim = heads * head_dim
    qkv = jnp.asarray(rng.normal(0.0, 0.5, (batch, seq, 3 * dim)), dtype=jnp.bfloat16)
    wq = jnp.asarray(rng.normal(1.0, 0.1, (dim,)), dtype=jnp.bfloat16)
    wk = jnp.asarray(rng.normal(1.0, 0.1, (dim,)), dtype=jnp.bfloat16)
    cos = jnp.asarray(rng.normal(0.0, 1.0, (1, seq, head_dim)), dtype=jnp.bfloat16)
    sin = jnp.asarray(rng.normal(0.0, 1.0, (1, seq, head_dim)), dtype=jnp.bfloat16)
    q_scale = (head_dim**-0.5) * rope_mod.LOG2_E

    q_ref, k_ref = qk_norm_rope_bhsd(
        qkv,
        wq,
        wk,
        cos,
        sin,
        eps=1e-6,
        head_dim=head_dim,
        block_rows=8,
        q_scale=q_scale,
        interpret=True,
    )
    v_ref = (
        qkv[:, :, 2 * dim :].reshape(batch, seq, heads, head_dim).transpose(0, 2, 1, 3)
    )
    q_got, k_got, v_got = qkv_norm_rope_bhsd(
        qkv,
        wq,
        wk,
        cos,
        sin,
        eps=1e-6,
        head_dim=head_dim,
        block_rows=8,
        q_scale=q_scale,
        interpret=True,
    )
    np.testing.assert_array_equal(np.asarray(q_got), np.asarray(q_ref))
    np.testing.assert_array_equal(np.asarray(k_got), np.asarray(k_ref))
    np.testing.assert_array_equal(np.asarray(v_got), np.asarray(v_ref))


@pytest.mark.parametrize(
    ("seq_len", "valid_len", "head_block", "prescale"),
    [
        (24, 24, None, False),
        (24, 18, None, True),
        (16, 0, None, True),
        (16, 11, 2, True),
    ],
)
def test_qkv_norm_rope_bhsd_with_stats_parity_and_nan_pad_mask(
    seq_len: int,
    valid_len: int,
    head_block: int | None,
    prescale: bool,
) -> None:
    """qkv_norm_rope_bhsd_with_stats matches Q/K/V 0-ULP and masks NaN/1e30 pad."""
    import jax.numpy as jnp

    from vllm_omni_torchtpu import rope as rope_mod
    from vllm_omni_torchtpu.kernels.diffusion_attention.qk_norm_rope import (
        qkv_norm_rope_bhsd,
        qkv_norm_rope_bhsd_with_stats,
    )

    rng = np.random.default_rng(3100 + seq_len + valid_len + int(prescale))
    batch, heads, head_dim = 1, 4, 128
    dim = heads * head_dim
    qkv_np = rng.normal(0.0, 0.5, (batch, seq_len, 3 * dim)).astype(np.float32)
    if valid_len < seq_len:
        mid = valid_len + max(1, (seq_len - valid_len) // 2)
        qkv_np[:, valid_len:mid, :] = np.nan
        qkv_np[:, mid:, :] = 1e30
    qkv = jnp.asarray(qkv_np, dtype=jnp.bfloat16)
    wq = jnp.asarray(rng.normal(1.0, 0.1, (dim,)), dtype=jnp.bfloat16)
    wk = jnp.asarray(rng.normal(1.0, 0.1, (dim,)), dtype=jnp.bfloat16)
    cos = jnp.asarray(rng.normal(0.0, 1.0, (1, seq_len, head_dim)), dtype=jnp.float32)
    sin = jnp.asarray(rng.normal(0.0, 1.0, (1, seq_len, head_dim)), dtype=jnp.float32)
    q_scale = (head_dim**-0.5) * rope_mod.LOG2_E if prescale else 1.0
    vlen_arr = jnp.asarray([valid_len], dtype=jnp.int32)

    lowered = qkv_norm_rope_bhsd_with_stats.lower(
        qkv,
        wq,
        wk,
        cos,
        sin,
        vlen_arr,
        eps=1e-6,
        head_dim=head_dim,
        block_rows=8,
        head_block=head_block,
        q_scale=q_scale,
        interpret=True,
    )
    assert "partition_id" not in str(lowered.compiler_ir())

    q_ref, k_ref, v_ref = qkv_norm_rope_bhsd(
        qkv,
        wq,
        wk,
        cos,
        sin,
        eps=1e-6,
        head_dim=head_dim,
        block_rows=8,
        head_block=head_block,
        q_scale=q_scale,
        interpret=True,
    )
    q_got, k_got, v_got, stats = qkv_norm_rope_bhsd_with_stats(
        qkv,
        wq,
        wk,
        cos,
        sin,
        vlen_arr,
        eps=1e-6,
        head_dim=head_dim,
        block_rows=8,
        head_block=head_block,
        q_scale=q_scale,
        interpret=True,
    )
    if valid_len > 0:
        np.testing.assert_array_equal(
            np.asarray(q_got[:, :, :valid_len, :]),
            np.asarray(q_ref[:, :, :valid_len, :]),
        )
        np.testing.assert_array_equal(
            np.asarray(k_got[:, :, :valid_len, :]),
            np.asarray(k_ref[:, :, :valid_len, :]),
        )
        np.testing.assert_array_equal(
            np.asarray(v_got[:, :, :valid_len, :]),
            np.asarray(v_ref[:, :, :valid_len, :]),
        )

    st_np = np.asarray(stats)
    assert st_np.shape == (batch, heads, 2 * head_dim)
    assert st_np.dtype == np.float32
    assert np.all(np.isfinite(st_np))
    np.testing.assert_array_equal(st_np[:, :, head_dim + 3 :], 0.0)

    if valid_len == 0:
        np.testing.assert_array_equal(st_np, 0.0)
    else:
        qf = np.asarray(q_ref[:, :, :valid_len, :], dtype=np.float32)
        kf = np.asarray(k_ref[:, :, :valid_len, :], dtype=np.float32)
        vf = np.asarray(v_ref[:, :, :valid_len, :], dtype=np.float32)
        np.testing.assert_allclose(
            st_np[:, :, :head_dim], kf.sum(axis=2), rtol=2e-6, atol=2e-5
        )
        np.testing.assert_allclose(
            st_np[:, :, head_dim],
            (qf * qf).sum(axis=-1).max(axis=2),
            rtol=2e-6,
            atol=2e-5,
        )
        np.testing.assert_allclose(
            st_np[:, :, head_dim + 1],
            (kf * kf).sum(axis=-1).max(axis=2),
            rtol=2e-6,
            atol=2e-5,
        )
        np.testing.assert_array_equal(
            st_np[:, :, head_dim + 2], np.abs(vf).max(axis=(2, 3))
        )


def test_wan_qkv_precompute_stats_handoff_and_valid_local_len(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WAN_QKV_PRECOMPUTE_STATS is default-OFF, caches valid_len, and hands off."""
    import sys

    import vllm_omni.diffusion.forward_context as fc_mod

    import vllm_omni_torchtpu
    from vllm_omni_torchtpu import rope as rope_mod
    from vllm_omni_torchtpu.patches import ulysses as ulysses_patches

    monkeypatch.delenv(rope_mod.WAN_QKV_PRECOMPUTE_STATS_ENV, raising=False)
    assert not rope_mod._wan_qkv_precompute_stats_enabled()
    rope_mod._VALID_LOCAL_LEN_CACHE.clear()

    # Check c2r2u2 Wan2.2 720p valid_local_len resolution: u=0 -> 18944, u=1 -> 18856.
    fake_ctx = SimpleNamespace(
        sp_original_seq_len=75600,
        sp_padding_size=176,
        sp_ring_shard_padded=True,
    )
    monkeypatch.setattr(fc_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(fc_mod, "get_forward_context", lambda: fake_ctx)

    def _mk_attn_for_rank(u_rank: int) -> SimpleNamespace:
        sp_group = SimpleNamespace(
            ring_world_size=2,
            ulysses_world_size=2,
            ulysses_rank=u_rank,
        )
        attn_layer = SimpleNamespace(
            causal=False,
            softmax_scale=128**-0.5,
            attention=SimpleNamespace(softmax_scale=128**-0.5),
            ring_runner=SimpleNamespace(_sp_group=sp_group),
        )
        return SimpleNamespace(
            num_heads=4,
            num_kv_heads=4,
            head_dim=128,
            attn=attn_layer,
            norm_q=SimpleNamespace(
                weight=torch.ones(512, dtype=torch.bfloat16),
                variance_epsilon=1e-6,
            ),
            norm_k=SimpleNamespace(
                weight=torch.ones(512, dtype=torch.bfloat16),
                variance_epsilon=1e-6,
            ),
            to_qkv=lambda h: (
                torch.zeros(h.shape[0], h.shape[1], 3 * 512, dtype=h.dtype),
                None,
            ),
            to_out=lambda o: o,
            dropout=lambda o: o,
        )

    attn_u0 = _mk_attn_for_rank(0)
    attn_u1 = _mk_attn_for_rank(1)
    assert rope_mod._resolve_valid_local_len(attn_u0, 18944) == 18944
    assert rope_mod._resolve_valid_local_len(attn_u1, 18944) == 18856

    t_u1_a = rope_mod._get_valid_local_len_tensor(attn_u1, 18944, torch.device("cpu"))
    t_u1_b = rope_mod._get_valid_local_len_tensor(attn_u1, 18944, torch.device("cpu"))
    assert t_u1_a is t_u1_b
    assert t_u1_a.dtype == torch.int32
    assert tuple(t_u1_a.shape) == (1,)
    assert int(t_u1_a.item()) == 18856

    # Verify wan_self_attention_fused handoff with WAN_QKV_PRECOMPUTE_STATS=1 vs 0.
    batch, seq, heads, head_dim = 1, 16, 4, 128
    dim = heads * head_dim
    fake_ctx.sp_original_seq_len = 56
    fake_ctx.sp_padding_size = 8
    seen_stats_calls: list[tuple[int, float]] = []
    seen_qkv_calls: list[float] = []
    seen_ring_kw: dict[str, object] = {}

    def _fake_stats_op(block_rows: int = 256, *, prescaled: bool = False):
        def _run(qkv_in, wq, wk, c, s, vlen_t, eps, hd, q_sc=1.0):
            seen_stats_calls.append((int(vlen_t.item()), float(q_sc)))
            z = torch.zeros(batch, heads, seq, hd, dtype=qkv_in.dtype)
            st = torch.ones(batch, heads, 2 * hd, dtype=torch.float32)
            return z, z.clone(), z.clone(), st

        return _run

    def _fake_qkv_op(block_rows: int = 384, *, prescaled: bool = False):
        def _run(qkv_in, wq, wk, c, s, eps, hd, q_sc=1.0):
            seen_qkv_calls.append(float(q_sc))
            z = torch.zeros(batch, heads, seq, hd, dtype=qkv_in.dtype)
            return z, z.clone(), z.clone()

        return _run

    def _fake_ring_uly(
        query,
        key,
        qkv_in,
        attn_obj,
        attn_metadata=None,
        *,
        qk_prescaled: bool = False,
        value_bhsd=None,
        precomputed_stats=None,
    ):
        seen_ring_kw.clear()
        seen_ring_kw.update(
            {
                "qk_prescaled": qk_prescaled,
                "has_value": value_bhsd is not None,
                "stats_shape": (
                    tuple(precomputed_stats.shape)
                    if precomputed_stats is not None
                    else None
                ),
            }
        )
        return query.transpose(1, 2).reshape(batch, seq, dim)

    fake_ring_uly_mod = SimpleNamespace(
        can_use_ring_ulysses_bhsd=lambda a, h, m=None: True,
        ring_ulysses_flash_attention=_fake_ring_uly,
    )
    monkeypatch.setattr(
        ulysses_patches,
        "can_use_ulysses_bhsd",
        lambda a, h, m=None: False,
        raising=False,
    )
    monkeypatch.setattr(rope_mod, "_qkv_norm_rope_bhsd_stats_op", _fake_stats_op)
    monkeypatch.setattr(rope_mod, "_qkv_norm_rope_bhsd_op", _fake_qkv_op)
    monkeypatch.setitem(
        sys.modules, "vllm_omni_torchtpu.ring_ulysses_bhsd", fake_ring_uly_mod
    )
    monkeypatch.setattr(
        vllm_omni_torchtpu, "ring_ulysses_bhsd", fake_ring_uly_mod, raising=False
    )

    monkeypatch.setenv(rope_mod.WAN_QKNORM_BHSD_ENV, "1")
    monkeypatch.setenv(rope_mod.WAN_QKV_BHSD_ENV, "1")
    monkeypatch.setenv(rope_mod.WAN_PRESCALE_QK_ENV, "1")
    cos = torch.ones(1, seq, 1, head_dim // 2, dtype=torch.float32)
    sin = torch.zeros(1, seq, 1, head_dim // 2, dtype=torch.float32)
    hs = torch.zeros(batch, seq, dim, dtype=torch.bfloat16)

    # Default OFF -> calls _qkv_norm_rope_bhsd_op, no precomputed_stats.
    rope_mod.wan_self_attention_fused(attn_u1, hs, (cos, sin))
    assert len(seen_qkv_calls) == 1
    assert len(seen_stats_calls) == 0
    assert seen_ring_kw == {
        "qk_prescaled": True,
        "has_value": True,
        "stats_shape": None,
    }

    # Enabled -> calls _qkv_norm_rope_bhsd_stats_op with valid_local_len=12 (28 - 16)
    monkeypatch.setenv(rope_mod.WAN_QKV_PRECOMPUTE_STATS_ENV, "1")
    rope_mod.wan_self_attention_fused(attn_u1, hs, (cos, sin))
    assert len(seen_stats_calls) == 1
    assert seen_stats_calls[0][0] == 12
    assert seen_ring_kw == {
        "qk_prescaled": True,
        "has_value": True,
        "stats_shape": (batch, heads, 2 * head_dim),
    }
