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
"""Numerics, shape-guard, and StableHLO tests for fused Wan cross-attention."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from vllm_omni_torchtpu.kernels.diffusion_attention.cross_attention import (
    fused_cross_attn_q_norm,
    select_cross_attn_bq,
    supports_fused_cross_attn_shapes,
)
from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import LOG2_E


def _on_tpu() -> bool:
    try:
        return any(getattr(d, "platform", "") == "tpu" for d in jax.devices())
    except RuntimeError:
        return False


def _reference_cross_attn_q_norm(
    q_raw: jax.Array,
    k_bshd: jax.Array,
    v_bshd: jax.Array,
    gamma: jax.Array,
    scale: float,
    eps: float = 1e-6,
) -> np.ndarray:
    batch, q_len, inner = q_raw.shape
    _, _, num_kv_heads, head_dim = k_bshd.shape
    num_heads = inner // head_dim
    heads_per_kv = num_heads // num_kv_heads

    q32 = q_raw.astype(jnp.float32)
    inv_rms = lax.rsqrt(jnp.mean(q32 * q32, axis=-1, keepdims=True) + eps)
    q_norm = (q32 * inv_rms * gamma.astype(jnp.float32)).astype(jnp.bfloat16)
    q_4d = q_norm.reshape(batch, q_len, num_heads, head_dim).astype(jnp.float32)

    k_rep = jnp.repeat(k_bshd, heads_per_kv, axis=2).astype(jnp.float32)
    v_rep = jnp.repeat(v_bshd, heads_per_kv, axis=2).astype(jnp.float32)
    scores = jnp.einsum("bqhd,bkhd->bhqk", q_4d, k_rep) * scale
    probs = jax.nn.softmax(scores, axis=-1)
    out_4d = jnp.einsum("bhqk,bkhd->bqhd", probs, v_rep).astype(jnp.bfloat16)
    return np.asarray(out_4d.reshape(batch, q_len, inner), dtype=np.float32)


def test_shape_helpers_and_guards() -> None:
    assert select_cross_attn_bq(18944, 512, 128) == 9472
    assert select_cross_attn_bq(4736, 512, 128) == 4736
    assert select_cross_attn_bq(256, 16, 128) == 256
    assert select_cross_attn_bq(300, 16, 128) is None

    assert supports_fused_cross_attn_shapes(18944, 512, 40, 40, 128)
    assert supports_fused_cross_attn_shapes(256, 16, 4, 2, 128)
    assert not supports_fused_cross_attn_shapes(256, 16, 4, 4, 64)
    assert not supports_fused_cross_attn_shapes(256, 520, 40, 40, 128)
    assert not supports_fused_cross_attn_shapes(256, 12, 40, 40, 128)
    assert not supports_fused_cross_attn_shapes(256, 4, 40, 40, 128)
    assert not supports_fused_cross_attn_shapes(300, 16, 40, 40, 128)


@pytest.mark.parametrize(
    "batch,batch_kv,q_len,kv_len,num_heads,num_kv_heads,kv_head_major",
    [
        (1, 1, 256, 16, 2, 2, False),
        (1, 1, 256, 16, 2, 2, True),
        (1, 1, 512, 64, 4, 2, False),
        (2, 1, 256, 16, 2, 2, False),
        (2, 2, 256, 16, 2, 2, True),
    ],
)
def test_fused_cross_attn_q_norm_parity(
    batch: int,
    batch_kv: int,
    q_len: int,
    kv_len: int,
    num_heads: int,
    num_kv_heads: int,
    kv_head_major: bool,
) -> None:
    head_dim = 128
    eps = 1e-6
    scale = 1.0 / math.sqrt(head_dim)
    inner = num_heads * head_dim
    interpret = not _on_tpu()

    rng = np.random.default_rng(17)
    q_raw = jnp.asarray(
        (rng.standard_normal((batch, q_len, inner)) * 0.4).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    k_bshd = jnp.asarray(
        (rng.standard_normal((batch_kv, kv_len, num_kv_heads, head_dim)) * 0.4).astype(
            np.float32
        ),
        dtype=jnp.bfloat16,
    )
    v_bshd = jnp.asarray(
        (rng.standard_normal((batch_kv, kv_len, num_kv_heads, head_dim)) * 0.4).astype(
            np.float32
        ),
        dtype=jnp.bfloat16,
    )
    gamma = jnp.asarray(
        (1.0 + 0.25 * rng.standard_normal((inner,))).astype(np.float32),
        dtype=jnp.float32,
    )

    q32 = q_raw.astype(jnp.float32)
    inv_rms = lax.rsqrt(jnp.mean(q32 * q32, axis=-1) + eps)
    gamma_scale = gamma * (scale * LOG2_E)
    k_in = k_bshd.transpose(0, 2, 1, 3) if kv_head_major else k_bshd
    v_in = v_bshd.transpose(0, 2, 1, 3) if kv_head_major else v_bshd

    got = fused_cross_attn_q_norm(
        q_raw,
        k_in,
        v_in,
        gamma_scale,
        inv_rms,
        kv_head_major=kv_head_major,
        interpret=interpret,
    )
    assert got.dtype == jnp.bfloat16
    assert got.shape == q_raw.shape

    ref = _reference_cross_attn_q_norm(q_raw, k_bshd, v_bshd, gamma, scale, eps=eps)
    got_f32 = np.asarray(got, dtype=np.float32)
    assert np.all(np.isfinite(got_f32))
    err = np.abs(got_f32 - ref)
    assert float(err.max()) <= 1.5e-2
    assert float(err.mean()) <= 5e-4


def test_fused_cross_attn_stablehlo_has_no_partition_id() -> None:
    batch, q_len, kv_len, heads, head_dim = 1, 256, 16, 2, 128
    inner = heads * head_dim
    cpu = jax.local_devices(backend="cpu")[0]
    q_raw = jax.device_put(jnp.zeros((batch, q_len, inner), dtype=jnp.bfloat16), cpu)
    k = jax.device_put(
        jnp.zeros((batch, kv_len, heads, head_dim), dtype=jnp.bfloat16), cpu
    )
    v = jax.device_put(
        jnp.zeros((batch, kv_len, heads, head_dim), dtype=jnp.bfloat16), cpu
    )
    gamma_scale = jax.device_put(jnp.ones((inner,), dtype=jnp.float32), cpu)
    inv_rms = jax.device_put(jnp.ones((batch, q_len), dtype=jnp.float32), cpu)

    lowered = (
        jax.jit(functools.partial(fused_cross_attn_q_norm, interpret=True))
        .lower(q_raw, k, v, gamma_scale, inv_rms)
        .as_text()
    )
    assert "partition_id" not in lowered

    if _on_tpu():
        tpu = jax.devices("tpu")[0]
        lowered_tpu = (
            jax.jit(functools.partial(fused_cross_attn_q_norm, interpret=False))
            .lower(
                jax.device_put(q_raw, tpu),
                jax.device_put(k, tpu),
                jax.device_put(v, tpu),
                jax.device_put(gamma_scale, tpu),
                jax.device_put(inv_rms, tpu),
            )
            .as_text()
        )
        assert "tpu_custom_call" in lowered_tpu
        assert "partition_id" not in lowered_tpu
