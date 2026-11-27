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
"""Numerics tests for the diffusion flash-attention Pallas kernel and G5 variants."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_omni_torchtpu.kernels.diffusion_attention import block_sizes as bs
from vllm_omni_torchtpu.kernels.diffusion_attention import kernel as kernel_mod
from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
    FIXED_M_SAFE_BOUND,
    LOG2_E,
    fixed_m_operands,
    flash_attention_bhsd,
    flash_attention_bshd,
    partial_to_lse,
    residual_flash_attention_bhsd,
)


def _reference(q, k, v, scale):
    """f32 softmax attention over (B, S, H, D) inputs."""
    heads_per_kv = q.shape[2] // k.shape[2]
    k = jnp.repeat(k, heads_per_kv, axis=2).astype(jnp.float32)
    v = jnp.repeat(v, heads_per_kv, axis=2).astype(jnp.float32)
    s = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32), k) * scale
    p = jax.nn.softmax(s, axis=-1)
    return jnp.einsum("bhqk,bkhd->bqhd", p, v)


def _inputs(batch, q_len, kv_len, heads, kv_heads, head_dim, seed=0):
    kq, kk, kv = jax.random.split(jax.random.PRNGKey(seed), 3)
    q = jax.random.normal(kq, (batch, q_len, heads, head_dim), jnp.float32)
    k = jax.random.normal(kk, (batch, kv_len, kv_heads, head_dim), jnp.float32)
    v = jax.random.normal(kv, (batch, kv_len, kv_heads, head_dim), jnp.float32)
    return q.astype(jnp.bfloat16), k.astype(jnp.bfloat16), v.astype(jnp.bfloat16)


def _check(out, ref, max_rel=3e-2, mean_rel=1e-2):
    out = np.asarray(out, np.float32)
    ref = np.asarray(ref, np.float32)
    assert out.shape == ref.shape
    assert np.all(np.isfinite(out))
    err = np.abs(out - ref)
    assert err.max() / np.abs(ref).max() < max_rel, err.max()
    assert err.mean() / np.abs(ref).mean() < mean_rel, err.mean()


def _on_tpu() -> bool:
    return bool(jax.devices() and jax.devices()[0].platform == "tpu")


@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("prescale", [False, True])
def test_g5_variants_cpu_interpret(uniform, prescale):
    """CPU Pallas-interpret verification of G5 single-body & prescale numerics."""
    # Use kv_len=2113 (>2048 so fixed-m triggers, ragged 2113 % 8 != 0) and 2112.
    for q_len, kv_len in [(300, 2113), (300, 2112)]:
        q, k, v = _inputs(1, q_len, kv_len, 2, 2, 128, seed=7)
        scale = 1.0 / math.sqrt(128)
        ref = _reference(q, k, v, scale)
        q_in = (
            (q.astype(jnp.float32) * (scale * LOG2_E)).astype(jnp.bfloat16)
            if prescale
            else q
        )
        out = flash_attention_bshd(
            q_in,
            k,
            v,
            scale=scale,
            use_fixed_m=True,
            uniform_fixed_m=uniform,
            qk_prescaled=prescale,
            interpret=not _on_tpu(),
        )
        assert out.dtype == jnp.bfloat16
        _check(out, ref)


def test_g5_bhsd_and_residual_uniform_fixed_m_cpu():
    """Verify BHSD entry point (padded sequence) and uniform fixed-m ring residuals."""
    q, k, v = _inputs(1, 280, 2112, 4, 2, 128, seed=11)
    scale = 1.0 / math.sqrt(128)
    ref = _reference(q, k, v, scale)

    # BHSD with trailing padded tokens masked out via q_seq_len / kv_seq_len.
    pad = ((0, 0), (0, 0), (0, 8), (0, 0))
    qb = jnp.pad(jnp.swapaxes(q, 1, 2), pad, constant_values=99.0)
    kb = jnp.pad(jnp.swapaxes(k, 1, 2), pad, constant_values=99.0)
    vb = jnp.pad(jnp.swapaxes(v, 1, 2), pad, constant_values=99.0)
    out_bhsd = flash_attention_bhsd(
        qb,
        kb,
        vb,
        scale=scale,
        q_seq_len=280,
        kv_seq_len=2112,
        use_fixed_m=True,
        uniform_fixed_m=True,
        interpret=not _on_tpu(),
    )
    _check(jnp.swapaxes(out_bhsd, 1, 2), ref)

    # Uniform fixed-m ring residual mode emits exact (o_unnorm, m, lse_denom).
    qh, kh, vh = (jnp.swapaxes(x, 1, 2) for x in (q, k, v))
    o_un, m, lse_denom = residual_flash_attention_bhsd(
        qh,
        kh,
        vh,
        scale=scale,
        use_fixed_m=True,
        uniform_fixed_m=True,
        skip_uniform_cond=True,
        interpret=not _on_tpu(),
    )
    o_norm, lse = partial_to_lse(o_un, m, lse_denom)
    _check(jnp.swapaxes(o_norm, 1, 2), ref)
    k_rep = jnp.repeat(k, 2, axis=2).astype(jnp.float32)
    s = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32), k_rep) * scale
    ref_lse = jax.nn.logsumexp(s, axis=-1, keepdims=True) * LOG2_E
    np.testing.assert_allclose(np.asarray(lse), np.asarray(ref_lse), atol=1e-2)


def test_g5_uniform_fixed_m_outlier_fallback_cpu():
    """Uniform fixed-m falls back to hybrid fixed+online via lax.cond on outliers."""
    q, k, v = _inputs(1, 280, 2112, 2, 2, 128, seed=1)
    q = q.at[:, :, 0].multiply(12.0)
    scale = 1.0 / math.sqrt(128)
    out = flash_attention_bshd(
        q,
        k,
        v,
        scale=scale,
        use_fixed_m=True,
        uniform_fixed_m=True,
        interpret=not _on_tpu(),
    )
    _check(out, _reference(q, k, v, scale))

    # Hybrid residual path with mixed heads (head 0 online, head 1 fixed) via mk.
    qh, kh, vh = (jnp.swapaxes(x, 1, 2) for x in (q, k, v))
    mk_mixed = jnp.array([[200.0, 20.0], [0.0, 1.0]], dtype=jnp.float32)
    o_un, m, lse_denom = residual_flash_attention_bhsd(
        qh,
        kh,
        vh,
        scale=scale,
        use_fixed_m=True,
        uniform_fixed_m=False,
        mk=mk_mixed,
        interpret=not _on_tpu(),
    )
    o_norm, _ = partial_to_lse(o_un, m, lse_denom)
    _check(jnp.swapaxes(o_norm, 1, 2), _reference(q, k, v, scale))


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "batch,q_len,kv_len,heads,kv_heads,head_dim,fixed_m,uniform",
    [
        (1, 4133, 4133, 4, 4, 128, True, False),
        (1, 4133, 4133, 4, 4, 128, True, True),
        (1, 4133, 4133, 4, 4, 128, False, False),
        (2, 2600, 2600, 4, 2, 128, True, True),
        (1, 3000, 512, 4, 4, 128, True, False),
        (1, 75600, 512, 1, 1, 128, True, False),
        (1, 2304, 2304, 2, 2, 64, True, True),
        (1, 4133, 4133, 24, 24, 128, True, True),
        (1, 69632, 512, 1, 1, 128, False, False),
    ],
)
def test_matches_reference(
    batch, q_len, kv_len, heads, kv_heads, head_dim, fixed_m, uniform
):
    q, k, v = _inputs(batch, q_len, kv_len, heads, kv_heads, head_dim)
    scale = 1.0 / math.sqrt(head_dim)
    out = jax.jit(
        lambda q, k, v: flash_attention_bshd(
            q, k, v, scale=scale, use_fixed_m=fixed_m, uniform_fixed_m=uniform
        )
    )(q, k, v)
    assert out.dtype == jnp.bfloat16
    _check(out, _reference(q, k, v, scale))


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "seq_len,heads,kv_heads,fixed_m,uniform",
    [
        (4133, 4, 2, False, False),
        (18900, 2, 1, False, False),
        (18900, 2, 1, True, True),
    ],
)
def test_residual_mode_matches_reference(seq_len, heads, kv_heads, fixed_m, uniform):
    q, k, v = _inputs(1, seq_len, seq_len, heads, kv_heads, 128, seed=3)
    scale = 1.0 / math.sqrt(128)

    def _run(q, k, v):
        q, k, v = (jnp.swapaxes(x, 1, 2) for x in (q, k, v))
        return partial_to_lse(
            *residual_flash_attention_bhsd(
                q, k, v, scale=scale, use_fixed_m=fixed_m, uniform_fixed_m=uniform
            )
        )

    o_norm, lse = jax.jit(_run)(q, k, v)
    assert o_norm.dtype == lse.dtype == jnp.float32
    _check(jnp.swapaxes(o_norm, 1, 2), _reference(q, k, v, scale))

    k_rep = jnp.repeat(k, heads // kv_heads, axis=2).astype(jnp.float32)
    s = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32), k_rep) * scale
    ref_lse = jax.nn.logsumexp(s, axis=-1, keepdims=True) * LOG2_E
    np.testing.assert_allclose(np.asarray(lse), np.asarray(ref_lse), atol=1e-2)


@pytest.mark.tpu_test
def test_outlier_heads_fall_back_to_online():
    q, k, v = _inputs(1, 4133, 4133, 4, 4, 128, seed=1)
    q = q.at[:, :, 0].multiply(12.0)
    k = k.at[:, :, 1].add(3.0)
    scale = 1.0 / math.sqrt(128)
    flags = np.asarray(
        fixed_m_operands(
            q.astype(jnp.float32) * (scale * LOG2_E),
            k,
            gate=FIXED_M_SAFE_BOUND,
            seq_axis=1,
        )
    )[1]
    assert flags[0] == 0.0 and flags[1:].min() == 1.0
    for uniform in (False, True):
        out = jax.jit(
            lambda q, k, v, u=uniform: flash_attention_bshd(
                q, k, v, scale=scale, uniform_fixed_m=u
            )
        )(q, k, v)
        _check(out, _reference(q, k, v, scale))


@pytest.mark.tpu_test
def test_fixed_m_gate_boundary_accuracy(monkeypatch):
    rng = np.random.default_rng(0)
    seq_len, num_heads, head_dim = 4133, 2, 128
    scale = 1.0 / math.sqrt(head_dim)

    k_raw = rng.normal(size=(1, seq_len, num_heads, head_dim)).astype(np.float32)
    k_centered = k_raw - k_raw.mean(axis=1, keepdims=True)
    k = jnp.asarray(k_centered, dtype=jnp.bfloat16)
    k32 = k.astype(jnp.float32)
    k_smoothed = k32 - k32.mean(axis=1, keepdims=True)

    q_dir = rng.normal(size=(1, seq_len, num_heads, head_dim)).astype(np.float32)
    q_dir /= np.linalg.norm(q_dir, axis=-1, keepdims=True)
    row_profile = np.geomspace(1e-3, 1.0, seq_len, dtype=np.float32).reshape(
        1, seq_len, 1, 1
    )
    k_max_norm = np.asarray(
        kernel_mod.max_row_norm_per_head(k_smoothed, seq_axis=1), dtype=np.float32
    )
    target_bounds = np.array([195.0, 211.5], dtype=np.float32)
    q_peak_norm = target_bounds / (k_max_norm * scale * LOG2_E)
    q = jnp.asarray(
        q_dir * row_profile * q_peak_norm.reshape(1, 1, num_heads, 1),
        dtype=jnp.bfloat16,
    )
    v = jnp.asarray(
        rng.normal(size=(1, seq_len, num_heads, head_dim)), dtype=jnp.bfloat16
    )

    q_scaled = q.astype(jnp.float32) * (scale * LOG2_E)
    bounds = np.asarray(
        kernel_mod.max_row_norm_per_head(q_scaled, seq_axis=1)
        * kernel_mod.max_row_norm_per_head(k_smoothed, seq_axis=1)
    )
    assert 190.0 < bounds[0] <= FIXED_M_SAFE_BOUND < 210.0 < bounds[1] < 213.0

    mk = fixed_m_operands(q_scaled, k_smoothed, gate=FIXED_M_SAFE_BOUND, seq_axis=1)
    assert list(np.asarray(mk[1])) == [1.0, 0.0]

    ref = np.asarray(_reference(q, k, v, scale), dtype=np.float64)
    ref_row_max = np.abs(ref).max(axis=-1)

    out = np.asarray(
        flash_attention_bshd(q, k, v, scale=scale).astype(jnp.float32),
        dtype=np.float64,
    )
    row_rel_err = np.abs(out - ref).max(axis=-1) / ref_row_max
    assert row_rel_err.max() < 3e-2


def test_block_sizes():
    spec = bs.V7_SPEC
    online = bs.autotune_block_sizes(75600, 128, 2, spec, 75600, "online")
    fixed = bs.autotune_block_sizes(75600, 128, 2, spec, 75600, "fixedm")
    assert online["block_kv"] == fixed["block_kv"] == spec.safe_kv_block
    assert fixed["block_q"] <= 4096
    assert fixed["block_q"] % spec.mxu_dim == 0
    assert online["block_q"] > fixed["block_q"]
    cross = bs.autotune_block_sizes(32760, 128, 2, spec, 512)
    assert cross["block_kv"] == cross["block_kv_compute"] == 512
    assert bs.autotune_block_sizes(32760, 128, 2, spec, 769)["block_kv"] == 769
    tiny = bs.autotune_block_sizes(100, 128, 2, spec, 100)
    assert tiny["block_q"] == 100 and tiny["block_kv"] == 100
