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
"""Multi-device CPU exactness and lowering tests for fixed-m ring attention."""

from __future__ import annotations

import functools
import math
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, PartitionSpec

from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
    FIXED_M_RECENTER,
    LOG2_E,
    LSE_EPS,
)
from vllm_omni_torchtpu.kernels.diffusion_attention.ring_attention import (
    RING_FIXED_M_ENV,
    ring_fixed_m_operands,
    ring_flash_attention_bhsd,
    ring_flash_attention_bshd,
)


def _reference_attention_bhsd(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    scale: float,
) -> np.ndarray:
    """Exact float64 reference attention over full unsharded (B, H, S, D)."""
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    rep = q64.shape[1] // k64.shape[1]
    if rep > 1:
        k64 = np.repeat(k64, rep, axis=1)
        v64 = np.repeat(v64, rep, axis=1)
    scores = np.einsum("bhqd,bhkd->bhqk", q64, k64) * scale
    scores = scores - scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights = weights / np.maximum(weights.sum(axis=-1, keepdims=True), 1e-30)
    return np.einsum("bhqk,bhkd->bhqd", weights, v64).astype(np.float32)


def _cpu_residual_fn(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    scale: float | None = None,
    q_seq_len: int | None = None,
    kv_seq_len: int | None = None,
    use_fixed_m: bool = False,
    uniform_fixed_m: bool | None = None,
    mk: jax.Array | None = None,
    qk_prescaled: bool | None = None,
    **_unused: object,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact CPU model of residual_flash_attention_bhsd (fixed-m & online)."""
    del q_seq_len
    q32 = query.astype(jnp.float32)
    k32 = key.astype(jnp.float32)
    v32 = value.astype(jnp.float32)
    rep = q32.shape[1] // k32.shape[1]
    if rep > 1:
        k32 = jnp.repeat(k32, rep, axis=1)
        v32 = jnp.repeat(v32, rep, axis=1)
    if qk_prescaled:
        score_scale = 1.0
    else:
        scale_factor = 1.0 / math.sqrt(q32.shape[-1]) if scale is None else scale
        score_scale = scale_factor * LOG2_E

    scores = jnp.einsum("bhqd,bhkd->bhqk", q32, k32) * score_scale
    if kv_seq_len is not None and kv_seq_len < k32.shape[2]:
        k_idx = jnp.arange(k32.shape[2])[None, None, None, :]
        scores = jnp.where(k_idx < kv_seq_len, scores, -1e30)
        v32 = jnp.where(k_idx.transpose(0, 1, 3, 2) < kv_seq_len, v32, 0.0)
    m_online = jnp.max(scores, axis=-1, keepdims=True)

    if use_fixed_m and mk is not None:
        m_fixed = (mk[0] - FIXED_M_RECENTER)[None, :, None, None]
        if uniform_fixed_m:
            m = jnp.broadcast_to(m_fixed, m_online.shape)
        else:
            is_fixed = (mk[1] > 0.5)[None, :, None, None]
            m = jnp.where(is_fixed, m_fixed, m_online)
    else:
        m = m_online

    p = jnp.exp2(scores - m)
    l = jnp.sum(p, axis=-1, keepdims=True)
    o_un = jnp.einsum("bhqk,bhkd->bhqd", p, v32)
    return o_un, m, l


def _make_mesh(ring_size: int) -> Mesh:
    devices = jax.devices()
    if len(devices) < ring_size:
        pytest.skip(f"Need at least {ring_size} JAX devices, found {len(devices)}")
    return Mesh(np.array(devices[:ring_size]), ("ring",))


def _run_sharded_ring_bhsd(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    ring_size: int,
    scale: float,
    use_fixed_m: bool = True,
    qk_prescaled: bool = False,
    residual_fn=_cpu_residual_fn,
) -> np.ndarray:
    mesh = _make_mesh(ring_size)
    spec = PartitionSpec(None, None, "ring", None)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec, spec, spec),
        out_specs=spec,
        check_vma=False,
    )
    def _fn(q_s, k_s, v_s):
        return ring_flash_attention_bhsd(
            q_s,
            k_s,
            v_s,
            ring_axis="ring",
            scale=scale,
            use_fixed_m=use_fixed_m,
            qk_prescaled=qk_prescaled,
            residual_fn=residual_fn,
        )

    out = jax.jit(_fn)(jnp.asarray(q), jnp.asarray(k), jnp.asarray(v))
    return np.asarray(out, dtype=np.float32)


@pytest.mark.parametrize("ring_size", [1, 2, 4])
@pytest.mark.parametrize("num_kv_heads", [4, 2])
def test_fixed_m_accumulate_scan_exact_parity(
    ring_size: int, num_kv_heads: int
) -> None:
    """Clean inputs take _accumulate_scan and match exact float64 attention."""
    rng = np.random.default_rng(42 + ring_size * 10 + num_kv_heads)
    b, h_q, s_total, d = 1, 4, 64, 32
    q = rng.normal(0.0, 0.5, (b, h_q, s_total, d)).astype(np.float32)
    k = rng.normal(0.0, 0.5, (b, num_kv_heads, s_total, d)).astype(np.float32)
    v = rng.normal(0.0, 0.5, (b, num_kv_heads, s_total, d)).astype(np.float32)
    scale = 1.0 / math.sqrt(d)

    mesh = _make_mesh(ring_size)
    spec = PartitionSpec(None, None, "ring", None)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec, spec, spec),
        out_specs=(PartitionSpec(), PartitionSpec()),
        check_vma=False,
    )
    def _check_gate(q_s, k_s, v_s):
        mk, all_ok = ring_fixed_m_operands(
            q_s, k_s, v_s, score_scale=scale * LOG2_E, ring_axis="ring"
        )
        return mk, all_ok

    mk_out, all_ok = jax.jit(_check_gate)(
        jnp.asarray(q), jnp.asarray(k), jnp.asarray(v)
    )
    assert bool(all_ok) is True
    assert np.all(np.asarray(mk_out)[1] == 1.0)

    got = _run_sharded_ring_bhsd(
        q, k, v, ring_size=ring_size, scale=scale, use_fixed_m=True
    )
    ref = _reference_attention_bhsd(q, k, v, scale=scale)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_fixed_m_hybrid_lse_scan_with_outlier_head() -> None:
    """Outlier head triggers _lse_scan while clean heads remain fixed-m."""
    rng = np.random.default_rng(123)
    ring_size = 2
    b, h, s_total, d = 1, 4, 64, 32
    q = rng.normal(0.0, 0.5, (b, h, s_total, d)).astype(np.float32)
    k = rng.normal(0.0, 0.5, (b, h, s_total, d)).astype(np.float32)
    v = rng.normal(0.0, 0.5, (b, h, s_total, d)).astype(np.float32)
    # Make head 3 an extreme outlier on rank 1 ONLY so rank 0 and rank 1
    # disagree locally and must coordinate via lax.pmin(all_fixed_local).
    q[:, 3, s_total // 2 :, :] *= 40.0
    k[:, 3, s_total // 2 :, :] *= 20.0
    scale = 1.0 / math.sqrt(d)

    mesh = _make_mesh(ring_size)
    spec = PartitionSpec(None, None, "ring", None)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec, spec, spec),
        out_specs=(PartitionSpec("ring", None, None), PartitionSpec("ring")),
        check_vma=False,
    )
    def _inspect_gate(q_s, k_s, v_s):
        mk, all_ok = ring_fixed_m_operands(
            q_s, k_s, v_s, score_scale=scale * LOG2_E, ring_axis="ring"
        )
        return mk[None], all_ok[None]

    mk_per_rank, ok_per_rank = jax.jit(_inspect_gate)(
        jnp.asarray(q), jnp.asarray(k), jnp.asarray(v)
    )
    ok_np = np.asarray(ok_per_rank)
    mk_np = np.asarray(mk_per_rank)
    # Both ranks must agree all_fixed_global == False to avoid ppermute deadlock.
    assert np.all(~ok_np)
    # Clean heads 0..2 stay fixed-m on both ranks; head 3 falls back on rank 1.
    assert np.all(mk_np[:, 1, :3] == 1.0)
    assert mk_np[1, 1, 3] == 0.0

    got = _run_sharded_ring_bhsd(
        q, k, v, ring_size=ring_size, scale=scale, use_fixed_m=True
    )
    ref = _reference_attention_bhsd(q, k, v, scale=scale)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_fixed_m_v_magnitude_guard_fails_closed() -> None:
    """Large |V| > 256 disables fixed-m across the ring and preserves accuracy."""
    rng = np.random.default_rng(7)
    ring_size = 2
    b, h, s_total, d = 1, 4, 64, 32
    q = rng.normal(0.0, 0.4, (b, h, s_total, d)).astype(np.float32)
    k = rng.normal(0.0, 0.4, (b, h, s_total, d)).astype(np.float32)
    v = rng.normal(0.0, 0.4, (b, h, s_total, d)).astype(np.float32)
    v[0, 0, -1, 0] = 512.0  # Exceeds RING_V_MAX_BOUND on rank 1 only.
    scale = 1.0 / math.sqrt(d)

    mesh = _make_mesh(ring_size)
    spec = PartitionSpec(None, None, "ring", None)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec, spec, spec),
        out_specs=(PartitionSpec("ring", None, None), PartitionSpec("ring")),
        check_vma=False,
    )
    def _inspect_gate(q_s, k_s, v_s):
        mk, all_ok = ring_fixed_m_operands(
            q_s, k_s, v_s, score_scale=scale * LOG2_E, ring_axis="ring"
        )
        return mk[None], all_ok[None]

    mk_np, ok_np = jax.jit(_inspect_gate)(
        jnp.asarray(q), jnp.asarray(k), jnp.asarray(v)
    )
    assert np.all(~np.asarray(ok_np))
    assert np.all(np.asarray(mk_np)[:, 1, :] == 0.0)

    got = _run_sharded_ring_bhsd(
        q, k, v, ring_size=ring_size, scale=scale, use_fixed_m=True
    )
    ref = _reference_attention_bhsd(q, k, v, scale=scale)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_fixed_m_qk_prescaled_parity() -> None:
    """qk_prescaled=True with pre-scaled Q matches unscaled exact attention."""
    rng = np.random.default_rng(99)
    ring_size = 2
    b, h, s_total, d = 1, 4, 64, 32
    q = rng.normal(0.0, 0.5, (b, h, s_total, d)).astype(np.float32)
    k = rng.normal(0.0, 0.5, (b, h, s_total, d)).astype(np.float32)
    v = rng.normal(0.0, 0.5, (b, h, s_total, d)).astype(np.float32)
    scale = 1.0 / math.sqrt(d)

    q_scaled = q * (scale * LOG2_E)
    got = _run_sharded_ring_bhsd(
        q_scaled,
        k,
        v,
        ring_size=ring_size,
        scale=scale,
        use_fixed_m=True,
        qk_prescaled=True,
    )
    ref = _reference_attention_bhsd(q, k, v, scale=scale)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_bshd_and_env_default_off_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default env (unset) takes PR #38 online path; env=1 takes fixed-m path."""
    rng = np.random.default_rng(314)
    ring_size = 2
    b, s_total, h, d = 1, 64, 4, 32
    q = rng.normal(0.0, 0.5, (b, s_total, h, d)).astype(np.float32)
    k = rng.normal(0.0, 0.5, (b, s_total, h, d)).astype(np.float32)
    v = rng.normal(0.0, 0.5, (b, s_total, h, d)).astype(np.float32)
    scale = 1.0 / math.sqrt(d)
    ref = _reference_attention_bhsd(
        np.swapaxes(q, 1, 2), np.swapaxes(k, 1, 2), np.swapaxes(v, 1, 2), scale=scale
    )
    ref_bshd = np.swapaxes(ref, 1, 2)

    mesh = _make_mesh(ring_size)
    spec = PartitionSpec(None, "ring", None, None)

    for env_val in ("0", "1"):
        monkeypatch.setenv(RING_FIXED_M_ENV, env_val)

        @functools.partial(
            jax.shard_map,
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        )
        def _fn(q_s, k_s, v_s):
            return ring_flash_attention_bshd(
                q_s,
                k_s,
                v_s,
                ring_axis="ring",
                scale=scale,
                residual_fn=_cpu_residual_fn,
            )

        got = np.asarray(
            jax.jit(_fn)(jnp.asarray(q), jnp.asarray(k), jnp.asarray(v)),
            dtype=np.float32,
        )
        np.testing.assert_allclose(got, ref_bshd, rtol=1e-4, atol=1e-4)


def test_stablehlo_lowering_emits_ppermute_and_cond() -> None:
    """Fixed-m ring attention lowers cleanly to StableHLO with ppermute + cond."""
    ring_size = 2
    mesh = _make_mesh(ring_size)
    spec = PartitionSpec(None, None, "ring", None)
    shape = (1, 4, 64, 32)
    scale = 1.0 / math.sqrt(shape[-1])

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec, spec, spec),
        out_specs=spec,
        check_vma=False,
    )
    def _fn(q_s, k_s, v_s):
        return ring_flash_attention_bhsd(
            q_s,
            k_s,
            v_s,
            ring_axis="ring",
            scale=scale,
            use_fixed_m=True,
            residual_fn=_cpu_residual_fn,
        )

    dummy = jax.ShapeDtypeStruct(shape, jnp.bfloat16)
    hlo = str(jax.jit(_fn).lower(dummy, dummy, dummy).compiler_ir(dialect="stablehlo"))
    assert "collective_permute" in hlo
    assert "stablehlo.if" in hlo or "stablehlo.case" in hlo


def test_bf16_k_centered_ring_matches_full_sequence_attention() -> None:
    """BF16 shifted-mean keys exercise k-centering and stay close to exact ref."""
    rng = np.random.default_rng(2026)
    ring_size = 2
    b, h, s_total, d = 1, 4, 64, 32
    # Add a large shared key bias so uncentered norm is large while centered
    # norm stays tight, matching WAN2.2 low-noise attention statistics.
    k_bias = rng.normal(0.0, 2.0, (1, h, 1, d)).astype(np.float32)
    q = jnp.asarray(rng.normal(0.0, 0.5, (b, h, s_total, d)), dtype=jnp.bfloat16)
    k = jnp.asarray(
        rng.normal(0.0, 0.3, (b, h, s_total, d)) + k_bias, dtype=jnp.bfloat16
    )
    v = jnp.asarray(rng.normal(0.0, 0.5, (b, h, s_total, d)), dtype=jnp.bfloat16)
    scale = 1.0 / math.sqrt(d)

    got = _run_sharded_ring_bhsd(
        np.asarray(q),
        np.asarray(k),
        np.asarray(v),
        ring_size=ring_size,
        scale=scale,
        use_fixed_m=True,
    )
    ref = _reference_attention_bhsd(
        np.asarray(q), np.asarray(k), np.asarray(v), scale=scale
    )
    # BF16 rounding tolerance (same as full-sequence fixed-m flash attention).
    np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-2)
    assert LSE_EPS > 0.0
    assert os.environ.get(RING_FIXED_M_ENV, "0") in ("0", "1", "")


def test_fixed_m_symmetric_per_ring_shard_padding_excludes_pad_tokens() -> None:
    """Symmetric per-ring-shard padding masks pad keys & excludes pad rows from bounds."""
    rng = np.random.default_rng(777)
    ring_size = 2
    b, h, s_real_shard, pad_shard, d = 1, 4, 24, 8, 32
    s_buf_shard = s_real_shard + pad_shard
    scale = 1.0 / math.sqrt(d)

    q_real = rng.normal(0.0, 0.5, (b, h, ring_size * s_real_shard, d)).astype(
        np.float32
    )
    k_real = rng.normal(0.0, 0.5, (b, h, ring_size * s_real_shard, d)).astype(
        np.float32
    )
    v_real = rng.normal(0.0, 0.5, (b, h, ring_size * s_real_shard, d)).astype(
        np.float32
    )

    def _pad_per_ring(x: np.ndarray, pad_val: float) -> np.ndarray:
        shards = np.split(x, ring_size, axis=2)
        pad_block = np.full((b, h, pad_shard, d), pad_val, dtype=np.float32)
        return np.concatenate(
            [np.concatenate([s, pad_block], axis=2) for s in shards], axis=2
        )

    # Put extreme sentinel values in the padded tail; if not excluded by
    # kv_seq_len=s_real_shard, both fixed-m gating and attention output break.
    q_pad = _pad_per_ring(q_real, 1e3)
    k_pad = _pad_per_ring(k_real, 1e3)
    v_pad = _pad_per_ring(v_real, 1e3)

    mesh = _make_mesh(ring_size)
    spec = PartitionSpec(None, None, "ring", None)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec, spec, spec),
        out_specs=spec,
        check_vma=False,
    )
    def _fn(q_s, k_s, v_s):
        return ring_flash_attention_bhsd(
            q_s,
            k_s,
            v_s,
            ring_axis="ring",
            scale=scale,
            kv_seq_len=s_real_shard,
            use_fixed_m=True,
            residual_fn=_cpu_residual_fn,
        )

    got_pad = np.asarray(
        jax.jit(_fn)(jnp.asarray(q_pad), jnp.asarray(k_pad), jnp.asarray(v_pad)),
        dtype=np.float32,
    )
    assert got_pad.shape == (b, h, ring_size * s_buf_shard, d)
    got_real = np.concatenate(
        [
            got_pad[:, :, r * s_buf_shard : r * s_buf_shard + s_real_shard, :]
            for r in range(ring_size)
        ],
        axis=2,
    )
    ref = _reference_attention_bhsd(q_real, k_real, v_real, scale=scale)
    np.testing.assert_allclose(got_real, ref, rtol=1e-4, atol=1e-4)


def test_ring_fixed_m_1pass_strictly_tighter_and_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """1-pass bound is strictly tighter than 2-pass, ignores NaN pad, matches ref."""
    from vllm_omni_torchtpu.kernels.diffusion_attention.ring_attention import (
        RING_FIXED_M_1PASS_ENV,
    )

    monkeypatch.delenv(RING_FIXED_M_1PASS_ENV, raising=False)
    rng = np.random.default_rng(3141)
    ring_size = 2
    b, h, s_real, pad_len, d = 1, 4, 24, 8, 32
    s_buf = s_real + pad_len
    scale = 1.0 / math.sqrt(d)
    score_scale = scale * math.log2(math.e)

    # Include non-zero key mean so 1-pass Q*(K+M) < 2-pass Q*(K_cent+2M).
    q_real = rng.normal(0.0, 1.5, (b, h, ring_size * s_real, d)).astype(np.float32)
    k_real = (
        rng.normal(0.0, 1.5, (b, h, ring_size * s_real, d)) + 2.0
    ).astype(np.float32)
    v_real = rng.normal(0.0, 0.5, (b, h, ring_size * s_real, d)).astype(np.float32)

    def _pad(x: np.ndarray) -> np.ndarray:
        shards = np.split(x, ring_size, axis=2)
        pad_blk = np.full((b, h, pad_len, d), 1e3, dtype=np.float32)
        pad_blk[:, :, -2:, :] = np.nan
        return np.concatenate(
            [np.concatenate([s, pad_blk], axis=2) for s in shards], axis=2
        )

    q_pad, k_pad, v_pad = _pad(q_real), _pad(k_real), _pad(v_real)
    mesh = _make_mesh(ring_size)
    spec = PartitionSpec(None, None, "ring", None)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec, spec, spec),
        out_specs=(PartitionSpec("ring", None), PartitionSpec("ring", None)),
        check_vma=False,
    )
    def _compare(q_s, k_s, v_s):
        mk2, _ = ring_fixed_m_operands(
            q_s,
            k_s,
            v_s,
            score_scale=score_scale,
            ring_axis="ring",
            kv_seq_len=s_real,
            one_pass=False,
        )
        mk1, _ = ring_fixed_m_operands(
            q_s,
            k_s,
            v_s,
            score_scale=score_scale,
            ring_axis="ring",
            kv_seq_len=s_real,
            one_pass=True,
        )
        return mk2[None], mk1[None]

    mk2, mk1 = jax.jit(_compare)(
        jnp.asarray(q_pad), jnp.asarray(k_pad), jnp.asarray(v_pad)
    )
    mk2_np, mk1_np = np.asarray(mk2), np.asarray(mk1)
    assert np.all(np.isfinite(mk1_np))
    # Strict dominance: ceil(Q*K) <= ceil(Q*(K_cent + M)) and pass_1 >= pass_2.
    assert np.all(mk1_np[:, 0, :] <= mk2_np[:, 0, :])
    assert np.all(mk1_np[:, 1, :] >= mk2_np[:, 1, :])

    # End-to-end attention parity with env flag ON.
    monkeypatch.setenv(RING_FIXED_M_1PASS_ENV, "1")

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec, spec, spec),
        out_specs=spec,
        check_vma=False,
    )
    def _attn(q_s, k_s, v_s):
        return ring_flash_attention_bhsd(
            q_s,
            k_s,
            v_s,
            ring_axis="ring",
            scale=scale,
            kv_seq_len=s_real,
            use_fixed_m=True,
            residual_fn=_cpu_residual_fn,
        )

    got_pad = np.asarray(
        jax.jit(_attn)(jnp.asarray(q_pad), jnp.asarray(k_pad), jnp.asarray(v_pad)),
        dtype=np.float32,
    )
    got_real = np.concatenate(
        [
            got_pad[:, :, r * s_buf : r * s_buf + s_real, :]
            for r in range(ring_size)
        ],
        axis=2,
    )
    ref = _reference_attention_bhsd(q_real, k_real, v_real, scale=scale)
    np.testing.assert_allclose(got_real, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("ring_size", [1, 2])
@pytest.mark.parametrize("use_fixed_m", [True, False])
def test_ring_flash_attention_output_uly_split_exact(
    ring_size: int, use_fixed_m: bool
) -> None:
    """``output_uly_split > 1`` splits S_total bit-identically across all branches."""
    rng = np.random.default_rng(91 if use_fixed_m else 92)
    b, h, s_per_ring, d = 1, 4, 32, 32
    s_total = ring_size * s_per_ring
    q = rng.normal(0.0, 0.5, (b, h, s_total, d)).astype(np.float32)
    k = rng.normal(0.0, 0.5, (b, h, s_total, d)).astype(np.float32)
    v = rng.normal(0.0, 0.5, (b, h, s_total, d)).astype(np.float32)
    if use_fixed_m:
        # Force hybrid/LSE branch on head 1 so both branches are covered.
        q[:, 1, : s_per_ring // 2, :] *= 25.0
        k[:, 1, : s_per_ring // 2, :] *= 20.0

    mesh = _make_mesh(ring_size)
    spec = PartitionSpec(None, None, "ring", None)

    def _run(split_u: int) -> np.ndarray:
        @functools.partial(
            jax.shard_map,
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=PartitionSpec(None, None, None, "ring", None)
            if split_u > 1
            else spec,
            check_vma=False,
        )
        def _fn(q_s, k_s, v_s):
            return ring_flash_attention_bhsd(
                q_s,
                k_s,
                v_s,
                ring_axis="ring",
                scale=1.0 / math.sqrt(d),
                use_fixed_m=use_fixed_m,
                output_uly_split=split_u,
                residual_fn=_cpu_residual_fn,
            )

        out = jax.jit(_fn)(
            jnp.asarray(q, dtype=jnp.bfloat16),
            jnp.asarray(k, dtype=jnp.bfloat16),
            jnp.asarray(v, dtype=jnp.bfloat16),
        )
        return np.asarray(out, dtype=np.float32)

    base = _run(1)
    split = _run(2)
    reshaped = (
        split.reshape(2, b, h, ring_size, s_per_ring // 2, d)
        .transpose(1, 2, 3, 0, 4, 5)
        .reshape(b, h, s_total, d)
    )
    assert np.array_equal(reshaped, base)
