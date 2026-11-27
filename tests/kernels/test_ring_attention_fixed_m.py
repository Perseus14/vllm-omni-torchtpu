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
    BlockSizes,
    _splash_attention_uly_split_forward,
    partial_to_lse,
)
from vllm_omni_torchtpu.kernels.diffusion_attention.ring_attention import (
    RING_FIXED_M_ENV,
    RING_ULYSSES_FUSE_FINAL_NORM_ENV,
    ring_fixed_m_operands,
    ring_fixed_m_operands_from_stats,
    ring_fixed_m_operands_uly_split,
    ring_flash_attention_bhsd,
    ring_flash_attention_bshd,
    ring_flash_attention_uly_split_bhsd,
    ring_ulysses_fuse_final_norm_enabled,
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


def _compute_local_qkv_stats(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    valid_local_len: int,
    cols: int,
) -> np.ndarray:
    """Reference local (B, H, C) f32 stats matching qkv_norm_rope_bhsd contract."""
    # Inputs have shape (B, H, S_local, D).
    b, h, s_local, d = q.shape
    assert cols >= d + 3
    out = np.zeros((b, h, cols), dtype=np.float32)
    if valid_local_len <= 0:
        return out
    qv = q[:, :, :valid_local_len, :].astype(np.float32)
    kv = k[:, :, :valid_local_len, :].astype(np.float32)
    vv = v[:, :, :valid_local_len, :].astype(np.float32)
    out[:, :, :d] = kv.sum(axis=2)
    out[:, :, d] = (qv * qv).sum(axis=-1).max(axis=2)
    out[:, :, d + 1] = (kv * kv).sum(axis=-1).max(axis=2)
    out[:, :, d + 2] = np.abs(vv).max(axis=(2, 3))
    return out


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("uly_size", [1, 2])
@pytest.mark.parametrize("cols_mode", ["min", "aligned"])
def test_ring_fixed_m_operands_from_stats_exact_parity(
    padded: bool, uly_size: int, cols_mode: str
) -> None:
    """``ring_fixed_m_operands_from_stats`` matches 1-pass operands exactly."""
    rng = np.random.default_rng(4242 + int(padded) * 10 + uly_size)
    ring_size = 2
    b, h, d = 1, 8, 32
    shard_real = 24
    pad_per_ring = 8 if padded else 0
    shard_buf = shard_real + pad_per_ring
    s_local = shard_buf // uly_size
    cols = d + 3 if cols_mode == "min" else 2 * d
    scale = 1.0 / math.sqrt(d)
    score_scale = scale * LOG2_E

    q_real = rng.normal(0.0, 0.5, (b, h, ring_size * shard_real, d)).astype(np.float32)
    k_real = (
        rng.normal(0.0, 0.5, (b, h, ring_size * shard_real, d)) + 1.5
    ).astype(np.float32)
    v_real = rng.normal(0.0, 0.5, (b, h, ring_size * shard_real, d)).astype(np.float32)

    def _pad(x: np.ndarray, sentinel: float) -> np.ndarray:
        shards = np.split(x, ring_size, axis=2)
        if pad_per_ring == 0:
            return np.stack(shards, axis=1)
        pad_blk = np.full((b, h, pad_per_ring, d), sentinel, dtype=np.float32)
        pad_blk[:, :, -2:, :] = np.nan
        return np.stack(
            [np.concatenate([s, pad_blk], axis=2) for s in shards], axis=1
        )

    # Shape: (b, ring, h, shard_buf, d)
    q_r = _pad(q_real, 1e3)
    k_r = _pad(k_real, 1e3)
    v_r = _pad(v_real, 1e4)

    # Per-(ring, uly) stats matching valid_local_len = clamp(shard_real - u*s_local).
    stats_ru = np.zeros((b, ring_size, uly_size, h, cols), dtype=np.float32)
    for r in range(ring_size):
        for u in range(uly_size):
            vlen = max(0, min(s_local, shard_real - u * s_local))
            sl = slice(u * s_local, (u + 1) * s_local)
            stats_ru[:, r, u] = _compute_local_qkv_stats(
                q_r[:, r, :, sl, :],
                k_r[:, r, :, sl, :],
                v_r[:, r, :, sl, :],
                valid_local_len=vlen,
                cols=cols,
            )

    # Shard heads across uly for reference post-all_to_all Q/K/V:
    # (b, ring, uly, h // uly, shard_buf, d)
    q_ref_in = q_r.reshape(b, ring_size, uly_size, h // uly_size, shard_buf, d)
    k_ref_in = k_r.reshape(b, ring_size, uly_size, h // uly_size, shard_buf, d)
    v_ref_in = v_r.reshape(b, ring_size, uly_size, h // uly_size, shard_buf, d)

    devs = jax.devices()
    need = ring_size * uly_size
    if len(devs) < need:
        pytest.skip(f"Need {need} JAX devices, found {len(devs)}")
    mesh = Mesh(np.array(devs[:need]).reshape(ring_size, uly_size), ("ring", "uly"))
    spec_qkv = PartitionSpec(None, "ring", "uly", None, None, None)
    spec_st = PartitionSpec(None, "ring", "uly", None, None)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec_qkv, spec_qkv, spec_qkv, spec_st),
        out_specs=(
            PartitionSpec("ring", "uly", None, None),
            PartitionSpec("ring", "uly"),
            PartitionSpec("ring", "uly", None, None),
            PartitionSpec("ring", "uly"),
        ),
        check_vma=False,
    )
    def _compare(q_s, k_s, v_s, st_s):
        mk_ref, ok_ref = ring_fixed_m_operands(
            q_s[:, 0, 0],
            k_s[:, 0, 0],
            v_s[:, 0, 0],
            score_scale=score_scale,
            ring_axis="ring",
            kv_seq_len=shard_real if padded else None,
            one_pass=True,
        )
        mk_st, ok_st = ring_fixed_m_operands_from_stats(
            st_s[:, 0, 0],
            head_dim=d,
            score_scale=score_scale,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=shard_real,
        )
        return (
            mk_ref[None, None],
            ok_ref[None, None],
            mk_st[None, None],
            ok_st[None, None],
        )

    mk_ref, ok_ref, mk_st, ok_st = jax.jit(_compare)(
        jnp.asarray(q_ref_in),
        jnp.asarray(k_ref_in),
        jnp.asarray(v_ref_in),
        jnp.asarray(stats_ru),
    )
    np.testing.assert_array_equal(np.asarray(ok_st), np.asarray(ok_ref))
    np.testing.assert_allclose(np.asarray(mk_st), np.asarray(mk_ref), rtol=0, atol=0)


def test_ring_fixed_m_operands_from_stats_large_v_fails_closed() -> None:
    """Real token |V|>256 on uly_rank=1 flips all_fixed_global=False for its head."""
    rng = np.random.default_rng(7777)
    ring_size, uly_size = 2, 2
    b, h, d = 1, 8, 32
    shard_real, pad_per_ring = 24, 8
    s_local = (shard_real + pad_per_ring) // uly_size
    cols = 2 * d
    score_scale = (1.0 / math.sqrt(d)) * LOG2_E

    q = rng.normal(0.0, 0.4, (b, ring_size, h, shard_real + pad_per_ring, d)).astype(
        np.float32
    )
    k = rng.normal(0.0, 0.4, (b, ring_size, h, shard_real + pad_per_ring, d)).astype(
        np.float32
    )
    v = rng.normal(0.0, 0.4, (b, ring_size, h, shard_real + pad_per_ring, d)).astype(
        np.float32
    )
    # Outlier |V|=300 at last valid token (idx=23 -> uly_rank=1) on head 5, ring 1.
    v[0, 1, 5, shard_real - 1, 0] = 300.0
    # Extreme NaN in pad tail must NOT corrupt any other head.
    v[:, :, :, shard_real:, :] = np.nan

    stats_ru = np.zeros((b, ring_size, uly_size, h, cols), dtype=np.float32)
    for r in range(ring_size):
        for u in range(uly_size):
            vlen = max(0, min(s_local, shard_real - u * s_local))
            sl = slice(u * s_local, (u + 1) * s_local)
            stats_ru[:, r, u] = _compute_local_qkv_stats(
                q[:, r, :, sl, :],
                k[:, r, :, sl, :],
                v[:, r, :, sl, :],
                valid_local_len=vlen,
                cols=cols,
            )

    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(f"Need 4 JAX devices, found {len(devs)}")
    mesh = Mesh(np.array(devs[:4]).reshape(ring_size, uly_size), ("ring", "uly"))

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=PartitionSpec(None, "ring", "uly", None, None),
        out_specs=(
            PartitionSpec("ring", "uly", None, None),
            PartitionSpec("ring", "uly"),
        ),
        check_vma=False,
    )
    def _inspect(st_s):
        mk, ok = ring_fixed_m_operands_from_stats(
            st_s[:, 0, 0],
            head_dim=d,
            score_scale=score_scale,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=shard_real,
        )
        return mk[None, None], ok[None, None]

    mk_np, ok_np = jax.jit(_inspect)(jnp.asarray(stats_ru))
    mk_np = np.asarray(mk_np)
    ok_np = np.asarray(ok_np)
    # uly_rank=0 owns heads 0..3 (clean) -> all_fixed_global=True.
    assert np.all(ok_np[:, 0])
    assert np.all(mk_np[:, 0, 1, :] == 1.0)
    # uly_rank=1 owns heads 4..7; head 5 (local 1) has |V|=300 -> False on both ranks.
    assert np.all(~ok_np[:, 1])
    assert np.all(mk_np[:, 1, 1, 1] == 0.0)
    assert np.all(mk_np[:, 1, 1, [0, 2, 3]] == 1.0)


def _cpu_uly_split_residual_fn(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    uly_size: int,
    mk: jax.Array,
    scale: float | None = None,
    kv_seq_len: int | None = None,
    uniform_fixed_m: bool = True,
    qk_prescaled: bool | None = None,
    **_unused: object,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact CPU model of residual_flash_attention_uly_split_bhsd."""
    b, uh_q, s_local, d_qk = query.shape
    _, uh_kv, _, d_v = value.shape
    h_q = uh_q // uly_size
    h_kv = uh_kv // uly_size
    q_bhsd = query.reshape(b, uly_size, h_q, s_local, d_qk).transpose(0, 2, 1, 3, 4)
    q_bhsd = q_bhsd.reshape(b, h_q, uly_size * s_local, d_qk)
    k_bhsd = key.reshape(b, uly_size, h_kv, s_local, d_qk).transpose(0, 2, 1, 3, 4)
    k_bhsd = k_bhsd.reshape(b, h_kv, uly_size * s_local, d_qk)
    v_bhsd = value.reshape(b, uly_size, h_kv, s_local, d_v).transpose(0, 2, 1, 3, 4)
    v_bhsd = v_bhsd.reshape(b, h_kv, uly_size * s_local, d_v)
    o_un, m_un, l_un = _cpu_residual_fn(
        q_bhsd,
        k_bhsd,
        v_bhsd,
        scale=scale,
        kv_seq_len=kv_seq_len,
        use_fixed_m=True,
        uniform_fixed_m=uniform_fixed_m,
        mk=mk,
        qk_prescaled=qk_prescaled,
    )
    # (B, H_q, U * S_local, D|1) -> (B, U * H_q, D|1, S_local)
    o_out = (
        o_un.reshape(b, h_q, uly_size, s_local, d_v)
        .transpose(0, 2, 1, 4, 3)
        .reshape(b, uh_q, d_v, s_local)
    )
    m_out = (
        m_un.reshape(b, h_q, uly_size, s_local, 1)
        .transpose(0, 2, 1, 4, 3)
        .reshape(b, uh_q, 1, s_local)
    )
    l_out = (
        l_un.reshape(b, h_q, uly_size, s_local, 1)
        .transpose(0, 2, 1, 4, 3)
        .reshape(b, uh_q, 1, s_local)
    )
    return o_out, m_out, l_out


@pytest.mark.parametrize("one_pass", [False, True])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("num_kv_heads", [4, 2])
def test_ring_fixed_m_operands_uly_split_exact_parity(
    one_pass: bool, padded: bool, num_kv_heads: int
) -> None:
    """Native uly-split fixed-m stats match BHSD fixed-m stats (incl. NaN pads)."""
    seed = 700 + int(one_pass) * 10 + int(padded) * 3 + num_kv_heads
    rng = np.random.default_rng(seed)
    ring_size, uly_size = 2, 2
    b, h_q, s_local, d = 1, 4, 16, 32
    s_per_ring = uly_size * s_local  # 32
    kv_seq_len = 24 if padded else None
    scale = 1.0 / math.sqrt(d)
    score_scale = scale * LOG2_E

    q = rng.normal(0.0, 0.7, (b, h_q, ring_size, s_per_ring, d)).astype(np.float32)
    k = rng.normal(0.0, 0.7, (b, num_kv_heads, ring_size, s_per_ring, d)).astype(
        np.float32
    )
    v = rng.normal(0.0, 0.5, (b, num_kv_heads, ring_size, s_per_ring, d)).astype(
        np.float32
    )
    if padded:
        assert kv_seq_len is not None
        q[:, :, :, kv_seq_len:, :] = np.nan
        k[:, :, :, kv_seq_len:, :] = np.nan
        v[:, :, :, kv_seq_len:, :] = np.nan

    q_bhsd = q.reshape(b, h_q, ring_size * s_per_ring, d)
    k_bhsd = k.reshape(b, num_kv_heads, ring_size * s_per_ring, d)
    v_bhsd = v.reshape(b, num_kv_heads, ring_size * s_per_ring, d)

    def _to_uly_split(x: np.ndarray, h: int) -> np.ndarray:
        return (
            x.reshape(b, h, ring_size, uly_size, s_local, d)
            .transpose(0, 3, 1, 2, 4, 5)
            .reshape(b, uly_size * h, ring_size * s_local, d)
        )

    q_us = _to_uly_split(q, h_q)
    k_us = _to_uly_split(k, num_kv_heads)
    v_us = _to_uly_split(v, num_kv_heads)

    mesh = _make_mesh(ring_size)
    spec = PartitionSpec(None, None, "ring", None)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec, spec, spec, spec, spec, spec),
        out_specs=(
            PartitionSpec("ring", None),
            PartitionSpec("ring"),
            PartitionSpec("ring", None),
            PartitionSpec("ring"),
        ),
        check_vma=False,
    )
    def _compare(qb, kb, vb, qu, ku, vu):
        mk_b, ok_b = ring_fixed_m_operands(
            qb,
            kb,
            vb,
            score_scale=score_scale,
            ring_axis="ring",
            kv_seq_len=kv_seq_len,
            one_pass=one_pass,
        )
        mk_u, ok_u = ring_fixed_m_operands_uly_split(
            qu,
            ku,
            vu,
            uly_size=uly_size,
            score_scale=score_scale,
            ring_axis="ring",
            kv_seq_len=kv_seq_len,
            one_pass=one_pass,
        )
        return mk_b[None], ok_b[None], mk_u[None], ok_u[None]

    mk_b, ok_b, mk_u, ok_u = jax.jit(_compare)(
        jnp.asarray(q_bhsd),
        jnp.asarray(k_bhsd),
        jnp.asarray(v_bhsd),
        jnp.asarray(q_us),
        jnp.asarray(k_us),
        jnp.asarray(v_us),
    )
    assert np.all(np.isfinite(np.asarray(mk_u)))
    assert np.array_equal(np.asarray(ok_u), np.asarray(ok_b))
    np.testing.assert_allclose(np.asarray(mk_u), np.asarray(mk_b), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("uniform_fixed_m", [True, False])
@pytest.mark.parametrize("tail_mode", ["none", "aligned", "unaligned"])
def test_splash_attention_uly_split_forward_pallas_interpret(
    uniform_fixed_m: bool, tail_mode: str
) -> None:
    """Pallas interpret=True verifies 5D native uly-split kernel (fixed & hybrid)."""
    mode_off = {"none": 0, "aligned": 1, "unaligned": 2}[tail_mode]
    rng = np.random.default_rng(901 + int(uniform_fixed_m) * 17 + mode_off)
    uly_size, num_q_heads, num_kv_heads, head_dim = 2, 2, 2, 16
    bq, bkv, bkv_compute = 8, 16, 8
    if tail_mode == "none":
        s_local, full_tiles, tail_lens = 32, 2, (0, 0)
    elif tail_mode == "aligned":
        s_local, full_tiles, tail_lens = 40, 2, (8, 8)
    else:
        # u=0 has 8 tail rows, u=1 has 4 valid + 4 NaN pad rows -> tot_tail=12.
        s_local, full_tiles, tail_lens = 40, 2, (8, 4)
    s_main = full_tiles * bkv
    kv_valid = uly_size * s_main + sum(tail_lens)
    scale = 1.0 / math.sqrt(head_dim)
    score_scale = scale * LOG2_E

    q_u = rng.normal(0.0, 0.5, (uly_size, num_q_heads, s_local, head_dim)).astype(
        np.float32
    )
    k_u = rng.normal(0.0, 0.5, (uly_size, num_kv_heads, s_local, head_dim)).astype(
        np.float32
    )
    v_u = rng.normal(0.0, 0.5, (uly_size, num_kv_heads, s_local, head_dim)).astype(
        np.float32
    )
    if not uniform_fixed_m:
        # Head 1 is an extreme outlier handled by online softmax; head 0 stays fixed-m.
        q_u[:, 1] *= 15.0
        k_u[:, 1] *= 10.0

    # Quantize to BF16 before reference so reference matches kernel inputs.
    q_bf = np.asarray(jnp.asarray(q_u, dtype=jnp.bfloat16), dtype=np.float32)
    k_bf = np.asarray(jnp.asarray(k_u, dtype=jnp.bfloat16), dtype=np.float32)
    v_bf = np.asarray(jnp.asarray(v_u, dtype=jnp.bfloat16), dtype=np.float32)

    q_ref_in = q_bf.transpose(1, 0, 2, 3).reshape(
        1, num_q_heads, uly_size * s_local, head_dim
    )
    # Build exact reference over ONLY valid KV tokens (excluding padded tail).
    k_valid_parts = [k_bf[u, :, : s_main + tl, :] for u, tl in enumerate(tail_lens)]
    v_valid_parts = [v_bf[u, :, : s_main + tl, :] for u, tl in enumerate(tail_lens)]
    k_ref_valid = np.concatenate(k_valid_parts, axis=1)[None]
    v_ref_valid = np.concatenate(v_valid_parts, axis=1)[None]
    assert k_ref_valid.shape[2] == kv_valid
    ref_bhsd = _reference_attention_bhsd(
        q_ref_in, k_ref_valid, v_ref_valid, scale=scale
    )

    # Poison padded tail rows with NaN to verify main & tail DMA exclude them.
    q_in = q_bf.copy()
    k_in = k_bf.copy()
    v_in = v_bf.copy()
    for u, tl in enumerate(tail_lens):
        if s_main + tl < s_local:
            k_in[u, :, s_main + tl :, :] = np.nan
            v_in[u, :, s_main + tl :, :] = np.nan

    q_3d = jnp.asarray(
        q_in.reshape(uly_size * num_q_heads, s_local, head_dim), dtype=jnp.bfloat16
    )
    k_3d = jnp.asarray(
        k_in.reshape(uly_size * num_kv_heads, s_local, head_dim), dtype=jnp.bfloat16
    )
    v_3d = jnp.asarray(
        v_in.reshape(uly_size * num_kv_heads, s_local, head_dim), dtype=jnp.bfloat16
    )

    if uniform_fixed_m:
        mk = jnp.array([[20.0, 20.0], [1.0, 1.0]], dtype=jnp.float32)
    else:
        mk = jnp.array([[20.0, 500.0], [1.0, 0.0]], dtype=jnp.float32)

    o_raw, m_raw, l_raw = _splash_attention_uly_split_forward(
        q_3d,
        k_3d,
        v_3d,
        mk,
        BlockSizes(bq, bkv, bkv_compute),
        uly_size=uly_size,
        full_tiles=full_tiles,
        tail_lens=tail_lens,
        score_scale=score_scale,
        uniform_fixed_m=uniform_fixed_m,
        disable_bounds_checks=False,
        skip_device_barrier=False,
        interpret=True,
    )
    o_norm, _ = partial_to_lse(o_raw, m_raw[:, 0:1, :], l_raw[:, 0:1, :])
    got_bhsd = (
        np.asarray(o_norm, dtype=np.float32)
        .reshape(uly_size, num_q_heads, head_dim, s_local)
        .transpose(1, 0, 3, 2)
        .reshape(1, num_q_heads, uly_size * s_local, head_dim)
    )
    assert np.all(np.isfinite(got_bhsd))
    np.testing.assert_allclose(got_bhsd, ref_bhsd, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("ring_size", [1, 2])
@pytest.mark.parametrize("mode", ["clean", "outlier", "large_v"])
def test_ring_flash_attention_uly_split_bhsd_exact_parity(
    ring_size: int, mode: str
) -> None:
    """ring_flash_attention_uly_split_bhsd matches float64 ref across all paths."""
    rng = np.random.default_rng(
        1100 + ring_size * 10 + {"clean": 0, "outlier": 1, "large_v": 2}[mode]
    )
    uly_size = 2
    b, h, s_local, d = 1, 4, 16, 32
    s_per_ring = uly_size * s_local  # 32
    shard_real = 24
    scale = 1.0 / math.sqrt(d)

    q_real = rng.normal(0.0, 0.5, (b, h, ring_size * shard_real, d)).astype(np.float32)
    k_real = rng.normal(0.0, 0.5, (b, h, ring_size * shard_real, d)).astype(np.float32)
    v_real = rng.normal(0.0, 0.5, (b, h, ring_size * shard_real, d)).astype(np.float32)
    if mode == "outlier":
        q_real[:, 2, -shard_real:, :] *= 35.0
        k_real[:, 2, -shard_real:, :] *= 20.0
    elif mode == "large_v":
        v_real[0, 0, shard_real - 1, 0] = 350.0
    ref = _reference_attention_bhsd(q_real, k_real, v_real, scale=scale)

    def _pad_and_split(x: np.ndarray) -> np.ndarray:
        shards = np.split(x, ring_size, axis=2)
        pad_blk = np.full((b, h, s_per_ring - shard_real, d), np.nan, dtype=np.float32)
        padded = np.stack(
            [np.concatenate([s, pad_blk], axis=2) for s in shards], axis=2
        )  # (B, H, R, U*S_local, D)
        return (
            padded.reshape(b, h, ring_size, uly_size, s_local, d)
            .transpose(0, 3, 1, 2, 4, 5)
            .reshape(b, uly_size * h, ring_size * s_local, d)
        )

    q_us = _pad_and_split(q_real)
    k_us = _pad_and_split(k_real)
    v_us = _pad_and_split(v_real)
    mesh = _make_mesh(ring_size)
    spec = PartitionSpec(None, None, "ring", None)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec, spec, spec),
        out_specs=PartitionSpec(None, None, None, "ring"),
        check_vma=False,
    )
    def _fn(qs, ks, vs):
        return ring_flash_attention_uly_split_bhsd(
            qs,
            ks,
            vs,
            uly_size=uly_size,
            ring_axis="ring",
            scale=scale,
            kv_seq_len=shard_real,
            residual_fn=_cpu_uly_split_residual_fn,
        )

    got_raw = np.asarray(
        jax.jit(_fn)(jnp.asarray(q_us), jnp.asarray(k_us), jnp.asarray(v_us)),
        dtype=np.float32,
    )
    # (B, U*H, D, R*S_local) -> (B, H, R, U*S_local, D) -> slice :shard_real
    got_full = (
        got_raw.reshape(b, uly_size, h, d, ring_size, s_local)
        .transpose(0, 2, 4, 1, 5, 3)
        .reshape(b, h, ring_size, s_per_ring, d)
    )
    got_real = got_full[:, :, :, :shard_real, :].reshape(
        b, h, ring_size * shard_real, d
    )
    np.testing.assert_allclose(got_real, ref, rtol=1e-4, atol=1e-4)


def test_ring_ulysses_fuse_final_norm_env_default_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VLLM_OMNI_TPU_RING_ULYSSES_FUSE_FINAL_NORM defaults OFF."""
    monkeypatch.delenv(RING_ULYSSES_FUSE_FINAL_NORM_ENV, raising=False)
    assert ring_ulysses_fuse_final_norm_enabled() is False
    monkeypatch.setenv(RING_ULYSSES_FUSE_FINAL_NORM_ENV, "0")
    assert ring_ulysses_fuse_final_norm_enabled() is False
    monkeypatch.setenv(RING_ULYSSES_FUSE_FINAL_NORM_ENV, "1")
    assert ring_ulysses_fuse_final_norm_enabled() is True


@pytest.mark.parametrize("tail_mode", ["none", "aligned", "unaligned"])
@pytest.mark.parametrize("ring_hops", [1, 2])
def test_splash_attention_uly_split_fused_final_norm_pallas_interpret(
    tail_mode: str, ring_hops: int
) -> None:
    """Pallas interpret=True verifies fused o_init+l_init BF16 norm epilogue."""
    mode_off = {"none": 0, "aligned": 1, "unaligned": 2}[tail_mode]
    rng = np.random.default_rng(1400 + ring_hops * 17 + mode_off)
    uly_size, num_q_heads, num_kv_heads, head_dim = 2, 2, 2, 16
    bq, bkv, bkv_compute = 8, 16, 8
    if tail_mode == "none":
        s_local, full_tiles, tail_lens = 32, 2, (0, 0)
    elif tail_mode == "aligned":
        s_local, full_tiles, tail_lens = 40, 2, (8, 8)
    else:
        s_local, full_tiles, tail_lens = 40, 2, (8, 4)
    s_main = full_tiles * bkv
    scale = 1.0 / math.sqrt(head_dim)
    score_scale = scale * LOG2_E

    q_u = rng.normal(0.0, 0.5, (uly_size, num_q_heads, s_local, head_dim)).astype(
        np.float32
    )
    q_bf = np.asarray(jnp.asarray(q_u, dtype=jnp.bfloat16), dtype=np.float32)
    q_3d = jnp.asarray(
        q_bf.reshape(uly_size * num_q_heads, s_local, head_dim), dtype=jnp.bfloat16
    )

    k_hops_3d = []
    v_hops_3d = []
    k_valid_all = []
    v_valid_all = []
    for _ in range(ring_hops):
        k_u = rng.normal(0.0, 0.5, (uly_size, num_kv_heads, s_local, head_dim)).astype(
            np.float32
        )
        v_u = rng.normal(0.0, 0.5, (uly_size, num_kv_heads, s_local, head_dim)).astype(
            np.float32
        )
        k_bf = np.asarray(jnp.asarray(k_u, dtype=jnp.bfloat16), dtype=np.float32)
        v_bf = np.asarray(jnp.asarray(v_u, dtype=jnp.bfloat16), dtype=np.float32)
        for u, tl in enumerate(tail_lens):
            k_valid_all.append(k_bf[u, :, : s_main + tl, :])
            v_valid_all.append(v_bf[u, :, : s_main + tl, :])
        k_in = k_bf.copy()
        v_in = v_bf.copy()
        for u, tl in enumerate(tail_lens):
            if s_main + tl < s_local:
                k_in[u, :, s_main + tl :, :] = np.nan
                v_in[u, :, s_main + tl :, :] = np.nan
        k_hops_3d.append(
            jnp.asarray(
                k_in.reshape(uly_size * num_kv_heads, s_local, head_dim),
                dtype=jnp.bfloat16,
            )
        )
        v_hops_3d.append(
            jnp.asarray(
                v_in.reshape(uly_size * num_kv_heads, s_local, head_dim),
                dtype=jnp.bfloat16,
            )
        )

    q_ref_in = q_bf.transpose(1, 0, 2, 3).reshape(
        1, num_q_heads, uly_size * s_local, head_dim
    )
    k_ref_valid = np.concatenate(k_valid_all, axis=1)[None]
    v_ref_valid = np.concatenate(v_valid_all, axis=1)[None]
    ref_bhsd = _reference_attention_bhsd(
        q_ref_in, k_ref_valid, v_ref_valid, scale=scale
    )

    mk = jnp.array([[20.0, 20.0], [1.0, 1.0]], dtype=jnp.float32)
    bsizes = BlockSizes(bq, bkv, bkv_compute)

    # Unfused reference path.
    o_sum = None
    l_sum = None
    for kh, vh in zip(k_hops_3d, v_hops_3d):
        o_h, _, l_h = _splash_attention_uly_split_forward(
            q_3d,
            kh,
            vh,
            mk,
            bsizes,
            uly_size=uly_size,
            full_tiles=full_tiles,
            tail_lens=tail_lens,
            score_scale=score_scale,
            uniform_fixed_m=True,
            disable_bounds_checks=False,
            skip_device_barrier=False,
            interpret=True,
        )
        o_sum = o_h if o_sum is None else o_sum + o_h
        l_sum = l_h if l_sum is None else l_sum + l_h
    assert o_sum is not None and l_sum is not None
    l_safe = jnp.maximum(l_sum[:, 0:1, :], LSE_EPS)
    unfused_bf16 = jnp.where(l_sum[:, 0:1, :] > 0.0, o_sum / l_safe, 0.0).astype(
        jnp.bfloat16
    )

    # Fused epilogue path.
    o_acc: jax.Array | None = None
    l_acc: jax.Array | None = None
    for hop_idx, (kh, vh) in enumerate(zip(k_hops_3d, v_hops_3d)):
        is_last = hop_idx == ring_hops - 1
        o_curr, _, l_curr = _splash_attention_uly_split_forward(
            q_3d,
            kh,
            vh,
            mk,
            bsizes,
            uly_size=uly_size,
            full_tiles=full_tiles,
            tail_lens=tail_lens,
            score_scale=score_scale,
            uniform_fixed_m=True,
            o_init=o_acc,
            l_init=l_acc,
            emit_norm_dtype=jnp.bfloat16 if is_last else None,
            disable_bounds_checks=False,
            skip_device_barrier=False,
            interpret=True,
        )
        o_acc, l_acc = o_curr, l_curr
    assert o_acc is not None
    assert o_acc.dtype == jnp.bfloat16
    assert np.all(np.isfinite(np.asarray(o_acc, dtype=np.float32)))
    np.testing.assert_allclose(
        np.asarray(o_acc, dtype=np.float32),
        np.asarray(unfused_bf16, dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )

    got_bhsd = (
        np.asarray(o_acc, dtype=np.float32)
        .reshape(uly_size, num_q_heads, head_dim, s_local)
        .transpose(1, 0, 3, 2)
        .reshape(1, num_q_heads, uly_size * s_local, head_dim)
    )
    np.testing.assert_allclose(got_bhsd, ref_bhsd, rtol=2e-2, atol=2e-2)
