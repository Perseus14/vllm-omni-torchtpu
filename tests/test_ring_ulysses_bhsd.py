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
"""8-device CPU exactness & StableHLO tests for fused 2D Ulysses + Ring op."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, PartitionSpec

from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
    FIXED_M_RECENTER,
    LOG2_E,
)
from vllm_omni_torchtpu.ring_ulysses_bhsd import (
    RING_ULYSSES_NATIVE_SPLIT_ENV,
    _ring_ulysses_attention_body,
    ring_ulysses_native_split_enabled,
)


def _reference_attention_bshd(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    scale: float,
) -> np.ndarray:
    """Exact float64 reference attention over full unsharded (B, S, H, D)."""
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    scores = np.einsum("bqhd,bkhd->bhqk", q64, k64) * scale
    scores = scores - scores.max(axis=-1, keepdims=True)
    w = np.exp(scores)
    w = w / np.maximum(w.sum(axis=-1, keepdims=True), 1e-30)
    return np.einsum("bhqk,bkhd->bqhd", w, v64).astype(np.float32)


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
    del q_seq_len
    q32 = query.astype(jnp.float32)
    k32 = key.astype(jnp.float32)
    v32 = value.astype(jnp.float32)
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


def _make_mesh_3d(outer: int, ring: int, uly: int) -> Mesh:
    need = outer * ring * uly
    devs = jax.devices()
    if len(devs) < need:
        pytest.skip(f"Need {need} JAX devices, found {len(devs)}")
    return Mesh(
        np.array(devs[:need]).reshape(outer, ring, uly), ("batch", "ring", "uly")
    )


@pytest.mark.parametrize("qk_head_major", [True, False])
@pytest.mark.parametrize("qk_prescaled", [False, True])
def test_fused_2d_ring_ulysses_exact_parity(
    qk_head_major: bool, qk_prescaled: bool
) -> None:
    """8-device (2, 2, 2) fused Ulysses-2 + Ring matches exact float64 attention."""
    rng = np.random.default_rng(100 + int(qk_head_major) * 10 + int(qk_prescaled))
    outer, ring, uly = 2, 2, 2
    s_local, heads, head_dim = 16, 8, 32
    s_total = ring * uly * s_local
    scale = 1.0 / math.sqrt(head_dim)

    q_full = rng.normal(0.0, 0.5, (outer, s_total, heads, head_dim)).astype(np.float32)
    k_full = rng.normal(0.0, 0.5, (outer, s_total, heads, head_dim)).astype(np.float32)
    v_full = rng.normal(0.0, 0.5, (outer, s_total, heads, head_dim)).astype(np.float32)
    ref = _reference_attention_bshd(q_full, k_full, v_full, scale=scale)

    q_in_full = q_full * (scale * LOG2_E) if qk_prescaled else q_full

    # Shard sequence across (ring, uly): (outer, ring, uly, s_local, heads, head_dim).
    def _shard_seq(x: np.ndarray) -> np.ndarray:
        return x.reshape(outer, ring, uly, s_local, heads, head_dim)

    q_sh = _shard_seq(q_in_full)
    k_sh = _shard_seq(k_full)
    v_sh = _shard_seq(v_full)
    if qk_head_major:
        q_sh = q_sh.transpose(0, 1, 2, 4, 3, 5)
        k_sh = k_sh.transpose(0, 1, 2, 4, 3, 5)

    # Pack dummy q/k + real v into qkv last third: (outer, ring, uly, s_local, 3*H*D).
    zeros = np.zeros((outer, ring, uly, s_local, heads * head_dim), dtype=np.float32)
    v_flat = v_sh.reshape(outer, ring, uly, s_local, heads * head_dim)
    qkv_sh = np.concatenate([zeros, zeros, v_flat], axis=-1)

    mesh = _make_mesh_3d(outer, ring, uly)
    spec_qk = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec_qk, spec_qk, spec_2d),
        out_specs=spec_2d,
        check_vma=False,
    )
    def _fn(q_s, k_s, qkv_s):
        out = _ring_ulysses_attention_body(
            q_s[0, 0, 0],
            k_s[0, 0, 0],
            qkv_s[0, 0, 0],
            heads=heads,
            head_dim=head_dim,
            scale=scale,
            qk_head_major=qk_head_major,
            qk_prescaled=qk_prescaled,
            use_fixed_m=True,
            residual_fn=_cpu_residual_fn,
        )
        return out[None, None, None]

    got = np.asarray(
        jax.jit(_fn)(jnp.asarray(q_sh), jnp.asarray(k_sh), jnp.asarray(qkv_sh)),
        dtype=np.float32,
    ).reshape(outer, s_total, heads, head_dim)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_fused_2d_ring_ulysses_outlier_head_and_large_v_fallback() -> None:
    """Outlier head & |V|>256 both fall back cleanly to hybrid/online LSE merge."""
    rng = np.random.default_rng(555)
    outer, ring, uly = 2, 2, 2
    s_local, heads, head_dim = 16, 8, 32
    s_total = ring * uly * s_local
    scale = 1.0 / math.sqrt(head_dim)

    q_full = rng.normal(0.0, 0.5, (outer, s_total, heads, head_dim)).astype(np.float32)
    k_full = rng.normal(0.0, 0.5, (outer, s_total, heads, head_dim)).astype(np.float32)
    v_full = rng.normal(0.0, 0.5, (outer, s_total, heads, head_dim)).astype(np.float32)
    # Outlier head 5 on ring rank 1 + huge |V| on one token -> fails both gates.
    q_full[:, s_total // 2 :, 5, :] *= 35.0
    k_full[:, s_total // 2 :, 5, :] *= 20.0
    v_full[0, -1, 0, 0] = 400.0

    ref = _reference_attention_bshd(q_full, k_full, v_full, scale=scale)
    q_sh = q_full.reshape(outer, ring, uly, s_local, heads, head_dim).transpose(
        0, 1, 2, 4, 3, 5
    )
    k_sh = k_full.reshape(outer, ring, uly, s_local, heads, head_dim).transpose(
        0, 1, 2, 4, 3, 5
    )
    zeros = np.zeros((outer, ring, uly, s_local, heads * head_dim), dtype=np.float32)
    v_flat = v_full.reshape(outer, ring, uly, s_local, heads * head_dim)
    qkv_sh = np.concatenate([zeros, zeros, v_flat], axis=-1)

    mesh = _make_mesh_3d(outer, ring, uly)
    spec_qk = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec_qk, spec_qk, spec_2d),
        out_specs=spec_2d,
        check_vma=False,
    )
    def _fn(q_s, k_s, qkv_s):
        out = _ring_ulysses_attention_body(
            q_s[0, 0, 0],
            k_s[0, 0, 0],
            qkv_s[0, 0, 0],
            heads=heads,
            head_dim=head_dim,
            scale=scale,
            qk_head_major=True,
            use_fixed_m=True,
            residual_fn=_cpu_residual_fn,
        )
        return out[None, None, None]

    got = np.asarray(
        jax.jit(_fn)(jnp.asarray(q_sh), jnp.asarray(k_sh), jnp.asarray(qkv_sh)),
        dtype=np.float32,
    ).reshape(outer, s_total, heads, head_dim)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_fused_2d_ring_ulysses_symmetric_per_ring_shard_padding() -> None:
    """Symmetric per-ring-shard F5b padding masks pad keys & excludes pad rows."""
    rng = np.random.default_rng(888)
    outer, ring, uly = 2, 2, 2
    shard_real, pad_per_ring, heads, head_dim = 24, 8, 8, 32
    shard_buf = shard_real + pad_per_ring  # 32 -> 16 per uly rank
    s_local = shard_buf // uly
    scale = 1.0 / math.sqrt(head_dim)

    q_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    k_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    v_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    ref = _reference_attention_bshd(q_real, k_real, v_real, scale=scale)

    def _pad_and_shard(x: np.ndarray, sentinel: float) -> np.ndarray:
        shards = np.split(x, ring, axis=1)
        pad_blk = np.full(
            (outer, pad_per_ring, heads, head_dim), sentinel, dtype=np.float32
        )
        padded = np.stack(
            [np.concatenate([s, pad_blk], axis=1) for s in shards], axis=1
        )
        return padded.reshape(outer, ring, uly, s_local, heads, head_dim)

    q_sh = _pad_and_shard(q_real, 1e3).transpose(0, 1, 2, 4, 3, 5)
    k_sh = _pad_and_shard(k_real, 1e3).transpose(0, 1, 2, 4, 3, 5)
    v_sh = _pad_and_shard(v_real, 1e3)
    zeros = np.zeros((outer, ring, uly, s_local, heads * head_dim), dtype=np.float32)
    qkv_sh = np.concatenate(
        [zeros, zeros, v_sh.reshape(outer, ring, uly, s_local, heads * head_dim)],
        axis=-1,
    )

    mesh = _make_mesh_3d(outer, ring, uly)
    spec_qk = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec_qk, spec_qk, spec_2d),
        out_specs=spec_2d,
        check_vma=False,
    )
    def _fn(q_s, k_s, qkv_s):
        out = _ring_ulysses_attention_body(
            q_s[0, 0, 0],
            k_s[0, 0, 0],
            qkv_s[0, 0, 0],
            heads=heads,
            head_dim=head_dim,
            scale=scale,
            qk_head_major=True,
            kv_seq_len=shard_real,
            use_fixed_m=True,
            residual_fn=_cpu_residual_fn,
        )
        return out[None, None, None]

    got_pad = np.asarray(
        jax.jit(_fn)(jnp.asarray(q_sh), jnp.asarray(k_sh), jnp.asarray(qkv_sh)),
        dtype=np.float32,
    ).reshape(outer, ring, shard_buf, heads, head_dim)
    got_real = got_pad[:, :, :shard_real, :, :].reshape(
        outer, ring * shard_real, heads, head_dim
    )
    np.testing.assert_allclose(got_real, ref, rtol=1e-4, atol=1e-4)


def test_fused_2d_ring_ulysses_stablehlo_lowering() -> None:
    """Single fused op emits all_to_all + collective_permute + cond in StableHLO."""
    outer, ring, uly = 2, 2, 2
    s_local, heads, head_dim = 16, 8, 32
    scale = 1.0 / math.sqrt(head_dim)
    mesh = _make_mesh_3d(outer, ring, uly)
    spec_qk = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec_qk, spec_qk, spec_2d),
        out_specs=spec_2d,
        check_vma=False,
    )
    def _fn(q_s, k_s, qkv_s):
        out = _ring_ulysses_attention_body(
            q_s[0, 0, 0],
            k_s[0, 0, 0],
            qkv_s[0, 0, 0],
            heads=heads,
            head_dim=head_dim,
            scale=scale,
            qk_head_major=True,
            use_fixed_m=True,
            residual_fn=_cpu_residual_fn,
        )
        return out[None, None, None]

    q_s = jax.ShapeDtypeStruct(
        (outer, ring, uly, heads, s_local, head_dim), jnp.bfloat16
    )
    qkv_s = jax.ShapeDtypeStruct(
        (outer, ring, uly, s_local, 3 * heads * head_dim), jnp.bfloat16
    )
    hlo = str(jax.jit(_fn).lower(q_s, q_s, qkv_s).compiler_ir(dialect="stablehlo"))
    assert "stablehlo.all_to_all" in hlo
    assert "stablehlo.collective_permute" in hlo
    assert "stablehlo.if" in hlo or "stablehlo.case" in hlo


@pytest.mark.parametrize("padded", [False, True])
def test_fused_2d_ring_ulysses_v_head_major_exact_parity(padded: bool) -> None:
    """v_head_major=True matches float64 ref, masks pad tails, emits no partition_id."""
    rng = np.random.default_rng(1777 + int(padded))
    outer, ring, uly = 2, 2, 2
    shard_real = 24
    pad_per_ring = 8 if padded else 0
    heads, head_dim = 8, 32
    s_local = (shard_real + pad_per_ring) // uly
    kv_seq_len = shard_real if padded else None
    scale = 1.0 / math.sqrt(head_dim)

    q_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    k_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    v_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    ref = _reference_attention_bshd(q_real, k_real, v_real, scale=scale)

    def _pad_and_shard(x: np.ndarray, *, pad_val: float) -> np.ndarray:
        shards = np.split(x, ring, axis=1)
        if pad_per_ring == 0:
            padded_arr = np.stack(shards, axis=1)
        else:
            pad_blk = np.full(
                (outer, pad_per_ring, heads, head_dim), pad_val, dtype=np.float32
            )
            pad_blk[:, -2:, :, :] = np.nan
            padded_arr = np.stack(
                [np.concatenate([s, pad_blk], axis=1) for s in shards], axis=1
            )
        return padded_arr.reshape(outer, ring, uly, s_local, heads, head_dim)

    q_hm = _pad_and_shard(q_real, pad_val=1e3).transpose(0, 1, 2, 4, 3, 5)
    k_hm = _pad_and_shard(k_real, pad_val=1e3).transpose(0, 1, 2, 4, 3, 5)
    v_hm = _pad_and_shard(v_real, pad_val=1e4).transpose(0, 1, 2, 4, 3, 5)

    mesh = _make_mesh_3d(outer, ring, uly)
    spec_hm = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec_hm, spec_hm, spec_hm),
        out_specs=spec_2d,
        check_vma=False,
    )
    def _fn(q_s, k_s, v_s):
        out = _ring_ulysses_attention_body(
            q_s[0, 0, 0],
            k_s[0, 0, 0],
            v_s[0, 0, 0],
            heads=heads,
            head_dim=head_dim,
            scale=scale,
            qk_head_major=True,
            v_head_major=True,
            kv_seq_len=kv_seq_len,
            use_fixed_m=True,
            residual_fn=_cpu_residual_fn,
        )
        return out[None, None, None]

    jitted = jax.jit(_fn)
    got_pad = np.asarray(
        jitted(jnp.asarray(q_hm), jnp.asarray(k_hm), jnp.asarray(v_hm)),
        dtype=np.float32,
    ).reshape(outer, ring, shard_real + pad_per_ring, heads, head_dim)
    got_real = got_pad[:, :, :shard_real, :, :].reshape(
        outer, ring * shard_real, heads, head_dim
    )
    np.testing.assert_allclose(got_real, ref, rtol=1e-4, atol=1e-4)

    # Real token |V|=300 at last valid position must still match ref via fallback.
    v_out = v_real.copy()
    v_out[:, shard_real - 1, 0, 0] = 300.0
    v_hm_out = _pad_and_shard(v_out, pad_val=1e4).transpose(0, 1, 2, 4, 3, 5)
    got_out_pad = np.asarray(
        jitted(jnp.asarray(q_hm), jnp.asarray(k_hm), jnp.asarray(v_hm_out)),
        dtype=np.float32,
    ).reshape(outer, ring, shard_real + pad_per_ring, heads, head_dim)
    got_out_real = got_out_pad[:, :, :shard_real, :, :].reshape(
        outer, ring * shard_real, heads, head_dim
    )
    ref_out = _reference_attention_bshd(q_real, k_real, v_out, scale=scale)
    np.testing.assert_allclose(got_out_real, ref_out, rtol=1e-3, atol=1e-3)

    # TorchTPU's pallas.jax_op SPMD partitioner rejects stablehlo.partition_id.
    v_spec = jax.ShapeDtypeStruct(q_hm.shape, jnp.bfloat16)
    hlo = str(jitted.lower(v_spec, v_spec, v_spec).compiler_ir(dialect="stablehlo"))
    assert "stablehlo.partition_id" not in hlo


@pytest.mark.parametrize("use_fixed_m", [True, False])
@pytest.mark.parametrize("v_head_major", [False, True])
def test_fused_2d_ring_ulysses_output_slice_a2a_bit_exact(
    monkeypatch: pytest.MonkeyPatch, use_fixed_m: bool, v_head_major: bool
) -> None:
    """``output_slice_a2a=True`` is 0-ULP bit-identical to baseline (incl. outlier)."""
    if v_head_major and use_fixed_m:
        monkeypatch.setenv("VLLM_OMNI_TPU_RING_FIXED_M_1PASS", "1")
    rng = np.random.default_rng(1234 if use_fixed_m else 5678)
    outer, ring, uly = 2, 2, 2
    shard_real, pad_per_ring, heads, head_dim = 24, 8, 8, 32
    shard_buf = shard_real + pad_per_ring
    s_local = shard_buf // uly
    scale = 1.0 / math.sqrt(head_dim)

    def _pad(x: np.ndarray, sentinel: float) -> np.ndarray:
        shards = np.split(x, ring, axis=1)
        blk = np.full(
            (outer, pad_per_ring, heads, head_dim), sentinel, dtype=np.float32
        )
        return np.stack(
            [np.concatenate([s, blk], axis=1) for s in shards], axis=1
        ).reshape(outer, ring, uly, s_local, heads, head_dim)

    q_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    k_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    v_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    if use_fixed_m:
        # Trigger _lse_scan outlier fallback path on one head/rank.
        q_real[:, shard_real:, 3, :] *= 30.0
        k_real[:, shard_real:, 3, :] *= 20.0
    q_bf = np.asarray(jnp.asarray(q_real, dtype=jnp.bfloat16), dtype=np.float32)
    k_bf = np.asarray(jnp.asarray(k_real, dtype=jnp.bfloat16), dtype=np.float32)
    v_bf = np.asarray(jnp.asarray(v_real, dtype=jnp.bfloat16), dtype=np.float32)
    ref = _reference_attention_bshd(q_bf, k_bf, v_bf, scale=scale)

    q_sh = _pad(q_real, 1e3).transpose(0, 1, 2, 4, 3, 5)
    k_sh = _pad(k_real, 1e3).transpose(0, 1, 2, 4, 3, 5)
    if v_head_major:
        qkv_sh = _pad(v_real, 1e3).transpose(0, 1, 2, 4, 3, 5)
    else:
        v_sh = _pad(v_real, 1e3).reshape(outer, ring, uly, s_local, heads * head_dim)
        zeros = np.zeros_like(v_sh)
        qkv_sh = np.concatenate([zeros, zeros, v_sh], axis=-1)

    mesh = _make_mesh_3d(outer, ring, uly)
    spec_qk = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)
    spec_v = spec_qk if v_head_major else spec_2d

    def _run(slice_a2a: bool) -> np.ndarray:
        @functools.partial(
            jax.shard_map,
            mesh=mesh,
            in_specs=(spec_qk, spec_qk, spec_v),
            out_specs=spec_2d,
            check_vma=False,
        )
        def _fn(q_s, k_s, qkv_s):
            out = _ring_ulysses_attention_body(
                q_s[0, 0, 0],
                k_s[0, 0, 0],
                qkv_s[0, 0, 0],
                heads=heads,
                head_dim=head_dim,
                scale=scale,
                qk_head_major=True,
                v_head_major=v_head_major,
                kv_seq_len=shard_real,
                use_fixed_m=use_fixed_m,
                output_slice_a2a=slice_a2a,
                residual_fn=_cpu_residual_fn,
            )
            return out[None, None, None]

        arr = jax.jit(_fn)(
            jnp.asarray(q_sh, dtype=jnp.bfloat16),
            jnp.asarray(k_sh, dtype=jnp.bfloat16),
            jnp.asarray(qkv_sh, dtype=jnp.bfloat16),
        )
        return np.asarray(arr, dtype=np.float32)

    base = _run(False)
    cand = _run(True)
    assert np.array_equal(cand, base, equal_nan=True)

    got_real = cand.reshape(outer, ring, shard_buf, heads, head_dim)[
        :, :, :shard_real, :, :
    ].reshape(outer, ring * shard_real, heads, head_dim)
    np.testing.assert_allclose(got_real, ref, rtol=2e-2, atol=2e-2)


def _has_slice_output_a2a(hlo_text: str) -> bool:
    return any(
        '"stablehlo.all_to_all"' in line
        and "concat_dimension = 0 : i64" in line
        and "split_dimension = 0 : i64" in line
        for line in hlo_text.splitlines()
    )


def test_fused_2d_ring_ulysses_output_slice_a2a_env_and_stablehlo(monkeypatch) -> None:
    """Env flag activates split/concat dim=0 only when s_local % 128 == 0."""
    outer, ring, uly = 2, 2, 2
    heads, head_dim = 8, 32
    mesh = _make_mesh_3d(outer, ring, uly)
    spec_qk = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)

    def _lower_hlo(s_local: int) -> str:
        @functools.partial(
            jax.shard_map,
            mesh=mesh,
            in_specs=(spec_qk, spec_qk, spec_2d),
            out_specs=spec_2d,
            check_vma=False,
        )
        def _fn(q_s, k_s, qkv_s):
            out = _ring_ulysses_attention_body(
                q_s[0, 0, 0],
                k_s[0, 0, 0],
                qkv_s[0, 0, 0],
                heads=heads,
                head_dim=head_dim,
                scale=1.0 / math.sqrt(head_dim),
                qk_head_major=True,
                use_fixed_m=True,
                residual_fn=_cpu_residual_fn,
            )
            return out[None, None, None]

        q_s = jax.ShapeDtypeStruct(
            (outer, ring, uly, heads, s_local, head_dim), jnp.bfloat16
        )
        qkv_s = jax.ShapeDtypeStruct(
            (outer, ring, uly, s_local, 3 * heads * head_dim), jnp.bfloat16
        )
        return str(jax.jit(_fn).lower(q_s, q_s, qkv_s).compiler_ir(dialect="stablehlo"))

    monkeypatch.setenv("VLLM_OMNI_TPU_RING_OUTPUT_SLICE_A2A", "1")
    hlo_aligned = _lower_hlo(128)
    assert _has_slice_output_a2a(hlo_aligned)
    hlo_unaligned = _lower_hlo(16)
    assert not _has_slice_output_a2a(hlo_unaligned)

    monkeypatch.setenv("VLLM_OMNI_TPU_RING_OUTPUT_SLICE_A2A", "0")
    hlo_off = _lower_hlo(128)
    assert not _has_slice_output_a2a(hlo_off)


def _make_sharded_qkv_stats(
    q_hm: np.ndarray,
    k_hm: np.ndarray,
    v_hm: np.ndarray,
    *,
    shard_real: int,
    cols: int,
) -> np.ndarray:
    """Compute local (outer, ring, uly, H, C) f32 stats matching qkv_norm_rope_bhsd."""
    outer, ring, uly, heads, s_local, head_dim = q_hm.shape
    stats = np.zeros((outer, ring, uly, heads, cols), dtype=np.float32)
    for u in range(uly):
        vlen = max(0, min(s_local, shard_real - u * s_local))
        if vlen <= 0:
            continue
        qv = q_hm[:, :, u, :, :vlen, :].astype(np.float32)
        kv = k_hm[:, :, u, :, :vlen, :].astype(np.float32)
        vv = v_hm[:, :, u, :, :vlen, :].astype(np.float32)
        stats[:, :, u, :, :head_dim] = kv.sum(axis=-2)
        stats[:, :, u, :, head_dim] = (qv * qv).sum(axis=-1).max(axis=-1)
        stats[:, :, u, :, head_dim + 1] = (kv * kv).sum(axis=-1).max(axis=-1)
        stats[:, :, u, :, head_dim + 2] = np.abs(vv).max(axis=(-2, -1))
    return stats


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("qk_prescaled", [False, True])
@pytest.mark.parametrize("output_slice_a2a", [False, True])
def test_fused_2d_ring_ulysses_precomputed_stats_bit_exact_vs_1pass(
    monkeypatch: pytest.MonkeyPatch,
    padded: bool,
    qk_prescaled: bool,
    output_slice_a2a: bool,
) -> None:
    """precomputed_stats matches 1PASS to 0 ULP and handles |V|>256 fallback."""
    monkeypatch.setenv("VLLM_OMNI_TPU_RING_FIXED_M_1PASS", "1")
    rng = np.random.default_rng(
        9000 + int(padded) * 100 + int(qk_prescaled) * 10 + int(output_slice_a2a)
    )
    outer, ring, uly = 2, 2, 2
    shard_real = 24
    pad_per_ring = 8 if padded else 0
    shard_buf = shard_real + pad_per_ring
    s_local = shard_buf // uly
    heads, head_dim = 8, 32
    kv_seq_len = shard_real if padded else None
    scale = 1.0 / math.sqrt(head_dim)

    q_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    k_real = (
        rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)) + 1.0
    ).astype(np.float32)
    v_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    q_in_real = q_real * (scale * LOG2_E) if qk_prescaled else q_real

    def _pad_and_shard(x: np.ndarray, *, pad_val: float) -> np.ndarray:
        shards = np.split(x, ring, axis=1)
        if pad_per_ring == 0:
            arr = np.stack(shards, axis=1)
        else:
            pad_blk = np.full(
                (outer, pad_per_ring, heads, head_dim), pad_val, dtype=np.float32
            )
            pad_blk[:, -2:, :, :] = np.nan
            arr = np.stack(
                [np.concatenate([s, pad_blk], axis=1) for s in shards], axis=1
            )
        return arr.reshape(outer, ring, uly, s_local, heads, head_dim).transpose(
            0, 1, 2, 4, 3, 5
        )

    # Round to bf16 first so stats match exact bf16 inputs consumed by attention.
    q_hm = np.asarray(
        jnp.asarray(_pad_and_shard(q_in_real, pad_val=1e3), dtype=jnp.bfloat16)
    )
    k_hm = np.asarray(
        jnp.asarray(_pad_and_shard(k_real, pad_val=1e3), dtype=jnp.bfloat16)
    )
    v_hm = np.asarray(
        jnp.asarray(_pad_and_shard(v_real, pad_val=1e4), dtype=jnp.bfloat16)
    )
    stats_sh = _make_sharded_qkv_stats(
        q_hm, k_hm, v_hm, shard_real=shard_real, cols=2 * head_dim
    )

    mesh = _make_mesh_3d(outer, ring, uly)
    spec_hm = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec_hm, spec_hm, spec_hm),
        out_specs=spec_2d,
        check_vma=False,
    )
    def _run_1pass(q_s, k_s, v_s):
        out = _ring_ulysses_attention_body(
            q_s[0, 0, 0],
            k_s[0, 0, 0],
            v_s[0, 0, 0],
            heads=heads,
            head_dim=head_dim,
            scale=scale,
            qk_head_major=True,
            v_head_major=True,
            qk_prescaled=qk_prescaled,
            kv_seq_len=kv_seq_len,
            use_fixed_m=True,
            output_slice_a2a=output_slice_a2a,
            residual_fn=_cpu_residual_fn,
        )
        return out[None, None, None]

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec_hm, spec_hm, spec_hm, spec_2d),
        out_specs=spec_2d,
        check_vma=False,
    )
    def _run_stats(q_s, k_s, v_s, st_s):
        out = _ring_ulysses_attention_body(
            q_s[0, 0, 0],
            k_s[0, 0, 0],
            v_s[0, 0, 0],
            heads=heads,
            head_dim=head_dim,
            scale=scale,
            qk_head_major=True,
            v_head_major=True,
            qk_prescaled=qk_prescaled,
            kv_seq_len=kv_seq_len,
            use_fixed_m=True,
            output_slice_a2a=output_slice_a2a,
            precomputed_stats=st_s[0, 0, 0],
            residual_fn=_cpu_residual_fn,
        )
        return out[None, None, None]

    q_j, k_j, v_j = (
        jnp.asarray(q_hm, dtype=jnp.bfloat16),
        jnp.asarray(k_hm, dtype=jnp.bfloat16),
        jnp.asarray(v_hm, dtype=jnp.bfloat16),
    )
    base = np.asarray(jax.jit(_run_1pass)(q_j, k_j, v_j), dtype=np.float32)
    cand = np.asarray(
        jax.jit(_run_stats)(q_j, k_j, v_j, jnp.asarray(stats_sh)), dtype=np.float32
    )
    # 0-ULP bit-identical on real tokens (and pad rows too!).
    cand_real = cand.reshape(outer, ring, shard_buf, heads, head_dim)[
        :, :, :shard_real, :, :
    ]
    base_real = base.reshape(outer, ring, shard_buf, heads, head_dim)[
        :, :, :shard_real, :, :
    ]
    assert np.array_equal(cand_real, base_real)

    # Real token |V|=300 at last valid token (uly_rank=1) must fall back accurately.
    v_out = v_real.copy()
    v_out[:, shard_real - 1, 5, 0] = 300.0
    v_hm_out = np.asarray(
        jnp.asarray(_pad_and_shard(v_out, pad_val=1e4), dtype=jnp.bfloat16)
    )
    stats_out = _make_sharded_qkv_stats(
        q_hm, k_hm, v_hm_out, shard_real=shard_real, cols=2 * head_dim
    )
    got_out = np.asarray(
        jax.jit(_run_stats)(
            q_j,
            k_j,
            jnp.asarray(v_hm_out, dtype=jnp.bfloat16),
            jnp.asarray(stats_out),
        ),
        dtype=np.float32,
    ).reshape(outer, ring, shard_buf, heads, head_dim)[:, :, :shard_real, :, :]
    ref_out = _reference_attention_bshd(
        np.asarray(jnp.asarray(q_real, dtype=jnp.bfloat16), dtype=np.float32),
        np.asarray(jnp.asarray(k_real, dtype=jnp.bfloat16), dtype=np.float32),
        np.asarray(jnp.asarray(v_out, dtype=jnp.bfloat16), dtype=np.float32),
        scale=scale,
    )
    np.testing.assert_allclose(
        got_out.reshape(outer, ring * shard_real, heads, head_dim),
        ref_out,
        rtol=2e-2,
        atol=2e-2,
    )


def test_fused_2d_ring_ulysses_precomputed_stats_stablehlo_eliminates_qkv_reduces() -> (
    None
):
    """precomputed_stats lowers with zero partition_id and zero full-QKV reduces."""
    outer, ring, uly = 2, 2, 2
    s_local, heads, head_dim = 20, 8, 32
    shard_real = 36
    s_ring = uly * s_local  # 40 (distinct from head_dim=32)
    mesh = _make_mesh_3d(outer, ring, uly)
    spec_hm = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)

    def _stub_residual(q_in, k_in, v_in, *, mk=None, **_unused):
        del k_in, mk
        o_un = v_in.astype(jnp.float32) + q_in.astype(jnp.float32)
        m_un = jnp.zeros((*q_in.shape[:3], 1), dtype=jnp.float32)
        l_un = jnp.ones((*q_in.shape[:3], 1), dtype=jnp.float32)
        return o_un, m_un, l_un

    def _lower(with_stats: bool) -> str:
        @functools.partial(
            jax.shard_map,
            mesh=mesh,
            in_specs=(
                (spec_hm, spec_hm, spec_hm, spec_2d)
                if with_stats
                else (spec_hm, spec_hm, spec_hm)
            ),
            out_specs=spec_2d,
            check_vma=False,
        )
        def _fn(*args):
            q_s, k_s, v_s = args[:3]
            st_s = args[3][0, 0, 0] if with_stats else None
            out = _ring_ulysses_attention_body(
                q_s[0, 0, 0],
                k_s[0, 0, 0],
                v_s[0, 0, 0],
                heads=heads,
                head_dim=head_dim,
                scale=1.0 / math.sqrt(head_dim),
                qk_head_major=True,
                v_head_major=True,
                qk_prescaled=True,
                kv_seq_len=shard_real,
                use_fixed_m=True,
                output_slice_a2a=False,
                precomputed_stats=st_s,
                residual_fn=_stub_residual,
            )
            return out[None, None, None]

        q_spec = jax.ShapeDtypeStruct(
            (outer, ring, uly, heads, s_local, head_dim), jnp.bfloat16
        )
        if with_stats:
            st_spec = jax.ShapeDtypeStruct(
                (outer, ring, uly, heads, 2 * head_dim), jnp.float32
            )
            lowered = jax.jit(_fn).lower(q_spec, q_spec, q_spec, st_spec)
        else:
            lowered = jax.jit(_fn).lower(q_spec, q_spec, q_spec)
        return str(lowered.compiler_ir(dialect="stablehlo"))

    hlo_base = _lower(with_stats=False)
    hlo_stats = _lower(with_stats=True)
    assert "stablehlo.partition_id" not in hlo_stats

    def _seq_reduces(hlo: str) -> list[str]:
        seq_tokens = (f"x{s_ring}x", f"x{shard_real}x", f"x{s_local}x")
        return [
            line
            for line in hlo.splitlines()
            if "stablehlo.reduce(" in line and any(tok in line for tok in seq_tokens)
        ]

    # Non-vacuous check: baseline lowers full-sequence QKV reductions; stats has zero.
    assert len(_seq_reduces(hlo_base)) > 0
    assert _seq_reduces(hlo_stats) == []


def test_fused_2d_ring_ulysses_precomputed_stats_online_ring_fallback() -> None:
    """When use_fixed_m=False (e.g. dummy_run), precomputed_stats is cleanly ignored."""
    rng = np.random.default_rng(12345)
    outer, ring, uly = 2, 2, 2
    s_local, heads, head_dim = 16, 8, 32
    s_total = ring * uly * s_local
    scale = 1.0 / math.sqrt(head_dim)

    q_real = rng.normal(0.0, 0.5, (outer, s_total, heads, head_dim)).astype(np.float32)
    k_real = rng.normal(0.0, 0.5, (outer, s_total, heads, head_dim)).astype(np.float32)
    v_real = rng.normal(0.0, 0.5, (outer, s_total, heads, head_dim)).astype(np.float32)
    ref = _reference_attention_bshd(q_real, k_real, v_real, scale=scale)

    q_hm = q_real.reshape(outer, ring, uly, s_local, heads, head_dim).transpose(
        0, 1, 2, 4, 3, 5
    )
    k_hm = k_real.reshape(outer, ring, uly, s_local, heads, head_dim).transpose(
        0, 1, 2, 4, 3, 5
    )
    v_hm = v_real.reshape(outer, ring, uly, s_local, heads, head_dim).transpose(
        0, 1, 2, 4, 3, 5
    )
    # Pass NaN-filled stats to prove online path never reads them.
    nan_stats = np.full((outer, ring, uly, heads, 2 * head_dim), np.nan, np.float32)

    mesh = _make_mesh_3d(outer, ring, uly)
    spec_hm = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec_hm, spec_hm, spec_hm, spec_2d),
        out_specs=spec_2d,
        check_vma=False,
    )
    def _fn(q_s, k_s, v_s, st_s):
        out = _ring_ulysses_attention_body(
            q_s[0, 0, 0],
            k_s[0, 0, 0],
            v_s[0, 0, 0],
            heads=heads,
            head_dim=head_dim,
            scale=scale,
            qk_head_major=True,
            v_head_major=True,
            use_fixed_m=False,
            precomputed_stats=st_s[0, 0, 0],
            residual_fn=_cpu_residual_fn,
        )
        return out[None, None, None]

    got = np.asarray(
        jax.jit(_fn)(
            jnp.asarray(q_hm),
            jnp.asarray(k_hm),
            jnp.asarray(v_hm),
            jnp.asarray(nan_stats),
        ),
        dtype=np.float32,
    ).reshape(outer, s_total, heads, head_dim)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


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
    b, uh_q, s_local, d_qk = query.shape
    _, uh_kv, _, d_v = value.shape
    h_q = uh_q // uly_size
    h_kv = uh_kv // uly_size
    q_bhsd = (
        query.reshape(b, uly_size, h_q, s_local, d_qk)
        .transpose(0, 2, 1, 3, 4)
        .reshape(b, h_q, uly_size * s_local, d_qk)
    )
    k_bhsd = (
        key.reshape(b, uly_size, h_kv, s_local, d_qk)
        .transpose(0, 2, 1, 3, 4)
        .reshape(b, h_kv, uly_size * s_local, d_qk)
    )
    v_bhsd = (
        value.reshape(b, uly_size, h_kv, s_local, d_v)
        .transpose(0, 2, 1, 3, 4)
        .reshape(b, h_kv, uly_size * s_local, d_v)
    )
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


def test_ring_ulysses_native_split_env_default_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VLLM_OMNI_TPU_RING_ULYSSES_NATIVE_SPLIT defaults OFF."""
    monkeypatch.delenv(RING_ULYSSES_NATIVE_SPLIT_ENV, raising=False)
    assert ring_ulysses_native_split_enabled() is False
    monkeypatch.setenv(RING_ULYSSES_NATIVE_SPLIT_ENV, "0")
    assert ring_ulysses_native_split_enabled() is False
    monkeypatch.setenv(RING_ULYSSES_NATIVE_SPLIT_ENV, "1")
    assert ring_ulysses_native_split_enabled() is True


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("v_head_major", [False, True])
def test_fused_2d_ring_ulysses_native_split_exact_parity(
    padded: bool, v_head_major: bool
) -> None:
    """Native uly-split matches float64 ref, masks NaNs, and uses dim-0 a2a."""
    rng = np.random.default_rng(2026 + int(padded) * 10 + int(v_head_major))
    outer, ring, uly = 2, 2, 2
    shard_real = 24
    pad_per_ring = 8 if padded else 0
    heads, head_dim = 8, 32
    s_local = (shard_real + pad_per_ring) // uly
    kv_seq_len = shard_real if padded else None
    scale = 1.0 / math.sqrt(head_dim)

    q_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    k_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    v_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    ref = _reference_attention_bshd(q_real, k_real, v_real, scale=scale)

    def _pad_and_shard(x: np.ndarray, *, pad_val: float) -> np.ndarray:
        shards = np.split(x, ring, axis=1)
        if pad_per_ring == 0:
            padded_arr = np.stack(shards, axis=1)
        else:
            pad_blk = np.full(
                (outer, pad_per_ring, heads, head_dim), pad_val, dtype=np.float32
            )
            pad_blk[:, -2:, :, :] = np.nan
            padded_arr = np.stack(
                [np.concatenate([s, pad_blk], axis=1) for s in shards], axis=1
            )
        return padded_arr.reshape(outer, ring, uly, s_local, heads, head_dim)

    q_hm = _pad_and_shard(q_real, pad_val=1e3).transpose(0, 1, 2, 4, 3, 5)
    k_hm = _pad_and_shard(k_real, pad_val=1e3).transpose(0, 1, 2, 4, 3, 5)
    if v_head_major:
        qkv_sh = _pad_and_shard(v_real, pad_val=1e4).transpose(0, 1, 2, 4, 3, 5)
    else:
        v_flat = _pad_and_shard(v_real, pad_val=1e4).reshape(
            outer, ring, uly, s_local, heads * head_dim
        )
        zeros = np.zeros_like(v_flat)
        qkv_sh = np.concatenate([zeros, zeros, v_flat], axis=-1)

    mesh = _make_mesh_3d(outer, ring, uly)
    spec_hm = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)
    spec_v = spec_hm if v_head_major else spec_2d

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec_hm, spec_hm, spec_v),
        out_specs=spec_2d,
        check_vma=False,
    )
    def _fn(q_s, k_s, qkv_s):
        out = _ring_ulysses_attention_body(
            q_s[0, 0, 0],
            k_s[0, 0, 0],
            qkv_s[0, 0, 0],
            heads=heads,
            head_dim=head_dim,
            scale=scale,
            qk_head_major=True,
            v_head_major=v_head_major,
            kv_seq_len=kv_seq_len,
            use_fixed_m=True,
            native_uly_split=True,
            uly_split_residual_fn=_cpu_uly_split_residual_fn,
        )
        return out[None, None, None]

    jitted = jax.jit(_fn)
    got_pad = np.asarray(
        jitted(jnp.asarray(q_hm), jnp.asarray(k_hm), jnp.asarray(qkv_sh)),
        dtype=np.float32,
    ).reshape(outer, ring, shard_real + pad_per_ring, heads, head_dim)
    got_real = got_pad[:, :, :shard_real, :, :].reshape(
        outer, ring * shard_real, heads, head_dim
    )
    np.testing.assert_allclose(got_real, ref, rtol=1e-4, atol=1e-4)

    # Outlier |V|=300 triggers hybrid fallback cleanly.
    v_out = v_real.copy()
    v_out[:, shard_real - 1, 0, 0] = 300.0
    if v_head_major:
        qkv_out = _pad_and_shard(v_out, pad_val=1e4).transpose(0, 1, 2, 4, 3, 5)
    else:
        v_flat_out = _pad_and_shard(v_out, pad_val=1e4).reshape(
            outer, ring, uly, s_local, heads * head_dim
        )
        qkv_out = np.concatenate(
            [np.zeros_like(v_flat_out), np.zeros_like(v_flat_out), v_flat_out], axis=-1
        )
    got_out_pad = np.asarray(
        jitted(jnp.asarray(q_hm), jnp.asarray(k_hm), jnp.asarray(qkv_out)),
        dtype=np.float32,
    ).reshape(outer, ring, shard_real + pad_per_ring, heads, head_dim)
    got_out_real = got_out_pad[:, :, :shard_real, :, :].reshape(
        outer, ring * shard_real, heads, head_dim
    )
    ref_out = _reference_attention_bshd(q_real, k_real, v_out, scale=scale)
    np.testing.assert_allclose(got_out_real, ref_out, rtol=1e-3, atol=1e-3)

    # StableHLO check: no partition_id, and every all_to_all splits & concats dim 0.
    q_spec = jax.ShapeDtypeStruct(q_hm.shape, jnp.bfloat16)
    v_spec = jax.ShapeDtypeStruct(qkv_sh.shape, jnp.bfloat16)
    hlo = str(jitted.lower(q_spec, q_spec, v_spec).compiler_ir(dialect="stablehlo"))
    assert "stablehlo.partition_id" not in hlo
    assert "stablehlo.collective_permute" in hlo
    a2a_lines = [line for line in hlo.splitlines() if '"stablehlo.all_to_all"' in line]
    assert len(a2a_lines) == 4
    for line in a2a_lines:
        assert "split_dimension = 0 : i64" in line
        assert "concat_dimension = 0 : i64" in line


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("qk_prescaled", [False, True])
def test_fused_2d_ring_ulysses_native_split_with_precomputed_stats(
    monkeypatch: pytest.MonkeyPatch,
    padded: bool,
    qk_prescaled: bool,
) -> None:
    """Stacked [P1]+[P3a]: native uly-split + precomputed_stats is 0-ULP exact."""
    monkeypatch.setenv("VLLM_OMNI_TPU_RING_FIXED_M_1PASS", "1")
    rng = np.random.default_rng(4242 + int(padded) * 10 + int(qk_prescaled))
    outer, ring, uly = 2, 2, 2
    shard_real = 24
    pad_per_ring = 8 if padded else 0
    heads, head_dim = 8, 32
    s_local = (shard_real + pad_per_ring) // uly
    kv_seq_len = shard_real if padded else None
    scale = 1.0 / math.sqrt(head_dim)

    q_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    k_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    v_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    q_in_real = q_real * (scale * LOG2_E) if qk_prescaled else q_real

    def _pad_and_shard(x: np.ndarray, *, pad_val: float) -> np.ndarray:
        shards = np.split(x, ring, axis=1)
        if pad_per_ring == 0:
            arr = np.stack(shards, axis=1)
        else:
            pad_blk = np.full(
                (outer, pad_per_ring, heads, head_dim), pad_val, dtype=np.float32
            )
            pad_blk[:, -2:, :, :] = np.nan
            arr = np.stack(
                [np.concatenate([s, pad_blk], axis=1) for s in shards], axis=1
            )
        return arr.reshape(outer, ring, uly, s_local, heads, head_dim).transpose(
            0, 1, 2, 4, 3, 5
        )

    q_hm = np.asarray(
        jnp.asarray(_pad_and_shard(q_in_real, pad_val=1e3), dtype=jnp.bfloat16)
    )
    k_hm = np.asarray(
        jnp.asarray(_pad_and_shard(k_real, pad_val=1e3), dtype=jnp.bfloat16)
    )
    v_hm = np.asarray(
        jnp.asarray(_pad_and_shard(v_real, pad_val=1e4), dtype=jnp.bfloat16)
    )
    stats_sh = _make_sharded_qkv_stats(
        q_hm, k_hm, v_hm, shard_real=shard_real, cols=2 * head_dim
    )

    mesh = _make_mesh_3d(outer, ring, uly)
    spec_hm = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec_hm, spec_hm, spec_hm),
        out_specs=spec_2d,
        check_vma=False,
    )
    def _run_1pass(q_s, k_s, v_s):
        out = _ring_ulysses_attention_body(
            q_s[0, 0, 0],
            k_s[0, 0, 0],
            v_s[0, 0, 0],
            heads=heads,
            head_dim=head_dim,
            scale=scale,
            qk_head_major=True,
            v_head_major=True,
            qk_prescaled=qk_prescaled,
            kv_seq_len=kv_seq_len,
            use_fixed_m=True,
            native_uly_split=True,
            uly_split_residual_fn=_cpu_uly_split_residual_fn,
        )
        return out[None, None, None]

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec_hm, spec_hm, spec_hm, spec_2d),
        out_specs=spec_2d,
        check_vma=False,
    )
    def _run_stats(q_s, k_s, v_s, st_s):
        out = _ring_ulysses_attention_body(
            q_s[0, 0, 0],
            k_s[0, 0, 0],
            v_s[0, 0, 0],
            heads=heads,
            head_dim=head_dim,
            scale=scale,
            qk_head_major=True,
            v_head_major=True,
            qk_prescaled=qk_prescaled,
            kv_seq_len=kv_seq_len,
            use_fixed_m=True,
            precomputed_stats=st_s[0, 0, 0],
            native_uly_split=True,
            uly_split_residual_fn=_cpu_uly_split_residual_fn,
        )
        return out[None, None, None]

    jit_1p = jax.jit(_run_1pass)
    jit_st = jax.jit(_run_stats)
    got_1p = np.asarray(
        jit_1p(jnp.asarray(q_hm), jnp.asarray(k_hm), jnp.asarray(v_hm)),
        dtype=np.float32,
    )
    got_st = np.asarray(
        jit_st(
            jnp.asarray(q_hm),
            jnp.asarray(k_hm),
            jnp.asarray(v_hm),
            jnp.asarray(stats_sh),
        ),
        dtype=np.float32,
    )
    assert np.array_equal(got_st, got_1p, equal_nan=True)

    # Outlier head + |V|=300 fallback must still match float64 reference cleanly.
    v_out = v_real.copy()
    v_out[:, shard_real - 1, 0, 0] = 300.0
    v_hm_out = np.asarray(
        jnp.asarray(_pad_and_shard(v_out, pad_val=1e4), dtype=jnp.bfloat16)
    )
    stats_out = _make_sharded_qkv_stats(
        q_hm, k_hm, v_hm_out, shard_real=shard_real, cols=2 * head_dim
    )
    got_out_pad = np.asarray(
        jit_st(
            jnp.asarray(q_hm),
            jnp.asarray(k_hm),
            jnp.asarray(v_hm_out),
            jnp.asarray(stats_out),
        ),
        dtype=np.float32,
    ).reshape(outer, ring, shard_real + pad_per_ring, heads, head_dim)
    got_out_real = got_out_pad[:, :, :shard_real, :, :].reshape(
        outer, ring * shard_real, heads, head_dim
    )
    q_ref = np.asarray(jnp.asarray(q_real, dtype=jnp.bfloat16), dtype=np.float32)
    k_ref = np.asarray(jnp.asarray(k_real, dtype=jnp.bfloat16), dtype=np.float32)
    v_ref = np.asarray(jnp.asarray(v_out, dtype=jnp.bfloat16), dtype=np.float32)
    ref_out = _reference_attention_bshd(q_ref, k_ref, v_ref, scale=scale)
    np.testing.assert_allclose(got_out_real, ref_out, rtol=3e-2, atol=3e-2)


def test_fused_2d_ring_ulysses_native_split_precomputed_stats_stablehlo() -> None:
    """Stacked [P1]+[P3a] lowers with zero partition_id, zero QKV reduces, dim-0 a2a."""
    outer, ring, uly = 2, 2, 2
    s_local, heads, head_dim = 20, 8, 32
    shard_real = 36
    s_ring = uly * s_local  # 40
    mesh = _make_mesh_3d(outer, ring, uly)
    spec_hm = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)

    def _stub_uly_residual(q_in, k_in, v_in, *, uly_size, mk=None, **_unused):
        del uly_size, mk
        o_un = (
            v_in.astype(jnp.float32)
            + q_in.astype(jnp.float32)
            + k_in.astype(jnp.float32)
        ).transpose(0, 1, 3, 2)
        m_un = jnp.zeros((*q_in.shape[:2], 1, q_in.shape[2]), dtype=jnp.float32)
        l_un = jnp.ones((*q_in.shape[:2], 1, q_in.shape[2]), dtype=jnp.float32)
        return o_un, m_un, l_un

    def _lower(with_stats: bool) -> str:
        @functools.partial(
            jax.shard_map,
            mesh=mesh,
            in_specs=(
                (spec_hm, spec_hm, spec_hm, spec_2d)
                if with_stats
                else (spec_hm, spec_hm, spec_hm)
            ),
            out_specs=spec_2d,
            check_vma=False,
        )
        def _fn(*args):
            q_s, k_s, v_s = args[:3]
            st_s = args[3][0, 0, 0] if with_stats else None
            out = _ring_ulysses_attention_body(
                q_s[0, 0, 0],
                k_s[0, 0, 0],
                v_s[0, 0, 0],
                heads=heads,
                head_dim=head_dim,
                scale=1.0 / math.sqrt(head_dim),
                qk_head_major=True,
                v_head_major=True,
                qk_prescaled=True,
                kv_seq_len=shard_real,
                use_fixed_m=True,
                precomputed_stats=st_s,
                native_uly_split=True,
                uly_split_residual_fn=_stub_uly_residual,
            )
            return out[None, None, None]

        q_spec = jax.ShapeDtypeStruct(
            (outer, ring, uly, heads, s_local, head_dim), jnp.bfloat16
        )
        if with_stats:
            st_spec = jax.ShapeDtypeStruct(
                (outer, ring, uly, heads, 2 * head_dim), jnp.float32
            )
            lowered = jax.jit(_fn).lower(q_spec, q_spec, q_spec, st_spec)
        else:
            lowered = jax.jit(_fn).lower(q_spec, q_spec, q_spec)
        return str(lowered.compiler_ir(dialect="stablehlo"))

    hlo_base = _lower(with_stats=False)
    hlo_stats = _lower(with_stats=True)
    assert "stablehlo.partition_id" not in hlo_stats
    assert "stablehlo.collective_permute" in hlo_stats

    def _seq_reduces(hlo: str) -> list[str]:
        seq_tokens = (f"x{s_ring}x", f"x{shard_real}x", f"x{s_local}x")
        return [
            line
            for line in hlo.splitlines()
            if "stablehlo.reduce(" in line and any(tok in line for tok in seq_tokens)
        ]

    assert len(_seq_reduces(hlo_base)) > 0
    assert _seq_reduces(hlo_stats) == []

    a2a_lines = [
        line for line in hlo_stats.splitlines() if '"stablehlo.all_to_all"' in line
    ]
    assert len(a2a_lines) == 5
    for line in a2a_lines:
        assert "split_dimension = 0 : i64" in line
        assert "concat_dimension = 0 : i64" in line


def _cpu_uly_split_fused_residual_fn(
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
    o_init: jax.Array | None = None,
    l_init: jax.Array | None = None,
    emit_norm_dtype=None,
    raw_l: bool = False,
    **_unused: object,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    o_un, m_un, l_un = _cpu_uly_split_residual_fn(
        query,
        key,
        value,
        uly_size=uly_size,
        mk=mk,
        scale=scale,
        kv_seq_len=kv_seq_len,
        uniform_fixed_m=uniform_fixed_m,
        qk_prescaled=qk_prescaled,
    )
    if o_init is not None:
        assert l_init is not None
        o_un = o_un + o_init
        l_un = l_un + l_init[:, :, 0:1, :]
    if emit_norm_dtype is not None:
        l_safe = jnp.maximum(l_un, 1e-20)
        inv_l = 1.0 / l_safe
        o_norm = jnp.where(l_un > 0.0, o_un * inv_l, 0.0).astype(emit_norm_dtype)
        return o_norm, o_norm, o_norm
    if raw_l:
        l_rep = jnp.repeat(l_un, 8, axis=2)
        return o_un, m_un, l_rep
    return o_un, m_un, l_un


@pytest.mark.parametrize("padded", [False, True])
def test_fused_2d_ring_ulysses_native_split_fuse_final_norm_exact(
    padded: bool,
) -> None:
    """fuse_final_norm=True matches unfused native_uly_split + precomputed_stats."""
    rng = np.random.default_rng(6060 + int(padded))
    outer, ring, uly = 2, 2, 2
    shard_real = 24
    pad_per_ring = 8 if padded else 0
    heads, head_dim = 8, 32
    s_local = (shard_real + pad_per_ring) // uly
    kv_seq_len = shard_real if padded else None
    scale = 1.0 / math.sqrt(head_dim)

    q_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    k_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    v_real = rng.normal(0.0, 0.5, (outer, ring * shard_real, heads, head_dim)).astype(
        np.float32
    )
    q_in_real = q_real * (scale * LOG2_E)

    def _pad_and_shard(x: np.ndarray, *, pad_val: float) -> np.ndarray:
        shards = np.split(x, ring, axis=1)
        if pad_per_ring == 0:
            arr = np.stack(shards, axis=1)
        else:
            pad_blk = np.full(
                (outer, pad_per_ring, heads, head_dim), pad_val, dtype=np.float32
            )
            pad_blk[:, -2:, :, :] = np.nan
            arr = np.stack(
                [np.concatenate([s, pad_blk], axis=1) for s in shards], axis=1
            )
        return arr.reshape(outer, ring, uly, s_local, heads, head_dim).transpose(
            0, 1, 2, 4, 3, 5
        )

    q_hm = np.asarray(
        jnp.asarray(_pad_and_shard(q_in_real, pad_val=1e3), dtype=jnp.bfloat16)
    )
    k_hm = np.asarray(
        jnp.asarray(_pad_and_shard(k_real, pad_val=1e3), dtype=jnp.bfloat16)
    )
    v_hm = np.asarray(
        jnp.asarray(_pad_and_shard(v_real, pad_val=1e4), dtype=jnp.bfloat16)
    )
    stats_sh = _make_sharded_qkv_stats(
        q_hm, k_hm, v_hm, shard_real=shard_real, cols=2 * head_dim
    )

    mesh = _make_mesh_3d(outer, ring, uly)
    spec_hm = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)

    def _build(fuse_norm: bool):
        @functools.partial(
            jax.shard_map,
            mesh=mesh,
            in_specs=(spec_hm, spec_hm, spec_hm, spec_2d),
            out_specs=spec_2d,
            check_vma=False,
        )
        def _fn(q_s, k_s, v_s, st_s):
            out = _ring_ulysses_attention_body(
                q_s[0, 0, 0],
                k_s[0, 0, 0],
                v_s[0, 0, 0],
                heads=heads,
                head_dim=head_dim,
                scale=scale,
                qk_head_major=True,
                v_head_major=True,
                qk_prescaled=True,
                kv_seq_len=kv_seq_len,
                use_fixed_m=True,
                precomputed_stats=st_s[0, 0, 0],
                native_uly_split=True,
                fuse_final_norm=fuse_norm,
                uly_split_residual_fn=_cpu_uly_split_fused_residual_fn,
            )
            return out[None, None, None]

        return jax.jit(_fn)

    jit_base = _build(False)
    jit_fused = _build(True)
    got_base = np.asarray(
        jit_base(
            jnp.asarray(q_hm),
            jnp.asarray(k_hm),
            jnp.asarray(v_hm),
            jnp.asarray(stats_sh),
        ),
        dtype=np.float32,
    )
    got_fused = np.asarray(
        jit_fused(
            jnp.asarray(q_hm),
            jnp.asarray(k_hm),
            jnp.asarray(v_hm),
            jnp.asarray(stats_sh),
        ),
        dtype=np.float32,
    )
    assert np.array_equal(got_fused, got_base, equal_nan=True)

    # Outlier |V|=300 falls back to _lse_scan cleanly.
    v_out = v_real.copy()
    v_out[:, shard_real - 1, 0, 0] = 300.0
    v_hm_out = np.asarray(
        jnp.asarray(_pad_and_shard(v_out, pad_val=1e4), dtype=jnp.bfloat16)
    )
    stats_out = _make_sharded_qkv_stats(
        q_hm, k_hm, v_hm_out, shard_real=shard_real, cols=2 * head_dim
    )
    got_out_base = np.asarray(
        jit_base(
            jnp.asarray(q_hm),
            jnp.asarray(k_hm),
            jnp.asarray(v_hm_out),
            jnp.asarray(stats_out),
        ),
        dtype=np.float32,
    )
    got_out_fused = np.asarray(
        jit_fused(
            jnp.asarray(q_hm),
            jnp.asarray(k_hm),
            jnp.asarray(v_hm_out),
            jnp.asarray(stats_out),
        ),
        dtype=np.float32,
    )
    assert np.array_equal(got_out_fused, got_out_base, equal_nan=True)

    # StableHLO check: zero partition_id, zero QKV reduces, 5x dim-0 all_to_all.
    q_spec = jax.ShapeDtypeStruct(q_hm.shape, jnp.bfloat16)
    st_spec = jax.ShapeDtypeStruct(stats_sh.shape, jnp.float32)
    hlo = str(
        jit_fused.lower(q_spec, q_spec, q_spec, st_spec).compiler_ir(
            dialect="stablehlo"
        )
    )
    assert "stablehlo.partition_id" not in hlo
    assert "stablehlo.collective_permute" in hlo
    a2a_lines = [line for line in hlo.splitlines() if '"stablehlo.all_to_all"' in line]
    assert len(a2a_lines) == 5
    for line in a2a_lines:
        assert "split_dimension = 0 : i64" in line
        assert "concat_dimension = 0 : i64" in line
