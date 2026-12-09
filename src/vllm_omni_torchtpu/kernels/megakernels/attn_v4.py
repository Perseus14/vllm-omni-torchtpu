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
"""Track A3 (`ATTN_V4`): Persistent 2-hop Ulysses-split ring attention megakernel.

Opt-in with ``VLLM_OMNI_TPU_ATTN_V4=1`` (default OFF -> exact baseline parity).

Improvements over ``attn_v3`` (Track A2) targeting TPU v7x self-attention bottlenecks:
1. Inline-tail DMA when all ``tail_lens`` are divisible by ``NUM_SUBLANES`` (8):
   eliminates external ``_pad_and_concat_tails`` XLA kernels, tail HBM buffers,
   and separate remote tail copies/waits.
2. Zero-branch inner KV loop (``SPLIT_UK=1``): statically splits ``uk`` over
   ``range(uly_size)`` with rolled ``lax.fori_loop(0, full_tiles - 1)`` and a
   statically peeled final full tile, eliminating inner ``//``, ``%``, and
   ``@pl.when`` branches while maintaining continuous double-buffered DMA across
   ``uk=0 -> uk=1 -> tail``.
3. Configurable register-tiling & hoisted Q loads: configurable
   ``FIXED_BKV_COMPUTE`` (default 512), ``ONLINE_BKV_COMPUTE`` (default 256),
   ``SUB_Q`` (optional Q sub-tiling inside VMEM), optional inner register-slice
   step ``BKV_COMPUTE_IN``, and rolled inner ``k_idx`` ``lax.fori_loop`` to cut
   VREG spills cleanly on both fixed-m (``branch_1``) and hybrid (``branch_0``).
4. Persistent 2-hop hybrid ``branch_0`` (``PERSISTENT_BRANCH0=1``): replaces the
   ``2x vmap + XLA ppermute + partial_to_lse/merge_partials`` fallback with a
   single persistent 2-hop kernel carrying ``(o_sc, m_sc, l_sc)`` across hops in
   VMEM and supporting both per-head ``(2, H)`` and per-``(h, qi)`` Q-tile
   ``per_tile_mk`` ``(2, U*H_u, q_tiles)`` adaptive fixed/online dispatch.
5. Seamless Track C+D composition: accepts
   ``precomputed_stats_already_uly_exchanged`` and ``fuse_final_norm`` while
   forcing ``rev_d2d=False`` via ``ring_flash_attention_uly_split_bhsd``
   (plus an explicit Ulysses entry barrier + safe device barrier for standalone
   ``REV_D2D=1``).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from vllm_torchtpu.envs import env_bool

from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
    DEFAULT_MASK_VALUE,
    FIXED_M_RECENTER,
    FIXED_M_SAFE_BOUND,
    LOG2_E,
    LSE_EPS,  # noqa: F401
    NT_DIM_NUMBERS,
    NUM_SUBLANES,
    BlockSizes,
    _encode_k_mean_hi_lo,
    _exp2,
    _lse_eps,
    _resolve_compiler_flags,
    _splash_vmem_limit_bytes,
    _uly_split_plan,
)

RING_FIXED_M_1PASS_ENV = "VLLM_OMNI_TPU_RING_FIXED_M_1PASS"
RING_PACKED_STATS_AR_ENV = "VLLM_OMNI_TPU_RING_PACKED_STATS_AR"
WAN_RING_PACKED_STATS_AR_ENV = "VLLM_OMNI_TPU_WAN_RING_PACKED_STATS_AR"
WAN_HLO_GLUE_ENV = "VLLM_OMNI_TPU_WAN_HLO_GLUE"
RING_V_MAX_BOUND = 256.0


def _env_flag(name: str, default: bool = False) -> bool:
    return bool(env_bool(name, default)())


def ring_packed_stats_ar_enabled() -> bool:
    """Return whether packed ring-stats all-reduce is enabled."""
    for env_name in (RING_PACKED_STATS_AR_ENV, WAN_RING_PACKED_STATS_AR_ENV):
        raw = os.environ.get(env_name)
        if raw is not None and raw.strip() != "":
            return bool(env_bool(env_name, False)())
    return _env_flag(WAN_HLO_GLUE_ENV, False)


def _make_persistent_step_fn(run_one_q_tile_fn: Any) -> Any:
    """Module-level factory so lax.fori_loop avoids PF108 local closure lint."""

    def _step(step: Any, _: None) -> None:
        run_one_q_tile_fn(step)

    return _step


def _pad_and_concat_tails(
    k: jax.Array,
    v: jax.Array,
    *,
    num_kv_heads: int,
    s_main: int,
    tail_lens: tuple[int, ...],
) -> tuple[jax.Array | None, jax.Array | None, int, int]:
    """Extracts and 8-aligns trailing valid KV rows across Ulysses shards."""
    tot_tail = sum(tail_lens)
    if tot_tail <= 0:
        return None, None, 0, 0
    pad_tail = ((tot_tail + NUM_SUBLANES - 1) // NUM_SUBLANES) * NUM_SUBLANES
    k_parts = [
        k[u * num_kv_heads : (u + 1) * num_kv_heads, s_main : s_main + tl, :]
        for u, tl in enumerate(tail_lens)
        if tl > 0
    ]
    v_parts = [
        v[u * num_kv_heads : (u + 1) * num_kv_heads, s_main : s_main + tl, :]
        for u, tl in enumerate(tail_lens)
        if tl > 0
    ]
    k_tail = jnp.concatenate(k_parts, axis=1)
    v_tail = jnp.concatenate(v_parts, axis=1)
    if pad_tail > tot_tail:
        k_tail = jnp.pad(k_tail, ((0, 0), (0, pad_tail - tot_tail), (0, 0)))
        v_tail = jnp.pad(v_tail, ((0, 0), (0, pad_tail - tot_tail), (0, 0)))
    return k_tail, v_tail, tot_tail, pad_tail


def _ring_barrier(
    ring_axis: str,
    peer: Any,
    bsem: Any = None,
    *,
    uly_axis: str | None = None,
    uly_peer: Any = None,
) -> None:
    """Barrier across ring=2 peers (and optional uly=2 peer) before/after DMA."""
    barrier = pltpu.get_barrier_semaphore()
    pl.semaphore_signal(barrier, device_id={ring_axis: peer})
    if uly_axis is not None and uly_peer is not None:
        pl.semaphore_signal(barrier, device_id={uly_axis: uly_peer})
        pl.semaphore_wait(barrier, 2)
    else:
        pl.semaphore_wait(barrier)
    if bsem is not None:
        pl.semaphore_signal(bsem, device_id={ring_axis: peer})
        pl.semaphore_wait(bsem)


def ring_fixed_m_operands_from_stats(
    stats_local: jax.Array,
    *,
    head_dim: int,
    score_scale: float,
    ring_axis: str,
    kv_seq_len: int,
    uly_axis: str | None = None,
    gate: float = FIXED_M_SAFE_BOUND,
    v_max_bound: float = RING_V_MAX_BOUND,
    precomputed_stats_already_uly_exchanged: bool = False,
    return_details: bool = False,
) -> Any:
    """Computes ring-global 1-pass fixed-m metadata from precomputed local QKV stats."""
    stats = stats_local.astype(jnp.float32)
    if stats.ndim == 2:
        stats = stats[None]
    if stats.ndim != 3:
        raise ValueError(
            f"precomputed_stats must have shape (B, H, C) or (H, C), got {stats.shape}"
        )
    batch, heads, cols = stats.shape
    if cols < head_dim + 3:
        raise ValueError(
            f"precomputed_stats last dim must be >= head_dim + 3 ({head_dim + 3}), "
            f"got {cols}"
        )
    if kv_seq_len <= 0:
        raise ValueError(f"kv_seq_len must be positive, got {kv_seq_len}")

    uly_size = lax.axis_size(uly_axis) if uly_axis is not None else 1
    if heads % uly_size != 0:
        raise ValueError(f"heads={heads} must be divisible by uly_size={uly_size}")
    heads_per_uly = heads // uly_size

    if uly_size > 1:
        if precomputed_stats_already_uly_exchanged:
            gathered = stats.reshape(batch, uly_size, heads_per_uly, cols)
        else:
            assert uly_axis is not None
            if batch == 1:
                gathered = lax.all_to_all(
                    stats[0].reshape(uly_size, heads_per_uly, cols),
                    uly_axis,
                    split_axis=0,
                    concat_axis=0,
                    tiled=False,
                )[None]
            else:
                gathered = lax.all_to_all(
                    stats.reshape(batch, uly_size, heads_per_uly, cols),
                    uly_axis,
                    split_axis=1,
                    concat_axis=1,
                    tiled=False,
                )
    else:
        gathered = stats[:, None, :, :]

    k_sum_ring = gathered[:, :, :, :head_dim].sum(axis=1)
    k_mean_local = k_sum_ring / float(kv_seq_len)
    q_sq_max = gathered[:, :, :, head_dim].max(axis=(0, 1))
    qn_max = jnp.sqrt(q_sq_max)
    if score_scale != 1.0:
        qn_max = qn_max * abs(score_scale)
    k_sq_max_local = gathered[:, :, :, head_dim + 1].max(axis=(0, 1))
    v_abs_max_local = gathered[:, :, :, head_dim + 2].max(axis=(0, 1))

    if ring_packed_stats_ar_enabled() and lax.axis_size(ring_axis) == 2:
        k_flat = k_mean_local.reshape(-1)
        n_k = k_flat.shape[0]
        n_u = qn_max.shape[0]
        packed = jnp.concatenate(
            [k_flat, qn_max, k_sq_max_local, v_abs_max_local], axis=0
        )
        peer = lax.ppermute(packed, axis_name=ring_axis, perm=[(0, 1), (1, 0)])
        peer_k_mean = peer[:n_k].reshape(k_mean_local.shape)
        peer_qn = peer[n_k : n_k + n_u]
        peer_k_sq = peer[n_k + n_u : n_k + 2 * n_u]
        peer_v_abs = peer[n_k + 2 * n_u : n_k + 3 * n_u]
        k_mean_global = 0.5 * (k_mean_local + peer_k_mean)
        kn_mean_norm = jnp.sqrt((k_mean_global**2).sum(axis=-1)).max(axis=0)
        kn_max = jnp.sqrt(jnp.maximum(k_sq_max_local, peer_k_sq))
        v_ok = jnp.maximum(v_abs_max_local, peer_v_abs) <= v_max_bound
        m_bound = qn_max * kn_max
        gate_bound = qn_max * (kn_max + kn_mean_norm)
        head_ok = (gate_bound <= gate) & v_ok
        mk_arr = jnp.stack([jnp.ceil(m_bound), head_ok.astype(jnp.float32)])
        qn_max_global = jnp.maximum(qn_max, peer_qn)
        gate_bound_global = qn_max_global * (kn_max + kn_mean_norm)
        all_fixed_global = jnp.all((gate_bound_global <= gate) & v_ok)
        if return_details:
            return mk_arr, all_fixed_global, k_mean_global, qn_max, v_ok
        return mk_arr, all_fixed_global

    k_mean_global = lax.pmean(k_mean_local, axis_name=ring_axis)
    kn_mean_norm = jnp.sqrt((k_mean_global**2).sum(axis=-1)).max(axis=0)
    kv_max_global = lax.pmax(
        jnp.stack([k_sq_max_local, v_abs_max_local], axis=0),
        axis_name=ring_axis,
    )
    kn_max = jnp.sqrt(kv_max_global[0])
    v_ok = kv_max_global[1] <= v_max_bound

    m_bound = qn_max * kn_max
    gate_bound = qn_max * (kn_max + kn_mean_norm)
    head_ok = (gate_bound <= gate) & v_ok
    mk_arr = jnp.stack([jnp.ceil(m_bound), head_ok.astype(jnp.float32)])

    all_fixed_local = jnp.all(head_ok).astype(jnp.int32)
    all_fixed_global = lax.pmin(all_fixed_local, axis_name=ring_axis) > 0
    if return_details:
        return mk_arr, all_fixed_global, k_mean_global, qn_max, v_ok
    return mk_arr, all_fixed_global


def _centered_mk_from_key_and_mean(
    key: jax.Array,
    k_mean_global: jax.Array,
    *,
    qn_max: jax.Array,
    v_ok: jax.Array,
    uly_size: int,
    ring_axis: str,
    kv_seq_len: int | None,
    gate: float,
    score_scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Computes centered ``(mk_arr, all_fixed_global, k_mean_scaled)``."""
    b, uh_kv, s_local, d_qk = key.shape
    h_kv = uh_kv // uly_size
    s_total = uly_size * s_local
    eff_kv = s_total if kv_seq_len is None else kv_seq_len

    k5 = key.reshape(b, uly_size, h_kv, s_local, d_qk).astype(jnp.float32)
    k_diff = k5 - k_mean_global[:, None, :, None, :]
    k_cent_sq = (k_diff * k_diff).sum(axis=-1)
    if eff_kv < s_total:
        pos = (
            jnp.arange(uly_size, dtype=jnp.int32)[:, None] * s_local
            + jnp.arange(s_local, dtype=jnp.int32)[None, :]
        )
        valid_mask = (pos < eff_kv)[None, :, None, :]
        k_cent_sq = jnp.where(valid_mask, k_cent_sq, 0.0)
    kn_cent_max = jnp.sqrt(lax.pmax(k_cent_sq.max(axis=(0, 1, 3)), axis_name=ring_axis))

    h_q = qn_max.shape[0]
    rep = h_q // h_kv
    k_mean_q = k_mean_global[0]
    if rep > 1:
        kn_cent_max = jnp.repeat(kn_cent_max, rep)
        k_mean_q = jnp.repeat(k_mean_q, rep, axis=0)

    # For centered keys K_c = K - k_mean, mean_j(q . K_c) == 0, so
    # max_j(q . K_c) >= 0 and m_bound - max_j(q . K_c) <= m_bound.
    m_bound = qn_max * kn_cent_max
    gate_bound = m_bound
    head_ok = (gate_bound <= gate) & v_ok
    mk_arr = jnp.stack([jnp.ceil(m_bound), head_ok.astype(jnp.float32)])
    all_fixed_local = jnp.all(head_ok).astype(jnp.int32)
    all_fixed_global = lax.pmin(all_fixed_local, axis_name=ring_axis) > 0
    k_mean_scaled = jnp.tile(k_mean_q, (uly_size, 1)) * score_scale
    return mk_arr, all_fixed_global, k_mean_scaled


def ring_fixed_m_operands_uly_split(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    uly_size: int,
    score_scale: float,
    ring_axis: str,
    gate: float = FIXED_M_SAFE_BOUND,
    v_max_bound: float = RING_V_MAX_BOUND,
    v_ok: jax.Array | None = None,
    kv_seq_len: int | None = None,
    one_pass: bool | None = None,
    virtual_center_k: bool = False,
    return_k_mean: bool = False,
) -> Any:
    """Ring-global fixed-m metadata directly over ``(B, U * H_u, S_local, D)``."""
    eff_one_pass = (
        False
        if virtual_center_k
        else (_env_flag(RING_FIXED_M_1PASS_ENV) if one_pass is None else bool(one_pass))
    )
    b, uh_q, s_local, d_qk = query.shape
    _, uh_kv, _, d_v = value.shape
    h_q = uh_q // uly_size
    h_kv = uh_kv // uly_size
    s_total = uly_size * s_local
    eff_kv = s_total if kv_seq_len is None else kv_seq_len

    q5 = query.reshape(b, uly_size, h_q, s_local, d_qk)
    k5 = key.reshape(b, uly_size, h_kv, s_local, d_qk)
    v5 = value.reshape(b, uly_size, h_kv, s_local, d_v)

    valid_mask: jax.Array | None = None
    if eff_kv < s_total:
        if eff_kv <= 0:
            raise ValueError(f"kv_seq_len must be positive, got {eff_kv}")
        pos = (
            jnp.arange(uly_size, dtype=jnp.int32)[:, None] * s_local
            + jnp.arange(s_local, dtype=jnp.int32)[None, :]
        )
        valid_mask = (pos < eff_kv)[None, :, None, :]  # (1, U, 1, S_local)

    q_sq = (q5.astype(jnp.float32) ** 2).sum(axis=-1)
    if valid_mask is not None:
        q_sq = jnp.where(valid_mask, q_sq, 0.0)
    qn_max = jnp.sqrt(q_sq.max(axis=(0, 1, 3)))
    if score_scale != 1.0:
        qn_max = qn_max * abs(score_scale)

    k32 = k5.astype(jnp.float32)
    if valid_mask is not None:
        k_masked = jnp.where(valid_mask[..., None], k32, 0.0)
        k_mean_local = k_masked.sum(axis=(1, 3), keepdims=True) / float(eff_kv)
    else:
        k_masked = k32
        k_mean_local = k32.mean(axis=(1, 3), keepdims=True)
    k_mean_global = lax.pmean(k_mean_local, axis_name=ring_axis)
    kn_mean_norm = jnp.sqrt((k_mean_global**2).sum(axis=-1)).max(axis=(0, 1, 3))

    if eff_one_pass:
        k_sq = (k_masked * k_masked).sum(axis=-1)
        kn_max = jnp.sqrt(lax.pmax(k_sq.max(axis=(0, 1, 3)), axis_name=ring_axis))
        rep = qn_max.shape[0] // kn_max.shape[0]
        if rep > 1:
            kn_max = jnp.repeat(kn_max, rep)
            kn_mean_norm = jnp.repeat(kn_mean_norm, rep)
        m_bound = qn_max * kn_max
        gate_bound = qn_max * (kn_max + kn_mean_norm)
    else:
        k_cent = k32 - k_mean_global
        if valid_mask is not None:
            k_cent = jnp.where(valid_mask[..., None], k_cent, 0.0)
        k_cent_sq = (k_cent * k_cent).sum(axis=-1)
        kn_cent_max = jnp.sqrt(
            lax.pmax(k_cent_sq.max(axis=(0, 1, 3)), axis_name=ring_axis)
        )
        rep = qn_max.shape[0] // kn_cent_max.shape[0]
        if rep > 1:
            kn_cent_max = jnp.repeat(kn_cent_max, rep)
            kn_mean_norm = jnp.repeat(kn_mean_norm, rep)
        m_bound = qn_max * (kn_cent_max + kn_mean_norm)
        gate_bound = (
            qn_max * kn_cent_max
            if virtual_center_k
            else qn_max * (kn_cent_max + 2.0 * kn_mean_norm)
        )
        if virtual_center_k:
            m_bound = qn_max * kn_cent_max

    if v_ok is None:
        v_abs = jnp.abs(v5)
        if valid_mask is not None:
            v_abs = jnp.where(
                valid_mask[..., None], v_abs, jnp.asarray(0, dtype=v_abs.dtype)
            )
        v_max_local = jnp.max(v_abs).astype(jnp.float32)
        v_max_global = lax.pmax(v_max_local, axis_name=ring_axis)
        v_ok = v_max_global <= v_max_bound

    head_ok = (gate_bound <= gate) & v_ok
    mk_arr = jnp.stack([jnp.ceil(m_bound), head_ok.astype(jnp.float32)])
    all_fixed_local = jnp.all(head_ok).astype(jnp.int32)
    all_fixed_global = lax.pmin(all_fixed_local, axis_name=ring_axis) > 0
    if return_k_mean:
        k_mean_q = k_mean_global[0, 0, :, 0, :]
        rep_km = qn_max.shape[0] // k_mean_q.shape[0]
        if rep_km > 1:
            k_mean_q = jnp.repeat(k_mean_q, rep_km, axis=0)
        k_mean_scaled = jnp.tile(k_mean_q, (uly_size, 1)) * score_scale
        return mk_arr, all_fixed_global, k_mean_scaled
    return mk_arr, all_fixed_global


ATTN_PRESCALE_ENV = "VLLM_OMNI_TPU_ATTN_PRESCALE"
NUM_LANES = 128

ATTN_V4_ENV = "VLLM_OMNI_TPU_ATTN_V4"
ATTN_V4_INLINE_TAIL_ENV = "VLLM_OMNI_TPU_ATTN_V4_INLINE_TAIL"
ATTN_V4_SPLIT_UK_ENV = "VLLM_OMNI_TPU_ATTN_V4_SPLIT_UK"
ATTN_V4_HOIST_Q_ENV = "VLLM_OMNI_TPU_ATTN_V4_HOIST_Q"
ATTN_V4_ROLL_INNER_ENV = "VLLM_OMNI_TPU_ATTN_V4_ROLL_INNER"
ATTN_V4_FIXED_BKV_COMPUTE_ENV = "VLLM_OMNI_TPU_ATTN_V4_FIXED_BKV_COMPUTE"
ATTN_V4_ONLINE_BKV_COMPUTE_ENV = "VLLM_OMNI_TPU_ATTN_V4_ONLINE_BKV_COMPUTE"
ATTN_V4_SUB_Q_ENV = "VLLM_OMNI_TPU_ATTN_V4_SUB_Q"
ATTN_V4_BKV_COMPUTE_IN_ENV = "VLLM_OMNI_TPU_ATTN_V4_BKV_COMPUTE_IN"
ATTN_V4_PERSISTENT_ENV = "VLLM_OMNI_TPU_ATTN_V4_PERSISTENT"
ATTN_V4_PERSISTENT_BRANCH0_ENV = "VLLM_OMNI_TPU_ATTN_V4_PERSISTENT_BRANCH0"
ATTN_V4_REMOTE_CHUNKS_ENV = "VLLM_OMNI_TPU_ATTN_V4_REMOTE_CHUNKS"
ATTN_V4_FAST_BARRIER_ENV = "VLLM_OMNI_TPU_ATTN_V4_FAST_BARRIER"
ATTN_V4_REV_D2D_ENV = "VLLM_OMNI_TPU_ATTN_V4_REV_D2D"
ATTN_V4_REV_D2D_T_ENV = "VLLM_OMNI_TPU_ATTN_V4_REV_D2D_T"
ATTN_V4_REV_D2D_SAFE_BARRIER_ENV = "VLLM_OMNI_TPU_ATTN_V4_REV_D2D_SAFE_BARRIER"
ATTN_V4_DB_Q_OUT_ENV = "VLLM_OMNI_TPU_ATTN_V4_DB_Q_OUT"
ATTN_V4_BLOCK_KV_ENV = "VLLM_OMNI_TPU_ATTN_V4_BLOCK_KV"
ATTN_V4_HYBRID_FAST_ENV = "VLLM_OMNI_TPU_ATTN_V4_HYBRID_FAST"
ATTN_V4_HYBRID_FIXED_BKV_COMPUTE_ENV = "VLLM_OMNI_TPU_ATTN_V4_HYBRID_FIXED_BKV_COMPUTE"
ATTN_V4_HYBRID_ONLINE_BKV_COMPUTE_ENV = (
    "VLLM_OMNI_TPU_ATTN_V4_HYBRID_ONLINE_BKV_COMPUTE"
)
ATTN_V4_VIRTUAL_CENTER_K_ENV = "VLLM_OMNI_TPU_ATTN_V4_VIRTUAL_CENTER_K"

# 8 x 2304 = 18432 = 9 x 2048: WAN 2.2 720p (s_local=18944) keeps the exact same
# main/tail split with one fewer KV block per Ulysses shard, which removes one
# MXU pipeline fill/drain per block (Stage 3b v7x: -0.23 ms/call, p=0.006).
DEFAULT_V4_BLOCK_KV = 2304
# VMEM guard: bkv=3072 at bq=4736 exhausts 64 MiB VMEM on register-spill slots.
_MAX_V4_SCORE_TILE = 4736 * 2304


def attn_v4_enabled() -> bool:
    return _env_flag(ATTN_V4_ENV, False)


def attn_v4_hybrid_fast_enabled() -> bool:
    return _env_flag(ATTN_V4_HYBRID_FAST_ENV, False)


def attn_v4_virtual_center_k_enabled() -> bool:
    return _env_flag(ATTN_V4_VIRTUAL_CENTER_K_ENV, False)


def attn_v4_rev_d2d_enabled() -> bool:
    return _env_flag(ATTN_V4_REV_D2D_ENV, False)


def attn_v4_rev_d2d_t_enabled() -> bool:
    return attn_v4_rev_d2d_enabled() and _env_flag(ATTN_V4_REV_D2D_T_ENV, False)


@dataclass(frozen=True)
class _V4KernelConfig:
    inline_tail: bool
    split_uk: bool
    hoist_q: bool
    roll_inner: bool
    fixed_bkv_compute: int
    online_bkv_compute: int
    sub_q: int
    bkv_compute_in: int
    remote_chunks: int
    fast_barrier: bool
    db_q_out: bool
    rev_d2d_safe_barrier: bool


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _resolve_bkv_compute(bkv: int, requested: int) -> int:
    if requested <= 0 or requested >= bkv:
        return bkv
    if bkv % requested != 0:
        raise ValueError(f"bkv={bkv} must be divisible by bkv_compute={requested}")
    if requested % NUM_SUBLANES != 0:
        raise ValueError(
            f"bkv_compute={requested} must be divisible by NUM_SUBLANES={NUM_SUBLANES}"
        )
    return requested


def _maybe_override_block_kv(
    bsizes: BlockSizes,
    full_tiles: int,
    tail_lens: tuple[int, ...],
    *,
    s_local: int,
    kv_seq_len: int | None,
    uly_size: int,
) -> tuple[BlockSizes, int, tuple[int, ...]]:
    """Returns ``(bsizes, full_tiles, tail_lens)`` with an optional larger block_kv.

    The override is only adopted when it keeps the identical main/tail split
    (same ``s_main``), strictly reduces the KV block count, and stays within
    the VMEM-safe score tile size. Otherwise the original plan is returned.
    """
    orig = (bsizes, full_tiles, tail_lens)
    req = _env_int(ATTN_V4_BLOCK_KV_ENV, DEFAULT_V4_BLOCK_KV)
    if req <= 0 or req == bsizes.block_kv or req % NUM_LANES != 0:
        return orig
    if req * bsizes.block_q > _MAX_V4_SCORE_TILE:
        return orig
    new_full = s_local // req
    if new_full < 1 or new_full >= full_tiles:
        return orig
    if new_full * req != full_tiles * bsizes.block_kv:
        return orig
    if sum(tail_lens) > req:
        return orig
    del kv_seq_len, uly_size  # Same s_main => identical tail_lens.
    return BlockSizes(bsizes.block_q, req), new_full, tail_lens


def _q_subtile_config(bq: int, sub_q: int) -> tuple[int, int]:
    if sub_q <= 0 or sub_q >= bq:
        return 1, bq
    if bq % sub_q != 0:
        raise ValueError(f"block_q={bq} must be divisible by sub_q={sub_q}")
    if sub_q % NUM_LANES != 0:
        raise ValueError(f"sub_q={sub_q} must be divisible by NUM_LANES={NUM_LANES}")
    return bq // sub_q, sub_q


def _resolve_v4_config(
    bsizes: BlockSizes,
    *,
    inline_tail: bool | None = None,
    split_uk: bool | None = None,
    hoist_q: bool | None = None,
    roll_inner: bool | None = None,
    fixed_bkv_compute: int | None = None,
    online_bkv_compute: int | None = None,
    sub_q: int | None = None,
    bkv_compute_in: int | None = None,
    remote_chunks: int | None = None,
    fast_barrier: bool | None = None,
    db_q_out: bool | None = None,
    rev_d2d_safe_barrier: bool | None = None,
) -> _V4KernelConfig:
    bkv = bsizes.block_kv
    req_fixed = (
        _env_int(ATTN_V4_FIXED_BKV_COMPUTE_ENV, bkv)
        if fixed_bkv_compute is None
        else int(fixed_bkv_compute)
    )
    req_online = (
        _env_int(ATTN_V4_ONLINE_BKV_COMPUTE_ENV, 256)
        if online_bkv_compute is None
        else int(online_bkv_compute)
    )
    req_sub_q = _env_int(ATTN_V4_SUB_Q_ENV, 0) if sub_q is None else int(sub_q)
    req_in = (
        _env_int(ATTN_V4_BKV_COMPUTE_IN_ENV, 0)
        if bkv_compute_in is None
        else int(bkv_compute_in)
    )
    if req_in > 0 and req_in % NUM_SUBLANES != 0:
        raise ValueError(f"bkv_compute_in={req_in} must be divisible by {NUM_SUBLANES}")
    req_chunks = (
        _env_int(ATTN_V4_REMOTE_CHUNKS_ENV, 0)
        if remote_chunks is None
        else int(remote_chunks)
    )
    return _V4KernelConfig(
        inline_tail=(
            _env_flag(ATTN_V4_INLINE_TAIL_ENV, True)
            if inline_tail is None
            else bool(inline_tail)
        ),
        split_uk=(
            _env_flag(ATTN_V4_SPLIT_UK_ENV, False)
            if split_uk is None
            else bool(split_uk)
        ),
        hoist_q=(
            _env_flag(ATTN_V4_HOIST_Q_ENV, False) if hoist_q is None else bool(hoist_q)
        ),
        roll_inner=(
            _env_flag(ATTN_V4_ROLL_INNER_ENV, False)
            if roll_inner is None
            else bool(roll_inner)
        ),
        fixed_bkv_compute=_resolve_bkv_compute(bkv, req_fixed),
        online_bkv_compute=_resolve_bkv_compute(bkv, req_online),
        sub_q=req_sub_q,
        bkv_compute_in=req_in,
        remote_chunks=max(0, req_chunks),
        fast_barrier=(
            _env_flag(ATTN_V4_FAST_BARRIER_ENV, True)
            if fast_barrier is None
            else bool(fast_barrier)
        ),
        db_q_out=(
            _env_flag(ATTN_V4_DB_Q_OUT_ENV, True)
            if db_q_out is None
            else bool(db_q_out)
        ),
        rev_d2d_safe_barrier=(
            _env_flag(ATTN_V4_REV_D2D_SAFE_BARRIER_ENV, True)
            if rev_d2d_safe_barrier is None
            else bool(rev_d2d_safe_barrier)
        ),
    )


def compute_per_tile_mk_uly_split(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    bq: int,
    uly_size: int,
    score_scale: float,
    ring_axis: str = "ring",
    gate: float = FIXED_M_SAFE_BOUND,
    v_max_bound: float = RING_V_MAX_BOUND,
    v_ok: jax.Array | None = None,
    kv_seq_len: int | None = None,
    one_pass: bool | None = None,
    q_sq_max_tiles: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Computes per-``(total_q_head, q_tile)`` fixed-m metadata ``(2, U*H_u, q_tiles)``.

    Allows fixed-m vs online softmax dispatch per ``(head, Q-tile)`` instead of
    collapsing an entire head to online softmax when a single Q-tile exceeds the
    safe ``gate_bound``.
    """
    eff_one_pass = (
        _env_flag(RING_FIXED_M_1PASS_ENV) if one_pass is None else bool(one_pass)
    )
    b, uh_q, s_local, d_qk = query.shape
    _, uh_kv, _, d_v = value.shape
    if s_local % bq != 0:
        raise ValueError(f"s_local={s_local} must be divisible by bq={bq}")
    q_tiles = s_local // bq
    h_q = uh_q // uly_size
    h_kv = uh_kv // uly_size
    s_total = uly_size * s_local
    eff_kv = s_total if kv_seq_len is None else kv_seq_len

    k5 = key.reshape(b, uly_size, h_kv, s_local, d_qk)
    v5 = value.reshape(b, uly_size, h_kv, s_local, d_v)

    valid_mask: jax.Array | None = None
    if eff_kv < s_total:
        if eff_kv <= 0:
            raise ValueError(f"kv_seq_len must be positive, got {eff_kv}")
        pos = (
            jnp.arange(uly_size, dtype=jnp.int32)[:, None] * s_local
            + jnp.arange(s_local, dtype=jnp.int32)[None, :]
        )
        valid_mask = (pos < eff_kv)[None, :, None, :]  # (1, U, 1, S_local)

    if q_sq_max_tiles is not None:
        if q_sq_max_tiles.shape != (b, uh_q, q_tiles):
            raise ValueError(
                f"Expected q_sq_max_tiles shape {(b, uh_q, q_tiles)}, "
                f"got {q_sq_max_tiles.shape}"
            )
        qn_max_tile = jnp.sqrt(
            jnp.maximum(q_sq_max_tiles.astype(jnp.float32), 0.0).max(axis=0)
        )
    else:
        q_sq = (query.astype(jnp.float32) ** 2).sum(axis=-1)
        if valid_mask is not None:
            valid_q = jnp.broadcast_to(
                valid_mask.reshape(1, uly_size, 1, s_local),
                (1, uly_size, h_q, s_local),
            ).reshape(1, uh_q, s_local)
            q_sq = jnp.where(valid_q, q_sq, 0.0)
        qn_max_tile = jnp.sqrt(q_sq.reshape(b, uh_q, q_tiles, bq).max(axis=(0, 3)))
    if score_scale != 1.0:
        qn_max_tile = qn_max_tile * abs(score_scale)

    k32 = k5.astype(jnp.float32)
    if valid_mask is not None:
        k_masked = jnp.where(valid_mask[..., None], k32, 0.0)
        k_mean_local = k_masked.sum(axis=(1, 3), keepdims=True) / float(eff_kv)
    else:
        k_masked = k32
        k_mean_local = k32.mean(axis=(1, 3), keepdims=True)
    k_mean_global = lax.pmean(k_mean_local, axis_name=ring_axis)
    kn_mean_norm = jnp.sqrt((k_mean_global**2).sum(axis=-1)).max(axis=(0, 1, 3))

    if eff_one_pass:
        k_sq = (k_masked * k_masked).sum(axis=-1)
        kn_stat = jnp.sqrt(lax.pmax(k_sq.max(axis=(0, 1, 3)), axis_name=ring_axis))
    else:
        k_cent = k32 - k_mean_global
        if valid_mask is not None:
            k_cent = jnp.where(valid_mask[..., None], k_cent, 0.0)
        k_cent_sq = (k_cent * k_cent).sum(axis=-1)
        kn_stat = jnp.sqrt(lax.pmax(k_cent_sq.max(axis=(0, 1, 3)), axis_name=ring_axis))

    rep = h_q // h_kv
    if rep > 1:
        kn_stat = jnp.repeat(kn_stat, rep)
        kn_mean_norm = jnp.repeat(kn_mean_norm, rep)
    kn_stat_u = jnp.tile(kn_stat, uly_size)[:, None]
    kn_mean_u = jnp.tile(kn_mean_norm, uly_size)[:, None]

    if eff_one_pass:
        m_bound = qn_max_tile * kn_stat_u
        gate_bound = qn_max_tile * (kn_stat_u + kn_mean_u)
    else:
        m_bound = qn_max_tile * (kn_stat_u + kn_mean_u)
        gate_bound = qn_max_tile * (kn_stat_u + 2.0 * kn_mean_u)

    if v_ok is None:
        v_abs = jnp.abs(v5)
        if valid_mask is not None:
            v_abs = jnp.where(
                valid_mask[..., None], v_abs, jnp.asarray(0, dtype=v_abs.dtype)
            )
        v_max_local = jnp.max(v_abs).astype(jnp.float32)
        v_max_global = lax.pmax(v_max_local, axis_name=ring_axis)
        v_ok = v_max_global <= v_max_bound

    tile_ok = (gate_bound <= gate) & v_ok
    mk_tiles = jnp.stack([jnp.ceil(m_bound), tile_ok.astype(jnp.float32)])
    all_fixed_local = jnp.all(tile_ok).astype(jnp.int32)
    all_fixed_global = lax.pmin(all_fixed_local, axis_name=ring_axis) > 0
    return mk_tiles, all_fixed_global


def _normalize_mk_for_kernel(
    mk: jax.Array,
    *,
    num_q_heads: int,
    uly_size: int,
    q_tiles: int,
) -> tuple[jax.Array, bool]:
    """Returns 2D ``(2, entries)`` SMEM metadata and whether it is per-tile."""
    total_q_heads = num_q_heads * uly_size
    if mk.ndim == 2:
        if mk.shape[0] != 2:
            raise ValueError(f"Expected mk leading dim 2, got {mk.shape}")
        if mk.shape[1] == total_q_heads:
            return mk.astype(jnp.float32), False
        if mk.shape[1] == num_q_heads:
            return jnp.tile(mk.astype(jnp.float32), (1, uly_size)), False
        raise ValueError(
            f"Incompatible mk shape {mk.shape} for "
            f"num_q_heads={num_q_heads}, uly_size={uly_size}"
        )
    if mk.ndim == 3:
        if mk.shape[0] != 2 or mk.shape[2] != q_tiles:
            raise ValueError(
                f"Expected per_tile_mk shape (2, H, {q_tiles}), got {mk.shape}"
            )
        if mk.shape[1] == num_q_heads:
            mk = jnp.tile(mk, (1, uly_size, 1))
        elif mk.shape[1] != total_q_heads:
            raise ValueError(
                f"Incompatible per_tile_mk heads {mk.shape[1]} "
                f"vs {num_q_heads}/{total_q_heads}"
            )
        return mk.astype(jnp.float32).reshape(2, total_q_heads * q_tiles), True
    raise ValueError(f"Expected mk ndim 2 or 3, got {mk.ndim}")


def _mask_kv_tail(
    qk: jax.Array,
    v_chunk: jax.Array,
    valid_len: int,
) -> tuple[jax.Array, jax.Array]:
    v_mask = lax.broadcasted_iota(jnp.int32, v_chunk.shape, 0) < valid_len
    v_masked = jnp.where(v_mask, v_chunk, jnp.asarray(0, dtype=v_chunk.dtype))
    qk_mask = lax.broadcasted_iota(jnp.int32, qk.shape, 0) < valid_len
    qk_masked = jnp.where(qk_mask, qk, DEFAULT_MASK_VALUE)
    return qk_masked, v_masked


def _fixed_inner_step(
    q_sub: jax.Array,
    k_chunk: jax.Array,
    v_chunk: jax.Array,
    o_acc: jax.Array,
    l_acc: jax.Array,
    m_fixed: jax.Array,
    *,
    score_scale: float,
    valid_len: int | None,
    bkv_compute_in: int,
) -> tuple[jax.Array, jax.Array]:
    """Single fixed-m update over one ``(bkv_c, sq)`` tile."""
    qk = lax.dot_general(
        k_chunk, q_sub, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    if score_scale != 1.0:
        qk = qk * score_scale
    if valid_len is not None:
        qk, v_chunk = _mask_kv_tail(qk, v_chunk, valid_len)

    sv_dims = (((0,), (0,)), ((), ()))
    rows = qk.shape[0]
    step = (
        bkv_compute_in
        if (
            0 < bkv_compute_in < rows
            and valid_len is None
            and rows % bkv_compute_in == 0
        )
        else rows
    )
    for off in range(0, rows, step):
        qk_sl = qk[off : off + step] if step < rows else qk
        v_sl = v_chunk[off : off + step] if step < rows else v_chunk
        s_curr = _exp2(qk_sl - m_fixed)
        s_cast = s_curr.astype(q_sub.dtype)
        l_acc = l_acc + s_curr.sum(axis=0, keepdims=True).astype(jnp.float32)
        o_acc = o_acc + lax.dot_general(
            v_sl, s_cast, sv_dims, preferred_element_type=jnp.float32
        )
    return o_acc, l_acc


def _online_inner_step(
    q_sub: jax.Array,
    k_chunk: jax.Array,
    v_chunk: jax.Array,
    o_acc: jax.Array,
    m_acc: jax.Array,
    l_acc: jax.Array,
    *,
    score_scale: float,
    valid_len: int | None,
    bkv_compute_in: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Single online-softmax update over one ``(bkv_c, sq)`` tile."""
    qk = lax.dot_general(
        k_chunk, q_sub, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    if score_scale != 1.0:
        qk = qk * score_scale
    if valid_len is not None:
        qk, v_chunk = _mask_kv_tail(qk, v_chunk, valid_len)

    sv_dims = (((0,), (0,)), ((), ()))
    rows = qk.shape[0]
    step = (
        bkv_compute_in
        if (
            0 < bkv_compute_in < rows
            and valid_len is None
            and rows % bkv_compute_in == 0
        )
        else rows
    )
    for off in range(0, rows, step):
        qk_sl = qk[off : off + step] if step < rows else qk
        v_sl = v_chunk[off : off + step] if step < rows else v_chunk
        m_curr = qk_sl.max(axis=0)[None, :]
        m_next = jnp.maximum(m_acc, m_curr)
        s_curr = _exp2(qk_sl - m_next[0:1])
        s_cast = s_curr.astype(q_sub.dtype)
        l_curr = s_curr.sum(axis=0, keepdims=True).astype(jnp.float32)
        alpha = _exp2(m_acc - m_next)
        o_curr = lax.dot_general(
            v_sl, s_cast, sv_dims, preferred_element_type=jnp.float32
        )
        o_acc = alpha[0:1, ...] * o_acc + o_curr
        m_acc = m_next
        l_acc = l_curr + alpha * l_acc
    return o_acc, m_acc, l_acc


def _run_fori(
    lo: int,
    hi: int,
    body_fn: Any,
    init_val: Any,
    *,
    unroll: bool | None = None,
) -> Any:
    """Module-level wrapper so ``lax.fori_loop`` passes PF108 cleanly."""
    if unroll is None:
        return lax.fori_loop(lo, hi, body_fn, init_val)
    return lax.fori_loop(lo, hi, body_fn, init_val, unroll=unroll)


def _read_sc(ref: Any, si: int, use_2d: bool) -> jax.Array:
    return ref[...] if use_2d else ref[si]


def _write_sc(ref: Any, si: int, val: jax.Array, use_2d: bool) -> None:
    if use_2d:
        ref[...] = val
    else:
        ref[si] = val


def _slice_m_fixed(m_fixed: Any, si: int, eff_sq: int, use_2d: bool) -> Any:
    if use_2d or jnp.ndim(m_fixed) == 0:
        return m_fixed
    return m_fixed[:, si * eff_sq : (si + 1) * eff_sq]


def _compute_kv_block(
    q_buf: Any,
    k_buf: Any,
    v_buf: Any,
    o_sc: Any,
    l_sc: Any,
    m_sc: Any,
    m_fixed: Any,
    *,
    is_fixed: Any,
    uniform_fixed: bool,
    bq: int,
    bkv: int,
    bkv_fixed: int,
    bkv_online: int,
    num_sq: int,
    eff_sq: int,
    score_scale: float,
    cfg: _V4KernelConfig,
) -> None:
    """Computes one ``(bkv, D)`` K/V block using fixed-m or online softmax."""
    use_2d = num_sq == 1

    def _q_slice(si: int) -> Any:
        return q_buf[...] if use_2d else q_buf[pl.ds(si * eff_sq, eff_sq), :]

    def _run_sub_fixed(si: int) -> None:
        m_sub = _slice_m_fixed(m_fixed, si, eff_sq, use_2d)
        q_hoisted = _q_slice(si) if cfg.hoist_q else None
        n_sub = bkv // bkv_fixed
        if n_sub == 1:
            q_sub = q_hoisted if q_hoisted is not None else _q_slice(si)
            o_new, l_new = _fixed_inner_step(
                q_sub,
                k_buf[...],
                v_buf[...],
                _read_sc(o_sc, si, use_2d),
                _read_sc(l_sc, si, use_2d),
                m_sub,
                score_scale=score_scale,
                valid_len=None,
                bkv_compute_in=cfg.bkv_compute_in,
            )
            _write_sc(o_sc, si, o_new, use_2d)
            _write_sc(l_sc, si, l_new, use_2d)
            return

        if eff_sq <= 512:

            def _body_carry(k_idx: Any, carry: tuple[jax.Array, jax.Array]):
                o_acc, l_acc = carry
                q_sub = q_hoisted if q_hoisted is not None else _q_slice(si)
                sk = pl.ds(k_idx * bkv_fixed, bkv_fixed)
                return _fixed_inner_step(
                    q_sub,
                    k_buf[sk, :],
                    v_buf[sk, :],
                    o_acc,
                    l_acc,
                    m_sub,
                    score_scale=score_scale,
                    valid_len=None,
                    bkv_compute_in=cfg.bkv_compute_in,
                )

            o_res, l_res = _run_fori(
                0,
                n_sub,
                _body_carry,
                (_read_sc(o_sc, si, use_2d), _read_sc(l_sc, si, use_2d)),
                unroll=not cfg.roll_inner,
            )
            _write_sc(o_sc, si, o_res, use_2d)
            _write_sc(l_sc, si, l_res, use_2d)
            return

        def _body_ref(k_idx: Any, _: None) -> None:
            q_sub = q_hoisted if q_hoisted is not None else _q_slice(si)
            sk = pl.ds(k_idx * bkv_fixed, bkv_fixed)
            o_new, l_new = _fixed_inner_step(
                q_sub,
                k_buf[sk, :],
                v_buf[sk, :],
                _read_sc(o_sc, si, use_2d),
                _read_sc(l_sc, si, use_2d),
                m_sub,
                score_scale=score_scale,
                valid_len=None,
                bkv_compute_in=cfg.bkv_compute_in,
            )
            _write_sc(o_sc, si, o_new, use_2d)
            _write_sc(l_sc, si, l_new, use_2d)

        _run_fori(0, n_sub, _body_ref, None, unroll=not cfg.roll_inner)

    def _run_sub_online(si: int) -> None:
        assert m_sc is not None
        q_hoisted = _q_slice(si) if cfg.hoist_q else None
        n_sub = bkv // bkv_online
        if n_sub == 1:
            q_sub = q_hoisted if q_hoisted is not None else _q_slice(si)
            o_new, m_new, l_new = _online_inner_step(
                q_sub,
                k_buf[...],
                v_buf[...],
                _read_sc(o_sc, si, use_2d),
                _read_sc(m_sc, si, use_2d),
                _read_sc(l_sc, si, use_2d),
                score_scale=score_scale,
                valid_len=None,
                bkv_compute_in=cfg.bkv_compute_in,
            )
            _write_sc(o_sc, si, o_new, use_2d)
            _write_sc(m_sc, si, m_new, use_2d)
            _write_sc(l_sc, si, l_new, use_2d)
            return

        if eff_sq <= 512:

            def _body_carry(k_idx: Any, carry: tuple[jax.Array, jax.Array, jax.Array]):
                o_acc, m_acc, l_acc = carry
                q_sub = q_hoisted if q_hoisted is not None else _q_slice(si)
                sk = pl.ds(k_idx * bkv_online, bkv_online)
                return _online_inner_step(
                    q_sub,
                    k_buf[sk, :],
                    v_buf[sk, :],
                    o_acc,
                    m_acc,
                    l_acc,
                    score_scale=score_scale,
                    valid_len=None,
                    bkv_compute_in=cfg.bkv_compute_in,
                )

            o_res, m_res, l_res = _run_fori(
                0,
                n_sub,
                _body_carry,
                (
                    _read_sc(o_sc, si, use_2d),
                    _read_sc(m_sc, si, use_2d),
                    _read_sc(l_sc, si, use_2d),
                ),
                unroll=not cfg.roll_inner,
            )
            _write_sc(o_sc, si, o_res, use_2d)
            _write_sc(m_sc, si, m_res, use_2d)
            _write_sc(l_sc, si, l_res, use_2d)
            return

        def _body_ref(k_idx: Any, _: None) -> None:
            q_sub = q_hoisted if q_hoisted is not None else _q_slice(si)
            sk = pl.ds(k_idx * bkv_online, bkv_online)
            o_new, m_new, l_new = _online_inner_step(
                q_sub,
                k_buf[sk, :],
                v_buf[sk, :],
                _read_sc(o_sc, si, use_2d),
                _read_sc(m_sc, si, use_2d),
                _read_sc(l_sc, si, use_2d),
                score_scale=score_scale,
                valid_len=None,
                bkv_compute_in=cfg.bkv_compute_in,
            )
            _write_sc(o_sc, si, o_new, use_2d)
            _write_sc(m_sc, si, m_new, use_2d)
            _write_sc(l_sc, si, l_new, use_2d)

        _run_fori(0, n_sub, _body_ref, None, unroll=not cfg.roll_inner)

    def _run_fixed_all() -> None:
        for si in range(num_sq):
            _run_sub_fixed(si)

    def _run_online_all() -> None:
        for si in range(num_sq):
            _run_sub_online(si)

    if uniform_fixed:
        _run_fixed_all()
        return

    @pl.when(is_fixed)
    def _do_fixed():
        _run_fixed_all()

    @pl.when(jnp.logical_not(is_fixed))
    def _do_online():
        _run_online_all()


def _compute_tail_block(
    q_buf: Any,
    kt_buf: Any,
    vt_buf: Any,
    o_sc: Any,
    l_sc: Any,
    m_sc: Any,
    m_fixed: Any,
    *,
    is_fixed: Any,
    uniform_fixed: bool,
    tot_tail: int,
    bkv_fixed: int,
    bkv_online: int,
    num_sq: int,
    eff_sq: int,
    score_scale: float,
    cfg: _V4KernelConfig,
) -> None:
    """Computes the ragged Ulysses-tail K/V block inside ``kt_buf/vt_buf``."""
    use_2d = num_sq == 1

    def _tail_pass(bkv_c: int, *, fixed_pass: bool) -> None:
        full_t = tot_tail // bkv_c
        rem_t = tot_tail % bkv_c
        aligned_rem = (
            ((rem_t + NUM_SUBLANES - 1) // NUM_SUBLANES) * NUM_SUBLANES
            if rem_t > 0
            else 0
        )
        for si in range(num_sq):
            m_sub = _slice_m_fixed(m_fixed, si, eff_sq, use_2d)
            q_sub = q_buf[...] if use_2d else q_buf[pl.ds(si * eff_sq, eff_sq), :]
            o_acc = _read_sc(o_sc, si, use_2d)
            l_acc = _read_sc(l_sc, si, use_2d)
            m_acc = None if fixed_pass else _read_sc(m_sc, si, use_2d)

            if full_t == 1:
                sk = pl.ds(0, bkv_c)
                if fixed_pass:
                    o_acc, l_acc = _fixed_inner_step(
                        q_sub,
                        kt_buf[sk, :],
                        vt_buf[sk, :],
                        o_acc,
                        l_acc,
                        m_sub,
                        score_scale=score_scale,
                        valid_len=None,
                        bkv_compute_in=cfg.bkv_compute_in,
                    )
                else:
                    assert m_acc is not None
                    o_acc, m_acc, l_acc = _online_inner_step(
                        q_sub,
                        kt_buf[sk, :],
                        vt_buf[sk, :],
                        o_acc,
                        m_acc,
                        l_acc,
                        score_scale=score_scale,
                        valid_len=None,
                        bkv_compute_in=cfg.bkv_compute_in,
                    )
            elif full_t > 1:
                if eff_sq <= 512:
                    if fixed_pass:

                        def _t_fix(
                            t_idx: Any,
                            carry: tuple[jax.Array, jax.Array],
                            _q: jax.Array = q_sub,
                            _m: Any = m_sub,
                        ):
                            sk = pl.ds(t_idx * bkv_c, bkv_c)
                            return _fixed_inner_step(
                                _q,
                                kt_buf[sk, :],
                                vt_buf[sk, :],
                                carry[0],
                                carry[1],
                                _m,
                                score_scale=score_scale,
                                valid_len=None,
                                bkv_compute_in=cfg.bkv_compute_in,
                            )

                        o_acc, l_acc = _run_fori(
                            0,
                            full_t,
                            _t_fix,
                            (o_acc, l_acc),
                            unroll=not cfg.roll_inner,
                        )
                    else:
                        assert m_acc is not None

                        def _t_onl(
                            t_idx: Any,
                            carry: tuple[jax.Array, jax.Array, jax.Array],
                            _q: jax.Array = q_sub,
                        ):
                            sk = pl.ds(t_idx * bkv_c, bkv_c)
                            return _online_inner_step(
                                _q,
                                kt_buf[sk, :],
                                vt_buf[sk, :],
                                carry[0],
                                carry[1],
                                carry[2],
                                score_scale=score_scale,
                                valid_len=None,
                                bkv_compute_in=cfg.bkv_compute_in,
                            )

                        o_acc, m_acc, l_acc = _run_fori(
                            0,
                            full_t,
                            _t_onl,
                            (o_acc, m_acc, l_acc),
                            unroll=not cfg.roll_inner,
                        )
                else:
                    for t_idx in range(full_t):
                        sk = pl.ds(t_idx * bkv_c, bkv_c)
                        if fixed_pass:
                            o_acc, l_acc = _fixed_inner_step(
                                q_sub,
                                kt_buf[sk, :],
                                vt_buf[sk, :],
                                o_acc,
                                l_acc,
                                m_sub,
                                score_scale=score_scale,
                                valid_len=None,
                                bkv_compute_in=cfg.bkv_compute_in,
                            )
                        else:
                            assert m_acc is not None
                            o_acc, m_acc, l_acc = _online_inner_step(
                                q_sub,
                                kt_buf[sk, :],
                                vt_buf[sk, :],
                                o_acc,
                                m_acc,
                                l_acc,
                                score_scale=score_scale,
                                valid_len=None,
                                bkv_compute_in=cfg.bkv_compute_in,
                            )

            if rem_t > 0:
                start = full_t * bkv_c
                sk = pl.ds(start, aligned_rem)
                valid_len = None if rem_t == aligned_rem else rem_t
                if fixed_pass:
                    o_acc, l_acc = _fixed_inner_step(
                        q_sub,
                        kt_buf[sk, :],
                        vt_buf[sk, :],
                        o_acc,
                        l_acc,
                        m_sub,
                        score_scale=score_scale,
                        valid_len=valid_len,
                        bkv_compute_in=0,
                    )
                else:
                    assert m_acc is not None
                    o_acc, m_acc, l_acc = _online_inner_step(
                        q_sub,
                        kt_buf[sk, :],
                        vt_buf[sk, :],
                        o_acc,
                        m_acc,
                        l_acc,
                        score_scale=score_scale,
                        valid_len=valid_len,
                        bkv_compute_in=0,
                    )

            _write_sc(o_sc, si, o_acc, use_2d)
            _write_sc(l_sc, si, l_acc, use_2d)
            if not fixed_pass:
                assert m_acc is not None
                _write_sc(m_sc, si, m_acc, use_2d)

    if uniform_fixed:
        _tail_pass(bkv_fixed, fixed_pass=True)
        return

    @pl.when(is_fixed)
    def _do_tail_fixed():
        _tail_pass(bkv_fixed, fixed_pass=True)

    @pl.when(jnp.logical_not(is_fixed))
    def _do_tail_online():
        _tail_pass(bkv_online, fixed_pass=False)


def _plan_inline_tail(
    *,
    s_local: int,
    s_main: int,
    bkv: int,
    tail_lens: tuple[int, ...],
    allow_inline: bool,
) -> tuple[bool, tuple[int, ...], int]:
    """Returns ``(use_inline, tail_copy_lens, rem_copy_len)``."""
    tot_tail = sum(tail_lens)
    if tot_tail == 0:
        return False, (), s_main
    if not allow_inline or any(tl % NUM_SUBLANES != 0 for tl in tail_lens):
        return False, (), s_main

    padded = tuple(
        min(s_local - s_main, ((tl + NUM_LANES - 1) // NUM_LANES) * NUM_LANES)
        if tl > 0
        else 0
        for tl in tail_lens
    )
    copy_lens = padded if sum(padded) <= bkv else tuple(tail_lens)
    # Check strictly that non-last nonzero tail shards have zero slack between
    # valid rows and copied rows so packed tail rows [0:tot_tail] stay contiguous.
    nonzero_indices = [u for u, tl in enumerate(tail_lens) if tl > 0]
    for u in nonzero_indices[:-1]:
        if copy_lens[u] != tail_lens[u]:
            copy_lens = tuple(tail_lens)
            break
    if any(s_main + cl > s_local for cl in copy_lens) or sum(copy_lens) > bkv:
        return False, (), s_main
    rem_copy_len = s_main + max(copy_lens)
    return True, copy_lens, rem_copy_len


def persistent_ring_flash_attention_uly_split_v4(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mk: jax.Array,
    bsizes: BlockSizes,
    *,
    uly_size: int,
    full_tiles: int,
    tail_lens: tuple[int, ...],
    score_scale: float,
    ring_axis: str = "ring",
    uly_axis: str | None = None,
    rev_d2d: bool = False,
    rev_d2d_t: bool = False,
    fixed_mode: bool | str = True,
    out_dtype: Any | None = None,
    k_mean: jax.Array | None = None,
    disable_bounds_checks: bool | None = None,
    skip_device_barrier: bool | None = None,
    interpret: Any = False,
    v4_config: _V4KernelConfig | None = None,
) -> jax.Array:
    """Single-launch persistent 2-hop Ulysses-split ring attention megakernel."""
    if lax.axis_size(ring_axis) != 2:
        raise ValueError(
            f"persistent_v4 requires ring_size == 2, got {lax.axis_size(ring_axis)}"
        )
    if fixed_mode is False:
        mode_kind = "hybrid"
    elif fixed_mode in (True, "hybrid"):
        mode_kind = "fixed" if fixed_mode is True else "hybrid"
    else:
        raise ValueError(f"Unsupported fixed_mode={fixed_mode!r}")

    q3 = q[0] if q.ndim == 4 else q
    k3 = k[0] if k.ndim == 4 else k
    v3 = v[0] if v.ndim == 4 else v
    total_q_heads, s_local, head_dim_qk = q3.shape
    total_kv_heads, _, head_dim_v = v3.shape
    num_q_heads = total_q_heads // uly_size
    num_kv_heads = total_kv_heads // uly_size
    q_heads_per_kv_head = num_q_heads // num_kv_heads
    bq, bkv = bsizes.block_q, bsizes.block_kv
    q_tiles = s_local // bq
    s_main = full_tiles * bkv
    tot_tail = sum(tail_lens)
    has_tail = tot_tail > 0

    has_k_mean = k_mean is not None
    if k_mean is not None:
        km_norm = (
            jnp.tile(k_mean, (uly_size, 1))
            if k_mean.shape[0] == num_q_heads
            else k_mean
        )
        if km_norm.shape != (total_q_heads, head_dim_qk):
            raise ValueError(
                f"k_mean must have shape {(total_q_heads, head_dim_qk)} or "
                f"{(num_q_heads, head_dim_qk)}, got {k_mean.shape}"
            )
        km_hbm_arr: jax.Array | None = _encode_k_mean_hi_lo(km_norm)
    else:
        km_hbm_arr = None

    cfg = _resolve_v4_config(bsizes) if v4_config is None else v4_config
    num_sq, eff_sq = _q_subtile_config(bq, cfg.sub_q)
    uniform_fixed = mode_kind == "fixed"

    eff_rev_d2d = (
        bool(rev_d2d) and (uly_axis is not None) and (uly_size == 2) and uniform_fixed
    )
    eff_rev_d2d_t = eff_rev_d2d and bool(rev_d2d_t)
    eff_out_dtype = q3.dtype if out_dtype is None else out_dtype

    mk_2d, has_per_tile_mk = _normalize_mk_for_kernel(
        mk, num_q_heads=num_q_heads, uly_size=uly_size, q_tiles=q_tiles
    )

    use_inline_tail, tail_copy_lens, rem_copy_len = _plan_inline_tail(
        s_local=s_local,
        s_main=s_main,
        bkv=bkv,
        tail_lens=tail_lens,
        allow_inline=cfg.inline_tail,
    )
    legacy_tail = has_tail and not use_inline_tail
    if legacy_tail:
        k_tail, v_tail, tot_tail, pad_tail = _pad_and_concat_tails(
            k3,
            v3,
            num_kv_heads=num_kv_heads,
            s_main=s_main,
            tail_lens=tail_lens,
        )
    else:
        k_tail = v_tail = None
        pad_tail = 0

    req_chunks = cfg.remote_chunks
    if req_chunks <= 0:
        if num_kv_heads >= 5:
            head_chunks: tuple[tuple[int, int], ...] = (
                (0, 1),
                (1, 4),
                (4, num_kv_heads),
            )
        elif num_kv_heads >= 2:
            head_chunks = ((0, 1), (1, num_kv_heads))
        else:
            head_chunks = ((0, num_kv_heads),)
    else:
        n_c = math.gcd(num_kv_heads, req_chunks)
        hpc = num_kv_heads // n_c
        head_chunks = tuple((c * hpc, (c + 1) * hpc) for c in range(n_c))
    n_chunks = len(head_chunks)

    tiles_per_q_head_pair = q_heads_per_kv_head * q_tiles
    tiles_per_kvh = uly_size * tiles_per_q_head_pair
    total_q_tiles = num_kv_heads * tiles_per_kvh
    use_2d = num_sq == 1

    eff_skip_override = (
        False if (eff_rev_d2d and cfg.rev_d2d_safe_barrier) else skip_device_barrier
    )
    _, eff_disable_bc, eff_skip_barrier, _ = _resolve_compiler_flags(
        uniform_fixed_m=uniform_fixed,
        disable_bounds_checks=disable_bounds_checks,
        skip_device_barrier=eff_skip_override,
        cost_estimate=False,
    )

    def _decode_step(step: Any) -> tuple[Any, Any]:
        kvh = lax.div(step, tiles_per_kvh)
        rem = lax.rem(step, tiles_per_kvh)
        uq = lax.div(rem, tiles_per_q_head_pair)
        rem2 = lax.rem(rem, tiles_per_q_head_pair)
        hq_local = lax.div(rem2, q_tiles)
        qi = lax.rem(rem2, q_tiles)
        h_q = (uq * num_kv_heads + kvh) * q_heads_per_kv_head + hq_local
        return h_q, qi

    def _kern(mk_ref, q_hbm, k_hbm, v_hbm, *refs):
        idx = 0
        if legacy_tail:
            kt_hbm, vt_hbm = refs[idx], refs[idx + 1]
            idx += 2
        else:
            kt_hbm = vt_hbm = None
        if has_k_mean:
            km_hbm = refs[idx]
            idx += 1
        else:
            km_hbm = None

        out_hbm = refs[idx]
        idx += 1
        k_rem_hbm, v_rem_hbm = refs[idx], refs[idx + 1]
        idx += 2
        if legacy_tail:
            kt_rem_hbm, vt_rem_hbm = refs[idx], refs[idx + 1]
            idx += 2
        else:
            kt_rem_hbm = vt_rem_hbm = None
        if eff_rev_d2d:
            out_d2d_hbm = refs[idx]
            idx += 1
        else:
            out_d2d_hbm = None

        q_vmem = refs[idx]
        o_sc = refs[idx + 1]
        l_sc = refs[idx + 2]
        idx += 3
        if uniform_fixed:
            m_sc = None
        else:
            m_sc = refs[idx]
            idx += 1
        if has_k_mean:
            km_vmem = refs[idx]
            idx += 1
        else:
            km_vmem = None
        k_vmem, v_vmem = refs[idx], refs[idx + 1]
        idx += 2
        if legacy_tail:
            kt_vmem, vt_vmem = refs[idx], refs[idx + 1]
            idx += 2
        else:
            kt_vmem = vt_vmem = None
        out_vmem = refs[idx]
        idx += 1

        sem_k = refs[idx]
        sem_v = refs[idx + 1]
        sem_q = refs[idx + 2]
        sem_out = refs[idx + 3]
        idx += 4
        if has_k_mean:
            sem_km = refs[idx]
            idx += 1
        else:
            sem_km = None
        if legacy_tail:
            sem_kt, sem_vt = refs[idx], refs[idx + 1]
            idx += 2
        else:
            sem_kt = sem_vt = None
        bsem = refs[idx]
        send_k_sem = refs[idx + 1]
        recv_k_sem = refs[idx + 2]
        send_v_sem = refs[idx + 3]
        recv_v_sem = refs[idx + 4]
        idx += 5
        if legacy_tail:
            send_kt_sem, recv_kt_sem, send_vt_sem, recv_vt_sem = refs[idx : idx + 4]
            idx += 4
        else:
            send_kt_sem = recv_kt_sem = send_vt_sem = recv_vt_sem = None
        if eff_rev_d2d:
            out_send_sem, out_recv_sem = refs[idx], refs[idx + 1]
            uly_bsem = refs[idx + 2]
            idx += 3
        else:
            out_send_sem = out_recv_sem = uly_bsem = None

        my_ring = lax.axis_index(ring_axis)
        ring_partner = lax.rem(my_ring + 1, 2)
        my_uly = lax.axis_index(uly_axis) if eff_rev_d2d else None
        uly_partner = lax.rem(my_uly + 1, 2) if eff_rev_d2d else None

        _ring_barrier(
            ring_axis,
            ring_partner,
            None if cfg.fast_barrier else bsem.at[0],
            uly_axis=uly_axis if eff_rev_d2d else None,
            uly_peer=uly_partner if eff_rev_d2d else None,
        )
        if eff_rev_d2d and cfg.rev_d2d_safe_barrier and uly_bsem is not None:
            pl.semaphore_signal(
                uly_bsem.at[0],
                1,
                device_id={ring_axis: my_ring, uly_axis: uly_partner},
            )
            pl.semaphore_wait(uly_bsem.at[0], 1)

        # Launch remote K/V chunk transfers across ring before compute begins so
        # ICI overlaps behind hop 0 compute of each chunk.
        k_copies: list[list[Any]] = []
        v_copies: list[list[Any]] = []
        for c, (lo, hi) in enumerate(head_chunks):
            c_k = []
            c_v = []
            hc = hi - lo
            for uk in range(uly_size):
                h0 = uk * num_kv_heads + lo
                h_ds = pl.ds(h0, hc)
                if rem_copy_len == s_local:
                    src_k_ref = k_hbm.at[h_ds]
                    dst_k_ref = k_rem_hbm.at[h_ds]
                    src_v_ref = v_hbm.at[h_ds]
                    dst_v_ref = v_rem_hbm.at[h_ds]
                else:
                    s_ds = pl.ds(0, rem_copy_len)
                    src_k_ref = k_hbm.at[h_ds, s_ds, :]
                    dst_k_ref = k_rem_hbm.at[h_ds, s_ds, :]
                    src_v_ref = v_hbm.at[h_ds, s_ds, :]
                    dst_v_ref = v_rem_hbm.at[h_ds, s_ds, :]
                ck = pltpu.make_async_remote_copy(
                    src_k_ref,
                    dst_k_ref,
                    send_k_sem.at[c, uk],
                    recv_k_sem.at[c, uk],
                    device_id={ring_axis: ring_partner},
                )
                cv = pltpu.make_async_remote_copy(
                    src_v_ref,
                    dst_v_ref,
                    send_v_sem.at[c, uk],
                    recv_v_sem.at[c, uk],
                    device_id={ring_axis: ring_partner},
                )
                ck.start()
                cv.start()
                c_k.append(ck)
                c_v.append(cv)
            k_copies.append(c_k)
            v_copies.append(c_v)

        kt_copy = vt_copy = None
        if legacy_tail:
            assert kt_hbm is not None and vt_hbm is not None
            assert kt_rem_hbm is not None and vt_rem_hbm is not None
            kt_copy = pltpu.make_async_remote_copy(
                kt_hbm,
                kt_rem_hbm,
                send_kt_sem.at[0],
                recv_kt_sem.at[0],
                device_id={ring_axis: ring_partner},
            )
            vt_copy = pltpu.make_async_remote_copy(
                vt_hbm,
                vt_rem_hbm,
                send_vt_sem.at[0],
                recv_vt_sem.at[0],
                device_id={ring_axis: ring_partner},
            )
            kt_copy.start()
            vt_copy.start()

        out_d2d_copies: list[Any] = []
        if eff_rev_d2d:
            assert out_d2d_hbm is not None
            half_uh = total_q_heads // 2
            d2d_ds = pl.ds((1 - my_uly) * half_uh, half_uh)
            out_d2d_copies.append(
                pltpu.make_async_remote_copy(
                    out_hbm.at[d2d_ds],
                    out_d2d_hbm,
                    out_send_sem.at[0],
                    out_recv_sem.at[0],
                    device_id={ring_axis: my_ring, uly_axis: uly_partner},
                )
            )

        def _wait_remote_uk(step_cur: Any, uk_w: int) -> None:
            for ci, (lo, _hi) in enumerate(head_chunks):

                @pl.when(step_cur == lo * tiles_per_kvh)
                def _wu(_ci: int = ci) -> None:
                    k_copies[_ci][uk_w].wait_recv()
                    v_copies[_ci][uk_w].wait_recv()
                    if legacy_tail and _ci == 0 and uk_w == 0:
                        assert kt_copy is not None and vt_copy is not None
                        kt_copy.wait_recv()
                        vt_copy.wait_recv()

        def _wait_remote_all(step_cur: Any) -> None:
            for ci, (lo, _hi) in enumerate(head_chunks):

                @pl.when(step_cur == lo * tiles_per_kvh)
                def _wa(_ci: int = ci) -> None:
                    for ck in k_copies[_ci]:
                        ck.wait_recv()
                    for cv in v_copies[_ci]:
                        cv.wait_recv()
                    if legacy_tail and _ci == 0:
                        assert kt_copy is not None and vt_copy is not None
                        kt_copy.wait_recv()
                        vt_copy.wait_recv()

        def _start_q_dma(h_q: Any, qi: Any, slot: Any) -> Any:
            q_off = pl.multiple_of(qi * bq, bq)
            cp = pltpu.make_async_copy(
                q_hbm.at[h_q, pl.ds(q_off, bq), :],
                q_vmem.at[slot],
                sem_q.at[slot],
            )
            cp.start()
            km_cp = None
            if has_k_mean:
                assert km_hbm is not None and km_vmem is not None and sem_km is not None
                km_cp = pltpu.make_async_copy(
                    km_hbm.at[h_q], km_vmem.at[slot], sem_km.at[slot]
                )
                km_cp.start()
            return cp, km_cp

        def _wait_q_dma(h_q: Any, qi: Any, slot: Any) -> None:
            q_off = pl.multiple_of(qi * bq, bq)
            pltpu.make_async_copy(
                q_hbm.at[h_q, pl.ds(q_off, bq), :],
                q_vmem.at[slot],
                sem_q.at[slot],
            ).wait()
            if has_k_mean:
                assert km_hbm is not None and km_vmem is not None and sem_km is not None
                pltpu.make_async_copy(
                    km_hbm.at[h_q], km_vmem.at[slot], sem_km.at[slot]
                ).wait()

        def _start_kv_dma(src_k: Any, src_v: Any, kvh: Any, uk: Any, j: Any, slot: Any):
            kv_idx = uk * num_kv_heads + kvh
            j_off = pl.multiple_of(j * bkv, bkv)
            s_ds = pl.ds(j_off, bkv)
            ck = pltpu.make_async_copy(
                src_k.at[kv_idx, s_ds, :], k_vmem.at[slot], sem_k.at[slot]
            )
            cv = pltpu.make_async_copy(
                src_v.at[kv_idx, s_ds, :], v_vmem.at[slot], sem_v.at[slot]
            )
            ck.start()
            cv.start()
            return ck, cv

        def _wait_kv_at(
            src_k: Any, src_v: Any, kvh: Any, uk: Any, j: Any, slot: Any
        ) -> None:
            kv_idx = uk * num_kv_heads + kvh
            j_off = pl.multiple_of(j * bkv, bkv)
            s_ds = pl.ds(j_off, bkv)
            pltpu.make_async_copy(
                src_k.at[kv_idx, s_ds, :], k_vmem.at[slot], sem_k.at[slot]
            ).wait()
            pltpu.make_async_copy(
                src_v.at[kv_idx, s_ds, :], v_vmem.at[slot], sem_v.at[slot]
            ).wait()

        def _wait_kv_slot(src_k: Any, src_v: Any, slot: Any) -> None:
            pltpu.make_async_copy(
                src_k.at[0, pl.ds(0, bkv), :], k_vmem.at[slot], sem_k.at[slot]
            ).wait()
            pltpu.make_async_copy(
                src_v.at[0, pl.ds(0, bkv), :], v_vmem.at[slot], sem_v.at[slot]
            ).wait()

        def _start_inline_tail_dma(src_k: Any, src_v: Any, kvh: Any, slot: Any):
            k_list = []
            v_list = []
            off = 0
            for uk, (tl, cl) in enumerate(zip(tail_lens, tail_copy_lens)):
                if tl <= 0:
                    continue
                kv_idx = uk * num_kv_heads + kvh
                src_ds = pl.ds(s_main, cl)
                dst_ds = pl.ds(off, cl)
                ck = pltpu.make_async_copy(
                    src_k.at[kv_idx, src_ds, :],
                    k_vmem.at[slot, dst_ds, :],
                    sem_k.at[slot],
                )
                cv = pltpu.make_async_copy(
                    src_v.at[kv_idx, src_ds, :],
                    v_vmem.at[slot, dst_ds, :],
                    sem_v.at[slot],
                )
                ck.start()
                cv.start()
                k_list.append(ck)
                v_list.append(cv)
                off += cl
            return k_list, v_list

        def _wait_inline_tail_dma(src_k: Any, src_v: Any, kvh: Any, slot: Any) -> None:
            off = 0
            for uk, (tl, cl) in enumerate(zip(tail_lens, tail_copy_lens)):
                if tl <= 0:
                    continue
                kv_idx = uk * num_kv_heads + kvh
                src_ds = pl.ds(s_main, cl)
                dst_ds = pl.ds(off, cl)
                pltpu.make_async_copy(
                    src_k.at[kv_idx, src_ds, :],
                    k_vmem.at[slot, dst_ds, :],
                    sem_k.at[slot],
                ).wait()
                pltpu.make_async_copy(
                    src_v.at[kv_idx, src_ds, :],
                    v_vmem.at[slot, dst_ds, :],
                    sem_v.at[slot],
                ).wait()
                off += cl

        total_kv_blocks = uly_size * full_tiles
        hop0_start = 0
        if use_inline_tail:
            tail0_slot = total_kv_blocks & 1
            hop1_start = tail0_slot ^ 1
            tail1_slot = (hop1_start + total_kv_blocks) & 1
        else:
            tail0_slot = 0
            hop1_start = 0
            tail1_slot = 0

        def _run_hop_split_uk(
            q_buf: Any,
            src_k: Any,
            src_v: Any,
            src_kt: Any,
            src_vt: Any,
            kvh: Any,
            m_fixed: Any,
            is_fixed: Any,
        ) -> None:
            ck0, cv0 = _start_kv_dma(src_k, src_v, kvh, 0, 0, 0)
            leg_kt = leg_vt = None
            if legacy_tail:
                leg_kt = pltpu.make_async_copy(src_kt.at[kvh], kt_vmem, sem_kt.at[0])
                leg_vt = pltpu.make_async_copy(src_vt.at[kvh], vt_vmem, sem_vt.at[0])
                leg_kt.start()
                leg_vt.start()

            for uk in range(uly_size):
                start_slot = (uk * full_tiles) & 1

                def _kv_body(j: Any, _: None, _uk: int = uk, _s: int = start_slot):
                    cur = (_s + j) & 1
                    nxt = cur ^ 1
                    _start_kv_dma(src_k, src_v, kvh, _uk, j + 1, nxt)
                    _wait_kv_slot(src_k, src_v, cur)
                    _compute_kv_block(
                        q_buf,
                        k_vmem.at[cur],
                        v_vmem.at[cur],
                        o_sc,
                        l_sc,
                        m_sc,
                        m_fixed,
                        is_fixed=is_fixed,
                        uniform_fixed=uniform_fixed,
                        bq=bq,
                        bkv=bkv,
                        bkv_fixed=cfg.fixed_bkv_compute,
                        bkv_online=cfg.online_bkv_compute,
                        num_sq=num_sq,
                        eff_sq=eff_sq,
                        score_scale=score_scale,
                        cfg=cfg,
                    )

                if full_tiles > 1:
                    _run_fori(0, full_tiles - 1, _kv_body, None)

                last_j = full_tiles - 1
                last_slot = (start_slot + last_j) & 1
                nxt_slot = last_slot ^ 1
                if uk == 0 and full_tiles == 1:
                    ck0.wait()
                    cv0.wait()
                else:
                    _wait_kv_slot(src_k, src_v, last_slot)

                t_k_list = t_v_list = None
                if uk + 1 < uly_size:
                    _start_kv_dma(src_k, src_v, kvh, uk + 1, 0, nxt_slot)
                elif use_inline_tail:
                    t_k_list, t_v_list = _start_inline_tail_dma(
                        src_k, src_v, kvh, nxt_slot
                    )

                _compute_kv_block(
                    q_buf,
                    k_vmem.at[last_slot],
                    v_vmem.at[last_slot],
                    o_sc,
                    l_sc,
                    m_sc,
                    m_fixed,
                    is_fixed=is_fixed,
                    uniform_fixed=uniform_fixed,
                    bq=bq,
                    bkv=bkv,
                    bkv_fixed=cfg.fixed_bkv_compute,
                    bkv_online=cfg.online_bkv_compute,
                    num_sq=num_sq,
                    eff_sq=eff_sq,
                    score_scale=score_scale,
                    cfg=cfg,
                )

                if uk + 1 == uly_size:
                    if use_inline_tail:
                        assert t_k_list is not None and t_v_list is not None
                        for ck in t_k_list:
                            ck.wait()
                        for cv in t_v_list:
                            cv.wait()
                        _compute_tail_block(
                            q_buf,
                            k_vmem.at[nxt_slot],
                            v_vmem.at[nxt_slot],
                            o_sc,
                            l_sc,
                            m_sc,
                            m_fixed,
                            is_fixed=is_fixed,
                            uniform_fixed=uniform_fixed,
                            tot_tail=tot_tail,
                            bkv_fixed=cfg.fixed_bkv_compute,
                            bkv_online=cfg.online_bkv_compute,
                            num_sq=num_sq,
                            eff_sq=eff_sq,
                            score_scale=score_scale,
                            cfg=cfg,
                        )
                    elif legacy_tail:
                        assert leg_kt is not None and leg_vt is not None
                        leg_kt.wait()
                        leg_vt.wait()
                        _compute_tail_block(
                            q_buf,
                            kt_vmem,
                            vt_vmem,
                            o_sc,
                            l_sc,
                            m_sc,
                            m_fixed,
                            is_fixed=is_fixed,
                            uniform_fixed=uniform_fixed,
                            tot_tail=tot_tail,
                            bkv_fixed=cfg.fixed_bkv_compute,
                            bkv_online=cfg.online_bkv_compute,
                            num_sq=num_sq,
                            eff_sq=eff_sq,
                            score_scale=score_scale,
                            cfg=cfg,
                        )

        def _run_hop_unified(
            q_buf: Any,
            src_k: Any,
            src_v: Any,
            kvh: Any,
            start_slot: int,
            m_fixed: Any,
            is_fixed: Any,
            *,
            step_outer: Any,
            staged_remote: bool,
        ) -> None:
            def _unified_kv(step_kv: Any, _: None) -> None:
                cur = (start_slot + step_kv) & 1
                nxt = cur ^ 1
                uk_c = lax.div(step_kv, full_tiles)
                j_c = lax.rem(step_kv, full_tiles)
                next_kv = step_kv + 1

                @pl.when(next_kv < total_kv_blocks)
                def _pref():
                    if staged_remote and uly_size > 1:
                        for uk_r in range(1, uly_size):

                            @pl.when(next_kv == uk_r * full_tiles)
                            def _wuk(_uk_r: int = uk_r) -> None:
                                _wait_remote_uk(step_outer, _uk_r)

                    uk_n = lax.div(next_kv, full_tiles)
                    j_n = lax.rem(next_kv, full_tiles)
                    _start_kv_dma(src_k, src_v, kvh, uk_n, j_n, nxt)

                if use_inline_tail:

                    @pl.when(next_kv == total_kv_blocks)
                    def _pref_tail():
                        _start_inline_tail_dma(src_k, src_v, kvh, nxt)

                _wait_kv_at(src_k, src_v, kvh, uk_c, j_c, cur)
                _compute_kv_block(
                    q_buf,
                    k_vmem.at[cur],
                    v_vmem.at[cur],
                    o_sc,
                    l_sc,
                    m_sc,
                    m_fixed,
                    is_fixed=is_fixed,
                    uniform_fixed=uniform_fixed,
                    bq=bq,
                    bkv=bkv,
                    bkv_fixed=cfg.fixed_bkv_compute,
                    bkv_online=cfg.online_bkv_compute,
                    num_sq=num_sq,
                    eff_sq=eff_sq,
                    score_scale=score_scale,
                    cfg=cfg,
                )

            _run_fori(0, total_kv_blocks, _unified_kv, None)

        # Prolog: prefetch first Q tile and first Hop-0 K/V block.
        h0, qi0 = _decode_step(0)
        q0_cp, km0_cp = _start_q_dma(h0, qi0, 0)
        if not cfg.split_uk:
            _start_kv_dma(k_hbm, v_hbm, 0, 0, 0, hop0_start)

        def _run_step(step: Any) -> None:
            cur_q = (step & 1) if cfg.db_q_out else 0
            nxt_q = cur_q ^ 1 if cfg.db_q_out else 0
            cur_o = (step & 1) if cfg.db_q_out else 0

            h_q, qi = _decode_step(step)
            kvh = lax.div(step, tiles_per_kvh)

            @pl.when(step == 0)
            def _wait_q0():
                q0_cp.wait()
                if km0_cp is not None:
                    km0_cp.wait()

            @pl.when(step > 0)
            def _wait_qn():
                _wait_q_dma(h_q, qi, cur_q)

            if cfg.db_q_out:

                @pl.when(step + 1 < total_q_tiles)
                def _pref_q_next():
                    hn, qin = _decode_step(step + 1)
                    _start_q_dma(hn, qin, nxt_q)

            mk_idx = h_q * q_tiles + qi if has_per_tile_mk else h_q
            m_scalar = mk_ref[0, mk_idx] - FIXED_M_RECENTER
            is_fixed = True if uniform_fixed else (mk_ref[1, mk_idx] > 0.5)
            if km_vmem is not None:
                k_hi = km_vmem[cur_q, :NUM_SUBLANES, :]
                k_lo = km_vmem[cur_q, NUM_SUBLANES : 2 * NUM_SUBLANES, :]
                q_tile_full = q_vmem[cur_q]
                q_shift = (
                    lax.dot_general(
                        k_hi,
                        q_tile_full,
                        NT_DIM_NUMBERS,
                        preferred_element_type=jnp.float32,
                    )
                    + lax.dot_general(
                        k_lo,
                        q_tile_full,
                        NT_DIM_NUMBERS,
                        preferred_element_type=jnp.float32,
                    )
                )[0:1, :]
                m_fixed: Any = m_scalar + q_shift
            else:
                m_fixed = m_scalar

            if use_2d:
                o_sc[...] = jnp.zeros_like(o_sc)
                l_sc[...] = jnp.zeros_like(l_sc)
                if m_sc is not None:

                    @pl.when(is_fixed)
                    def _init_fix_2d():
                        m_sc[...] = jnp.full_like(m_sc, m_scalar)

                    @pl.when(jnp.logical_not(is_fixed))
                    def _init_onl_2d():
                        m_sc[...] = jnp.full_like(m_sc, DEFAULT_MASK_VALUE)
            else:
                for si in range(num_sq):
                    o_sc[si] = jnp.zeros_like(o_sc[si])
                    l_sc[si] = jnp.zeros_like(l_sc[si])
                    if m_sc is not None:

                        @pl.when(is_fixed)
                        def _init_fix(_si: int = si):
                            m_sc[_si] = jnp.full_like(m_sc[_si], m_scalar)

                        @pl.when(jnp.logical_not(is_fixed))
                        def _init_onl(_si: int = si):
                            m_sc[_si] = jnp.full_like(m_sc[_si], DEFAULT_MASK_VALUE)

            if cfg.split_uk:
                _run_hop_split_uk(
                    q_vmem.at[cur_q],
                    k_hbm,
                    v_hbm,
                    kt_hbm,
                    vt_hbm,
                    kvh,
                    m_fixed,
                    is_fixed,
                )
                _wait_remote_all(step)
                _run_hop_split_uk(
                    q_vmem.at[cur_q],
                    k_rem_hbm,
                    v_rem_hbm,
                    kt_rem_hbm,
                    vt_rem_hbm,
                    kvh,
                    m_fixed,
                    is_fixed,
                )
            else:
                q_tile_ref = q_vmem.at[cur_q]
                leg_kt_l = leg_vt_l = None
                if legacy_tail:
                    assert kt_hbm is not None and vt_hbm is not None
                    leg_kt_l = pltpu.make_async_copy(
                        kt_hbm.at[kvh], kt_vmem, sem_kt.at[0]
                    )
                    leg_vt_l = pltpu.make_async_copy(
                        vt_hbm.at[kvh], vt_vmem, sem_vt.at[0]
                    )
                    leg_kt_l.start()
                    leg_vt_l.start()

                _run_hop_unified(
                    q_tile_ref,
                    k_hbm,
                    v_hbm,
                    kvh,
                    hop0_start,
                    m_fixed,
                    is_fixed,
                    step_outer=step,
                    staged_remote=False,
                )

                _wait_remote_uk(step, 0)
                _start_kv_dma(k_rem_hbm, v_rem_hbm, kvh, 0, 0, hop1_start)

                leg_kt_r = leg_vt_r = None
                if legacy_tail:
                    assert leg_kt_l is not None and leg_vt_l is not None
                    assert kt_rem_hbm is not None and vt_rem_hbm is not None
                    leg_kt_l.wait()
                    leg_vt_l.wait()
                    leg_kt_r = pltpu.make_async_copy(
                        kt_rem_hbm.at[kvh], kt_vmem, sem_kt.at[0]
                    )
                    leg_vt_r = pltpu.make_async_copy(
                        vt_rem_hbm.at[kvh], vt_vmem, sem_vt.at[0]
                    )
                    leg_kt_r.start()
                    leg_vt_r.start()
                    _compute_tail_block(
                        q_tile_ref,
                        kt_vmem,
                        vt_vmem,
                        o_sc,
                        l_sc,
                        m_sc,
                        m_fixed,
                        is_fixed=is_fixed,
                        uniform_fixed=uniform_fixed,
                        tot_tail=tot_tail,
                        bkv_fixed=cfg.fixed_bkv_compute,
                        bkv_online=cfg.online_bkv_compute,
                        num_sq=num_sq,
                        eff_sq=eff_sq,
                        score_scale=score_scale,
                        cfg=cfg,
                    )
                elif use_inline_tail:
                    _wait_inline_tail_dma(k_hbm, v_hbm, kvh, tail0_slot)
                    _compute_tail_block(
                        q_tile_ref,
                        k_vmem.at[tail0_slot],
                        v_vmem.at[tail0_slot],
                        o_sc,
                        l_sc,
                        m_sc,
                        m_fixed,
                        is_fixed=is_fixed,
                        uniform_fixed=uniform_fixed,
                        tot_tail=tot_tail,
                        bkv_fixed=cfg.fixed_bkv_compute,
                        bkv_online=cfg.online_bkv_compute,
                        num_sq=num_sq,
                        eff_sq=eff_sq,
                        score_scale=score_scale,
                        cfg=cfg,
                    )

                _run_hop_unified(
                    q_tile_ref,
                    k_rem_hbm,
                    v_rem_hbm,
                    kvh,
                    hop1_start,
                    m_fixed,
                    is_fixed,
                    step_outer=step,
                    staged_remote=True,
                )

                @pl.when(step + 1 < total_q_tiles)
                def _pref_next_step_kv0():
                    next_kvh = lax.div(step + 1, tiles_per_kvh)
                    _start_kv_dma(k_hbm, v_hbm, next_kvh, 0, 0, hop0_start)

                if legacy_tail:
                    assert leg_kt_r is not None and leg_vt_r is not None
                    leg_kt_r.wait()
                    leg_vt_r.wait()
                    _compute_tail_block(
                        q_tile_ref,
                        kt_vmem,
                        vt_vmem,
                        o_sc,
                        l_sc,
                        m_sc,
                        m_fixed,
                        is_fixed=is_fixed,
                        uniform_fixed=uniform_fixed,
                        tot_tail=tot_tail,
                        bkv_fixed=cfg.fixed_bkv_compute,
                        bkv_online=cfg.online_bkv_compute,
                        num_sq=num_sq,
                        eff_sq=eff_sq,
                        score_scale=score_scale,
                        cfg=cfg,
                    )
                elif use_inline_tail:
                    _wait_inline_tail_dma(k_rem_hbm, v_rem_hbm, kvh, tail1_slot)
                    _compute_tail_block(
                        q_tile_ref,
                        k_vmem.at[tail1_slot],
                        v_vmem.at[tail1_slot],
                        o_sc,
                        l_sc,
                        m_sc,
                        m_fixed,
                        is_fixed=is_fixed,
                        uniform_fixed=uniform_fixed,
                        tot_tail=tot_tail,
                        bkv_fixed=cfg.fixed_bkv_compute,
                        bkv_online=cfg.online_bkv_compute,
                        num_sq=num_sq,
                        eff_sq=eff_sq,
                        score_scale=score_scale,
                        cfg=cfg,
                    )

            if cfg.db_q_out:

                @pl.when(step >= 2)
                def _wait_prev_o():
                    ph_q, pqi = _decode_step(step - 2)
                    pq_off = pl.multiple_of(pqi * bq, bq)
                    pltpu.make_async_copy(
                        out_vmem.at[cur_o],
                        out_hbm.at[ph_q, :, pl.ds(pq_off, bq)],
                        sem_out.at[cur_o],
                    ).wait()

            # Normalize into out_vmem[cur_o].
            lse_eps = _lse_eps()
            if use_2d:
                l_tot = l_sc[...]
                l_safe = jnp.maximum(l_tot, lse_eps)
                inv_l = 1.0 / l_safe
                out_vmem.at[cur_o][...] = jnp.where(
                    l_tot[0:1, :] > 0.0, o_sc[...] * inv_l[0:1, :], 0.0
                ).astype(eff_out_dtype)
            else:
                parts = []
                for si in range(num_sq):
                    l_cur = l_sc[si]
                    l_safe = jnp.maximum(l_cur, lse_eps)
                    inv_l = 1.0 / l_safe
                    norm = jnp.where(
                        l_cur[0:1, :] > 0.0, o_sc[si] * inv_l[0:1, :], 0.0
                    ).astype(eff_out_dtype)
                    parts.append(norm)
                out_vmem.at[cur_o][...] = jnp.concatenate(parts, axis=1)

            q_off_out = pl.multiple_of(qi * bq, bq)
            oc = pltpu.make_async_copy(
                out_vmem.at[cur_o],
                out_hbm.at[h_q, :, pl.ds(q_off_out, bq)],
                sem_out.at[cur_o],
            )
            oc.start()
            if not cfg.db_q_out:
                oc.wait()

        lax.fori_loop(0, total_q_tiles, _make_persistent_step_fn(_run_step), None)

        if cfg.db_q_out:
            for prev in (1, 2):
                if total_q_tiles >= prev:
                    tstep = total_q_tiles - prev
                    th_q, tqi = _decode_step(tstep)
                    tq_off = pl.multiple_of(tqi * bq, bq)
                    slot = tstep & 1
                    pltpu.make_async_copy(
                        out_vmem.at[slot],
                        out_hbm.at[th_q, :, pl.ds(tq_off, bq)],
                        sem_out.at[slot],
                    ).wait()

        # Ensure all outbound remote DMAs completed before returning.
        for c_list in k_copies:
            for ck in c_list:
                ck.wait_send()
        for c_list in v_copies:
            for cv in c_list:
                cv.wait_send()
        if legacy_tail:
            assert kt_copy is not None and vt_copy is not None
            kt_copy.wait_send()
            vt_copy.wait_send()

        if eff_rev_d2d:
            assert out_d2d_copies
            out_d2d_copies[0].start()
            out_d2d_copies[0].wait_recv()
            out_d2d_copies[0].wait_send()

    # Build BlockSpecs, out_shapes, and scratch allocations.
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    in_specs = [
        pl.BlockSpec(memory_space=pltpu.SMEM),
        hbm_spec,
        hbm_spec,
        hbm_spec,
    ]
    call_args: list[Any] = [mk_2d, q3, k3, v3]
    if legacy_tail:
        in_specs.extend([hbm_spec, hbm_spec])
        call_args.extend([k_tail, v_tail])
    if km_hbm_arr is not None:
        in_specs.append(hbm_spec)
        call_args.append(km_hbm_arr)

    out_shapes: list[jax.ShapeDtypeStruct] = [
        jax.ShapeDtypeStruct((total_q_heads, head_dim_v, s_local), eff_out_dtype),
        jax.ShapeDtypeStruct((total_kv_heads, rem_copy_len, head_dim_qk), k3.dtype),
        jax.ShapeDtypeStruct((total_kv_heads, rem_copy_len, head_dim_v), v3.dtype),
    ]
    out_specs = [hbm_spec, hbm_spec, hbm_spec]
    if legacy_tail:
        assert k_tail is not None and v_tail is not None
        out_shapes.extend(
            [
                jax.ShapeDtypeStruct(k_tail.shape, k3.dtype),
                jax.ShapeDtypeStruct(v_tail.shape, v3.dtype),
            ]
        )
        out_specs.extend([hbm_spec, hbm_spec])
    if eff_rev_d2d:
        half_uh = total_q_heads // 2
        out_shapes.append(
            jax.ShapeDtypeStruct((half_uh, head_dim_v, s_local), eff_out_dtype)
        )
        out_specs.append(hbm_spec)

    n_slots = 2 if cfg.db_q_out else 1
    o_sc_shape = (head_dim_v, bq) if use_2d else (num_sq, head_dim_v, eff_sq)
    lm_sc_shape = (NUM_SUBLANES, bq) if use_2d else (num_sq, NUM_SUBLANES, eff_sq)
    scratch_shapes: list[Any] = [
        pltpu.VMEM((n_slots, bq, head_dim_qk), jnp.bfloat16),  # q_vmem
        pltpu.VMEM(o_sc_shape, jnp.float32),  # o_sc
        pltpu.VMEM(lm_sc_shape, jnp.float32),  # l_sc
    ]
    if not uniform_fixed:
        scratch_shapes.append(
            pltpu.VMEM(lm_sc_shape, jnp.float32)  # m_sc
        )
    if has_k_mean:
        scratch_shapes.append(
            pltpu.VMEM(
                (n_slots, 2 * NUM_SUBLANES, head_dim_qk), jnp.bfloat16
            )  # km_vmem
        )
    scratch_shapes.extend(
        [
            pltpu.VMEM((2, bkv, head_dim_qk), jnp.bfloat16),  # k_vmem
            pltpu.VMEM((2, bkv, head_dim_v), jnp.bfloat16),  # v_vmem
        ]
    )
    if legacy_tail:
        scratch_shapes.extend(
            [
                pltpu.VMEM((pad_tail, head_dim_qk), jnp.bfloat16),
                pltpu.VMEM((pad_tail, head_dim_v), jnp.bfloat16),
            ]
        )
    scratch_shapes.extend(
        [
            pltpu.VMEM((n_slots, head_dim_v, bq), eff_out_dtype),  # out_vmem
            pltpu.SemaphoreType.DMA((2,)),  # sem_k
            pltpu.SemaphoreType.DMA((2,)),  # sem_v
            pltpu.SemaphoreType.DMA((n_slots,)),  # sem_q
            pltpu.SemaphoreType.DMA((n_slots,)),  # sem_out
        ]
    )
    if has_k_mean:
        scratch_shapes.append(pltpu.SemaphoreType.DMA((n_slots,)))  # sem_km
    if legacy_tail:
        scratch_shapes.extend(
            [
                pltpu.SemaphoreType.DMA((1,)),  # sem_kt
                pltpu.SemaphoreType.DMA((1,)),  # sem_vt
            ]
        )
    scratch_shapes.extend(
        [
            pltpu.SemaphoreType.REGULAR((2,)),  # bsem
            pltpu.SemaphoreType.DMA((n_chunks, uly_size)),  # send_k_sem
            pltpu.SemaphoreType.DMA((n_chunks, uly_size)),  # recv_k_sem
            pltpu.SemaphoreType.DMA((n_chunks, uly_size)),  # send_v_sem
            pltpu.SemaphoreType.DMA((n_chunks, uly_size)),  # recv_v_sem
        ]
    )
    if legacy_tail:
        scratch_shapes.extend(
            [
                pltpu.SemaphoreType.DMA((1,)),  # send_kt_sem
                pltpu.SemaphoreType.DMA((1,)),  # recv_kt_sem
                pltpu.SemaphoreType.DMA((1,)),  # send_vt_sem
                pltpu.SemaphoreType.DMA((1,)),  # recv_vt_sem
            ]
        )
    if eff_rev_d2d:
        scratch_shapes.extend(
            [
                pltpu.SemaphoreType.DMA((1,)),  # out_send_sem
                pltpu.SemaphoreType.DMA((1,)),  # out_recv_sem
                pltpu.SemaphoreType.REGULAR((2,)),  # uly_bsem
            ]
        )

    compiler_params_kwargs: dict[str, Any] = {
        "flags": {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
        "vmem_limit_bytes": _splash_vmem_limit_bytes(),
        "collective_id": 0 if uniform_fixed else 1,
    }
    if eff_disable_bc and s_local % NUM_SUBLANES == 0:
        compiler_params_kwargs["disable_bounds_checks"] = True
    if eff_skip_barrier:
        compiler_params_kwargs["skip_device_barrier"] = True

    pallas_kwargs: dict[str, Any] = {
        "out_shape": tuple(out_shapes),
        "grid": (),
        "in_specs": tuple(in_specs),
        "out_specs": tuple(out_specs),
        "scratch_shapes": tuple(scratch_shapes),
        "compiler_params": pltpu.CompilerParams(**compiler_params_kwargs),
    }
    if interpret:
        pallas_kwargs["interpret"] = interpret

    outs = pl.pallas_call(_kern, **pallas_kwargs)(*call_args)
    out_ring = outs[0]
    if not eff_rev_d2d:
        return out_ring[None]

    half_uh = total_q_heads // 2
    out_d2d = outs[-1]
    assert uly_axis is not None
    rev_my_uly = lax.axis_index(uly_axis)

    def _reassemble(u_idx: Any) -> jax.Array:
        local_half = lax.cond(
            u_idx == 0,
            lambda _: out_ring[:half_uh],
            lambda _: out_ring[half_uh:],
            None,
        )
        stacked = lax.cond(
            u_idx == 0,
            lambda _: jnp.concatenate([local_half, out_d2d], axis=0),
            lambda _: jnp.concatenate([out_d2d, local_half], axis=0),
            None,
        )
        if eff_rev_d2d_t:
            return (
                stacked.reshape(2, half_uh, head_dim_v, s_local)
                .transpose(0, 1, 3, 2)
                .reshape(total_q_heads, s_local, head_dim_v)
            )
        return stacked

    return _reassemble(rev_my_uly)[None]


def _resolve_hybrid_bkv_compute(
    bkv: int,
    default_bkv_compute: int,
    *,
    env_name: str,
    candidates: tuple[int, ...],
) -> int:
    req = _env_int(env_name, 0)
    if req > 0:
        if bkv % req != 0:
            raise ValueError(f"bkv={bkv} must be divisible by {env_name}={req}")
        return req
    for cand in candidates:
        if bkv % cand == 0:
            return cand
    return default_bkv_compute


def ring_flash_attention_uly_split_v4(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    uly_size: int,
    ring_axis: str = "ring",
    uly_axis: str | None = None,
    scale: float | None = None,
    kv_seq_len: int | None = None,
    qk_prescaled: bool | None = None,
    disable_bounds_checks: bool | None = None,
    skip_device_barrier: bool | None = None,
    zero_q_pad: bool | None = None,
    block_q_override: int | None = None,
    gate: float = FIXED_M_SAFE_BOUND,
    v_max_bound: float = RING_V_MAX_BOUND,
    v_ok: jax.Array | None = None,
    precomputed_stats: jax.Array | None = None,
    precomputed_stats_already_uly_exchanged: bool = False,
    fuse_final_norm: bool | None = None,
    per_tile_mk: jax.Array | None = None,
    k_mean: jax.Array | None = None,
    persistent_branch0: bool | None = None,
    hybrid_fast: bool | None = None,
    virtual_center_k: bool | None = None,
    rev_d2d: bool | None = None,
    interpret: Any = False,
    v4_config: _V4KernelConfig | None = None,
) -> jax.Array:
    """Drop-in Track A3 replacement for ``ring_flash_attention_uly_split_bhsd``."""
    del fuse_final_norm  # v4 always fuses final normalization in VMEM.
    ring_size = lax.axis_size(ring_axis)
    _, _, s_local, head_dim = q.shape
    use_prescale = (
        _env_flag(ATTN_PRESCALE_ENV) if qk_prescaled is None else bool(qk_prescaled)
    )
    if use_prescale:
        score_scale = 1.0
    else:
        scale_factor = 1.0 / math.sqrt(head_dim) if scale is None else scale
        score_scale = scale_factor * LOG2_E

    plan = _uly_split_plan(
        s_local,
        kv_seq_len,
        uly_size,
        head_dim,
        zero_q_pad=zero_q_pad,
        block_q_override=block_q_override,
    )
    if plan is None:
        raise ValueError(
            f"Unsupported shape for attn_v4: s_local={s_local}, kv_seq_len={kv_seq_len}"
        )
    bsizes, full_tiles, tail_lens = plan
    if v4_config is None:
        bsizes, full_tiles, tail_lens = _maybe_override_block_kv(
            bsizes,
            full_tiles,
            tail_lens,
            s_local=s_local,
            kv_seq_len=kv_seq_len,
            uly_size=uly_size,
        )

    eff_virtual_center_k = (
        attn_v4_virtual_center_k_enabled()
        if virtual_center_k is None
        else bool(virtual_center_k)
    )
    k_mean_arg: jax.Array | None = k_mean

    if per_tile_mk is not None:
        mk_arr = per_tile_mk
        all_fixed_global = (
            lax.pmin(
                jnp.all(per_tile_mk[1] > 0.5).astype(jnp.int32), axis_name=ring_axis
            )
            > 0
        )
    elif precomputed_stats is not None:
        kv_orig_len = uly_size * s_local if kv_seq_len is None else kv_seq_len
        if eff_virtual_center_k and k_mean is None:
            mk_unc, af_unc, k_mean_global, qn_max, v_ok_val = (
                ring_fixed_m_operands_from_stats(
                    precomputed_stats,
                    head_dim=head_dim,
                    score_scale=score_scale,
                    ring_axis=ring_axis,
                    uly_axis=uly_axis,
                    kv_seq_len=kv_orig_len,
                    gate=gate,
                    v_max_bound=v_max_bound,
                    precomputed_stats_already_uly_exchanged=(
                        precomputed_stats_already_uly_exchanged
                    ),
                    return_details=True,
                )
            )
            zeros_km = jnp.zeros(
                (uly_size * qn_max.shape[0], head_dim), dtype=jnp.float32
            )

            def _no_center(_: None) -> tuple[jax.Array, jax.Array, jax.Array]:
                return mk_unc, af_unc, zeros_km

            def _with_center(_: None) -> tuple[jax.Array, jax.Array, jax.Array]:
                return _centered_mk_from_key_and_mean(
                    k,
                    k_mean_global,
                    qn_max=qn_max,
                    v_ok=v_ok_val,
                    uly_size=uly_size,
                    ring_axis=ring_axis,
                    kv_seq_len=kv_seq_len,
                    gate=gate,
                    score_scale=score_scale,
                )

            mk_arr, all_fixed_global, k_mean_arg = lax.cond(
                af_unc | jnp.logical_not(jnp.all(v_ok_val)),
                _no_center,
                _with_center,
                None,
            )
        else:
            mk_arr, all_fixed_global = ring_fixed_m_operands_from_stats(
                precomputed_stats,
                head_dim=head_dim,
                score_scale=score_scale,
                ring_axis=ring_axis,
                uly_axis=uly_axis,
                kv_seq_len=kv_orig_len,
                gate=gate,
                v_max_bound=v_max_bound,
                precomputed_stats_already_uly_exchanged=(
                    precomputed_stats_already_uly_exchanged
                ),
            )
    elif eff_virtual_center_k and k_mean is None:
        mk_arr, all_fixed_global, k_mean_arg = ring_fixed_m_operands_uly_split(
            q,
            k,
            v,
            uly_size=uly_size,
            score_scale=score_scale,
            ring_axis=ring_axis,
            gate=gate,
            v_max_bound=v_max_bound,
            v_ok=v_ok,
            kv_seq_len=kv_seq_len,
            virtual_center_k=True,
            return_k_mean=True,
        )
    else:
        mk_arr, all_fixed_global = ring_fixed_m_operands_uly_split(
            q,
            k,
            v,
            uly_size=uly_size,
            score_scale=score_scale,
            ring_axis=ring_axis,
            gate=gate,
            v_max_bound=v_max_bound,
            v_ok=v_ok,
            kv_seq_len=kv_seq_len,
        )

    eff_persistent = _env_flag(ATTN_V4_PERSISTENT_ENV, True)
    eff_branch0_pers = (
        _env_flag(ATTN_V4_PERSISTENT_BRANCH0_ENV, False)
        if persistent_branch0 is None
        else bool(persistent_branch0)
    )
    eff_hybrid_fast = (
        attn_v4_hybrid_fast_enabled() if hybrid_fast is None else bool(hybrid_fast)
    )
    cfg = _resolve_v4_config(bsizes) if v4_config is None else v4_config

    q_bf16 = q.astype(jnp.bfloat16)
    k_bf16 = k.astype(jnp.bfloat16)
    v_bf16 = v.astype(jnp.bfloat16)

    if eff_persistent and ring_size == 2:
        eff_rev_d2d = (
            (attn_v4_rev_d2d_enabled() if rev_d2d is None else bool(rev_d2d))
            and (uly_axis is not None)
            and (uly_size == 2)
        )
        eff_rev_d2d_t = eff_rev_d2d and attn_v4_rev_d2d_t_enabled()

        def _pers_fixed(_: None) -> jax.Array:
            mk_u = jnp.stack([mk_arr[0], jnp.ones_like(mk_arr[0])])
            return persistent_ring_flash_attention_uly_split_v4(
                q_bf16,
                k_bf16,
                v_bf16,
                mk_u,
                bsizes,
                uly_size=uly_size,
                full_tiles=full_tiles,
                tail_lens=tail_lens,
                score_scale=score_scale,
                ring_axis=ring_axis,
                uly_axis=uly_axis,
                rev_d2d=eff_rev_d2d,
                rev_d2d_t=eff_rev_d2d_t,
                fixed_mode=True,
                out_dtype=q.dtype,
                k_mean=k_mean_arg,
                disable_bounds_checks=disable_bounds_checks,
                skip_device_barrier=skip_device_barrier,
                interpret=interpret,
                v4_config=cfg,
            )

        def _maybe_rev_d2d(out_ring: jax.Array) -> jax.Array:
            if not eff_rev_d2d:
                return out_ring
            assert uly_axis is not None
            _, uh, head_dim_v, s_loc = out_ring.shape
            out_u = lax.all_to_all(
                out_ring[0].reshape(uly_size, uh // uly_size, head_dim_v, s_loc),
                uly_axis,
                split_axis=0,
                concat_axis=0,
                tiled=True,
            )
            if eff_rev_d2d_t:
                return out_u.transpose(0, 1, 3, 2).reshape(1, uh, s_loc, head_dim_v)
            return out_u.reshape(1, uh, head_dim_v, s_loc)

        def _pers_hybrid(_: None) -> jax.Array:
            out_ring = persistent_ring_flash_attention_uly_split_v4(
                q_bf16,
                k_bf16,
                v_bf16,
                mk_arr,
                bsizes,
                uly_size=uly_size,
                full_tiles=full_tiles,
                tail_lens=tail_lens,
                score_scale=score_scale,
                ring_axis=ring_axis,
                uly_axis=uly_axis,
                rev_d2d=False,
                fixed_mode="hybrid",
                out_dtype=q.dtype,
                k_mean=k_mean_arg,
                disable_bounds_checks=disable_bounds_checks,
                skip_device_barrier=skip_device_barrier,
                interpret=interpret,
                v4_config=cfg,
            )
            return _maybe_rev_d2d(out_ring)

        def _direct_hybrid_lse_scan(_: None) -> jax.Array:
            from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
                merge_partials,
                partial_to_lse,
                residual_flash_attention_uly_split_bhsd,
            )

            perm = [(i, (i + 1) % ring_size) for i in range(ring_size)]
            k_cur, v_cur = k_bf16, v_bf16
            mk_2d = (
                jnp.stack(
                    [jnp.max(mk_arr[0], axis=-1), jnp.min(mk_arr[1], axis=-1)],
                    axis=0,
                )
                if mk_arr.ndim == 3
                else mk_arr
            )
            if eff_hybrid_fast:
                hyb_bkv = bsizes.block_kv
                hyb_fixed_bkv = _resolve_hybrid_bkv_compute(
                    hyb_bkv,
                    bsizes.block_kv_compute,
                    env_name=ATTN_V4_HYBRID_FIXED_BKV_COMPUTE_ENV,
                    candidates=(768, 1024, 512, 256),
                )
                hyb_online_bkv = _resolve_hybrid_bkv_compute(
                    hyb_bkv,
                    bsizes.block_kv_compute,
                    env_name=ATTN_V4_HYBRID_ONLINE_BKV_COMPUTE_ENV,
                    candidates=(256, 512),
                )
                o_init: jax.Array | None = None
                m_init: jax.Array | None = None
                l_init: jax.Array | None = None
                out_final: jax.Array | None = None
                for hop in range(ring_size):
                    is_last = hop == ring_size - 1
                    if not is_last:
                        k_next = lax.ppermute(k_cur, axis_name=ring_axis, perm=perm)
                        v_next = lax.ppermute(v_cur, axis_name=ring_axis, perm=perm)
                    o_curr, m_curr, l_curr = residual_flash_attention_uly_split_bhsd(
                        q_bf16,
                        k_cur,
                        v_cur,
                        uly_size=uly_size,
                        mk=mk_2d,
                        scale=scale,
                        kv_seq_len=kv_seq_len,
                        uniform_fixed_m=False,
                        qk_prescaled=use_prescale,
                        o_init=o_init,
                        m_init=m_init,
                        l_init=l_init,
                        emit_norm_dtype=q.dtype if is_last else None,
                        raw_l=not is_last,
                        disable_bounds_checks=disable_bounds_checks,
                        skip_device_barrier=skip_device_barrier,
                        zero_q_pad=zero_q_pad,
                        block_q_override=block_q_override,
                        block_kv_override=hyb_bkv,
                        bkv_compute_fixed=hyb_fixed_bkv,
                        bkv_compute_online=hyb_online_bkv,
                        k_mean=k_mean_arg,
                        interpret=bool(interpret),
                    )
                    if is_last:
                        out_final = o_curr
                    else:
                        o_init, m_init, l_init = o_curr, m_curr, l_curr
                        k_cur, v_cur = k_next, v_next
                assert out_final is not None
                return _maybe_rev_d2d(out_final)

            o_acc: jax.Array | None = None
            lse_acc: jax.Array | None = None
            for hop in range(ring_size):
                is_last = hop == ring_size - 1
                if not is_last:
                    k_next = lax.ppermute(k_cur, axis_name=ring_axis, perm=perm)
                    v_next = lax.ppermute(v_cur, axis_name=ring_axis, perm=perm)
                o_curr, m_curr, l_curr = residual_flash_attention_uly_split_bhsd(
                    q_bf16,
                    k_cur,
                    v_cur,
                    uly_size=uly_size,
                    mk=mk_2d,
                    scale=scale,
                    kv_seq_len=kv_seq_len,
                    uniform_fixed_m=False,
                    qk_prescaled=use_prescale,
                    disable_bounds_checks=disable_bounds_checks,
                    skip_device_barrier=skip_device_barrier,
                    zero_q_pad=zero_q_pad,
                    block_q_override=block_q_override,
                    k_mean=k_mean_arg,
                    interpret=bool(interpret),
                )
                o_part, lse_part = partial_to_lse(o_curr, m_curr, l_curr)
                if o_acc is None or lse_acc is None:
                    o_acc, lse_acc = o_part, lse_part
                else:
                    o_acc, lse_acc = merge_partials(o_acc, lse_acc, o_part, lse_part)
                if not is_last:
                    k_cur, v_cur = k_next, v_next
            assert o_acc is not None
            return _maybe_rev_d2d(o_acc.astype(q.dtype))

        branch_0 = _pers_hybrid if eff_branch0_pers else _direct_hybrid_lse_scan
        return lax.cond(all_fixed_global, _pers_fixed, branch_0, None)

    raise NotImplementedError(
        "ring_flash_attention_uly_split_v4 requires ring_size == 2 and persistent=True."
    )
