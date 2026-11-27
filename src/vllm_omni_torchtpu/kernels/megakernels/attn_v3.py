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
"""Track A1+A2: High-utilization & Persistent 2-Hop Ring Splash Megakernel (MK-ATTN).

All optimizations are 100% math-exact (BF16 inputs, FP32 softmax & accumulation):
  - A1 (`pingpong_fixed`, `stacked2_fixed`, `online_single`):
      1. `pingpong_fixed`: 2-stage KV sub-tile ping-pong (`bkv=2048, bkv_sub=1024`)
         overlapping `QK^T(1)` on MXU with `softmax(0)` on EUP/VALU and `P0@V0`
         with `softmax(1)`, while reading/writing `o_sc` once per 2048 block.
      2. `stacked2_fixed`: 2 stacked Q heads sharing K/V DMAs and interleaving
         `QK^T(h1)` with `softmax(h0)` and `P0@V0` with `softmax(h1)`.
      3. `online_single`: pure single-body online softmax kernel (no dead
         `body_fixed` branch in LLO) with configurable `(bq, bkv_compute)` to
         eliminate the +18% VREG spills in `branch_0`.
  - A2 (`persistent_2hop_ring_uly_split`):
      Single `pl.pallas_call` fusing both ring hops with in-kernel
      `pltpu.make_async_remote_copy` for Ring K/V overlapped behind Hop-0 compute,
      eliminating the 393 MiB/blk `(o_init, l_init)` HBM handoff and supporting
      both fixed-m and online paths inside VMEM with zero `partial_to_lse` /
      `merge_partials` HBM passes.
"""

from __future__ import annotations

import functools
import math
import os
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
    ATTN_PRESCALE_ENV,
    DEFAULT_MASK_VALUE,
    FIXED_M_RECENTER,
    FIXED_M_SAFE_BOUND,
    LOG2_E,
    LSE_EPS,
    NT_DIM_NUMBERS,
    NUM_SUBLANES,
    BlockSizes,
    _exp2,
    _resolve_compiler_flags,
    _splash_vmem_limit_bytes,
    _uly_split_plan,
)
from vllm_omni_torchtpu.kernels.diffusion_attention.ring_attention import (
    RING_V_MAX_BOUND,
    ring_fixed_m_operands_from_stats,
    ring_fixed_m_operands_uly_split,
)

ATTN_V3_ENV = "VLLM_OMNI_TPU_ATTN_V3"
ATTN_V3_FIXED_VARIANT_ENV = "VLLM_OMNI_TPU_ATTN_V3_FIXED_VARIANT"
ATTN_V3_ONLINE_BKV_COMPUTE_ENV = "VLLM_OMNI_TPU_ATTN_V3_ONLINE_BKV_COMPUTE"
ATTN_V3_ONLINE_BQ_ENV = "VLLM_OMNI_TPU_ATTN_V3_ONLINE_BQ"
ATTN_V3_PERSISTENT_ENV = "VLLM_OMNI_TPU_ATTN_V3_PERSISTENT"
ATTN_V3_REV_D2D_ENV = "VLLM_OMNI_TPU_ATTN_V3_REV_D2D"

SV_DIM_NUMBERS = (((0,), (0,)), ((), ()))


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def attn_v3_enabled() -> bool:
    return _env_flag(ATTN_V3_ENV, False)


def attn_v3_rev_d2d_enabled() -> bool:
    return _env_flag(ATTN_V3_REV_D2D_ENV, False)


def attn_v3_rev_d2d_t_enabled() -> bool:
    return attn_v3_rev_d2d_enabled() and _env_flag(
        "VLLM_OMNI_TPU_ATTN_V3_REV_D2D_T", False
    )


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


def _update_fixed_single(
    q_src: Any,
    k_chunk: jax.Array,
    v_chunk: jax.Array,
    o_sc: Any,
    l_sc: Any,
    m_fixed: jax.Array,
    *,
    score_scale: float,
    valid_len: int | None = None,
) -> None:
    """Single fixed-m KV-chunk update (standard path)."""
    q_tile = q_src[...]
    if valid_len is not None:
        v_mask = lax.broadcasted_iota(jnp.int32, v_chunk.shape, 0) < valid_len
        v_chunk = jnp.where(v_mask, v_chunk, 0)
    qk = lax.dot_general(
        k_chunk, q_tile, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    qk_scaled = qk if score_scale == 1.0 else qk * score_scale
    logits = qk_scaled - m_fixed
    if valid_len is not None:
        qk_mask = lax.broadcasted_iota(jnp.int32, logits.shape, 0) < valid_len
        logits = jnp.where(qk_mask, logits, DEFAULT_MASK_VALUE)
    s_curr = _exp2(logits)
    s_cast = s_curr.astype(jnp.bfloat16)
    l_sc[...] = l_sc[...] + s_curr.sum(axis=0, keepdims=True).astype(jnp.float32)
    o_sc[:] = o_sc[:] + lax.dot_general(
        v_chunk, s_cast, SV_DIM_NUMBERS, preferred_element_type=jnp.float32
    )


def _update_fixed_pingpong2(
    q_src: Any,
    k0: jax.Array,
    v0: jax.Array,
    k1: jax.Array,
    v1: jax.Array,
    o_sc: Any,
    l_sc: Any,
    m_fixed: jax.Array,
    *,
    score_scale: float,
) -> None:
    """2-stage KV sub-tile ping-pong overlapping QK^T(1) with softmax(0) and P0@V0 with softmax(1)."""
    q_tile = q_src[...]
    s0 = lax.dot_general(
        k0, q_tile, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    # Schedule QK^T(1) on MXU concurrently with softmax(0) on EUP/VALU.
    s1 = lax.dot_general(
        k1, q_tile, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    logits0 = (s0 if score_scale == 1.0 else s0 * score_scale) - m_fixed
    p0 = _exp2(logits0)
    l0 = p0.sum(axis=0, keepdims=True).astype(jnp.float32)
    p0_bf16 = p0.astype(jnp.bfloat16)

    # Schedule P0@V0 on MXU concurrently with softmax(1) on EUP/VALU.
    o0 = lax.dot_general(
        v0, p0_bf16, SV_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    logits1 = (s1 if score_scale == 1.0 else s1 * score_scale) - m_fixed
    p1 = _exp2(logits1)
    l1 = p1.sum(axis=0, keepdims=True).astype(jnp.float32)
    p1_bf16 = p1.astype(jnp.bfloat16)

    o1 = lax.dot_general(
        v1, p1_bf16, SV_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    l_sc[...] = l_sc[...] + l0 + l1
    o_sc[:] = o_sc[:] + o0 + o1


ATTN_V3_PINGPONG_SUB_ENV = "VLLM_OMNI_TPU_ATTN_V3_PINGPONG_SUB"


def _pingpong_sub(bkv: int) -> int:
    sub = int(os.environ.get(ATTN_V3_PINGPONG_SUB_ENV, "512"))
    if sub < 256 or bkv % (2 * sub) != 0:
        raise ValueError(f"pingpong sub={sub} must be >=256 and 2*sub must divide bkv={bkv}")
    return sub


def _run_pingpong_block(q_src, k_ref, v_ref, o_sc, l_sc, m_fixed, *, bkv, score_scale):
    sub = _pingpong_sub(bkv)
    for pair in range(bkv // (2 * sub)):
        a = pair * 2 * sub
        _update_fixed_pingpong2(
            q_src,
            k_ref[pl.ds(a, sub), :],
            v_ref[pl.ds(a, sub), :],
            k_ref[pl.ds(a + sub, sub), :],
            v_ref[pl.ds(a + sub, sub), :],
            o_sc,
            l_sc,
            m_fixed,
            score_scale=score_scale,
        )


def _update_online_single(
    q_src: Any,
    k_chunk: jax.Array,
    v_chunk: jax.Array,
    m_sc: Any,
    l_sc: Any,
    o_sc: Any,
    *,
    score_scale: float,
    valid_len: int | None = None,
) -> None:
    """Single-body online softmax KV-chunk update (no fixed-m dead code)."""
    q_tile = q_src[...]
    if valid_len is not None:
        v_mask = lax.broadcasted_iota(jnp.int32, v_chunk.shape, 0) < valid_len
        v_chunk = jnp.where(v_mask, v_chunk, 0)
    qk = lax.dot_general(
        k_chunk, q_tile, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    qk_scaled = qk if score_scale == 1.0 else qk * score_scale
    if valid_len is not None:
        qk_mask = lax.broadcasted_iota(jnp.int32, qk_scaled.shape, 0) < valid_len
        qk_scaled = jnp.where(qk_mask, qk_scaled, DEFAULT_MASK_VALUE)
    m_prev, l_prev = m_sc[...], l_sc[...]
    m_next = jnp.maximum(m_prev, qk_scaled.max(axis=0)[None, :])
    s_curr = _exp2(qk_scaled - m_next[0:1])
    s_cast = s_curr.astype(jnp.bfloat16)
    l_curr = s_curr.sum(axis=0, keepdims=True)
    alpha = jnp.exp2(m_prev - m_next)
    o_curr = lax.dot_general(
        v_chunk, s_cast, SV_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    o_sc[:] = alpha[0:1, ...] * o_sc[:] + o_curr
    m_sc[...], l_sc[...] = m_next, l_curr + alpha * l_prev


def _run_tail_fixed(
    kt_ref: Any,
    vt_ref: Any,
    q_src: Any,
    o_sc: Any,
    l_sc: Any,
    m_fixed: jax.Array,
    *,
    tot_tail: int,
    pad_tail: int,
    bkv_compute: int,
    score_scale: float,
) -> None:
    """Executes tail KV rows (< bkv) for fixed-m."""
    full_t = tot_tail // bkv_compute
    rem_t = tot_tail % bkv_compute
    for t_idx in range(full_t):
        sk = pl.ds(t_idx * bkv_compute, bkv_compute)
        _update_fixed_single(
            q_src,
            kt_ref[sk, :],
            vt_ref[sk, :],
            o_sc,
            l_sc,
            m_fixed,
            score_scale=score_scale,
        )
    if rem_t > 0:
        start = full_t * bkv_compute
        if rem_t % NUM_SUBLANES == 0:
            sk = pl.ds(start, rem_t)
            _update_fixed_single(
                q_src,
                kt_ref[sk, :],
                vt_ref[sk, :],
                o_sc,
                l_sc,
                m_fixed,
                score_scale=score_scale,
            )
        else:
            aligned_rem = pad_tail - start
            sk = pl.ds(start, aligned_rem)
            _update_fixed_single(
                q_src,
                kt_ref[sk, :],
                vt_ref[sk, :],
                o_sc,
                l_sc,
                m_fixed,
                score_scale=score_scale,
                valid_len=rem_t,
            )


def _run_tail_online(
    kt_ref: Any,
    vt_ref: Any,
    q_src: Any,
    m_sc: Any,
    l_sc: Any,
    o_sc: Any,
    *,
    tot_tail: int,
    pad_tail: int,
    bkv_compute: int,
    score_scale: float,
) -> None:
    """Executes tail KV rows (< bkv) for pure online softmax."""
    full_t = tot_tail // bkv_compute
    rem_t = tot_tail % bkv_compute
    for t_idx in range(full_t):
        sk = pl.ds(t_idx * bkv_compute, bkv_compute)
        _update_online_single(
            q_src,
            kt_ref[sk, :],
            vt_ref[sk, :],
            m_sc,
            l_sc,
            o_sc,
            score_scale=score_scale,
        )
    if rem_t > 0:
        start = full_t * bkv_compute
        if rem_t % NUM_SUBLANES == 0:
            sk = pl.ds(start, rem_t)
            _update_online_single(
                q_src,
                kt_ref[sk, :],
                vt_ref[sk, :],
                m_sc,
                l_sc,
                o_sc,
                score_scale=score_scale,
            )
        else:
            aligned_rem = pad_tail - start
            sk = pl.ds(start, aligned_rem)
            _update_online_single(
                q_src,
                kt_ref[sk, :],
                vt_ref[sk, :],
                m_sc,
                l_sc,
                o_sc,
                score_scale=score_scale,
                valid_len=rem_t,
            )


# ==============================================================================
# Track A1: Single-hop variants (pingpong_fixed, stacked2_fixed, online_single)
# ==============================================================================


def splash_uly_split_v3_single_hop_3d(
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
    mode: str = "pingpong_fixed",  # "pingpong_fixed" | "stacked2_fixed" | "online_single" | "fixed_single"
    o_init: jax.Array | None = None,
    l_init: jax.Array | None = None,
    emit_norm_dtype: Any | None = None,
    disable_bounds_checks: bool | None = None,
    skip_device_barrier: bool | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Track A1 single-hop splash kernel over ``(U * H_u, S_local, D)``."""
    if (o_init is None) != (l_init is None):
        raise ValueError("o_init and l_init must either both be set or both be None")
    has_init = o_init is not None and l_init is not None
    emit_norm = emit_norm_dtype is not None
    is_online = mode == "online_single"
    if (has_init or emit_norm) and is_online:
        raise ValueError("o_init and emit_norm_dtype require a fixed-m mode")

    total_q_heads, s_local, head_dim_qk = q.shape
    total_kv_heads, _, head_dim_v = v.shape
    num_q_heads = total_q_heads // uly_size
    num_kv_heads = total_kv_heads // uly_size
    q_heads_per_kv_head = num_q_heads // num_kv_heads
    bq, bkv, bkv_compute = bsizes.block_q, bsizes.block_kv, bsizes.block_kv_compute
    if s_local % bq != 0:
        raise ValueError(f"s_local={s_local} must be divisible by bq={bq}")
    q_tiles = s_local // bq
    s_main = full_tiles * bkv

    _, eff_disable_bc, eff_skip_barrier, _ = _resolve_compiler_flags(
        uniform_fixed_m=not is_online,
        disable_bounds_checks=disable_bounds_checks,
        skip_device_barrier=skip_device_barrier,
        cost_estimate=False,
    )

    k_tail, v_tail, tot_tail, pad_tail = _pad_and_concat_tails(
        k,
        v,
        num_kv_heads=num_kv_heads,
        s_main=s_main,
        tail_lens=tail_lens,
    )
    has_tail = tot_tail > 0

    if mode == "stacked2_fixed":
        if num_q_heads % 2 != 0 or q_heads_per_kv_head != 1:
            raise ValueError(
                "stacked2_fixed requires even num_q_heads and MHA (q_heads_per_kv_head == 1)"
            )
        if bkv % 2 != 0:
            raise ValueError(f"stacked2_fixed requires even bkv, got {bkv}")
        return _splash_uly_split_stacked2_3d(
            q,
            k,
            v,
            mk,
            k_tail,
            v_tail,
            bq=bq,
            bkv=bkv,
            bkv_sub=bkv_compute,
            uly_size=uly_size,
            full_tiles=full_tiles,
            tot_tail=tot_tail,
            pad_tail=pad_tail,
            score_scale=score_scale,
            o_init=o_init,
            l_init=l_init,
            emit_norm_dtype=emit_norm_dtype,
            disable_bounds_checks=eff_disable_bc,
            skip_device_barrier=eff_skip_barrier,
            interpret=interpret,
        )

    if mode == "pingpong_fixed":
        _pingpong_sub(bkv)

    def _kern(mk_ref, q_ref, k_ref, v_ref, *refs):
        idx = 0
        if has_tail:
            kt_ref, vt_ref = refs[idx], refs[idx + 1]
            idx += 2
        else:
            kt_ref = vt_ref = None
        if has_init:
            oi_ref, li_ref = refs[idx], refs[idx + 1]
            idx += 2
        else:
            oi_ref = li_ref = None

        if is_online:
            m_sc, l_sc, o_sc, o_out, m_out, l_out = refs[idx : idx + 6]
        elif emit_norm:
            m_sc = m_out = l_out = None
            l_sc, o_sc, o_out = refs[idx : idx + 3]
        else:
            m_sc = m_out = None
            l_sc, o_sc, o_out, l_out = refs[idx : idx + 4]

        h = pl.program_id(0)
        uk = pl.program_id(3)
        j = pl.program_id(4)
        m_fixed = mk_ref[0, h] - FIXED_M_RECENTER

        @pl.when((uk == 0) & (j == 0))
        def init():
            o_sc[...] = jnp.zeros_like(o_sc)
            l_sc[...] = jnp.zeros_like(l_sc)
            if m_sc is not None:
                m_sc[...] = jnp.full_like(m_sc, DEFAULT_MASK_VALUE)

        q_tile = q_ref
        if mode == "pingpong_fixed":
            _run_pingpong_block(
                q_tile,
                k_ref,
                v_ref,
                o_sc,
                l_sc,
                m_fixed,
                bkv=bkv,
                score_scale=score_scale,
            )
        elif mode == "fixed_single":
            for k_idx in range(bkv // bkv_compute):
                sk = pl.ds(k_idx * bkv_compute, bkv_compute)
                _update_fixed_single(
                    q_tile,
                    k_ref[sk, :],
                    v_ref[sk, :],
                    o_sc,
                    l_sc,
                    m_fixed,
                    score_scale=score_scale,
                )
        elif mode == "online_single":
            for k_idx in range(bkv // bkv_compute):
                sk = pl.ds(k_idx * bkv_compute, bkv_compute)
                _update_online_single(
                    q_tile,
                    k_ref[sk, :],
                    v_ref[sk, :],
                    m_sc,
                    l_sc,
                    o_sc,
                    score_scale=score_scale,
                )
        else:
            raise ValueError(f"Unknown mode: {mode}")

        @pl.when((uk == uly_size - 1) & (j == full_tiles - 1))
        def end():
            if has_tail:
                assert kt_ref is not None and vt_ref is not None
                if is_online:
                    _run_tail_online(
                        kt_ref,
                        vt_ref,
                        q_tile,
                        m_sc,
                        l_sc,
                        o_sc,
                        tot_tail=tot_tail,
                        pad_tail=pad_tail,
                        bkv_compute=bkv_compute,
                        score_scale=score_scale,
                    )
                else:
                    _run_tail_fixed(
                        kt_ref,
                        vt_ref,
                        q_tile,
                        o_sc,
                        l_sc,
                        m_fixed,
                        tot_tail=tot_tail,
                        pad_tail=pad_tail,
                        bkv_compute=bkv_compute,
                        score_scale=score_scale,
                    )

            if emit_norm:
                if has_init:
                    assert oi_ref is not None and li_ref is not None
                    o_tot = o_sc[...] + oi_ref[...]
                    l_tot = l_sc[...] + li_ref[...]
                else:
                    o_tot = o_sc[...]
                    l_tot = l_sc[...]
                l_safe = jnp.maximum(l_tot, LSE_EPS)
                inv_l = 1.0 / l_safe
                o_norm = jnp.where(l_tot[0:1, :] > 0.0, o_tot * inv_l[0:1, :], 0.0)
                o_out[...] = o_norm.astype(emit_norm_dtype)
            else:
                if has_init:
                    assert oi_ref is not None and li_ref is not None
                    o_out[...] = o_sc[...] + oi_ref[...]
                    assert l_out is not None
                    l_out[...] = l_sc[...] + li_ref[...]
                else:
                    o_out[...] = o_sc[...]
                    if m_out is not None and m_sc is not None:
                        m_out[...] = m_sc[...]
                    assert l_out is not None
                    l_out[...] = l_sc[...]

    in_specs = [
        pl.BlockSpec(
            (None, bq, head_dim_qk),
            lambda h, uq, i, uk, j, *_: (uq * num_q_heads + h, i, 0),
        ),
        pl.BlockSpec(
            (None, bkv, head_dim_qk),
            lambda h, uq, i, uk, j, *_: (
                uk * num_kv_heads + (h // q_heads_per_kv_head),
                j,
                0,
            ),
        ),
        pl.BlockSpec(
            (None, bkv, head_dim_v),
            lambda h, uq, i, uk, j, *_: (
                uk * num_kv_heads + (h // q_heads_per_kv_head),
                j,
                0,
            ),
        ),
    ]
    call_args: list[Any] = [mk, q, k, v]
    if has_tail:
        in_specs.extend(
            [
                pl.BlockSpec(
                    (None, pad_tail, head_dim_qk),
                    lambda h, uq, i, uk, j, *_: (h // q_heads_per_kv_head, 0, 0),
                ),
                pl.BlockSpec(
                    (None, pad_tail, head_dim_v),
                    lambda h, uq, i, uk, j, *_: (h // q_heads_per_kv_head, 0, 0),
                ),
            ]
        )
        call_args.extend([k_tail, v_tail])

    def out_map(h, uq, i, uk, j, *_):
        return (uq * num_q_heads + h, 0, i)

    if has_init:
        in_specs.extend(
            [
                pl.BlockSpec((None, head_dim_v, bq), out_map),
                pl.BlockSpec((None, NUM_SUBLANES, bq), out_map),
            ]
        )
        call_args.extend([o_init, l_init])

    if emit_norm:
        out_shapes = [
            jax.ShapeDtypeStruct((NUM_SUBLANES, bq), jnp.float32),
            jax.ShapeDtypeStruct((head_dim_v, bq), jnp.float32),
            jax.ShapeDtypeStruct((total_q_heads, head_dim_v, s_local), emit_norm_dtype),
        ]
        out_specs = [
            pl.BlockSpec((NUM_SUBLANES, bq), lambda *_: (0, 0)),
            pl.BlockSpec((head_dim_v, bq), lambda *_: (0, 0)),
            pl.BlockSpec((None, head_dim_v, bq), out_map),
        ]
    elif not is_online:
        out_shapes = [
            jax.ShapeDtypeStruct((NUM_SUBLANES, bq), jnp.float32),
            jax.ShapeDtypeStruct((head_dim_v, bq), jnp.float32),
            jax.ShapeDtypeStruct((total_q_heads, head_dim_v, s_local), jnp.float32),
            jax.ShapeDtypeStruct((total_q_heads, NUM_SUBLANES, s_local), jnp.float32),
        ]
        out_specs = [
            pl.BlockSpec((NUM_SUBLANES, bq), lambda *_: (0, 0)),
            pl.BlockSpec((head_dim_v, bq), lambda *_: (0, 0)),
            pl.BlockSpec((None, head_dim_v, bq), out_map),
            pl.BlockSpec((None, NUM_SUBLANES, bq), out_map),
        ]
    else:
        out_shapes = [
            jax.ShapeDtypeStruct((NUM_SUBLANES, bq), jnp.float32),
            jax.ShapeDtypeStruct((NUM_SUBLANES, bq), jnp.float32),
            jax.ShapeDtypeStruct((head_dim_v, bq), jnp.float32),
            jax.ShapeDtypeStruct((total_q_heads, head_dim_v, s_local), jnp.float32),
            jax.ShapeDtypeStruct((total_q_heads, NUM_SUBLANES, s_local), jnp.float32),
            jax.ShapeDtypeStruct((total_q_heads, NUM_SUBLANES, s_local), jnp.float32),
        ]
        out_specs = [
            pl.BlockSpec((NUM_SUBLANES, bq), lambda *_: (0, 0)),
            pl.BlockSpec((NUM_SUBLANES, bq), lambda *_: (0, 0)),
            pl.BlockSpec((head_dim_v, bq), lambda *_: (0, 0)),
            pl.BlockSpec((None, head_dim_v, bq), out_map),
            pl.BlockSpec((None, NUM_SUBLANES, bq), out_map),
            pl.BlockSpec((None, NUM_SUBLANES, bq), out_map),
        ]

    compiler_kwargs: dict[str, Any] = {
        "dimension_semantics": (
            "parallel",
            "arbitrary",
            "arbitrary",
            "arbitrary",
            "arbitrary",
        ),
        "flags": {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
        "vmem_limit_bytes": _splash_vmem_limit_bytes(),
    }
    if eff_disable_bc and s_local % NUM_SUBLANES == 0:
        compiler_kwargs["disable_bounds_checks"] = True
    if eff_skip_barrier:
        compiler_kwargs["skip_device_barrier"] = True

    pallas_kwargs: dict[str, Any] = {
        "grid_spec": pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=in_specs,
            out_specs=out_specs,
            grid=(num_q_heads, uly_size, q_tiles, uly_size, full_tiles),
        ),
        "compiler_params": pltpu.CompilerParams(**compiler_kwargs),
        "out_shape": out_shapes,
    }
    if interpret:
        pallas_kwargs["interpret"] = True

    all_out = pl.pallas_call(_kern, **pallas_kwargs)(*call_args)
    if emit_norm:
        o_raw = all_out[2]
        return o_raw, o_raw, o_raw
    if not is_online:
        o_raw, l_raw = all_out[2], all_out[3]
        return o_raw, l_raw, l_raw
    return all_out[3], all_out[4], all_out[5]


def _splash_uly_split_stacked2_3d(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mk: jax.Array,
    k_tail: jax.Array | None,
    v_tail: jax.Array | None,
    *,
    bq: int,
    bkv: int,
    bkv_sub: int,
    uly_size: int,
    full_tiles: int,
    tot_tail: int,
    pad_tail: int,
    score_scale: float,
    o_init: jax.Array | None,
    l_init: jax.Array | None,
    emit_norm_dtype: Any | None,
    disable_bounds_checks: bool,
    skip_device_barrier: bool,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """2-head stacked fixed-m splash kernel: pairs heads (2*hg, 2*hg+1) with bkv_sub=1024."""
    total_q_heads, s_local, head_dim_qk = q.shape
    head_dim_v = v.shape[-1]
    num_q_heads = total_q_heads // uly_size
    half_h = num_q_heads // 2
    q_tiles = s_local // bq
    has_init = o_init is not None and l_init is not None
    emit_norm = emit_norm_dtype is not None
    has_tail = tot_tail > 0

    # Reshape (U * 2 * half_h, ...) -> (U, half_h, 2, ...) so BlockSpec can load
    # both heads of the pair cleanly as (2, ...) on axis 2.
    q4 = q.reshape(uly_size, half_h, 2, s_local, head_dim_qk)
    k4 = k.reshape(uly_size, half_h, 2, k.shape[1], head_dim_qk)
    v4 = v.reshape(uly_size, half_h, 2, v.shape[1], head_dim_v)

    def _kern(mk_ref, q_ref, k_ref, v_ref, *refs):
        idx = 0
        if has_tail:
            kt_ref, vt_ref = refs[idx], refs[idx + 1]
            idx += 2
        else:
            kt_ref = vt_ref = None
        if has_init:
            oi_ref, li_ref = refs[idx], refs[idx + 1]
            idx += 2
        else:
            oi_ref = li_ref = None
        if emit_norm:
            l_sc, o_sc, o_out = refs[idx : idx + 3]
            l_out = None
        else:
            l_sc, o_sc, o_out, l_out = refs[idx : idx + 4]

        hg = pl.program_id(0)
        uk = pl.program_id(3)
        j = pl.program_id(4)
        m0 = mk_ref[0, 2 * hg] - FIXED_M_RECENTER
        m1 = mk_ref[0, 2 * hg + 1] - FIXED_M_RECENTER

        @pl.when((uk == 0) & (j == 0))
        def init():
            o_sc[...] = jnp.zeros_like(o_sc)
            l_sc[...] = jnp.zeros_like(l_sc)

        q0 = q_ref.at[0]
        q1 = q_ref.at[1]
        for sub_idx in range(bkv // bkv_sub):
            sk = pl.ds(sub_idx * bkv_sub, bkv_sub)
            k0 = k_ref[0, sk, :]
            k1 = k_ref[1, sk, :]
            v0 = v_ref[0, sk, :]
            v1 = v_ref[1, sk, :]

            s0 = lax.dot_general(
                k0, q0[...], NT_DIM_NUMBERS, preferred_element_type=jnp.float32
            )
            s1 = lax.dot_general(
                k1, q1[...], NT_DIM_NUMBERS, preferred_element_type=jnp.float32
            )
            logits0 = (s0 if score_scale == 1.0 else s0 * score_scale) - m0
            p0 = _exp2(logits0)
            l0_curr = p0.sum(axis=0, keepdims=True).astype(jnp.float32)
            p0_bf16 = p0.astype(jnp.bfloat16)

            o0_curr = lax.dot_general(
                v0, p0_bf16, SV_DIM_NUMBERS, preferred_element_type=jnp.float32
            )
            logits1 = (s1 if score_scale == 1.0 else s1 * score_scale) - m1
            p1 = _exp2(logits1)
            l1_curr = p1.sum(axis=0, keepdims=True).astype(jnp.float32)
            p1_bf16 = p1.astype(jnp.bfloat16)

            o1_curr = lax.dot_general(
                v1, p1_bf16, SV_DIM_NUMBERS, preferred_element_type=jnp.float32
            )
            l_sc[0] = l_sc[0] + l0_curr
            l_sc[1] = l_sc[1] + l1_curr
            o_sc[0] = o_sc[0] + o0_curr
            o_sc[1] = o_sc[1] + o1_curr

        @pl.when((uk == uly_size - 1) & (j == full_tiles - 1))
        def end():
            if has_tail:
                assert kt_ref is not None and vt_ref is not None
                full_t = tot_tail // bkv_sub
                rem_t = tot_tail % bkv_sub
                for t_idx in range(full_t):
                    sk = pl.ds(t_idx * bkv_sub, bkv_sub)
                    _update_fixed_single(
                        q0,
                        kt_ref[0, sk, :],
                        vt_ref[0, sk, :],
                        o_sc.at[0],
                        l_sc.at[0],
                        m0,
                        score_scale=score_scale,
                    )
                    _update_fixed_single(
                        q1,
                        kt_ref[1, sk, :],
                        vt_ref[1, sk, :],
                        o_sc.at[1],
                        l_sc.at[1],
                        m1,
                        score_scale=score_scale,
                    )
                if rem_t > 0:
                    start = full_t * bkv_sub
                    if rem_t % NUM_SUBLANES == 0:
                        sk = pl.ds(start, rem_t)
                        vlen = None
                    else:
                        sk = pl.ds(start, pad_tail - start)
                        vlen = rem_t
                    _update_fixed_single(
                        q0,
                        kt_ref[0, sk, :],
                        vt_ref[0, sk, :],
                        o_sc.at[0],
                        l_sc.at[0],
                        m0,
                        score_scale=score_scale,
                        valid_len=vlen,
                    )
                    _update_fixed_single(
                        q1,
                        kt_ref[1, sk, :],
                        vt_ref[1, sk, :],
                        o_sc.at[1],
                        l_sc.at[1],
                        m1,
                        score_scale=score_scale,
                        valid_len=vlen,
                    )

            if emit_norm:
                for hi in range(2):
                    if has_init:
                        assert oi_ref is not None and li_ref is not None
                        o_tot = o_sc[hi] + oi_ref[hi]
                        l_tot = l_sc[hi] + li_ref[hi]
                    else:
                        o_tot = o_sc[hi]
                        l_tot = l_sc[hi]
                    l_safe = jnp.maximum(l_tot, LSE_EPS)
                    inv_l = 1.0 / l_safe
                    o_norm = jnp.where(
                        l_tot[0:1, :] > 0.0, o_tot * inv_l[0:1, :], 0.0
                    )
                    o_out[hi] = o_norm.astype(emit_norm_dtype)
            else:
                if has_init:
                    assert oi_ref is not None and li_ref is not None and l_out is not None
                    o_out[...] = o_sc[...] + oi_ref[...]
                    l_out[...] = l_sc[...] + li_ref[...]
                else:
                    assert l_out is not None
                    o_out[...] = o_sc[...]
                    l_out[...] = l_sc[...]

    in_specs = [
        pl.BlockSpec(
            (None, None, 2, bq, head_dim_qk),
            lambda hg, uq, i, uk, j, *_: (uq, hg, 0, i, 0),
        ),
        pl.BlockSpec(
            (None, None, 2, bkv, head_dim_qk),
            lambda hg, uq, i, uk, j, *_: (uk, hg, 0, j, 0),
        ),
        pl.BlockSpec(
            (None, None, 2, bkv, head_dim_v),
            lambda hg, uq, i, uk, j, *_: (uk, hg, 0, j, 0),
        ),
    ]
    call_args: list[Any] = [mk, q4, k4, v4]
    if has_tail:
        assert k_tail is not None and v_tail is not None
        kt3 = k_tail.reshape(half_h, 2, pad_tail, head_dim_qk)
        vt3 = v_tail.reshape(half_h, 2, pad_tail, head_dim_v)
        in_specs.extend(
            [
                pl.BlockSpec(
                    (None, 2, pad_tail, head_dim_qk),
                    lambda hg, uq, i, uk, j, *_: (hg, 0, 0, 0),
                ),
                pl.BlockSpec(
                    (None, 2, pad_tail, head_dim_v),
                    lambda hg, uq, i, uk, j, *_: (hg, 0, 0, 0),
                ),
            ]
        )
        call_args.extend([kt3, vt3])

    def out_map(hg, uq, i, uk, j, *_):
        return (uq, hg, 0, 0, i)

    if has_init:
        assert o_init is not None and l_init is not None
        oi5 = o_init.reshape(uly_size, half_h, 2, head_dim_v, s_local)
        li5 = l_init.reshape(uly_size, half_h, 2, NUM_SUBLANES, s_local)
        in_specs.extend(
            [
                pl.BlockSpec((None, None, 2, head_dim_v, bq), out_map),
                pl.BlockSpec((None, None, 2, NUM_SUBLANES, bq), out_map),
            ]
        )
        call_args.extend([oi5, li5])

    if emit_norm:
        out_shapes = [
            jax.ShapeDtypeStruct((2, NUM_SUBLANES, bq), jnp.float32),
            jax.ShapeDtypeStruct((2, head_dim_v, bq), jnp.float32),
            jax.ShapeDtypeStruct(
                (uly_size, half_h, 2, head_dim_v, s_local), emit_norm_dtype
            ),
        ]
        out_specs = [
            pl.BlockSpec((2, NUM_SUBLANES, bq), lambda *_: (0, 0, 0)),
            pl.BlockSpec((2, head_dim_v, bq), lambda *_: (0, 0, 0)),
            pl.BlockSpec((None, None, 2, head_dim_v, bq), out_map),
        ]
    else:
        out_shapes = [
            jax.ShapeDtypeStruct((2, NUM_SUBLANES, bq), jnp.float32),
            jax.ShapeDtypeStruct((2, head_dim_v, bq), jnp.float32),
            jax.ShapeDtypeStruct(
                (uly_size, half_h, 2, head_dim_v, s_local), jnp.float32
            ),
            jax.ShapeDtypeStruct(
                (uly_size, half_h, 2, NUM_SUBLANES, s_local), jnp.float32
            ),
        ]
        out_specs = [
            pl.BlockSpec((2, NUM_SUBLANES, bq), lambda *_: (0, 0, 0)),
            pl.BlockSpec((2, head_dim_v, bq), lambda *_: (0, 0, 0)),
            pl.BlockSpec((None, None, 2, head_dim_v, bq), out_map),
            pl.BlockSpec((None, None, 2, NUM_SUBLANES, bq), out_map),
        ]

    compiler_kwargs: dict[str, Any] = {
        "dimension_semantics": (
            "parallel",
            "arbitrary",
            "arbitrary",
            "arbitrary",
            "arbitrary",
        ),
        "flags": {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
        "vmem_limit_bytes": _splash_vmem_limit_bytes(),
    }
    if disable_bounds_checks and s_local % NUM_SUBLANES == 0:
        compiler_kwargs["disable_bounds_checks"] = True
    if skip_device_barrier:
        compiler_kwargs["skip_device_barrier"] = True

    pallas_kwargs: dict[str, Any] = {
        "grid_spec": pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=in_specs,
            out_specs=out_specs,
            grid=(half_h, uly_size, q_tiles, uly_size, full_tiles),
        ),
        "compiler_params": pltpu.CompilerParams(**compiler_kwargs),
        "out_shape": out_shapes,
    }
    if interpret:
        pallas_kwargs["interpret"] = True

    all_out = pl.pallas_call(_kern, **pallas_kwargs)(*call_args)
    if emit_norm:
        o_raw = all_out[2].reshape(total_q_heads, head_dim_v, s_local)
        return o_raw, o_raw, o_raw
    o_raw = all_out[2].reshape(total_q_heads, head_dim_v, s_local)
    l_raw = all_out[3].reshape(total_q_heads, NUM_SUBLANES, s_local)
    return o_raw, l_raw, l_raw


# ==============================================================================
# Track A2: Persistent 2-Hop Ring Splash Megakernel w/ in-kernel remote DMA
# ==============================================================================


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


def _make_persistent_step_fn(run_one_q_tile_fn: Any) -> Any:
    """Module-level factory so lax.fori_loop avoids PF108 local closure lint."""

    def _step(step: Any, _: None) -> None:
        run_one_q_tile_fn(step)

    return _step


def _make_kv_step_fn(run_kv_tile_fn: Any) -> Any:
    """Module-level factory for inner KV double-buffered loop."""

    def _kv_step(kv_idx: Any, _: None) -> None:
        run_kv_tile_fn(kv_idx)

    return _kv_step


def persistent_ring_flash_attention_uly_split_v3(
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
    rev_d2d: bool | None = None,
    fixed_mode: bool | str = True,
    use_pingpong: bool = False,
    bkv_compute_override: int | None = None,
    disable_bounds_checks: bool | None = None,
    skip_device_barrier: bool | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Persistent 2-hop Ring Splash Megakernel with in-kernel remote K/V DMA.

    Accepts ``q, k, v`` of shape ``(1, U * H_u, S_local, D)`` (inside
    ``shard_map``) and returns ``(1, U * H_u, D, S_local)`` in ``q.dtype``,
    eliminating the 393 MiB/blk ``(o_init, l_init)`` HBM handoff on fixed-m
    and eliminating ``partial_to_lse``/``merge_partials`` on online softmax.
    """
    ring_size = lax.axis_size(ring_axis)
    if ring_size != 2:
        raise ValueError(
            f"persistent_ring_flash_attention_uly_split_v3 expects ring_size==2, got {ring_size}"
        )
    q3 = q[0].astype(jnp.bfloat16)
    k3 = k[0].astype(jnp.bfloat16)
    v3 = v[0].astype(jnp.bfloat16)

    total_q_heads, s_local, head_dim_qk = q3.shape
    total_kv_heads, _, head_dim_v = v3.shape
    num_q_heads = total_q_heads // uly_size
    num_kv_heads = total_kv_heads // uly_size
    q_heads_per_kv_head = num_q_heads // num_kv_heads
    if q_heads_per_kv_head != 1:
        raise ValueError("persistent_ring_flash_attention_uly_split_v3 assumes MHA")

    bq, bkv = bsizes.block_q, bsizes.block_kv
    bkv_compute = bkv_compute_override or bsizes.block_kv_compute
    if s_local % bq != 0:
        raise ValueError(f"s_local={s_local} must divide bq={bq}")
    q_tiles = s_local // bq
    s_main = full_tiles * bkv
    kv_tiles_per_hop = uly_size * full_tiles

    k_tail, v_tail, tot_tail, pad_tail = _pad_and_concat_tails(
        k3,
        v3,
        num_kv_heads=num_kv_heads,
        s_main=s_main,
        tail_lens=tail_lens,
    )
    has_tail = tot_tail > 0

    fast_barrier = _env_flag("VLLM_OMNI_TPU_ATTN_V3_FAST_BARRIER", True)
    zero_copy_kv = _env_flag("VLLM_OMNI_TPU_ATTN_V3_ZERO_COPY_KV", True)
    db_q_out = _env_flag("VLLM_OMNI_TPU_ATTN_V3_DB_Q_OUT", True)
    eff_rev_d2d = (
        (attn_v3_rev_d2d_enabled() if rev_d2d is None else bool(rev_d2d))
        and uly_axis is not None
        and uly_size == 2
        and db_q_out
    )
    eff_rev_d2d_t = eff_rev_d2d and _env_flag("VLLM_OMNI_TPU_ATTN_V3_REV_D2D_T", False)
    cont_kv = (
        _env_flag("VLLM_OMNI_TPU_ATTN_V3_CONT_KV", True)
        and fixed_mode is True
        and zero_copy_kv
        and kv_tiles_per_hop >= 1
    )

    _, eff_disable_bc, eff_skip_db, _ = _resolve_compiler_flags(
        uniform_fixed_m=bool(fixed_mode is True),
        disable_bounds_checks=disable_bounds_checks,
        skip_device_barrier=skip_device_barrier,
        cost_estimate=False,
    )

    if zero_copy_kv:
        # Zero-copy view of k3/v3: (uly_size, num_kv_heads, s_local, D)
        k_in_arr = k3.reshape(uly_size, num_kv_heads, s_local, head_dim_qk)
        v_in_arr = v3.reshape(uly_size, num_kv_heads, s_local, head_dim_v)
        k_rem_shape = (uly_size, num_kv_heads, s_main, head_dim_qk)
        v_rem_shape = (uly_size, num_kv_heads, s_main, head_dim_v)
    else:
        # Reshape K/V to (num_kv_heads, uly_size * full_tiles, bkv, D)
        k_main_5d = k3[:, :s_main, :].reshape(
            uly_size, num_kv_heads, full_tiles, bkv, head_dim_qk
        )
        k_in_arr = jnp.swapaxes(k_main_5d, 0, 1).reshape(
            num_kv_heads, kv_tiles_per_hop, bkv, head_dim_qk
        )
        v_main_5d = v3[:, :s_main, :].reshape(
            uly_size, num_kv_heads, full_tiles, bkv, head_dim_v
        )
        v_in_arr = jnp.swapaxes(v_main_5d, 0, 1).reshape(
            num_kv_heads, kv_tiles_per_hop, bkv, head_dim_v
        )
        k_rem_shape = k_in_arr.shape
        v_rem_shape = v_in_arr.shape

    # Group heads into 3 remote DMA chunks so h=0 arrives immediately (~0.18 ms)
    # while h=1..3 and h=4..num_kv_heads-1 overlap behind Hop-0 compute.
    if num_kv_heads >= 5:
        head_chunks = ((0, 1), (1, 4), (4, num_kv_heads))
    elif num_kv_heads >= 2:
        head_chunks = ((0, 1), (1, num_kv_heads))
    else:
        head_chunks = ((0, num_kv_heads),)
    n_chunks = len(head_chunks)

    def _kern(
        mk_ref,
        q_hbm,
        k_hbm,
        v_hbm,
        *args,
    ):
        idx = 0
        if has_tail:
            kt_hbm, vt_hbm = args[idx], args[idx + 1]
            idx += 2
        else:
            kt_hbm = vt_hbm = None
        out_hbm = args[idx]
        idx += 1
        # HBM scratch for remote K/V + tails
        k_rem_hbm, v_rem_hbm = args[idx], args[idx + 1]
        idx += 2
        if has_tail:
            kt_rem_hbm, vt_rem_hbm = args[idx], args[idx + 1]
            idx += 2
        else:
            kt_rem_hbm = vt_rem_hbm = None
        # Semaphores: bsem, send_k, recv_k, send_v, recv_v (+ tail sems)
        bsem = args[idx]
        send_k = args[idx + 1]
        recv_k = args[idx + 2]
        send_v = args[idx + 3]
        recv_v = args[idx + 4]
        idx += 5
        if has_tail:
            send_kt, recv_kt, send_vt, recv_vt = args[idx : idx + 4]
            idx += 4
        else:
            send_kt = recv_kt = send_vt = recv_vt = None
        if eff_rev_d2d:
            out_r_send, out_r_recv = args[idx], args[idx + 1]
            idx += 2
        else:
            out_r_send = out_r_recv = None

        my_ring = lax.axis_index(ring_axis)
        peer = 1 - my_ring
        my_uly = lax.axis_index(uly_axis) if eff_rev_d2d else None
        uly_peer = (1 - my_uly) if my_uly is not None else None
        dbg_local = os.environ.get("VLLM_OMNI_TPU_ATTN_V3_DBG_LOCAL", "0") == "1"

        # 1. Rendezvous before issuing remote HBM writes so peer's scratch buffers
        #    and semaphores are live.
        _ring_barrier(
            ring_axis,
            peer,
            None if fast_barrier else bsem.at[0],
            uly_axis=uly_axis if eff_rev_d2d else None,
            uly_peer=uly_peer,
        )

        # 2. Fire h=0 uk=0 remote copies FIRST (only ~9 MiB needed at Hop-1 step 0),
        #    then h=0 uk=1, then h=0 tail, then remaining head chunks + tails.
        k_copies: list[list[Any]] = []
        v_copies: list[list[Any]] = []
        for ci, (lo, hi) in enumerate(head_chunks):
            hs = pl.ds(lo, hi - lo)
            if zero_copy_kv:
                kc_list = []
                vc_list = []
                for uk in range(uly_size):
                    sem_i = ci * uly_size + uk
                    cp_k = pltpu.make_async_remote_copy(
                        src_ref=k_hbm.at[uk, hs, pl.ds(0, s_main), :],
                        dst_ref=k_rem_hbm.at[uk, hs, :, :],
                        send_sem=send_k.at[sem_i],
                        recv_sem=recv_k.at[sem_i],
                        device_id={ring_axis: peer},
                    )
                    cp_v = pltpu.make_async_remote_copy(
                        src_ref=v_hbm.at[uk, hs, pl.ds(0, s_main), :],
                        dst_ref=v_rem_hbm.at[uk, hs, :, :],
                        send_sem=send_v.at[sem_i],
                        recv_sem=recv_v.at[sem_i],
                        device_id={ring_axis: peer},
                    )
                    kc_list.append(cp_k)
                    vc_list.append(cp_v)
                k_copies.append(kc_list)
                v_copies.append(vc_list)
            else:
                cp_k = pltpu.make_async_remote_copy(
                    src_ref=k_hbm.at[hs],
                    dst_ref=k_rem_hbm.at[hs],
                    send_sem=send_k.at[ci],
                    recv_sem=recv_k.at[ci],
                    device_id={ring_axis: peer},
                )
                cp_v = pltpu.make_async_remote_copy(
                    src_ref=v_hbm.at[hs],
                    dst_ref=v_rem_hbm.at[hs],
                    send_sem=send_v.at[ci],
                    recv_sem=recv_v.at[ci],
                    device_id={ring_axis: peer},
                )
                k_copies.append([cp_k])
                v_copies.append([cp_v])

        kt_copies: list[Any] = []
        vt_copies: list[Any] = []
        if has_tail:
            assert (
                kt_hbm is not None
                and vt_hbm is not None
                and kt_rem_hbm is not None
                and vt_rem_hbm is not None
            )
            for ci, (lo, hi) in enumerate(head_chunks):
                hs = pl.ds(lo, hi - lo)
                kt_copies.append(
                    pltpu.make_async_remote_copy(
                        src_ref=kt_hbm.at[hs],
                        dst_ref=kt_rem_hbm.at[hs],
                        send_sem=send_kt.at[ci],
                        recv_sem=recv_kt.at[ci],
                        device_id={ring_axis: peer},
                    )
                )
                vt_copies.append(
                    pltpu.make_async_remote_copy(
                        src_ref=vt_hbm.at[hs],
                        dst_ref=vt_rem_hbm.at[hs],
                        send_sem=send_vt.at[ci],
                        recv_sem=recv_vt.at[ci],
                        device_id={ring_axis: peer},
                    )
                )

        if not dbg_local:
            for ci in range(n_chunks):
                for uk in range(len(k_copies[ci])):
                    k_copies[ci][uk].start()
                    v_copies[ci][uk].start()
                if has_tail:
                    kt_copies[ci].start()
                    vt_copies[ci].start()

        # 3. Persistent head -> (uq, q_tile) loop.
        def _run_one_q_tile_db(
            step_global: Any,
            h_idx: Any,
            uq_idx: Any,
            qi_idx: Any,
            q_vmem: Any,
            o_sc: Any,
            l_sc: Any,
            m_sc: Any,
            kt_vmem: Any,
            vt_vmem: Any,
            k_vmem: Any,
            v_vmem: Any,
            k_sem: Any,
            v_sem: Any,
            out_vmem: Any,
            dma_sem: Any,
            q_sem: Any,
            out_sem: Any,
            *,
            total_steps: int,
            steps_per_head: int,
            wait_remote_here: Any,
            wait_remote_uk0: Any,
            wait_remote_uk_gt0: Any,
            wait_remote_tail: Any,
        ) -> None:
            m_fixed = mk_ref[0, h_idx] - FIXED_M_RECENTER
            q_off = pl.multiple_of(qi_idx * bq, bq)
            q_src = q_hbm.at[
                uq_idx * num_q_heads + h_idx, pl.ds(q_off, bq), :
            ]
            q_slot = step_global % 2 if db_q_out else 0
            if db_q_out:
                next_step = step_global + 1

                @pl.when(next_step < total_steps)
                def _prefetch_next_q():
                    nh = next_step // steps_per_head
                    nrem = next_step % steps_per_head
                    nuq = nrem // q_tiles
                    nqi = nrem % q_tiles
                    nq_off = pl.multiple_of(nqi * bq, bq)
                    nq_src = q_hbm.at[
                        nuq * num_q_heads + nh, pl.ds(nq_off, bq), :
                    ]
                    pltpu.make_async_copy(
                        nq_src, q_vmem.at[1 - q_slot], q_sem.at[1 - q_slot]
                    ).start()
            else:
                pltpu.make_async_copy(
                    q_src, q_vmem.at[0], q_sem.at[0]
                ).start()

            o_sc[...] = jnp.zeros_like(o_sc)
            l_sc[...] = jnp.zeros_like(l_sc)
            if m_sc is not None:
                m_sc[...] = jnp.full_like(m_sc, DEFAULT_MASK_VALUE)
            if has_tail:
                assert kt_hbm is not None and vt_hbm is not None
                cp_kt_l = pltpu.make_async_copy(
                    kt_hbm.at[h_idx], kt_vmem, dma_sem.at[1]
                )
                cp_vt_l = pltpu.make_async_copy(
                    vt_hbm.at[h_idx], vt_vmem, dma_sem.at[1]
                )
                cp_kt_l.start()
                cp_vt_l.start()
            else:
                cp_kt_l = cp_vt_l = None
            pltpu.make_async_copy(
                q_src, q_vmem.at[q_slot], q_sem.at[q_slot]
            ).wait()
            q_tile = q_vmem.at[q_slot]
            is_fixed_h = mk_ref[1, h_idx] > 0.5

            if cont_kv:
                assert (
                    k_vmem is not None
                    and v_vmem is not None
                    and k_sem is not None
                    and v_sem is not None
                )

                def _start_kv(k_ref, v_ref, h_val, kv_idx, slot):
                    uk = kv_idx // full_tiles
                    j = kv_idx % full_tiles
                    j_off = pl.multiple_of(j * bkv, bkv)
                    pltpu.make_async_copy(
                        k_ref.at[uk, h_val, pl.ds(j_off, bkv), :],
                        k_vmem.at[slot],
                        k_sem.at[slot],
                    ).start()
                    pltpu.make_async_copy(
                        v_ref.at[uk, h_val, pl.ds(j_off, bkv), :],
                        v_vmem.at[slot],
                        v_sem.at[slot],
                    ).start()

                def _wait_kv(k_ref, v_ref, h_val, kv_idx, slot):
                    uk = kv_idx // full_tiles
                    j = kv_idx % full_tiles
                    j_off = pl.multiple_of(j * bkv, bkv)
                    pltpu.make_async_copy(
                        k_ref.at[uk, h_val, pl.ds(j_off, bkv), :],
                        k_vmem.at[slot],
                        k_sem.at[slot],
                    ).wait()
                    pltpu.make_async_copy(
                        v_ref.at[uk, h_val, pl.ds(j_off, bkv), :],
                        v_vmem.at[slot],
                        v_sem.at[slot],
                    ).wait()

                def _run_hop_cont(k_ref, v_ref, *, staged_remote: bool = False):
                    def _kv_iter(kv_idx: Any) -> None:
                        slot = kv_idx % 2
                        next_kv = kv_idx + 1

                        if staged_remote and not dbg_local and uly_size > 1:
                            for uk_r in range(1, uly_size):

                                @pl.when(next_kv == uk_r * full_tiles)
                                def _wait_uk_r(_uk_r=uk_r):
                                    wait_remote_uk_gt0(_uk_r)

                        @pl.when(next_kv < kv_tiles_per_hop)
                        def _prefetch_kv():
                            _start_kv(k_ref, v_ref, h_idx, next_kv, 1 - slot)

                        _wait_kv(k_ref, v_ref, h_idx, kv_idx, slot)
                        k_tile_ref = k_vmem.at[slot]
                        v_tile_ref = v_vmem.at[slot]
                        if use_pingpong:
                            _run_pingpong_block(
                                q_tile,
                                k_tile_ref,
                                v_tile_ref,
                                o_sc,
                                l_sc,
                                m_fixed,
                                bkv=bkv,
                                score_scale=score_scale,
                            )
                        else:
                            for k_idx in range(bkv // bkv_compute):
                                sk = pl.ds(k_idx * bkv_compute, bkv_compute)
                                _update_fixed_single(
                                    q_tile,
                                    k_tile_ref[sk, :],
                                    v_tile_ref[sk, :],
                                    o_sc,
                                    l_sc,
                                    m_fixed,
                                    score_scale=score_scale,
                                )

                    lax.fori_loop(
                        0, kv_tiles_per_hop, _make_kv_step_fn(_kv_iter), None
                    )

                _run_hop_cont(k_hbm, v_hbm)

                if has_tail:
                    assert cp_kt_l is not None and cp_vt_l is not None
                    cp_kt_l.wait()
                    cp_vt_l.wait()

                if not dbg_local:
                    wait_remote_uk0()

                k_r_src = k_hbm if dbg_local else k_rem_hbm
                v_r_src = v_hbm if dbg_local else v_rem_hbm
                # Overlap Hop-1 tile 0 load behind Tail-0 compute (after reading kt_vmem/vt_vmem!).
                _start_kv(k_r_src, v_r_src, h_idx, 0, 0)

                if has_tail:
                    _run_tail_fixed(
                        kt_vmem,
                        vt_vmem,
                        q_tile,
                        o_sc,
                        l_sc,
                        m_fixed,
                        tot_tail=tot_tail,
                        pad_tail=pad_tail,
                        bkv_compute=bkv_compute,
                        score_scale=score_scale,
                    )

                _run_hop_cont(k_r_src, v_r_src, staged_remote=True)

                if has_tail:
                    if not dbg_local:
                        wait_remote_tail()
                    assert kt_rem_hbm is not None and vt_rem_hbm is not None
                    cp_kt_r = pltpu.make_async_copy(
                        (kt_hbm if dbg_local else kt_rem_hbm).at[h_idx],
                        kt_vmem,
                        dma_sem.at[1],
                    )
                    cp_vt_r = pltpu.make_async_copy(
                        (vt_hbm if dbg_local else vt_rem_hbm).at[h_idx],
                        vt_vmem,
                        dma_sem.at[1],
                    )
                    cp_kt_r.start()
                    cp_vt_r.start()
                else:
                    cp_kt_r = cp_vt_r = None

                # Prefetch Hop-0 tile 0 of next Q step behind Tail-1 + o_norm!
                @pl.when(step_global + 1 < total_steps)
                def _prefetch_next_step_kv0():
                    nh = (step_global + 1) // steps_per_head
                    _start_kv(k_hbm, v_hbm, nh, 0, 0)

                if has_tail:
                    assert cp_kt_r is not None and cp_vt_r is not None
                    cp_kt_r.wait()
                    cp_vt_r.wait()
                    _run_tail_fixed(
                        kt_vmem,
                        vt_vmem,
                        q_tile,
                        o_sc,
                        l_sc,
                        m_fixed,
                        tot_tail=tot_tail,
                        pad_tail=pad_tail,
                        bkv_compute=bkv_compute,
                        score_scale=score_scale,
                    )
            else:

                def _dispatch(fn):
                    if fixed_mode == "hybrid":

                        @pl.when(is_fixed_h)
                        def _f():
                            fn(True)

                        @pl.when(jnp.logical_not(is_fixed_h))
                        def _o():
                            fn(False)

                    else:
                        fn(bool(fixed_mode))

                def _make_body(_fm):
                    def _kv_pipe_body(k_tile_ref, v_tile_ref):
                        if _fm and use_pingpong:
                            _run_pingpong_block(
                                q_tile,
                                k_tile_ref,
                                v_tile_ref,
                                o_sc,
                                l_sc,
                                m_fixed,
                                bkv=bkv,
                                score_scale=score_scale,
                            )
                        elif _fm:
                            for k_idx in range(bkv // bkv_compute):
                                sk = pl.ds(k_idx * bkv_compute, bkv_compute)
                                _update_fixed_single(
                                    q_tile,
                                    k_tile_ref[sk, :],
                                    v_tile_ref[sk, :],
                                    o_sc,
                                    l_sc,
                                    m_fixed,
                                    score_scale=score_scale,
                                )
                        else:
                            for k_idx in range(bkv // bkv_compute):
                                sk = pl.ds(k_idx * bkv_compute, bkv_compute)
                                _update_online_single(
                                    q_tile,
                                    k_tile_ref[sk, :],
                                    v_tile_ref[sk, :],
                                    m_sc,
                                    l_sc,
                                    o_sc,
                                    score_scale=score_scale,
                                )

                    return _kv_pipe_body

                pipe_grid = (
                    (uly_size, full_tiles)
                    if zero_copy_kv
                    else (kv_tiles_per_hop,)
                )
                pipe_in_specs = (
                    [
                        pl.BlockSpec(
                            (None, None, bkv, head_dim_qk),
                            lambda uk, t: (uk, h_idx, t, 0),
                        ),
                        pl.BlockSpec(
                            (None, None, bkv, head_dim_v),
                            lambda uk, t: (uk, h_idx, t, 0),
                        ),
                    ]
                    if zero_copy_kv
                    else [
                        pl.BlockSpec(
                            (None, None, bkv, head_dim_qk),
                            lambda t: (h_idx, t, 0, 0),
                        ),
                        pl.BlockSpec(
                            (None, None, bkv, head_dim_v),
                            lambda t: (h_idx, t, 0, 0),
                        ),
                    ]
                )

                def _hop(_fm):
                    (
                        pltpu.emit_pipeline(
                            _make_body(_fm),
                            grid=pipe_grid,
                            in_specs=pipe_in_specs,
                            out_specs=(),
                        )
                    )(k_hbm, v_hbm)

                _dispatch(_hop)

                if has_tail:
                    assert cp_kt_l is not None and cp_vt_l is not None
                    cp_kt_l.wait()
                    cp_vt_l.wait()

                    def _tail(_fm):
                        if _fm:
                            _run_tail_fixed(
                                kt_vmem,
                                vt_vmem,
                                q_tile,
                                o_sc,
                                l_sc,
                                m_fixed,
                                tot_tail=tot_tail,
                                pad_tail=pad_tail,
                                bkv_compute=bkv_compute,
                                score_scale=score_scale,
                            )
                        else:
                            _run_tail_online(
                                kt_vmem,
                                vt_vmem,
                                q_tile,
                                m_sc,
                                l_sc,
                                o_sc,
                                tot_tail=tot_tail,
                                pad_tail=pad_tail,
                                bkv_compute=bkv_compute,
                                score_scale=score_scale,
                            )

                    _dispatch(_tail)

                if not dbg_local:
                    wait_remote_here()

                if has_tail:
                    assert kt_rem_hbm is not None and vt_rem_hbm is not None
                    cp_kt_r = pltpu.make_async_copy(
                        (kt_hbm if dbg_local else kt_rem_hbm).at[h_idx],
                        kt_vmem,
                        dma_sem.at[1],
                    )
                    cp_vt_r = pltpu.make_async_copy(
                        (vt_hbm if dbg_local else vt_rem_hbm).at[h_idx],
                        vt_vmem,
                        dma_sem.at[1],
                    )
                    cp_kt_r.start()
                    cp_vt_r.start()
                else:
                    cp_kt_r = cp_vt_r = None

                def _hop1(_fm):
                    (
                        pltpu.emit_pipeline(
                            _make_body(_fm),
                            grid=pipe_grid,
                            in_specs=pipe_in_specs,
                            out_specs=(),
                        )
                    )(*((k_hbm, v_hbm) if dbg_local else (k_rem_hbm, v_rem_hbm)))

                _dispatch(_hop1)

                if has_tail:
                    assert cp_kt_r is not None and cp_vt_r is not None
                    cp_kt_r.wait()
                    cp_vt_r.wait()

                    def _tail1(_fm):
                        if _fm:
                            _run_tail_fixed(
                                kt_vmem,
                                vt_vmem,
                                q_tile,
                                o_sc,
                                l_sc,
                                m_fixed,
                                tot_tail=tot_tail,
                                pad_tail=pad_tail,
                                bkv_compute=bkv_compute,
                                score_scale=score_scale,
                            )
                        else:
                            _run_tail_online(
                                kt_vmem,
                                vt_vmem,
                                q_tile,
                                m_sc,
                                l_sc,
                                o_sc,
                                tot_tail=tot_tail,
                                pad_tail=pad_tail,
                                bkv_compute=bkv_compute,
                                score_scale=score_scale,
                            )

                    _dispatch(_tail1)

            l_tot = l_sc[...]
            l_safe = jnp.maximum(l_tot, LSE_EPS)
            inv_l = 1.0 / l_safe
            o_norm = jnp.where(
                l_tot[0:1, :] > 0.0, o_sc[...] * inv_l[0:1, :], 0.0
            )
            slot = step_global % 2

            def _dst_slice(h_v: Any, uq_v: Any, q_off_v: Any) -> Any:
                h_out = (
                    my_uly * num_q_heads + h_v
                    if eff_rev_d2d
                    else uq_v * num_q_heads + h_v
                )
                if eff_rev_d2d_t:
                    return out_hbm.at[h_out, pl.ds(q_off_v, bq), :]
                return out_hbm.at[h_out, :, pl.ds(q_off_v, bq)]

            if db_q_out:

                @pl.when(step_global >= 2)
                def _wait_prev_out():
                    pstep = step_global - 2
                    ph = pstep // steps_per_head
                    prem = pstep % steps_per_head
                    puq = prem // q_tiles
                    pqi = prem % q_tiles
                    pq_off = pl.multiple_of(pqi * bq, bq)
                    prev_dst = _dst_slice(ph, puq, pq_off)
                    if eff_rev_d2d:
                        assert out_r_send is not None and out_r_recv is not None

                        @pl.when(puq == my_uly)
                        def _wl():
                            pltpu.make_async_copy(
                                out_vmem.at[slot], prev_dst, out_sem.at[slot]
                            ).wait()

                        @pl.when(puq != my_uly)
                        def _wr():
                            pltpu.make_async_remote_copy(
                                src_ref=out_vmem.at[slot],
                                dst_ref=prev_dst,
                                send_sem=out_r_send.at[slot],
                                recv_sem=out_r_recv.at[0],
                                device_id={uly_axis: uly_peer},
                            ).wait_send()
                    else:
                        pltpu.make_async_copy(
                            out_vmem.at[slot], prev_dst, out_sem.at[slot]
                        ).wait()

            out_vmem.at[slot][...] = (
                o_norm.T if eff_rev_d2d_t else o_norm
            ).astype(out_hbm.dtype)
            out_dst = _dst_slice(h_idx, uq_idx, q_off)
            if eff_rev_d2d:
                assert out_r_send is not None and out_r_recv is not None

                @pl.when(uq_idx == my_uly)
                def _sl():
                    pltpu.make_async_copy(
                        out_vmem.at[slot], out_dst, out_sem.at[slot]
                    ).start()

                @pl.when(uq_idx != my_uly)
                def _sr():
                    pltpu.make_async_remote_copy(
                        src_ref=out_vmem.at[slot],
                        dst_ref=out_dst,
                        send_sem=out_r_send.at[slot],
                        recv_sem=out_r_recv.at[0],
                        device_id={uly_axis: uly_peer},
                    ).start()
            else:
                cp_out = pltpu.make_async_copy(
                    out_vmem.at[slot], out_dst, out_sem.at[slot]
                )
                cp_out.start()
                if not db_q_out:
                    cp_out.wait()

        def _scoped_body(*vrefs):
            q_vmem, o_sc, l_sc = vrefs[0], vrefs[1], vrefs[2]
            vidx = 3
            m_sc = None if fixed_mode is True else vrefs[vidx]
            if fixed_mode is not True:
                vidx += 1
            if has_tail:
                kt_vmem, vt_vmem = vrefs[vidx], vrefs[vidx + 1]
                vidx += 2
            else:
                kt_vmem = vt_vmem = None
            if cont_kv:
                k_vmem, v_vmem, k_sem, v_sem = vrefs[vidx : vidx + 4]
                vidx += 4
            else:
                k_vmem = v_vmem = k_sem = v_sem = None
            out_vmem = vrefs[vidx]
            dma_sem = vrefs[vidx + 1]
            q_sem = vrefs[vidx + 2]
            out_sem = vrefs[vidx + 3]

            steps_per_head = uly_size * q_tiles
            total_steps = num_q_heads * steps_per_head

            if db_q_out and total_steps > 0:
                pltpu.make_async_copy(
                    q_hbm.at[0, pl.ds(0, bq), :], q_vmem.at[0], q_sem.at[0]
                ).start()
            if cont_kv and total_steps > 0:
                assert (
                    k_vmem is not None
                    and v_vmem is not None
                    and k_sem is not None
                    and v_sem is not None
                )
                pltpu.make_async_copy(
                    k_hbm.at[0, 0, pl.ds(0, bkv), :],
                    k_vmem.at[0],
                    k_sem.at[0],
                ).start()
                pltpu.make_async_copy(
                    v_hbm.at[0, 0, pl.ds(0, bkv), :],
                    v_vmem.at[0],
                    v_sem.at[0],
                ).start()

            def _run_step(step: Any) -> None:
                h_idx = step // steps_per_head
                rem = step % steps_per_head
                uq_idx = rem // q_tiles
                qi_idx = rem % q_tiles

                def _waits() -> None:
                    for ci, (lo, _hi) in enumerate(head_chunks):

                        @pl.when(step == lo * steps_per_head)
                        def _w(_ci=ci):
                            for cp in k_copies[_ci]:
                                cp.wait_recv()
                            for cp in v_copies[_ci]:
                                cp.wait_recv()
                            if has_tail:
                                kt_copies[_ci].wait_recv()
                                vt_copies[_ci].wait_recv()

                def _wait_uk0() -> None:
                    for ci, (lo, _hi) in enumerate(head_chunks):

                        @pl.when(step == lo * steps_per_head)
                        def _w0(_ci=ci):
                            k_copies[_ci][0].wait_recv()
                            v_copies[_ci][0].wait_recv()

                def _wait_uk_gt0(uk_r: int) -> None:
                    for ci, (lo, _hi) in enumerate(head_chunks):

                        @pl.when(step == lo * steps_per_head)
                        def _wu(_ci=ci):
                            k_copies[_ci][uk_r].wait_recv()
                            v_copies[_ci][uk_r].wait_recv()

                def _wait_tail_remote() -> None:
                    for ci, (lo, _hi) in enumerate(head_chunks):

                        @pl.when(step == lo * steps_per_head)
                        def _wt(_ci=ci):
                            kt_copies[_ci].wait_recv()
                            vt_copies[_ci].wait_recv()

                _run_one_q_tile_db(
                    step,
                    h_idx,
                    uq_idx,
                    qi_idx,
                    q_vmem,
                    o_sc,
                    l_sc,
                    m_sc,
                    kt_vmem,
                    vt_vmem,
                    k_vmem,
                    v_vmem,
                    k_sem,
                    v_sem,
                    out_vmem,
                    dma_sem,
                    q_sem,
                    out_sem,
                    total_steps=total_steps,
                    steps_per_head=steps_per_head,
                    wait_remote_here=_waits,
                    wait_remote_uk0=_wait_uk0,
                    wait_remote_uk_gt0=_wait_uk_gt0,
                    wait_remote_tail=_wait_tail_remote,
                )

            lax.fori_loop(0, total_steps, _make_persistent_step_fn(_run_step), None)

            if db_q_out:
                for tail_off in (1, 2):
                    if total_steps >= tail_off:
                        tstep = total_steps - tail_off
                        th = tstep // steps_per_head
                        trem = tstep % steps_per_head
                        tuq = trem // q_tiles
                        tqi = trem % q_tiles
                        tq_off = pl.multiple_of(tqi * bq, bq)
                        tslot = tstep % 2
                        th_out = (
                            my_uly * num_q_heads + th
                            if eff_rev_d2d
                            else tuq * num_q_heads + th
                        )
                        tdst = (
                            out_hbm.at[th_out, pl.ds(tq_off, bq), :]
                            if eff_rev_d2d_t
                            else out_hbm.at[th_out, :, pl.ds(tq_off, bq)]
                        )
                        if eff_rev_d2d:
                            assert out_r_send is not None and out_r_recv is not None

                            @pl.when(tuq == my_uly)
                            def _wt_l(_tslot=tslot, _tdst=tdst):
                                pltpu.make_async_copy(
                                    out_vmem.at[_tslot], _tdst, out_sem.at[_tslot]
                                ).wait()

                            @pl.when(tuq != my_uly)
                            def _wt_r(_tslot=tslot, _tdst=tdst):
                                pltpu.make_async_remote_copy(
                                    src_ref=out_vmem.at[_tslot],
                                    dst_ref=_tdst,
                                    send_sem=out_r_send.at[_tslot],
                                    recv_sem=out_r_recv.at[0],
                                    device_id={uly_axis: uly_peer},
                                ).wait_send()
                        else:
                            pltpu.make_async_copy(
                                out_vmem.at[tslot], tdst, out_sem.at[tslot]
                            ).wait()

            if eff_rev_d2d:
                assert out_r_send is not None and out_r_recv is not None
                recv_half = out_hbm.at[
                    pl.ds(uly_peer * num_q_heads, num_q_heads), :, :
                ]
                pltpu.make_async_remote_copy(
                    src_ref=recv_half,
                    dst_ref=recv_half,
                    send_sem=out_r_send.at[0],
                    recv_sem=out_r_recv.at[0],
                    device_id={uly_axis: uly_peer},
                ).wait_recv()

        out_vmem_shape = (
            (2, bq, head_dim_v) if eff_rev_d2d_t else (2, head_dim_v, bq)
        )
        vmem_allocs: list[Any] = [
            pltpu.VMEM((2 if db_q_out else 1, bq, head_dim_qk), jnp.bfloat16),
            pltpu.VMEM((head_dim_v, bq), jnp.float32),
            pltpu.VMEM((NUM_SUBLANES, bq), jnp.float32),
        ]
        if fixed_mode is not True:
            vmem_allocs.append(pltpu.VMEM((NUM_SUBLANES, bq), jnp.float32))
        if has_tail:
            vmem_allocs.extend(
                [
                    pltpu.VMEM((pad_tail, head_dim_qk), jnp.bfloat16),
                    pltpu.VMEM((pad_tail, head_dim_v), jnp.bfloat16),
                ]
            )
        if cont_kv:
            vmem_allocs.extend(
                [
                    pltpu.VMEM((2, bkv, head_dim_qk), jnp.bfloat16),
                    pltpu.VMEM((2, bkv, head_dim_v), jnp.bfloat16),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                ]
            )
        vmem_allocs.extend(
            [
                pltpu.VMEM(out_vmem_shape, out_hbm.dtype),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2 if db_q_out else 1,)),
                pltpu.SemaphoreType.DMA((2,)),
            ]
        )
        pl.run_scoped(_scoped_body, *vmem_allocs)

        # 4. Ensure outgoing remote reads complete before HBM scratch buffers are freed.
        for ci in range(n_chunks if not dbg_local else 0):
            for cp in k_copies[ci]:
                cp.wait_send()
            for cp in v_copies[ci]:
                cp.wait_send()
        if has_tail and not dbg_local:
            for ci in range(n_chunks):
                kt_copies[ci].wait_send()
                vt_copies[ci].wait_send()
        if not fast_barrier:
            _ring_barrier(ring_axis, peer, bsem.at[1])

    in_specs = [
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    ]
    call_args: list[Any] = [mk, q3, k_in_arr, v_in_arr]
    if has_tail:
        in_specs.extend(
            [
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ]
        )
        call_args.extend([k_tail, v_tail])

    # Remote-receive buffers are extra HBM outputs (Mosaic on the pod stack does
    # not support HBM scratch); the peer writes into them via remote DMA.
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    out_main_shape = (
        (total_q_heads, s_local, head_dim_v)
        if eff_rev_d2d_t
        else (total_q_heads, head_dim_v, s_local)
    )
    out_shape_list: list[Any] = [
        jax.ShapeDtypeStruct(out_main_shape, q3.dtype),
        jax.ShapeDtypeStruct(k_rem_shape, k_in_arr.dtype),
        jax.ShapeDtypeStruct(v_rem_shape, v_in_arr.dtype),
    ]
    if has_tail:
        assert k_tail is not None and v_tail is not None
        out_shape_list.extend(
            [
                jax.ShapeDtypeStruct(k_tail.shape, k_tail.dtype),
                jax.ShapeDtypeStruct(v_tail.shape, v_tail.dtype),
            ]
        )
    out_shape = tuple(out_shape_list)
    out_specs = tuple(hbm_spec for _ in out_shape_list)

    n_kv_sems = n_chunks * uly_size if zero_copy_kv else n_chunks
    scratch_shapes: list[Any] = []
    scratch_shapes.extend(
        [
            pltpu.SemaphoreType.REGULAR((2,)),
            pltpu.SemaphoreType.DMA((n_kv_sems,)),
            pltpu.SemaphoreType.DMA((n_kv_sems,)),
            pltpu.SemaphoreType.DMA((n_kv_sems,)),
            pltpu.SemaphoreType.DMA((n_kv_sems,)),
        ]
    )
    if has_tail:
        scratch_shapes.extend(
            [
                pltpu.SemaphoreType.DMA((n_chunks,)),
                pltpu.SemaphoreType.DMA((n_chunks,)),
                pltpu.SemaphoreType.DMA((n_chunks,)),
                pltpu.SemaphoreType.DMA((n_chunks,)),
            ]
        )
    if eff_rev_d2d:
        scratch_shapes.extend(
            [
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((1,)),
            ]
        )

    compiler_kwargs: dict[str, Any] = {
        "flags": {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
        "vmem_limit_bytes": _splash_vmem_limit_bytes(),
        "collective_id": 0 if fixed_mode is True else 1,
    }
    if eff_disable_bc and s_local % NUM_SUBLANES == 0:
        compiler_kwargs["disable_bounds_checks"] = True
    if eff_skip_db:
        compiler_kwargs["skip_device_barrier"] = True

    pallas_kwargs: dict[str, Any] = {
        "grid_spec": pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=tuple(scratch_shapes),
            grid=(),
        ),
        "compiler_params": pltpu.CompilerParams(**compiler_kwargs),
        "out_shape": out_shape,
    }
    if interpret:
        pallas_kwargs["interpret"] = True

    outs = pl.pallas_call(_kern, **pallas_kwargs)(*call_args)
    return outs[0][None]


# ==============================================================================
# High-level ring orchestration entrypoint for ring_ulysses_bhsd / specs
# ==============================================================================


def ring_flash_attention_uly_split_v3(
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
    fixed_variant: str | None = None,
    online_bq: int | None = None,
    online_bkv_compute: int | None = None,
    persistent: bool | None = None,
    rev_d2d: bool | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Drop-in Track A1+A2 replacement for ``ring_flash_attention_uly_split_bhsd``."""
    del fuse_final_norm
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

    if precomputed_stats is not None:
        kv_orig_len = uly_size * s_local if kv_seq_len is None else kv_seq_len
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
            f"Unsupported shape for attn_v3: s_local={s_local}, kv_seq_len={kv_seq_len}"
        )
    bsizes, full_tiles, tail_lens = plan
    fixed_bkvc = os.environ.get("VLLM_OMNI_TPU_ATTN_V3_FIXED_BKV_COMPUTE")
    if fixed_bkvc:
        bsizes = BlockSizes(
            block_q=bsizes.block_q,
            block_kv=bsizes.block_kv,
            block_kv_compute=int(fixed_bkvc),
        )

    eff_persistent = (
        _env_flag(ATTN_V3_PERSISTENT_ENV, False)
        if persistent is None
        else bool(persistent)
    )
    eff_fixed_variant = (
        os.environ.get(ATTN_V3_FIXED_VARIANT_ENV, "fixed_single")
        if fixed_variant is None
        else fixed_variant
    )
    eff_online_bkv_compute = (
        int(os.environ.get(ATTN_V3_ONLINE_BKV_COMPUTE_ENV, str(bsizes.block_kv_compute)))
        if online_bkv_compute is None
        else int(online_bkv_compute)
    )
    eff_online_bq = (
        int(os.environ.get(ATTN_V3_ONLINE_BQ_ENV, str(bsizes.block_q)))
        if online_bq is None
        else int(online_bq)
    )

    q_bf16 = q.astype(jnp.bfloat16)
    k_bf16 = k.astype(jnp.bfloat16)
    v_bf16 = v.astype(jnp.bfloat16)

    if eff_persistent and ring_size == 2:
        eff_rev_d2d = (
            (attn_v3_rev_d2d_enabled() if rev_d2d is None else bool(rev_d2d))
            and (uly_axis is not None)
            and (uly_size == 2)
            and _env_flag("VLLM_OMNI_TPU_ATTN_V3_DB_Q_OUT", True)
        )
        eff_rev_d2d_t = eff_rev_d2d and _env_flag("VLLM_OMNI_TPU_ATTN_V3_REV_D2D_T", False)

        def _pers_fixed(_: None) -> jax.Array:
            mk_u = jnp.stack([mk_arr[0], jnp.ones_like(mk_arr[0])])
            return persistent_ring_flash_attention_uly_split_v3(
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
                fixed_mode=True,
                use_pingpong=(eff_fixed_variant == "pingpong_fixed"),
                disable_bounds_checks=disable_bounds_checks,
                skip_device_barrier=skip_device_barrier,
                interpret=interpret,
            )

        def _pers_online(_: None) -> jax.Array:
            online_bsizes = BlockSizes(
                block_q=eff_online_bq,
                block_kv=bsizes.block_kv,
                block_kv_compute=eff_online_bkv_compute,
            )
            return persistent_ring_flash_attention_uly_split_v3(
                q_bf16,
                k_bf16,
                v_bf16,
                mk_arr,
                online_bsizes,
                uly_size=uly_size,
                full_tiles=full_tiles,
                tail_lens=tail_lens,
                score_scale=score_scale,
                ring_axis=ring_axis,
                fixed_mode=False,
                bkv_compute_override=eff_online_bkv_compute,
                disable_bounds_checks=disable_bounds_checks,
                skip_device_barrier=skip_device_barrier,
                interpret=interpret,
            )

        if os.environ.get("VLLM_OMNI_TPU_ATTN_V3_HYBRID", "0") == "1":
            # Single persistent kernel, per-head fixed/online dispatch on
            # mk[1, h]; no lax.cond, no XLA ppermute.
            return persistent_ring_flash_attention_uly_split_v3(
                q_bf16, k_bf16, v_bf16, mk_arr, bsizes,
                uly_size=uly_size, full_tiles=full_tiles, tail_lens=tail_lens,
                score_scale=score_scale, ring_axis=ring_axis, fixed_mode="hybrid",
                disable_bounds_checks=disable_bounds_checks,
                skip_device_barrier=skip_device_barrier,
                interpret=interpret,
            )
        if os.environ.get("VLLM_OMNI_TPU_ATTN_V3_PERSISTENT_ONLINE", "0") == "1":
            return lax.cond(all_fixed_global, _pers_fixed, _pers_online, None)

        def _direct_hybrid_lse_scan(_: None) -> jax.Array:
            # Outlier blocks (~15%) invoke the hybrid per-head fixed/online
            # `_lse_scan` directly (avoiding a nested `lax.cond` and duplicate
            # `vmap` kernels / stats reductions inside `branch_0`).
            from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
                merge_partials,
                partial_to_lse,
                residual_flash_attention_uly_split_bhsd,
            )

            perm = [(i, (i + 1) % ring_size) for i in range(ring_size)]
            k_cur, v_cur = k_bf16, v_bf16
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
                    mk=mk_arr,
                    scale=scale,
                    kv_seq_len=kv_seq_len,
                    uniform_fixed_m=False,
                    qk_prescaled=use_prescale,
                    disable_bounds_checks=disable_bounds_checks,
                    skip_device_barrier=skip_device_barrier,
                    zero_q_pad=zero_q_pad,
                    block_q_override=block_q_override,
                    interpret=interpret,
                )
                o_part, lse_part = partial_to_lse(o_curr, m_curr, l_curr)
                if o_acc is None or lse_acc is None:
                    o_acc, lse_acc = o_part, lse_part
                else:
                    o_acc, lse_acc = merge_partials(o_acc, lse_acc, o_part, lse_part)
                if not is_last:
                    k_cur, v_cur = k_next, v_next
            assert o_acc is not None
            res = o_acc.astype(q.dtype)
            if eff_rev_d2d and uly_axis is not None:
                res_u = lax.all_to_all(
                    res[0].reshape(uly_size, -1, res.shape[2], s_local),
                    uly_axis,
                    split_axis=0,
                    concat_axis=0,
                    tiled=True,
                ).reshape(res.shape)
                if eff_rev_d2d_t:
                    return res_u.transpose(0, 1, 3, 2)
                return res_u
            return res

        return lax.cond(all_fixed_global, _pers_fixed, _direct_hybrid_lse_scan, None)

    perm = [(i, (i + 1) % ring_size) for i in range(ring_size)]

    def _run_hop(
        q_in: jax.Array,
        k_in: jax.Array,
        v_in: jax.Array,
        *,
        hop_bsizes: BlockSizes,
        mode: str,
        mk_in: jax.Array,
        o_init: jax.Array | None = None,
        l_init: jax.Array | None = None,
        emit_norm_dtype: Any | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return jax.vmap(
            lambda q3, k3, v3, oi, li: splash_uly_split_v3_single_hop_3d(
                q3,
                k3,
                v3,
                mk_in,
                hop_bsizes,
                uly_size=uly_size,
                full_tiles=full_tiles,
                tail_lens=tail_lens,
                score_scale=score_scale,
                mode=mode,
                o_init=oi,
                l_init=li,
                emit_norm_dtype=emit_norm_dtype,
                disable_bounds_checks=disable_bounds_checks,
                skip_device_barrier=skip_device_barrier,
                interpret=interpret,
            ),
            in_axes=(0, 0, 0, 0 if o_init is not None else None, 0 if l_init is not None else None),
            out_axes=0,
        )(q_in, k_in, v_in, o_init, l_init)

    def _accumulate_scan(_: None) -> jax.Array:
        mk_u = jnp.stack([mk_arr[0], jnp.ones_like(mk_arr[0])])
        k_cur, v_cur = k_bf16, v_bf16
        o_acc: jax.Array | None = None
        l_acc: jax.Array | None = None
        for hop in range(ring_size):
            is_last = hop == ring_size - 1
            if not is_last:
                k_next = lax.ppermute(k_cur, axis_name=ring_axis, perm=perm)
                v_next = lax.ppermute(v_cur, axis_name=ring_axis, perm=perm)
            o_curr, l_curr, _ = _run_hop(
                q_bf16,
                k_cur,
                v_cur,
                hop_bsizes=bsizes,
                mode=eff_fixed_variant,
                mk_in=mk_u,
                o_init=o_acc,
                l_init=l_acc,
                emit_norm_dtype=q.dtype if is_last else None,
            )
            o_acc, l_acc = o_curr, l_curr
            if not is_last:
                k_cur, v_cur = k_next, v_next
        assert o_acc is not None
        return o_acc

    def _lse_scan(_: None) -> jax.Array:
        from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
            merge_partials,
            partial_to_lse,
        )

        online_bsizes = BlockSizes(
            block_q=eff_online_bq,
            block_kv=bsizes.block_kv,
            block_kv_compute=eff_online_bkv_compute,
        )
        k_cur, v_cur = k_bf16, v_bf16
        o_acc: jax.Array | None = None
        lse_acc: jax.Array | None = None
        for hop in range(ring_size):
            is_last = hop == ring_size - 1
            if not is_last:
                k_next = lax.ppermute(k_cur, axis_name=ring_axis, perm=perm)
                v_next = lax.ppermute(v_cur, axis_name=ring_axis, perm=perm)
            o_curr, m_curr, l_curr = _run_hop(
                q_bf16,
                k_cur,
                v_cur,
                hop_bsizes=online_bsizes,
                mode="online_single",
                mk_in=mk_arr,
            )
            o_part, lse_part = partial_to_lse(
                o_curr, m_curr[:, :, 0:1, :], l_curr[:, :, 0:1, :]
            )
            if o_acc is None or lse_acc is None:
                o_acc, lse_acc = o_part, lse_part
            else:
                o_acc, lse_acc = merge_partials(o_acc, lse_acc, o_part, lse_part)
            if not is_last:
                k_cur, v_cur = k_next, v_next
        assert o_acc is not None
        return o_acc.astype(q.dtype)

    return lax.cond(all_fixed_global, _accumulate_scan, _lse_scan, None)
