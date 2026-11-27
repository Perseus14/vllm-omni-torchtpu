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
"""Fused math-exact LN1 + AdaLN1 + to_qkv + QK_RMSNorm + 3D RoPE + stats + D2D A2A.

Replaces five separate HBM-heavy stages in WanTransformerBlock self-attention:
  1. ``norm1`` (AdaLayerNorm without affine): LN + shift/scale modulation
  2. ``to_qkv`` projection: linear ``18944x5120 -> 18944x15360`` with bias
  3. Full ``5120``-dim ``norm_q`` / ``norm_k`` RMSNorm
  4. Interleaved ``3D RoPE`` + optional ``softmax_scale * log2(e)`` Q prescale
  5. Masked fixed-m Q/K/V statistics + intra-chip D2D Ulysses all-to-all

Uses an ``N``-outer schedule: each half-projection weight slice (``25 MiB``,
either native ``(N, K)`` or pre-flipped ``(K, N)``) is loaded into VMEM **once**
total while ``pltpu.emit_pipeline`` streams ``x`` / ``x_norm`` tiles through
``(256, 256)`` FP32 VREG accumulators. On ``uly_size == 2`` (same-chip TensorCore
pair), ``V_peer`` streams over intra-chip ``pltpu.make_async_remote_copy`` first
and ``Q_peer``/``K_peer`` stream directly from their normalized/rotated tiles
into ``(batch, uly_size, h_u, seq_local, head_dim)`` for zero-copy consumption
by ``ring_ulysses_bhsd(..., native_uly_split=True, qkv_already_uly_exchanged=True)``.
"""

from __future__ import annotations

import functools
import logging
import math
import os
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec

LOG2_E = 1.4426950408889634
DEFAULT_VMEM_LIMIT_BYTES = 56 * 1024 * 1024
DEFAULT_BLOCK_ROWS = 256
DEFAULT_M_SUB = 256
DEFAULT_K_CHUNK = 1280
DEFAULT_N_SUB = 256


def _pair_swap_np(head_dim: int) -> np.ndarray:
    """Interleaved RoPE pair-swap matrix as host array: [y0, y1, ...] -> [-y1, y0, ...]."""
    mat = np.zeros((head_dim, head_dim), dtype=np.float32)
    even = np.arange(0, head_dim, 2)
    mat[even, even + 1] = 1.0
    mat[even + 1, even] = -1.0
    return mat


def _vpu_row_sum(x_f32: jax.Array, rows: int, head_dim: int) -> jax.Array:
    """Sum along axis -1 on VPU/XLU and broadcast back to ``(rows, head_dim)``."""
    return jnp.broadcast_to(jnp.sum(x_f32, axis=-1, keepdims=True), (rows, head_dim))


def _broadcast_1_to_m(row_8_or_1: jax.Array, m_rows: int) -> jax.Array:
    """Broadcast an ``(8, D)`` or ``(1, D)`` vector slice to ``(m_rows, D)``."""
    return jnp.broadcast_to(row_8_or_1[0:1, :], (m_rows, row_8_or_1.shape[1]))


def _pad_heads_8(items: list[jax.Array], total_pad: int) -> jax.Array:
    """Pack up to 8 ``(1, 128)`` rows into a single ``(8, 128)`` vector slice."""
    padded = list(items)
    while len(padded) < total_pad:
        padded.append(jnp.zeros((1, 128), dtype=jnp.float32))
    return jnp.concatenate(padded, axis=0)


def _update_stats_col(
    stats_vmem: Any,
    half_slot: int,
    h_part: int,
    h_part_pad: int,
    col_offset: int,
    vals: list[jax.Array],
    *,
    take_max: bool,
) -> None:
    """Flush one scalar stat column (at ``128 + col_offset``) per head to ``stats_vmem``."""
    iota_col = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    col_mask = iota_col == col_offset
    for g in range(0, h_part_pad, 8):
        end = min(g + 8, h_part)
        if end <= g:
            continue
        grp = _pad_heads_8(vals[g:end], 8)
        cur_right = stats_vmem[half_slot, g : g + 8, 128:256]
        updated = (
            jnp.where(col_mask, jnp.maximum(cur_right, grp), cur_right)
            if take_max
            else jnp.where(col_mask, grp, cur_right)
        )
        stats_vmem[half_slot, g : g + 8, 128:256] = updated


def _update_stats_k(
    stats_vmem: Any,
    half_slot: int,
    h_part: int,
    h_part_pad: int,
    k_sums: list[jax.Array],
    k_maxs: list[jax.Array],
) -> None:
    """Flush ``k_sum`` (cols ``0..127``) and ``k_sq_max`` (col ``129``) to ``stats_vmem``."""
    iota_col = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    col_mask = iota_col == 1
    for g in range(0, h_part_pad, 8):
        end = min(g + 8, h_part)
        if end <= g:
            continue
        grp_k = _pad_heads_8(k_sums[g:end], 8)
        grp_kmax = _pad_heads_8(k_maxs[g:end], 8)
        stats_vmem[half_slot, g : g + 8, :128] = (
            stats_vmem[half_slot, g : g + 8, :128] + grp_k
        )
        cur_right = stats_vmem[half_slot, g : g + 8, 128:256]
        stats_vmem[half_slot, g : g + 8, 128:256] = jnp.where(
            col_mask, jnp.maximum(cur_right, grp_kmax), cur_right
        )


def _choose_bk(dim: int, override: int | None = None) -> int:
    if override is not None and override > 0 and dim % override == 0:
        return override
    for cand in (2560, 1280, 1024, 512, 256, 128):
        if dim % cand == 0:
            return cand
    raise ValueError(f"d_model={dim} must be divisible by 128")


def _choose_h_grp(h_part: int, rows: int, override: int | None = None) -> int:
    if override is not None and override > 0 and h_part % override == 0:
        return override
    min_grp = max(1, (256 + rows - 1) // rows)
    for cand in (1, 2, 4, 8):
        if cand >= min_grp and h_part % cand == 0:
            return cand
    for cand in range(min_grp, h_part + 1):
        if h_part % cand == 0:
            return cand
    return 1


@functools.partial(
    jax.jit,
    static_argnames=(
        "batch",
        "seq_local",
        "d_model",
        "head_dim",
        "uly_size",
        "uly_axis_name",
        "eps_norm1",
        "eps_qk",
        "q_scale",
        "bm",
        "sub_m",
        "weights_kn",
        "vmem_limit_bytes",
        "collective_id",
        "interpret",
    ),
)
def _run_qkv_rope_d2d_pallas(
    vlen_arr: jax.Array,
    x_pad: jax.Array,
    one_plus_sc: jax.Array,
    sh_8: jax.Array,
    w_qkv: jax.Array,
    b_4d: jax.Array,
    wq_p_arr: jax.Array,
    wk_p_arr: jax.Array,
    cos_pad: jax.Array,
    sin_pad: jax.Array,
    pair_swap: jax.Array,
    *,
    batch: int,
    seq_local: int,
    d_model: int,
    head_dim: int,
    uly_size: int,
    uly_axis_name: str,
    eps_norm1: float,
    eps_qk: float,
    q_scale: float,
    bm: int,
    sub_m: int,
    weights_kn: bool,
    vmem_limit_bytes: int,
    collective_id: int,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """JIT-compiled N-outer Pallas megakernel launcher."""
    heads = d_model // head_dim
    # Both uly_size==2 and uly_size==1 partition outputs into 2 equal head groups
    # so the weight slice per pass stays <= (5120, 2560) = 25 MiB in VMEM.
    h_part = heads // 2
    n_part = h_part * head_dim
    h_part_pad = ((h_part + 7) // 8) * 8
    seq_padded = x_pad.shape[1]
    n_m = seq_padded // bm
    bk_env = int(os.environ.get("VLLM_OMNI_TPU_MK_QKV_BK", "0") or "0")
    bk_step = _choose_bk(d_model, bk_env or None)
    n_k = d_model // bk_step
    sub_n = 256 if n_part % 256 == 0 else 128
    ep_env = int(os.environ.get("VLLM_OMNI_TPU_MK_QKV_EP_ROWS", "0") or "0")
    if ep_env > 0 and sub_m % ep_env == 0:
        ep_rows = ep_env
    elif h_part % 2 == 0 and sub_m % 128 == 0:
        ep_rows = min(128, sub_m)
    else:
        ep_rows = sub_m
    h_grp_env = int(os.environ.get("VLLM_OMNI_TPU_MK_QKV_H_GRP", "0") or "0")
    h_grp = _choose_h_grp(h_part, ep_rows, h_grp_env or None)
    prefetch_w = (
        os.environ.get("VLLM_OMNI_TPU_MK_QKV_PREFETCH_W", "0") == "1"
        and n_part % (2 * sub_n) == 0
    )
    bn_half = n_part // 2
    inv_d = 1.0 / float(d_model)
    n_stats_cols = 2 * head_dim

    def kernel(
        vlen_smem,
        x_hbm,
        sc_hbm,
        sh_hbm,
        w_hbm,
        b_hbm,
        wq_hbm,
        wk_hbm,
        cos_hbm,
        sin_hbm,
        ps_hbm,
        q_out_hbm,
        k_out_hbm,
        v_out_hbm,
        stats_out_hbm,
        x_norm_hbm,
        raw_a_hbm,
        raw_b_hbm,
        raw_c_hbm,
        ss_q_hbm,
        inv_q_hbm,
        ss_k_hbm,
        inv_k_hbm,
        sem_loc,
        sem_rsend,
        sem_rrecv,
        sem_exit,
    ) -> None:
        if uly_size > 1:
            my_part = lax.axis_index(uly_axis_name)
            half0_part = (my_part + 1) % uly_size
            bsem = pltpu.get_barrier_semaphore()
            pl.semaphore_signal(bsem, 1, device_id={uly_axis_name: half0_part})
            pl.semaphore_wait(bsem, 1)
        else:
            my_part = 1
            half0_part = 0

        vlen = vlen_smem[0]

        def _body(
            w_vmem,
            sc_v,
            sh_v,
            b_v,
            wq_p0,
            wq_p1,
            wk_p0,
            wk_p1,
            ps_v,
            stage_peer,
            stage_peer_v,
            stats_vmem,
        ) -> None:
            for rs, rd, si in (
                (sc_hbm, sc_v, 0),
                (sh_hbm, sh_v, 1),
                (b_hbm, b_v, 2),
                (ps_hbm, ps_v, 3),
                (wq_hbm.at[half0_part], wq_p0, 4),
                (wq_hbm.at[my_part], wq_p1, 5),
                (wk_hbm.at[half0_part], wk_p0, 6),
                (wk_hbm.at[my_part], wk_p1, 7),
            ):
                pltpu.make_async_copy(rs, rd, sem_loc.at[si]).start()
            for rs, rd, si in (
                (sc_hbm, sc_v, 0),
                (sh_hbm, sh_v, 1),
                (b_hbm, b_v, 2),
                (ps_hbm, ps_v, 3),
                (wq_hbm.at[half0_part], wq_p0, 4),
                (wq_hbm.at[my_part], wq_p1, 5),
                (wk_hbm.at[half0_part], wk_p0, 6),
                (wk_hbm.at[my_part], wk_p1, 7),
            ):
                pltpu.make_async_copy(rs, rd, sem_loc.at[si]).wait()

            ps_reg = ps_v[:, :]
            stats_vmem[0] = jnp.zeros((h_part_pad, n_stats_cols), dtype=jnp.float32)
            stats_vmem[1] = jnp.zeros((h_part_pad, n_stats_cols), dtype=jnp.float32)

            def _w_slice(
                proj_idx: int, part_idx: int | jax.Array, half_idx: int | None = None
            ) -> Any:
                if half_idx is None:
                    n_off = pl.multiple_of(
                        proj_idx * d_model + part_idx * n_part, n_part
                    )
                    return (
                        w_hbm.at[:, pl.ds(n_off, n_part)]
                        if weights_kn
                        else w_hbm.at[pl.ds(n_off, n_part), :]
                    )
                n_off = pl.multiple_of(
                    proj_idx * d_model + part_idx * n_part + half_idx * bn_half,
                    bn_half,
                )
                return (
                    w_hbm.at[:, pl.ds(n_off, bn_half)]
                    if weights_kn
                    else w_hbm.at[pl.ds(n_off, bn_half), :]
                )

            def _copy_w_half(
                proj_idx: int, part_idx: int | jax.Array, half_idx: int, slot: int
            ) -> Any:
                return pltpu.make_async_copy(
                    _w_slice(proj_idx, part_idx, half_idx),
                    w_vmem.at[slot],
                    sem_loc.at[slot],
                )

            w_slots = [0, 1, 2]

            def _load_w(proj_idx: int, part_idx: int | jax.Array) -> None:
                if prefetch_w:
                    _copy_w_half(proj_idx, part_idx, 0, w_slots[0]).start()
                    _copy_w_half(proj_idx, part_idx, 1, w_slots[1]).start()
                    _copy_w_half(proj_idx, part_idx, 0, w_slots[0]).wait()
                    _copy_w_half(proj_idx, part_idx, 1, w_slots[1]).wait()
                    return
                cp = pltpu.make_async_copy(
                    _w_slice(proj_idx, part_idx), w_vmem, sem_loc.at[0]
                )
                cp.start()
                cp.wait()

            def _prefetch_next_w_lo(proj_idx: int, part_idx: int | jax.Array) -> None:
                if prefetch_w:
                    _copy_w_half(proj_idx, part_idx, 0, w_slots[2]).start()

            def _finish_next_w(proj_idx: int, part_idx: int | jax.Array) -> None:
                if not prefetch_w:
                    _load_w(proj_idx, part_idx)
                    return
                lo_s, hi_s, sp_s = w_slots[0], w_slots[1], w_slots[2]
                _copy_w_half(proj_idx, part_idx, 1, lo_s).start()
                _copy_w_half(proj_idx, part_idx, 0, sp_s).wait()
                _copy_w_half(proj_idx, part_idx, 1, lo_s).wait()
                w_slots[0], w_slots[1], w_slots[2] = sp_s, lo_s, hi_s

            class _InterpretStep:
                def __init__(self, mi: Any) -> None:
                    self.index = (mi,)

            def _slice_interpret_ref(ref: Any, spec: pl.BlockSpec, mi: int) -> Any:
                if len(spec.block_shape) == 2:
                    return ref.at[pl.ds(mi * bm, bm), :]
                if len(spec.block_shape) == 3:
                    return ref.at[:, pl.ds(mi * bm, bm), :]
                raise ValueError(f"Unsupported interpret BlockSpec rank: {spec.block_shape}")

            def _run_stage(
                fn: Any,
                in_specs: list[pl.BlockSpec],
                out_specs: list[pl.BlockSpec],
                *refs: Any,
            ) -> None:
                if not interpret:
                    pltpu.emit_pipeline(
                        fn,
                        grid=(n_m,),
                        in_specs=in_specs,
                        out_specs=out_specs,
                        _explicit_indices=True,
                    )(*refs)
                    return
                n_in = len(in_specs)
                in_refs = refs[:n_in]
                out_refs = refs[n_in:]
                for mi in range(n_m):
                    sliced_in = [
                        _slice_interpret_ref(r, s, mi) for r, s in zip(in_refs, in_specs)
                    ]
                    sliced_out = [
                        _slice_interpret_ref(r, s, mi) for r, s in zip(out_refs, out_specs)
                    ]
                    fn(_InterpretStep(jnp.int32(mi)), *sliced_in, *sliced_out)

            def _dot_sub(
                a_blk: jax.Array,
                k_sl: slice,
                sn: int,
                lo_s: int = 0,
                hi_s: int = 1,
            ) -> jax.Array:
                if prefetch_w:
                    if sn < bn_half:
                        w_ref = w_vmem.at[lo_s]
                        sn_loc = sn
                    else:
                        w_ref = w_vmem.at[hi_s]
                        sn_loc = sn - bn_half
                else:
                    w_ref = w_vmem
                    sn_loc = sn
                if weights_kn:
                    return lax.dot(
                        a_blk,
                        w_ref[k_sl, sn_loc : sn_loc + sub_n],
                        preferred_element_type=jnp.float32,
                    )
                return lax.dot_general(
                    a_blk,
                    w_ref[sn_loc : sn_loc + sub_n, k_sl],
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

            def _accum_tile(
                xn_src: Any, sm: int, sn: int, lo_s: int, hi_s: int
            ) -> jax.Array:
                acc = _dot_sub(
                    xn_src[sm : sm + sub_m, 0:bk_step],
                    slice(0, bk_step),
                    sn,
                    lo_s,
                    hi_s,
                )
                for ki in range(1, n_k):
                    k_sl = slice(ki * bk_step, (ki + 1) * bk_step)
                    acc = acc + _dot_sub(
                        xn_src[sm : sm + sub_m, k_sl], k_sl, sn, lo_s, hi_s
                    )
                return acc

            def _start_d2d(
                src_buf: Any,
                proj_sem_id: int,
                slot: int | jax.Array,
                mi: jax.Array,
                out_hbm: Any,
            ) -> None:
                m_off = pl.multiple_of(mi * bm, bm)
                pltpu.make_async_remote_copy(
                    src_buf.at[slot],
                    out_hbm.at[0, my_part, :, pl.ds(m_off, bm), :],
                    sem_rsend.at[proj_sem_id, slot],
                    sem_rrecv.at[proj_sem_id, slot],
                    device_id={uly_axis_name: half0_part},
                ).start()

            def _wait_d2d_send(
                src_buf: Any, proj_sem_id: int, slot: int, out_hbm: Any
            ) -> None:
                pltpu.make_async_remote_copy(
                    src_buf.at[slot],
                    out_hbm.at[0, my_part, :, pl.ds(0, bm), :],
                    sem_rsend.at[proj_sem_id, slot],
                    sem_rrecv.at[proj_sem_id, slot],
                    device_id={uly_axis_name: half0_part},
                ).wait_send()

            def _tile_mask_rows(mi: jax.Array, m_base: int, n_rows: int) -> jax.Array:
                row_2d = (
                    pl.multiple_of(mi * bm, bm)
                    + m_base
                    + lax.broadcasted_iota(jnp.int32, (n_rows, head_dim), 0)
                )
                return row_2d < vlen

            def _tile_mask_sub(mi: jax.Array, sm: int) -> jax.Array:
                return _tile_mask_rows(mi, sm, sub_m)

            def _bias_row(proj_idx: int, part_idx: int | jax.Array) -> jax.Array:
                if uly_size > 1:
                    return jnp.where(part_idx == 0, b_v[proj_idx, 0], b_v[proj_idx, 1])
                return b_v[proj_idx, int(part_idx)]

            def _flush_stats_grp(
                half_slot: int,
                g0: int,
                col_idx: int,
                sqs_g: list[jax.Array],
                sums_g: list[jax.Array] | None = None,
            ) -> None:
                iota_col = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
                col_mask = iota_col == col_idx
                grp_sq = _pad_heads_8(sqs_g, 8)
                if sums_g is not None:
                    grp_k = _pad_heads_8(sums_g, 8)
                    stats_vmem[half_slot, g0 : g0 + 8, :128] = (
                        stats_vmem[half_slot, g0 : g0 + 8, :128] + grp_k
                    )
                cur_right = stats_vmem[half_slot, g0 : g0 + 8, 128:256]
                stats_vmem[half_slot, g0 : g0 + 8, 128:256] = jnp.where(
                    col_mask, jnp.maximum(cur_right, grp_sq), cur_right
                )

            def _rope_norm_group(
                g_idx: int,
                src_pr_ref: Any,
                src_own_ref: Any,
                inv_ref: Any,
                cos_ref: Any,
                sin_ref: Any,
                wp_p0: Any,
                wp_p1: Any,
                mi: jax.Array,
                sm: int,
                slot: int | jax.Array,
                scv: float,
                isk_flag: bool,
                d2d_stage_buf: Any,
                own_out_ref: Any,
                p0_loc_ref: Any,
            ) -> tuple[list[jax.Array], list[jax.Array], list[jax.Array], list[jax.Array]]:
                h0 = g_idx * h_grp
                p_sqs = [jnp.zeros((1, head_dim), dtype=jnp.float32) for _ in range(h_grp)]
                o_sqs = [jnp.zeros((1, head_dim), dtype=jnp.float32) for _ in range(h_grp)]
                p_sums = (
                    [jnp.zeros((1, head_dim), dtype=jnp.float32) for _ in range(h_grp)]
                    if isk_flag
                    else []
                )
                o_sums = (
                    [jnp.zeros((1, head_dim), dtype=jnp.float32) for _ in range(h_grp)]
                    if isk_flag
                    else []
                )

                for er in range(0, sub_m, ep_rows):
                    r_sl = slice(sm + er, sm + er + ep_rows)
                    inv_e = inv_ref[r_sl, :]
                    cos_e = cos_ref[r_sl, :].astype(jnp.float32)
                    sin_e = sin_ref[r_sl, :].astype(jnp.float32)
                    mask_e = _tile_mask_rows(mi, sm + er, ep_rows)
                    if h_grp == 1:
                        inv_g, cos_g, sin_g, mask_g = inv_e, cos_e, sin_e, mask_e
                    else:
                        inv_g = jnp.concatenate([inv_e] * h_grp, axis=0)
                        cos_g = jnp.concatenate([cos_e] * h_grp, axis=0)
                        sin_g = jnp.concatenate([sin_e] * h_grp, axis=0)
                        mask_g = jnp.concatenate([mask_e] * h_grp, axis=0)

                    for src_is_peer, src_ref, wp_arr, sqs_acc, sums_acc in (
                        (True, src_pr_ref, wp_p0, p_sqs, p_sums),
                        (False, src_own_ref, wp_p1, o_sqs, o_sums),
                    ):
                        if h_grp == 1:
                            col_sl = slice(h0 * head_dim, (h0 + 1) * head_dim)
                            x_raw = src_ref[r_sl, col_sl].astype(jnp.float32)
                            w_raw = _broadcast_1_to_m(
                                wp_arr[0:1, col_sl].astype(jnp.float32), ep_rows
                            )
                        else:
                            xs = [
                                src_ref[
                                    r_sl, (h0 + i) * head_dim : (h0 + i + 1) * head_dim
                                ].astype(jnp.float32)
                                for i in range(h_grp)
                            ]
                            ws = [
                                _broadcast_1_to_m(
                                    wp_arr[
                                        0:1, (h0 + i) * head_dim : (h0 + i + 1) * head_dim
                                    ].astype(jnp.float32),
                                    ep_rows,
                                )
                                for i in range(h_grp)
                            ]
                            x_raw = jnp.concatenate(xs, axis=0)
                            w_raw = jnp.concatenate(ws, axis=0)
                        xn = ((x_raw * inv_g) * w_raw).astype(jnp.bfloat16)
                        rot = lax.dot_general(
                            xn,
                            ps_reg,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        of32 = xn.astype(jnp.float32) * cos_g + rot * sin_g
                        if scv != 1.0:
                            of32 = of32 * scv
                        obf = of32.astype(jnp.bfloat16)
                        xm = jnp.where(mask_g, obf.astype(jnp.float32), 0.0)
                        sq_g = _vpu_row_sum(xm * xm, h_grp * ep_rows, head_dim)
                        for i in range(h_grp):
                            r0, r1 = i * ep_rows, (i + 1) * ep_rows
                            if src_is_peer:
                                if uly_size > 1:
                                    d2d_stage_buf[slot, h0 + i, r_sl, :] = obf[r0:r1, :]
                                else:
                                    p0_loc_ref[h0 + i, r_sl, :] = obf[r0:r1, :]
                            else:
                                own_out_ref[h0 + i, r_sl, :] = obf[r0:r1, :]
                            sqs_acc[i] = jnp.maximum(
                                sqs_acc[i], jnp.max(sq_g[r0:r1, :], axis=0, keepdims=True)
                            )
                            if isk_flag:
                                sums_acc[i] = sums_acc[i] + jnp.sum(
                                    xm[r0:r1, :], axis=0, keepdims=True
                                )
                return p_sqs, p_sums, o_sqs, o_sums

            heads_per_sub = sub_n // head_dim
            n_sn = n_part // sub_n
            n_g = h_part // h_grp

            # ---- PASS 0: LN1 + AdaLN1 (x_norm_hbm) + Q0 (raw_a_hbm, ss_q_hbm) ----
            _load_w(0, half0_part)
            p0_lo, p0_hi = w_slots[0], w_slots[1]

            def _p0(step: Any, x_ref: Any, xn_out_ref: Any, q_pr_ref: Any, ss_q_ref: Any) -> None:
                del step
                ln_rows = min(64, sub_m)
                for sm in range(0, bm, sub_m):
                    for lr in range(0, sub_m, ln_rows):
                        r0, r1 = sm + lr, sm + lr + ln_rows
                        s_acc = jnp.zeros((ln_rows, head_dim), dtype=jnp.float32)
                        sq_acc = jnp.zeros((ln_rows, head_dim), dtype=jnp.float32)
                        for ci in range(d_model // head_dim):
                            c0, c1 = ci * head_dim, (ci + 1) * head_dim
                            xc = x_ref[r0:r1, c0:c1].astype(jnp.float32)
                            s_acc = s_acc + xc
                            sq_acc = sq_acc + xc * xc
                        mean = _vpu_row_sum(s_acc, ln_rows, head_dim) * inv_d
                        msq = _vpu_row_sum(sq_acc, ln_rows, head_dim) * inv_d
                        inv_std = lax.rsqrt(jnp.maximum(msq - mean * mean, 0.0) + eps_norm1)
                        for ci in range(d_model // head_dim):
                            c0, c1 = ci * head_dim, (ci + 1) * head_dim
                            xc = x_ref[r0:r1, c0:c1].astype(jnp.float32)
                            yn = ((xc - mean) * inv_std).astype(jnp.bfloat16)
                            xn_out_ref[r0:r1, c0:c1] = (
                                yn * jnp.broadcast_to(sc_v[0:1, c0:c1], (ln_rows, head_dim))
                                + jnp.broadcast_to(sh_v[0:1, c0:c1], (ln_rows, head_dim))
                            )

                b_p = _bias_row(0, half0_part)
                for sm in range(0, bm, sub_m):
                    sq = jnp.zeros((sub_m, head_dim), dtype=jnp.float32)
                    for sn in range(0, n_part, sub_n):
                        acc = _accum_tile(xn_out_ref, sm, sn, p0_lo, p0_hi)
                        val_bf = acc.astype(jnp.bfloat16) + jnp.broadcast_to(
                            b_p[0:1, sn : sn + sub_n], (sub_m, sub_n)
                        )
                        q_pr_ref[sm : sm + sub_m, sn : sn + sub_n] = val_bf
                        for hi in range(heads_per_sub):
                            v32 = val_bf[:, hi * head_dim : (hi + 1) * head_dim].astype(
                                jnp.float32
                            )
                            sq = sq + v32 * v32
                    ss_q_ref[sm : sm + sub_m, :] = sq

            _prefetch_next_w_lo(0, my_part)
            _run_stage(
                _p0,
                [pl.BlockSpec((bm, d_model), lambda mi: (mi, 0))],
                [
                    pl.BlockSpec((bm, d_model), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                ],
                x_hbm.at[0],
                x_norm_hbm,
                raw_a_hbm,
                ss_q_hbm,
            )

            # ---- PASS 1: Q1 (raw_b_hbm) + inv_rms_q (inv_q_hbm) ----
            _finish_next_w(0, my_part)
            p1_lo, p1_hi = w_slots[0], w_slots[1]

            def _p1(step: Any, xn_ref: Any, ss_q_ref: Any, q_own_ref: Any, inv_q_ref: Any) -> None:
                del step
                b_o = _bias_row(0, my_part)
                for sm in range(0, bm, sub_m):
                    sq = ss_q_ref[sm : sm + sub_m, :]
                    for sn in range(0, n_part, sub_n):
                        acc = _accum_tile(xn_ref, sm, sn, p1_lo, p1_hi)
                        val_bf = acc.astype(jnp.bfloat16) + jnp.broadcast_to(
                            b_o[0:1, sn : sn + sub_n], (sub_m, sub_n)
                        )
                        q_own_ref[sm : sm + sub_m, sn : sn + sub_n] = val_bf
                        for hi in range(heads_per_sub):
                            v32 = val_bf[:, hi * head_dim : (hi + 1) * head_dim].astype(
                                jnp.float32
                            )
                            sq = sq + v32 * v32
                    inv_q_ref[sm : sm + sub_m, :] = lax.rsqrt(
                        _vpu_row_sum(sq, sub_m, head_dim) * inv_d + eps_qk
                    )

            _prefetch_next_w_lo(1, half0_part)
            _run_stage(
                _p1,
                [
                    pl.BlockSpec((bm, d_model), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                ],
                [
                    pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                ],
                x_norm_hbm,
                ss_q_hbm,
                raw_b_hbm,
                inv_q_hbm,
            )

            # ---- PASS 2: K0 matmul (raw_c_hbm, ss_k_hbm) + Q norm/RoPE/stats/D2D ----
            _finish_next_w(1, half0_part)
            p2_lo, p2_hi = w_slots[0], w_slots[1]

            def _p2(
                step: Any,
                xn_ref: Any,
                q_pr_ref: Any,
                q_own_ref: Any,
                inv_q_ref: Any,
                cos_ref: Any,
                sin_ref: Any,
                k_pr_out_ref: Any,
                ss_k_ref: Any,
                q_own_out_ref: Any,
                q_p0_loc_ref: Any = None,
            ) -> None:
                mi = step.index[0]
                slot = mi & 1
                if uly_size > 1:
                    lax.cond(
                        mi >= 2,
                        lambda: _wait_d2d_send(stage_peer, 1, slot, q_out_hbm),
                        lambda: None,
                    )
                b_p = _bias_row(1, half0_part)
                for sm in range(0, bm, sub_m):
                    sq_k = jnp.zeros((sub_m, head_dim), dtype=jnp.float32)
                    p_sqs_g: list[jax.Array] = []
                    o_sqs_g: list[jax.Array] = []
                    g0_q = 0
                    for step_i in range(max(n_sn, n_g)):
                        if step_i < n_sn:
                            sn = step_i * sub_n
                            acc = _accum_tile(xn_ref, sm, sn, p2_lo, p2_hi)
                            val_bf = acc.astype(jnp.bfloat16) + jnp.broadcast_to(
                                b_p[0:1, sn : sn + sub_n], (sub_m, sub_n)
                            )
                            k_pr_out_ref[sm : sm + sub_m, sn : sn + sub_n] = val_bf
                            for hi in range(heads_per_sub):
                                v32 = val_bf[:, hi * head_dim : (hi + 1) * head_dim].astype(
                                    jnp.float32
                                )
                                sq_k = sq_k + v32 * v32
                        if step_i < n_g:
                            psq, _, osq, _ = _rope_norm_group(
                                step_i,
                                q_pr_ref,
                                q_own_ref,
                                inv_q_ref,
                                cos_ref,
                                sin_ref,
                                wq_p0,
                                wq_p1,
                                mi,
                                sm,
                                slot,
                                q_scale,
                                False,
                                stage_peer,
                                q_own_out_ref,
                                q_p0_loc_ref,
                            )
                            p_sqs_g.extend(psq)
                            o_sqs_g.extend(osq)
                            if len(p_sqs_g) == 8 or step_i == n_g - 1:
                                _flush_stats_grp(0, g0_q, 0, p_sqs_g)
                                _flush_stats_grp(1, g0_q, 0, o_sqs_g)
                                g0_q += len(p_sqs_g)
                                p_sqs_g.clear()
                                o_sqs_g.clear()
                    ss_k_ref[sm : sm + sub_m, :] = sq_k
                if uly_size > 1:
                    _start_d2d(stage_peer, 1, slot, mi, q_out_hbm)

            p2_in_specs = [
                pl.BlockSpec((bm, d_model), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
            ]
            p2_out_base = [
                pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                pl.BlockSpec((h_part, bm, head_dim), lambda mi: (0, mi, 0)),
            ]
            _prefetch_next_w_lo(1, my_part)
            if uly_size > 1:
                _run_stage(
                    lambda step, xn, qp, qo, iq, cr, sr, kpo, ssk, qoo: _p2(
                        step, xn, qp, qo, iq, cr, sr, kpo, ssk, qoo
                    ),
                    p2_in_specs,
                    p2_out_base,
                    x_norm_hbm,
                    raw_a_hbm,
                    raw_b_hbm,
                    inv_q_hbm,
                    cos_hbm.at[0],
                    sin_hbm.at[0],
                    raw_c_hbm,
                    ss_k_hbm,
                    q_out_hbm.at[0, my_part],
                )
                for slot in range(min(2, n_m)):
                    _wait_d2d_send(stage_peer, 1, slot, q_out_hbm)
            else:
                _run_stage(
                    _p2,
                    p2_in_specs,
                    [*p2_out_base, pl.BlockSpec((h_part, bm, head_dim), lambda mi: (0, mi, 0))],
                    x_norm_hbm,
                    raw_a_hbm,
                    raw_b_hbm,
                    inv_q_hbm,
                    cos_hbm.at[0],
                    sin_hbm.at[0],
                    raw_c_hbm,
                    ss_k_hbm,
                    q_out_hbm.at[0, 1],
                    q_out_hbm.at[0, 0],
                )

            # ---- PASS 3: K1 (reuses raw_a_hbm for k_own_raw) + inv_rms_k (inv_k_hbm) ----
            _finish_next_w(1, my_part)
            p3_lo, p3_hi = w_slots[0], w_slots[1]

            def _p3(step: Any, xn_ref: Any, ss_k_ref: Any, k_own_ref: Any, inv_k_ref: Any) -> None:
                del step
                b_o = _bias_row(1, my_part)
                for sm in range(0, bm, sub_m):
                    sq = ss_k_ref[sm : sm + sub_m, :]
                    for sn in range(0, n_part, sub_n):
                        acc = _accum_tile(xn_ref, sm, sn, p3_lo, p3_hi)
                        val_bf = acc.astype(jnp.bfloat16) + jnp.broadcast_to(
                            b_o[0:1, sn : sn + sub_n], (sub_m, sub_n)
                        )
                        k_own_ref[sm : sm + sub_m, sn : sn + sub_n] = val_bf
                        for hi in range(heads_per_sub):
                            v32 = val_bf[:, hi * head_dim : (hi + 1) * head_dim].astype(
                                jnp.float32
                            )
                            sq = sq + v32 * v32
                    inv_k_ref[sm : sm + sub_m, :] = lax.rsqrt(
                        _vpu_row_sum(sq, sub_m, head_dim) * inv_d + eps_qk
                    )

            _prefetch_next_w_lo(2, half0_part)
            _run_stage(
                _p3,
                [
                    pl.BlockSpec((bm, d_model), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                ],
                [
                    pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                ],
                x_norm_hbm,
                ss_k_hbm,
                raw_a_hbm,
                inv_k_hbm,
            )

            # ---- PASS 4: V0 matmul (stage_peer_v/D2D) + K norm/RoPE/stats/D2D ----
            _finish_next_w(2, half0_part)
            p4_lo, p4_hi = w_slots[0], w_slots[1]

            def _wait_kv_d2d_sends(slot: int | jax.Array) -> None:
                _wait_d2d_send(stage_peer, 2, slot, k_out_hbm)
                _wait_d2d_send(stage_peer_v, 0, slot, v_out_hbm)

            def _p4(
                step: Any,
                xn_ref: Any,
                k_pr_ref: Any,
                k_own_ref: Any,
                inv_k_ref: Any,
                cos_ref: Any,
                sin_ref: Any,
                k_own_out_ref: Any,
                k_p0_loc_ref: Any = None,
                v0_loc_ref: Any = None,
            ) -> None:
                mi = step.index[0]
                slot = mi & 1
                if uly_size > 1:
                    lax.cond(
                        mi >= 2,
                        lambda: _wait_kv_d2d_sends(slot),
                        lambda: None,
                    )
                b_v0 = _bias_row(2, half0_part)
                for sm in range(0, bm, sub_m):
                    ms = _tile_mask_sub(mi, sm)
                    v_maxs_g: list[jax.Array] = []
                    g0_v = 0
                    p_sqs_g: list[jax.Array] = []
                    p_sums_g: list[jax.Array] = []
                    o_sqs_g: list[jax.Array] = []
                    o_sums_g: list[jax.Array] = []
                    g0_k = 0
                    for step_i in range(max(n_sn, n_g)):
                        if step_i < n_sn:
                            sn = step_i * sub_n
                            hb = sn // head_dim
                            acc = _accum_tile(xn_ref, sm, sn, p4_lo, p4_hi)
                            val_bf = acc.astype(jnp.bfloat16) + jnp.broadcast_to(
                                b_v0[0:1, sn : sn + sub_n], (sub_m, sub_n)
                            )
                            for hi in range(heads_per_sub):
                                vh = val_bf[:, hi * head_dim : (hi + 1) * head_dim]
                                if uly_size > 1:
                                    stage_peer_v[slot, hb + hi, sm : sm + sub_m, :] = vh
                                else:
                                    v0_loc_ref[hb + hi, sm : sm + sub_m, :] = vh
                                cm = jnp.max(
                                    jnp.where(ms, jnp.abs(vh.astype(jnp.float32)), 0.0),
                                    axis=0,
                                    keepdims=True,
                                )
                                v_maxs_g.append(
                                    jnp.broadcast_to(
                                        jnp.max(cm, axis=1, keepdims=True), (1, head_dim)
                                    )
                                )
                            if len(v_maxs_g) == 8 or step_i == n_sn - 1:
                                _flush_stats_grp(0, g0_v, 2, v_maxs_g)
                                g0_v += len(v_maxs_g)
                                v_maxs_g.clear()
                        if step_i < n_g:
                            psq, psm, osq, osm = _rope_norm_group(
                                step_i,
                                k_pr_ref,
                                k_own_ref,
                                inv_k_ref,
                                cos_ref,
                                sin_ref,
                                wk_p0,
                                wk_p1,
                                mi,
                                sm,
                                slot,
                                1.0,
                                True,
                                stage_peer,
                                k_own_out_ref,
                                k_p0_loc_ref,
                            )
                            p_sqs_g.extend(psq)
                            p_sums_g.extend(psm)
                            o_sqs_g.extend(osq)
                            o_sums_g.extend(osm)
                            if len(p_sqs_g) == 8 or step_i == n_g - 1:
                                _flush_stats_grp(0, g0_k, 1, p_sqs_g, p_sums_g)
                                _flush_stats_grp(1, g0_k, 1, o_sqs_g, o_sums_g)
                                g0_k += len(p_sqs_g)
                                p_sqs_g.clear()
                                p_sums_g.clear()
                                o_sqs_g.clear()
                                o_sums_g.clear()
                if uly_size > 1:
                    _start_d2d(stage_peer, 2, slot, mi, k_out_hbm)
                    _start_d2d(stage_peer_v, 0, slot, mi, v_out_hbm)

            p4_in_specs = [
                pl.BlockSpec((bm, d_model), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
            ]
            p4_out_spec = pl.BlockSpec((h_part, bm, head_dim), lambda mi: (0, mi, 0))
            _prefetch_next_w_lo(2, my_part)
            if uly_size > 1:
                _run_stage(
                    lambda step, xn, kp, ko, ik, cr, sr, koo: _p4(
                        step, xn, kp, ko, ik, cr, sr, koo
                    ),
                    p4_in_specs,
                    [p4_out_spec],
                    x_norm_hbm,
                    raw_c_hbm,
                    raw_a_hbm,
                    inv_k_hbm,
                    cos_hbm.at[0],
                    sin_hbm.at[0],
                    k_out_hbm.at[0, my_part],
                )
                for slot in range(min(2, n_m)):
                    _wait_kv_d2d_sends(slot)
            else:
                _run_stage(
                    _p4,
                    p4_in_specs,
                    [p4_out_spec, p4_out_spec, p4_out_spec],
                    x_norm_hbm,
                    raw_c_hbm,
                    raw_a_hbm,
                    inv_k_hbm,
                    cos_hbm.at[0],
                    sin_hbm.at[0],
                    k_out_hbm.at[0, 1],
                    k_out_hbm.at[0, 0],
                    v_out_hbm.at[0, 0],
                )

            # ---- PASS 5: V1 (own) ----
            _finish_next_w(2, my_part)
            p5_lo, p5_hi = w_slots[0], w_slots[1]

            def _p5(step: Any, xn_ref: Any, v_out_ref: Any) -> None:
                mi = step.index[0]
                b_o = _bias_row(2, my_part)
                for sm in range(0, bm, sub_m):
                    ms = _tile_mask_sub(mi, sm)
                    v_maxs_g: list[jax.Array] = []
                    g0_v = 0
                    for step_i in range(n_sn):
                        sn = step_i * sub_n
                        hb = sn // head_dim
                        acc = _accum_tile(xn_ref, sm, sn, p5_lo, p5_hi)
                        val_bf = acc.astype(jnp.bfloat16) + jnp.broadcast_to(
                            b_o[0:1, sn : sn + sub_n], (sub_m, sub_n)
                        )
                        for hi in range(heads_per_sub):
                            vh = val_bf[:, hi * head_dim : (hi + 1) * head_dim]
                            v_out_ref[hb + hi, sm : sm + sub_m, :] = vh
                            cm = jnp.max(
                                jnp.where(ms, jnp.abs(vh.astype(jnp.float32)), 0.0),
                                axis=0,
                                keepdims=True,
                            )
                            v_maxs_g.append(
                                jnp.broadcast_to(
                                    jnp.max(cm, axis=1, keepdims=True), (1, head_dim)
                                )
                            )
                        if len(v_maxs_g) == 8 or step_i == n_sn - 1:
                            _flush_stats_grp(1, g0_v, 2, v_maxs_g)
                            g0_v += len(v_maxs_g)
                            v_maxs_g.clear()

            _run_stage(
                _p5,
                [pl.BlockSpec((bm, d_model), lambda mi: (mi, 0))],
                [pl.BlockSpec((h_part, bm, head_dim), lambda mi: (0, mi, 0))],
                x_norm_hbm,
                v_out_hbm.at[0, my_part],
            )

            if uly_size > 1:
                cp_sr = pltpu.make_async_remote_copy(
                    stats_vmem.at[0],
                    stats_out_hbm.at[0, my_part],
                    sem_rsend.at[3, 0],
                    sem_rrecv.at[3, 0],
                    device_id={uly_axis_name: half0_part},
                )
                cp_sl = pltpu.make_async_copy(
                    stats_vmem.at[1], stats_out_hbm.at[0, my_part], sem_loc.at[0]
                )
                cp_sr.start()
                cp_sl.start()
                cp_sl.wait()
                cp_sr.wait_send()
                cp_sr.wait_recv()

                def _wr_pair(p_i: Any, _: Any) -> None:
                    for sid, sbuf, oh in (
                        (0, stage_peer_v, v_out_hbm),
                        (1, stage_peer, q_out_hbm),
                        (2, stage_peer, k_out_hbm),
                    ):
                        for slot in range(2):
                            pltpu.make_async_remote_copy(
                                sbuf.at[slot],
                                oh.at[0, my_part, :, pl.ds(0, bm), :],
                                sem_rsend.at[sid, slot],
                                sem_rrecv.at[sid, slot],
                                device_id={uly_axis_name: half0_part},
                            ).wait_recv()
                    return None

                if n_m >= 2:
                    lax.fori_loop(0, n_m // 2, _wr_pair, None)
                if n_m % 2 == 1:
                    for sid, sbuf, oh in (
                        (0, stage_peer_v, v_out_hbm),
                        (1, stage_peer, q_out_hbm),
                        (2, stage_peer, k_out_hbm),
                    ):
                        pltpu.make_async_remote_copy(
                            sbuf.at[0],
                            oh.at[0, my_part, :, pl.ds(0, bm), :],
                            sem_rsend.at[sid, 0],
                            sem_rrecv.at[sid, 0],
                            device_id={uly_axis_name: half0_part},
                        ).wait_recv()
            else:
                cp_s0 = pltpu.make_async_copy(
                    stats_vmem.at[0], stats_out_hbm.at[0, 0], sem_loc.at[0]
                )
                cp_s1 = pltpu.make_async_copy(
                    stats_vmem.at[1], stats_out_hbm.at[0, 1], sem_loc.at[1]
                )
                cp_s0.start()
                cp_s1.start()
                cp_s0.wait()
                cp_s1.wait()

        if prefetch_w:
            w_vmem_shape = (3, d_model, bn_half) if weights_kn else (3, bn_half, d_model)
        else:
            w_vmem_shape = (d_model, n_part) if weights_kn else (n_part, d_model)
        stage_shape = (2, h_part, bm, head_dim) if uly_size > 1 else (1, 1, 8, head_dim)
        pl.run_scoped(
            _body,
            pltpu.VMEM(w_vmem_shape, jnp.bfloat16),
            pltpu.VMEM((8, d_model), jnp.bfloat16),
            pltpu.VMEM((8, d_model), jnp.bfloat16),
            pltpu.VMEM((3, 2, 8, n_part), jnp.bfloat16),
            pltpu.VMEM((8, n_part), jnp.bfloat16),
            pltpu.VMEM((8, n_part), jnp.bfloat16),
            pltpu.VMEM((8, n_part), jnp.bfloat16),
            pltpu.VMEM((8, n_part), jnp.bfloat16),
            pltpu.VMEM((head_dim, head_dim), jnp.bfloat16),
            pltpu.VMEM(stage_shape, jnp.bfloat16),
            pltpu.VMEM(stage_shape, jnp.bfloat16),
            pltpu.VMEM((2, h_part_pad, n_stats_cols), jnp.float32),
        )
        if uly_size > 1:
            pl.semaphore_signal(sem_exit, 1, device_id={uly_axis_name: half0_part})
            pl.semaphore_wait(sem_exit, 1)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    out_qkv_shape = jax.ShapeDtypeStruct(
        (batch, 2, h_part, seq_padded, head_dim), jnp.bfloat16
    )
    out_st_shape = jax.ShapeDtypeStruct(
        (batch, 2, h_part_pad, n_stats_cols), jnp.float32
    )
    eff_vmem_bytes = (
        max(vmem_limit_bytes, 58 * 1024 * 1024) if prefetch_w else vmem_limit_bytes
    )
    compiler_params = pltpu.CompilerParams(
        collective_id=collective_id if uly_size > 1 else None,
        vmem_limit_bytes=None if interpret else eff_vmem_bytes,
        disable_bounds_checks=True,
        skip_device_barrier=True,
        flags={"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True} if not interpret else {},
    )
    q_u, k_u, v_u, st_u, *_ = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[hbm] * 10,
            out_specs=[hbm] * 12,
            scratch_shapes=[
                pltpu.SemaphoreType.DMA((8,)),
                pltpu.SemaphoreType.DMA((4, 2)),
                pltpu.SemaphoreType.DMA((4, 2)),
                pltpu.SemaphoreType.REGULAR,
            ],
        ),
        out_shape=(
            out_qkv_shape,
            out_qkv_shape,
            out_qkv_shape,
            out_st_shape,
            jax.ShapeDtypeStruct((seq_padded, d_model), jnp.bfloat16),
            jax.ShapeDtypeStruct((seq_padded, n_part), jnp.bfloat16),
            jax.ShapeDtypeStruct((seq_padded, n_part), jnp.bfloat16),
            jax.ShapeDtypeStruct((seq_padded, n_part), jnp.bfloat16),
            jax.ShapeDtypeStruct((seq_padded, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((seq_padded, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((seq_padded, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((seq_padded, head_dim), jnp.float32),
        ),
        compiler_params=compiler_params,
        interpret=interpret,
    )(
        vlen_arr,
        x_pad,
        one_plus_sc,
        sh_8,
        w_qkv,
        b_4d,
        wq_p_arr,
        wk_p_arr,
        cos_pad,
        sin_pad,
        pair_swap,
    )
    if seq_padded != seq_local:
        q_u = q_u[:, :, :, :seq_local, :]
        k_u = k_u[:, :, :, :seq_local, :]
        v_u = v_u[:, :, :, :seq_local, :]
    q_out = q_u.reshape(batch, heads, seq_local, head_dim)
    k_out = k_u.reshape(batch, heads, seq_local, head_dim)
    v_out = v_u.reshape(batch, heads, seq_local, head_dim)
    st_out = st_u[:, :, :h_part, :].reshape(batch, heads, n_stats_cols)
    return q_out, k_out, v_out, st_out


def qkv_rope_d2d_jax(
    x: jax.Array,
    scale_msa: jax.Array,
    shift_msa: jax.Array,
    w_qkv: jax.Array,
    b_qkv: jax.Array,
    wq_norm: jax.Array,
    wk_norm: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    valid_local_len: jax.Array,
    *,
    eps_norm1: float = 1e-6,
    eps_qk: float = 1e-6,
    head_dim: int = 128,
    uly_size: int = 2,
    uly_axis_name: str = "uly",
    q_scale: float | None = None,
    prescale: bool = True,
    block_rows: int = DEFAULT_BLOCK_ROWS,
    m_sub: int = DEFAULT_M_SUB,
    k_chunk: int = DEFAULT_K_CHUNK,
    n_sub: int = DEFAULT_N_SUB,
    weight_layout: str = "auto",
    weights_kn: bool | None = None,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    collective_id: int = 0,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run fused LN1+AdaLN1+to_qkv+QKNorm+RoPE+stats+D2D A2A on one shard."""
    del k_chunk, n_sub  # Derived directly per d_model / head_dim in N-outer path.
    batch, seq_local, d_model = x.shape
    if head_dim != 128 or d_model % head_dim != 0:
        raise ValueError(f"Expected head_dim=128 dividing d_model={d_model}")
    heads = d_model // head_dim
    if uly_size not in (1, 2) or heads % 2 != 0:
        raise ValueError(f"Expected uly_size in (1, 2) and even heads, got {uly_size}, {heads}")
    if batch != 1:
        raise ValueError(f"Expected batch=1, got {batch}")

    eff_bm = block_rows
    if seq_local < eff_bm or seq_local % eff_bm != 0:
        eff_bm = 256 if (seq_local >= 256 and seq_local % 256 == 0) else min(block_rows, 256)
    eff_sub_m = min(m_sub, eff_bm)
    if eff_bm % eff_sub_m != 0:
        eff_sub_m = eff_bm

    pad_rows = (-seq_local) % eff_bm
    if pad_rows > 0:
        x_pad = jnp.pad(x, ((0, 0), (0, pad_rows), (0, 0)))
        cos_pad = jnp.pad(cos, ((0, 0), (0, pad_rows), (0, 0)))
        sin_pad = jnp.pad(sin, ((0, 0), (0, pad_rows), (0, 0)))
    else:
        x_pad, cos_pad, sin_pad = x, cos, sin

    if weights_kn is None:
        if weight_layout == "kn" or w_qkv.shape == (d_model, 3 * d_model):
            weights_kn = True
        elif weight_layout == "nk" or w_qkv.shape == (3 * d_model, d_model):
            weights_kn = False
        else:
            raise ValueError(f"Unexpected w_qkv shape {w_qkv.shape} for d_model={d_model}")

    eff_q_scale = (
        q_scale
        if q_scale is not None
        else ((1.0 / math.sqrt(head_dim)) * LOG2_E if prescale else 1.0)
    )

    h_part = heads // 2
    n_part = h_part * head_dim
    one_plus_sc = jnp.broadcast_to(
        (1.0 + scale_msa.reshape(d_model).astype(jnp.float32)).astype(jnp.bfloat16)[None, :],
        (8, d_model),
    )
    sh_8 = jnp.broadcast_to(
        shift_msa.reshape(d_model).astype(jnp.bfloat16)[None, :], (8, d_model)
    )
    b_4d = jnp.broadcast_to(
        b_qkv.reshape(3, 2, 1, n_part).astype(jnp.bfloat16), (3, 2, 8, n_part)
    )
    wq_p_arr = jnp.broadcast_to(wq_norm.reshape(2, 1, n_part), (2, 8, n_part))
    wk_p_arr = jnp.broadcast_to(wk_norm.reshape(2, 1, n_part), (2, 8, n_part))
    pair_swap = jnp.asarray(_pair_swap_np(head_dim), dtype=jnp.bfloat16)
    vlen_arr = jnp.atleast_1d(valid_local_len).astype(jnp.int32)

    return _run_qkv_rope_d2d_pallas(
        vlen_arr,
        x_pad,
        one_plus_sc,
        sh_8,
        w_qkv,
        b_4d,
        wq_p_arr,
        wk_p_arr,
        cos_pad,
        sin_pad,
        pair_swap,
        batch=batch,
        seq_local=seq_local,
        d_model=d_model,
        head_dim=head_dim,
        uly_size=uly_size,
        uly_axis_name=uly_axis_name,
        eps_norm1=float(eps_norm1),
        eps_qk=float(eps_qk),
        q_scale=float(eff_q_scale),
        bm=eff_bm,
        sub_m=eff_sub_m,
        weights_kn=bool(weights_kn),
        vmem_limit_bytes=int(vmem_limit_bytes),
        collective_id=int(collective_id),
        interpret=bool(interpret),
    )


@functools.cache
def get_qkv_rope_d2d_op(
    outer_size: int,
    ring_size: int,
    uly_size: int,
    *,
    head_dim: int = 128,
    prescale: bool = True,
    block_rows: int = DEFAULT_BLOCK_ROWS,
    m_sub: int = DEFAULT_M_SUB,
    k_chunk: int = DEFAULT_K_CHUNK,
    n_sub: int = DEFAULT_N_SUB,
    weight_layout: str = "auto",
    weights_kn: bool = False,
) -> Any:
    """Build cached ``torch.tpu.pallas.jax_op`` for Track C fused QKV+RoPE+D2D."""
    from torch.tpu import pallas

    mesh = pallas.get_pallas_mesh(
        axis_names=("batch", "ring", "uly"),
        mesh_shape=(outer_size, ring_size, uly_size),
    )
    spec_3d = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_1d = PartitionSpec("batch", "ring", "uly", None)
    spec_rep = PartitionSpec()

    def _fn(
        x: jax.Array,
        scale_msa: jax.Array,
        shift_msa: jax.Array,
        w_qkv: jax.Array,
        b_qkv: jax.Array,
        wq_norm: jax.Array,
        wk_norm: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        valid_local_len: jax.Array,
        eps_norm1: float,
        eps_qk: float,
        q_scale: float,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        def _body(
            x_s: jax.Array,
            sc_s: jax.Array,
            sh_s: jax.Array,
            w_s: jax.Array,
            b_s: jax.Array,
            wq_s: jax.Array,
            wk_s: jax.Array,
            cos_s: jax.Array,
            sin_s: jax.Array,
            vl_s: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            q_u, k_u, v_u, st_u = qkv_rope_d2d_jax(
                x_s[0, 0, 0],
                sc_s[0, 0, 0],
                sh_s[0, 0, 0],
                w_s,
                b_s,
                wq_s,
                wk_s,
                cos_s[0, 0, 0],
                sin_s[0, 0, 0],
                vl_s[0, 0, 0],
                eps_norm1=eps_norm1,
                eps_qk=eps_qk,
                head_dim=head_dim,
                uly_size=uly_size,
                uly_axis_name="uly",
                q_scale=q_scale,
                prescale=prescale,
                block_rows=block_rows,
                m_sub=m_sub,
                k_chunk=k_chunk,
                n_sub=n_sub,
                weight_layout=weight_layout,
                weights_kn=weights_kn,
            )
            return (
                q_u[None, None, None],
                k_u[None, None, None],
                v_u[None, None, None],
                st_u[None, None, None],
            )

        return jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(
                spec_3d,
                spec_3d,
                spec_3d,
                spec_rep,
                spec_rep,
                spec_rep,
                spec_rep,
                spec_3d,
                spec_3d,
                spec_1d,
            ),
            out_specs=(
                PartitionSpec("batch", "ring", "uly", None, None, None, None),
                PartitionSpec("batch", "ring", "uly", None, None, None, None),
                PartitionSpec("batch", "ring", "uly", None, None, None, None),
                PartitionSpec("batch", "ring", "uly", None, None, None),
            ),
            check_vma=False,
        )(
            x,
            scale_msa,
            shift_msa,
            w_qkv,
            b_qkv,
            wq_norm,
            wk_norm,
            cos,
            sin,
            valid_local_len,
        )

    name = (
        f"pallas::wan_mk_qkv_d2d_no_{outer_size}_{ring_size}_{uly_size}"
        f"_{head_dim}_{block_rows}_{m_sub}_{'kn' if weights_kn else 'nk'}"
        f"_{'ps' if prescale else 'ns'}"
    )
    op = pallas.jax_op(
        name,
        _fn,
        mesh=mesh,
        input_partition_specs=(
            spec_3d,
            spec_3d,
            spec_3d,
            spec_rep,
            spec_rep,
            spec_rep,
            spec_rep,
            spec_3d,
            spec_3d,
            spec_1d,
            None,
            None,
            None,
        ),
        output_partition_specs=(
            PartitionSpec("batch", "ring", "uly", None, None, None, None),
            PartitionSpec("batch", "ring", "uly", None, None, None, None),
            PartitionSpec("batch", "ring", "uly", None, None, None, None),
            PartitionSpec("batch", "ring", "uly", None, None, None),
        ),
    )

    def _fake(
        x: Any,
        scale_msa: Any,
        shift_msa: Any,
        w_qkv: Any,
        b_qkv: Any,
        wq_norm: Any,
        wk_norm: Any,
        cos: Any,
        sin: Any,
        valid_local_len: Any,
        eps_norm1: float,
        eps_qk: float,
        q_scale: float,
    ) -> tuple[Any, Any, Any, Any]:
        del (
            scale_msa,
            shift_msa,
            w_qkv,
            b_qkv,
            wq_norm,
            wk_norm,
            cos,
            sin,
            valid_local_len,
            eps_norm1,
            eps_qk,
            q_scale,
        )
        import torch

        m0, m1, m2, batch, seq_local, d_model = x.shape
        heads = d_model // head_dim
        q = x.new_empty((m0, m1, m2, batch, heads, seq_local, head_dim))
        k = x.new_empty((m0, m1, m2, batch, heads, seq_local, head_dim))
        v = x.new_empty((m0, m1, m2, batch, heads, seq_local, head_dim))
        st = x.new_empty((m0, m1, m2, batch, heads, 2 * head_dim), dtype=torch.float32)
        return q, k, v, st

    op.register_fake(_fake)
    return op


def _init_mk_logger() -> logging.Logger:
    try:
        from vllm_torchtpu.logger import init_logger  # type: ignore[import-not-found]

        return init_logger(__name__)
    except ImportError:
        return logging.getLogger(__name__)


_logger = _init_mk_logger()

WAN_MK_QKV_ENV = "VLLM_OMNI_TPU_WAN_MK_QKV"
WAN_MK_QKV_BLOCK_ROWS_ENV = "VLLM_OMNI_TPU_WAN_MK_QKV_BLOCK_ROWS"
WAN_MK_QKV_K_CHUNK_ENV = "VLLM_OMNI_TPU_WAN_MK_QKV_K_CHUNK"
WAN_MK_QKV_N_SUB_ENV = "VLLM_OMNI_TPU_WAN_MK_QKV_N_SUB"
WAN_MK_QKV_M_SUB_ENV = "VLLM_OMNI_TPU_WAN_MK_QKV_M_SUB"
WAN_MK_QKV_WEIGHT_LAYOUT_ENV = "VLLM_OMNI_TPU_WAN_MK_QKV_WEIGHT_LAYOUT"
_PATCHED_ATTR = "_tpu_wan_mk_qkv_patched"
_LOGGED_MK_QKV_ACTIVE = False
_LOGGED_MK_QKV_BYPASS = False


def _log_mk_qkv_bypass(reason: str) -> bool:
    global _LOGGED_MK_QKV_BYPASS
    if not _LOGGED_MK_QKV_BYPASS:
        _LOGGED_MK_QKV_BYPASS = True
        _logger.warning("Track C wan_mk_qkv bypassed: %s", reason)
    return False


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def wan_mk_qkv_enabled() -> bool:
    """Whether the Track C fused QKV+RoPE+D2D megakernel is enabled."""
    try:
        from vllm_torchtpu.envs import env_bool  # type: ignore[import-not-found]

        return bool(env_bool(WAN_MK_QKV_ENV, False)())
    except ImportError:
        return os.environ.get(WAN_MK_QKV_ENV, "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )


def _mk_qkv_tiling() -> tuple[int, int, int, int, str]:
    block_rows = _env_int(WAN_MK_QKV_BLOCK_ROWS_ENV, DEFAULT_BLOCK_ROWS)
    m_sub = _env_int(WAN_MK_QKV_M_SUB_ENV, DEFAULT_M_SUB)
    k_chunk = _env_int(WAN_MK_QKV_K_CHUNK_ENV, DEFAULT_K_CHUNK)
    n_sub = _env_int(WAN_MK_QKV_N_SUB_ENV, DEFAULT_N_SUB)
    weight_layout = (
        os.environ.get(WAN_MK_QKV_WEIGHT_LAYOUT_ENV, "auto").strip().lower() or "auto"
    )
    return block_rows, m_sub, k_chunk, n_sub, weight_layout


def _resolve_to_qkv_kn(to_qkv: Any, dim: int) -> bool | None:
    """Return True for (K, N), False for (N, K), or None if incompatible."""
    w = getattr(to_qkv, "weight", None)
    if w is None or tuple(w.shape) not in ((3 * dim, dim), (dim, 3 * dim)):
        return None
    return tuple(w.shape) == (dim, 3 * dim)


def can_use_mk_qkv(
    block: Any,
    hidden_states: Any,
    scale_msa: Any,
    shift_msa: Any,
    rotary_emb: Any = None,
    attn_metadata: Any = None,
) -> bool:
    """Return True when Track C fused LN1+QKV+RoPE+D2D applies cleanly."""
    if not wan_mk_qkv_enabled():
        return False
    if getattr(getattr(hidden_states, "device", None), "type", None) != "tpu":
        return _log_mk_qkv_bypass(f"device={getattr(hidden_states, 'device', None)}")

    import torch

    if hidden_states.dtype != torch.bfloat16 or hidden_states.ndim != 3:
        return _log_mk_qkv_bypass(
            f"dtype={hidden_states.dtype}, shape={tuple(hidden_states.shape)}"
        )
    batch, seq_local, dim = hidden_states.shape
    if batch != 1 or seq_local < DEFAULT_M_SUB:
        return _log_mk_qkv_bypass(f"batch={batch}, seq_local={seq_local}")
    if scale_msa.shape != (batch, 1, dim) or shift_msa.shape != (batch, 1, dim):
        return _log_mk_qkv_bypass(
            f"scale_msa={tuple(scale_msa.shape)}, shift_msa={tuple(shift_msa.shape)}"
        )

    norm1 = getattr(block, "norm1", None)
    if norm1 is None or getattr(norm1, "elementwise_affine", False):
        return _log_mk_qkv_bypass("norm1 affine or missing")
    if getattr(norm1, "weight", None) is not None or getattr(norm1, "bias", None) is not None:
        return _log_mk_qkv_bypass("norm1 has weight/bias")

    attn = getattr(block, "attn1", None)
    if attn is None:
        return _log_mk_qkv_bypass("attn1 missing")

    from vllm_omni_torchtpu import ring_ulysses_bhsd, rope
    from vllm_omni_torchtpu.kernels.diffusion_attention import ring_attention

    if not rope.can_fuse_qk_norm_rope(attn, hidden_states, rotary_emb):
        return _log_mk_qkv_bypass("can_fuse_qk_norm_rope=False")
    if not isinstance(rotary_emb, (tuple, list)) or len(rotary_emb) != 2:
        return _log_mk_qkv_bypass("rotary_emb missing")
    if rotary_emb[0] is None or rotary_emb[1] is None:
        return _log_mk_qkv_bypass("rotary_emb contains None")
    if attn.head_dim != 128 or dim != attn.num_heads * attn.head_dim:
        return _log_mk_qkv_bypass(
            f"head_dim={attn.head_dim}, heads={attn.num_heads}, dim={dim}"
        )
    if getattr(attn, "num_kv_heads", attn.num_heads) != attn.num_heads:
        return _log_mk_qkv_bypass("num_kv_heads != num_heads")
    if float(attn.norm_q.variance_epsilon) != float(attn.norm_k.variance_epsilon):
        return _log_mk_qkv_bypass("norm_q eps != norm_k eps")

    to_qkv = getattr(attn, "to_qkv", None)
    if to_qkv is None or getattr(to_qkv, "bias", None) is None:
        return _log_mk_qkv_bypass("to_qkv or bias missing")
    if _resolve_to_qkv_kn(to_qkv, dim) is None:
        return _log_mk_qkv_bypass(
            f"to_qkv.weight shape={tuple(to_qkv.weight.shape)}, dim={dim}"
        )
    if tuple(to_qkv.bias.shape) != (3 * dim,):
        return _log_mk_qkv_bypass(f"to_qkv.bias shape={tuple(to_qkv.bias.shape)}")
    to_out = getattr(attn, "to_out", None)
    if (
        to_out is None
        or not callable(to_out)
        or getattr(to_out, "return_bias", False)
        or not callable(getattr(attn, "dropout", None))
    ):
        return _log_mk_qkv_bypass("to_out/dropout incompatible")

    if not (
        ring_ulysses_bhsd.ring_ulysses_native_split_enabled()
        and ring_attention.ring_fixed_m_enabled()
    ):
        return _log_mk_qkv_bypass(
            f"native_split={ring_ulysses_bhsd.ring_ulysses_native_split_enabled()}, "
            f"fixed_m={ring_attention.ring_fixed_m_enabled()}"
        )
    layout = ring_ulysses_bhsd.ring_ulysses_layout(attn, hidden_states, attn_metadata)
    if layout is None:
        return _log_mk_qkv_bypass("ring_ulysses_layout=None")
    _, _, uly_size = layout
    if uly_size not in (1, 2) or attn.num_heads % 2 != 0:
        return _log_mk_qkv_bypass(f"uly_size={uly_size}, heads={attn.num_heads}")

    block_rows, m_sub, _, _, weight_layout = _mk_qkv_tiling()
    if weight_layout not in ("auto", "nk", "kn"):
        return _log_mk_qkv_bypass(f"weight_layout={weight_layout}")
    if seq_local % block_rows != 0 or block_rows % m_sub != 0:
        return _log_mk_qkv_bypass(
            f"seq_local={seq_local}, block_rows={block_rows}, m_sub={m_sub}"
        )
    return True


def wan_self_attention_mk_qkv(
    block: Any,
    hidden_states: Any,
    scale_msa: Any,
    shift_msa: Any,
    rotary_emb: tuple[Any, Any],
    attn_metadata: Any = None,
) -> Any:
    """Fused norm1 + to_qkv + qk_norm + RoPE + stats + intra-chip D2D + ring attn."""
    global _LOGGED_MK_QKV_ACTIVE
    from vllm_omni_torchtpu import ring_ulysses_bhsd, rope

    attn = block.attn1
    batch, seq_local, dim = hidden_states.shape
    heads, head_dim = attn.num_heads, attn.head_dim
    layout = ring_ulysses_bhsd.ring_ulysses_layout(attn, hidden_states, attn_metadata)
    if layout is None:
        raise ValueError("wan_self_attention_mk_qkv: ring ulysses layout unavailable")
    outer, ring_size, uly_size = layout

    prescale = (
        rope._wan_prescale_qk_enabled()
        and not getattr(getattr(attn, "attn", None), "causal", False)
        and getattr(attn_metadata, "attn_mask", None) is None
    )
    q_scale = (rope._resolve_softmax_scale(attn) * LOG2_E) if prescale else 1.0
    rope._set_qk_prescaled_flag(attn, prescale)
    block_rows, m_sub, k_chunk, n_sub, weight_layout = _mk_qkv_tiling()
    weights_kn = bool(_resolve_to_qkv_kn(attn.to_qkv, dim))
    if not _LOGGED_MK_QKV_ACTIVE:
        _LOGGED_MK_QKV_ACTIVE = True
        _logger.info(
            "Track C wan_self_attention_mk_qkv ACTIVE: shape=%s layout=%s "
            "weights_kn=%s tiling=%s",
            tuple(hidden_states.shape),
            layout,
            weights_kn,
            (block_rows, m_sub, k_chunk, n_sub, weight_layout),
        )

    cos, sin = rotary_emb
    cos_3d = rope._table_3d(cos, seq_local, head_dim).expand(batch, seq_local, head_dim)
    sin_3d = rope._table_3d(sin, seq_local, head_dim).expand(batch, seq_local, head_dim)
    valid_len_t = rope._get_valid_local_len_tensor(attn, seq_local, hidden_states.device)

    op = get_qkv_rope_d2d_op(
        outer,
        ring_size,
        uly_size,
        head_dim=head_dim,
        prescale=prescale,
        block_rows=block_rows,
        m_sub=m_sub,
        k_chunk=k_chunk,
        n_sub=n_sub,
        weight_layout=weight_layout,
        weights_kn=weights_kn,
    )
    q_u, k_u, v_u, stats_u = op(
        hidden_states.reshape(1, 1, 1, batch, seq_local, dim),
        scale_msa.reshape(1, 1, 1, batch, 1, dim),
        shift_msa.reshape(1, 1, 1, batch, 1, dim),
        attn.to_qkv.weight,
        attn.to_qkv.bias,
        attn.norm_q.weight,
        attn.norm_k.weight,
        cos_3d.reshape(1, 1, 1, batch, seq_local, head_dim),
        sin_3d.reshape(1, 1, 1, batch, seq_local, head_dim),
        valid_len_t.reshape(1, 1, 1, 1),
        float(getattr(block.norm1, "eps", 1e-6)),
        float(attn.norm_q.variance_epsilon),
        float(q_scale),
    )

    attn_out = ring_ulysses_bhsd.ring_ulysses_flash_attention(
        q_u.reshape(batch, heads, seq_local, head_dim),
        k_u.reshape(batch, heads, seq_local, head_dim),
        hidden_states,
        attn,
        attn_metadata,
        qk_prescaled=prescale,
        value_bhsd=v_u.reshape(batch, heads, seq_local, head_dim),
        precomputed_stats=stats_u.reshape(batch, heads, 2 * head_dim),
        qkv_already_uly_exchanged=True,
    )
    out = attn.to_out(attn_out.type_as(hidden_states))
    if isinstance(out, tuple):
        out = out[0]
    return attn.dropout(out)


def patch_wan_mk_qkv() -> None:
    """Install Track C fused LN1+QKV+RoPE+D2D hook when WAN_MK_QKV is enabled.

    When ``VLLM_OMNI_TPU_WAN_BLOCK_BOUNDARY=1``, ``wan_block_boundary.py`` owns
    ``WanTransformerBlock.forward`` and invokes ``wan_self_attention_mk_qkv``
    directly so block-boundary scheduling and inline residuals stay intact.
    When block-boundary patching is disabled, wrap ``WanTransformerBlock.forward``
    here cleanly.
    """
    if not wan_mk_qkv_enabled():
        return
    from vllm_omni_torchtpu.wan_block_boundary import wan_block_boundary_enabled

    if wan_block_boundary_enabled():
        _logger.info(
            "Enabled %s (delegating through wan_block_boundary).",
            WAN_MK_QKV_ENV,
        )
        return

    from vllm_omni.diffusion.attention.backends.abstract import (
        AttentionMetadata,
        VideoTokenLayout,
    )
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    current = WanTransformerBlock.forward
    if getattr(current, _PATCHED_ATTR, False):
        return

    def _mk_qkv_block_forward(
        self: Any,
        hidden_states: Any,
        encoder_hidden_states: Any,
        temb: Any,
        rotary_emb: tuple[Any, Any],
        hidden_states_mask: Any = None,
        vsa_dit_seq_shape: tuple[int, int, int] | None = None,
        preserve_vsa_all_blocks: bool = False,
    ) -> Any:
        if temb.ndim == 4:
            return current(
                self,
                hidden_states,
                encoder_hidden_states,
                temb,
                rotary_emb,
                hidden_states_mask=hidden_states_mask,
                vsa_dit_seq_shape=vsa_dit_seq_shape,
                preserve_vsa_all_blocks=preserve_vsa_all_blocks,
            )
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
            self.scale_shift_table + temb
        ).chunk(6, dim=1)
        self_attn_extra: dict[str, Any] = {}
        if vsa_dit_seq_shape is not None:
            self_attn_extra["vsa_dit_seq_shape"] = vsa_dit_seq_shape
        if preserve_vsa_all_blocks:
            self_attn_extra["preserve_vsa_all_blocks"] = True
        video_layout = None
        if vsa_dit_seq_shape is not None:
            grid = tuple(int(dim) for dim in vsa_dit_seq_shape)
            video_layout = VideoTokenLayout(
                prefix_len=0, latent_grid=grid, used_len=math.prod(grid)
            )
        self_attn_metadata = AttentionMetadata(
            attn_mask=hidden_states_mask,
            extra=self_attn_extra,
            video_layout=video_layout,
        )
        if can_use_mk_qkv(
            self,
            hidden_states,
            scale_msa,
            shift_msa,
            rotary_emb=rotary_emb,
            attn_metadata=self_attn_metadata,
        ):
            hidden_states = (
                hidden_states
                + wan_self_attention_mk_qkv(
                    self,
                    hidden_states,
                    scale_msa,
                    shift_msa,
                    rotary_emb,
                    self_attn_metadata,
                )
                * gate_msa
            ).type_as(hidden_states)
        else:
            norm_hidden_states = self.norm1(hidden_states, scale_msa, shift_msa).type_as(
                hidden_states
            )
            hidden_states = (
                hidden_states
                + self.attn1(norm_hidden_states, rotary_emb, self_attn_metadata)
                * gate_msa
            ).type_as(hidden_states)

        norm_hidden_states = self.norm2(hidden_states).type_as(hidden_states)
        hidden_states = hidden_states + self.attn2(
            norm_hidden_states, encoder_hidden_states, None
        )
        norm_hidden_states = self.norm3(hidden_states, c_scale_msa, c_shift_msa).type_as(
            hidden_states
        )
        hidden_states = (
            hidden_states + self.ffn(norm_hidden_states) * c_gate_msa
        ).type_as(hidden_states)
        return hidden_states

    setattr(_mk_qkv_block_forward, _PATCHED_ATTR, True)
    WanTransformerBlock.forward = _mk_qkv_block_forward
    _logger.info("Applied TPU patch: %s (fused LN1+QKV+RoPE+D2D).", WAN_MK_QKV_ENV)
