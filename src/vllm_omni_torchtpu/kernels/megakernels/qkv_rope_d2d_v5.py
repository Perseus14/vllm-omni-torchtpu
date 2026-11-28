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
"""Track C v5 balanced cross-stage overlapped N-outer Pallas megakernel.

Splits Q/K norm+RoPE+stats evenly across both projection halves:
  LN1+Q0 -> Q1
  -> (K0 + Q_peer norm/RoPE/D2D)
  -> (K1 + Q_own  norm/RoPE)
  -> (V0 + K_peer norm/RoPE/D2D + V0_absmax)
  -> (V1 + K_own  norm/RoPE     + V1_absmax)
with interleaved gather-based RoPE (zero RoPE MXU contention) and overlapped
final Q/K/V D2D sends behind K1/V1 MXU passes.
"""

from __future__ import annotations

import functools
import os
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .qkv_rope_d2d import _broadcast_1_to_m, _pad_heads_8, _vpu_row_sum
from .qkv_rope_d2d_v4 import _choose_bk, _choose_h_grp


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
def _run_qkv_rope_d2d_pallas_v5(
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
    """JIT-compiled balanced cross-stage N-outer Pallas v5 launcher."""
    heads = d_model // head_dim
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
    elif sub_m % 64 == 0:
        ep_rows = 64
    else:
        ep_rows = sub_m
    h_grp_env = int(os.environ.get("VLLM_OMNI_TPU_MK_QKV_H_GRP", "0") or "0")
    if h_grp_env > 0:
        h_grp = _choose_h_grp(h_part, ep_rows, h_grp_env)
    elif h_part % 2 == 0 and ep_rows <= 64:
        h_grp = 2
    else:
        h_grp = _choose_h_grp(h_part, ep_rows, None)

    ln_rows = 32 if sub_m % 32 == 0 else min(64, sub_m)
    rope_mode = (
        os.environ.get("VLLM_OMNI_TPU_MK_QKV_V5_ROPE_MODE", "gather").strip().lower()
    )
    if rope_mode not in ("dot", "gather"):
        raise ValueError(f"Unsupported VLLM_OMNI_TPU_MK_QKV_V5_ROPE_MODE={rope_mode!r}")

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
            init_copies = [
                (sc_hbm, sc_v, 0),
                (sh_hbm, sh_v, 1),
                (b_hbm, b_v, 2),
                (wq_hbm.at[half0_part], wq_p0, 4),
                (wq_hbm.at[my_part], wq_p1, 5),
                (wk_hbm.at[half0_part], wk_p0, 6),
                (wk_hbm.at[my_part], wk_p1, 7),
            ]
            if rope_mode == "dot":
                init_copies.append((ps_hbm, ps_v, 3))
            for rs, rd, si in init_copies:
                pltpu.make_async_copy(rs, rd, sem_loc.at[si]).start()
            for rs, rd, si in init_copies:
                pltpu.make_async_copy(rs, rd, sem_loc.at[si]).wait()

            ps_reg = ps_v[:, :] if rope_mode == "dot" else None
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
                raise ValueError(
                    f"Unsupported interpret BlockSpec rank: {spec.block_shape}"
                )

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
                        _slice_interpret_ref(r, s, mi)
                        for r, s in zip(in_refs, in_specs)
                    ]
                    sliced_out = [
                        _slice_interpret_ref(r, s, mi)
                        for r, s in zip(out_refs, out_specs)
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
                xn_src: Any,
                sm: int,
                sn: int,
                lo_s: int,
                hi_s: int,
                m_rows: int = sub_m,
            ) -> jax.Array:
                acc = _dot_sub(
                    xn_src[sm : sm + m_rows, 0:bk_step],
                    slice(0, bk_step),
                    sn,
                    lo_s,
                    hi_s,
                )
                for ki in range(1, n_k):
                    k_sl = slice(ki * bk_step, (ki + 1) * bk_step)
                    acc = acc + _dot_sub(
                        xn_src[sm : sm + m_rows, k_sl], k_sl, sn, lo_s, hi_s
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

            def _flush_stats_arr(
                half_slot: int,
                g0: int,
                col_idx: int,
                grp_sq: jax.Array,
                grp_k: jax.Array | None = None,
            ) -> None:
                iota_col = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
                col_mask = iota_col == col_idx
                if grp_k is not None:
                    stats_vmem[half_slot, g0 : g0 + 8, :128] = (
                        stats_vmem[half_slot, g0 : g0 + 8, :128] + grp_k
                    )
                cur_right = stats_vmem[half_slot, g0 : g0 + 8, 128:256]
                stats_vmem[half_slot, g0 : g0 + 8, 128:256] = jnp.where(
                    col_mask, jnp.maximum(cur_right, grp_sq), cur_right
                )

            def _flush_stats_grp(
                half_slot: int,
                g0: int,
                col_idx: int,
                sqs_g: list[jax.Array],
                sums_g: list[jax.Array] | None = None,
            ) -> None:
                grp_sq = _pad_heads_8(sqs_g, 8)
                grp_k = _pad_heads_8(sums_g, 8) if sums_g is not None else None
                _flush_stats_arr(half_slot, g0, col_idx, grp_sq, grp_k)

            def _flush_vmax_grp(
                half_slot: int,
                g0: int,
                cols_g: list[jax.Array],
            ) -> None:
                # Batch 8 head (1, 128) column maxes into one (8, 128) row-max chain.
                grp_cm = _pad_heads_8(cols_g, 8)
                grp_max = jnp.broadcast_to(
                    jnp.max(grp_cm, axis=1, keepdims=True), (8, head_dim)
                )
                _flush_stats_arr(half_slot, g0, 2, grp_max)

            if rope_mode == "gather":
                _sin_sign_1d = jnp.where(
                    (jnp.arange(head_dim, dtype=jnp.int32)[None, :] & 1) == 0,
                    -1.0,
                    1.0,
                ).astype(jnp.float32)
                sin_sign_ep = jnp.broadcast_to(_sin_sign_1d, (ep_rows, head_dim))
                swap_idx_ep = (
                    lax.broadcasted_iota(jnp.int32, (h_grp * ep_rows, head_dim), 1) ^ 1
                )
            else:
                sin_sign_ep = None
                swap_idx_ep = None

            def _rope_norm_group_one_side(
                g_idx: int,
                src_ref: Any,
                inv_ref: Any,
                cos_ref: Any,
                sin_ref: Any,
                wp_arr: Any,
                mi: jax.Array,
                sm: int,
                slot: int | jax.Array,
                scv: float,
                isk_flag: bool,
                write_to_d2d_stage: bool,
                d2d_stage_buf: Any,
                direct_out_ref: Any,
            ) -> tuple[list[jax.Array], list[jax.Array]]:
                h0 = g_idx * h_grp
                sqs_acc = [
                    jnp.zeros((1, head_dim), dtype=jnp.float32) for _ in range(h_grp)
                ]
                sums_acc = (
                    [jnp.zeros((1, head_dim), dtype=jnp.float32) for _ in range(h_grp)]
                    if isk_flag
                    else []
                )

                for er in range(0, sub_m, ep_rows):
                    r_sl = slice(sm + er, sm + er + ep_rows)
                    inv_e = inv_ref[r_sl, :]
                    cos_e = cos_ref[r_sl, :].astype(jnp.float32)
                    sin_e = sin_ref[r_sl, :].astype(jnp.float32)
                    if rope_mode == "gather":
                        sin_signed_e = sin_e * sin_sign_ep
                    mask_e = _tile_mask_rows(mi, sm + er, ep_rows)
                    if h_grp == 1:
                        inv_g, cos_g, sin_g, mask_g = inv_e, cos_e, sin_e, mask_e
                        if rope_mode == "gather":
                            sin_sg = sin_signed_e
                    else:
                        inv_g = jnp.concatenate([inv_e] * h_grp, axis=0)
                        cos_g = jnp.concatenate([cos_e] * h_grp, axis=0)
                        sin_g = jnp.concatenate([sin_e] * h_grp, axis=0)
                        mask_g = jnp.concatenate([mask_e] * h_grp, axis=0)
                        if rope_mode == "gather":
                            sin_sg = jnp.concatenate([sin_signed_e] * h_grp, axis=0)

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
                                    0:1,
                                    (h0 + i) * head_dim : (h0 + i + 1) * head_dim,
                                ].astype(jnp.float32),
                                ep_rows,
                            )
                            for i in range(h_grp)
                        ]
                        x_raw = jnp.concatenate(xs, axis=0)
                        w_raw = jnp.concatenate(ws, axis=0)
                    xn = ((x_raw * inv_g) * w_raw).astype(jnp.bfloat16)
                    if rope_mode == "gather":
                        xn_f32 = xn.astype(jnp.float32)
                        rot_u = jnp.take_along_axis(xn_f32, swap_idx_ep, axis=1)
                        of32 = xn_f32 * cos_g + rot_u * sin_sg
                    else:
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
                        if write_to_d2d_stage:
                            d2d_stage_buf[slot, h0 + i, r_sl, :] = obf[r0:r1, :]
                        else:
                            direct_out_ref[h0 + i, r_sl, :] = obf[r0:r1, :]
                        sqs_acc[i] = jnp.maximum(
                            sqs_acc[i],
                            jnp.max(sq_g[r0:r1, :], axis=0, keepdims=True),
                        )
                        if isk_flag:
                            sums_acc[i] = sums_acc[i] + jnp.sum(
                                xm[r0:r1, :], axis=0, keepdims=True
                            )
                return sqs_acc, sums_acc

            heads_per_sub = sub_n // head_dim
            n_sn = n_part // sub_n
            n_g = h_part // h_grp
            n_chunks_d = d_model // head_dim
            g_per_sn = n_g // n_sn if (n_g >= n_sn and n_g % n_sn == 0) else 0
            n_loop_steps = n_sn if g_per_sn > 0 else max(n_sn, n_g)

            def _rope_groups_for_step(step_i: int) -> Any:
                if g_per_sn > 0:
                    return range(step_i * g_per_sn, (step_i + 1) * g_per_sn)
                return (step_i,) if step_i < n_g else ()

            # ---- PASS 0: LN1+AdaLN1 + Q0 (raw_a_hbm, ss_q_hbm) ----
            _load_w(0, half0_part)
            p0_lo, p0_hi = w_slots[0], w_slots[1]

            def _p0(
                step: Any, x_ref: Any, xn_out_ref: Any, q_pr_ref: Any, ss_q_ref: Any
            ) -> None:
                del step
                b_p = _bias_row(0, half0_part)
                for sm in range(0, bm, sub_m):
                    for lr in range(0, sub_m, ln_rows):
                        r0, r1 = sm + lr, sm + lr + ln_rows
                        s_acc = jnp.zeros((ln_rows, head_dim), dtype=jnp.float32)
                        sq_acc = jnp.zeros((ln_rows, head_dim), dtype=jnp.float32)
                        for ci in range(n_chunks_d):
                            c0, c1 = ci * head_dim, (ci + 1) * head_dim
                            xc = x_ref[r0:r1, c0:c1].astype(jnp.float32)
                            s_acc = s_acc + xc
                            sq_acc = sq_acc + xc * xc
                        mean = _vpu_row_sum(s_acc, ln_rows, head_dim) * inv_d
                        msq = _vpu_row_sum(sq_acc, ln_rows, head_dim) * inv_d
                        inv_std = lax.rsqrt(
                            jnp.maximum(msq - mean * mean, 0.0) + eps_norm1
                        )
                        for ci in range(n_chunks_d):
                            c0, c1 = ci * head_dim, (ci + 1) * head_dim
                            xc = x_ref[r0:r1, c0:c1].astype(jnp.float32)
                            yn = ((xc - mean) * inv_std).astype(jnp.bfloat16)
                            xn_out_ref[r0:r1, c0:c1] = yn * jnp.broadcast_to(
                                sc_v[0:1, c0:c1], (ln_rows, head_dim)
                            ) + jnp.broadcast_to(sh_v[0:1, c0:c1], (ln_rows, head_dim))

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

            def _p1(
                step: Any, xn_ref: Any, ss_q_ref: Any, q_own_ref: Any, inv_q_ref: Any
            ) -> None:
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

            # ---- PASS 2: K0 (raw_c_hbm, ss_k_hbm) + Q_peer norm/RoPE/stats/D2D ----
            _finish_next_w(1, half0_part)
            p2_lo, p2_hi = w_slots[0], w_slots[1]

            def _p2(
                step: Any,
                xn_ref: Any,
                q_pr_ref: Any,
                inv_q_ref: Any,
                cos_ref: Any,
                sin_ref: Any,
                k_pr_out_ref: Any,
                ss_k_ref: Any,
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
                    g0_q = 0
                    for step_i in range(n_loop_steps):
                        if step_i < n_sn:
                            sn = step_i * sub_n
                            acc = _accum_tile(xn_ref, sm, sn, p2_lo, p2_hi)
                            val_bf = acc.astype(jnp.bfloat16) + jnp.broadcast_to(
                                b_p[0:1, sn : sn + sub_n], (sub_m, sub_n)
                            )
                            k_pr_out_ref[sm : sm + sub_m, sn : sn + sub_n] = val_bf
                            for hi in range(heads_per_sub):
                                v32 = val_bf[
                                    :, hi * head_dim : (hi + 1) * head_dim
                                ].astype(jnp.float32)
                                sq_k = sq_k + v32 * v32
                        for g_idx in _rope_groups_for_step(step_i):
                            psq, _ = _rope_norm_group_one_side(
                                g_idx,
                                q_pr_ref,
                                inv_q_ref,
                                cos_ref,
                                sin_ref,
                                wq_p0,
                                mi,
                                sm,
                                slot,
                                q_scale,
                                False,
                                uly_size > 1,
                                stage_peer,
                                q_p0_loc_ref,
                            )
                            p_sqs_g.extend(psq)
                            if len(p_sqs_g) == 8 or g_idx == n_g - 1:
                                _flush_stats_grp(0, g0_q, 0, p_sqs_g)
                                g0_q += len(p_sqs_g)
                                p_sqs_g.clear()
                    ss_k_ref[sm : sm + sub_m, :] = sq_k
                if uly_size > 1:
                    _start_d2d(stage_peer, 1, slot, mi, q_out_hbm)

            p2_in_specs = [
                pl.BlockSpec((bm, d_model), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
            ]
            p2_out_base = [
                pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
            ]
            _prefetch_next_w_lo(1, my_part)
            if uly_size > 1:
                _run_stage(
                    lambda step, xn, qp, iq, cr, sr, kpo, ssk: _p2(
                        step, xn, qp, iq, cr, sr, kpo, ssk
                    ),
                    p2_in_specs,
                    p2_out_base,
                    x_norm_hbm,
                    raw_a_hbm,
                    inv_q_hbm,
                    cos_hbm.at[0],
                    sin_hbm.at[0],
                    raw_c_hbm,
                    ss_k_hbm,
                )
            else:
                _run_stage(
                    _p2,
                    p2_in_specs,
                    [
                        *p2_out_base,
                        pl.BlockSpec((h_part, bm, head_dim), lambda mi: (0, mi, 0)),
                    ],
                    x_norm_hbm,
                    raw_a_hbm,
                    inv_q_hbm,
                    cos_hbm.at[0],
                    sin_hbm.at[0],
                    raw_c_hbm,
                    ss_k_hbm,
                    q_out_hbm.at[0, 0],
                )

            # ---- PASS 3: K1 (raw_a_hbm, inv_k_hbm) + Q_own norm/RoPE/stats ----
            _finish_next_w(1, my_part)
            p3_lo, p3_hi = w_slots[0], w_slots[1]

            def _p3(
                step: Any,
                xn_ref: Any,
                q_own_ref: Any,
                ss_k_ref: Any,
                inv_q_ref: Any,
                cos_ref: Any,
                sin_ref: Any,
                k_own_out_ref: Any,
                inv_k_ref: Any,
                q_own_out_ref: Any,
            ) -> None:
                mi = step.index[0]
                b_o = _bias_row(1, my_part)
                for sm in range(0, bm, sub_m):
                    sq = ss_k_ref[sm : sm + sub_m, :]
                    o_sqs_g: list[jax.Array] = []
                    g0_q = 0
                    for step_i in range(n_loop_steps):
                        if step_i < n_sn:
                            sn = step_i * sub_n
                            acc = _accum_tile(xn_ref, sm, sn, p3_lo, p3_hi)
                            val_bf = acc.astype(jnp.bfloat16) + jnp.broadcast_to(
                                b_o[0:1, sn : sn + sub_n], (sub_m, sub_n)
                            )
                            k_own_out_ref[sm : sm + sub_m, sn : sn + sub_n] = val_bf
                            for hi in range(heads_per_sub):
                                v32 = val_bf[
                                    :, hi * head_dim : (hi + 1) * head_dim
                                ].astype(jnp.float32)
                                sq = sq + v32 * v32
                        for g_idx in _rope_groups_for_step(step_i):
                            osq, _ = _rope_norm_group_one_side(
                                g_idx,
                                q_own_ref,
                                inv_q_ref,
                                cos_ref,
                                sin_ref,
                                wq_p1,
                                mi,
                                sm,
                                0,
                                q_scale,
                                False,
                                False,
                                stage_peer,
                                q_own_out_ref,
                            )
                            o_sqs_g.extend(osq)
                            if len(o_sqs_g) == 8 or g_idx == n_g - 1:
                                _flush_stats_grp(1, g0_q, 0, o_sqs_g)
                                g0_q += len(o_sqs_g)
                                o_sqs_g.clear()
                    inv_k_ref[sm : sm + sub_m, :] = lax.rsqrt(
                        _vpu_row_sum(sq, sub_m, head_dim) * inv_d + eps_qk
                    )

            _prefetch_next_w_lo(2, half0_part)
            _run_stage(
                _p3,
                [
                    pl.BlockSpec((bm, d_model), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                ],
                [
                    pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                    pl.BlockSpec((h_part, bm, head_dim), lambda mi: (0, mi, 0)),
                ],
                x_norm_hbm,
                raw_b_hbm,
                ss_k_hbm,
                inv_q_hbm,
                cos_hbm.at[0],
                sin_hbm.at[0],
                raw_a_hbm,
                inv_k_hbm,
                q_out_hbm.at[0, my_part],
            )
            # Drain final 2 Q_peer D2D sends overlapped behind _p3 before reuse.
            if uly_size > 1:
                for slot in range(min(2, n_m)):
                    _wait_d2d_send(stage_peer, 1, slot, q_out_hbm)

            # ---- PASS 4: V0 (stage_peer_v/D2D, V0_max) + K_peer norm/RoPE/D2D ----
            _finish_next_w(2, half0_part)
            p4_lo, p4_hi = w_slots[0], w_slots[1]

            def _wait_kv_d2d_sends(slot: int | jax.Array) -> None:
                _wait_d2d_send(stage_peer, 2, slot, k_out_hbm)
                _wait_d2d_send(stage_peer_v, 0, slot, v_out_hbm)

            def _p4(
                step: Any,
                xn_ref: Any,
                k_pr_ref: Any,
                inv_k_ref: Any,
                cos_ref: Any,
                sin_ref: Any,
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
                    g0_k = 0
                    for step_i in range(n_loop_steps):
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
                                v_maxs_g.append(cm)
                            if len(v_maxs_g) == 8 or step_i == n_sn - 1:
                                _flush_vmax_grp(0, g0_v, v_maxs_g)
                                g0_v += len(v_maxs_g)
                                v_maxs_g.clear()
                        for g_idx in _rope_groups_for_step(step_i):
                            psq, psm = _rope_norm_group_one_side(
                                g_idx,
                                k_pr_ref,
                                inv_k_ref,
                                cos_ref,
                                sin_ref,
                                wk_p0,
                                mi,
                                sm,
                                slot,
                                1.0,
                                True,
                                uly_size > 1,
                                stage_peer,
                                k_p0_loc_ref,
                            )
                            p_sqs_g.extend(psq)
                            p_sums_g.extend(psm)
                            if len(p_sqs_g) == 8 or g_idx == n_g - 1:
                                _flush_stats_grp(0, g0_k, 1, p_sqs_g, p_sums_g)
                                g0_k += len(p_sqs_g)
                                p_sqs_g.clear()
                                p_sums_g.clear()
                if uly_size > 1:
                    _start_d2d(stage_peer, 2, slot, mi, k_out_hbm)
                    _start_d2d(stage_peer_v, 0, slot, mi, v_out_hbm)

            p4_in_specs = [
                pl.BlockSpec((bm, d_model), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
            ]
            p4_out_spec = pl.BlockSpec((h_part, bm, head_dim), lambda mi: (0, mi, 0))
            _prefetch_next_w_lo(2, my_part)
            if uly_size > 1:
                _run_stage(
                    lambda step, xn, kp, ik, cr, sr: _p4(step, xn, kp, ik, cr, sr),
                    p4_in_specs,
                    [],
                    x_norm_hbm,
                    raw_c_hbm,
                    inv_k_hbm,
                    cos_hbm.at[0],
                    sin_hbm.at[0],
                )
            else:
                _run_stage(
                    _p4,
                    p4_in_specs,
                    [p4_out_spec, p4_out_spec],
                    x_norm_hbm,
                    raw_c_hbm,
                    inv_k_hbm,
                    cos_hbm.at[0],
                    sin_hbm.at[0],
                    k_out_hbm.at[0, 0],
                    v_out_hbm.at[0, 0],
                )

            # ---- PASS 5: V1 (own, V1_max) + K_own norm/RoPE/stats ----
            _finish_next_w(2, my_part)
            p5_lo, p5_hi = w_slots[0], w_slots[1]

            def _p5(
                step: Any,
                xn_ref: Any,
                k_own_ref: Any,
                inv_k_ref: Any,
                cos_ref: Any,
                sin_ref: Any,
                k_out_ref: Any,
                v_out_ref: Any,
            ) -> None:
                mi = step.index[0]
                b_o = _bias_row(2, my_part)
                for sm in range(0, bm, sub_m):
                    ms = _tile_mask_sub(mi, sm)
                    v_maxs_g: list[jax.Array] = []
                    g0_v = 0
                    o_sqs_g: list[jax.Array] = []
                    o_sums_g: list[jax.Array] = []
                    g0_k = 0
                    for step_i in range(n_loop_steps):
                        if step_i < n_sn:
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
                                v_maxs_g.append(cm)
                            if len(v_maxs_g) == 8 or step_i == n_sn - 1:
                                _flush_vmax_grp(1, g0_v, v_maxs_g)
                                g0_v += len(v_maxs_g)
                                v_maxs_g.clear()
                        for g_idx in _rope_groups_for_step(step_i):
                            osq, osm = _rope_norm_group_one_side(
                                g_idx,
                                k_own_ref,
                                inv_k_ref,
                                cos_ref,
                                sin_ref,
                                wk_p1,
                                mi,
                                sm,
                                0,
                                1.0,
                                True,
                                False,
                                stage_peer,
                                k_out_ref,
                            )
                            o_sqs_g.extend(osq)
                            o_sums_g.extend(osm)
                            if len(o_sqs_g) == 8 or g_idx == n_g - 1:
                                _flush_stats_grp(1, g0_k, 1, o_sqs_g, o_sums_g)
                                g0_k += len(o_sqs_g)
                                o_sqs_g.clear()
                                o_sums_g.clear()

            _run_stage(
                _p5,
                [
                    pl.BlockSpec((bm, d_model), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                ],
                [
                    pl.BlockSpec((h_part, bm, head_dim), lambda mi: (0, mi, 0)),
                    pl.BlockSpec((h_part, bm, head_dim), lambda mi: (0, mi, 0)),
                ],
                x_norm_hbm,
                raw_a_hbm,
                inv_k_hbm,
                cos_hbm.at[0],
                sin_hbm.at[0],
                k_out_hbm.at[0, my_part],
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
                # Wait final K/V D2D sends overlapped behind _p5 before wait_recv.
                for slot in range(min(2, n_m)):
                    _wait_kv_d2d_sends(slot)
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
            w_vmem_shape = (
                (3, d_model, bn_half) if weights_kn else (3, bn_half, d_model)
            )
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
            pltpu.VMEM(
                (head_dim, head_dim) if rope_mode == "dot" else (8, head_dim),
                jnp.bfloat16,
            ),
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
        max(vmem_limit_bytes, 62 * 1024 * 1024) if prefetch_w else vmem_limit_bytes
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
