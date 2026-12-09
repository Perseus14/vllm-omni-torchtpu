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
"""Track D TPU v7x megakernels: Reverse-Ulysses O_proj1 -> self-attn residual.

Provides the 100%-math-exact (BF16/FP32) Pallas Mosaic TPU kernel wrapped via
``torch.tpu.pallas.jax_op``:

- ``oproj_reva2a_bhsd`` (``MK-OPROJ-REVA2A``):
  Fuses intra-chip D2D ``pltpu.make_async_remote_copy`` reverse Ulysses A2A
  over ``("batch", "ring", "uly")`` (where ``uly`` peers sit on the same v7x
  chip) with ``to_out_self`` and ``gated residual1``, overlapping peer D2D
  transfers behind local-half MXU projection compute.

Opt-in runtime hook (off by default):
- ``VLLM_OMNI_TPU_WAN_MK_OPROJ_REVA2A=1`` (or legacy alias
  ``VLLM_OMNI_TPU_WAN_MK_OPROJ_XATTN=1``): routes ``attn1`` reverse-A2A +
  ``to_out_self + gated residual1`` through ``MK-OPROJ-REVA2A`` (or fused
  ``_mk_qkv_attn_reva2a_op`` when ``VLLM_OMNI_TPU_WAN_MK_QKV=1``).
"""

from __future__ import annotations

import functools
import logging
import math
import os
import struct
from typing import Any, cast

try:
    from vllm_torchtpu.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except ImportError:
    logger = logging.getLogger(__name__)

import jax
import jax.numpy as jnp
import torch
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec

NUM_SUBLANES = 8
NUM_LANES = 128
LOG2_E = 1.4426950408889634
DEFAULT_VMEM_LIMIT_BYTES = 58 * 1024 * 1024
DEFAULT_BM = 512
DEFAULT_BN = 512
DEFAULT_BK = 1024
LN_SUB_ROWS = 64

_TN_DIM_NUMBERS = (((0,), (0,)), ((), ()))
_KN_T_DIM_NUMBERS = (((0,), (1,)), ((), ()))  # (K, M) x (N, K) -> (M, N)
_NT_DIM_NUMBERS = (((1,), (1,)), ((), ()))  # (M, K) x (N, K) -> (M, N)

WAN_MK_XATTN_CHAIN_ENV = "VLLM_OMNI_TPU_WAN_MK_XATTN_CHAIN"
WAN_MK_TO_OUT_RES2_ENV = "VLLM_OMNI_TPU_WAN_MK_TO_OUT_RES2"
WAN_MK_OPROJ_REVA2A_ENV = "VLLM_OMNI_TPU_WAN_MK_OPROJ_REVA2A"
WAN_MK_OPROJ_XATTN_ENV = "VLLM_OMNI_TPU_WAN_MK_OPROJ_XATTN"
WAN_OPROJ_KN_ENV = "VLLM_OMNI_TPU_WAN_OPROJ_KN"
WAN_OPROJ_KN_REPLACE_ENV = "VLLM_OMNI_TPU_WAN_OPROJ_KN_REPLACE_WEIGHTS"
WAN_OPROJ_FAST_ENV = "VLLM_OMNI_TPU_WAN_OPROJ_FAST"
WAN_OPROJ_FUSE_LN2_ENV = "VLLM_OMNI_TPU_WAN_OPROJ_FUSE_LN2"
_BLOCK_PATCHED = "_tpu_wan_mk_oproj_xattn_patched"
_KN_LINEAR_WRAPPED = "_tpu_wan_oproj_kn_wrapped"


def _float_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _env_bool_flag(name: str, default: bool = False) -> bool:
    try:
        from vllm_torchtpu.envs import env_bool

        return bool(env_bool(name, default)())
    except ImportError:
        raw = os.environ.get(name)
        if raw is None:
            return default
        return raw.strip().lower() in ("1", "true", "yes", "on")


def wan_mk_oproj_reva2a_enabled() -> bool:
    return _env_flag(WAN_MK_OPROJ_REVA2A_ENV) or _env_flag(WAN_MK_OPROJ_XATTN_ENV)


def wan_mk_oproj_xattn_enabled() -> bool:
    return wan_mk_oproj_reva2a_enabled()


def wan_oproj_kn_enabled() -> bool:
    """Whether opt-in ``(K, N)`` packing of ``attn1.to_out`` is enabled."""
    return _env_bool_flag(WAN_OPROJ_KN_ENV, False)


def wan_oproj_fast_enabled() -> bool:
    """Whether 1x hoisted XLU transpose + rolling-W pipeline is enabled."""
    return _env_bool_flag(WAN_OPROJ_FAST_ENV, False)


def wan_oproj_fuse_ln2_enabled() -> bool:
    """Whether ``oproj_reva2a`` emits fused LN2 ``(mean, inv_std)`` stats."""
    return _env_bool_flag(WAN_OPROJ_FUSE_LN2_ENV, False)


def _resolve_vmem_limit_bytes(
    vmem_limit_bytes: int | None, interpret: bool
) -> int | None:
    if interpret:
        return None
    return DEFAULT_VMEM_LIMIT_BYTES if vmem_limit_bytes is None else vmem_limit_bytes


def _choose_bm(seq_len: int, preferred_bm: int) -> int:
    for cand in (preferred_bm, 512, 256, NUM_LANES):
        if cand >= 256 and cand % NUM_LANES == 0 and seq_len % cand == 0:
            return cand
    if seq_len >= NUM_LANES and seq_len % NUM_LANES == 0:
        return NUM_LANES
    raise ValueError(f"seq_len ({seq_len}) must be a multiple of {NUM_LANES}")


def _choose_block_dim(dim: int, preferred: int) -> int:
    for cand in (preferred, 1280, 1024, 512, 256):
        if (
            cand >= 256
            and cand % NUM_LANES == 0
            and dim % cand == 0
            and (cand // NUM_LANES) * NUM_LANES == cand
        ):
            return cand
    raise ValueError(f"dim ({dim}) must be divisible by >=256 multiple of 128")


def _dma_start(src: Any, dst: Any, sem: Any) -> None:
    pltpu.make_async_copy(src, dst, sem).start()


def _dma_wait(src: Any, dst: Any, sem: Any) -> None:
    pltpu.make_async_copy(src, dst, sem).wait()


def _core_barrier(bsem_ref: Any, peer_id: dict[str, Any]) -> None:
    """Two-phase intra-chip barrier across the ``uly`` TensorCore pair."""
    barrier = pltpu.get_barrier_semaphore()
    pl.semaphore_signal(barrier, device_id=peer_id)
    pl.semaphore_wait(barrier)
    pl.semaphore_signal(bsem_ref.at[0], device_id=peer_id)
    pl.semaphore_wait(bsem_ref.at[0])


# ==============================================================================
# Piece 2: MK-OPROJ-REVA2A (Peer-first D2D Reverse Ulysses A2A + to_out1 + res1)
# ==============================================================================


def _step_mi(step: Any) -> Any:
    return step[0] if isinstance(step, tuple) else step.index[0]


def _emit_oproj_epilogue(
    acc: jax.Array,
    b_row_bf16: jax.Array,
    g_row_bf16: jax.Array,
    x_ref: Any,
    out_ref: Any,
    *,
    sm: int,
    sn: int,
    sub_m: int,
    sub_n: int,
    sub_rows: int,
    si: int,
    n_s: int,
    ci: Any,
    mi: Any,
    dim: int,
    ln_eps: float,
    stats_vmem: Any | None = None,
    stats_out_vmem: Any | None = None,
) -> None:
    """Write ``x + gate * (o + b)`` to ``out_ref`` and optionally update LN2 stats."""
    collect_stats = stats_vmem is not None
    s1_chunks: list[jax.Array] = []
    s2_chunks: list[jax.Array] = []
    for r_off in range(0, sub_m, sub_rows):
        r_acc = slice(r_off, r_off + sub_rows)
        r_sl = slice(sm + r_off, sm + r_off + sub_rows)
        o_bf16 = acc[r_acc, :].astype(jnp.bfloat16) + b_row_bf16
        gated_bf16 = o_bf16 * g_row_bf16
        x_out = x_ref[r_sl, sn : sn + sub_n] + gated_bf16
        out_ref[r_sl, sn : sn + sub_n] = x_out
        if collect_stats:
            xf = x_out.astype(jnp.float32)
            s1_chunks.append(jnp.sum(xf, axis=-1, keepdims=True))
            s2_chunks.append(jnp.sum(xf * xf, axis=-1, keepdims=True))

    if not collect_stats:
        return

    s1_sm = jnp.concatenate(s1_chunks, axis=0).reshape(1, sub_m)
    s2_sm = jnp.concatenate(s2_chunks, axis=0).reshape(1, sub_m)
    mi_sl = pl.ds(mi, 1)
    sm_sl = slice(sm, sm + sub_m)

    if isinstance(ci, int):
        if ci == 0 and si == 0:
            cur1, cur2 = s1_sm, s2_sm
        else:
            cur1 = stats_vmem[0, mi_sl, sm_sl] + s1_sm
            cur2 = stats_vmem[1, mi_sl, sm_sl] + s2_sm
        stats_vmem[0, mi_sl, sm_sl] = cur1
        stats_vmem[1, mi_sl, sm_sl] = cur2
        if ci == 1 and si == n_s - 1 and stats_out_vmem is not None:
            st_slot = mi & 1
            inv_d = jnp.float32(1.0 / dim)
            mean = (cur1 * inv_d).reshape(sub_m, 1)
            mean_x2 = (cur2 * inv_d).reshape(sub_m, 1)
            var = jnp.maximum(mean_x2 - mean * mean, jnp.float32(0.0))
            inv_std = lax.rsqrt(var + jnp.float32(ln_eps))
            stats_out_vmem[st_slot, 0, sm : sm + sub_m, :] = mean
            stats_out_vmem[st_slot, 1, sm : sm + sub_m, :] = inv_std
        return

    if si == 0:
        cur1 = jnp.where(ci == 0, s1_sm, stats_vmem[0, mi_sl, sm_sl] + s1_sm)
        cur2 = jnp.where(ci == 0, s2_sm, stats_vmem[1, mi_sl, sm_sl] + s2_sm)
    else:
        cur1 = stats_vmem[0, mi_sl, sm_sl] + s1_sm
        cur2 = stats_vmem[1, mi_sl, sm_sl] + s2_sm
    stats_vmem[0, mi_sl, sm_sl] = cur1
    stats_vmem[1, mi_sl, sm_sl] = cur2

    if si == n_s - 1 and stats_out_vmem is not None:
        st_slot = mi & 1

        @pl.when(ci == 1)
        def _write_tile_stats() -> None:
            inv_d = jnp.float32(1.0 / dim)
            mean = (cur1 * inv_d).reshape(sub_m, 1)
            mean_x2 = (cur2 * inv_d).reshape(sub_m, 1)
            var = jnp.maximum(mean_x2 - mean * mean, jnp.float32(0.0))
            inv_std = lax.rsqrt(var + jnp.float32(ln_eps))
            stats_out_vmem[st_slot, 0, sm : sm + sub_m, :] = mean
            stats_out_vmem[st_slot, 1, sm : sm + sub_m, :] = inv_std


def _wait_prev_tile_stats(
    mi: Any,
    bm: int,
    stats_out_vmem: Any,
    mean_hbm: Any,
    inv_std_hbm: Any,
    stats_sems: Any,
) -> None:
    st_slot = mi & 1

    @pl.when(mi >= 2)
    def _wait() -> None:
        prev_sl = pl.ds(pl.multiple_of((mi - 2) * bm, NUM_LANES), bm)
        _dma_wait(
            stats_out_vmem.at[st_slot, 0],
            mean_hbm.at[prev_sl, :],
            stats_sems.at[st_slot * 2],
        )
        _dma_wait(
            stats_out_vmem.at[st_slot, 1],
            inv_std_hbm.at[prev_sl, :],
            stats_sems.at[st_slot * 2 + 1],
        )


def _start_cur_tile_stats(
    mi: Any,
    bm: int,
    stats_out_vmem: Any,
    mean_hbm: Any,
    inv_std_hbm: Any,
    stats_sems: Any,
) -> None:
    st_slot = mi & 1
    cur_sl = pl.ds(pl.multiple_of(mi * bm, NUM_LANES), bm)
    _dma_start(
        stats_out_vmem.at[st_slot, 0],
        mean_hbm.at[cur_sl, :],
        stats_sems.at[st_slot * 2],
    )
    _dma_start(
        stats_out_vmem.at[st_slot, 1],
        inv_std_hbm.at[cur_sl, :],
        stats_sems.at[st_slot * 2 + 1],
    )


def _wait_tail_stats(
    n_m: int,
    bm: int,
    stats_out_vmem: Any,
    mean_hbm: Any,
    inv_std_hbm: Any,
    stats_sems: Any,
) -> None:
    for tail_mi in range(max(0, n_m - 2), n_m):
        t_slot = tail_mi & 1
        t_sl = pl.ds(pl.multiple_of(tail_mi * bm, NUM_LANES), bm)
        _dma_wait(
            stats_out_vmem.at[t_slot, 0],
            mean_hbm.at[t_sl, :],
            stats_sems.at[t_slot * 2],
        )
        _dma_wait(
            stats_out_vmem.at[t_slot, 1],
            inv_std_hbm.at[t_sl, :],
            stats_sems.at[t_slot * 2 + 1],
        )


def _oproj_reva2a_kernel(
    out_ring_hbm: jax.Ref,  # (2, K_u, S_local) BF16
    w_o_hbm: jax.Ref,  # (D, D) BF16 (K, N)
    b_o_hbm: jax.Ref,  # (8, D) FP32
    x_res_hbm: jax.Ref,  # (S_local, D) BF16
    gate_hbm: jax.Ref,  # (8, D) FP32
    out_hbm: jax.Ref,  # (S_local, D) BF16
    peer_recv_hbm: jax.Ref,  # (K_u, S_local) BF16 HBM scratch
    *rest: jax.Ref,
    seq_len: int,
    dim: int,
    k_u: int,
    bm: int,
    bn: int,
    bk: int,
    uly_axis: str,
    weights_kn: bool = True,
    fuse_ln2: bool = False,
    ln_eps: float = 1e-6,
    interpret: bool = False,
) -> None:
    """Overlaps intra-chip D2D reverse-Ulysses A2A with ``to_out1 + gate1 * o + x``.

    Streams ``N`` in two ``D // 2 = 2560`` halves so ``W_o`` (``52.4 MB``) is
    read from HBM **once** total, keeping ``(5120, 2560)`` BF16 (``25 MiB``)
    resident in VMEM while ``emit_pipeline`` streams ``(2560, bm)`` activations
    and accumulates ``(256, 256)`` FP32 tiles strictly in VREGs (zero VMEM
    accumulator spills).
    """
    del bn, bk  # Fixed N-half=dim//2 and VREG sub-tiles (256x256).
    if fuse_ln2:
        mean_hbm: Any = rest[0]
        inv_std_hbm: Any = rest[1]
        send_sems, recv_sems, local_sems, bsem, stats_sems = rest[2:]
    else:
        mean_hbm = inv_std_hbm = stats_sems = None
        send_sems, recv_sems, local_sems, bsem = rest

    u = lax.axis_index(uly_axis)
    peer_u = 1 - u
    peer_id = {uly_axis: peer_u}

    n_half_dim = dim // 2
    n_m = seq_len // bm
    n_m_pad8 = ((n_m + 7) // 8) * 8
    sub_m = 256 if bm >= 256 and bm % 256 == 0 else bm
    sub_n = 256
    n_s = n_half_dim // sub_n
    sub_rows = min(LN_SUB_ROWS, sub_m)
    bk_step = 1280 if k_u % 1280 == 0 else (1024 if k_u % 1024 == 0 else 512)
    n_k_half = k_u // bk_step
    assert k_u * 2 == dim and k_u % bk_step == 0 and n_half_dim % sub_n == 0

    _core_barrier(bsem, peer_id)

    def _start_remote_tile(mi: Any) -> None:
        s_sl = pl.ds(pl.multiple_of(mi * bm, NUM_LANES), bm)
        pltpu.make_async_remote_copy(
            src_ref=out_ring_hbm.at[peer_u, :, s_sl],
            dst_ref=peer_recv_hbm.at[:, s_sl],
            send_sem=send_sems.at[mi],
            recv_sem=recv_sems.at[mi],
            device_id=peer_id,
        ).start()

    def _wait_remote_tile(mi: Any) -> None:
        s_sl = pl.ds(pl.multiple_of(mi * bm, NUM_LANES), bm)
        pltpu.make_async_remote_copy(
            src_ref=out_ring_hbm.at[peer_u, :, s_sl],
            dst_ref=peer_recv_hbm.at[:, s_sl],
            send_sem=send_sems.at[mi],
            recv_sem=recv_sems.at[mi],
            device_id=peer_id,
        ).wait()

    def body(
        b_o_vmem: Any,
        gate_vmem: Any,
        w_half_vmem: Any,
        peer_vmem: Any,
        *opt_stats_vmem: Any,
    ) -> None:
        if fuse_ln2:
            stats_vmem, stats_out_vmem = opt_stats_vmem
        else:
            stats_vmem = stats_out_vmem = None

        _dma_start(b_o_hbm, b_o_vmem, local_sems.at[0])
        _dma_start(gate_hbm, gate_vmem, local_sems.at[0])

        # Kick off first 4 D2D peer tiles immediately so they fly during W0 load.
        prefetch_ahead = min(4, n_m)
        for p in range(prefetch_ahead):
            _start_remote_tile(p)

        _dma_wait(b_o_hbm, b_o_vmem, local_sems.at[0])
        _dma_wait(gate_hbm, gate_vmem, local_sems.at[0])

        own_k_off = u * k_u
        peer_k_off = peer_u * k_u

        # Half 0: overlap D2D peer receive + manual peer VMEM double-buffering.
        w0_hbm = (
            w_o_hbm.at[:, pl.ds(0, n_half_dim)]
            if weights_kn
            else w_o_hbm.at[pl.ds(0, n_half_dim), :]
        )
        _dma_start(w0_hbm, w_half_vmem, local_sems.at[0])
        _dma_wait(w0_hbm, w_half_vmem, local_sems.at[0])
        _wait_remote_tile(0)
        _dma_start(
            peer_recv_hbm.at[:, pl.ds(0, bm)],
            peer_vmem.at[0],
            local_sems.at[1],
        )

        def _half0_body(step: Any, own_ref: Any, x_ref: Any, out_ref: Any) -> None:
            mi = _step_mi(step)
            slot = mi & 1

            if prefetch_ahead < n_m:
                lax.cond(
                    mi + prefetch_ahead < n_m,
                    lambda: _start_remote_tile(mi + prefetch_ahead),
                    lambda: None,
                )

            s_sl = pl.ds(pl.multiple_of(mi * bm, NUM_LANES), bm)
            _dma_wait(
                peer_recv_hbm.at[:, s_sl], peer_vmem.at[slot], local_sems.at[1 + slot]
            )

            def _prefetch_peer_next() -> None:
                n_sl = pl.ds(pl.multiple_of((mi + 1) * bm, NUM_LANES), bm)
                _wait_remote_tile(mi + 1)
                _dma_start(
                    peer_recv_hbm.at[:, n_sl],
                    peer_vmem.at[1 - slot],
                    local_sems.at[1 + (1 - slot)],
                )

            lax.cond(mi + 1 < n_m, _prefetch_peer_next, lambda: None)

            for si in range(n_s):
                sn = si * sub_n
                b_row_bf16 = b_o_vmem[0:1, sn : sn + sub_n].astype(jnp.bfloat16)
                g_row_bf16 = gate_vmem[0:1, sn : sn + sub_n].astype(jnp.bfloat16)
                for sm in range(0, bm, sub_m):
                    acc = jnp.zeros((sub_m, sub_n), dtype=jnp.float32)
                    for ki in range(n_k_half):
                        k_sl = slice(ki * bk_step, (ki + 1) * bk_step)
                        k_own = pl.ds(
                            pl.multiple_of(own_k_off + ki * bk_step, NUM_LANES), bk_step
                        )
                        k_peer = pl.ds(
                            pl.multiple_of(peer_k_off + ki * bk_step, NUM_LANES),
                            bk_step,
                        )
                        if weights_kn:
                            acc = acc + lax.dot_general(
                                own_ref[k_sl, sm : sm + sub_m],
                                w_half_vmem[k_own, sn : sn + sub_n],
                                _TN_DIM_NUMBERS,
                                preferred_element_type=jnp.float32,
                            )
                            acc = acc + lax.dot_general(
                                peer_vmem[slot, k_sl, sm : sm + sub_m],
                                w_half_vmem[k_peer, sn : sn + sub_n],
                                _TN_DIM_NUMBERS,
                                preferred_element_type=jnp.float32,
                            )
                        else:
                            acc = acc + lax.dot_general(
                                own_ref[k_sl, sm : sm + sub_m],
                                w_half_vmem[sn : sn + sub_n, k_own],
                                _KN_T_DIM_NUMBERS,
                                preferred_element_type=jnp.float32,
                            )
                            acc = acc + lax.dot_general(
                                peer_vmem[slot, k_sl, sm : sm + sub_m],
                                w_half_vmem[sn : sn + sub_n, k_peer],
                                _KN_T_DIM_NUMBERS,
                                preferred_element_type=jnp.float32,
                            )
                    _emit_oproj_epilogue(
                        acc,
                        b_row_bf16,
                        g_row_bf16,
                        x_ref,
                        out_ref,
                        sm=sm,
                        sn=sn,
                        sub_m=sub_m,
                        sub_n=sub_n,
                        sub_rows=sub_rows,
                        si=si,
                        n_s=n_s,
                        ci=0,
                        mi=mi,
                        dim=dim,
                        ln_eps=ln_eps,
                        stats_vmem=stats_vmem,
                        stats_out_vmem=stats_out_vmem,
                    )

        if not interpret:
            pltpu.emit_pipeline(
                _half0_body,
                grid=(n_m,),
                in_specs=[
                    pl.BlockSpec((k_u, bm), lambda mi: (0, mi)),
                    pl.BlockSpec((bm, n_half_dim), lambda mi: (mi, 0)),
                ],
                out_specs=[pl.BlockSpec((bm, n_half_dim), lambda mi: (mi, 0))],
                _explicit_indices=True,
            )(
                out_ring_hbm.at[u],
                x_res_hbm,
                out_hbm.at[:, pl.ds(0, n_half_dim)],
            )
        else:

            def _interp_h0(own_v: Any, x_v: Any, out_v: Any) -> None:
                for mi_i in range(n_m):
                    m_sl = pl.ds(mi_i * bm, bm)
                    pltpu.sync_copy(out_ring_hbm.at[u, :, m_sl], own_v)
                    pltpu.sync_copy(x_res_hbm.at[m_sl, pl.ds(0, n_half_dim)], x_v)
                    _half0_body((jnp.int32(mi_i),), own_v, x_v, out_v)
                    pltpu.sync_copy(out_v, out_hbm.at[m_sl, pl.ds(0, n_half_dim)])

            pl.run_scoped(
                _interp_h0,
                pltpu.VMEM((k_u, bm), jnp.bfloat16),
                pltpu.VMEM((bm, n_half_dim), jnp.bfloat16),
                pltpu.VMEM((bm, n_half_dim), jnp.bfloat16),
            )

        # Half 1: peer_recv_hbm is already 100% resident in local HBM!
        w1_hbm = (
            w_o_hbm.at[:, pl.ds(n_half_dim, n_half_dim)]
            if weights_kn
            else w_o_hbm.at[pl.ds(n_half_dim, n_half_dim), :]
        )
        _dma_start(w1_hbm, w_half_vmem, local_sems.at[0])
        _dma_wait(w1_hbm, w_half_vmem, local_sems.at[0])

        def _half1_body(
            step: Any, own_ref: Any, peer_ref: Any, x_ref: Any, out_ref: Any
        ) -> None:
            mi = _step_mi(step)
            for si in range(n_s):
                sn = si * sub_n
                b_row_bf16 = b_o_vmem[
                    0:1, n_half_dim + sn : n_half_dim + sn + sub_n
                ].astype(jnp.bfloat16)
                g_row_bf16 = gate_vmem[
                    0:1, n_half_dim + sn : n_half_dim + sn + sub_n
                ].astype(jnp.bfloat16)
                if fuse_ln2 and si == n_s - 1:
                    _wait_prev_tile_stats(
                        mi, bm, stats_out_vmem, mean_hbm, inv_std_hbm, stats_sems
                    )
                for sm in range(0, bm, sub_m):
                    acc = jnp.zeros((sub_m, sub_n), dtype=jnp.float32)
                    for ki in range(n_k_half):
                        k_sl = slice(ki * bk_step, (ki + 1) * bk_step)
                        k_own = pl.ds(
                            pl.multiple_of(own_k_off + ki * bk_step, NUM_LANES), bk_step
                        )
                        k_peer = pl.ds(
                            pl.multiple_of(peer_k_off + ki * bk_step, NUM_LANES),
                            bk_step,
                        )
                        if weights_kn:
                            acc = acc + lax.dot_general(
                                own_ref[k_sl, sm : sm + sub_m],
                                w_half_vmem[k_own, sn : sn + sub_n],
                                _TN_DIM_NUMBERS,
                                preferred_element_type=jnp.float32,
                            )
                            acc = acc + lax.dot_general(
                                peer_ref[k_sl, sm : sm + sub_m],
                                w_half_vmem[k_peer, sn : sn + sub_n],
                                _TN_DIM_NUMBERS,
                                preferred_element_type=jnp.float32,
                            )
                        else:
                            acc = acc + lax.dot_general(
                                own_ref[k_sl, sm : sm + sub_m],
                                w_half_vmem[sn : sn + sub_n, k_own],
                                _KN_T_DIM_NUMBERS,
                                preferred_element_type=jnp.float32,
                            )
                            acc = acc + lax.dot_general(
                                peer_ref[k_sl, sm : sm + sub_m],
                                w_half_vmem[sn : sn + sub_n, k_peer],
                                _KN_T_DIM_NUMBERS,
                                preferred_element_type=jnp.float32,
                            )
                    _emit_oproj_epilogue(
                        acc,
                        b_row_bf16,
                        g_row_bf16,
                        x_ref,
                        out_ref,
                        sm=sm,
                        sn=sn,
                        sub_m=sub_m,
                        sub_n=sub_n,
                        sub_rows=sub_rows,
                        si=si,
                        n_s=n_s,
                        ci=1,
                        mi=mi,
                        dim=dim,
                        ln_eps=ln_eps,
                        stats_vmem=stats_vmem,
                        stats_out_vmem=stats_out_vmem,
                    )
                if fuse_ln2 and si == n_s - 1:
                    _start_cur_tile_stats(
                        mi, bm, stats_out_vmem, mean_hbm, inv_std_hbm, stats_sems
                    )

        if not interpret:
            pltpu.emit_pipeline(
                _half1_body,
                grid=(n_m,),
                in_specs=[
                    pl.BlockSpec((k_u, bm), lambda mi: (0, mi)),
                    pl.BlockSpec((k_u, bm), lambda mi: (0, mi)),
                    pl.BlockSpec((bm, n_half_dim), lambda mi: (mi, 1)),
                ],
                out_specs=[pl.BlockSpec((bm, n_half_dim), lambda mi: (mi, 0))],
                _explicit_indices=True,
            )(
                out_ring_hbm.at[u],
                peer_recv_hbm,
                x_res_hbm,
                out_hbm.at[:, pl.ds(n_half_dim, n_half_dim)],
            )
        else:

            def _interp_h1(own_v: Any, peer_v: Any, x_v: Any, out_v: Any) -> None:
                for mi_i in range(n_m):
                    m_sl = pl.ds(mi_i * bm, bm)
                    pltpu.sync_copy(out_ring_hbm.at[u, :, m_sl], own_v)
                    pltpu.sync_copy(peer_recv_hbm.at[:, m_sl], peer_v)
                    pltpu.sync_copy(
                        x_res_hbm.at[m_sl, pl.ds(n_half_dim, n_half_dim)], x_v
                    )
                    _half1_body((jnp.int32(mi_i),), own_v, peer_v, x_v, out_v)
                    pltpu.sync_copy(
                        out_v, out_hbm.at[m_sl, pl.ds(n_half_dim, n_half_dim)]
                    )

            pl.run_scoped(
                _interp_h1,
                pltpu.VMEM((k_u, bm), jnp.bfloat16),
                pltpu.VMEM((k_u, bm), jnp.bfloat16),
                pltpu.VMEM((bm, n_half_dim), jnp.bfloat16),
                pltpu.VMEM((bm, n_half_dim), jnp.bfloat16),
            )

        if fuse_ln2:
            _wait_tail_stats(n_m, bm, stats_out_vmem, mean_hbm, inv_std_hbm, stats_sems)

    w_vmem_shape = (dim, n_half_dim) if weights_kn else (n_half_dim, dim)
    scoped_shapes: list[Any] = [
        pltpu.VMEM((NUM_SUBLANES, dim), jnp.float32),
        pltpu.VMEM((NUM_SUBLANES, dim), jnp.float32),
        pltpu.VMEM(w_vmem_shape, jnp.bfloat16),
        pltpu.VMEM((2, k_u, bm), jnp.bfloat16),
    ]
    if fuse_ln2:
        scoped_shapes.extend(
            [
                pltpu.VMEM((2, n_m_pad8, bm), jnp.float32),
                pltpu.VMEM((2, 2, bm, 1), jnp.float32),
            ]
        )
    pl.run_scoped(body, *scoped_shapes)
    _core_barrier(bsem, peer_id)


def _oproj_reva2a_kernel_fast(
    out_ring_hbm: jax.Ref,  # (2, K_u, S_local) BF16
    w_o_hbm: jax.Ref,  # (D, D) BF16
    b_o_hbm: jax.Ref,  # (8, D) FP32
    x_res_hbm: jax.Ref,  # (S_local, D) BF16
    gate_hbm: jax.Ref,  # (8, D) FP32
    out_hbm: jax.Ref,  # (S_local, D) BF16
    peer_recv_hbm: jax.Ref,  # (K_u, S_local) BF16 HBM scratch
    *rest: jax.Ref,
    seq_len: int,
    dim: int,
    k_u: int,
    bm: int,
    bn: int,
    bk: int,
    uly_axis: str,
    weights_kn: bool = True,
    fuse_ln2: bool = False,
    ln_eps: float = 1e-6,
    interpret: bool = False,
) -> None:
    """Fast ``MK-OPROJ-REVA2A``: 1x hoisted ``.T`` + single ``(2, n_m)`` rolling-W."""
    del bn, bk
    if fuse_ln2:
        mean_hbm: Any = rest[0]
        inv_std_hbm: Any = rest[1]
        send_sems, recv_sems, local_sems, bsem, w_sems, stats_sems = rest[2:]
    else:
        mean_hbm = inv_std_hbm = stats_sems = None
        send_sems, recv_sems, local_sems, bsem, w_sems = rest

    u = lax.axis_index(uly_axis)
    peer_u = 1 - u
    peer_id = {uly_axis: peer_u}

    n_half_dim = dim // 2
    n_m = seq_len // bm
    n_m_pad8 = ((n_m + 7) // 8) * 8
    sub_m = 256 if bm >= 256 and bm % 256 == 0 else bm
    sub_n = 256
    n_s = n_half_dim // sub_n
    sub_rows = min(LN_SUB_ROWS, sub_m)
    bk_step = 1280 if k_u % 1280 == 0 else (1024 if k_u % 1024 == 0 else 512)
    n_k_half = k_u // bk_step
    assert k_u * 2 == dim and k_u % bk_step == 0 and n_half_dim % sub_n == 0

    _core_barrier(bsem, peer_id)

    def _start_remote_tile(mi: Any) -> None:
        s_sl = pl.ds(pl.multiple_of(mi * bm, NUM_LANES), bm)
        pltpu.make_async_remote_copy(
            src_ref=out_ring_hbm.at[peer_u, :, s_sl],
            dst_ref=peer_recv_hbm.at[:, s_sl],
            send_sem=send_sems.at[mi],
            recv_sem=recv_sems.at[mi],
            device_id=peer_id,
        ).start()

    def _wait_remote_tile(mi: Any) -> None:
        s_sl = pl.ds(pl.multiple_of(mi * bm, NUM_LANES), bm)
        pltpu.make_async_remote_copy(
            src_ref=out_ring_hbm.at[peer_u, :, s_sl],
            dst_ref=peer_recv_hbm.at[:, s_sl],
            send_sem=send_sems.at[mi],
            recv_sem=recv_sems.at[mi],
            device_id=peer_id,
        ).wait()

    def _w_hbm_slice(c_idx: Any, si: int) -> Any:
        off = c_idx * n_half_dim + si * sub_n
        if weights_kn:
            return w_o_hbm.at[:, pl.ds(pl.multiple_of(off, NUM_LANES), sub_n)]
        return w_o_hbm.at[pl.ds(pl.multiple_of(off, NUM_SUBLANES), sub_n), :]

    def body(
        b_o_vmem: Any,
        gate_vmem: Any,
        w_vmem: Any,
        peer_vmem: Any,
        own_t_vmem: Any,
        peer_t_vmem: Any,
        *opt_stats_vmem: Any,
    ) -> None:
        if fuse_ln2:
            stats_vmem, stats_out_vmem = opt_stats_vmem
        else:
            stats_vmem = stats_out_vmem = None

        _dma_start(b_o_hbm, b_o_vmem, local_sems.at[0])
        _dma_start(gate_hbm, gate_vmem, local_sems.at[0])

        prefetch_ahead = min(4, n_m)
        for p in range(prefetch_ahead):
            _start_remote_tile(p)

        # Start W0 slice DMAs early so they fly concurrently with b_o/gate/D2D tile 0.
        for si in range(n_s):
            _dma_start(_w_hbm_slice(0, si), w_vmem.at[si], w_sems.at[si])

        _dma_wait(b_o_hbm, b_o_vmem, local_sems.at[0])
        _dma_wait(gate_hbm, gate_vmem, local_sems.at[0])
        _wait_remote_tile(0)
        _dma_start(
            peer_recv_hbm.at[:, pl.ds(0, bm)],
            peer_vmem.at[0],
            local_sems.at[1],
        )

        own_k_off = u * k_u
        peer_k_off = peer_u * k_u

        def _unified_body(
            ci: Any, mi: Any, own_ref: Any, x_ref: Any, out_ref: Any
        ) -> None:
            t = ci * n_m + mi
            slot = t & 1

            if prefetch_ahead < n_m:

                @pl.when((ci == 0) & (mi + prefetch_ahead < n_m))
                def _kick_remote() -> None:
                    _start_remote_tile(mi + prefetch_ahead)

            s_sl = pl.ds(pl.multiple_of(mi * bm, NUM_LANES), bm)
            _dma_wait(
                peer_recv_hbm.at[:, s_sl], peer_vmem.at[slot], local_sems.at[1 + slot]
            )

            @pl.when(t + 1 < 2 * n_m)
            def _prefetch_peer_next() -> None:
                next_mi = jnp.where(mi + 1 < n_m, mi + 1, 0)

                @pl.when((ci == 0) & (mi + 1 < n_m))
                def _wait_next_remote() -> None:
                    _wait_remote_tile(next_mi)

                n_sl = pl.ds(pl.multiple_of(next_mi * bm, NUM_LANES), bm)
                _dma_start(
                    peer_recv_hbm.at[:, n_sl],
                    peer_vmem.at[1 - slot],
                    local_sems.at[1 + (1 - slot)],
                )

            # Hoist .T ONCE per tile into contiguous VMEM scratch (10x less XLU).
            for sm in range(0, bm, sub_m):
                for ki in range(n_k_half):
                    k_sl = slice(ki * bk_step, (ki + 1) * bk_step)
                    own_t_vmem[sm : sm + sub_m, k_sl] = own_ref[k_sl, sm : sm + sub_m].T
                    peer_t_vmem[sm : sm + sub_m, k_sl] = peer_vmem[
                        slot, k_sl, sm : sm + sub_m
                    ].T

            def _run_slice(si: int) -> None:
                sn = si * sub_n
                n_col = pl.ds(pl.multiple_of(ci * n_half_dim + sn, NUM_LANES), sub_n)
                b_row_bf16 = b_o_vmem[0:1, n_col].astype(jnp.bfloat16)
                g_row_bf16 = gate_vmem[0:1, n_col].astype(jnp.bfloat16)

                if fuse_ln2 and si == n_s - 1:

                    @pl.when(ci == 1)
                    def _wait_st() -> None:
                        _wait_prev_tile_stats(
                            mi, bm, stats_out_vmem, mean_hbm, inv_std_hbm, stats_sems
                        )

                for sm in range(0, bm, sub_m):
                    acc = jnp.zeros((sub_m, sub_n), dtype=jnp.float32)
                    for ki in range(n_k_half):
                        k_sl = slice(ki * bk_step, (ki + 1) * bk_step)
                        k_own = pl.ds(
                            pl.multiple_of(own_k_off + ki * bk_step, NUM_LANES), bk_step
                        )
                        k_peer = pl.ds(
                            pl.multiple_of(peer_k_off + ki * bk_step, NUM_LANES),
                            bk_step,
                        )
                        if weights_kn:
                            acc = acc + lax.dot(
                                own_t_vmem[sm : sm + sub_m, k_sl],
                                w_vmem[si, k_own, :],
                                preferred_element_type=jnp.float32,
                            )
                            acc = acc + lax.dot(
                                peer_t_vmem[sm : sm + sub_m, k_sl],
                                w_vmem[si, k_peer, :],
                                preferred_element_type=jnp.float32,
                            )
                        else:
                            acc = acc + lax.dot_general(
                                own_t_vmem[sm : sm + sub_m, k_sl],
                                w_vmem[si, :, k_own],
                                _NT_DIM_NUMBERS,
                                preferred_element_type=jnp.float32,
                            )
                            acc = acc + lax.dot_general(
                                peer_t_vmem[sm : sm + sub_m, k_sl],
                                w_vmem[si, :, k_peer],
                                _NT_DIM_NUMBERS,
                                preferred_element_type=jnp.float32,
                            )
                    _emit_oproj_epilogue(
                        acc,
                        b_row_bf16,
                        g_row_bf16,
                        x_ref,
                        out_ref,
                        sm=sm,
                        sn=sn,
                        sub_m=sub_m,
                        sub_n=sub_n,
                        sub_rows=sub_rows,
                        si=si,
                        n_s=n_s,
                        ci=ci,
                        mi=mi,
                        dim=dim,
                        ln_eps=ln_eps,
                        stats_vmem=stats_vmem,
                        stats_out_vmem=stats_out_vmem,
                    )

                if fuse_ln2 and si == n_s - 1:

                    @pl.when(ci == 1)
                    def _start_st() -> None:
                        _start_cur_tile_stats(
                            mi, bm, stats_out_vmem, mean_hbm, inv_std_hbm, stats_sems
                        )

            if n_m == 1:
                for si in range(n_s):
                    _dma_wait(_w_hbm_slice(ci, si), w_vmem.at[si], w_sems.at[si])
                    _run_slice(si)

                    @pl.when(ci == 0)
                    def _pf_single(_si: int = si) -> None:
                        _dma_start(_w_hbm_slice(1, _si), w_vmem.at[_si], w_sems.at[_si])

                return

            is_first = mi == 0
            is_last = mi == n_m - 1
            is_steady = (~is_first) & (~is_last)

            @pl.when(is_steady)
            def _steady() -> None:
                for si in range(n_s):
                    _run_slice(si)

            @pl.when(is_first)
            def _first() -> None:
                for si in range(n_s):
                    _dma_wait(_w_hbm_slice(ci, si), w_vmem.at[si], w_sems.at[si])
                    _run_slice(si)

            @pl.when(is_last)
            def _last() -> None:
                for si in range(n_s):
                    _run_slice(si)

                    @pl.when(ci == 0)
                    def _pf(_si: int = si) -> None:
                        _dma_start(_w_hbm_slice(1, _si), w_vmem.at[_si], w_sems.at[_si])

        if not interpret:

            def _ep_body(own_ref: Any, x_ref: Any, out_ref: Any) -> None:
                _unified_body(
                    pl.program_id(0), pl.program_id(1), own_ref, x_ref, out_ref
                )

            pltpu.emit_pipeline(
                _ep_body,
                grid=(2, n_m),
                in_specs=[
                    pl.BlockSpec((k_u, bm), lambda ci, mi: (0, mi)),
                    pl.BlockSpec((bm, n_half_dim), lambda ci, mi: (mi, ci)),
                ],
                out_specs=[pl.BlockSpec((bm, n_half_dim), lambda ci, mi: (mi, ci))],
            )(
                out_ring_hbm.at[u],
                x_res_hbm,
                out_hbm,
            )
        else:

            def _interp_2d(own_v: Any, x_v: Any, out_v: Any) -> None:
                for ci_i in range(2):
                    c_sl = pl.ds(ci_i * n_half_dim, n_half_dim)
                    for mi_i in range(n_m):
                        m_sl = pl.ds(mi_i * bm, bm)
                        pltpu.sync_copy(out_ring_hbm.at[u, :, m_sl], own_v)
                        pltpu.sync_copy(x_res_hbm.at[m_sl, c_sl], x_v)
                        _unified_body(
                            jnp.int32(ci_i), jnp.int32(mi_i), own_v, x_v, out_v
                        )
                        pltpu.sync_copy(out_v, out_hbm.at[m_sl, c_sl])

            pl.run_scoped(
                _interp_2d,
                pltpu.VMEM((k_u, bm), jnp.bfloat16),
                pltpu.VMEM((bm, n_half_dim), jnp.bfloat16),
                pltpu.VMEM((bm, n_half_dim), jnp.bfloat16),
            )

        if fuse_ln2:
            _wait_tail_stats(n_m, bm, stats_out_vmem, mean_hbm, inv_std_hbm, stats_sems)

    w_vmem_shape = (n_s, dim, sub_n) if weights_kn else (n_s, sub_n, dim)
    scoped_shapes: list[Any] = [
        pltpu.VMEM((NUM_SUBLANES, dim), jnp.float32),
        pltpu.VMEM((NUM_SUBLANES, dim), jnp.float32),
        pltpu.VMEM(w_vmem_shape, jnp.bfloat16),
        pltpu.VMEM((2, k_u, bm), jnp.bfloat16),
        pltpu.VMEM((bm, k_u), jnp.bfloat16),
        pltpu.VMEM((bm, k_u), jnp.bfloat16),
    ]
    if fuse_ln2:
        scoped_shapes.extend(
            [
                pltpu.VMEM((2, n_m_pad8, bm), jnp.float32),
                pltpu.VMEM((2, 2, bm, 1), jnp.float32),
            ]
        )
    pl.run_scoped(body, *scoped_shapes)
    _core_barrier(bsem, peer_id)


def oproj_reva2a_bhsd(
    out_ring: jax.Array,
    w_o: jax.Array,
    b_o: jax.Array,
    x_res: jax.Array,
    gate: jax.Array,
    *,
    weights_kn: bool = True,
    uly_axis: str = "uly",
    bm: int = DEFAULT_BM,
    bn: int = DEFAULT_BN,
    bk: int = DEFAULT_BK,
    collective_id: int = 7,
    vmem_limit_bytes: int | None = None,
    interpret: bool | Any = False,
    fast: bool | None = None,
    fuse_ln2: bool | None = None,
    ln2_eps: float = 1e-6,
) -> jax.Array | tuple[jax.Array, jax.Array, jax.Array]:
    """Device-local (inside ``shard_map``) ``MK-OPROJ-REVA2A`` over ``uly=2``.

    Args:
        out_ring: ``(U=2, K_u, S_local)`` BF16 (``K_u = D // 2 = 2560``).
        w_o: ``(D, D)`` BF16 ``(K, N)`` projection weight.
        b_o: ``(D,)`` bias.
        x_res: ``(S_local, D)`` BF16 residual input.
        gate: ``(D,)`` or ``(1, D)`` BF16/FP32 self-attention gate.
        fast: Override ``VLLM_OMNI_TPU_WAN_OPROJ_FAST``.
        fuse_ln2: Override ``VLLM_OMNI_TPU_WAN_OPROJ_FUSE_LN2``; when True,
            returns ``(out, mean, inv_std)`` with ``(S_local, 1)`` FP32 stats.
        ln2_eps: LayerNorm epsilon for ``inv_std`` when ``fuse_ln2=True``.
    """
    u_size, k_u, seq_len = out_ring.shape
    dim = x_res.shape[-1]
    if u_size != 2 or k_u * 2 != dim:
        raise ValueError(
            f"MK-OPROJ-REVA2A expects uly=2 with out_ring=(2, {dim // 2}, S), "
            f"got {out_ring.shape}"
        )
    eff_fast = wan_oproj_fast_enabled() if fast is None else bool(fast)
    eff_fuse_ln2 = wan_oproj_fuse_ln2_enabled() if fuse_ln2 is None else bool(fuse_ln2)
    eff_bm = _choose_bm(seq_len, bm)
    eff_bn = _choose_block_dim(dim, bn)
    eff_bk = _choose_block_dim(k_u, bk)
    n_m = seq_len // eff_bm
    n_s = (dim // 2) // 256
    is_interp = bool(interpret)
    vmem_limit = _resolve_vmem_limit_bytes(vmem_limit_bytes, is_interp)

    b_o_8 = jnp.broadcast_to(
        b_o.reshape(-1).astype(jnp.float32)[None, :], (NUM_SUBLANES, dim)
    )
    gate_8 = jnp.broadcast_to(
        gate.reshape(-1).astype(jnp.float32)[None, :], (NUM_SUBLANES, dim)
    )

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    compiler_kwargs: dict[str, Any] = {
        "vmem_limit_bytes": vmem_limit,
        "collective_id": collective_id,
    }
    if not is_interp:
        compiler_kwargs["flags"] = {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True}
        compiler_kwargs["disable_bounds_checks"] = True
        compiler_kwargs["skip_device_barrier"] = True

    out_shapes = [
        jax.ShapeDtypeStruct((seq_len, dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((k_u, seq_len), jnp.bfloat16),
    ]
    out_specs = [hbm, hbm]
    if eff_fuse_ln2:
        out_shapes.extend(
            [
                jax.ShapeDtypeStruct((seq_len, 1), jnp.float32),
                jax.ShapeDtypeStruct((seq_len, 1), jnp.float32),
            ]
        )
        out_specs.extend([hbm, hbm])

    scratch_shapes: list[Any] = [
        pltpu.SemaphoreType.DMA((n_m,)),
        pltpu.SemaphoreType.DMA((n_m,)),
        pltpu.SemaphoreType.DMA((4,)),
        pltpu.SemaphoreType.REGULAR((1,)),
    ]
    if eff_fast:
        scratch_shapes.append(pltpu.SemaphoreType.DMA((n_s,)))
    if eff_fuse_ln2:
        scratch_shapes.append(pltpu.SemaphoreType.DMA((4,)))

    kernel_fn = _oproj_reva2a_kernel_fast if eff_fast else _oproj_reva2a_kernel
    res = pl.pallas_call(
        functools.partial(
            kernel_fn,
            seq_len=seq_len,
            dim=dim,
            k_u=k_u,
            bm=eff_bm,
            bn=eff_bn,
            bk=eff_bk,
            uly_axis=uly_axis,
            weights_kn=weights_kn,
            fuse_ln2=eff_fuse_ln2,
            ln_eps=float(ln2_eps),
            interpret=is_interp,
        ),
        out_shape=out_shapes,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[hbm] * 5,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(**compiler_kwargs),
        interpret=interpret,
    )(out_ring, w_o, b_o_8, x_res, gate_8)
    if eff_fuse_ln2:
        return res[0], res[2], res[3]
    return res[0]


# ==============================================================================
# TorchTPU jax_op Wrappers & Opt-in Runtime Patch Hooks
# ==============================================================================


def _ring_flash_attention_uly_split_v4_or_raise(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    uly_size: int,
    ring_axis: str = "ring",
    uly_axis: str = "uly",
    scale: float | None = None,
    kv_seq_len: int | None = None,
    qk_prescaled: bool | None = None,
    precomputed_stats: jax.Array | None = None,
    precomputed_stats_already_uly_exchanged: bool = False,
    fuse_final_norm: bool | None = None,
) -> jax.Array:
    from vllm_omni_torchtpu.kernels.megakernels import attn_v4 as _attn_v4

    if _attn_v4.attn_v4_enabled() and uly_size == 2 and lax.axis_size(ring_axis) == 2:
        return _attn_v4.ring_flash_attention_uly_split_v4(
            q,
            k,
            v,
            uly_size=uly_size,
            ring_axis=ring_axis,
            uly_axis=uly_axis,
            scale=scale,
            kv_seq_len=kv_seq_len,
            qk_prescaled=qk_prescaled,
            precomputed_stats=precomputed_stats,
            precomputed_stats_already_uly_exchanged=precomputed_stats_already_uly_exchanged,
            fuse_final_norm=fuse_final_norm,
            rev_d2d=False,
        )
    raise NotImplementedError(
        "Non-v4 uly_split_bhsd is not ported in this branch; enable "
        "VLLM_OMNI_TPU_ATTN_V4=1."
    )


@functools.cache
def _oproj_xattn_ring_attn_reva2a_op(
    outer_size: int,
    ring_size: int,
    uly_size: int,
    heads: int,
    head_dim: int,
    qk_prescaled: bool,
    kv_seq_len: int | None,
    has_precomputed_stats: bool,
    fuse_final_norm: bool,
    weights_kn: bool = True,
    fast_oproj: bool = False,
    fuse_ln2: bool = False,
    ln2_eps_bits: int = 0x358637BD,  # 1e-6
) -> Any:
    """Single-``jax_op`` Track D: ring attention + ``MK-OPROJ-REVA2A``."""
    from torch_tpu._internal import pallas as torch_pallas

    mesh = cast(Any, torch).tpu.pallas.get_pallas_mesh(
        axis_names=("batch", "ring", "uly"),
        mesh_shape=(outer_size, ring_size, uly_size),
    )
    spec_qk = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)
    spec_rep = PartitionSpec()
    ln2_eps = struct.unpack("<f", struct.pack("<I", ln2_eps_bits))[0]

    def _run(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        stats: jax.Array | None,
        w_o1: jax.Array,
        b_o1: jax.Array,
        x_res: jax.Array,
        gate1: jax.Array,
        scale: float,
    ) -> jax.Array | tuple[jax.Array, jax.Array, jax.Array]:
        q_u = lax.all_to_all(q, "uly", split_axis=0, concat_axis=0, tiled=True)
        k_u = lax.all_to_all(k, "uly", split_axis=0, concat_axis=0, tiled=True)
        v_u = lax.all_to_all(v, "uly", split_axis=0, concat_axis=0, tiled=True)
        out_ring = _ring_flash_attention_uly_split_v4_or_raise(
            q_u[None],
            k_u[None],
            v_u[None],
            uly_size=uly_size,
            ring_axis="ring",
            uly_axis="uly",
            scale=scale,
            kv_seq_len=kv_seq_len,
            qk_prescaled=qk_prescaled,
            precomputed_stats=stats[None] if stats is not None else None,
            fuse_final_norm=fuse_final_norm,
        )[0]
        s_local = q.shape[1]
        out_ring_2d = out_ring.reshape(
            uly_size, (heads // uly_size) * head_dim, s_local
        )
        return oproj_reva2a_bhsd(
            out_ring_2d,
            w_o1,
            b_o1,
            x_res,
            gate1,
            weights_kn=weights_kn,
            uly_axis="uly",
            fast=fast_oproj,
            fuse_ln2=fuse_ln2,
            ln2_eps=ln2_eps,
        )

    tag = "_st" if has_precomputed_stats else ""
    fast_tag = "_fast" if fast_oproj else ""
    ln2_tag = f"_ln2_{ln2_eps_bits:08x}" if fuse_ln2 else ""
    op_name = (
        f"pallas::wan_mk_attn_reva2a_{outer_size}_{ring_size}_{uly_size}"
        f"_{heads}_{head_dim}_{kv_seq_len or 0}{tag}_{int(weights_kn)}"
        f"{fast_tag}{ln2_tag}"
    )
    out_spec = (spec_2d, spec_2d, spec_2d) if fuse_ln2 else spec_2d
    out_part_specs = (spec_2d, spec_2d, spec_2d) if fuse_ln2 else (spec_2d,)

    def _wrap_out(res: Any) -> Any:
        if fuse_ln2:
            out, m, inv_s = res
            return out[None, None, None], m[None, None, None], inv_s[None, None, None]
        return res[None, None, None]

    def _fake_out(x_res: Any) -> Any:
        if fuse_ln2:
            st_shape = (*x_res.shape[:-1], 1)
            return (
                x_res.new_empty(x_res.shape),
                x_res.new_empty(st_shape, dtype=torch.float32),
                x_res.new_empty(st_shape, dtype=torch.float32),
            )
        return x_res.new_empty(x_res.shape)

    if has_precomputed_stats:

        def _body_st(
            q: jax.Array,
            k: jax.Array,
            v: jax.Array,
            stats: jax.Array,
            w_o1: jax.Array,
            b_o1: jax.Array,
            x_res: jax.Array,
            gate1: jax.Array,
            scale: float,
        ) -> Any:
            return _wrap_out(
                _run(
                    q[0, 0, 0],
                    k[0, 0, 0],
                    v[0, 0, 0],
                    stats[0, 0, 0],
                    w_o1,
                    b_o1,
                    x_res[0, 0, 0],
                    gate1,
                    scale,
                )
            )

        def _fn_st(
            q: jax.Array,
            k: jax.Array,
            v: jax.Array,
            stats: jax.Array,
            w_o1: jax.Array,
            b_o1: jax.Array,
            x_res: jax.Array,
            gate1: jax.Array,
            scale: float,
        ) -> Any:
            return jax.shard_map(
                functools.partial(_body_st, scale=scale),
                mesh=mesh,
                in_specs=(
                    spec_qk,
                    spec_qk,
                    spec_qk,
                    spec_2d,
                    spec_rep,
                    spec_rep,
                    spec_2d,
                    spec_rep,
                ),
                out_specs=out_spec,
                check_vma=False,
            )(q, k, v, stats, w_o1, b_o1, x_res, gate1)

        _fn_st.__annotations__["return"] = (
            tuple[jax.Array, jax.Array, jax.Array] if fuse_ln2 else jax.Array
        )
        op = torch_pallas.jax_op(
            op_name,
            _fn_st,
            mesh=mesh,
            input_partition_specs=(
                spec_qk,
                spec_qk,
                spec_qk,
                spec_2d,
                spec_rep,
                spec_rep,
                spec_2d,
                spec_rep,
                None,
            ),
            output_partition_specs=out_part_specs,
        )
        op.register_fake(
            lambda q, k, v, stats, w_o1, b_o1, x_res, gate1, scale: _fake_out(x_res)
        )
        return op

    def _body(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        w_o1: jax.Array,
        b_o1: jax.Array,
        x_res: jax.Array,
        gate1: jax.Array,
        scale: float,
    ) -> Any:
        return _wrap_out(
            _run(
                q[0, 0, 0],
                k[0, 0, 0],
                v[0, 0, 0],
                None,
                w_o1,
                b_o1,
                x_res[0, 0, 0],
                gate1,
                scale,
            )
        )

    def _fn(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        w_o1: jax.Array,
        b_o1: jax.Array,
        x_res: jax.Array,
        gate1: jax.Array,
        scale: float,
    ) -> Any:
        return jax.shard_map(
            functools.partial(_body, scale=scale),
            mesh=mesh,
            in_specs=(
                spec_qk,
                spec_qk,
                spec_qk,
                spec_rep,
                spec_rep,
                spec_2d,
                spec_rep,
            ),
            out_specs=out_spec,
            check_vma=False,
        )(q, k, v, w_o1, b_o1, x_res, gate1)

    _fn.__annotations__["return"] = (
        tuple[jax.Array, jax.Array, jax.Array] if fuse_ln2 else jax.Array
    )
    op = torch_pallas.jax_op(
        op_name,
        _fn,
        mesh=mesh,
        input_partition_specs=(
            spec_qk,
            spec_qk,
            spec_qk,
            spec_rep,
            spec_rep,
            spec_2d,
            spec_rep,
            None,
        ),
        output_partition_specs=out_part_specs,
    )
    op.register_fake(lambda q, k, v, w_o1, b_o1, x_res, gate1, scale: _fake_out(x_res))
    return op


@functools.cache
def _mk_qkv_attn_reva2a_op(
    outer_size: int,
    ring_size: int,
    uly_size: int,
    heads: int,
    head_dim: int,
    prescale: bool,
    kv_seq_len: int | None,
    fuse_final_norm: bool,
    block_rows: int,
    m_sub: int,
    k_chunk: int,
    n_sub: int,
    weight_layout: str,
    qkv_weights_kn: bool,
    o1_weights_kn: bool,
    fast_oproj: bool = False,
    fuse_ln2: bool = False,
    ln2_eps_bits: int = 0x358637BD,  # 1e-6
) -> Any:
    """Single-``jax_op`` Track C+A+D: ``qkv_rope_d2d`` + ``ring`` + ``oproj_reva2a``."""
    from torch_tpu._internal import pallas as torch_pallas

    from vllm_omni_torchtpu.kernels.megakernels.qkv_rope_d2d import qkv_rope_d2d_jax

    mesh = cast(Any, torch).tpu.pallas.get_pallas_mesh(
        axis_names=("batch", "ring", "uly"),
        mesh_shape=(outer_size, ring_size, uly_size),
    )
    spec_3d = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_1d = PartitionSpec("batch", "ring", "uly", None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)
    spec_rep = PartitionSpec()
    ln2_eps = struct.unpack("<f", struct.pack("<I", ln2_eps_bits))[0]
    out_spec = (spec_2d, spec_2d, spec_2d) if fuse_ln2 else spec_2d
    out_part_specs = (spec_2d, spec_2d, spec_2d) if fuse_ln2 else (spec_2d,)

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
        w_o1: jax.Array,
        b_o1: jax.Array,
        gate1: jax.Array,
        eps_norm1: float,
        eps_qk: float,
        q_scale: float,
        softmax_scale: float,
    ) -> Any:
        def _body(
            x_s: jax.Array,
            sc_s: jax.Array,
            sh_s: jax.Array,
            w_qkv_s: jax.Array,
            b_qkv_s: jax.Array,
            wq_s: jax.Array,
            wk_s: jax.Array,
            cos_s: jax.Array,
            sin_s: jax.Array,
            vl_s: jax.Array,
            w_o1_s: jax.Array,
            b_o1_s: jax.Array,
            gate_s: jax.Array,
        ) -> Any:
            q_u, k_u, v_u, st_u = qkv_rope_d2d_jax(
                x_s[0, 0, 0],
                sc_s[0, 0, 0],
                sh_s[0, 0, 0],
                w_qkv_s,
                b_qkv_s,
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
                weights_kn=qkv_weights_kn,
            )
            s_local = x_s.shape[4]
            q_bhsd = q_u[0].reshape(heads, s_local, head_dim)
            k_bhsd = k_u[0].reshape(heads, s_local, head_dim)
            v_bhsd = v_u[0].reshape(heads, s_local, head_dim)
            st_bhsd = st_u[0].reshape(heads, 2 * head_dim)
            attn_kwargs: dict[str, Any] = {
                "uly_size": uly_size,
                "ring_axis": "ring",
                "uly_axis": "uly",
                "scale": softmax_scale,
                "kv_seq_len": kv_seq_len,
                "qk_prescaled": prescale,
                "precomputed_stats": st_bhsd[None],
                "precomputed_stats_already_uly_exchanged": True,
                "fuse_final_norm": fuse_final_norm,
            }
            out_ring = _ring_flash_attention_uly_split_v4_or_raise(
                q_bhsd[None],
                k_bhsd[None],
                v_bhsd[None],
                **attn_kwargs,
            )[0].reshape(uly_size, (heads // uly_size) * head_dim, s_local)
            res = oproj_reva2a_bhsd(
                out_ring,
                w_o1_s,
                b_o1_s,
                x_s[0, 0, 0, 0],
                gate_s,
                weights_kn=o1_weights_kn,
                uly_axis="uly",
                fast=fast_oproj,
                fuse_ln2=fuse_ln2,
                ln2_eps=ln2_eps,
            )
            if fuse_ln2:
                out, m, inv_s = cast(tuple[jax.Array, jax.Array, jax.Array], res)
                return (
                    out[None, None, None],
                    m[None, None, None],
                    inv_s[None, None, None],
                )
            return cast(jax.Array, res)[None, None, None]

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
                spec_rep,
                spec_rep,
                spec_rep,
            ),
            out_specs=out_spec,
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
            w_o1,
            b_o1,
            gate1,
        )

    fast_tag = "_fast" if fast_oproj else ""
    ln2_tag = f"_ln2_{ln2_eps_bits:08x}" if fuse_ln2 else ""
    op_name = (
        f"pallas::wan_mk_qkv_attn_reva2a_{outer_size}_{ring_size}_{uly_size}"
        f"_{heads}_{head_dim}_{kv_seq_len or 0}_{block_rows}_{m_sub}"
        f"_{int(qkv_weights_kn)}_{int(o1_weights_kn)}_{int(prescale)}"
        f"{fast_tag}{ln2_tag}"
    )
    _fn.__annotations__["return"] = (
        tuple[jax.Array, jax.Array, jax.Array] if fuse_ln2 else jax.Array
    )
    op = torch_pallas.jax_op(
        op_name,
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
            spec_rep,
            spec_rep,
            spec_rep,
            None,
            None,
            None,
            None,
        ),
        output_partition_specs=out_part_specs,
    )

    def _fake_cd(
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
        w_o1: Any,
        b_o1: Any,
        gate1: Any,
        eps_norm1: float,
        eps_qk: float,
        q_scale: float,
        softmax_scale: float,
    ) -> Any:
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
            w_o1,
            b_o1,
            gate1,
            eps_norm1,
            eps_qk,
            q_scale,
            softmax_scale,
        )
        out_f = x.new_empty((*x.shape[:3], x.shape[4], x.shape[5]))
        if fuse_ln2:
            st_shape = (*x.shape[:3], x.shape[4], 1)
            return (
                out_f,
                x.new_empty(st_shape, dtype=torch.float32),
                x.new_empty(st_shape, dtype=torch.float32),
            )
        return out_f

    op.register_fake(_fake_cd)
    return op


def _get_linear_weight_and_bias(
    linear: Any,
) -> tuple[torch.Tensor, torch.Tensor, bool] | None:
    """Returns ``(weight, bias, weights_kn)`` for a TPU BF16 2D linear."""
    from vllm_torchtpu.layers.adapter.linear_common import (
        KEEP_VLLM_LAYOUT_ATTR,
        WEIGHT_FLIPPED_ATTR,
    )

    from vllm_omni_torchtpu.kernels.megakernels import wan_kn_tile_pack

    b = getattr(linear, "bias", None)
    if not isinstance(b, torch.Tensor):
        return None
    cached_kn = wan_kn_tile_pack.get_cached_kn_2d(linear)
    if (
        isinstance(cached_kn, torch.Tensor)
        and cached_kn.device.type == "tpu"
        and cached_kn.dtype == torch.bfloat16
        and cached_kn.ndim == 2
    ):
        return cached_kn, b, True
    w = getattr(linear, "weight", None)
    if (
        not isinstance(w, torch.Tensor)
        or w.device.type != "tpu"
        or w.dtype != torch.bfloat16
        or w.ndim != 2
    ):
        return None
    weights_kn = bool(
        getattr(linear, WEIGHT_FLIPPED_ATTR, False)
        and not getattr(linear, KEEP_VLLM_LAYOUT_ATTR, False)
    )
    return w, b, weights_kn


def _is_oproj_kn_eligible(linear: Any) -> bool:
    """Return True if ``linear`` can be safely packed to ``(K, N)``."""
    from vllm_torchtpu.layers.adapter.linear_common import (
        KEEP_VLLM_LAYOUT_ATTR,
        WEIGHT_FLIPPED_ATTR,
    )

    if getattr(linear, KEEP_VLLM_LAYOUT_ATTR, False):
        return False
    if getattr(linear, WEIGHT_FLIPPED_ATTR, False):
        return False
    if getattr(linear, "tp_size", 1) != 1:
        return False
    qm = getattr(linear, "quant_method", None)
    return qm is None or "Unquantized" in qm.__class__.__name__


def _wrap_oproj_kn_linear(linear: Any) -> None:
    """Wrap ``linear.forward`` so fallback calls remain exact after ``(K, N)`` pack."""
    from vllm_omni_torchtpu.kernels.megakernels import wan_kn_tile_pack

    wan_kn_tile_pack.wrap_kn_2d_linear(
        linear,
        env_name=WAN_OPROJ_KN_ENV,
        wrap_flag=_KN_LINEAR_WRAPPED,
        orig_attr="_tpu_orig_oproj_kn_forward",
    )


def _maybe_pack_oproj_kn(
    linear: Any, w_cur: torch.Tensor, *, replace: bool
) -> tuple[torch.Tensor, bool]:
    """Lazily pack ``linear.weight`` to ``(K, N)`` when eligible."""
    from vllm_omni_torchtpu.kernels.megakernels import wan_kn_tile_pack

    if not _is_oproj_kn_eligible(linear):
        return w_cur, False
    _wrap_oproj_kn_linear(linear)
    w_kn = wan_kn_tile_pack.packed_kn_2d(linear, replace=replace)
    return w_kn, True


def patch_wan_mk_oproj_xattn() -> None:
    """Install opt-in Track D megakernel hook on ``WanTransformerBlock``."""
    if not wan_mk_oproj_reva2a_enabled():
        return
    use_oproj_kn = wan_oproj_kn_enabled()
    replace_oproj_weights = _env_bool_flag(WAN_OPROJ_KN_REPLACE_ENV, True)
    use_oproj_fast = wan_oproj_fast_enabled()

    from vllm_omni.diffusion.attention.backends.abstract import (
        AttentionMetadata,
        VideoTokenLayout,
    )
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )
    from vllm_torchtpu.utils import synchronize_tensors

    from vllm_omni_torchtpu.kernels.megakernels.cross_attn_subblock import (
        _clear_pending_ln2_stats,
        _PendingCrossAttn,
        _set_pending_ln2_stats,
        wan_mk_cross_attn_enabled,
    )

    use_fuse_ln2 = wan_oproj_fuse_ln2_enabled() and wan_mk_cross_attn_enabled()

    current = WanTransformerBlock.forward
    if getattr(current, _BLOCK_PATCHED, False):
        return

    logged_first = False

    def _mk_oproj_xattn_block_forward(
        self: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        hidden_states_mask: torch.Tensor | None = None,
        vsa_dit_seq_shape: tuple[int, int, int] | None = None,
        preserve_vsa_all_blocks: bool = False,
    ) -> torch.Tensor:
        if temb.ndim == 4:
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table.unsqueeze(0) + temb
            ).chunk(6, dim=2)
            shift_msa = shift_msa.squeeze(2)
            scale_msa = scale_msa.squeeze(2)
            gate_msa = gate_msa.squeeze(2)
            c_shift_msa = c_shift_msa.squeeze(2)
            c_scale_msa = c_scale_msa.squeeze(2)
            c_gate_msa = c_gate_msa.squeeze(2)
        else:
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

        use_mk_qkv = False
        try:
            from vllm_omni_torchtpu.kernels.megakernels.qkv_rope_d2d import (
                _mk_qkv_tiling,
                _resolve_to_qkv_kn,
                can_use_mk_qkv,
                wan_mk_qkv_enabled,
                wan_self_attention_mk_qkv,
            )

            use_mk_qkv = (
                temb.ndim != 4
                and wan_mk_qkv_enabled()
                and can_use_mk_qkv(
                    self,
                    hidden_states,
                    scale_msa,
                    shift_msa,
                    rotary_emb=rotary_emb,
                    attn_metadata=self_attn_metadata,
                )
            )
        except ImportError:
            pass

        norm_hidden_states = (
            None
            if use_mk_qkv
            else self.norm1(hidden_states, scale_msa, shift_msa).type_as(hidden_states)
        )

        used_reva2a = False
        o1_kn: bool | None = None
        ln2_mean: torch.Tensor | None = None
        ln2_inv_std: torch.Tensor | None = None
        if (
            hidden_states.device.type == "tpu"
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 3
            and hidden_states.shape[0] == 1
            and hidden_states.shape[1] >= 1024
            and hidden_states.shape[1] % 512 == 0
            and hidden_states.shape[2] == 5120
            and gate_msa.numel() == 5120
        ):
            o1_wb = _get_linear_weight_and_bias(self.attn1.to_out)
            if o1_wb is not None and getattr(self.attn1.dropout, "p", 0.0) == 0.0:
                from vllm_omni_torchtpu import ring_ulysses_bhsd as ru_mod
                from vllm_omni_torchtpu import rope as rope_mod
                from vllm_omni_torchtpu.kernels.diffusion_attention import (
                    kernel as attn_kernel_mod,
                )

                layout = ru_mod.ring_ulysses_layout(
                    self.attn1, hidden_states, self_attn_metadata
                )
                s_local = hidden_states.shape[1]
                kv_seq_len = (
                    ru_mod._ring_padded_kv_seq_len(
                        s_local, ring_size=layout[1], uly_size=layout[2]
                    )
                    if layout is not None
                    else None
                )
                if (
                    layout is not None
                    and layout[1] > 1
                    and layout[2] == 2
                    and ru_mod.can_use_ring_ulysses_bhsd(
                        self.attn1, hidden_states, self_attn_metadata
                    )
                    and rope_mod.can_fuse_qk_norm_rope(
                        self.attn1, hidden_states, rotary_emb
                    )
                    and attn_kernel_mod._uly_split_plan(
                        s_local,
                        kv_seq_len,
                        layout[2],
                        self.attn1.head_dim,
                    )
                    is not None
                ):
                    w_o1, b_o1, o1_kn = o1_wb
                    if use_oproj_kn and not o1_kn:
                        w_o1, o1_kn = _maybe_pack_oproj_kn(
                            self.attn1.to_out,
                            w_o1,
                            replace=replace_oproj_weights,
                        )
                    outer, ring_size, uly_size = layout
                    cos, sin = rotary_emb
                    cos_3d = rope_mod._table_3d(cos, s_local, self.attn1.head_dim)
                    sin_3d = rope_mod._table_3d(sin, s_local, self.attn1.head_dim)
                    prescale = (
                        rope_mod._wan_prescale_qk_enabled()
                        and not getattr(
                            getattr(self.attn1, "attn", None), "causal", False
                        )
                        and getattr(self_attn_metadata, "attn_mask", None) is None
                    )
                    q_scale = (
                        rope_mod._resolve_softmax_scale(self.attn1) * LOG2_E
                        if prescale
                        else 1.0
                    )
                    valid_t = rope_mod._get_valid_local_len_tensor(
                        self.attn1, s_local, hidden_states.device
                    )
                    softmax_scale = rope_mod._resolve_softmax_scale(self.attn1)
                    kv_seq_len = ru_mod._ring_padded_kv_seq_len(
                        s_local, ring_size=ring_size, uly_size=uly_size
                    )
                    extra_op_kw: dict[str, Any] = {}
                    if use_oproj_fast:
                        extra_op_kw["fast_oproj"] = True
                    if use_fuse_ln2:
                        extra_op_kw["fuse_ln2"] = True
                        extra_op_kw["ln2_eps_bits"] = _float_bits(
                            float(getattr(getattr(self, "norm2", None), "eps", 1e-6))
                        )
                    if use_mk_qkv:
                        block_rows, m_sub, k_chunk, n_sub, weight_layout = (
                            _mk_qkv_tiling()
                        )
                        qkv_weights_kn = bool(
                            _resolve_to_qkv_kn(
                                self.attn1.to_qkv, hidden_states.shape[2]
                            )
                        )
                        fused_cd_op = _mk_qkv_attn_reva2a_op(
                            outer,
                            ring_size,
                            uly_size,
                            self.attn1.num_heads,
                            self.attn1.head_dim,
                            prescale,
                            kv_seq_len,
                            True,
                            block_rows,
                            m_sub,
                            k_chunk,
                            n_sub,
                            weight_layout,
                            qkv_weights_kn,
                            bool(o1_kn),
                            **extra_op_kw,
                        )
                        cd_res = fused_cd_op(
                            hidden_states.reshape(1, 1, 1, 1, s_local, 5120),
                            scale_msa.reshape(1, 1, 1, 1, 1, 5120),
                            shift_msa.reshape(1, 1, 1, 1, 1, 5120),
                            self.attn1.to_qkv.weight,
                            self.attn1.to_qkv.bias,
                            self.attn1.norm_q.weight,
                            self.attn1.norm_k.weight,
                            cos_3d.expand(1, s_local, self.attn1.head_dim).reshape(
                                1, 1, 1, 1, s_local, self.attn1.head_dim
                            ),
                            sin_3d.expand(1, s_local, self.attn1.head_dim).reshape(
                                1, 1, 1, 1, s_local, self.attn1.head_dim
                            ),
                            valid_t.reshape(1, 1, 1, 1),
                            w_o1,
                            b_o1,
                            gate_msa,
                            float(getattr(self.norm1, "eps", 1e-6)),
                            float(self.attn1.norm_q.variance_epsilon),
                            float(q_scale),
                            float(softmax_scale),
                        )
                        if use_fuse_ln2:
                            out_t, mean_t, inv_std_t = cd_res
                            hidden_states = out_t.reshape(1, s_local, 5120)
                            ln2_mean = mean_t.reshape(1, s_local, 1)
                            ln2_inv_std = inv_std_t.reshape(1, s_local, 1)
                        else:
                            hidden_states = cd_res.reshape(1, s_local, 5120)
                    else:
                        qkv, _ = self.attn1.to_qkv(norm_hidden_states)
                        stats_op = rope_mod._qkv_norm_rope_bhsd_stats_op(
                            rope_mod._wan_qkv_stats_block_rows(),
                            prescaled=prescale,
                        )
                        if prescale:
                            q_bhsd, k_bhsd, v_bhsd, qkv_stats = stats_op(
                                qkv,
                                self.attn1.norm_q.weight,
                                self.attn1.norm_k.weight,
                                cos_3d,
                                sin_3d,
                                valid_t,
                                self.attn1.norm_q.variance_epsilon,
                                self.attn1.head_dim,
                                q_scale,
                            )
                        else:
                            q_bhsd, k_bhsd, v_bhsd, qkv_stats = stats_op(
                                qkv,
                                self.attn1.norm_q.weight,
                                self.attn1.norm_k.weight,
                                cos_3d,
                                sin_3d,
                                valid_t,
                                self.attn1.norm_q.variance_epsilon,
                                self.attn1.head_dim,
                            )
                        fused_d_op = _oproj_xattn_ring_attn_reva2a_op(
                            outer,
                            ring_size,
                            uly_size,
                            self.attn1.num_heads,
                            self.attn1.head_dim,
                            prescale,
                            kv_seq_len,
                            True,
                            True,
                            weights_kn=bool(o1_kn),
                            **extra_op_kw,
                        )
                        d_res = fused_d_op(
                            q_bhsd.reshape(
                                1,
                                1,
                                1,
                                self.attn1.num_heads,
                                s_local,
                                self.attn1.head_dim,
                            ),
                            k_bhsd.reshape(
                                1,
                                1,
                                1,
                                self.attn1.num_heads,
                                s_local,
                                self.attn1.head_dim,
                            ),
                            v_bhsd.reshape(
                                1,
                                1,
                                1,
                                self.attn1.num_heads,
                                s_local,
                                self.attn1.head_dim,
                            ),
                            qkv_stats.reshape(
                                1, 1, 1, self.attn1.num_heads, qkv_stats.shape[2]
                            ),
                            w_o1,
                            b_o1,
                            hidden_states.reshape(1, 1, 1, s_local, 5120),
                            gate_msa,
                            float(softmax_scale),
                        )
                        if use_fuse_ln2:
                            out_t, mean_t, inv_std_t = d_res
                            hidden_states = out_t.reshape(1, s_local, 5120)
                            ln2_mean = mean_t.reshape(1, s_local, 1)
                            ln2_inv_std = inv_std_t.reshape(1, s_local, 1)
                        else:
                            hidden_states = d_res.reshape(1, s_local, 5120)
                    used_reva2a = True

        if not used_reva2a:
            if use_mk_qkv:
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
                hidden_states = (
                    hidden_states
                    + self.attn1(norm_hidden_states, rotary_emb, self_attn_metadata)
                    * gate_msa
                ).type_as(hidden_states)

        if ln2_mean is not None and ln2_inv_std is not None:
            _set_pending_ln2_stats(self, hidden_states, ln2_mean, ln2_inv_std)
        try:
            norm_hidden_states = self.norm2(hidden_states).type_as(hidden_states)
            attn2_out = self.attn2(norm_hidden_states, encoder_hidden_states, None)
        finally:
            if ln2_mean is not None or ln2_inv_std is not None:
                _clear_pending_ln2_stats(self)
        del ln2_mean, ln2_inv_std
        used_mk_cross_attn = isinstance(attn2_out, _PendingCrossAttn)
        hidden_states = (hidden_states + attn2_out).type_as(hidden_states)

        nonlocal logged_first
        if not logged_first and hidden_states.shape[1] >= 1024:
            logged_first = True
            diag = ""
            if not used_reva2a:
                from vllm_omni_torchtpu import ring_ulysses_bhsd as _ru
                from vllm_omni_torchtpu import rope as _rp
                from vllm_omni_torchtpu.kernels.diffusion_attention import (
                    kernel as _ak,
                )

                _o1 = _get_linear_weight_and_bias(self.attn1.to_out)
                _lay = _ru.ring_ulysses_layout(
                    self.attn1, hidden_states, self_attn_metadata
                )
                _kv = (
                    _ru._ring_padded_kv_seq_len(
                        hidden_states.shape[1], ring_size=_lay[1], uly_size=_lay[2]
                    )
                    if _lay is not None
                    else None
                )
                _plan = (
                    _ak._uly_split_plan(
                        hidden_states.shape[1], _kv, _lay[2], self.attn1.head_dim
                    )
                    if _lay is not None
                    else None
                )
                _can_ru = _ru.can_use_ring_ulysses_bhsd(
                    self.attn1, hidden_states, self_attn_metadata
                )
                _can_rope = _rp.can_fuse_qk_norm_rope(
                    self.attn1, hidden_states, rotary_emb
                )
                from vllm_omni.diffusion.forward_context import (
                    get_ulysses_mode,
                    is_forward_context_available,
                )

                _al = getattr(self.attn1, "attn", None)
                _rr = getattr(_al, "ring_runner", None)
                _sp = getattr(_rr, "_sp_group", None)
                _gs = getattr(_al, "_get_active_parallel_strategy", None)
                _st = _gs() if callable(_gs) else None
                _rw = getattr(_sp, "ring_world_size", None)
                _uw = getattr(_sp, "ulysses_world_size", None)
                _kv_d = (
                    _ru._ring_padded_kv_seq_len(
                        hidden_states.shape[1], ring_size=int(_rw), uly_size=int(_uw)
                    )
                    if (_rw and _uw)
                    else None
                )
                _split_ok = (
                    _ak.can_use_uly_split_residual(
                        hidden_states.shape[1], _kv_d, int(_uw), self.attn1.head_dim
                    )
                    if _uw
                    else None
                )
                _ws = (
                    torch.distributed.get_world_size()
                    if torch.distributed.is_initialized()
                    else None
                )
                diag = (
                    f" [diag: o1_wb={'ok' if _o1 is not None else 'None'}"
                    f" layout={_lay}"
                    f" can_ru={_can_ru}"
                    f" fc={is_forward_context_available()}"
                    f" umode={get_ulysses_mode(default='strict')}"
                    f" sc={getattr(_st, '_scatter_idx', None)}"
                    f" ga={getattr(_st, '_gather_idx', None)}"
                    f" sy={getattr(_st, '_use_sync', None)}"
                    f" pm={getattr(_st, '_ulysses_a2a_permute', None)}"
                    f" ws={_ws} kv_d={_kv_d} split_ok={_split_ok}]"
                )
            logger.info(
                "Track D first block: shape=%s used_reva2a=%s "
                "(o1_kn=%s, mk_qkv=%s) used_mk_cross_attn=%s%s",
                tuple(hidden_states.shape),
                used_reva2a,
                o1_kn,
                use_mk_qkv,
                used_mk_cross_attn,
                diag,
            )

        norm_hidden_states = self.norm3(
            hidden_states, c_scale_msa, c_shift_msa
        ).type_as(hidden_states)
        hidden_states = (
            hidden_states + self.ffn(norm_hidden_states) * c_gate_msa
        ).type_as(hidden_states)

        if not torch.compiler.is_compiling() and hidden_states.device.type == "tpu":
            del (
                norm_hidden_states,
                shift_msa,
                scale_msa,
                gate_msa,
                c_shift_msa,
                c_scale_msa,
                c_gate_msa,
            )
            synchronize_tensors([hidden_states], wait=False)
        return hidden_states

    setattr(_mk_oproj_xattn_block_forward, _BLOCK_PATCHED, True)
    WanTransformerBlock.forward = _mk_oproj_xattn_block_forward
    logger.info(
        "Applied TPU patch: Track D (reva2a=True, oproj_kn=%s, fast=%s, fuse_ln2=%s).",
        use_oproj_kn,
        use_oproj_fast,
        use_fuse_ln2,
    )
