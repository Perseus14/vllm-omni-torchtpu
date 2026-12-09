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
"""Track D TPU v7x megakernels: Reverse-Ulysses O_proj1 -> Cross-Attention chain.

Provides three composable, 100%-math-exact (BF16/FP32) Pallas Mosaic TPU
kernels wrapped via ``torch.tpu.pallas.jax_op``:

1. ``xattn_chain_bshd`` (``MK-XATTN-CHAIN``):
   Fuses ``LN2 (LayerNorm) -> cross_Q (5120->5120) -> inline Q RMSNorm ->
   CrossAttn (S_kv<=512 text K/V resident in VMEM) -> to_out_cross -> residual2``
   into one Pallas kernel with weight streaming over ``M``-tiles.
2. ``oproj_reva2a_bhsd`` (``MK-OPROJ-REVA2A``):
   Fuses intra-chip D2D ``pltpu.make_async_remote_copy`` reverse Ulysses A2A
   over ``("batch", "ring", "uly")`` (where ``uly`` peers sit on the same v7x
   chip) with ``to_out_self`` and ``gated residual1``, overlapping peer D2D
   transfers behind local-half MXU projection compute.
3. ``oproj_xattn_fused`` (``MK-OPROJ-XATTN``):
   Unifies both into a single ``pallas_call`` per block so ``x_res1`` stays in
   VMEM between ``to_out_self + gated residual1`` and ``LN2 -> cross_Q -> ...``.

Opt-in runtime hooks (off by default):
- ``VLLM_OMNI_TPU_WAN_MK_XATTN_CHAIN=1``: routes ``WanTransformerBlock``'s
  ``norm2 + attn2 + residual2`` through ``MK-XATTN-CHAIN``.
- ``VLLM_OMNI_TPU_WAN_MK_OPROJ_XATTN=1``: routes ``attn1`` reverse-A2A +
  ``to_out_self + gated residual1 + norm2 + attn2 + residual2`` through
  ``MK-OPROJ-XATTN`` (or ``MK-OPROJ-REVA2A + MK-XATTN-CHAIN`` when
  ``VLLM_OMNI_TPU_WAN_MK_OPROJ_SPLIT=1``).
"""

from __future__ import annotations

import functools
import logging
import math
import os
from functools import cache as run_once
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
LN_CHUNK_C = 256

_NT_DIM_NUMBERS = (((1,), (1,)), ((), ()))
_SV_DIM_NUMBERS = (((0,), (0,)), ((), ()))
_TN_DIM_NUMBERS = (((0,), (0,)), ((), ()))
_KN_T_DIM_NUMBERS = (((0,), (1,)), ((), ()))  # (K, M) x (N, K) -> (M, N)

WAN_MK_XATTN_CHAIN_ENV = "VLLM_OMNI_TPU_WAN_MK_XATTN_CHAIN"
WAN_MK_TO_OUT_RES2_ENV = "VLLM_OMNI_TPU_WAN_MK_TO_OUT_RES2"
WAN_MK_OPROJ_REVA2A_ENV = "VLLM_OMNI_TPU_WAN_MK_OPROJ_REVA2A"
WAN_MK_OPROJ_XATTN_ENV = "VLLM_OMNI_TPU_WAN_MK_OPROJ_XATTN"
WAN_MK_OPROJ_SPLIT_ENV = "VLLM_OMNI_TPU_WAN_MK_OPROJ_SPLIT"
WAN_OPROJ_KN_ENV = "VLLM_OMNI_TPU_WAN_OPROJ_KN"
WAN_OPROJ_KN_REPLACE_ENV = "VLLM_OMNI_TPU_WAN_OPROJ_KN_REPLACE_WEIGHTS"
WAN_OPROJ_LP_LLO_ENV = "VLLM_OMNI_TPU_WAN_OPROJ_LP_LLO"
WAN_OPROJ_BK_STEP_ENV = "VLLM_OMNI_TPU_WAN_OPROJ_BK_STEP"
WAN_OPROJ_ASYNC_W1_ENV = "VLLM_OMNI_TPU_WAN_OPROJ_ASYNC_W1"
WAN_OPROJ_DONATE_OUT_ENV = "VLLM_OMNI_TPU_WAN_OPROJ_DONATE_OUT"
_BLOCK_PATCHED = "_tpu_wan_mk_oproj_xattn_patched"
_KN_LINEAR_WRAPPED = "_tpu_wan_oproj_kn_wrapped"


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


def wan_mk_xattn_chain_enabled() -> bool:
    return _env_flag(WAN_MK_XATTN_CHAIN_ENV)


def wan_mk_to_out_res2_enabled() -> bool:
    return _env_flag(WAN_MK_TO_OUT_RES2_ENV)


def wan_mk_oproj_reva2a_enabled() -> bool:
    return _env_flag(WAN_MK_OPROJ_REVA2A_ENV)


def wan_mk_oproj_xattn_enabled() -> bool:
    return _env_flag(WAN_MK_OPROJ_XATTN_ENV)


def wan_oproj_kn_enabled() -> bool:
    """Whether opt-in ``(K, N)`` packing of ``attn1.to_out`` is enabled."""
    return _env_bool_flag(WAN_OPROJ_KN_ENV, False)


def wan_oproj_lp_llo_enabled() -> bool:
    """Whether ``XLA_TPU_FORCE_LP_LLO_SCHEDULER`` is enabled for ``oproj_reva2a``."""
    return _env_bool_flag(WAN_OPROJ_LP_LLO_ENV, True)


def wan_oproj_bk_step() -> int | None:
    """Optional ``bk_step`` override from ``VLLM_OMNI_TPU_WAN_OPROJ_BK_STEP``."""
    raw = os.environ.get(WAN_OPROJ_BK_STEP_ENV, "").strip()
    if not raw or raw == "0":
        return None
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {WAN_OPROJ_BK_STEP_ENV}={raw!r}; "
            f"expected positive multiple of {NUM_LANES}"
        ) from exc
    if val <= 0 or val % NUM_LANES != 0:
        raise ValueError(
            f"Invalid {WAN_OPROJ_BK_STEP_ENV}={val}; "
            f"expected positive multiple of {NUM_LANES}"
        )
    return val


def wan_oproj_async_w1_enabled() -> bool:
    """Whether opt-in async ``W1`` overlap + deferred peer wait is enabled."""
    return _env_bool_flag(WAN_OPROJ_ASYNC_W1_ENV, False)


def wan_oproj_donate_out_enabled() -> bool:
    """Whether opt-in residual buffer donation is enabled for ``oproj_reva2a``."""
    return _env_bool_flag(WAN_OPROJ_DONATE_OUT_ENV, False)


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


def _layernorm_vmem(
    x_vmem: Any,
    ln_w_row: Any,
    ln_b_row: Any,
    out_vmem: Any,
    *,
    bm: int,
    dim: int,
    n_chunks: int,
    chunk_dim: int,
    eps: float,
    sub_rows: int = 128,
    chunk_c: int = 1280,
) -> None:
    """Single-pass FP32 LayerNorm in VMEM matching ``LayerNorm.forward_native``.

    ``x_vmem`` has shape ``(bm, dim)`` BF16. ``out_vmem`` has shape
    ``(n_chunks, bm, chunk_dim)`` BF16 so downstream GEMMs consume chunks
    without lane slicing.
    """
    inv_dim = jnp.float32(1.0 / float(dim))
    eff_sub_rows = sub_rows if bm % sub_rows == 0 else min(LN_SUB_ROWS, bm)
    eff_chunk_c = (
        chunk_c
        if (dim % chunk_c == 0 and chunk_dim % chunk_c == 0)
        else min(LN_CHUNK_C, chunk_dim)
    )
    n_r = bm // eff_sub_rows
    n_c = dim // eff_chunk_c
    c_slices = [slice(i * eff_chunk_c, (i + 1) * eff_chunk_c) for i in range(n_c)]
    c_per_chunk = chunk_dim // eff_chunk_c

    for ri in range(n_r):
        r_sl = slice(ri * eff_sub_rows, (ri + 1) * eff_sub_rows)
        x0 = x_vmem[r_sl, c_slices[0]].astype(jnp.float32)
        sum_x = x0
        sum_x2 = x0 * x0
        for sl in c_slices[1:]:
            xc = x_vmem[r_sl, sl].astype(jnp.float32)
            sum_x = sum_x + xc
            sum_x2 = sum_x2 + xc * xc

        mean = jnp.sum(sum_x, axis=-1, keepdims=True) * inv_dim
        mean_x2 = jnp.sum(sum_x2, axis=-1, keepdims=True) * inv_dim
        var = jnp.maximum(mean_x2 - mean * mean, jnp.float32(0.0))
        inv_std = lax.rsqrt(var + jnp.float32(eps))

        for ci in range(n_chunks):
            base_c = ci * c_per_chunk
            for cj in range(c_per_chunk):
                sl = c_slices[base_c + cj]
                sl_local = slice(cj * eff_chunk_c, (cj + 1) * eff_chunk_c)
                xf = x_vmem[r_sl, sl].astype(jnp.float32)
                w = ln_w_row[0:1, sl]
                b = ln_b_row[0:1, sl]
                y = (xf - mean) * inv_std * w + b
                out_vmem[ci, r_sl, sl_local] = y.astype(jnp.bfloat16)


def _ln2_cross_q_kernel(
    x_hbm: jax.Ref,  # (S_q, D) BF16
    vecs_hbm: jax.Ref,  # (3, 8, D) FP32: [ln2_w, ln2_b, b_q]
    w_q_hbm: jax.Ref,  # (D, D) BF16 (K, N)
    q_raw_hbm: jax.Ref,  # (S_q, D) BF16
    sum_sq_hbm: jax.Ref,  # (S_q, 128) FP32 scratch
    inv_rms_hbm: jax.Ref,  # (S_q, 8) FP32
    sems: jax.Ref,  # DMA(2)
    *,
    seq_len: int,
    dim: int,
    bm: int,
    ln_eps: float,
    q_eps: float,
) -> None:
    """``LN2 -> cross_Q -> inv_rms`` reading ``W_q`` ONCE across two ``D//2`` halves."""
    n_half_dim = dim // 2
    n_m = seq_len // bm
    bk_ln = 1280 if dim % 1280 == 0 else (1024 if dim % 1024 == 0 else 512)
    n_k = dim // bk_ln
    sub_m = 256 if bm >= 256 and bm % 256 == 0 else bm
    sub_n = 256
    sub_rows = min(LN_SUB_ROWS, sub_m)
    inv_dim = jnp.float32(1.0 / float(dim))

    def body(
        vecs_vmem: Any,
        w_half_vmem: Any,
        x_norm_vmem: Any,
        ss_vmem: Any,
    ) -> None:
        _dma_start(vecs_hbm, vecs_vmem, sems.at[0])
        _dma_wait(vecs_hbm, vecs_vmem, sems.at[0])

        ln2_w = vecs_vmem.at[0]
        ln2_b = vecs_vmem.at[1]
        b_q = vecs_vmem.at[2]

        # Half 0: compute LN2, stream W_q[:, 0:D//2], write q_raw[:, 0:D//2] & sum_sq.
        _dma_start(w_q_hbm.at[:, pl.ds(0, n_half_dim)], w_half_vmem, sems.at[0])
        _dma_wait(w_q_hbm.at[:, pl.ds(0, n_half_dim)], w_half_vmem, sems.at[0])

        def _half0_body(step: Any, x_ref: Any, q_out_ref: Any, ss_out_ref: Any) -> None:
            del step
            _layernorm_vmem(
                x_ref,
                ln2_w,
                ln2_b,
                x_norm_vmem,
                bm=bm,
                dim=dim,
                n_chunks=n_k,
                chunk_dim=bk_ln,
                eps=ln_eps,
            )
            for sm in range(0, bm, sub_m):
                for r_off in range(0, sub_m, sub_rows):
                    ss_vmem[sm + r_off : sm + r_off + sub_rows, :] = jnp.zeros(
                        (sub_rows, NUM_LANES), dtype=jnp.float32
                    )
            for sn in range(0, n_half_dim, sub_n):
                b_row = b_q[0:1, sn : sn + sub_n]
                for sm in range(0, bm, sub_m):
                    acc = jnp.zeros((sub_m, sub_n), dtype=jnp.float32)
                    for ki in range(n_k):
                        k_sl = slice(ki * bk_ln, (ki + 1) * bk_ln)
                        acc = acc + lax.dot(
                            x_norm_vmem[ki, sm : sm + sub_m, :],
                            w_half_vmem[k_sl, sn : sn + sub_n],
                            preferred_element_type=jnp.float32,
                        )
                    for r_off in range(0, sub_m, sub_rows):
                        r_acc = slice(r_off, r_off + sub_rows)
                        r_sl = slice(sm + r_off, sm + r_off + sub_rows)
                        u_bf16 = (acc[r_acc, :] + b_row).astype(jnp.bfloat16)
                        q_out_ref[r_sl, sn : sn + sub_n] = u_bf16
                        uf = u_bf16.astype(jnp.float32)
                        row_ss = jnp.sum(uf * uf, axis=-1, keepdims=True)
                        ss_vmem[r_sl, :] = ss_vmem[r_sl, :] + jnp.broadcast_to(
                            row_ss, (sub_rows, NUM_LANES)
                        )
            for sm in range(0, bm, sub_m):
                for r_off in range(0, sub_m, sub_rows):
                    r_sl = slice(sm + r_off, sm + r_off + sub_rows)
                    ss_out_ref[r_sl, :] = ss_vmem[r_sl, :]

        pltpu.emit_pipeline(
            _half0_body,
            grid=(n_m,),
            in_specs=[pl.BlockSpec((bm, dim), lambda mi: (mi, 0))],
            out_specs=[
                pl.BlockSpec((bm, n_half_dim), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, NUM_LANES), lambda mi: (mi, 0)),
            ],
            _explicit_indices=True,
        )(x_hbm, q_raw_hbm.at[:, pl.ds(0, n_half_dim)], sum_sq_hbm)

        # Half 1: compute LN2, stream W_q[:, D//2:D], write q_raw & finalize inv_rms.
        _dma_start(
            w_q_hbm.at[:, pl.ds(n_half_dim, n_half_dim)], w_half_vmem, sems.at[0]
        )
        _dma_wait(w_q_hbm.at[:, pl.ds(n_half_dim, n_half_dim)], w_half_vmem, sems.at[0])

        def _half1_body(
            step: Any, x_ref: Any, ss_in_ref: Any, q_out_ref: Any, inv_out_ref: Any
        ) -> None:
            del step
            _layernorm_vmem(
                x_ref,
                ln2_w,
                ln2_b,
                x_norm_vmem,
                bm=bm,
                dim=dim,
                n_chunks=n_k,
                chunk_dim=bk_ln,
                eps=ln_eps,
            )
            for sm in range(0, bm, sub_m):
                for r_off in range(0, sub_m, sub_rows):
                    r_sl = slice(sm + r_off, sm + r_off + sub_rows)
                    ss_vmem[r_sl, :] = ss_in_ref[r_sl, :]
            for sn in range(0, n_half_dim, sub_n):
                b_row = b_q[0:1, n_half_dim + sn : n_half_dim + sn + sub_n]
                for sm in range(0, bm, sub_m):
                    acc = jnp.zeros((sub_m, sub_n), dtype=jnp.float32)
                    for ki in range(n_k):
                        k_sl = slice(ki * bk_ln, (ki + 1) * bk_ln)
                        acc = acc + lax.dot(
                            x_norm_vmem[ki, sm : sm + sub_m, :],
                            w_half_vmem[k_sl, sn : sn + sub_n],
                            preferred_element_type=jnp.float32,
                        )
                    for r_off in range(0, sub_m, sub_rows):
                        r_acc = slice(r_off, r_off + sub_rows)
                        r_sl = slice(sm + r_off, sm + r_off + sub_rows)
                        u_bf16 = (acc[r_acc, :] + b_row).astype(jnp.bfloat16)
                        q_out_ref[r_sl, sn : sn + sub_n] = u_bf16
                        uf = u_bf16.astype(jnp.float32)
                        row_ss = jnp.sum(uf * uf, axis=-1, keepdims=True)
                        ss_vmem[r_sl, :] = ss_vmem[r_sl, :] + jnp.broadcast_to(
                            row_ss, (sub_rows, NUM_LANES)
                        )
            for sm in range(0, bm, sub_m):
                for r_off in range(0, sub_m, sub_rows):
                    r_sl = slice(sm + r_off, sm + r_off + sub_rows)
                    inv_full = lax.rsqrt(
                        ss_vmem[r_sl, :] * inv_dim + jnp.float32(q_eps)
                    )
                    inv_out_ref[r_sl, :] = inv_full[:, :NUM_SUBLANES]

        pltpu.emit_pipeline(
            _half1_body,
            grid=(n_m,),
            in_specs=[
                pl.BlockSpec((bm, dim), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, NUM_LANES), lambda mi: (mi, 0)),
            ],
            out_specs=[
                pl.BlockSpec((bm, n_half_dim), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, NUM_SUBLANES), lambda mi: (mi, 0)),
            ],
            _explicit_indices=True,
        )(
            x_hbm,
            sum_sq_hbm,
            q_raw_hbm.at[:, pl.ds(n_half_dim, n_half_dim)],
            inv_rms_hbm,
        )

    pl.run_scoped(
        body,
        pltpu.VMEM((3, NUM_SUBLANES, dim), jnp.float32),
        pltpu.VMEM((dim, n_half_dim), jnp.bfloat16),
        pltpu.VMEM((n_k, bm, bk_ln), jnp.bfloat16),
        pltpu.VMEM((bm, NUM_LANES), jnp.float32),
    )


def _cross_attn_fast_kernel(
    q_raw_hbm: jax.Ref,  # (S_q, D) BF16
    k_hm_hbm: jax.Ref,  # (H, kv_len, 128) BF16
    v_hm_hbm: jax.Ref,  # (H, kv_len, 128) BF16
    gamma_hbm: jax.Ref,  # (H, 8, 128) FP32
    inv_rms_hbm: jax.Ref,  # (S_q, 128) FP32
    attn_out_hbm: jax.Ref,  # (S_q, D) BF16
    sems: jax.Ref,  # DMA(1)
    *,
    seq_len: int,
    dim: int,
    num_heads: int,
    kv_len: int,
    head_dim: int,
    bq: int,
) -> None:
    """Zero-spill cross-attention with VMEM-resident K/V and ``bq=256``."""
    n_q = seq_len // bq

    def body(k_hm_vmem: Any, v_hm_vmem: Any, gamma_vmem: Any) -> None:
        _dma_start(k_hm_hbm, k_hm_vmem, sems.at[0])
        _dma_start(v_hm_hbm, v_hm_vmem, sems.at[0])
        _dma_start(gamma_hbm, gamma_vmem, sems.at[0])
        _dma_wait(k_hm_hbm, k_hm_vmem, sems.at[0])
        _dma_wait(v_hm_hbm, v_hm_vmem, sems.at[0])
        _dma_wait(gamma_hbm, gamma_vmem, sems.at[0])

        def _q_tile_body(step: Any, q_ref: Any, inv_ref: Any, o_ref: Any) -> None:
            del step
            inv_bc = inv_ref[...]

            def _head_loop(h: Any, _: None) -> None:
                h_sl = pl.ds(pl.multiple_of(h * head_dim, NUM_LANES), head_dim)
                qf = q_ref[:, h_sl].astype(jnp.float32)
                gh = jnp.broadcast_to(gamma_vmem[h, 0:1, :], (bq, head_dim))
                q_norm = (qf * inv_bc * gh).astype(jnp.bfloat16)

                qk = lax.dot_general(
                    k_hm_vmem[h],
                    q_norm,
                    _NT_DIM_NUMBERS,
                    preferred_element_type=jnp.float32,
                )
                m = jnp.max(qk, axis=0, keepdims=True)
                p = jnp.exp2(qk - jnp.broadcast_to(m, (kv_len, bq)))
                denom = jnp.sum(p, axis=0, keepdims=True)
                o_raw = lax.dot_general(
                    v_hm_vmem[h],
                    p.astype(jnp.bfloat16),
                    _SV_DIM_NUMBERS,
                    preferred_element_type=jnp.float32,
                )
                l_inv = jnp.broadcast_to(jnp.float32(1.0) / denom, (head_dim, bq))
                o_ref[:, h_sl] = (o_raw * l_inv).astype(jnp.bfloat16).T

            lax.fori_loop(0, num_heads, _head_loop, None)

        pltpu.emit_pipeline(
            _q_tile_body,
            grid=(n_q,),
            in_specs=[
                pl.BlockSpec((bq, dim), lambda qi: (qi, 0)),
                pl.BlockSpec((bq, NUM_LANES), lambda qi: (qi, 0)),
            ],
            out_specs=[pl.BlockSpec((bq, dim), lambda qi: (qi, 0))],
            _explicit_indices=True,
        )(q_raw_hbm, inv_rms_hbm, attn_out_hbm)

    pl.run_scoped(
        body,
        pltpu.VMEM((num_heads, kv_len, head_dim), jnp.bfloat16),
        pltpu.VMEM((num_heads, kv_len, head_dim), jnp.bfloat16),
        pltpu.VMEM((num_heads, NUM_SUBLANES, head_dim), jnp.float32),
    )


def _to_out_res2_kernel(
    attn_out_hbm: jax.Ref,  # (S_q, D) BF16
    w_o_hbm: jax.Ref,  # (D, D) BF16 ((K, N) if weights_kn else (N, K))
    b_o_hbm: jax.Ref,  # (8, D) FP32
    x_res_hbm: jax.Ref,  # (S_q, D) BF16
    out_hbm: jax.Ref,  # (S_q, D) BF16
    sems: jax.Ref,  # DMA(1)
    *,
    seq_len: int,
    dim: int,
    bm: int,
    weights_kn: bool = True,
) -> None:
    """``to_out2 + residual2`` reading ``W_o`` ONCE across two ``D//2`` halves."""
    n_half_dim = dim // 2
    n_m = seq_len // bm
    bk_step = 1280 if dim % 1280 == 0 else (1024 if dim % 1024 == 0 else 512)
    n_k = dim // bk_step
    sub_m = 256 if bm >= 256 and bm % 256 == 0 else bm
    sub_n = 256
    sub_rows = min(LN_SUB_ROWS, sub_m)

    def body(b_o_vmem: Any, w_half_vmem: Any) -> None:
        _dma_start(b_o_hbm, b_o_vmem, sems.at[0])
        _dma_wait(b_o_hbm, b_o_vmem, sems.at[0])

        for n_half in range(2):
            n_off = n_half * n_half_dim
            w_hbm_sl = (
                w_o_hbm.at[:, pl.ds(n_off, n_half_dim)]
                if weights_kn
                else w_o_hbm.at[pl.ds(n_off, n_half_dim), :]
            )
            _dma_start(w_hbm_sl, w_half_vmem, sems.at[0])
            _dma_wait(w_hbm_sl, w_half_vmem, sems.at[0])

            def _tile_body(
                step: Any,
                a_ref: Any,
                x_ref: Any,
                out_ref: Any,
                *,
                col_off: int = n_off,
            ) -> None:
                del step
                for sn in range(0, n_half_dim, sub_n):
                    b_row = b_o_vmem[0:1, col_off + sn : col_off + sn + sub_n]
                    for sm in range(0, bm, sub_m):
                        acc = jnp.zeros((sub_m, sub_n), dtype=jnp.float32)
                        for ki in range(n_k):
                            k_sl = slice(ki * bk_step, (ki + 1) * bk_step)
                            if weights_kn:
                                acc = acc + lax.dot(
                                    a_ref[sm : sm + sub_m, k_sl],
                                    w_half_vmem[k_sl, sn : sn + sub_n],
                                    preferred_element_type=jnp.float32,
                                )
                            else:
                                acc = acc + lax.dot_general(
                                    a_ref[sm : sm + sub_m, k_sl],
                                    w_half_vmem[sn : sn + sub_n, k_sl],
                                    _NT_DIM_NUMBERS,
                                    preferred_element_type=jnp.float32,
                                )
                        for r_off in range(0, sub_m, sub_rows):
                            r_acc = slice(r_off, r_off + sub_rows)
                            r_sl = slice(sm + r_off, sm + r_off + sub_rows)
                            out_ref[r_sl, sn : sn + sub_n] = (
                                x_ref[r_sl, sn : sn + sub_n].astype(jnp.float32)
                                + acc[r_acc, :]
                                + b_row
                            ).astype(jnp.bfloat16)

            pltpu.emit_pipeline(
                _tile_body,
                grid=(n_m,),
                in_specs=[
                    pl.BlockSpec((bm, dim), lambda mi: (mi, 0)),
                    pl.BlockSpec(
                        (bm, n_half_dim),
                        functools.partial(lambda nh, mi: (mi, nh), n_half),
                    ),
                ],
                out_specs=[pl.BlockSpec((bm, n_half_dim), lambda mi: (mi, 0))],
                _explicit_indices=True,
            )(attn_out_hbm, x_res_hbm, out_hbm.at[:, pl.ds(n_off, n_half_dim)])

    w_vmem_shape = (dim, n_half_dim) if weights_kn else (n_half_dim, dim)
    pl.run_scoped(
        body,
        pltpu.VMEM((NUM_SUBLANES, dim), jnp.float32),
        pltpu.VMEM(w_vmem_shape, jnp.bfloat16),
    )


def to_out_res2_bshd(
    attn_out: jax.Array,
    w_o: jax.Array,
    b_o: jax.Array,
    x_res: jax.Array,
    *,
    weights_kn: bool = True,
    bm: int = DEFAULT_BM,
    vmem_limit_bytes: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Execute ``MK-TO-OUT-RES2`` over ``(B, S_q, D)`` BF16."""
    if attn_out.ndim != 3:
        raise ValueError(f"Expected 3D attn_out (B, S_q, D), got {attn_out.shape}")
    batch, seq_len, dim = attn_out.shape
    eff_bm = _choose_bm(seq_len, bm)
    vmem_limit = _resolve_vmem_limit_bytes(vmem_limit_bytes, interpret)
    b_o_8 = jnp.broadcast_to(
        b_o.reshape(-1).astype(jnp.float32)[None, :], (NUM_SUBLANES, dim)
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    compiler_kwargs: dict[str, Any] = {"vmem_limit_bytes": vmem_limit}
    if not interpret:
        compiler_kwargs["flags"] = {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True}
        compiler_kwargs["disable_bounds_checks"] = True
        compiler_kwargs["skip_device_barrier"] = True

    def _run_one(a_2d: jax.Array, x_2d: jax.Array) -> jax.Array:
        return pl.pallas_call(
            functools.partial(
                _to_out_res2_kernel,
                seq_len=seq_len,
                dim=dim,
                bm=eff_bm,
                weights_kn=weights_kn,
            ),
            out_shape=jax.ShapeDtypeStruct((seq_len, dim), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=[hbm] * 4,
                out_specs=hbm,
                scratch_shapes=[pltpu.SemaphoreType.DMA((1,))],
            ),
            compiler_params=pltpu.CompilerParams(**compiler_kwargs),
            interpret=interpret,
        )(a_2d, w_o, b_o_8, x_2d)

    if batch == 1:
        return _run_one(attn_out[0], x_res[0])[None, :, :]
    return jax.vmap(_run_one, in_axes=(0, 0))(attn_out, x_res)


def xattn_chain_bshd(
    x: jax.Array,
    ln2_w: jax.Array,
    ln2_b: jax.Array,
    w_q: jax.Array,
    b_q: jax.Array,
    k_hm: jax.Array,
    v_hm: jax.Array,
    gamma_scale: jax.Array,
    w_o: jax.Array,
    b_o: jax.Array,
    *,
    ln_eps: float = 1e-6,
    q_eps: float = 1e-6,
    bm: int = DEFAULT_BM,
    bn: int = DEFAULT_BN,
    bk: int = DEFAULT_BK,
    vmem_limit_bytes: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Execute ``MK-XATTN-CHAIN`` in JAX/Pallas over ``(B, S_q, D)`` BF16."""
    del bn, bk
    if x.ndim != 3:
        raise ValueError(f"Expected 3D x (B, S_q, D), got {x.shape}")
    batch, seq_len, dim = x.shape
    if k_hm.ndim != 4 or v_hm.shape != k_hm.shape:
        raise ValueError(
            f"Expected matching 4D k_hm/v_hm, got {k_hm.shape} vs {v_hm.shape}"
        )
    batch_kv, num_heads, kv_len, head_dim = k_hm.shape
    if head_dim != NUM_LANES or num_heads * head_dim != dim:
        raise ValueError(
            f"Incompatible shapes: x={x.shape}, k_hm={k_hm.shape} (head_dim != 128)"
        )
    if batch_kv not in (1, batch):
        raise ValueError(f"Expected kv batch 1 or {batch}, got {batch_kv}")

    eff_bm = _choose_bm(seq_len, bm)
    vmem_limit = _resolve_vmem_limit_bytes(vmem_limit_bytes, interpret)

    def _pack_vec(v: jax.Array) -> jax.Array:
        return jnp.broadcast_to(
            v.reshape(-1).astype(jnp.float32)[None, :], (NUM_SUBLANES, dim)
        )

    vecs_hbm = jnp.stack(
        [_pack_vec(ln2_w), _pack_vec(ln2_b), _pack_vec(b_q)],
        axis=0,
    )
    b_o_8 = _pack_vec(b_o)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    compiler_kwargs: dict[str, Any] = {"vmem_limit_bytes": vmem_limit}
    if not interpret:
        compiler_kwargs["flags"] = {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True}
        compiler_kwargs["disable_bounds_checks"] = True
        compiler_kwargs["skip_device_barrier"] = True

    def _run_one(x_2d: jax.Array, k_3d: jax.Array, v_3d: jax.Array) -> jax.Array:
        from vllm_omni_torchtpu.kernels.diffusion_attention import (
            cross_attention as cross_attn_mod,
        )

        q_raw, _, inv_rms = pl.pallas_call(
            functools.partial(
                _ln2_cross_q_kernel,
                seq_len=seq_len,
                dim=dim,
                bm=eff_bm,
                ln_eps=ln_eps,
                q_eps=q_eps,
            ),
            out_shape=[
                jax.ShapeDtypeStruct((seq_len, dim), jnp.bfloat16),
                jax.ShapeDtypeStruct((seq_len, NUM_LANES), jnp.float32),
                jax.ShapeDtypeStruct((seq_len, NUM_SUBLANES), jnp.float32),
            ],
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=[hbm, hbm, hbm],
                out_specs=[hbm, hbm, hbm],
                scratch_shapes=[pltpu.SemaphoreType.DMA((2,))],
            ),
            compiler_params=pltpu.CompilerParams(**compiler_kwargs),
            interpret=interpret,
        )(x_2d, vecs_hbm, w_q)

        gamma_8 = jnp.broadcast_to(
            gamma_scale.astype(jnp.float32).reshape(1, dim),
            (NUM_SUBLANES, dim),
        )
        ca_bq = 4736 if seq_len % 4736 == 0 else eff_bm
        attn_out = cross_attn_mod._run_single_batch(
            q_raw,
            k_3d,
            v_3d,
            gamma_8,
            inv_rms,
            num_heads=num_heads,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            q_len=seq_len,
            kv_len=kv_len,
            bq=ca_bq,
            interpret=interpret,
            vmem_limit=vmem_limit,
        )

        return pl.pallas_call(
            functools.partial(
                _to_out_res2_kernel,
                seq_len=seq_len,
                dim=dim,
                bm=eff_bm,
            ),
            out_shape=jax.ShapeDtypeStruct((seq_len, dim), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=[hbm] * 4,
                out_specs=hbm,
                scratch_shapes=[pltpu.SemaphoreType.DMA((1,))],
            ),
            compiler_params=pltpu.CompilerParams(**compiler_kwargs),
            interpret=interpret,
        )(attn_out, w_o, b_o_8, x_2d)

    if batch == 1:
        return _run_one(x[0], k_hm[0], v_hm[0])[None, :, :]
    if batch_kv == 1:
        return jax.vmap(_run_one, in_axes=(0, None, None))(x, k_hm[0], v_hm[0])
    return jax.vmap(_run_one, in_axes=(0, 0, 0))(x, k_hm, v_hm)


# ==============================================================================
# Piece 2: MK-OPROJ-REVA2A (Peer-first D2D Reverse Ulysses A2A + to_out1 + res1)
# ==============================================================================


def _oproj_reva2a_kernel(
    out_ring_hbm: jax.Ref,  # (2, K_u, S_local) BF16
    w_o_hbm: jax.Ref,  # (D, D) BF16 (K, N)
    b_o_hbm: jax.Ref,  # (8, D) FP32
    x_res_hbm: jax.Ref,  # (S_local, D) BF16
    gate_hbm: jax.Ref,  # (8, D) FP32
    out_hbm: jax.Ref,  # (S_local, D) BF16
    peer_recv_hbm: jax.Ref,  # (K_u, S_local) BF16 HBM scratch
    send_sems: jax.Ref,  # DMA(n_m)
    recv_sems: jax.Ref,  # DMA(n_m)
    local_sems: jax.Ref,  # DMA(4)
    bsem: jax.Ref,  # REGULAR(1)
    *extra_sems: jax.Ref,
    seq_len: int,
    dim: int,
    k_u: int,
    bm: int,
    bn: int,
    bk: int,
    uly_axis: str,
    weights_kn: bool = True,
    bk_step: int | None = None,
    async_w1: bool = False,
) -> None:
    """Overlaps intra-chip D2D reverse-Ulysses A2A with ``to_out1 + gate1 * o + x``.

    Streams ``N`` in two ``D // 2 = 2560`` halves so ``W_o`` (``52.4 MB``) is
    read from HBM **once** total, keeping ``(5120, 2560)`` BF16 (``25 MiB``)
    resident in VMEM while ``emit_pipeline`` streams ``(2560, bm)`` activations
    and accumulates ``(256, 256)`` FP32 tiles strictly in VREGs (zero VMEM
    accumulator spills).
    """
    del bn, bk  # Fixed N-half=dim//2 and VREG sub-tiles (256x256).
    u = lax.axis_index(uly_axis)
    peer_u = 1 - u
    peer_id = {uly_axis: peer_u}

    n_half_dim = dim // 2
    n_m = seq_len // bm
    sub_m = 256 if bm >= 256 and bm % 256 == 0 else bm
    sub_n = 256
    sub_rows = min(LN_SUB_ROWS, sub_m)
    resolved_bk_step = (
        bk_step
        if bk_step is not None
        else (1280 if k_u % 1280 == 0 else (1024 if k_u % 1024 == 0 else 512))
    )
    if (
        resolved_bk_step <= 0
        or resolved_bk_step % NUM_LANES != 0
        or k_u % resolved_bk_step != 0
    ):
        raise ValueError(
            f"bk_step ({resolved_bk_step}) must be a positive multiple of "
            f"{NUM_LANES} dividing k_u={k_u}"
        )
    n_k_half = k_u // resolved_bk_step
    n_s = n_half_dim // sub_n
    assert k_u * 2 == dim and k_u % resolved_bk_step == 0 and n_half_dim % sub_n == 0
    w1_sems = extra_sems[0] if async_w1 else None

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
    ) -> None:
        _dma_start(b_o_hbm, b_o_vmem, local_sems.at[0])
        _dma_start(gate_hbm, gate_vmem, local_sems.at[0])

        # Kick off initial D2D peer tiles immediately so they fly during W0 load.
        prefetch_ahead = min(6 if async_w1 else 4, n_m)
        for p in range(prefetch_ahead):
            _start_remote_tile(p)

        _dma_wait(b_o_hbm, b_o_vmem, local_sems.at[0])
        _dma_wait(gate_hbm, gate_vmem, local_sems.at[0])

        own_k_off = u * k_u
        peer_k_off = peer_u * k_u

        def _w1_hbm_slice(si: int) -> Any:
            off = n_half_dim + si * sub_n
            return (
                w_o_hbm.at[:, pl.ds(pl.multiple_of(off, NUM_LANES), sub_n)]
                if weights_kn
                else w_o_hbm.at[pl.ds(pl.multiple_of(off, NUM_SUBLANES), sub_n), :]
            )

        def _w1_vmem_slice(si: int) -> Any:
            off = si * sub_n
            return (
                w_half_vmem.at[:, pl.ds(pl.multiple_of(off, NUM_LANES), sub_n)]
                if weights_kn
                else w_half_vmem.at[pl.ds(pl.multiple_of(off, NUM_SUBLANES), sub_n), :]
            )

        def _run_col_slice(
            si: int,
            *,
            col_off: int,
            own_ref: Any,
            peer_buf: Any,
            peer_slot: Any,
            x_ref: Any,
            out_ref: Any,
        ) -> None:
            sn = si * sub_n
            b_row_bf16 = b_o_vmem[0:1, col_off + sn : col_off + sn + sub_n].astype(
                jnp.bfloat16
            )
            g_row_bf16 = gate_vmem[0:1, col_off + sn : col_off + sn + sub_n].astype(
                jnp.bfloat16
            )
            for sm in range(0, bm, sub_m):
                acc = jnp.zeros((sub_m, sub_n), dtype=jnp.float32)
                for ki in range(n_k_half):
                    k_sl = slice(ki * resolved_bk_step, (ki + 1) * resolved_bk_step)
                    k_own = pl.ds(
                        pl.multiple_of(own_k_off + ki * resolved_bk_step, NUM_LANES),
                        resolved_bk_step,
                    )
                    k_peer = pl.ds(
                        pl.multiple_of(peer_k_off + ki * resolved_bk_step, NUM_LANES),
                        resolved_bk_step,
                    )
                    peer_act = (
                        peer_buf[peer_slot, k_sl, sm : sm + sub_m]
                        if peer_slot is not None
                        else peer_buf[k_sl, sm : sm + sub_m]
                    )
                    if weights_kn:
                        acc = acc + lax.dot_general(
                            own_ref[k_sl, sm : sm + sub_m],
                            w_half_vmem[k_own, sn : sn + sub_n],
                            _TN_DIM_NUMBERS,
                            preferred_element_type=jnp.float32,
                        )
                        acc = acc + lax.dot_general(
                            peer_act,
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
                            peer_act,
                            w_half_vmem[sn : sn + sub_n, k_peer],
                            _KN_T_DIM_NUMBERS,
                            preferred_element_type=jnp.float32,
                        )
                for r_off in range(0, sub_m, sub_rows):
                    r_acc = slice(r_off, r_off + sub_rows)
                    r_sl = slice(sm + r_off, sm + r_off + sub_rows)
                    o_bf16 = acc[r_acc, :].astype(jnp.bfloat16) + b_row_bf16
                    gated_bf16 = o_bf16 * g_row_bf16
                    out_ref[r_sl, sn : sn + sub_n] = (
                        x_ref[r_sl, sn : sn + sub_n] + gated_bf16
                    )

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
            mi = step.index[0]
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

            if not async_w1:
                lax.cond(mi + 1 < n_m, _prefetch_peer_next, lambda: None)
                for si in range(n_s):
                    _run_col_slice(
                        si,
                        col_off=0,
                        own_ref=own_ref,
                        peer_buf=peer_vmem,
                        peer_slot=slot,
                        x_ref=x_ref,
                        out_ref=out_ref,
                    )
                return

            def _last_m_tile() -> None:
                assert w1_sems is not None
                for si in range(n_s):
                    _run_col_slice(
                        si,
                        col_off=0,
                        own_ref=own_ref,
                        peer_buf=peer_vmem,
                        peer_slot=slot,
                        x_ref=x_ref,
                        out_ref=out_ref,
                    )
                    _dma_start(_w1_hbm_slice(si), _w1_vmem_slice(si), w1_sems.at[si])

            def _steady_m_tile() -> None:
                # Start first column compute immediately before waiting on tile mi+1
                # remote D2D, hiding the 2-hop peer stall behind sn=0 MXU work.
                _run_col_slice(
                    0,
                    col_off=0,
                    own_ref=own_ref,
                    peer_buf=peer_vmem,
                    peer_slot=slot,
                    x_ref=x_ref,
                    out_ref=out_ref,
                )
                _prefetch_peer_next()
                for si in range(1, n_s):
                    _run_col_slice(
                        si,
                        col_off=0,
                        own_ref=own_ref,
                        peer_buf=peer_vmem,
                        peer_slot=slot,
                        x_ref=x_ref,
                        out_ref=out_ref,
                    )

            if n_m == 1:
                _last_m_tile()
            else:
                lax.cond(mi == n_m - 1, _last_m_tile, _steady_m_tile)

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

        # Half 1: peer_recv_hbm is already 100% resident in local HBM!
        if async_w1:
            assert w1_sems is not None
            for si in range(n_s):
                _dma_wait(_w1_hbm_slice(si), _w1_vmem_slice(si), w1_sems.at[si])
        else:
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
            del step
            for si in range(n_s):
                _run_col_slice(
                    si,
                    col_off=n_half_dim,
                    own_ref=own_ref,
                    peer_buf=peer_ref,
                    peer_slot=None,
                    x_ref=x_ref,
                    out_ref=out_ref,
                )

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

    w_vmem_shape = (dim, n_half_dim) if weights_kn else (n_half_dim, dim)
    pl.run_scoped(
        body,
        pltpu.VMEM((NUM_SUBLANES, dim), jnp.float32),
        pltpu.VMEM((NUM_SUBLANES, dim), jnp.float32),
        pltpu.VMEM(w_vmem_shape, jnp.bfloat16),
        pltpu.VMEM((2, k_u, bm), jnp.bfloat16),
    )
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
    lp_llo: bool = True,
    bk_step: int | None = None,
    async_w1: bool = False,
    donate_out: bool = False,
    interpret: bool = False,
) -> jax.Array:
    """Device-local (inside ``shard_map``) ``MK-OPROJ-REVA2A`` over ``uly=2``.

    Args:
        out_ring: ``(U=2, K_u, S_local)`` BF16 (``K_u = D // 2 = 2560``).
        w_o: ``(D, D)`` BF16 ``(K, N)`` projection weight.
        b_o: ``(D,)`` bias.
        x_res: ``(S_local, D)`` BF16 residual input.
        gate: ``(D,)`` or ``(1, D)`` BF16/FP32 self-attention gate.
    """
    u_size, k_u, seq_len = out_ring.shape
    dim = x_res.shape[-1]
    if u_size != 2 or k_u * 2 != dim:
        raise ValueError(
            f"MK-OPROJ-REVA2A expects uly=2 with out_ring=(2, {dim // 2}, S), "
            f"got {out_ring.shape}"
        )
    if bk_step is not None and (
        bk_step <= 0 or bk_step % NUM_LANES != 0 or k_u % bk_step != 0
    ):
        raise ValueError(
            f"bk_step ({bk_step}) must be a positive multiple of {NUM_LANES} "
            f"dividing k_u={k_u}"
        )
    eff_bm = _choose_bm(seq_len, bm)
    eff_bn = _choose_block_dim(dim, bn)
    eff_bk = _choose_block_dim(k_u, bk)
    n_m = seq_len // eff_bm
    n_s = (dim // 2) // 256
    vmem_limit = _resolve_vmem_limit_bytes(vmem_limit_bytes, interpret)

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
    if not interpret:
        if lp_llo:
            compiler_kwargs["flags"] = {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True}
        compiler_kwargs["disable_bounds_checks"] = True
        compiler_kwargs["skip_device_barrier"] = True

    scratch_shapes: list[Any] = [
        pltpu.SemaphoreType.DMA((n_m,)),
        pltpu.SemaphoreType.DMA((n_m,)),
        pltpu.SemaphoreType.DMA((4,)),
        pltpu.SemaphoreType.REGULAR((1,)),
    ]
    if async_w1:
        scratch_shapes.append(pltpu.SemaphoreType.DMA((n_s,)))

    call_kwargs: dict[str, Any] = {
        "out_shape": [
            jax.ShapeDtypeStruct((seq_len, dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((k_u, seq_len), jnp.bfloat16),
        ],
        "grid_spec": pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[hbm] * 5,
            out_specs=[hbm, hbm],
            scratch_shapes=scratch_shapes,
        ),
        "compiler_params": pltpu.CompilerParams(**compiler_kwargs),
        "interpret": interpret,
    }
    if donate_out:
        call_kwargs["input_output_aliases"] = {3: 0}

    out, _ = pl.pallas_call(
        functools.partial(
            _oproj_reva2a_kernel,
            seq_len=seq_len,
            dim=dim,
            k_u=k_u,
            bm=eff_bm,
            bn=eff_bn,
            bk=eff_bk,
            uly_axis=uly_axis,
            weights_kn=weights_kn,
            bk_step=bk_step,
            async_w1=async_w1,
        ),
        **call_kwargs,
    )(out_ring, w_o, b_o_8, x_res, gate_8)
    return out


# ==============================================================================
# TorchTPU jax_op Wrappers & Opt-in Runtime Patch Hooks
# ==============================================================================


@run_once
def _xattn_chain_op(ln_eps: float = 1e-6, q_eps: float = 1e-6) -> Any:
    from torch_tpu._internal import pallas as torch_pallas

    op_name = f"pallas::wan_mk_xattn_chain_{ln_eps:.1e}_{q_eps:.1e}"

    def _op(
        x: jax.Array,
        ln2_w: jax.Array,
        ln2_b: jax.Array,
        w_q: jax.Array,
        b_q: jax.Array,
        k_hm: jax.Array,
        v_hm: jax.Array,
        gamma_scale: jax.Array,
        w_o: jax.Array,
        b_o: jax.Array,
    ) -> jax.Array:
        return xattn_chain_bshd(
            x,
            ln2_w,
            ln2_b,
            w_q,
            b_q,
            k_hm,
            v_hm,
            gamma_scale,
            w_o,
            b_o,
            ln_eps=ln_eps,
            q_eps=q_eps,
        )

    op = torch_pallas.jax_op(op_name, _op)
    op.register_fake(
        lambda x,
        ln2_w,
        ln2_b,
        w_q,
        b_q,
        k_hm,
        v_hm,
        gamma_scale,
        w_o,
        b_o: x.new_empty(x.shape)
    )
    return op


@functools.cache
def _to_out_res2_op(weights_kn: bool = True) -> Any:
    from torch_tpu._internal import pallas as torch_pallas

    def _op(
        attn_out: jax.Array,
        w_o: jax.Array,
        b_o: jax.Array,
        x_res: jax.Array,
    ) -> jax.Array:
        return to_out_res2_bshd(attn_out, w_o, b_o, x_res, weights_kn=weights_kn)

    op = torch_pallas.jax_op(f"pallas::wan_mk_to_out_res2_{int(weights_kn)}", _op)
    op.register_fake(lambda attn_out, w_o, b_o, x_res: x_res.new_empty(x_res.shape))
    return op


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
def _oproj_xattn_ring_attn_only_op(
    outer_size: int,
    ring_size: int,
    uly_size: int,
    heads: int,
    head_dim: int,
    qk_prescaled: bool,
    kv_seq_len: int | None,
    has_precomputed_stats: bool,
    fuse_final_norm: bool,
) -> Any:
    """Self-attention up to ``out_ring`` ``(B, U, H_u, D, S_local)`` (no rev-A2A)."""
    from torch_tpu._internal import pallas as torch_pallas

    mesh = cast(Any, torch).tpu.pallas.get_pallas_mesh(
        axis_names=("batch", "ring", "uly"),
        mesh_shape=(outer_size, ring_size, uly_size),
    )
    spec_qk = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)

    def _run_attn(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        stats: jax.Array | None,
        scale: float,
    ) -> jax.Array:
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
        return out_ring.reshape(uly_size, (heads // uly_size) * head_dim, s_local)

    tag = "_st" if has_precomputed_stats else ""
    op_name = (
        f"pallas::wan_mk_ring_attn_only_{outer_size}_{ring_size}_{uly_size}"
        f"_{heads}_{head_dim}_{kv_seq_len or 0}{tag}"
    )

    if has_precomputed_stats:

        def _body_st(
            q: jax.Array, k: jax.Array, v: jax.Array, stats: jax.Array, scale: float
        ) -> jax.Array:
            return _run_attn(q[0, 0, 0], k[0, 0, 0], v[0, 0, 0], stats[0, 0, 0], scale)[
                None, None, None
            ]

        def _fn_st(
            q: jax.Array, k: jax.Array, v: jax.Array, stats: jax.Array, scale: float
        ) -> jax.Array:
            return jax.shard_map(
                functools.partial(_body_st, scale=scale),
                mesh=mesh,
                in_specs=(spec_qk, spec_qk, spec_qk, spec_2d),
                out_specs=spec_qk,
                check_vma=False,
            )(q, k, v, stats)

        op = torch_pallas.jax_op(
            op_name,
            _fn_st,
            mesh=mesh,
            input_partition_specs=(spec_qk, spec_qk, spec_qk, spec_2d, None),
            output_partition_specs=(spec_qk,),
        )
        op.register_fake(
            lambda q, k, v, stats, scale: q.new_empty(
                (*q.shape[:3], uly_size, (heads // uly_size) * head_dim, q.shape[4])
            )
        )
        return op

    def _body(q: jax.Array, k: jax.Array, v: jax.Array, scale: float) -> jax.Array:
        return _run_attn(q[0, 0, 0], k[0, 0, 0], v[0, 0, 0], None, scale)[
            None, None, None
        ]

    def _fn(q: jax.Array, k: jax.Array, v: jax.Array, scale: float) -> jax.Array:
        return jax.shard_map(
            functools.partial(_body, scale=scale),
            mesh=mesh,
            in_specs=(spec_qk, spec_qk, spec_qk),
            out_specs=spec_qk,
            check_vma=False,
        )(q, k, v)

    op = torch_pallas.jax_op(
        op_name,
        _fn,
        mesh=mesh,
        input_partition_specs=(spec_qk, spec_qk, spec_qk, None),
        output_partition_specs=(spec_qk,),
    )
    op.register_fake(
        lambda q, k, v, scale: q.new_empty(
            (*q.shape[:3], uly_size, (heads // uly_size) * head_dim, q.shape[4])
        )
    )
    return op


def _oproj_tuning_tag(
    *,
    lp_llo: bool = True,
    bk_step: int | None = None,
    async_w1: bool = False,
    donate_out: bool = False,
) -> str:
    parts: list[str] = []
    if not lp_llo:
        parts.append("_lp0")
    if bk_step is not None:
        parts.append(f"_bk{bk_step}")
    if async_w1:
        parts.append("_aw1")
    if donate_out:
        parts.append("_do1")
    return "".join(parts)


@functools.cache
def _oproj_reva2a_op(
    outer_size: int,
    ring_size: int,
    uly_size: int,
    weights_kn: bool = True,
    lp_llo: bool = True,
    bk_step: int | None = None,
    async_w1: bool = False,
    donate_out: bool = False,
) -> Any:
    """Standalone ``MK-OPROJ-REVA2A`` ``jax_op`` over ``("batch", "ring", "uly")``."""
    from torch_tpu._internal import pallas as torch_pallas

    mesh = cast(Any, torch).tpu.pallas.get_pallas_mesh(
        axis_names=("batch", "ring", "uly"),
        mesh_shape=(outer_size, ring_size, uly_size),
    )
    spec_ring = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)
    spec_rep = PartitionSpec()

    def _body(
        out_ring: jax.Array,
        w_o1: jax.Array,
        b_o1: jax.Array,
        x_res: jax.Array,
        gate1: jax.Array,
    ) -> jax.Array:
        out = oproj_reva2a_bhsd(
            out_ring[0, 0, 0],
            w_o1,
            b_o1,
            x_res[0, 0, 0],
            gate1,
            weights_kn=weights_kn,
            uly_axis="uly",
            lp_llo=lp_llo,
            bk_step=bk_step,
            async_w1=async_w1,
            donate_out=donate_out,
        )
        return out[None, None, None]

    def _fn(
        out_ring: jax.Array,
        w_o1: jax.Array,
        b_o1: jax.Array,
        x_res: jax.Array,
        gate1: jax.Array,
    ) -> jax.Array:
        return jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(spec_ring, spec_rep, spec_rep, spec_2d, spec_rep),
            out_specs=spec_2d,
            check_vma=False,
        )(out_ring, w_o1, b_o1, x_res, gate1)

    tune_tag = _oproj_tuning_tag(
        lp_llo=lp_llo, bk_step=bk_step, async_w1=async_w1, donate_out=donate_out
    )
    op_name = (
        f"pallas::wan_mk_oproj_reva2a_{outer_size}_{ring_size}_{uly_size}"
        f"_{int(weights_kn)}{tune_tag}"
    )
    jax_op_kwargs: dict[str, Any] = {
        "mesh": mesh,
        "input_partition_specs": (spec_ring, spec_rep, spec_rep, spec_2d, spec_rep),
        "output_partition_specs": (spec_2d,),
    }
    if donate_out:
        jax_op_kwargs["donate_argnums"] = (3,)
    op = torch_pallas.jax_op(op_name, _fn, **jax_op_kwargs)
    op.register_fake(
        lambda out_ring, w_o1, b_o1, x_res, gate1: x_res.new_empty(x_res.shape)
    )
    return op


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
    lp_llo: bool = True,
    bk_step: int | None = None,
    async_w1: bool = False,
    donate_out: bool = False,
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
    ) -> jax.Array:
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
            lp_llo=lp_llo,
            bk_step=bk_step,
            async_w1=async_w1,
            donate_out=donate_out,
        )

    tag = "_st" if has_precomputed_stats else ""
    tune_tag = _oproj_tuning_tag(
        lp_llo=lp_llo, bk_step=bk_step, async_w1=async_w1, donate_out=donate_out
    )
    op_name = (
        f"pallas::wan_mk_attn_reva2a_{outer_size}_{ring_size}_{uly_size}"
        f"_{heads}_{head_dim}_{kv_seq_len or 0}{tag}_{int(weights_kn)}{tune_tag}"
    )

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
        ) -> jax.Array:
            return _run(
                q[0, 0, 0],
                k[0, 0, 0],
                v[0, 0, 0],
                stats[0, 0, 0],
                w_o1,
                b_o1,
                x_res[0, 0, 0],
                gate1,
                scale,
            )[None, None, None]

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
        ) -> jax.Array:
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
                out_specs=spec_2d,
                check_vma=False,
            )(q, k, v, stats, w_o1, b_o1, x_res, gate1)

        st_kwargs: dict[str, Any] = {
            "mesh": mesh,
            "input_partition_specs": (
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
            "output_partition_specs": (spec_2d,),
        }
        if donate_out:
            st_kwargs["donate_argnums"] = (6,)
        op = torch_pallas.jax_op(op_name, _fn_st, **st_kwargs)
        op.register_fake(
            lambda q, k, v, stats, w_o1, b_o1, x_res, gate1, scale: x_res.new_empty(
                x_res.shape
            )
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
    ) -> jax.Array:
        return _run(
            q[0, 0, 0],
            k[0, 0, 0],
            v[0, 0, 0],
            None,
            w_o1,
            b_o1,
            x_res[0, 0, 0],
            gate1,
            scale,
        )[None, None, None]

    def _fn(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        w_o1: jax.Array,
        b_o1: jax.Array,
        x_res: jax.Array,
        gate1: jax.Array,
        scale: float,
    ) -> jax.Array:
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
            out_specs=spec_2d,
            check_vma=False,
        )(q, k, v, w_o1, b_o1, x_res, gate1)

    no_st_kwargs: dict[str, Any] = {
        "mesh": mesh,
        "input_partition_specs": (
            spec_qk,
            spec_qk,
            spec_qk,
            spec_rep,
            spec_rep,
            spec_2d,
            spec_rep,
            None,
        ),
        "output_partition_specs": (spec_2d,),
    }
    if donate_out:
        no_st_kwargs["donate_argnums"] = (5,)
    op = torch_pallas.jax_op(op_name, _fn, **no_st_kwargs)
    op.register_fake(
        lambda q, k, v, w_o1, b_o1, x_res, gate1, scale: x_res.new_empty(x_res.shape)
    )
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
    lp_llo: bool = True,
    bk_step: int | None = None,
    async_w1: bool = False,
    donate_out: bool = False,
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
    x_spec = spec_2d if donate_out else spec_3d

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
    ) -> jax.Array:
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
        ) -> jax.Array:
            x_3d = x_s[0, 0] if donate_out else x_s[0, 0, 0]
            x_2d = x_s[0, 0, 0] if donate_out else x_s[0, 0, 0, 0]
            s_local = x_2d.shape[0]
            q_u, k_u, v_u, st_u = qkv_rope_d2d_jax(
                x_3d,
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
            out = oproj_reva2a_bhsd(
                out_ring,
                w_o1_s,
                b_o1_s,
                x_2d,
                gate_s,
                weights_kn=o1_weights_kn,
                uly_axis="uly",
                lp_llo=lp_llo,
                bk_step=bk_step,
                async_w1=async_w1,
                donate_out=donate_out,
            )
            return out[None, None, None]

        return jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(
                x_spec,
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
            out_specs=spec_2d,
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

    tune_tag = _oproj_tuning_tag(
        lp_llo=lp_llo, bk_step=bk_step, async_w1=async_w1, donate_out=donate_out
    )
    op_name = (
        f"pallas::wan_mk_qkv_attn_reva2a_{outer_size}_{ring_size}_{uly_size}"
        f"_{heads}_{head_dim}_{kv_seq_len or 0}_{block_rows}_{m_sub}"
        f"_{int(qkv_weights_kn)}_{int(o1_weights_kn)}_{int(prescale)}{tune_tag}"
    )
    cd_kwargs: dict[str, Any] = {
        "mesh": mesh,
        "input_partition_specs": (
            x_spec,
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
        "output_partition_specs": (spec_2d,),
    }
    if donate_out:
        cd_kwargs["donate_argnums"] = (0,)
    op = torch_pallas.jax_op(op_name, _fn, **cd_kwargs)
    if donate_out:
        op.register_fake(
            lambda x,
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
            softmax_scale: x.new_empty(x.shape)
        )
    else:
        op.register_fake(
            lambda x,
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
            softmax_scale: x.new_empty((*x.shape[:3], x.shape[4], x.shape[5]))
        )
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


def _can_use_xattn_chain(
    block: Any,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor | None = None,
) -> tuple[Any, Any, Any, Any, Any, Any, bool, bool] | None:
    """Returns cached ``(k_hm, v_hm, w_q, b_q, w_o, b_o, q_kn, o_kn)`` if eligible."""
    from vllm_omni_torchtpu import wan_cross_kv_cache as kv_cache_mod

    ctx = getattr(kv_cache_mod._ACTIVE_STATE, "current", None)
    if ctx is None:
        return None
    if (
        encoder_hidden_states is not None
        and encoder_hidden_states is not ctx.embedded_text
    ):
        return None
    norm2 = getattr(block, "norm2", None)
    attn2 = getattr(block, "attn2", None)
    if norm2 is None or attn2 is None:
        return None
    if (
        not getattr(norm2, "elementwise_affine", False)
        or not isinstance(getattr(norm2, "weight", None), torch.Tensor)
        or not isinstance(getattr(norm2, "bias", None), torch.Tensor)
        or not hasattr(norm2, "eps")
    ):
        return None
    if getattr(attn2, "add_k_proj", None) is not None:
        return None
    if getattr(getattr(attn2, "dropout", None), "p", 0.0) != 0.0:
        return None
    kv_hm_map = getattr(ctx, "kv_hm_by_attn", None)
    kv_hm = kv_hm_map.get(id(attn2)) if kv_hm_map is not None else None
    if kv_hm is None:
        return None
    k_hm, v_hm = kv_hm
    if (
        hidden_states.device.type != "tpu"
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.ndim != 3
        or hidden_states.shape[0] != 1
        or hidden_states.shape[1] < 512
        or hidden_states.shape[1] % 512 != 0
        or hidden_states.shape[2] != 5120
    ):
        return None
    if k_hm.shape != (1, 40, 512, 128) or v_hm.shape != (1, 40, 512, 128):
        return None
    norm_q = getattr(attn2, "norm_q", None)
    if norm_q is None or not isinstance(getattr(norm_q, "weight", None), torch.Tensor):
        return None
    qb = _get_linear_weight_and_bias(attn2.to_q)
    ob = _get_linear_weight_and_bias(attn2.to_out)
    if qb is None or ob is None:
        return None
    w_q, b_q, q_kn = qb
    w_o, b_o, o_kn = ob
    return k_hm, v_hm, w_q, b_q, w_o, b_o, q_kn, o_kn


def patch_wan_mk_oproj_xattn() -> None:
    """Install opt-in Track D megakernel hook on ``WanTransformerBlock``."""
    use_chain = wan_mk_xattn_chain_enabled()
    use_to_out_res2 = wan_mk_to_out_res2_enabled()
    use_reva2a = wan_mk_oproj_reva2a_enabled()
    use_full = wan_mk_oproj_xattn_enabled()
    if not (use_chain or use_to_out_res2 or use_reva2a or use_full):
        return
    use_oproj_kn = wan_oproj_kn_enabled()
    replace_oproj_weights = _env_bool_flag(WAN_OPROJ_KN_REPLACE_ENV, True)
    use_lp_llo = wan_oproj_lp_llo_enabled()
    oproj_bk_step = wan_oproj_bk_step()
    use_async_w1 = wan_oproj_async_w1_enabled()
    use_donate_out = wan_oproj_donate_out_enabled()

    from vllm_omni.diffusion.attention.backends.abstract import (
        AttentionMetadata,
        VideoTokenLayout,
    )
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )
    from vllm_torchtpu.utils import synchronize_tensors

    from vllm_omni_torchtpu.kernels.megakernels.cross_attn_subblock import (
        _PendingCrossAttn,
        wan_cross_attn_single_mod_enabled,
    )

    use_single_mod = wan_cross_attn_single_mod_enabled()
    extra_oproj_kw: dict[str, Any] = {}
    if not use_lp_llo:
        extra_oproj_kw["lp_llo"] = False
    if oproj_bk_step is not None:
        extra_oproj_kw["bk_step"] = oproj_bk_step
    if use_async_w1:
        extra_oproj_kw["async_w1"] = True
    if use_donate_out:
        extra_oproj_kw["donate_out"] = True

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
        xattn_info = (
            _can_use_xattn_chain(self, hidden_states, encoder_hidden_states)
            if (use_chain or use_to_out_res2)
            else None
        )
        if (
            (use_chain or use_to_out_res2)
            and not (use_reva2a or use_full)
            and xattn_info is None
        ):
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
        if (
            (use_reva2a or use_full)
            and hidden_states.device.type == "tpu"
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
                            **extra_oproj_kw,
                        )
                        x_in_cd = (
                            hidden_states.reshape(1, 1, 1, s_local, 5120)
                            if use_donate_out
                            else hidden_states.reshape(1, 1, 1, 1, s_local, 5120)
                        )
                        hidden_states = fused_cd_op(
                            x_in_cd,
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
                        ).reshape(1, s_local, 5120)
                        if use_single_mod or use_donate_out:
                            del x_in_cd, cos_3d, sin_3d, valid_t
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
                            **extra_oproj_kw,
                        )
                        hidden_states = fused_d_op(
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
                        ).reshape(1, s_local, 5120)
                        if use_single_mod or use_donate_out:
                            del (
                                cos_3d,
                                sin_3d,
                                valid_t,
                                qkv,
                                q_bhsd,
                                k_bhsd,
                                v_bhsd,
                                qkv_stats,
                            )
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

        used_to_out_res2 = False
        used_mk_cross_attn = False
        if xattn_info is not None and use_chain and xattn_info[6] and xattn_info[7]:
            k_hm, v_hm, w_q, b_q, w_o2, b_o2, _, _ = xattn_info
            attn2 = self.attn2
            softmax_scale = float(
                getattr(attn2.attn, "softmax_scale", 1.0 / math.sqrt(attn2.head_dim))
            )
            gamma_scale = attn2.norm_q.weight.to(torch.float32) * (
                softmax_scale * LOG2_E
            )
            ln_eps = float(self.norm2.eps)
            q_eps = float(attn2.norm_q.variance_epsilon)
            hidden_states = _xattn_chain_op(ln_eps=ln_eps, q_eps=q_eps)(
                hidden_states,
                self.norm2.weight,
                self.norm2.bias,
                w_q,
                b_q,
                k_hm,
                v_hm,
                gamma_scale,
                w_o2,
                b_o2,
            )
        elif xattn_info is not None and use_to_out_res2:
            from vllm_omni_torchtpu import wan_fused_cross_attn as fca_mod

            k_hm, v_hm, _, _, w_o2, b_o2, _, o2_kn = xattn_info
            attn2 = self.attn2
            softmax_scale = float(
                getattr(attn2.attn, "softmax_scale", 1.0 / math.sqrt(attn2.head_dim))
            )
            norm_hidden_states = self.norm2(hidden_states).type_as(hidden_states)
            x_in = fca_mod._optimization_barrier_op()(norm_hidden_states)
            to_q_fn = getattr(attn2.to_q, "_tpu_orig_forward", attn2.to_q)
            q_raw = to_q_fn(x_in)
            q_f32 = q_raw.to(torch.float32)
            mean_sq = (q_f32 * q_f32).mean(dim=-1)
            inv_rms = torch.rsqrt(mean_sq + float(attn2.norm_q.variance_epsilon))
            gamma_scale = attn2.norm_q.weight.to(torch.float32) * (
                softmax_scale * LOG2_E
            )
            attn_out = fca_mod._cross_attn_op(kv_head_major=True)(
                q_raw, k_hm, v_hm, gamma_scale, inv_rms
            )
            hidden_states = _to_out_res2_op(weights_kn=o2_kn)(
                attn_out, w_o2, b_o2, hidden_states
            )
            used_to_out_res2 = True
        else:
            if use_single_mod:
                norm_hidden_states = self.norm2(hidden_states)
                if norm_hidden_states is not hidden_states:
                    norm_hidden_states = norm_hidden_states.type_as(hidden_states)
                attn2_out = self.attn2(norm_hidden_states, encoder_hidden_states, None)
                used_mk_cross_attn = isinstance(attn2_out, _PendingCrossAttn)
                if used_mk_cross_attn:
                    hidden_states = hidden_states + attn2_out
                else:
                    hidden_states = (hidden_states + attn2_out).type_as(hidden_states)
                del attn2_out
            else:
                norm_hidden_states = self.norm2(hidden_states).type_as(hidden_states)
                attn2_out = self.attn2(norm_hidden_states, encoder_hidden_states, None)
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
                "(o1_kn=%s, mk_qkv=%s) used_to_out_res2=%s "
                "used_mk_cross_attn=%s%s",
                tuple(hidden_states.shape),
                used_reva2a,
                o1_kn,
                use_mk_qkv,
                used_to_out_res2,
                used_mk_cross_attn,
                diag,
            )

        if use_single_mod:
            norm_hidden_states = self.norm3(hidden_states, c_scale_msa, c_shift_msa)
            if norm_hidden_states is not hidden_states:
                norm_hidden_states = norm_hidden_states.type_as(hidden_states)
            ffn_out = self.ffn(norm_hidden_states)
            if ffn_out.__class__.__name__ == "_PendingFfn":
                hidden_states = hidden_states + ffn_out * c_gate_msa
            else:
                hidden_states = (hidden_states + ffn_out * c_gate_msa).type_as(
                    hidden_states
                )
            del ffn_out
        else:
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
        "Applied TPU patch: Track D "
        "(reva2a=%s, oproj_kn=%s, to_out_res2=%s, xattn_chain=%s, "
        "lp_llo=%s, bk_step=%s, async_w1=%s, donate_out=%s, single_mod=%s).",
        use_reva2a or use_full,
        use_oproj_kn,
        use_to_out_res2,
        use_chain,
        use_lp_llo,
        oproj_bk_step,
        use_async_w1,
        use_donate_out,
        use_single_mod,
    )
