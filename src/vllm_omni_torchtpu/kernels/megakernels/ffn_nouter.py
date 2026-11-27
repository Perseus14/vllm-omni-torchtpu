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
"""N-outer 1x-weight-read Wan FFN megakernel pair for TPU v7x.

Why two N-outer kernels instead of one M-outer weight-streaming kernel:
  Streaming W_up and W_dn inside an M-outer loop re-reads 10.5 GB of weights per
  block and restarts the weight pipeline on every row tile (measured 5.56–6.26
  ms/blk, neutral-to-negative E2E). Reading each weight ONCE in an N-outer loop
  while streaming the activations via ``emit_pipeline`` with register-sized
  ``(256, 256)`` output tiles and ``sub_rows`` epilogues sustains >1,020 TF/s on
  8 concurrent v7x TensorCores (matching Track D's ``_to_out_res2_kernel``):

  1. ``ffn_up_gelu_nouter``: optional fused ``LN3 + AdaLN3`` -> ``W_up`` (1x
     weight read across N-chunks) + f32 bias + exact FP32 ``lax.tanh`` GELU in
     VREG-sized ``ep_rows`` slices -> BF16 ``(B, S, ffn_dim)``.
  2. ``ffn_dn_gate_res_nouter``: ``W_dn`` (1x weight read across N-chunks) + f32
     bias -> ``x + gate * out`` in VREG-sized ``ep_rows`` slices -> BF16
     ``(B, S, D)``.

Math is 100% exact: BF16 inputs/weights, FP32 matmul accumulation, FP32 bias,
exact FP32 ``lax.tanh`` GELU, FP32 gate/residual.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.layout import Layout, with_layout_constraint
from jax.experimental.pallas import tpu as pltpu

from vllm_omni_torchtpu.kernels.megakernels.ffn_fused import (
    BF16,
    F32,
    NUM_LANES,
    NUM_SUBLANES,
    gelu_tanh_f32,
)
from vllm_omni_torchtpu.kernels.wan_norm_adaln import wan_layer_norm_adaln

_SUB_M = 256
_SUB_N = 256


@dataclasses.dataclass(frozen=True)
class FfnNOuterConfig:
    """Tiling and scheduling knobs for the 2-kernel N-outer FFN pair."""

    # Up-projection kernel: LN3/AdaLN3 (optional) -> W_up + bias + exact FP32 GELU
    bm_up: int = 512
    bn_up: int = 2304  # divides 13824 (6 chunks x 22.5 MiB); 4608 = 3 chunks x 45 MiB
    bk_up: int = 1024  # divides 5120 (1024, 1280, 2560, 5120)
    fuse_norm: bool = True
    double_buf_w_up: bool = False
    # Down-projection kernel: W_dn + bias -> x + gate * out
    bm_dn: int = 256
    bn_dn: int = 1280  # divides 5120 (4 chunks x 33.75 MiB); 1024 = 5 chunks x 27 MiB
    bk_dn: int = 1536  # divides 13824 (512, 1536, 2304, 4608, 13824)
    double_buf_w_dn: bool = False
    # Shared VREG / compiler knobs
    ep_rows: int = 64  # epilogue/GELU row slice (32 or 64 -> 8 or 16 VREGs)
    ln_sub_rows: int = 64
    ln_chunk_c: int = 256
    vmem_limit_bytes: int = 59 * 1024 * 1024
    lp_scheduler: bool = True
    tanh_impl: str = "tanh"


DEFAULT_NOUTER_CONFIG = FfnNOuterConfig()


def _dma_start(src: Any, dst: Any, sem: Any) -> None:
    pltpu.make_async_copy(src, dst, sem).start()


def _dma_wait(src: Any, dst: Any, sem: Any) -> None:
    pltpu.make_async_copy(src, dst, sem).wait()


def _pack_vec(v: jax.Array, dim: int, dtype: Any) -> jax.Array:
    """Broadcasts a 1D/2D/3D per-channel parameter to ``(B_p, 8, dim)``."""
    if v.ndim == 1:
        v = v.reshape(1, 1, dim)
    elif v.ndim == 2:
        v = v[:, None, :]
    elif v.ndim != 3:
        raise ValueError(f"Expected 1D/2D/3D param, got shape {v.shape}.")
    return jnp.broadcast_to(v.astype(dtype), (v.shape[0], NUM_SUBLANES, dim))


def _adaln_vmem(
    x_ref: Any,
    p1_vmem: Any,
    p2_vmem: Any,
    xn_vmem: Any,
    *,
    bm: int,
    dim: int,
    sub_rows: int,
    chunk_c: int,
    eps: float,
) -> None:
    """Single-pass LayerNorm + AdaLN matching ``wan_norm_adaln`` BF16 rounding."""
    inv_dim = F32(1.0 / dim)
    n_r = bm // sub_rows
    c_slices = [slice(i * chunk_c, (i + 1) * chunk_c) for i in range(dim // chunk_c)]

    def _run_rows(ri: Any) -> None:
        r_sl = pl.ds(ri * sub_rows, sub_rows)
        x0 = x_ref[r_sl, c_slices[0]].astype(F32)
        sum_x = x0
        sum_x2 = x0 * x0
        for sl in c_slices[1:]:
            xc = x_ref[r_sl, sl].astype(F32)
            sum_x = sum_x + xc
            sum_x2 = sum_x2 + xc * xc
        mean = jnp.sum(sum_x, axis=-1, keepdims=True) * inv_dim
        mean_x2 = jnp.sum(sum_x2, axis=-1, keepdims=True) * inv_dim
        var = jnp.maximum(mean_x2 - mean * mean, F32(0.0))
        inv_std = lax.rsqrt(var + F32(eps))
        for sl in c_slices:
            y16 = ((x_ref[r_sl, sl].astype(F32) - mean) * inv_std).astype(BF16)
            xn_vmem[r_sl, sl] = y16 * p1_vmem[0:1, sl] + p2_vmem[0:1, sl]

    if n_r == 1:
        _run_rows(0)
    else:
        lax.fori_loop(0, n_r, lambda ri, _: _run_rows(ri), None)


def _ffn_up_gelu_kernel(
    x_hbm: Any,  # (S, D) BF16
    p1_hbm: Any,  # (8, D) BF16  bf16(1 + scale)
    p2_hbm: Any,  # (8, D) BF16  bf16(shift)
    w_up_hbm: Any,  # (n_chunks, D, bn_up) or (D, F) BF16
    b_up_hbm: Any,  # (8, F) FP32
    g_hbm: Any,  # (S, F) BF16 output
    sems: Any,  # DMA(3)
    *,
    seq_len: int,
    dim: int,
    ffn_dim: int,
    eps: float,
    cfg: FfnNOuterConfig,
    chunk_packed: bool,
) -> None:
    """N-outer 1x-W_up kernel: optional LN3+AdaLN3 -> W_up + bias + exact FP32 GELU."""
    bm = cfg.bm_up
    bn = cfg.bn_up
    bk = cfg.bk_up
    n_m = seq_len // bm
    n_chunks = ffn_dim // bn
    n_k = dim // bk
    ep_rows = cfg.ep_rows

    def _w_src(ci: int) -> Any:
        if chunk_packed:
            return w_up_hbm.at[ci]
        return w_up_hbm.at[:, pl.ds(ci * bn, bn)]

    def body(
        b_up_vmem: Any,
        p1_vmem: Any,
        p2_vmem: Any,
        w_vmem: Any,
        xn_vmem: Any,
    ) -> None:
        _dma_start(b_up_hbm, b_up_vmem, sems.at[2])
        if cfg.fuse_norm:
            _dma_start(p1_hbm, p1_vmem, sems.at[2])
            _dma_start(p2_hbm, p2_vmem, sems.at[2])
            _dma_wait(p1_hbm, p1_vmem, sems.at[2])
            _dma_wait(p2_hbm, p2_vmem, sems.at[2])
        _dma_wait(b_up_hbm, b_up_vmem, sems.at[2])

        if cfg.double_buf_w_up:
            _dma_start(_w_src(0), w_vmem.at[0], sems.at[0])

        for ci in range(n_chunks):
            n_off = ci * bn
            if cfg.double_buf_w_up:
                cur = ci & 1
                nxt = 1 - cur
                _dma_wait(_w_src(ci), w_vmem.at[cur], sems.at[cur])
                if ci + 1 < n_chunks:
                    _dma_start(_w_src(ci + 1), w_vmem.at[nxt], sems.at[nxt])
                w_cur = w_vmem.at[cur]
            else:
                _dma_start(_w_src(ci), w_vmem, sems.at[0])
                _dma_wait(_w_src(ci), w_vmem, sems.at[0])
                w_cur = w_vmem

            def _tile_body(
                step: Any,
                x_ref: Any,
                g_out_ref: Any,
                *,
                _n_off: int = n_off,
                _w_cur: Any = w_cur,
            ) -> None:
                del step
                if cfg.fuse_norm:
                    _adaln_vmem(
                        x_ref,
                        p1_vmem,
                        p2_vmem,
                        xn_vmem,
                        bm=bm,
                        dim=dim,
                        sub_rows=cfg.ln_sub_rows,
                        chunk_c=cfg.ln_chunk_c,
                        eps=eps,
                    )
                    a_src = xn_vmem
                else:
                    a_src = x_ref

                for sn in range(0, bn, _SUB_N):
                    b_row = b_up_vmem[0:1, _n_off + sn : _n_off + sn + _SUB_N]
                    for sm in range(0, bm, _SUB_M):
                        acc = lax.dot(
                            a_src[sm : sm + _SUB_M, 0:bk],
                            _w_cur[0:bk, sn : sn + _SUB_N],
                            preferred_element_type=F32,
                        )
                        for ki in range(1, n_k):
                            k_sl = slice(ki * bk, (ki + 1) * bk)
                            acc = acc + lax.dot(
                                a_src[sm : sm + _SUB_M, k_sl],
                                _w_cur[k_sl, sn : sn + _SUB_N],
                                preferred_element_type=F32,
                            )
                        for r_off in range(0, _SUB_M, ep_rows):
                            r_acc = slice(r_off, r_off + ep_rows)
                            r_sl = slice(sm + r_off, sm + r_off + ep_rows)
                            h = acc[r_acc, :] + b_row
                            g_out_ref[r_sl, sn : sn + _SUB_N] = gelu_tanh_f32(
                                h, cfg.tanh_impl
                            ).astype(BF16)

            pltpu.emit_pipeline(
                _tile_body,
                grid=(n_m,),
                in_specs=[pl.BlockSpec((bm, dim), lambda mi: (mi, 0))],
                out_specs=[pl.BlockSpec((bm, bn), lambda mi: (mi, 0))],
                _explicit_indices=True,
            )(x_hbm, g_hbm.at[:, pl.ds(n_off, bn)])

    w_shape = (2, dim, bn) if cfg.double_buf_w_up else (dim, bn)
    xn_shape = (bm, dim) if cfg.fuse_norm else (NUM_SUBLANES, NUM_LANES)
    p_shape = (NUM_SUBLANES, dim) if cfg.fuse_norm else (NUM_SUBLANES, NUM_LANES)
    pl.run_scoped(
        body,
        pltpu.VMEM((NUM_SUBLANES, ffn_dim), F32),
        pltpu.VMEM(p_shape, BF16),
        pltpu.VMEM(p_shape, BF16),
        pltpu.VMEM(w_shape, BF16),
        pltpu.VMEM(xn_shape, BF16),
    )


def _ffn_dn_gate_res_kernel(
    g_hbm: Any,  # (S, F) BF16
    w_dn_hbm: Any,  # (n_chunks, F, bn_dn) or (F, D) BF16
    b_dn_hbm: Any,  # (8, D) FP32
    gate_hbm: Any,  # (8, D) FP32
    x_hbm: Any,  # (S, D) BF16 residual
    out_hbm: Any,  # (S, D) BF16 output
    sems: Any,  # DMA(3)
    *,
    seq_len: int,
    dim: int,
    ffn_dim: int,
    cfg: FfnNOuterConfig,
    chunk_packed: bool,
) -> None:
    """N-outer 1x-W_dn kernel: W_dn + bias -> x + gate * out."""
    bm = cfg.bm_dn
    bn = cfg.bn_dn
    bk = cfg.bk_dn
    n_m = seq_len // bm
    n_chunks = dim // bn
    n_k = ffn_dim // bk
    ep_rows = cfg.ep_rows

    def _w_src(ci: int) -> Any:
        if chunk_packed:
            return w_dn_hbm.at[ci]
        return w_dn_hbm.at[:, pl.ds(ci * bn, bn)]

    def body(b_dn_vmem: Any, gate_vmem: Any, w_vmem: Any) -> None:
        _dma_start(b_dn_hbm, b_dn_vmem, sems.at[2])
        _dma_start(gate_hbm, gate_vmem, sems.at[2])
        _dma_wait(b_dn_hbm, b_dn_vmem, sems.at[2])
        _dma_wait(gate_hbm, gate_vmem, sems.at[2])

        if cfg.double_buf_w_dn:
            _dma_start(_w_src(0), w_vmem.at[0], sems.at[0])

        for ci in range(n_chunks):
            n_off = ci * bn
            if cfg.double_buf_w_dn:
                cur = ci & 1
                nxt = 1 - cur
                _dma_wait(_w_src(ci), w_vmem.at[cur], sems.at[cur])
                if ci + 1 < n_chunks:
                    _dma_start(_w_src(ci + 1), w_vmem.at[nxt], sems.at[nxt])
                w_cur = w_vmem.at[cur]
            else:
                _dma_start(_w_src(ci), w_vmem, sems.at[0])
                _dma_wait(_w_src(ci), w_vmem, sems.at[0])
                w_cur = w_vmem

            def _tile_body(
                step: Any,
                g_ref: Any,
                x_ref: Any,
                out_ref: Any,
                *,
                _n_off: int = n_off,
                _w_cur: Any = w_cur,
            ) -> None:
                del step
                for sn in range(0, bn, _SUB_N):
                    col_sl = slice(_n_off + sn, _n_off + sn + _SUB_N)
                    b_row = b_dn_vmem[0:1, col_sl]
                    g_row = gate_vmem[0:1, col_sl]
                    for sm in range(0, bm, _SUB_M):
                        acc = lax.dot(
                            g_ref[sm : sm + _SUB_M, 0:bk],
                            _w_cur[0:bk, sn : sn + _SUB_N],
                            preferred_element_type=F32,
                        )
                        for ki in range(1, n_k):
                            k_sl = slice(ki * bk, (ki + 1) * bk)
                            acc = acc + lax.dot(
                                g_ref[sm : sm + _SUB_M, k_sl],
                                _w_cur[k_sl, sn : sn + _SUB_N],
                                preferred_element_type=F32,
                            )
                        for r_off in range(0, _SUB_M, ep_rows):
                            r_acc = slice(r_off, r_off + ep_rows)
                            r_sl = slice(sm + r_off, sm + r_off + ep_rows)
                            o = (acc[r_acc, :] + b_row) * g_row
                            out_ref[r_sl, sn : sn + _SUB_N] = (
                                x_ref[r_sl, sn : sn + _SUB_N].astype(F32) + o
                            ).astype(BF16)

            pltpu.emit_pipeline(
                _tile_body,
                grid=(n_m,),
                in_specs=[
                    pl.BlockSpec((bm, ffn_dim), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, bn), lambda mi, _ci=ci: (mi, _ci)),
                ],
                out_specs=[pl.BlockSpec((bm, bn), lambda mi: (mi, 0))],
                _explicit_indices=True,
            )(g_hbm, x_hbm, out_hbm.at[:, pl.ds(n_off, bn)])

    w_shape = (2, ffn_dim, bn) if cfg.double_buf_w_dn else (ffn_dim, bn)
    pl.run_scoped(
        body,
        pltpu.VMEM((NUM_SUBLANES, dim), F32),
        pltpu.VMEM((NUM_SUBLANES, dim), F32),
        pltpu.VMEM(w_shape, BF16),
    )


def _check_config(seq_len: int, dim: int, ffn_dim: int, cfg: FfnNOuterConfig) -> None:
    checks = (
        (seq_len % cfg.bm_up == 0 and cfg.bm_up % _SUB_M == 0, "bm_up"),
        (ffn_dim % cfg.bn_up == 0 and cfg.bn_up % _SUB_N == 0, "bn_up"),
        (dim % cfg.bk_up == 0 and cfg.bk_up % NUM_LANES == 0, "bk_up"),
        (seq_len % cfg.bm_dn == 0 and cfg.bm_dn % _SUB_M == 0, "bm_dn"),
        (dim % cfg.bn_dn == 0 and cfg.bn_dn % _SUB_N == 0, "bn_dn"),
        (ffn_dim % cfg.bk_dn == 0 and cfg.bk_dn % NUM_LANES == 0, "bk_dn"),
        (_SUB_M % cfg.ep_rows == 0 and cfg.ep_rows % NUM_SUBLANES == 0, "ep_rows"),
        (
            cfg.bm_up % cfg.ln_sub_rows == 0 and cfg.ln_sub_rows % NUM_SUBLANES == 0,
            "ln_sub_rows",
        ),
        (dim % cfg.ln_chunk_c == 0 and cfg.ln_chunk_c % NUM_LANES == 0, "ln_chunk_c"),
    )
    for ok, name in checks:
        if not ok:
            raise ValueError(
                f"wan_ffn_nouter: invalid {name} in {cfg} "
                f"for S={seq_len}, D={dim}, F={ffn_dim}."
            )


def _compiler_params(cfg: FfnNOuterConfig, interpret: bool) -> pltpu.CompilerParams:
    kw: dict[str, Any] = {}
    if not interpret:
        kw["vmem_limit_bytes"] = cfg.vmem_limit_bytes
        kw["disable_bounds_checks"] = True
        kw["skip_device_barrier"] = True
        if cfg.lp_scheduler:
            kw["flags"] = {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True}
    return pltpu.CompilerParams(**kw)


@functools.partial(jax.jit, static_argnames=("eps", "cfg", "interpret"))
def wan_ffn_up_gelu_nouter(
    x: jax.Array,
    scale: jax.Array,
    shift: jax.Array,
    w_up: jax.Array,
    b_up: jax.Array,
    *,
    eps: float,
    cfg: FfnNOuterConfig = DEFAULT_NOUTER_CONFIG,
    interpret: bool = False,
) -> jax.Array:
    """``gelu_tanh(W_up(AdaLN3(LN3(x))) + b_up)`` via N-outer 1x-weight kernel.

    Accepts ``w_up`` either as 2D ``(D, F)`` or 3D chunk-packed
    ``(F // bn_up, D, bn_up)``.
    """
    if x.ndim != 3:
        raise ValueError(f"Expected (B, S, D), got {x.shape}.")
    batch, seq_len, dim = x.shape
    ffn_dim = b_up.shape[-1]
    _check_config(seq_len, dim, ffn_dim, cfg)

    chunk_packed = w_up.ndim == 3
    want = (ffn_dim // cfg.bn_up, dim, cfg.bn_up) if chunk_packed else (dim, ffn_dim)
    if w_up.shape != want:
        raise ValueError(f"w_up expected shape {want}, got {w_up.shape}.")

    if not interpret:
        x = with_layout_constraint(x, Layout((0, 1, 2)))

    if not cfg.fuse_norm:
        x_in = wan_layer_norm_adaln(
            x,
            scale,
            shift,
            eps=eps,
            has_adaln=True,
            has_weight=False,
            has_bias=False,
            interpret=interpret,
        )
        p1_b = jnp.zeros((1, NUM_SUBLANES, NUM_LANES), dtype=BF16)
        p2_b = jnp.zeros((1, NUM_SUBLANES, NUM_LANES), dtype=BF16)
    else:
        x_in = x
        p1_b = _pack_vec((F32(1.0) + scale.astype(F32)).astype(x.dtype), dim, x.dtype)
        p2_b = _pack_vec(shift, dim, x.dtype)

    b_up_8 = jnp.broadcast_to(
        b_up.reshape(1, ffn_dim).astype(F32), (NUM_SUBLANES, ffn_dim)
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    cparams = _compiler_params(cfg, interpret)

    def _run_one(x_2d: jax.Array, p1_2d: jax.Array, p2_2d: jax.Array) -> jax.Array:
        return pl.pallas_call(
            functools.partial(
                _ffn_up_gelu_kernel,
                seq_len=seq_len,
                dim=dim,
                ffn_dim=ffn_dim,
                eps=eps,
                cfg=cfg,
                chunk_packed=chunk_packed,
            ),
            out_shape=jax.ShapeDtypeStruct((seq_len, ffn_dim), x.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=[hbm, hbm, hbm, hbm, hbm],
                out_specs=hbm,
                scratch_shapes=[pltpu.SemaphoreType.DMA((3,))],
                grid=(1,),
            ),
            compiler_params=cparams,
            interpret=interpret,
            name="wan_ffn_up_gelu_nouter",
        )(x_2d, p1_2d, p2_2d, w_up, b_up_8)

    if batch == 1:
        g = _run_one(x_in[0], p1_b[0], p2_b[0])[None]
    else:
        p1_in = jnp.broadcast_to(p1_b, (batch, p1_b.shape[1], p1_b.shape[2]))
        p2_in = jnp.broadcast_to(p2_b, (batch, p2_b.shape[1], p2_b.shape[2]))
        g = jax.vmap(_run_one)(x_in, p1_in, p2_in)
    if not interpret:
        g = with_layout_constraint(g, Layout((0, 1, 2)))
    return g


@functools.partial(jax.jit, static_argnames=("cfg", "interpret"))
def wan_ffn_dn_gate_res_nouter(
    g: jax.Array,
    x_res: jax.Array,
    gate: jax.Array,
    w_dn: jax.Array,
    b_dn: jax.Array,
    *,
    cfg: FfnNOuterConfig = DEFAULT_NOUTER_CONFIG,
    interpret: bool = False,
) -> jax.Array:
    """``x_res + gate * (g @ W_dn + b_dn)`` via N-outer 1x-weight kernel.

    Accepts ``w_dn`` either as 2D ``(F, D)`` or 3D chunk-packed
    ``(D // bn_dn, F, bn_dn)``.
    """
    if g.ndim != 3 or x_res.ndim != 3:
        raise ValueError(f"Expected 3D g and x_res, got {g.shape} and {x_res.shape}.")
    batch, seq_len, ffn_dim = g.shape
    dim = x_res.shape[-1]
    _check_config(seq_len, dim, ffn_dim, cfg)

    chunk_packed = w_dn.ndim == 3
    want = (dim // cfg.bn_dn, ffn_dim, cfg.bn_dn) if chunk_packed else (ffn_dim, dim)
    if w_dn.shape != want:
        raise ValueError(f"w_dn expected shape {want}, got {w_dn.shape}.")

    if not interpret:
        g = with_layout_constraint(g, Layout((0, 1, 2)))
        x_res = with_layout_constraint(x_res, Layout((0, 1, 2)))

    gate_b = _pack_vec(gate, dim, F32)
    b_dn_8 = jnp.broadcast_to(b_dn.reshape(1, dim).astype(F32), (NUM_SUBLANES, dim))
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    cparams = _compiler_params(cfg, interpret)

    def _run_one(g_2d: jax.Array, x_2d: jax.Array, gate_2d: jax.Array) -> jax.Array:
        return pl.pallas_call(
            functools.partial(
                _ffn_dn_gate_res_kernel,
                seq_len=seq_len,
                dim=dim,
                ffn_dim=ffn_dim,
                cfg=cfg,
                chunk_packed=chunk_packed,
            ),
            out_shape=jax.ShapeDtypeStruct((seq_len, dim), x_res.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=[hbm, hbm, hbm, hbm, hbm],
                out_specs=hbm,
                scratch_shapes=[pltpu.SemaphoreType.DMA((3,))],
                grid=(1,),
            ),
            compiler_params=cparams,
            interpret=interpret,
            name="wan_ffn_dn_gate_res_nouter",
        )(g_2d, w_dn, b_dn_8, gate_2d, x_2d)

    if batch == 1:
        out = _run_one(g[0], x_res[0], gate_b[0])[None]
    else:
        gate_in = jnp.broadcast_to(gate_b, (batch, NUM_SUBLANES, dim))
        out = jax.vmap(_run_one)(g, x_res, gate_in)
    if not interpret:
        out = with_layout_constraint(out, Layout((0, 1, 2)))
    return out


@functools.partial(jax.jit, static_argnames=("eps", "cfg", "interpret"))
def wan_ffn_nouter(
    x: jax.Array,
    scale: jax.Array,
    shift: jax.Array,
    gate: jax.Array,
    w_up: jax.Array,
    b_up: jax.Array,
    w_dn: jax.Array,
    b_dn: jax.Array,
    *,
    eps: float,
    cfg: FfnNOuterConfig = DEFAULT_NOUTER_CONFIG,
    interpret: bool = False,
) -> jax.Array:
    """Full FFN sub-block via the 2-kernel N-outer 1x-weight-read pair."""
    g = wan_ffn_up_gelu_nouter(
        x, scale, shift, w_up, b_up, eps=eps, cfg=cfg, interpret=interpret
    )
    return wan_ffn_dn_gate_res_nouter(
        g, x, gate, w_dn, b_dn, cfg=cfg, interpret=interpret
    )


@functools.cache
def wan_ffn_nouter_op(
    cfg: FfnNOuterConfig = DEFAULT_NOUTER_CONFIG,
    chunk_packed: bool = True,
) -> Any:
    """Builds the torch custom op wrapping ``wan_ffn_nouter``."""
    from torch.tpu import pallas

    def _fn(
        x: jax.Array,
        scale: jax.Array,
        shift: jax.Array,
        gate: jax.Array,
        w_up: jax.Array,
        b_up: jax.Array,
        w_dn: jax.Array,
        b_dn: jax.Array,
        eps: float,
    ) -> jax.Array:
        return wan_ffn_nouter(
            x, scale, shift, gate, w_up, b_up, w_dn, b_dn, eps=eps, cfg=cfg
        )

    tag = "ck" if chunk_packed else "kn"
    name = (
        f"pallas::wan_ffn_nouter_{tag}_u{cfg.bm_up}x{cfg.bn_up}x{cfg.bk_up}"
        f"_d{cfg.bm_dn}x{cfg.bn_dn}x{cfg.bk_dn}_fn{int(cfg.fuse_norm)}"
    )
    op = pallas.jax_op(name, _fn)
    op.register_fake(lambda x, *_: x.new_empty(x.shape))
    return op
