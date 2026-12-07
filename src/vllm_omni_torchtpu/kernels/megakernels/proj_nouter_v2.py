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
"""Flat 2D-grid Wan DiT attention projection megakernels for TPU v7x.

Applies the same load-time ``(K, N)`` tile-packed flat 2D-grid Pallas pattern
from ``ffn_nouter_v2`` to Wan 2.2 DiT's remaining heavy linear + glue
sub-blocks (pure dense BF16):

1. ``wan_norm_proj_v2``: M-outer fused ``LN1 + AdaLN1 -> W_qkv + bias`` reading
   ``x`` once into VMEM, peeling ``ci == 0`` (norm + dot) from ``ci > 0``
   (branch-free steady dot), with optional single-pass FP32 variance and snake
   ``ci`` traversal.
2. ``wan_out_proj_v2`` / ``wan_out_proj_nogate_v2``: flat 2D-grid N-outer
   ``W_out + bias + gate * residual`` (for ``attn1.to_out``) and
   ``W_out + bias + residual`` (for ``attn2.to_out``) with zero-extra-VMEM
   peeled rolling 4D weight prefetch or standard Mosaic-buffered fallback.

When ``seq_len`` is not divisible by ``bm`` (e.g. ``S = 18900`` on ``c2r4``),
each entry point zero-pads along the sequence dimension to
``ceil(S / bm) * bm`` and slices ``[:, :seq_len, :]`` back. Because every
operation is strictly token-wise and ``eps > 0``, rows ``0..S-1`` are
bit-unaffected by the padded tail rows.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.layout import Layout, with_layout_constraint
from jax.experimental.pallas import tpu as pltpu

from vllm_omni_torchtpu.kernels.diffusion_attention.block_sizes import detect_spec

NUM_SUBLANES = 8
NUM_LANES = 128
F32 = jnp.float32
BF16 = jnp.bfloat16

_SUB_M = 256
_SUB_N = 256


@dataclasses.dataclass(frozen=True)
class ProjNOuterV2Config:
    """Tiling and scheduling knobs for fused Wan attention projection kernels."""

    # M-outer norm1 + AdaLN1 + to_qkv (K=5120, N=15360)
    bm_qkv: int = 512
    bn_qkv: int = 1536
    bk_qkv: int = 1024
    w_buf_qkv: int = 2
    sub_n_qkv: int = 512
    ep_rows_qkv: int = 64
    norm_rows: int = 16
    snake_qkv: bool = True
    f32_bias_qkv: bool = False
    one_pass_norm: bool = True

    # N-outer to_out + bias + [gate *] residual (K=5120, N=5120)
    bm_out: int = 512
    bn_out: int = 1024
    bk_out: int = 1024
    w_buf_out: int = 1
    ep_rows_out: int = 64
    sub_m_out: int = 512
    sub_n_out: int = 512
    prefetch_w_out: bool = True

    # Shared compiler knobs
    vmem_limit_bytes: int = 59 * 1024 * 1024
    lp_scheduler: bool = False


DEFAULT_PROJ_V2_CONFIG = ProjNOuterV2Config()


def _mouter_norm_proj_kernel(
    x_ref: Any,  # (bm, D) BF16
    w_ref: Any,  # (D, bn) BF16
    b_ref: Any,  # (8, bn) FP32
    sc_ref: Any,  # (8, D) FP32
    sh_ref: Any,  # (8, D) FP32
    out_ref: Any,  # (bm, bn) BF16
    xn_vmem: Any,  # (bm, D) BF16 scratch VMEM (reused across all n_c chunks)
    *,
    bm: int,
    bn: int,
    dim: int,
    bk: int,
    sub_n: int,
    ep_rows: int,
    norm_rows: int,
    eps: float,
    f32_bias: bool,
    one_pass_norm: bool,
) -> None:
    """M-outer fused ``LN1 + AdaLN1 -> W_qkv + bias`` (1x x read)."""
    ci = pl.program_id(1)
    inv_d = 1.0 / dim
    n_k = dim // bk

    def _do_norm() -> None:
        one_plus_sc = F32(1.0) + sc_ref[0:1, :]
        sh_f = sh_ref[0:1, :]
        for r0 in range(0, bm, norm_rows):
            sl = slice(r0, r0 + norm_rows)
            xf = x_ref[sl, :].astype(F32)
            mean = jnp.sum(xf, axis=1, keepdims=True) * F32(inv_d)
            if one_pass_norm:
                ex2 = jnp.sum(xf * xf, axis=1, keepdims=True) * F32(inv_d)
                var = jnp.maximum(ex2 - mean * mean, F32(0.0))
                rstd = lax.rsqrt(var + F32(eps))
                xn_vmem[sl, :] = ((xf - mean) * rstd * one_plus_sc + sh_f).astype(BF16)
            else:
                diff = xf - mean
                var = jnp.sum(diff * diff, axis=1, keepdims=True) * F32(inv_d)
                rstd = lax.rsqrt(var + F32(eps))
                xn_vmem[sl, :] = (diff * rstd * one_plus_sc + sh_f).astype(BF16)

    def _dot_body() -> None:
        for sn in range(0, bn, sub_n):
            b_row = b_ref[0:1, sn : sn + sub_n]
            if not f32_bias:
                b_row = b_row.astype(BF16)
            acc = lax.dot(
                xn_vmem[:, 0:bk],
                w_ref[0:bk, sn : sn + sub_n],
                preferred_element_type=F32,
            )
            for ki in range(1, n_k):
                k_sl = slice(ki * bk, (ki + 1) * bk)
                acc = acc + lax.dot(
                    xn_vmem[:, k_sl],
                    w_ref[k_sl, sn : sn + sub_n],
                    preferred_element_type=F32,
                )
            for r0 in range(0, bm, ep_rows):
                sl = slice(r0, r0 + ep_rows)
                if f32_bias:
                    out_ref[sl, sn : sn + sub_n] = (acc[sl, :] + b_row).astype(BF16)
                else:
                    out_ref[sl, sn : sn + sub_n] = acc[sl, :].astype(BF16) + b_row

    @pl.when(ci > 0)
    def _steady() -> None:
        _dot_body()

    @pl.when(ci == 0)
    def _first() -> None:
        _do_norm()
        _dot_body()


def _emit_out_epilogue(
    acc: jax.Array,
    b_row: jax.Array,
    g_row: jax.Array | None,
    x_ref: Any,
    out_ref: Any,
    *,
    sm: int,
    sn: int,
    sub_m: int,
    sub_n: int,
    ep_rows: int,
    gate_is_bf16: bool,
) -> None:
    for r_off in range(0, sub_m, ep_rows):
        r_acc = slice(r_off, r_off + ep_rows)
        r_sl = slice(sm + r_off, sm + r_off + ep_rows)
        # Match TorchTPU F.linear rounding: bf16(acc) + bf16(bias).
        lin = acc[r_acc, :].astype(BF16) + b_row
        if g_row is None:
            out_ref[r_sl, sn : sn + sub_n] = x_ref[r_sl, sn : sn + sub_n] + lin
        elif gate_is_bf16:
            out_ref[r_sl, sn : sn + sub_n] = x_ref[r_sl, sn : sn + sub_n] + lin * g_row
        else:
            o = lin.astype(F32) * g_row
            out_ref[r_sl, sn : sn + sub_n] = (
                x_ref[r_sl, sn : sn + sub_n].astype(F32) + o
            ).astype(BF16)


def _out_kernel(
    a_ref: Any,  # (bm, K) BF16
    w_ref: Any,  # (K, bn) BF16
    b_ref: Any,  # (8, bn) FP32
    gate_ref: Any,  # (8, bn) FP32 (ignored when has_gate=False)
    x_ref: Any,  # (bm, bn) BF16
    out_ref: Any,  # (bm, bn) BF16
    *,
    bm: int,
    bn: int,
    in_dim: int,
    bk: int,
    ep_rows: int,
    sub_m: int,
    sub_n: int,
    has_gate: bool,
    gate_is_bf16: bool,
) -> None:
    n_k = in_dim // bk
    for sn in range(0, bn, sub_n):
        b_row = b_ref[0:1, sn : sn + sub_n].astype(BF16)
        g_row: jax.Array | None = None
        if has_gate:
            g_row = gate_ref[0:1, sn : sn + sub_n]
            if gate_is_bf16:
                g_row = g_row.astype(BF16)
        for sm in range(0, bm, sub_m):
            acc = lax.dot(
                a_ref[sm : sm + sub_m, 0:bk],
                w_ref[0:bk, sn : sn + sub_n],
                preferred_element_type=F32,
            )
            for ki in range(1, n_k):
                k_sl = slice(ki * bk, (ki + 1) * bk)
                acc = acc + lax.dot(
                    a_ref[sm : sm + sub_m, k_sl],
                    w_ref[k_sl, sn : sn + sub_n],
                    preferred_element_type=F32,
                )
            _emit_out_epilogue(
                acc,
                b_row,
                g_row,
                x_ref,
                out_ref,
                sm=sm,
                sn=sn,
                sub_m=sub_m,
                sub_n=sub_n,
                ep_rows=ep_rows,
                gate_is_bf16=gate_is_bf16,
            )


def _out_kernel_peeled_prefetch(
    a_ref: Any,  # (bm, K) BF16
    w_hbm: Any,  # (n_c, n_s, K, sub_n) BF16 in HBM
    b_ref: Any,  # (8, bn) FP32
    gate_ref: Any,  # (8, bn) FP32 (ignored when has_gate=False)
    x_ref: Any,  # (bm, bn) BF16
    out_ref: Any,  # (bm, bn) BF16
    w_vmem: Any,  # (n_s, K, sub_n) BF16 scratch VMEM
    w_sems: Any,  # (n_s,) DMA semaphores
    *,
    bm: int,
    bn: int,
    in_dim: int,
    bk: int,
    ep_rows: int,
    sub_m: int,
    sub_n: int,
    n_c: int,
    n_m: int,
    has_gate: bool,
    gate_is_bf16: bool,
) -> None:
    """Peeled N-outer ``W_out`` with zero-extra-VMEM rolling weight prefetch."""
    n_k = in_dim // bk
    n_s = bn // sub_n
    ci = pl.program_id(0)
    mi = pl.program_id(1)
    is_first = mi == 0

    def _run_slice(si: int) -> None:
        sn = si * sub_n
        b_row = b_ref[0:1, sn : sn + sub_n].astype(BF16)
        g_row: jax.Array | None = None
        if has_gate:
            g_row = gate_ref[0:1, sn : sn + sub_n]
            if gate_is_bf16:
                g_row = g_row.astype(BF16)
        for sm in range(0, bm, sub_m):
            acc = lax.dot(
                a_ref[sm : sm + sub_m, 0:bk],
                w_vmem[si, 0:bk, :],
                preferred_element_type=F32,
            )
            for ki in range(1, n_k):
                k_sl = slice(ki * bk, (ki + 1) * bk)
                acc = acc + lax.dot(
                    a_ref[sm : sm + sub_m, k_sl],
                    w_vmem[si, k_sl, :],
                    preferred_element_type=F32,
                )
            _emit_out_epilogue(
                acc,
                b_row,
                g_row,
                x_ref,
                out_ref,
                sm=sm,
                sn=sn,
                sub_m=sub_m,
                sub_n=sub_n,
                ep_rows=ep_rows,
                gate_is_bf16=gate_is_bf16,
            )

    @pl.when((ci == 0) & is_first)
    def _kick0() -> None:
        for si in range(n_s):
            pltpu.make_async_copy(w_hbm.at[0, si], w_vmem.at[si], w_sems.at[si]).start()

    if n_m == 1:
        has_next = ci < n_c - 1
        for si in range(n_s):
            pltpu.make_async_copy(w_hbm.at[ci, si], w_vmem.at[si], w_sems.at[si]).wait()
            _run_slice(si)

            @pl.when(has_next)
            def _pf_single(_si: int = si) -> None:
                pltpu.make_async_copy(
                    w_hbm.at[ci + 1, _si], w_vmem.at[_si], w_sems.at[_si]
                ).start()

        return

    is_last = mi == n_m - 1
    is_steady = (~is_first) & (~is_last)

    @pl.when(is_steady)
    def _steady() -> None:
        for si in range(n_s):
            _run_slice(si)

    @pl.when(is_first)
    def _first() -> None:
        for si in range(n_s):
            pltpu.make_async_copy(w_hbm.at[ci, si], w_vmem.at[si], w_sems.at[si]).wait()
            _run_slice(si)

    @pl.when(is_last)
    def _last() -> None:
        has_next = ci < n_c - 1
        for si in range(n_s):
            _run_slice(si)

            @pl.when(has_next)
            def _pf(_si: int = si) -> None:
                pltpu.make_async_copy(
                    w_hbm.at[ci + 1, _si], w_vmem.at[_si], w_sems.at[_si]
                ).start()


def _pack_vec(v: jax.Array, dim: int) -> jax.Array:
    if v.ndim == 1:
        v = v.reshape(1, 1, dim)
    elif v.ndim == 2:
        v = v[:, None, :]
    elif v.ndim != 3:
        raise ValueError(f"Expected 1D/2D/3D param, got {v.shape}.")
    return jnp.broadcast_to(v.astype(F32), (v.shape[0], NUM_SUBLANES, dim))


def _cparams(
    cfg: ProjNOuterV2Config,
    interpret: bool,
    *,
    dimension_semantics: tuple[str, str] = ("parallel", "parallel"),
) -> pltpu.CompilerParams:
    kw: dict[str, Any] = {"dimension_semantics": dimension_semantics}
    if not interpret:
        spec = detect_spec()
        if cfg.vmem_limit_bytes > spec.vmem_bytes:
            req_mib = cfg.vmem_limit_bytes // (1024 * 1024)
            spec_mib = spec.vmem_bytes // (1024 * 1024)
            raise ValueError(
                f"proj_nouter_v2 requires {req_mib} MiB VMEM, which exceeds "
                f"detected {spec.name} VMEM ({spec_mib} MiB)."
            )
        kw["vmem_limit_bytes"] = cfg.vmem_limit_bytes
        kw["disable_bounds_checks"] = True
        kw["skip_device_barrier"] = True
        if cfg.lp_scheduler:
            kw["flags"] = {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True}
    return pltpu.CompilerParams(**kw)


def _check_qkv_cfg(
    seq_len: int, dim: int, out_dim: int, cfg: ProjNOuterV2Config
) -> None:
    checks: list[tuple[bool, str]] = [
        (seq_len % cfg.bm_qkv == 0 and cfg.bm_qkv % _SUB_M == 0, "bm_qkv"),
        (out_dim % cfg.bn_qkv == 0 and cfg.bn_qkv % _SUB_N == 0, "bn_qkv"),
        (dim % cfg.bk_qkv == 0 and cfg.bk_qkv % NUM_LANES == 0, "bk_qkv"),
        (
            cfg.bm_qkv % cfg.ep_rows_qkv == 0 and cfg.ep_rows_qkv % NUM_SUBLANES == 0,
            "ep_qkv",
        ),
        (
            cfg.sub_n_qkv >= _SUB_N
            and cfg.sub_n_qkv % _SUB_N == 0
            and cfg.bn_qkv % cfg.sub_n_qkv == 0,
            "sub_n_qkv",
        ),
        (
            cfg.norm_rows >= NUM_SUBLANES
            and cfg.norm_rows % NUM_SUBLANES == 0
            and cfg.bm_qkv % cfg.norm_rows == 0,
            "norm_rows",
        ),
    ]
    for ok, name in checks:
        if not ok:
            raise ValueError(f"wan_norm_proj_v2: bad {name} in {cfg}.")


def _check_out_cfg(
    seq_len: int, in_dim: int, out_dim: int, cfg: ProjNOuterV2Config
) -> None:
    checks: list[tuple[bool, str]] = [
        (seq_len % cfg.bm_out == 0 and cfg.bm_out % _SUB_M == 0, "bm_out"),
        (out_dim % cfg.bn_out == 0 and cfg.bn_out % _SUB_N == 0, "bn_out"),
        (in_dim % cfg.bk_out == 0 and cfg.bk_out % NUM_LANES == 0, "bk_out"),
        (
            cfg.sub_m_out >= _SUB_M
            and cfg.sub_m_out % _SUB_M == 0
            and cfg.bm_out % cfg.sub_m_out == 0,
            "sub_m_out",
        ),
        (
            cfg.sub_n_out >= _SUB_N
            and cfg.sub_n_out % _SUB_N == 0
            and cfg.bn_out % cfg.sub_n_out == 0,
            "sub_n_out",
        ),
        (
            cfg.sub_m_out % cfg.ep_rows_out == 0
            and cfg.ep_rows_out % NUM_SUBLANES == 0,
            "ep_out",
        ),
    ]
    for ok, name in checks:
        if not ok:
            raise ValueError(f"wan_out_proj_v2: bad {name} in {cfg}.")


@functools.partial(jax.jit, static_argnames=("eps", "cfg", "interpret"))
def wan_norm_proj_v2(
    x: jax.Array,
    scale: jax.Array,
    shift: jax.Array,
    w_proj: jax.Array,
    b_proj: jax.Array,
    *,
    eps: float,
    cfg: ProjNOuterV2Config = DEFAULT_PROJ_V2_CONFIG,
    interpret: bool = False,
) -> jax.Array:
    """``AdaLN(LN(x)) @ W_proj + b_proj`` via M-outer fused Pallas."""
    batch, seq_len, dim = x.shape
    out_dim = b_proj.shape[-1]
    if seq_len <= 0:
        raise ValueError(f"wan_norm_proj_v2: expected seq_len > 0, got {seq_len}.")
    pad_rows = (-seq_len) % cfg.bm_qkv
    if pad_rows > 0 and eps <= 0:
        raise ValueError(
            f"wan_norm_proj_v2: eps must be > 0 when padding seq_len={seq_len}."
        )
    padded_seq_len = seq_len + pad_rows
    _check_qkv_cfg(padded_seq_len, dim, out_dim, cfg)

    x_in = jnp.pad(x, ((0, 0), (0, pad_rows), (0, 0))) if pad_rows > 0 else x
    if not interpret:
        x_in = with_layout_constraint(x_in, Layout((0, 1, 2)))

    chunk_packed = w_proj.ndim == 3
    n_chunks = out_dim // cfg.bn_qkv
    n_m = padded_seq_len // cfg.bm_qkv
    b_8 = jnp.broadcast_to(
        b_proj.reshape(1, out_dim).astype(F32), (NUM_SUBLANES, out_dim)
    )
    scale_b = _pack_vec(scale, dim)
    shift_b = _pack_vec(shift, dim)
    w_mode = pl.Buffered(cfg.w_buf_qkv)

    def _ci_map(mi: Any, ci: Any) -> Any:
        if not cfg.snake_qkv:
            return ci
        return jnp.where((mi & 1) == 0, ci, (n_chunks - 1) - ci)

    if chunk_packed:
        w_spec = pl.BlockSpec(
            (None, dim, cfg.bn_qkv),
            lambda mi, ci: (_ci_map(mi, ci), 0, 0),
            pipeline_mode=w_mode,
        )
    else:
        w_spec = pl.BlockSpec(
            (dim, cfg.bn_qkv),
            lambda mi, ci: (0, _ci_map(mi, ci)),
            pipeline_mode=w_mode,
        )
    cparams = _cparams(cfg, interpret, dimension_semantics=("arbitrary", "arbitrary"))

    def _run_fused(x_2d: jax.Array, sc_2d: jax.Array, sh_2d: jax.Array) -> jax.Array:
        return pl.pallas_call(
            functools.partial(
                _mouter_norm_proj_kernel,
                bm=cfg.bm_qkv,
                bn=cfg.bn_qkv,
                dim=dim,
                bk=cfg.bk_qkv,
                sub_n=cfg.sub_n_qkv,
                ep_rows=cfg.ep_rows_qkv,
                norm_rows=cfg.norm_rows,
                eps=eps,
                f32_bias=cfg.f32_bias_qkv,
                one_pass_norm=cfg.one_pass_norm,
            ),
            out_shape=jax.ShapeDtypeStruct((padded_seq_len, out_dim), x.dtype),
            grid=(n_m, n_chunks),
            in_specs=[
                pl.BlockSpec((cfg.bm_qkv, dim), lambda mi, ci: (mi, 0)),
                w_spec,
                pl.BlockSpec(
                    (NUM_SUBLANES, cfg.bn_qkv),
                    lambda mi, ci: (0, _ci_map(mi, ci)),
                ),
                pl.BlockSpec((NUM_SUBLANES, dim), lambda mi, ci: (0, 0)),
                pl.BlockSpec((NUM_SUBLANES, dim), lambda mi, ci: (0, 0)),
            ],
            out_specs=pl.BlockSpec(
                (cfg.bm_qkv, cfg.bn_qkv),
                lambda mi, ci: (mi, _ci_map(mi, ci)),
            ),
            scratch_shapes=[pltpu.VMEM((cfg.bm_qkv, dim), x.dtype)],
            compiler_params=cparams,
            interpret=interpret,
            name="wan_norm_proj_v2",
        )(x_2d, w_proj, b_8, sc_2d, sh_2d)

    if batch == 1:
        out = _run_fused(x_in[0], scale_b[0], shift_b[0])[None]
    else:
        sc_in = jnp.broadcast_to(scale_b, (batch, NUM_SUBLANES, dim))
        sh_in = jnp.broadcast_to(shift_b, (batch, NUM_SUBLANES, dim))
        out = jax.vmap(_run_fused)(x_in, sc_in, sh_in)
    if pad_rows > 0:
        out = out[:, :seq_len, :]
    if not interpret:
        out = with_layout_constraint(out, Layout((0, 1, 2)))
    return out


def _wan_out_proj_v2_impl(
    a: jax.Array,
    x_res: jax.Array,
    gate: jax.Array | None,
    w_out: jax.Array,
    b_out: jax.Array,
    *,
    cfg: ProjNOuterV2Config,
    interpret: bool,
) -> jax.Array:
    batch, seq_len, in_dim = a.shape
    out_dim = x_res.shape[-1]
    if seq_len <= 0:
        raise ValueError(f"wan_out_proj_v2: expected seq_len > 0, got {seq_len}.")
    pad_rows = (-seq_len) % cfg.bm_out
    padded_seq_len = seq_len + pad_rows
    _check_out_cfg(padded_seq_len, in_dim, out_dim, cfg)

    a_in = jnp.pad(a, ((0, 0), (0, pad_rows), (0, 0))) if pad_rows > 0 else a
    x_in = jnp.pad(x_res, ((0, 0), (0, pad_rows), (0, 0))) if pad_rows > 0 else x_res
    if not interpret:
        a_in = with_layout_constraint(a_in, Layout((0, 1, 2)))
        x_in = with_layout_constraint(x_in, Layout((0, 1, 2)))

    use_prefetch = cfg.prefetch_w_out and w_out.ndim == 4
    chunk_packed = w_out.ndim == 3
    if cfg.prefetch_w_out and w_out.ndim != 4:
        raise ValueError(
            f"wan_out_proj_v2: prefetch_w_out=True requires 4D "
            f"(n_c, n_s, K, sub_n) weight, got shape {w_out.shape}."
        )
    n_chunks = out_dim // cfg.bn_out
    n_m = padded_seq_len // cfg.bm_out
    has_gate = gate is not None
    gate_is_bf16 = bool(has_gate and gate.dtype == BF16)
    gate_b = (
        _pack_vec(gate, out_dim)
        if gate is not None
        else jnp.ones((1, NUM_SUBLANES, out_dim), dtype=F32)
    )
    b_8 = jnp.broadcast_to(
        b_out.reshape(1, out_dim).astype(F32), (NUM_SUBLANES, out_dim)
    )

    if use_prefetch:
        n_s = cfg.bn_out // cfg.sub_n_out
        expected_shape = (n_chunks, n_s, in_dim, cfg.sub_n_out)
        if w_out.shape != expected_shape:
            raise ValueError(
                f"wan_out_proj_v2: prefetch_w_out=True expected weight shape "
                f"{expected_shape}, got {w_out.shape}."
            )
        cparams = _cparams(
            cfg, interpret, dimension_semantics=("arbitrary", "arbitrary")
        )
        kname = "wan_out_proj_v2_pf" if has_gate else "wan_out_proj_ng_v2_pf"

        def _run_one(a_2d: jax.Array, x_2d: jax.Array, gate_2d: jax.Array) -> jax.Array:
            return pl.pallas_call(
                functools.partial(
                    _out_kernel_peeled_prefetch,
                    bm=cfg.bm_out,
                    bn=cfg.bn_out,
                    in_dim=in_dim,
                    bk=cfg.bk_out,
                    ep_rows=cfg.ep_rows_out,
                    sub_m=cfg.sub_m_out,
                    sub_n=cfg.sub_n_out,
                    n_c=n_chunks,
                    n_m=n_m,
                    has_gate=has_gate,
                    gate_is_bf16=gate_is_bf16,
                ),
                out_shape=jax.ShapeDtypeStruct((padded_seq_len, out_dim), x_res.dtype),
                grid=(n_chunks, n_m),
                in_specs=[
                    pl.BlockSpec((cfg.bm_out, in_dim), lambda ci, mi: (mi, 0)),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec((NUM_SUBLANES, cfg.bn_out), lambda ci, mi: (0, ci)),
                    pl.BlockSpec((NUM_SUBLANES, cfg.bn_out), lambda ci, mi: (0, ci)),
                    pl.BlockSpec((cfg.bm_out, cfg.bn_out), lambda ci, mi: (mi, ci)),
                ],
                out_specs=pl.BlockSpec(
                    (cfg.bm_out, cfg.bn_out), lambda ci, mi: (mi, ci)
                ),
                scratch_shapes=[
                    pltpu.VMEM((n_s, in_dim, cfg.sub_n_out), w_out.dtype),
                    pltpu.SemaphoreType.DMA((n_s,)),
                ],
                compiler_params=cparams,
                interpret=interpret,
                name=kname,
            )(a_2d, w_out, b_8, gate_2d, x_2d)

    else:
        w_mode = pl.Buffered(cfg.w_buf_out)
        if chunk_packed:
            w_spec = pl.BlockSpec(
                (None, in_dim, cfg.bn_out),
                lambda ci, mi: (ci, 0, 0),
                pipeline_mode=w_mode,
            )
        else:
            w_spec = pl.BlockSpec(
                (in_dim, cfg.bn_out), lambda ci, mi: (0, ci), pipeline_mode=w_mode
            )
        cparams = _cparams(cfg, interpret)
        kname = "wan_out_proj_v2" if has_gate else "wan_out_proj_ng_v2"

        def _run_one(a_2d: jax.Array, x_2d: jax.Array, gate_2d: jax.Array) -> jax.Array:
            return pl.pallas_call(
                functools.partial(
                    _out_kernel,
                    bm=cfg.bm_out,
                    bn=cfg.bn_out,
                    in_dim=in_dim,
                    bk=cfg.bk_out,
                    ep_rows=cfg.ep_rows_out,
                    sub_m=cfg.sub_m_out,
                    sub_n=cfg.sub_n_out,
                    has_gate=has_gate,
                    gate_is_bf16=gate_is_bf16,
                ),
                out_shape=jax.ShapeDtypeStruct((padded_seq_len, out_dim), x_res.dtype),
                grid=(n_chunks, n_m),
                in_specs=[
                    pl.BlockSpec((cfg.bm_out, in_dim), lambda ci, mi: (mi, 0)),
                    w_spec,
                    pl.BlockSpec((NUM_SUBLANES, cfg.bn_out), lambda ci, mi: (0, ci)),
                    pl.BlockSpec((NUM_SUBLANES, cfg.bn_out), lambda ci, mi: (0, ci)),
                    pl.BlockSpec((cfg.bm_out, cfg.bn_out), lambda ci, mi: (mi, ci)),
                ],
                out_specs=pl.BlockSpec(
                    (cfg.bm_out, cfg.bn_out), lambda ci, mi: (mi, ci)
                ),
                compiler_params=cparams,
                interpret=interpret,
                name=kname,
            )(a_2d, w_out, b_8, gate_2d, x_2d)

    if batch == 1:
        out = _run_one(a_in[0], x_in[0], gate_b[0])[None]
    else:
        gate_in = jnp.broadcast_to(gate_b, (batch, NUM_SUBLANES, out_dim))
        out = jax.vmap(_run_one)(a_in, x_in, gate_in)
    if pad_rows > 0:
        out = out[:, :seq_len, :]
    if not interpret:
        out = with_layout_constraint(out, Layout((0, 1, 2)))
    return out


@functools.partial(jax.jit, static_argnames=("cfg", "interpret"))
def wan_out_proj_v2(
    a: jax.Array,
    x_res: jax.Array,
    gate: jax.Array,
    w_out: jax.Array,
    b_out: jax.Array,
    *,
    cfg: ProjNOuterV2Config = DEFAULT_PROJ_V2_CONFIG,
    interpret: bool = False,
) -> jax.Array:
    """``x_res + gate * (a @ W_out + b_out)`` via flat 2D-grid Pallas."""
    return _wan_out_proj_v2_impl(
        a, x_res, gate, w_out, b_out, cfg=cfg, interpret=interpret
    )


@functools.partial(jax.jit, static_argnames=("cfg", "interpret"))
def wan_out_proj_nogate_v2(
    a: jax.Array,
    x_res: jax.Array,
    w_out: jax.Array,
    b_out: jax.Array,
    *,
    cfg: ProjNOuterV2Config = DEFAULT_PROJ_V2_CONFIG,
    interpret: bool = False,
) -> jax.Array:
    """``x_res + (a @ W_out + b_out)`` via flat 2D-grid Pallas."""
    return _wan_out_proj_v2_impl(
        a, x_res, None, w_out, b_out, cfg=cfg, interpret=interpret
    )


def _cfg_hash(cfg: ProjNOuterV2Config) -> str:
    return hashlib.sha256(repr(dataclasses.astuple(cfg)).encode()).hexdigest()[:8]


@functools.cache
def wan_norm_proj_v2_op(
    cfg: ProjNOuterV2Config = DEFAULT_PROJ_V2_CONFIG,
    chunk_packed: bool = True,
):
    """Build the torch custom op wrapping ``wan_norm_proj_v2``."""
    from torch_tpu._internal import pallas

    def _fn(
        x: jax.Array,
        scale: jax.Array,
        shift: jax.Array,
        w_proj: jax.Array,
        b_proj: jax.Array,
        eps: float,
    ) -> jax.Array:
        return wan_norm_proj_v2(x, scale, shift, w_proj, b_proj, eps=eps, cfg=cfg)

    _fn.__annotations__ = {
        "x": jax.Array,
        "scale": jax.Array,
        "shift": jax.Array,
        "w_proj": jax.Array,
        "b_proj": jax.Array,
        "eps": float,
        "return": jax.Array,
    }
    tag = "ck" if chunk_packed else "kn"
    name = (
        f"pallas::wan_norm_proj_v2_{tag}_"
        f"{cfg.bm_qkv}x{cfg.bn_qkv}x{cfg.bk_qkv}b{cfg.w_buf_qkv}_"
        f"su{cfg.sub_n_qkv}_nr{cfg.norm_rows}_sn{int(cfg.snake_qkv)}_"
        f"fb{int(cfg.f32_bias_qkv)}_1p{int(cfg.one_pass_norm)}_"
        f"lp{int(cfg.lp_scheduler)}_{_cfg_hash(cfg)}"
    )
    op = pallas.jax_op(name, _fn)

    def _fake(
        x: Any,
        scale: Any,
        shift: Any,
        w_proj: Any,
        b_proj: Any,
        eps: float,
    ) -> Any:
        del scale, shift, w_proj, eps
        return x.new_empty((x.shape[0], x.shape[1], b_proj.shape[0]))

    op.register_fake(_fake)
    return op


@functools.cache
def wan_out_proj_v2_op(
    cfg: ProjNOuterV2Config = DEFAULT_PROJ_V2_CONFIG,
    chunk_packed: bool = True,
):
    """Build the torch custom op wrapping ``wan_out_proj_v2`` (gated)."""
    from torch_tpu._internal import pallas

    def _fn(
        a: jax.Array,
        x_res: jax.Array,
        gate: jax.Array,
        w_out: jax.Array,
        b_out: jax.Array,
    ) -> jax.Array:
        return wan_out_proj_v2(a, x_res, gate, w_out, b_out, cfg=cfg)

    _fn.__annotations__ = {
        "a": jax.Array,
        "x_res": jax.Array,
        "gate": jax.Array,
        "w_out": jax.Array,
        "b_out": jax.Array,
        "return": jax.Array,
    }
    tag = "ck" if chunk_packed else "kn"
    name = (
        f"pallas::wan_out_proj_v2_{tag}_"
        f"{cfg.bm_out}x{cfg.bn_out}x{cfg.bk_out}b{cfg.w_buf_out}_"
        f"s{cfg.sub_m_out}x{cfg.sub_n_out}_pf{int(cfg.prefetch_w_out)}_"
        f"lp{int(cfg.lp_scheduler)}_{_cfg_hash(cfg)}"
    )
    op = pallas.jax_op(name, _fn)

    def _fake(a: Any, x_res: Any, gate: Any, w_out: Any, b_out: Any) -> Any:
        del a, gate, w_out, b_out
        return x_res.new_empty(x_res.shape)

    op.register_fake(_fake)
    return op


@functools.cache
def wan_out_proj_nogate_v2_op(
    cfg: ProjNOuterV2Config = DEFAULT_PROJ_V2_CONFIG,
    chunk_packed: bool = True,
):
    """Build the torch custom op wrapping ``wan_out_proj_nogate_v2`` (ungated)."""
    from torch_tpu._internal import pallas

    def _fn(
        a: jax.Array,
        x_res: jax.Array,
        w_out: jax.Array,
        b_out: jax.Array,
    ) -> jax.Array:
        return wan_out_proj_nogate_v2(a, x_res, w_out, b_out, cfg=cfg)

    _fn.__annotations__ = {
        "a": jax.Array,
        "x_res": jax.Array,
        "w_out": jax.Array,
        "b_out": jax.Array,
        "return": jax.Array,
    }
    tag = "ck" if chunk_packed else "kn"
    name = (
        f"pallas::wan_out_proj_ng_v2_{tag}_"
        f"{cfg.bm_out}x{cfg.bn_out}x{cfg.bk_out}b{cfg.w_buf_out}_"
        f"s{cfg.sub_m_out}x{cfg.sub_n_out}_pf{int(cfg.prefetch_w_out)}_"
        f"lp{int(cfg.lp_scheduler)}_{_cfg_hash(cfg)}"
    )
    op = pallas.jax_op(name, _fn)

    def _fake(a: Any, x_res: Any, w_out: Any, b_out: Any) -> Any:
        del a, w_out, b_out
        return x_res.new_empty(x_res.shape)

    op.register_fake(_fake)
    return op
