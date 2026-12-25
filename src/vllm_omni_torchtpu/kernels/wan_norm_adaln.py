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
"""Single-pass in-VMEM Pallas LayerNorm and AdaLayerNorm kernels for Wan on TPU.

Ported from upstream PR #54 by Jitendra Jalwaniya.

XLA lowers ``LayerNorm`` / ``AdaLayerNorm`` over ``(B, S, D)`` in two separate
HBM sweeps (mean/variance reduction + elementwise normalize/scale/shift) and
can trigger SparseCore D<->S transposes around S-minor reductions. This kernel
tiles ``(B, S, D)`` into D-minor ``(1, block_rows, D)`` VMEM windows, sub-tiles
each window into VREG-friendly ``(sub_rows, chunk_c)`` blocks, accumulates
``sum(x - p)`` and ``sum((x - p)^2)`` in FP32 in one HBM read, and writes
``out`` directly in D-minor ``Layout((0, 1, 2))`` (HLO ``{2,1,0}``).

``p`` is a per-row pivot (the mean of the row's first ``chunk_c`` lanes). It
keeps the one-pass ``E[x^2] - E[x]^2`` variance accurate for rows whose mean
is large relative to their spread, where the unshifted form cancels
catastrophically in FP32.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.layout import Layout, with_layout_constraint
from jax.experimental.pallas import tpu as pltpu

NUM_SUBLANES = 8
NUM_LANES = 128
DEFAULT_NORM_BLOCK_ROWS = 1024
DEFAULT_NORM_SUB_ROWS = 128
DEFAULT_NORM_CHUNK_C = 256
DEFAULT_NORM_VMEM_LIMIT_BYTES = 64 * 1024 * 1024
# Tiling budget when no explicit ``vmem_limit_bytes`` is set (TPU kinds outside
# ``_VMEM_VALIDATED_TPU_KINDS``): the smallest default scoped VMEM limit among
# supported TPUs, so the default 1024-row window cannot exceed it.
DEFAULT_SCOPED_VMEM_BUDGET_BYTES = 16 * 1024 * 1024
_VMEM_VALIDATED_TPU_KINDS = ("7x", "v6")


def _resolve_vmem_limit_bytes(
    vmem_limit_bytes: int | None, interpret: Any
) -> int | None:
    if interpret:
        return None
    if vmem_limit_bytes is not None:
        return vmem_limit_bytes
    try:
        devices = jax.devices()
    except RuntimeError:
        return None
    tpu_kinds = [
        getattr(d, "device_kind", "").lower()
        for d in devices
        if getattr(d, "platform", "") == "tpu"
    ]
    if tpu_kinds and all(
        any(tag in kind for tag in _VMEM_VALIDATED_TPU_KINDS) for kind in tpu_kinds
    ):
        return DEFAULT_NORM_VMEM_LIMIT_BYTES
    return None


def _choose_tiling(
    *,
    seq_len: int,
    dim: int,
    itemsize: int,
    block_rows: int,
    sub_rows: int,
    chunk_c: int,
    vmem_limit_bytes: int | None,
) -> tuple[int, int, int]:
    """Selects VMEM-safe ``(eff_block_rows, eff_sub_rows, eff_chunk_c)``."""
    eff_chunk_c = NUM_LANES
    for cand in (chunk_c, 256, NUM_LANES):
        if cand >= NUM_LANES and cand % NUM_LANES == 0 and dim % cand == 0:
            eff_chunk_c = cand
            break

    if seq_len >= sub_rows:
        eff_block_rows = min(
            block_rows, ((seq_len + sub_rows - 1) // sub_rows) * sub_rows
        )
    else:
        eff_block_rows = max(
            NUM_SUBLANES,
            ((seq_len + NUM_SUBLANES - 1) // NUM_SUBLANES) * NUM_SUBLANES,
        )

    if vmem_limit_bytes is not None and dim > 0 and itemsize > 0:
        # Double-buffered x + double-buffered out = 4 windows.
        max_rows = (
            (int(vmem_limit_bytes * 0.85) // (4 * dim * itemsize))
            // NUM_SUBLANES
            * NUM_SUBLANES
        )
        if max_rows >= NUM_SUBLANES:
            eff_block_rows = min(eff_block_rows, max_rows)

    eff_block_rows = max(NUM_SUBLANES, (eff_block_rows // NUM_SUBLANES) * NUM_SUBLANES)

    eff_sub_rows = NUM_SUBLANES
    for cand in (sub_rows, 64, 32, 16, NUM_SUBLANES):
        if NUM_SUBLANES <= cand <= eff_block_rows and eff_block_rows % cand == 0:
            eff_sub_rows = cand
            break

    return eff_block_rows, eff_sub_rows, eff_chunk_c


def _compiler_params(
    eff_vmem: int | None, interpret: Any, *, ragged: bool
) -> pltpu.CompilerParams:
    kwargs: dict[str, object] = {"dimension_semantics": ("parallel", "parallel")}
    if eff_vmem is not None:
        kwargs["vmem_limit_bytes"] = eff_vmem
    if not interpret:
        kwargs["skip_device_barrier"] = True
        kwargs["disable_semaphore_checks"] = True
        kwargs["shape_invariant_numerics"] = False
        kwargs["needs_layout_passes"] = False
        if not ragged:
            kwargs["disable_bounds_checks"] = True
    return pltpu.CompilerParams(**kwargs)


def _broadcast_mod_param(
    param: jax.Array, dim: int, batch: int
) -> tuple[jax.Array, int]:
    """Normalizes a 1D/2D/3D channel parameter to ``(B_p, NUM_SUBLANES, D)``.

    Accepts ``(D,)``, ``(B_p, D)`` or ``(B_p, 1, D)`` with ``B_p in (1, B)``.
    Anything else raises: the BlockSpec reads only row 0 of each ``B_p`` slab,
    and bounds checks may be disabled.
    """
    ok = param.shape[-1] == dim and (
        param.ndim == 1
        or (param.ndim == 2 and param.shape[0] in (1, batch))
        or (param.ndim == 3 and param.shape[0] in (1, batch) and param.shape[1] == 1)
    )
    if not ok:
        raise ValueError(
            f"Expected parameter shape (D,), (B_p, D) or (B_p, 1, D) with "
            f"D={dim} and B_p in (1, {batch}), got {param.shape}."
        )
    if param.ndim == 1:
        reshaped, pb = param.reshape(1, 1, dim), 1
    elif param.ndim == 2:
        reshaped, pb = param[:, None, :], param.shape[0]
    elif param.ndim == 3:
        reshaped, pb = param, param.shape[0]
    else:
        raise ValueError(f"Expected 1D/2D/3D parameter, got shape {param.shape}.")
    return jnp.broadcast_to(reshaped, (pb, NUM_SUBLANES, dim)), pb


def _row_stats(
    x_ref: jax.Ref, r_sl: Any, sub_rows: int, chunk_c: int, dim: int, eps: float
) -> tuple[jax.Array, jax.Array]:
    """Per-row ``(mean, rstd)`` of ``x_ref[0, r_sl, :]`` as ``(sub_rows, 1)`` FP32.

    One read of the rows. Accumulates ``x - p`` and ``(x - p)^2`` lane-wise
    (one cross-lane reduce per row at the end), where ``p`` is the mean of
    the row's first ``chunk_c`` lanes; the shift keeps ``E[d^2] - E[d]^2``
    accurate when ``|mean| >> std``.
    """
    x0 = x_ref[0, r_sl, 0:chunk_c].astype(jnp.float32)
    pivot = jnp.broadcast_to(
        jnp.sum(x0, axis=-1, keepdims=True) * jnp.float32(1.0 / chunk_c),
        (sub_rows, chunk_c),
    )
    d = x0 - pivot
    sum_d, sum_d2 = d, d * d
    for c in range(1, dim // chunk_c):
        d = x_ref[0, r_sl, c * chunk_c : (c + 1) * chunk_c].astype(jnp.float32) - pivot
        sum_d = sum_d + d
        sum_d2 = sum_d2 + d * d
    inv_dim = jnp.float32(1.0 / dim)
    mean_d = jnp.sum(sum_d, axis=-1, keepdims=True) * inv_dim
    var = jnp.maximum(
        jnp.sum(sum_d2, axis=-1, keepdims=True) * inv_dim - mean_d * mean_d,
        jnp.float32(0.0),
    )
    return pivot[:, 0:1] + mean_d, jax.lax.rsqrt(var + jnp.float32(eps))


def _sub_row_slice(r_idx: jax.Array | int, sub_rows: int) -> Any:
    if isinstance(r_idx, int):
        return pl.ds(r_idx * sub_rows, sub_rows)
    return pl.ds(pl.multiple_of(r_idx * sub_rows, sub_rows), sub_rows)


def _norm_adaln_kernel(
    x_ref: jax.Ref,
    p1_ref: jax.Ref,
    p2_ref: jax.Ref,
    out_ref: jax.Ref,
    *,
    block_rows: int,
    sub_rows: int,
    dim: int,
    chunk_c: int,
    eps: float,
    has_adaln: bool,
) -> None:
    n_r = block_rows // sub_rows
    bf16_mod = has_adaln and out_ref.dtype == jnp.bfloat16

    def _run_sub_rows(r_idx: jax.Array | int) -> None:
        r_sl = _sub_row_slice(r_idx, sub_rows)
        mean, rstd = _row_stats(x_ref, r_sl, sub_rows, chunk_c, dim, eps)
        # Broadcast once per sub-row block, not once per lane chunk.
        mean = jnp.broadcast_to(mean, (sub_rows, chunk_c))
        rstd = jnp.broadcast_to(rstd, (sub_rows, chunk_c))
        for c in range(dim // chunk_c):
            sl = slice(c * chunk_c, (c + 1) * chunk_c)
            y = (x_ref[0, r_sl, sl].astype(jnp.float32) - mean) * rstd
            # p1/p2 windows hold NUM_SUBLANES identical rows: broadcasting
            # them over a leading dim reuses the vregs (no sublane broadcast).
            y = y.reshape(sub_rows // NUM_SUBLANES, NUM_SUBLANES, chunk_c)
            p1 = p1_ref[0, :, sl]
            p2 = p2_ref[0, :, sl]
            if bf16_mod:
                # Match AdaLayerNorm.forward_native BF16 rounding steps:
                # bf16(ln(x)) * bf16(1 + scale) + bf16(shift).
                y = y.astype(jnp.bfloat16) * p1.astype(jnp.bfloat16) + p2.astype(
                    jnp.bfloat16
                )
            else:
                y = y * p1.astype(jnp.float32) + p2.astype(jnp.float32)
            out_ref[0, r_sl, sl] = y.reshape(sub_rows, chunk_c).astype(out_ref.dtype)

    if n_r == 1:
        _run_sub_rows(0)
    else:
        jax.lax.fori_loop(0, n_r, lambda ri, _: _run_sub_rows(ri), None)


@functools.partial(
    jax.jit,
    static_argnames=(
        "eps",
        "has_adaln",
        "block_rows",
        "sub_rows",
        "chunk_c",
        "vmem_limit_bytes",
        "interpret",
    ),
)
def wan_layer_norm_adaln(
    x: jax.Array,
    p1: jax.Array,
    p2: jax.Array,
    *,
    eps: float,
    has_adaln: bool,
    block_rows: int = DEFAULT_NORM_BLOCK_ROWS,
    sub_rows: int = DEFAULT_NORM_SUB_ROWS,
    chunk_c: int = DEFAULT_NORM_CHUNK_C,
    vmem_limit_bytes: int | None = None,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """Single-pass D-minor Pallas LayerNorm / AdaLayerNorm over ``(B, S, D)``.

    ``has_adaln=True``: ``ln(x) * (1 + p1) + p2`` (``p1`` = scale, ``p2`` =
    shift). For BF16 ``x`` this reproduces ``AdaLayerNorm.forward_native``'s
    BF16 rounding steps assuming BF16 ``scale``/``shift``; callers with FP32
    modulation on BF16 activations should use the stock path.
    ``has_adaln=False``: affine LayerNorm ``ln(x) * p1 + p2`` (weight, bias)
    in FP32, rounded once to ``x.dtype``.
    """
    if x.ndim != 3:
        raise ValueError(f"Expected 3D input (B, S, D), got shape {x.shape}.")
    batch, seq_len, dim = x.shape
    if dim % NUM_LANES != 0:
        raise ValueError(
            f"wan_layer_norm_adaln requires D % {NUM_LANES} == 0, got D={dim}."
        )

    if not interpret:
        x = with_layout_constraint(x, Layout((0, 1, 2)))

    if has_adaln:
        p1 = jnp.float32(1.0) + p1.astype(jnp.float32)
        if x.dtype == jnp.bfloat16:
            p1 = p1.astype(jnp.bfloat16)

    p1_b, pb1 = _broadcast_mod_param(p1, dim, batch)
    p2_b, pb2 = _broadcast_mod_param(p2, dim, batch)

    eff_vmem = _resolve_vmem_limit_bytes(vmem_limit_bytes, interpret)
    eff_block_rows, eff_sub_rows, eff_chunk_c = _choose_tiling(
        seq_len=seq_len,
        dim=dim,
        itemsize=x.dtype.itemsize,
        block_rows=block_rows,
        sub_rows=sub_rows,
        chunk_c=chunk_c,
        vmem_limit_bytes=(
            eff_vmem if eff_vmem is not None else DEFAULT_SCOPED_VMEM_BUDGET_BYTES
        ),
    )

    out = pl.pallas_call(
        functools.partial(
            _norm_adaln_kernel,
            block_rows=eff_block_rows,
            sub_rows=eff_sub_rows,
            dim=dim,
            chunk_c=eff_chunk_c,
            eps=eps,
            has_adaln=has_adaln,
        ),
        out_shape=jax.ShapeDtypeStruct((batch, seq_len, dim), x.dtype),
        grid=(batch, pl.cdiv(seq_len, eff_block_rows)),
        in_specs=[
            pl.BlockSpec((1, eff_block_rows, dim), lambda b, s: (b, s, 0)),
            pl.BlockSpec(
                (1, NUM_SUBLANES, dim),
                lambda b, s, pb=pb1: (0 if pb == 1 else b, 0, 0),
            ),
            pl.BlockSpec(
                (1, NUM_SUBLANES, dim),
                lambda b, s, pb=pb2: (0 if pb == 1 else b, 0, 0),
            ),
        ],
        out_specs=pl.BlockSpec((1, eff_block_rows, dim), lambda b, s: (b, s, 0)),
        compiler_params=_compiler_params(
            eff_vmem, interpret, ragged=seq_len % eff_block_rows != 0
        ),
        interpret=interpret,
    )(x, p1_b, p2_b)

    if not interpret:
        out = with_layout_constraint(out, Layout((0, 1, 2)))
    return out


def wan_adaln_jax_op_fn(
    x: jax.Array, scale: jax.Array, shift: jax.Array, eps: float
) -> jax.Array:
    """``jax_op`` entry point: ``layer_norm(x) * (1 + scale) + shift``."""
    return wan_layer_norm_adaln(x, scale, shift, eps=eps, has_adaln=True)
