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
``sum(x)`` and ``sum(x^2)`` in FP32 in one HBM read, and writes ``out``
directly in D-minor ``Layout((0, 1, 2))`` (HLO ``{2,1,0}``).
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
DEFAULT_NORM_SUB_ROWS = 64
DEFAULT_NORM_CHUNK_C = 256
DEFAULT_NORM_VMEM_LIMIT_BYTES = 64 * 1024 * 1024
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
    for cand in (sub_rows, 32, 16, NUM_SUBLANES):
        if NUM_SUBLANES <= cand <= eff_block_rows and eff_block_rows % cand == 0:
            eff_sub_rows = cand
            break

    return eff_block_rows, eff_sub_rows, eff_chunk_c


def _broadcast_mod_param(param: jax.Array, dim: int) -> tuple[jax.Array, int]:
    """Normalizes a 1D/2D/3D channel parameter to ``(B_p, NUM_SUBLANES, D)``."""
    if param.ndim == 1:
        reshaped, pb = param.reshape(1, 1, dim), 1
    elif param.ndim == 2:
        reshaped, pb = param[:, None, :], param.shape[0]
    elif param.ndim == 3:
        reshaped, pb = param, param.shape[0]
    else:
        raise ValueError(f"Expected 1D/2D/3D parameter, got shape {param.shape}.")
    return jnp.broadcast_to(reshaped, (pb, NUM_SUBLANES, dim)), pb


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
    inv_dim = jnp.float32(1.0 / dim)
    n_r = block_rows // sub_rows
    c_slices = [slice(i * chunk_c, (i + 1) * chunk_c) for i in range(dim // chunk_c)]

    def _run_sub_rows(r_idx: jax.Array | int) -> None:
        r_sl = pl.ds(r_idx * sub_rows, sub_rows)
        x0 = x_ref[0, r_sl, c_slices[0]].astype(jnp.float32)
        sum_x = x0
        sum_x2 = x0 * x0
        for sl in c_slices[1:]:
            xc = x_ref[0, r_sl, sl].astype(jnp.float32)
            sum_x = sum_x + xc
            sum_x2 = sum_x2 + xc * xc

        mean = jnp.sum(sum_x, axis=-1, keepdims=True) * inv_dim
        mean_x2 = jnp.sum(sum_x2, axis=-1, keepdims=True) * inv_dim
        var = jnp.maximum(mean_x2 - mean * mean, jnp.float32(0.0))
        inv_std = jax.lax.rsqrt(var + jnp.float32(eps))

        for sl in c_slices:
            x = x_ref[0, r_sl, sl].astype(jnp.float32)
            y = (x - mean) * inv_std
            p1 = p1_ref[0, 0:1, sl]
            p2 = p2_ref[0, 0:1, sl]
            if has_adaln and out_ref.dtype == jnp.bfloat16:
                # Match AdaLayerNorm.forward_native BF16 rounding steps:
                # bf16(ln(x)) * bf16(1 + scale) + bf16(shift).
                y = y.astype(jnp.bfloat16) * p1.astype(jnp.bfloat16) + p2.astype(
                    jnp.bfloat16
                )
            else:
                y = y * p1.astype(jnp.float32) + p2.astype(jnp.float32)
            out_ref[0, r_sl, sl] = y.astype(out_ref.dtype)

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
    """Single-pass D-minor Pallas LayerNorm / AdaLayerNorm over ``(B, S, D)``."""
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

    p1_b, pb1 = _broadcast_mod_param(p1, dim)
    p2_b, pb2 = _broadcast_mod_param(p2, dim)

    eff_vmem = _resolve_vmem_limit_bytes(vmem_limit_bytes, interpret)
    eff_block_rows, eff_sub_rows, eff_chunk_c = _choose_tiling(
        seq_len=seq_len,
        dim=dim,
        itemsize=x.dtype.itemsize,
        block_rows=block_rows,
        sub_rows=sub_rows,
        chunk_c=chunk_c,
        vmem_limit_bytes=eff_vmem,
    )

    compiler_kwargs: dict[str, object] = {
        "dimension_semantics": ("parallel", "parallel"),
    }
    if eff_vmem is not None:
        compiler_kwargs["vmem_limit_bytes"] = eff_vmem
    if not interpret:
        compiler_kwargs["skip_device_barrier"] = True
        compiler_kwargs["disable_semaphore_checks"] = True
        compiler_kwargs["shape_invariant_numerics"] = False
        compiler_kwargs["needs_layout_passes"] = False
        if seq_len % eff_block_rows == 0:
            compiler_kwargs["disable_bounds_checks"] = True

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
        compiler_params=pltpu.CompilerParams(**compiler_kwargs),
        interpret=interpret,
    )(x, p1_b, p2_b)

    if not interpret:
        out = with_layout_constraint(out, Layout((0, 1, 2)))
    return out
