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
"""Fused q/k RMSNorm + interleaved RoPE (+ optional BHSD transpose) for Wan on TPU.

Wan's self-attention normalizes q and k with an RMSNorm over all
``heads * head_dim`` channels, then rotates interleaved (even, odd) channel
pairs of every head. This kernel reads the q and k column blocks of the
fused QKV projection output once and writes the normalized, rotated q and k
once, either in row-major ``(T, H * D)`` (``qk_norm_rope``) or directly in
head-major ``(B, H, S, D)`` (``qk_norm_rope_bhsd``), eliminating the separate
``(B, S, H, D) -> (B, H, S, D)`` physical relayout copies ahead of Ulysses
all-to-all and flash attention.

Per row of q (and k), with ``C = heads * head_dim``::

    y = bf16(x * rsqrt(mean(x ^ 2) + eps) * w)  # RMSNorm, f32 math
    out = y * cos + (y @ P) * sin  # per head, f32 math

``cos``/``sin`` hold each half-dim frequency repeated for its pair, and ``P``
is the signed pair-swap permutation (``(y @ P)[2i] = -y[2i+1]``,
``(y @ P)[2i+1] = y[2i]``). The permutation runs on the otherwise idle MXU
and is exact (one +-1 term per output).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

NUM_SUBLANES = 8
NUM_LANES = 128
DEFAULT_BLOCK_ROWS = 256
DEFAULT_QKV_BLOCK_ROWS = 384
DEFAULT_QKV_STATS_BLOCK_ROWS = 384
DEFAULT_VMEM_LIMIT_BYTES = 64 * 1024 * 1024
_VMEM_VALIDATED_TPU_KINDS = ("7x", "v6")


def _resolve_vmem_limit_bytes(
    vmem_limit_bytes: int | None, interpret: bool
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
        return DEFAULT_VMEM_LIMIT_BYTES
    return None


def _pair_swap(head_dim: int) -> np.ndarray:
    p = np.zeros((head_dim, head_dim), np.float32)
    even = np.arange(0, head_dim, 2)
    p[even + 1, even] = -1.0
    p[even, even + 1] = 1.0
    return p


def _kernel(
    q_ref: jax.Ref,
    k_ref: jax.Ref,
    wq_ref: jax.Ref,
    wk_ref: jax.Ref,
    cos_ref: jax.Ref,
    sin_ref: jax.Ref,
    p_ref: jax.Ref,
    q_out_ref: jax.Ref,
    k_out_ref: jax.Ref,
    *,
    eps: float,
    head_dim: int,
    num_heads: int,
    q_scale: float = 1.0,
    k_scale: float = 1.0,
) -> None:
    cos = cos_ref[...].astype(jnp.float32)
    sin = sin_ref[...].astype(jnp.float32)
    inv_dim = 1.0 / (head_dim * num_heads)
    heads = [slice(h * head_dim, (h + 1) * head_dim) for h in range(num_heads)]
    for x_ref, w_ref, o_ref, scale in (
        (q_ref, wq_ref, q_out_ref, q_scale),
        (k_ref, wk_ref, k_out_ref, k_scale),
    ):
        # Row statistics over all heads first; the head loop keeps the f32
        # temporaries at (block_rows, head_dim).
        sum_sq = sum(
            jnp.sum(jnp.square(x_ref[:, sl].astype(jnp.float32)), -1, keepdims=True)
            for sl in heads
        )
        inv_rms = jax.lax.rsqrt(sum_sq * inv_dim + eps)
        for sl in heads:
            x = x_ref[:, sl].astype(jnp.float32)
            y = (x * inv_rms * w_ref[0:1, sl].astype(jnp.float32)).astype(jnp.bfloat16)
            swapped = jnp.dot(y, p_ref[...], preferred_element_type=jnp.float32)
            out_f32 = y.astype(jnp.float32) * cos + swapped * sin
            if scale != 1.0:
                out_f32 = out_f32 * jnp.float32(scale)
            o_ref[:, sl] = out_f32.astype(o_ref.dtype)


def _kernel_bhsd(
    q_ref: jax.Ref,
    k_ref: jax.Ref,
    wq_ref: jax.Ref,
    wk_ref: jax.Ref,
    cos_ref: jax.Ref,
    sin_ref: jax.Ref,
    p_ref: jax.Ref,
    q_out_ref: jax.Ref,
    k_out_ref: jax.Ref,
    *,
    eps: float,
    head_dim: int,
    num_heads: int,
    head_block: int,
    q_scale: float = 1.0,
    k_scale: float = 1.0,
) -> None:
    blk = pl.program_id(2) if head_block < num_heads else 0
    cos = cos_ref[0].astype(jnp.float32)
    sin = sin_ref[0].astype(jnp.float32)
    inv_dim = 1.0 / (head_dim * num_heads)
    all_heads = [slice(h * head_dim, (h + 1) * head_dim) for h in range(num_heads)]
    for x_ref, w_ref, o_ref, scale in (
        (q_ref, wq_ref, q_out_ref, q_scale),
        (k_ref, wk_ref, k_out_ref, k_scale),
    ):
        sum_sq = sum(
            jnp.sum(jnp.square(x_ref[0, :, sl].astype(jnp.float32)), -1, keepdims=True)
            for sl in all_heads
        )
        inv_rms = jax.lax.rsqrt(sum_sq * inv_dim + eps)
        for i in range(head_block):
            if head_block == num_heads:
                x = x_ref[0, :, all_heads[i]].astype(jnp.float32)
            else:
                offset = pl.multiple_of((blk * head_block + i) * head_dim, head_dim)
                x = x_ref[0, :, pl.ds(offset, head_dim)].astype(jnp.float32)
            y = (x * inv_rms * w_ref[i, 0:1, :].astype(jnp.float32)).astype(
                jnp.bfloat16
            )
            swapped = jnp.dot(y, p_ref[...], preferred_element_type=jnp.float32)
            out_f32 = y.astype(jnp.float32) * cos + swapped * sin
            if scale != 1.0:
                out_f32 = out_f32 * jnp.float32(scale)
            o_ref[0, i] = out_f32.astype(o_ref.dtype)


@functools.partial(
    jax.jit,
    static_argnames=(
        "eps",
        "head_dim",
        "block_rows",
        "q_scale",
        "k_scale",
        "interpret",
    ),
)
def qk_norm_rope(
    qkv: jax.Array,
    wq: jax.Array,
    wk: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    *,
    eps: float,
    head_dim: int,
    block_rows: int = DEFAULT_BLOCK_ROWS,
    q_scale: float = 1.0,
    k_scale: float = 1.0,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Normalized, rotated ``(q, k)`` in ``(T, C)`` from fused ``(T, 3C)`` QKV."""
    if head_dim % NUM_LANES != 0:
        raise ValueError(
            f"qk_norm_rope requires head_dim to be a multiple of {NUM_LANES}, "
            f"got {head_dim}."
        )
    if block_rows <= 0 or block_rows % NUM_SUBLANES != 0:
        raise ValueError(
            f"block_rows must be a positive multiple of {NUM_SUBLANES}, "
            f"got {block_rows}."
        )
    rows, three_dim = qkv.shape
    dim = three_dim // 3
    out = jax.ShapeDtypeStruct((rows, dim), qkv.dtype)
    row_block = pl.BlockSpec((block_rows, dim), lambda i: (i, 0))
    table_block = pl.BlockSpec((block_rows, head_dim), lambda i: (i, 0))
    weight_block = pl.BlockSpec((NUM_SUBLANES, dim), lambda i: (0, 0))
    vmem_limit = _resolve_vmem_limit_bytes(None, interpret)
    return pl.pallas_call(
        functools.partial(
            _kernel,
            eps=eps,
            head_dim=head_dim,
            num_heads=dim // head_dim,
            q_scale=q_scale,
            k_scale=k_scale,
        ),
        grid=(pl.cdiv(rows, block_rows),),
        in_specs=[
            row_block,  # q columns of qkv
            pl.BlockSpec((block_rows, dim), lambda i: (i, 1)),  # k columns
            weight_block,
            weight_block,
            table_block,
            table_block,
            pl.BlockSpec((head_dim, head_dim), lambda i: (0, 0)),
        ],
        out_specs=[row_block, row_block],
        out_shape=[out, out],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit,
        ),
        interpret=interpret,
    )(
        qkv,
        qkv,
        jnp.broadcast_to(wq[None, :], (NUM_SUBLANES, dim)),
        jnp.broadcast_to(wk[None, :], (NUM_SUBLANES, dim)),
        cos,
        sin,
        jnp.asarray(_pair_swap(head_dim), jnp.bfloat16),
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "eps",
        "head_dim",
        "block_rows",
        "head_block",
        "q_scale",
        "k_scale",
        "vmem_limit_bytes",
        "interpret",
    ),
)
def qk_norm_rope_bhsd(
    qkv: jax.Array,
    wq: jax.Array,
    wk: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    *,
    eps: float,
    head_dim: int,
    block_rows: int = DEFAULT_BLOCK_ROWS,
    head_block: int | None = None,
    q_scale: float = 1.0,
    k_scale: float = 1.0,
    vmem_limit_bytes: int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Normalized, rotated ``(q, k)`` emitted directly in ``(B, H, S, D)``."""
    if head_dim % NUM_LANES != 0:
        raise ValueError(
            f"qk_norm_rope_bhsd requires head_dim to be a multiple of {NUM_LANES}, "
            f"got {head_dim}."
        )
    if block_rows <= 0 or block_rows % NUM_SUBLANES != 0:
        raise ValueError(
            f"block_rows must be a positive multiple of {NUM_SUBLANES}, "
            f"got {block_rows}."
        )
    batch, seq_len, three_dim = qkv.shape
    dim = three_dim // 3
    num_heads = dim // head_dim
    eff_head_block = num_heads if head_block is None else head_block
    if eff_head_block <= 0 or num_heads % eff_head_block != 0:
        raise ValueError(
            f"head_block ({eff_head_block}) must be positive and divide "
            f"num_heads ({num_heads})."
        )
    if cos.ndim == 2:
        cos = cos[None, :, :]
    if sin.ndim == 2:
        sin = sin[None, :, :]
    cos_batch = cos.shape[0]
    sin_batch = sin.shape[0]

    out = jax.ShapeDtypeStruct((batch, num_heads, seq_len, head_dim), qkv.dtype)
    vmem_limit = _resolve_vmem_limit_bytes(vmem_limit_bytes, interpret)
    wq_3d = jnp.broadcast_to(
        wq.reshape(num_heads, 1, head_dim), (num_heads, NUM_SUBLANES, head_dim)
    )
    wk_3d = jnp.broadcast_to(
        wk.reshape(num_heads, 1, head_dim), (num_heads, NUM_SUBLANES, head_dim)
    )
    return pl.pallas_call(
        functools.partial(
            _kernel_bhsd,
            eps=eps,
            head_dim=head_dim,
            num_heads=num_heads,
            head_block=eff_head_block,
            q_scale=q_scale,
            k_scale=k_scale,
        ),
        grid=(batch, pl.cdiv(seq_len, block_rows), num_heads // eff_head_block),
        in_specs=[
            pl.BlockSpec((1, block_rows, dim), lambda b, s, h: (b, s, 0)),
            pl.BlockSpec((1, block_rows, dim), lambda b, s, h: (b, s, 1)),
            pl.BlockSpec(
                (eff_head_block, NUM_SUBLANES, head_dim), lambda b, s, h: (h, 0, 0)
            ),
            pl.BlockSpec(
                (eff_head_block, NUM_SUBLANES, head_dim), lambda b, s, h: (h, 0, 0)
            ),
            pl.BlockSpec(
                (1, block_rows, head_dim),
                lambda b, s, h: (0 if cos_batch == 1 else b, s, 0),
            ),
            pl.BlockSpec(
                (1, block_rows, head_dim),
                lambda b, s, h: (0 if sin_batch == 1 else b, s, 0),
            ),
            pl.BlockSpec((head_dim, head_dim), lambda b, s, h: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec(
                (1, eff_head_block, block_rows, head_dim), lambda b, s, h: (b, h, s, 0)
            ),
            pl.BlockSpec(
                (1, eff_head_block, block_rows, head_dim), lambda b, s, h: (b, h, s, 0)
            ),
        ],
        out_shape=[out, out],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=vmem_limit,
        ),
        interpret=interpret,
    )(
        qkv,
        qkv,
        wq_3d,
        wk_3d,
        cos,
        sin,
        jnp.asarray(_pair_swap(head_dim), jnp.bfloat16),
    )


def _kernel_qkv_bhsd(
    q_ref,
    k_ref,
    v_ref,
    wq_ref,
    wk_ref,
    cos_ref,
    sin_ref,
    p_ref,
    q_out_ref,
    k_out_ref,
    v_out_ref,
    *,
    eps: float,
    head_dim: int,
    num_heads: int,
    head_block: int,
    q_scale: float,
    k_scale: float,
):
    """Fused Q/K RMSNorm + RoPE + V BHSD copy directly into ``(B, H, S, D)``."""
    dim = num_heads * head_dim
    inv_dim = jnp.float32(1.0 / dim)
    cos = cos_ref[0].astype(jnp.float32)
    sin = sin_ref[0].astype(jnp.float32)
    all_heads = tuple(pl.ds(h * head_dim, head_dim) for h in range(num_heads))
    blk = pl.program_id(2)

    for i in range(head_block):
        if head_block == num_heads:
            v_out_ref[0, i] = v_ref[0, :, all_heads[i]]
        else:
            offset = pl.multiple_of((blk * head_block + i) * head_dim, head_dim)
            v_out_ref[0, i] = v_ref[0, :, pl.ds(offset, head_dim)]

    for x_ref, w_ref, o_ref, scale in (
        (q_ref, wq_ref, q_out_ref, q_scale),
        (k_ref, wk_ref, k_out_ref, k_scale),
    ):
        sum_sq = sum(
            jnp.sum(jnp.square(x_ref[0, :, sl].astype(jnp.float32)), -1, keepdims=True)
            for sl in all_heads
        )
        inv_rms = jax.lax.rsqrt(sum_sq * inv_dim + eps)
        for i in range(head_block):
            if head_block == num_heads:
                x = x_ref[0, :, all_heads[i]].astype(jnp.float32)
            else:
                offset = pl.multiple_of((blk * head_block + i) * head_dim, head_dim)
                x = x_ref[0, :, pl.ds(offset, head_dim)].astype(jnp.float32)
            y = (x * inv_rms * w_ref[i, 0:1, :].astype(jnp.float32)).astype(
                jnp.bfloat16
            )
            swapped = jnp.dot(y, p_ref[...], preferred_element_type=jnp.float32)
            out_f32 = y.astype(jnp.float32) * cos + swapped * sin
            if scale != 1.0:
                out_f32 = out_f32 * jnp.float32(scale)
            o_ref[0, i] = out_f32.astype(o_ref.dtype)


def _cap_qkv_block_rows(
    block_rows: int,
    *,
    seq_len: int,
    dim: int,
    itemsize: int,
    vmem_limit_bytes: int | None,
) -> int:
    """Caps ``block_rows`` to stay safely within VMEM and ``seq_len``."""
    eff = block_rows
    if seq_len >= NUM_SUBLANES and eff > seq_len:
        eff = (seq_len // NUM_SUBLANES) * NUM_SUBLANES
    if vmem_limit_bytes is not None and dim > 0 and itemsize > 0:
        # 3 double-buffered inputs + 3 double-buffered outputs = 12 windows.
        budget = int(vmem_limit_bytes * 0.85)
        max_rows = budget // (12 * dim * itemsize)
        max_rows = (max_rows // NUM_SUBLANES) * NUM_SUBLANES
        if max_rows >= NUM_SUBLANES:
            eff = min(eff, max_rows)
    return max(NUM_SUBLANES, eff)


@functools.partial(
    jax.jit,
    static_argnames=(
        "eps",
        "head_dim",
        "block_rows",
        "head_block",
        "q_scale",
        "k_scale",
        "vmem_limit_bytes",
        "interpret",
    ),
)
def qkv_norm_rope_bhsd(
    qkv: jax.Array,
    wq: jax.Array,
    wk: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    *,
    eps: float,
    head_dim: int,
    block_rows: int = DEFAULT_QKV_BLOCK_ROWS,
    head_block: int | None = None,
    q_scale: float = 1.0,
    k_scale: float = 1.0,
    vmem_limit_bytes: int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Normalized, rotated ``(q, k)`` + transposed ``v`` in ``(B, H, S, D)``."""
    if head_dim % NUM_LANES != 0:
        raise ValueError(
            f"qkv_norm_rope_bhsd requires head_dim to be a multiple of {NUM_LANES}, "
            f"got {head_dim}."
        )
    if block_rows <= 0 or block_rows % NUM_SUBLANES != 0:
        raise ValueError(
            f"block_rows must be a positive multiple of {NUM_SUBLANES}, "
            f"got {block_rows}."
        )
    batch, seq_len, three_dim = qkv.shape
    dim = three_dim // 3
    num_heads = dim // head_dim
    eff_head_block = num_heads if head_block is None else head_block
    if eff_head_block <= 0 or num_heads % eff_head_block != 0:
        raise ValueError(
            f"head_block ({eff_head_block}) must be positive and divide "
            f"num_heads ({num_heads})."
        )
    if cos.ndim == 2:
        cos = cos[None, :, :]
    if sin.ndim == 2:
        sin = sin[None, :, :]
    cos_batch = cos.shape[0]
    sin_batch = sin.shape[0]

    vmem_limit = _resolve_vmem_limit_bytes(vmem_limit_bytes, interpret)
    eff_block_rows = _cap_qkv_block_rows(
        block_rows,
        seq_len=seq_len,
        dim=dim,
        itemsize=qkv.dtype.itemsize,
        vmem_limit_bytes=vmem_limit,
    )
    out = jax.ShapeDtypeStruct((batch, num_heads, seq_len, head_dim), qkv.dtype)
    wq_3d = jnp.broadcast_to(
        wq.reshape(num_heads, 1, head_dim), (num_heads, NUM_SUBLANES, head_dim)
    )
    wk_3d = jnp.broadcast_to(
        wk.reshape(num_heads, 1, head_dim), (num_heads, NUM_SUBLANES, head_dim)
    )
    compiler_kwargs: dict[str, object] = {
        "dimension_semantics": ("parallel", "parallel", "arbitrary"),
        "vmem_limit_bytes": vmem_limit,
    }
    if not interpret:
        compiler_kwargs["skip_device_barrier"] = True
        if seq_len % eff_block_rows == 0:
            compiler_kwargs["disable_bounds_checks"] = True

    return pl.pallas_call(
        functools.partial(
            _kernel_qkv_bhsd,
            eps=eps,
            head_dim=head_dim,
            num_heads=num_heads,
            head_block=eff_head_block,
            q_scale=q_scale,
            k_scale=k_scale,
        ),
        grid=(batch, pl.cdiv(seq_len, eff_block_rows), num_heads // eff_head_block),
        in_specs=[
            pl.BlockSpec((1, eff_block_rows, dim), lambda b, s, h: (b, s, 0)),
            pl.BlockSpec((1, eff_block_rows, dim), lambda b, s, h: (b, s, 1)),
            pl.BlockSpec((1, eff_block_rows, dim), lambda b, s, h: (b, s, 2)),
            pl.BlockSpec(
                (eff_head_block, NUM_SUBLANES, head_dim), lambda b, s, h: (h, 0, 0)
            ),
            pl.BlockSpec(
                (eff_head_block, NUM_SUBLANES, head_dim), lambda b, s, h: (h, 0, 0)
            ),
            pl.BlockSpec(
                (1, eff_block_rows, head_dim),
                lambda b, s, h: (0 if cos_batch == 1 else b, s, 0),
            ),
            pl.BlockSpec(
                (1, eff_block_rows, head_dim),
                lambda b, s, h: (0 if sin_batch == 1 else b, s, 0),
            ),
            pl.BlockSpec((head_dim, head_dim), lambda b, s, h: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec(
                (1, eff_head_block, eff_block_rows, head_dim),
                lambda b, s, h: (b, h, s, 0),
            ),
            pl.BlockSpec(
                (1, eff_head_block, eff_block_rows, head_dim),
                lambda b, s, h: (b, h, s, 0),
            ),
            pl.BlockSpec(
                (1, eff_head_block, eff_block_rows, head_dim),
                lambda b, s, h: (b, h, s, 0),
            ),
        ],
        out_shape=[out, out, out],
        compiler_params=pltpu.CompilerParams(**compiler_kwargs),
        interpret=interpret,
    )(
        qkv,
        qkv,
        qkv,
        wq_3d,
        wk_3d,
        cos,
        sin,
        jnp.asarray(_pair_swap(head_dim), jnp.bfloat16),
    )


def _kernel_qkv_bhsd_stats(
    valid_len_ref,
    q_ref,
    k_ref,
    v_ref,
    wq_ref,
    wk_ref,
    cos_ref,
    sin_ref,
    p_ref,
    q_out_ref,
    k_out_ref,
    v_out_ref,
    stats_out_ref,
    ksum_sc,
    vmax_sc,
    qmax_sc,
    kmax_sc,
    *,
    eps: float,
    head_dim: int,
    num_heads: int,
    head_block: int,
    h_tile: int,
    stat_width: int,
    block_rows: int,
    num_seq_blocks: int,
    q_scale: float,
    k_scale: float,
    use_mxu_k_sq: bool = True,
):
    """Fused Q/K RMSNorm + RoPE + V BHSD copy + masked per-head 1-pass stats."""
    dim = num_heads * head_dim
    inv_dim = jnp.float32(1.0 / dim)
    all_heads = tuple(pl.ds(h * head_dim, head_dim) for h in range(num_heads))
    blk = pl.program_id(1)
    s_idx = pl.program_id(2)
    row_start = s_idx * block_rows
    valid_len = valid_len_ref[0]
    need_mask = (row_start + block_rows) > valid_len
    zero_bf16 = jnp.array(0.0, dtype=v_out_ref.dtype)
    zero_mxu_bf16 = jnp.bfloat16(0.0)
    zero_v_row = jnp.zeros((1, head_dim), v_out_ref.dtype)
    zero_f32_row = jnp.zeros((1, head_dim), jnp.float32)
    tail_pad = h_tile - head_block
    ones_m = jnp.where(
        jax.lax.broadcasted_iota(jnp.int32, (head_dim, NUM_SUBLANES), 1) == 0,
        jnp.bfloat16(1.0),
        zero_mxu_bf16,
    )

    def _row_sq_mxu(xf: jax.Array) -> jax.Array:
        # Split FP32 squares into BF16 hi+lo so MXU reduction stays ~1e-7 exact
        # while offloading K sum-of-squares from saturated XLU to idle MXU.
        sq = xf * xf
        hi = sq.astype(jnp.bfloat16)
        lo = (sq - hi.astype(jnp.float32)).astype(jnp.bfloat16)
        return (
            jnp.dot(hi, ones_m, preferred_element_type=jnp.float32)[:, 0:1]
            + jnp.dot(lo, ones_m, preferred_element_type=jnp.float32)[:, 0:1]
        )

    # Phase 1: V BHSD copy + pure-bf16 v_abs_max (cond avoids tail mask on full blocks).
    def _v_pass(mask: bool) -> jax.Array:
        vmask_v = (
            (jax.lax.broadcasted_iota(jnp.int32, (block_rows, head_dim), 0) + row_start)
            < valid_len
            if mask
            else None
        )
        v_max_rows: list[jax.Array] = []
        for i in range(head_block):
            if head_block == num_heads:
                v_tile = v_ref[0, :, all_heads[i]]
            else:
                offset = pl.multiple_of((blk * head_block + i) * head_dim, head_dim)
                v_tile = v_ref[0, :, pl.ds(offset, head_dim)]
            v_out_ref[0, i] = v_tile
            v_abs = jnp.abs(v_tile)
            if mask:
                v_abs = jnp.where(vmask_v, v_abs, zero_bf16)
            v_max_rows.append(jnp.max(v_abs, axis=0, keepdims=True))
        for _ in range(tail_pad):
            v_max_rows.append(zero_v_row)
        return jnp.concatenate(v_max_rows, axis=0).astype(jnp.float32)

    vmax_t = jax.lax.cond(need_mask, lambda: _v_pass(True), lambda: _v_pass(False))

    cos = cos_ref[0].astype(jnp.float32)
    sin = sin_ref[0].astype(jnp.float32)

    # Phase 2 & 3: Q & K RMSNorm + RoPE (kept outside lax.cond to avoid code bloat).
    for x_ref, w_ref, o_ref, scale in (
        (q_ref, wq_ref, q_out_ref, q_scale),
        (k_ref, wk_ref, k_out_ref, k_scale),
    ):
        sum_sq = sum(
            jnp.sum(jnp.square(x_ref[0, :, sl].astype(jnp.float32)), -1, keepdims=True)
            for sl in all_heads
        )
        inv_rms = jax.lax.rsqrt(sum_sq * inv_dim + eps)
        for i in range(head_block):
            if head_block == num_heads:
                x = x_ref[0, :, all_heads[i]].astype(jnp.float32)
            else:
                offset = pl.multiple_of((blk * head_block + i) * head_dim, head_dim)
                x = x_ref[0, :, pl.ds(offset, head_dim)].astype(jnp.float32)
            y = (x * inv_rms * w_ref[i, 0:1, :].astype(jnp.float32)).astype(
                jnp.bfloat16
            )
            swapped = jnp.dot(y, p_ref[...], preferred_element_type=jnp.float32)
            out_f32 = y.astype(jnp.float32) * cos + swapped * sin
            if scale != 1.0:
                out_f32 = out_f32 * jnp.float32(scale)
            o_ref[0, i] = out_f32.astype(o_ref.dtype)

    # Phase 4: Q & K stats from VMEM outputs under tail cond; Q uses XLU, K uses MXU.
    def _qk_stats(mask: bool) -> tuple[jax.Array, jax.Array, jax.Array]:
        vmask_k = (
            (jax.lax.broadcasted_iota(jnp.int32, (block_rows, head_dim), 0) + row_start)
            < valid_len
            if mask
            else None
        )
        vmask_1d = (
            (jax.lax.broadcasted_iota(jnp.int32, (block_rows, 1), 0) + row_start)
            < valid_len
            if mask
            else None
        )
        q_max_cols: list[jax.Array] = []
        for i in range(head_block):
            qf = q_out_ref[0, i].astype(jnp.float32)
            q_sq = jnp.sum(qf * qf, -1, keepdims=True)
            if mask:
                q_sq = jnp.where(vmask_1d, q_sq, 0.0)
            q_max_cols.append(jnp.max(q_sq, axis=0, keepdims=True))
        qmax_r = jnp.pad(
            jnp.concatenate(q_max_cols, axis=1),
            ((0, 0), (0, stat_width - head_block)),
        )

        k_sum_rows: list[jax.Array] = []
        k_max_cols: list[jax.Array] = []
        for i in range(head_block):
            kb = k_out_ref[0, i]
            if mask:
                kb = jnp.where(vmask_k, kb, zero_bf16)
            kf = kb.astype(jnp.float32)
            k_sum_rows.append(jnp.sum(kf, axis=0, keepdims=True))
            k_sq = (
                _row_sq_mxu(kf) if use_mxu_k_sq else jnp.sum(kf * kf, -1, keepdims=True)
            )
            k_max_cols.append(jnp.max(k_sq, axis=0, keepdims=True))
        for _ in range(tail_pad):
            k_sum_rows.append(zero_f32_row)
        kmax_r = jnp.pad(
            jnp.concatenate(k_max_cols, axis=1),
            ((0, 0), (0, stat_width - head_block)),
        )
        return qmax_r, jnp.concatenate(k_sum_rows, axis=0), kmax_r

    qmax_f, ksum_f, kmax_f = jax.lax.cond(
        need_mask, lambda: _qk_stats(True), lambda: _qk_stats(False)
    )

    @pl.when(s_idx == 0)
    def _init_stats():
        ksum_sc[...] = ksum_f
        vmax_sc[...] = vmax_t
        qmax_sc[...] = qmax_f
        kmax_sc[...] = kmax_f

    @pl.when(s_idx > 0)
    def _accum_stats():
        ksum_sc[...] = ksum_sc[...] + ksum_f
        vmax_sc[...] = jnp.maximum(vmax_sc[...], vmax_t)
        qmax_sc[...] = jnp.maximum(qmax_sc[...], qmax_f)
        kmax_sc[...] = jnp.maximum(kmax_sc[...], kmax_f)

    @pl.when(s_idx == num_seq_blocks - 1)
    def _emit_stats():
        vm = jnp.max(vmax_sc[...], axis=1, keepdims=True)
        qm = qmax_sc[:, :h_tile].T
        km = kmax_sc[:, :h_tile].T
        pz = jnp.zeros((h_tile, head_dim - 3), dtype=jnp.float32)
        stats_out_ref[0, 0] = jnp.concatenate([ksum_sc[...], qm, km, vm, pz], axis=1)


@functools.partial(
    jax.jit,
    static_argnames=(
        "eps",
        "head_dim",
        "block_rows",
        "head_block",
        "q_scale",
        "k_scale",
        "vmem_limit_bytes",
        "interpret",
    ),
)
def qkv_norm_rope_bhsd_with_stats(
    qkv: jax.Array,
    wq: jax.Array,
    wk: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    valid_local_len: jax.Array,
    *,
    eps: float,
    head_dim: int,
    block_rows: int = DEFAULT_QKV_STATS_BLOCK_ROWS,
    head_block: int | None = None,
    q_scale: float = 1.0,
    k_scale: float = 1.0,
    vmem_limit_bytes: int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``qkv_norm_rope_bhsd`` plus packed ``f32[B, H, 2*D]`` 1-pass ring stats.

    ``valid_local_len`` is an ``int32[1]`` (or scalar) runtime tensor giving the
    number of valid local tokens ``in [0, S_local]`` on this rank, loaded via
    SMEM so every SPMD rank compiles identical HLO with zero ``partition_id``.

    Returned ``stats`` has shape ``(B, H, 2 * head_dim)`` in ``float32``:
    - ``stats[..., :head_dim]``: masked ``k_sum_local[B, H, head_dim]``
    - ``stats[..., head_dim]``: masked ``q_sq_max_local[B, H]``
    - ``stats[..., head_dim + 1]``: masked ``k_sq_max_local[B, H]``
    - ``stats[..., head_dim + 2]``: masked ``v_abs_max_local[B, H]``
    - ``stats[..., head_dim + 3 :]``: ``0.0`` (lane-aligned padding to ``2 * D``)
    """
    if head_dim % NUM_LANES != 0:
        raise ValueError(
            f"qkv_norm_rope_bhsd_with_stats requires head_dim to be a multiple "
            f"of {NUM_LANES}, got {head_dim}."
        )
    if block_rows <= 0 or block_rows % NUM_SUBLANES != 0:
        raise ValueError(
            f"block_rows must be a positive multiple of {NUM_SUBLANES}, "
            f"got {block_rows}."
        )
    batch, seq_len, three_dim = qkv.shape
    dim = three_dim // 3
    num_heads = dim // head_dim
    eff_head_block = num_heads if head_block is None else head_block
    if eff_head_block <= 0 or num_heads % eff_head_block != 0:
        raise ValueError(
            f"head_block ({eff_head_block}) must be positive and divide "
            f"num_heads ({num_heads})."
        )
    if cos.ndim == 2:
        cos = cos[None, :, :]
    if sin.ndim == 2:
        sin = sin[None, :, :]
    cos_batch = cos.shape[0]
    sin_batch = sin.shape[0]
    valid_len_1d = valid_local_len.reshape(1).astype(jnp.int32)

    vmem_limit = _resolve_vmem_limit_bytes(vmem_limit_bytes, interpret)
    eff_block_rows = _cap_qkv_block_rows(
        block_rows,
        seq_len=seq_len,
        dim=dim,
        itemsize=qkv.dtype.itemsize,
        vmem_limit_bytes=vmem_limit,
    )
    num_seq_blocks = pl.cdiv(seq_len, eff_block_rows)
    num_head_tiles = num_heads // eff_head_block
    h_tile = pl.cdiv(eff_head_block, NUM_SUBLANES) * NUM_SUBLANES
    stat_width = max(head_dim, h_tile)

    out = jax.ShapeDtypeStruct((batch, num_heads, seq_len, head_dim), qkv.dtype)
    stats_tile = jax.ShapeDtypeStruct(
        (batch, num_head_tiles, h_tile, 2 * head_dim), jnp.float32
    )
    wq_3d = jnp.broadcast_to(
        wq.reshape(num_heads, 1, head_dim), (num_heads, NUM_SUBLANES, head_dim)
    )
    wk_3d = jnp.broadcast_to(
        wk.reshape(num_heads, 1, head_dim), (num_heads, NUM_SUBLANES, head_dim)
    )
    compiler_kwargs: dict[str, object] = {
        "dimension_semantics": ("parallel", "parallel", "arbitrary"),
        "vmem_limit_bytes": vmem_limit,
    }
    if not interpret:
        compiler_kwargs["skip_device_barrier"] = True
        if seq_len % eff_block_rows == 0:
            compiler_kwargs["disable_bounds_checks"] = True

    stats_spec = pl.BlockSpec(
        (1, 1, h_tile, 2 * head_dim), lambda b, h, s: (b, h, 0, 0)
    )
    q_out, k_out, v_out, stats_raw = pl.pallas_call(
        functools.partial(
            _kernel_qkv_bhsd_stats,
            eps=eps,
            head_dim=head_dim,
            num_heads=num_heads,
            head_block=eff_head_block,
            h_tile=h_tile,
            stat_width=stat_width,
            block_rows=eff_block_rows,
            num_seq_blocks=num_seq_blocks,
            q_scale=q_scale,
            k_scale=k_scale,
            use_mxu_k_sq=not interpret,
        ),
        grid=(batch, num_head_tiles, num_seq_blocks),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec((1, eff_block_rows, dim), lambda b, h, s: (b, s, 0)),
            pl.BlockSpec((1, eff_block_rows, dim), lambda b, h, s: (b, s, 1)),
            pl.BlockSpec((1, eff_block_rows, dim), lambda b, h, s: (b, s, 2)),
            pl.BlockSpec(
                (eff_head_block, NUM_SUBLANES, head_dim), lambda b, h, s: (h, 0, 0)
            ),
            pl.BlockSpec(
                (eff_head_block, NUM_SUBLANES, head_dim), lambda b, h, s: (h, 0, 0)
            ),
            pl.BlockSpec(
                (1, eff_block_rows, head_dim),
                lambda b, h, s: (0 if cos_batch == 1 else b, s, 0),
            ),
            pl.BlockSpec(
                (1, eff_block_rows, head_dim),
                lambda b, h, s: (0 if sin_batch == 1 else b, s, 0),
            ),
            pl.BlockSpec((head_dim, head_dim), lambda b, h, s: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec(
                (1, eff_head_block, eff_block_rows, head_dim),
                lambda b, h, s: (b, h, s, 0),
            ),
            pl.BlockSpec(
                (1, eff_head_block, eff_block_rows, head_dim),
                lambda b, h, s: (b, h, s, 0),
            ),
            pl.BlockSpec(
                (1, eff_head_block, eff_block_rows, head_dim),
                lambda b, h, s: (b, h, s, 0),
            ),
            stats_spec,
        ],
        out_shape=[out, out, out, stats_tile],
        scratch_shapes=[
            pltpu.VMEM((h_tile, head_dim), jnp.float32),
            pltpu.VMEM((h_tile, head_dim), jnp.float32),
            pltpu.VMEM((1, stat_width), jnp.float32),
            pltpu.VMEM((1, stat_width), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(**compiler_kwargs),
        interpret=interpret,
    )(
        valid_len_1d,
        qkv,
        qkv,
        qkv,
        wq_3d,
        wk_3d,
        cos,
        sin,
        jnp.asarray(_pair_swap(head_dim), jnp.bfloat16),
    )

    stats = stats_raw[:, :, :eff_head_block, :].reshape(batch, num_heads, 2 * head_dim)
    return q_out, k_out, v_out, stats
