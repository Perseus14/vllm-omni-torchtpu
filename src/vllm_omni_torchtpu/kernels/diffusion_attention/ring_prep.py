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
"""Fused q/k RMSNorm + RoPE + Ring-Attention layout prep for Wan self-attention.

Replaces the separate ``qk_norm_rope`` kernel and intermediate HBM layout,
copy, pad, scale, and row-norm ops between ``WanSelfAttention`` and
``ring_attention_forward`` with a single tiled Pallas kernel
``qk_norm_rope_ring_prep`` inside the same ``jax.shard_map`` as
``Blocks.apply``.

``qk_norm_rope_ring_prep`` reads ``qkv`` ``(B, S, 3 * H * D)`` once and writes
head-major padded ``q, k, v`` ``(B, H, S_out, D)`` (with ``q`` pre-scaled by
``score_scale``) plus per-head local max row norms ``qn_max, kn_max`` and
``max(|V|)`` ``v_max`` ``(H,)`` for ``ring_fixed_m_operands``.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_omni_torchtpu.kernels.diffusion_attention.qk_norm_rope import _pair_swap
from vllm_omni_torchtpu.kernels.diffusion_attention.ring_kernel import (
    DEFAULT_MAX_V_BOUND,
    FIXED_M_RECENTER,
    LOG2_E,
    Blocks,
    _launch_ring_blocks,
    get_fixed_m_constants,
    ring_fixed_m_operands,
)

_DEFAULT_BLOCK_ROWS = 256
_MIN_BLOCK_ROWS = 128
_VMEM_LIMIT_BYTES = 64 * 2**20


def _resolve_block_rows(s_pad_q: int, s_pad_kv: int, block_rows: int | None) -> int:
    if block_rows is not None:
        return int(block_rows)
    if (
        s_pad_q % _DEFAULT_BLOCK_ROWS == 0
        and s_pad_kv % _DEFAULT_BLOCK_ROWS == 0
        and max(s_pad_q, s_pad_kv) >= _DEFAULT_BLOCK_ROWS
    ):
        return _DEFAULT_BLOCK_ROWS
    return _MIN_BLOCK_ROWS


def _ring_prep_kernel(
    q_ref: Any,
    k_ref: Any,
    v_ref: Any,
    wq_ref: Any,
    wk_ref: Any,
    cos_ref: Any,
    sin_ref: Any,
    p_ref: Any,
    q_out_ref: Any,
    k_out_ref: Any,
    v_out_ref: Any,
    qn_max_ref: Any,
    kn_max_ref: Any,
    v_max_ref: Any,
    *,
    eps_q: float,
    eps_k: float,
    head_dim: int,
    num_heads: int,
    head_pad: int,
    seq_len: int,
    block_rows: int,
    q_scale: float,
    has_pad_blocks: bool,
) -> None:
    i = pl.program_id(1)
    num_real_blocks = (seq_len + block_rows - 1) // block_rows
    need_row_mask = (seq_len % block_rows) != 0

    def _compute_real() -> None:
        cos = cos_ref[...].astype(jnp.float32)
        sin = sin_ref[...].astype(jnp.float32)
        p_mat = p_ref[...]
        inv_dim = 1.0 / float(head_dim * num_heads)
        heads = [slice(h * head_dim, (h + 1) * head_dim) for h in range(num_heads)]

        if need_row_mask:
            row_ids = i * block_rows + jax.lax.broadcasted_iota(
                jnp.int32, (block_rows, 1), 0
            )
            valid_col = row_ids < seq_len
        else:
            valid_col = None

        lane_norm = jax.lax.broadcasted_iota(jnp.int32, (8, head_pad), 1)

        def _pack_head_scalars(values: list[Any]) -> Any:
            acc = jnp.zeros((8, head_pad), dtype=jnp.float32)
            for h_idx, val in enumerate(values):
                acc = jnp.where(
                    lane_norm == h_idx, jnp.broadcast_to(val, (8, head_pad)), acc
                )
            return acc

        def _emit_norm_rope_branch(
            x_ref: Any,
            w_ref: Any,
            out_ref: Any,
            norm_max_ref: Any,
            *,
            eps: float,
            scale_val: float,
        ) -> None:
            sum_sq = sum(
                jnp.sum(jnp.square(x_ref[:, sl].astype(jnp.float32)), -1, keepdims=True)
                for sl in heads
            )
            inv_rms = jax.lax.rsqrt(sum_sq * inv_dim + eps)
            scale_bf16 = jnp.asarray(scale_val, dtype=out_ref.dtype)
            zero_tile = jnp.zeros((block_rows, head_dim), dtype=out_ref.dtype)
            head_maxes = []
            for h_idx, sl in enumerate(heads):
                x_h = x_ref[:, sl].astype(jnp.float32)
                y_h = (x_h * inv_rms * w_ref[:, sl].astype(jnp.float32)).astype(
                    jnp.bfloat16
                )
                swapped = jnp.dot(y_h, p_mat, preferred_element_type=jnp.float32)
                # Round rotated tensor to output bf16 before row-norm and scaling
                # so output and row norms match stock qk_norm_rope + ring_kernel.
                rot = (y_h.astype(jnp.float32) * cos + swapped * sin).astype(
                    out_ref.dtype
                )
                row_sq = jnp.sum(jnp.square(rot.astype(jnp.float32)), -1, keepdims=True)
                if valid_col is not None:
                    row_sq = jnp.where(valid_col, row_sq, 0.0)
                head_maxes.append(jnp.max(row_sq))
                out_tile = (rot * scale_bf16) if scale_val != 1.0 else rot
                if valid_col is not None:
                    out_tile = jnp.where(valid_col, out_tile, zero_tile)
                out_ref[h_idx, :, :] = out_tile
            norm_max_ref[...] = _pack_head_scalars(head_maxes)

        _emit_norm_rope_branch(
            q_ref, wq_ref, q_out_ref, qn_max_ref, eps=eps_q, scale_val=q_scale
        )
        _emit_norm_rope_branch(
            k_ref, wk_ref, k_out_ref, kn_max_ref, eps=eps_k, scale_val=1.0
        )

        # V branch: direct head-major scatter (with tail zero-mask if needed)
        # plus per-head max(|V|) for dynamic-C fixed-m overflow gating.
        v_head_maxes = []
        for h_idx, sl in enumerate(heads):
            if valid_col is not None:
                v_f32 = jnp.where(valid_col, v_ref[:, sl].astype(jnp.float32), 0.0)
                v_out_ref[h_idx, :, :] = v_f32.astype(v_out_ref.dtype)
                v_head_maxes.append(jnp.max(jnp.abs(v_f32)))
            else:
                v_tile = v_ref[:, sl]
                v_out_ref[h_idx, :, :] = v_tile.astype(v_out_ref.dtype)
                v_head_maxes.append(jnp.max(jnp.abs(v_tile.astype(jnp.float32))))
        v_max_ref[...] = _pack_head_scalars(v_head_maxes)

    if not has_pad_blocks:
        _compute_real()
        return

    @pl.when(i < num_real_blocks)
    def _real_block() -> None:
        _compute_real()

    @pl.when(i >= num_real_blocks)
    def _pad_block() -> None:
        z_head = jnp.zeros((block_rows, head_dim), dtype=q_out_ref.dtype)
        for h_idx in range(num_heads):
            q_out_ref[h_idx, :, :] = z_head
            k_out_ref[h_idx, :, :] = z_head
            v_out_ref[h_idx, :, :] = z_head
        z_norm = jnp.zeros((8, head_pad), dtype=jnp.float32)
        qn_max_ref[...] = z_norm
        kn_max_ref[...] = z_norm
        v_max_ref[...] = z_norm


def qk_norm_rope_ring_prep(
    qkv: jax.Array,
    wq: jax.Array,
    wk: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    *,
    eps_q: float,
    eps_k: float,
    head_dim: int,
    s_pad_q: int,
    s_pad_kv: int,
    score_scale: float,
    block_rows: int | None = None,
    interpret: Any = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fused q/k RMSNorm + RoPE + head-major ring prep in one Pallas kernel.

    Args:
        qkv: ``(B, S, 3 * C)`` bf16 with ``[q | k | v]`` column blocks.
        wq, wk: ``(C,)`` RMSNorm weights.
        cos, sin: ``(B_cos, S, head_dim)`` per-row RoPE tables with repeated
            ``(even, odd)`` pairs (``B_cos`` is ``1`` or ``B``).
        eps_q, eps_k: RMSNorm epsilons for ``q`` and ``k``.
        head_dim: Channels per head (must be a multiple of 128).
        s_pad_q, s_pad_kv: Padded sequence lengths required by ``Blocks``.
        score_scale: Attention ``softmax_scale * LOG2_E``.
        block_rows: Optional row tile size (defaults to 256 when aligned, else 128).
        interpret: Pallas interpret mode argument (``False`` on TPU).

    Returns:
        ``(q_out, k_out, v_out, qn_max, kn_max, v_max)`` where
        ``q_out, k_out, v_out`` have shape ``(B, H, S_out, head_dim)`` and
        ``qn_max, kn_max, v_max`` have shape ``(H,)`` float32 (``qn_max``
        already scaled by ``score_scale``, ``v_max`` holding per-head
        ``max(|V|)`` over unpadded tokens).
    """
    if qkv.ndim != 3:
        raise ValueError(f"Expected 3D qkv (B, S, 3C), got {qkv.shape}")
    if cos.ndim != 3 or sin.ndim != 3:
        raise ValueError(
            f"Expected 3D cos/sin (B_cos, S, D), got {cos.shape} / {sin.shape}"
        )
    batch, seq_len, three_dim = qkv.shape
    dim = three_dim // 3
    if three_dim != 3 * dim or dim % head_dim != 0:
        raise ValueError(
            f"qkv last dim ({three_dim}) must equal 3 * H * head_dim ({head_dim})"
        )
    num_heads = dim // head_dim
    if head_dim % 128 != 0:
        raise ValueError(f"head_dim ({head_dim}) must be a multiple of 128")
    if cos.shape[1] != seq_len or sin.shape[1] != seq_len:
        raise ValueError(
            f"cos/sin seq_len ({cos.shape[1]}, {sin.shape[1]}) != {seq_len}"
        )
    if cos.shape[0] not in (1, batch) or sin.shape[0] not in (1, batch):
        raise ValueError(
            f"cos/sin batch ({cos.shape[0]}, {sin.shape[0]}) must be 1 or {batch}"
        )

    eff_block_rows = _resolve_block_rows(s_pad_q, s_pad_kv, block_rows)
    if eff_block_rows % 128 != 0:
        raise ValueError(f"block_rows ({eff_block_rows}) must be a multiple of 128")

    num_real_blocks = pl.cdiv(seq_len, eff_block_rows)
    num_out_blocks = pl.cdiv(max(s_pad_q, s_pad_kv), eff_block_rows)
    s_out = num_out_blocks * eff_block_rows
    has_pad_blocks = num_out_blocks > num_real_blocks
    head_pad = ((num_heads + 127) // 128) * 128
    cos_batch = cos.shape[0]
    sin_batch = sin.shape[0]

    def _in_map(col_idx: int) -> Any:
        if has_pad_blocks:
            return lambda b, i: (b, jnp.minimum(i, num_real_blocks - 1), col_idx)
        return lambda b, i: (b, i, col_idx)

    def _table_map(t_batch: int) -> Any:
        if has_pad_blocks:
            if t_batch == 1:
                return lambda b, i: (0, jnp.minimum(i, num_real_blocks - 1), 0)
            return lambda b, i: (b, jnp.minimum(i, num_real_blocks - 1), 0)
        if t_batch == 1:
            return lambda b, i: (0, i, 0)
        return lambda b, i: (b, i, 0)

    def _qkv_spec(col: int) -> Any:
        return pl.BlockSpec((None, eff_block_rows, dim), _in_map(col))

    weight_spec = pl.BlockSpec((1, dim), lambda b, i: (0, 0))
    cos_spec = pl.BlockSpec((None, eff_block_rows, head_dim), _table_map(cos_batch))
    sin_spec = pl.BlockSpec((None, eff_block_rows, head_dim), _table_map(sin_batch))
    p_spec = pl.BlockSpec((head_dim, head_dim), lambda b, i: (0, 0))

    qkv_out_spec = pl.BlockSpec(
        (None, num_heads, eff_block_rows, head_dim), lambda b, i: (b, 0, i, 0)
    )
    norm_out_spec = pl.BlockSpec((None, None, 8, head_pad), lambda b, i: (b, i, 0, 0))

    out_tensor_shape = jax.ShapeDtypeStruct(
        (batch, num_heads, s_out, head_dim), qkv.dtype
    )
    norm_block_shape = jax.ShapeDtypeStruct(
        (batch, num_out_blocks, 8, head_pad), jnp.float32
    )

    q_out, k_out, v_out, qn_sq_blocks, kn_sq_blocks, v_max_blocks = pl.pallas_call(
        functools.partial(
            _ring_prep_kernel,
            eps_q=float(eps_q),
            eps_k=float(eps_k),
            head_dim=head_dim,
            num_heads=num_heads,
            head_pad=head_pad,
            seq_len=seq_len,
            block_rows=eff_block_rows,
            q_scale=float(score_scale),
            has_pad_blocks=has_pad_blocks,
        ),
        grid=(batch, num_out_blocks),
        in_specs=[
            _qkv_spec(0),
            _qkv_spec(1),
            _qkv_spec(2),
            weight_spec,
            weight_spec,
            cos_spec,
            sin_spec,
            p_spec,
        ],
        out_specs=[
            qkv_out_spec,
            qkv_out_spec,
            qkv_out_spec,
            norm_out_spec,
            norm_out_spec,
            norm_out_spec,
        ],
        out_shape=[
            out_tensor_shape,
            out_tensor_shape,
            out_tensor_shape,
            norm_block_shape,
            norm_block_shape,
            norm_block_shape,
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
        interpret=interpret,
        name="wan_qk_norm_rope_ring_prep",
    )(
        qkv,
        qkv,
        qkv,
        wq.reshape(1, dim),
        wk.reshape(1, dim),
        cos,
        sin,
        jnp.asarray(_pair_swap(head_dim), jnp.bfloat16),
    )

    eff_score_scale = jnp.asarray(score_scale, qkv.dtype).astype(jnp.float32)
    qn_max = (
        jnp.sqrt(jnp.max(qn_sq_blocks[:, :, 0, :num_heads], axis=(0, 1)))
        * eff_score_scale
    )
    kn_max = jnp.sqrt(jnp.max(kn_sq_blocks[:, :, 0, :num_heads], axis=(0, 1)))
    v_max = jnp.max(v_max_blocks[:, :, 0, :num_heads], axis=(0, 1))
    return q_out, k_out, v_out, qn_max, kn_max, v_max


def ring_prep_attention_sharded(
    qkv: jax.Array,
    wq: jax.Array,
    wk: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    *,
    ring_axis: str,
    axis_names: tuple[str, ...],
    scale: float,
    eps_q: float,
    eps_k: float,
    head_dim: int = 128,
    use_fixed_m: bool = True,
    uniform_fixed_m: bool = False,
    use_dynamic_c: bool = False,
    pinned: Mapping[str, Any] | None = None,
    block_rows: int | None = None,
    interpret: Any = False,
) -> jax.Array:
    """Runs fused ``qk_norm_rope_ring_prep`` + ring attention inside ``shard_map``."""
    if uniform_fixed_m and not use_fixed_m:
        raise ValueError("uniform_fixed_m requires use_fixed_m")
    lead = len(axis_names)
    lead_axes = tuple(range(lead))
    qkv_s = jnp.squeeze(qkv, axis=lead_axes)
    cos_s = jnp.squeeze(cos, axis=lead_axes)
    sin_s = jnp.squeeze(sin, axis=lead_axes)

    ring_size = jax.lax.axis_size(ring_axis)
    shard_len = qkv_s.shape[1]
    full_score_scale = float(scale) * LOG2_E

    blocks = Blocks.for_shard(
        shard_len,
        ring_size,
        pinned,
        head_dim=head_dim,
        use_fixed_m=use_fixed_m,
    )
    s_pad_q = blocks.block_q * ((shard_len + blocks.block_q - 1) // blocks.block_q)
    s_pad_kv = blocks.block_kv * ((shard_len + blocks.block_kv - 1) // blocks.block_kv)

    cos_2 = jnp.repeat(cos_s, 2, axis=-1)
    sin_2 = jnp.repeat(sin_s, 2, axis=-1)
    q_b, k_b, v_b, qn_max, kn_max, v_max = qk_norm_rope_ring_prep(
        qkv_s,
        wq,
        wk,
        cos_2,
        sin_2,
        eps_q=eps_q,
        eps_k=eps_k,
        head_dim=head_dim,
        s_pad_q=s_pad_q,
        s_pad_kv=s_pad_kv,
        score_scale=full_score_scale,
        block_rows=block_rows,
        interpret=interpret,
    )

    recenter = FIXED_M_RECENTER
    dyn_safe_bound: float | None = None
    if use_dynamic_c:
        recenter, dyn_safe_bound = get_fixed_m_constants(shard_len * ring_size)

    mk = None
    if use_fixed_m:
        if use_dynamic_c:
            qn_max_g, kn_max_g, v_max_g = jax.lax.pmax(
                (qn_max, kn_max, v_max), ring_axis
            )
            mk = ring_fixed_m_operands(
                qn_max_g,
                kn_max_g,
                safe_bound=dyn_safe_bound,
                recenter=recenter,
                v_ok=v_max_g <= DEFAULT_MAX_V_BOUND,
            )
        else:
            qn_max_g, kn_max_g = jax.lax.pmax((qn_max, kn_max), ring_axis)
            mk = ring_fixed_m_operands(qn_max_g, kn_max_g)

    q_in = q_b[:, :, :s_pad_q, :] if q_b.shape[2] != s_pad_q else q_b
    k_in = k_b[:, :, :s_pad_kv, :] if k_b.shape[2] != s_pad_kv else k_b
    v_in = v_b[:, :, :s_pad_kv, :] if v_b.shape[2] != s_pad_kv else v_b
    return _launch_ring_blocks(
        blocks,
        q_in,
        k_in,
        v_in,
        shard_len=shard_len,
        ring_axis=ring_axis,
        ring_size=ring_size,
        axis_names=axis_names,
        use_fixed_m=use_fixed_m,
        uniform_fixed_m=uniform_fixed_m,
        mk=mk,
        fixed_m_recenter=recenter,
        lead_axes=lead_axes,
        interpret=interpret,
    )
