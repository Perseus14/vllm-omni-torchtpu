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
``score_scale``) plus per-head local max row norms ``qn_max, kn_max`` ``(H,)``
for ``ring_fixed_m_operands``.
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
    auto_block_q_sub,
    fixed_m_dtype_is_safe,
    get_fixed_m_constants,
    ring_fixed_m_operands,
    ring_fixed_m_operands_per_q_block,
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
    per_q_block: bool = False,
    track_v_max: bool = False,
) -> None:
    i = pl.program_id(1)
    num_real_blocks = (seq_len + block_rows - 1) // block_rows
    need_row_mask = (seq_len % block_rows) != 0
    sub_chunks = block_rows // _MIN_BLOCK_ROWS
    track_v = per_q_block or track_v_max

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
        sublane_norm = (
            jax.lax.broadcasted_iota(jnp.int32, (8, head_pad), 0) if track_v else None
        )

        def _emit_norm_rope_branch(
            x_ref: Any,
            w_ref: Any,
            out_ref: Any,
            norm_max_ref: Any,
            *,
            eps: float,
            scale_val: float,
            split_128: bool = False,
            write_norm: bool = True,
        ) -> Any:
            sum_sq = sum(
                jnp.sum(jnp.square(x_ref[:, sl].astype(jnp.float32)), -1, keepdims=True)
                for sl in heads
            )
            inv_rms = jax.lax.rsqrt(sum_sq * inv_dim + eps)
            scale_bf16 = jnp.asarray(scale_val, dtype=out_ref.dtype)
            zero_tile = jnp.zeros((block_rows, head_dim), dtype=out_ref.dtype)
            if split_128 and sub_chunks > 1:
                head_chunk_maxes: list[list[Any]] = [[] for _ in range(sub_chunks)]
            else:
                head_maxes: list[Any] = []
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
                out_tile = (rot * scale_bf16) if scale_val != 1.0 else rot
                if valid_col is not None:
                    out_tile = jnp.where(valid_col, out_tile, zero_tile)
                out_ref[h_idx, :, :] = out_tile
                if split_128:
                    # Measure squared row norms on the exact scaled/masked output
                    # tile fed to ring attention so Cauchy-Schwarz bounds match
                    # without bf16 scale-rounding drift.
                    row_sq = jnp.sum(
                        jnp.square(out_tile.astype(jnp.float32)), -1, keepdims=True
                    )
                    if sub_chunks > 1:
                        for sc in range(sub_chunks):
                            sl_sc = slice(
                                sc * _MIN_BLOCK_ROWS, (sc + 1) * _MIN_BLOCK_ROWS
                            )
                            head_chunk_maxes[sc].append(jnp.max(row_sq[sl_sc]))
                    else:
                        head_maxes.append(jnp.max(row_sq))
                else:
                    row_sq = jnp.sum(
                        jnp.square(rot.astype(jnp.float32)), -1, keepdims=True
                    )
                    if valid_col is not None:
                        row_sq = jnp.where(valid_col, row_sq, 0.0)
                    head_maxes.append(jnp.max(row_sq))
            if split_128 and sub_chunks > 1:
                assert sublane_norm is not None
                norm_acc = jnp.zeros((8, head_pad), dtype=jnp.float32)
                for sc in range(sub_chunks):
                    sc_acc = jnp.zeros((8, head_pad), dtype=jnp.float32)
                    for h_idx, hm in enumerate(head_chunk_maxes[sc]):
                        sc_acc = jnp.where(
                            lane_norm == h_idx,
                            jnp.broadcast_to(hm, (8, head_pad)),
                            sc_acc,
                        )
                    norm_acc = jnp.where(sublane_norm == sc, sc_acc, norm_acc)
            else:
                norm_acc = jnp.zeros((8, head_pad), dtype=jnp.float32)
                for h_idx, hm in enumerate(head_maxes):
                    norm_acc = jnp.where(
                        lane_norm == h_idx,
                        jnp.broadcast_to(hm, (8, head_pad)),
                        norm_acc,
                    )
            if write_norm:
                norm_max_ref[...] = norm_acc
            return norm_acc

        _emit_norm_rope_branch(
            q_ref,
            wq_ref,
            q_out_ref,
            qn_max_ref,
            eps=eps_q,
            scale_val=q_scale,
            split_128=per_q_block,
        )
        kn_norm_acc = _emit_norm_rope_branch(
            k_ref,
            wk_ref,
            k_out_ref,
            kn_max_ref,
            eps=eps_k,
            scale_val=1.0,
            write_norm=not track_v,
        )

        # V branch: direct head-major scatter (with tail zero-mask if needed).
        # Under per_q_block or track_v_max, also track max(V^2) in VMEM with
        # zero extra HBM reads and pack it into sublane 1 of kn_max_ref.
        v_sq_max = jnp.asarray(0.0, dtype=jnp.float32)
        for h_idx, sl in enumerate(heads):
            if valid_col is not None:
                v_f32 = jnp.where(valid_col, v_ref[:, sl].astype(jnp.float32), 0.0)
                v_out_ref[h_idx, :, :] = v_f32.astype(v_out_ref.dtype)
            elif track_v:
                v_f32 = v_ref[:, sl].astype(jnp.float32)
                v_out_ref[h_idx, :, :] = v_f32.astype(v_out_ref.dtype)
            else:
                v_out_ref[h_idx, :, :] = v_ref[:, sl].astype(v_out_ref.dtype)
            if track_v:
                v_sq_max = jnp.maximum(v_sq_max, jnp.max(jnp.square(v_f32)))

        if track_v:
            assert sublane_norm is not None
            kn_max_ref[...] = jnp.where(
                sublane_norm == 1,
                jnp.broadcast_to(v_sq_max, (8, head_pad)),
                kn_norm_acc,
            )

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
    per_q_block: bool = False,
    q_block_size: int | None = None,
    track_v_max: bool = False,
    interpret: Any = False,
) -> tuple[jax.Array, ...]:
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
        per_q_block: When ``True``, emit squared per-``(head, Q-block)`` Q norms,
            per-head K norms, and scalar ``max(V^2)`` with zero extra HBM reads.
        q_block_size: Q-block size (multiple of 128 dividing ``s_pad_q``),
            required when ``per_q_block=True``.
        interpret: Pallas interpret mode argument (``False`` on TPU).

    Returns:
        When ``per_q_block=False``: ``(q_out, k_out, v_out, qn_max, kn_max)``
        where ``q_out, k_out, v_out`` have shape ``(B, H, S_out, head_dim)`` and
        ``qn_max, kn_max`` have shape ``(H,)`` float32.
        When ``per_q_block=True``:
        ``(q_out, k_out, v_out, qn_max_sq, kn_max_sq, v_max_sq)`` where
        ``qn_max_sq`` has shape ``(H, s_pad_q // q_block_size)``,
        ``kn_max_sq`` has shape ``(H,)``, and ``v_max_sq`` is scalar float32.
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
    if per_q_block:
        if q_block_size is None or q_block_size <= 0 or q_block_size % 128 != 0:
            raise ValueError(
                "per_q_block=True requires q_block_size to be a positive multiple "
                f"of 128, got {q_block_size}"
            )
        if s_pad_q % q_block_size != 0:
            raise ValueError(
                f"s_pad_q ({s_pad_q}) must be divisible by q_block_size "
                f"({q_block_size})"
            )
        if eff_block_rows // _MIN_BLOCK_ROWS > 8:
            raise ValueError(
                f"per_q_block=True requires block_rows <= 1024, got {eff_block_rows}"
            )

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

    q_out, k_out, v_out, qn_sq_blocks, kn_sq_blocks = pl.pallas_call(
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
            per_q_block=per_q_block,
            track_v_max=track_v_max,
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
        ],
        out_shape=[
            out_tensor_shape,
            out_tensor_shape,
            out_tensor_shape,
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

    if per_q_block:
        assert q_block_size is not None
        sub_chunks = eff_block_rows // _MIN_BLOCK_ROWS
        qn_sq_128 = qn_sq_blocks[:, :, :sub_chunks, :num_heads].reshape(
            batch, num_out_blocks * sub_chunks, num_heads
        )
        n_128_q = s_pad_q // _MIN_BLOCK_ROWS
        num_q_blocks = s_pad_q // q_block_size
        chunks_per_q_block = q_block_size // _MIN_BLOCK_ROWS
        qn_max_sq = jnp.swapaxes(
            jnp.max(
                qn_sq_128[:, :n_128_q, :].reshape(
                    batch, num_q_blocks, chunks_per_q_block, num_heads
                ),
                axis=(0, 2),
            ),
            0,
            1,
        )
        kn_max_sq = jnp.max(kn_sq_blocks[:, :, 0, :num_heads], axis=(0, 1))
        v_max_sq = jnp.max(kn_sq_blocks[:, :, 1, 0])
        return q_out, k_out, v_out, qn_max_sq, kn_max_sq, v_max_sq

    eff_score_scale = jnp.asarray(score_scale, qkv.dtype).astype(jnp.float32)
    qn_max = (
        jnp.sqrt(jnp.max(qn_sq_blocks[:, :, 0, :num_heads], axis=(0, 1)))
        * eff_score_scale
    )
    kn_max = jnp.sqrt(jnp.max(kn_sq_blocks[:, :, 0, :num_heads], axis=(0, 1)))
    if track_v_max:
        v_max_sq = jnp.max(kn_sq_blocks[:, :, 1, 0])
        return q_out, k_out, v_out, qn_max, kn_max, v_max_sq
    return q_out, k_out, v_out, qn_max, kn_max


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
    per_q_block: bool = False,
    v_max_bound: float = DEFAULT_MAX_V_BOUND,
    fixed_step: int | None = None,
    pinned: Mapping[str, Any] | None = None,
    block_rows: int | None = None,
    interpret: Any = False,
) -> jax.Array:
    """Runs fused ``qk_norm_rope_ring_prep`` + ring attention inside ``shard_map``."""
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

    recenter = FIXED_M_RECENTER
    dyn_safe_bound: float | None = None
    if use_dynamic_c or per_q_block:
        recenter, dyn_safe_bound = get_fixed_m_constants(
            shard_len * ring_size, v_max_bound=v_max_bound
        )

    mk = None
    all_fixed: Any = None
    if per_q_block:
        q_sub = blocks.block_q_sub or auto_block_q_sub(blocks.block_q)
        q_b, k_b, v_b, qn_max_sq, kn_max_sq, v_max_sq = qk_norm_rope_ring_prep(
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
            per_q_block=True,
            q_block_size=q_sub,
            interpret=interpret,
        )
        if use_fixed_m:
            assert dyn_safe_bound is not None
            qn_head_max_sq_local = jnp.max(qn_max_sq, axis=1)
            qn_head_max_sq_g, kn_max_sq_g, v_max_sq_g = jax.lax.pmax(
                (qn_head_max_sq_local, kn_max_sq, v_max_sq), ring_axis
            )
            dtype_ok = fixed_m_dtype_is_safe(q_b.dtype, recenter)
            v_ok = (v_max_sq_g <= v_max_bound**2) & dtype_ok
            mk = ring_fixed_m_operands_per_q_block(
                qn_max_sq,
                kn_max_sq_g,
                safe_bound=dyn_safe_bound,
                recenter=recenter,
                v_ok=v_ok,
            )
            all_fixed = (
                jnp.all((qn_head_max_sq_g * kn_max_sq_g) <= (dyn_safe_bound**2)) & v_ok
            )
    else:
        track_v = bool(use_fixed_m and v_max_bound < DEFAULT_MAX_V_BOUND)
        prep_out = qk_norm_rope_ring_prep(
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
            track_v_max=track_v,
            interpret=interpret,
        )
        if track_v:
            q_b, k_b, v_b, qn_max, kn_max, v_max_sq = prep_out
        else:
            q_b, k_b, v_b, qn_max, kn_max = prep_out
            v_max_sq = None
        if use_fixed_m:
            if track_v:
                assert v_max_sq is not None
                qn_max_g, kn_max_g, v_max_sq_g = jax.lax.pmax(
                    (qn_max, kn_max, v_max_sq), ring_axis
                )
                dtype_ok = fixed_m_dtype_is_safe(q_b.dtype, recenter)
                v_ok = (v_max_sq_g <= v_max_bound**2) & dtype_ok
            else:
                qn_max_g, kn_max_g = jax.lax.pmax((qn_max, kn_max), ring_axis)
                v_ok = True
            if use_dynamic_c:
                mk = ring_fixed_m_operands(
                    qn_max_g,
                    kn_max_g,
                    safe_bound=dyn_safe_bound,
                    recenter=recenter,
                    v_ok=v_ok,
                )
            else:
                mk = ring_fixed_m_operands(qn_max_g, kn_max_g, v_ok=v_ok)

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
        per_q_block=per_q_block,
        all_fixed=all_fixed,
        fixed_step=fixed_step,
        interpret=interpret,
    )
