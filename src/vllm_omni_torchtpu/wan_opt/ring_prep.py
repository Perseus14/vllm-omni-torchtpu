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

When ``VLLM_OMNI_RING_FUSED_PREP=1``, replaces the separate
``qk_norm_rope`` kernel and the 11 intermediate HBM layout/copy/pad/scale/norm
ops between ``WanSelfAttention`` and ``ring_attention_forward`` with a single
tiled Pallas kernel ``qk_norm_rope_ring_prep`` inside the same
``jax.shard_map`` as ``Blocks.apply``.

``qk_norm_rope_ring_prep`` reads ``qkv`` ``(B, S, 3 * H * D)`` once and writes
head-major padded ``q, k, v`` ``(B, H, S_out, D)`` (with ``q`` pre-scaled by
``score_scale`` when ``fuse_score_scale=False``) plus per-head local max
row norms ``qn_max, kn_max`` ``(H,)`` for ``ring_fixed_m_operands``.
"""

import functools
from typing import Any

import jax
import torch
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ENV = "VLLM_OMNI_RING_FUSED_PREP"
_RING_PREP_PATCHED = "_wan_opt_ring_prep_patched"
_DEFAULT_BLOCK_ROWS = 256
_MIN_BLOCK_ROWS = 128
_VMEM_LIMIT_BYTES = 64 * 2**20


def _pair_swap(head_dim: int) -> Any:
    import numpy as np

    p = np.zeros((head_dim, head_dim), np.float32)
    even = np.arange(0, head_dim, 2)
    p[even + 1, even] = -1.0
    p[even, even + 1] = 1.0
    return p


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
) -> None:
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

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

        # Q branch: RMSNorm across all heads -> RoPE -> local max norm -> scale
        sum_sq_q = sum(
            jnp.sum(jnp.square(q_ref[:, sl].astype(jnp.float32)), -1, keepdims=True)
            for sl in heads
        )
        inv_rms_q = jax.lax.rsqrt(sum_sq_q * inv_dim + eps_q)
        q_scale_bf16 = jnp.asarray(q_scale, dtype=q_out_ref.dtype)
        q_zero = jnp.zeros((block_rows, head_dim), dtype=q_out_ref.dtype)
        q_maxes = []
        for h_idx, sl in enumerate(heads):
            xq = q_ref[:, sl].astype(jnp.float32)
            yq = (xq * inv_rms_q * wq_ref[:, sl].astype(jnp.float32)).astype(
                jnp.bfloat16
            )
            swapped_q = jnp.dot(yq, p_mat, preferred_element_type=jnp.float32)
            # Round rotated q to output bf16 before row-norm and scaling so
            # q_scaled and qn_max match stock qk_norm_rope + ring_kernel.
            q_rot = (yq.astype(jnp.float32) * cos + swapped_q * sin).astype(
                q_out_ref.dtype
            )
            row_sq_q = jnp.sum(jnp.square(q_rot.astype(jnp.float32)), -1, keepdims=True)
            if valid_col is not None:
                row_sq_q = jnp.where(valid_col, row_sq_q, 0.0)
            q_maxes.append(jnp.max(row_sq_q))
            q_out = (q_rot * q_scale_bf16) if q_scale != 1.0 else q_rot
            if valid_col is not None:
                q_out = jnp.where(valid_col, q_out, q_zero)
            q_out_ref[h_idx, :, :] = q_out
        qn_acc = jnp.zeros((8, head_pad), dtype=jnp.float32)
        for h_idx, qm in enumerate(q_maxes):
            qn_acc = jnp.where(
                lane_norm == h_idx, jnp.broadcast_to(qm, (8, head_pad)), qn_acc
            )
        qn_max_ref[...] = qn_acc

        # K branch: RMSNorm across all heads -> RoPE -> local max norm
        sum_sq_k = sum(
            jnp.sum(jnp.square(k_ref[:, sl].astype(jnp.float32)), -1, keepdims=True)
            for sl in heads
        )
        inv_rms_k = jax.lax.rsqrt(sum_sq_k * inv_dim + eps_k)
        k_zero = jnp.zeros((block_rows, head_dim), dtype=k_out_ref.dtype)
        k_maxes = []
        for h_idx, sl in enumerate(heads):
            xk = k_ref[:, sl].astype(jnp.float32)
            yk = (xk * inv_rms_k * wk_ref[:, sl].astype(jnp.float32)).astype(
                jnp.bfloat16
            )
            swapped_k = jnp.dot(yk, p_mat, preferred_element_type=jnp.float32)
            k_rot = (yk.astype(jnp.float32) * cos + swapped_k * sin).astype(
                k_out_ref.dtype
            )
            row_sq_k = jnp.sum(jnp.square(k_rot.astype(jnp.float32)), -1, keepdims=True)
            if valid_col is not None:
                row_sq_k = jnp.where(valid_col, row_sq_k, 0.0)
            k_maxes.append(jnp.max(row_sq_k))
            if valid_col is not None:
                k_rot = jnp.where(valid_col, k_rot, k_zero)
            k_out_ref[h_idx, :, :] = k_rot
        kn_acc = jnp.zeros((8, head_pad), dtype=jnp.float32)
        for h_idx, km in enumerate(k_maxes):
            kn_acc = jnp.where(
                lane_norm == h_idx, jnp.broadcast_to(km, (8, head_pad)), kn_acc
            )
        kn_max_ref[...] = kn_acc

        # V branch: direct head-major scatter (with tail zero-mask if needed)
        for h_idx, sl in enumerate(heads):
            if valid_col is not None:
                v_f32 = jnp.where(valid_col, v_ref[:, sl].astype(jnp.float32), 0.0)
                v_out_ref[h_idx, :, :] = v_f32.astype(v_out_ref.dtype)
            else:
                v_out_ref[h_idx, :, :] = v_ref[:, sl].astype(v_out_ref.dtype)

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
    q_scale_in_prep: bool = True,
    block_rows: int | None = None,
    interpret: Any = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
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
        q_scale_in_prep: Whether to pre-multiply ``q`` by ``score_scale``.
        block_rows: Optional row tile size (defaults to 256 when aligned, else 128).
        interpret: Pallas interpret mode argument (``False`` on TPU).

    Returns:
        ``(q_out, k_out, v_out, qn_max, kn_max)`` where ``q_out, k_out, v_out``
        have shape ``(B, H, S_out, head_dim)`` and ``qn_max, kn_max`` have shape
        ``(H,)`` float32 (already scaled by ``score_scale`` for ``qn_max``).
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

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

    q_scale = float(score_scale) if q_scale_in_prep else 1.0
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
            q_scale=q_scale,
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

    qn_max = jnp.sqrt(jnp.max(qn_sq_blocks[:, :, 0, :num_heads], axis=(0, 1))) * float(
        score_scale
    )
    kn_max = jnp.sqrt(jnp.max(kn_sq_blocks[:, :, 0, :num_heads], axis=(0, 1)))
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
    use_k_centering: bool = False,
    fuse_score_scale: bool = False,
    skip_device_barrier: bool = False,
    pinned: dict[str, Any] | None = None,
    block_rows: int | None = None,
    interpret: Any = False,
) -> jax.Array:
    """Runs fused ``qk_norm_rope_ring_prep`` + ``Blocks.apply`` inside ``shard_map``.

    Args:
        qkv: ``(1, ..., B, S_shard, 3 * C)`` local shard inside ``shard_map``.
        wq, wk: Replicated ``(C,)`` RMSNorm weights.
        cos, sin: ``(1, ..., B_cos, S_shard, D // 2)`` local half-dim RoPE tables.
        ring_axis: Name of the ring mesh axis.
        axis_names: Mesh axis names ``("batch", "ring", "uly")``.
        scale: Attention softmax scale (e.g. ``1 / sqrt(head_dim)``).
        eps_q, eps_k: RMSNorm epsilons for ``q`` and ``k``.
        head_dim: Channels per head (128).
        use_fixed_m: Whether hybrid/uniform fixed-m softmax is enabled.
        uniform_fixed_m: Whether to compile a uniform fixed-m branch when eligible.
        use_dynamic_c: Whether to use dynamic ``C`` recenter constants.
        use_k_centering: Whether to center ``k`` for fixed-m bounds.
        fuse_score_scale: Whether score scaling runs inside ``ring_kernel``.
        skip_device_barrier: Passed through to ``Blocks.apply``.
        pinned: Optional tile overrides forwarded to ``Blocks.for_shard``.
        block_rows: Optional row tile size for ``qk_norm_rope_ring_prep``.
        interpret: Pallas interpret parameter (``False`` on TPU).

    Returns:
        Attention output ``(1, ..., B, S_shard, H, head_dim)``.
    """
    import jax
    import jax.numpy as jnp

    from vllm_omni_torchtpu.kernels.diffusion_attention.ring_kernel import (
        FIXED_M_RECENTER,
        LOG2_E,
        Blocks,
        get_fixed_m_constants,
        max_row_norm_per_head,
        ring_fixed_m_operands,
    )

    lead = len(axis_names)
    lead_axes = tuple(range(lead))
    qkv_s = jnp.squeeze(qkv, axis=lead_axes)
    cos_s = jnp.squeeze(cos, axis=lead_axes)
    sin_s = jnp.squeeze(sin, axis=lead_axes)

    ring_size = jax.lax.axis_size(ring_axis)
    shard_len = qkv_s.shape[1]
    full_score_scale = float(scale) * LOG2_E
    kernel_score_scale = full_score_scale if fuse_score_scale else 1.0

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
    q_b, k_b, v_b, qn_max, kn_max = qk_norm_rope_ring_prep(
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
        q_scale_in_prep=not fuse_score_scale,
        block_rows=block_rows,
        interpret=interpret,
    )

    dyn_recenter, dyn_safe_bound = get_fixed_m_constants(shard_len * ring_size)
    use_dyn = use_dynamic_c or use_k_centering
    recenter = dyn_recenter if use_dyn else FIXED_M_RECENTER

    mk = None
    if use_fixed_m:
        if use_k_centering:
            k_real = k_b[:, :, :shard_len, :].astype(jnp.float32)
            k_mean = jax.lax.pmean(k_real.mean(axis=2, keepdims=True), ring_axis)
            k_cent_max = max_row_norm_per_head(k_real - k_mean, seq_axis=2)
            k_mean_norm = jnp.sqrt((k_mean**2).sum(axis=-1)).max(axis=(0, 2))
            qn_max_g, k_cent_max = jax.lax.pmax((qn_max, k_cent_max), ring_axis)
            mk = ring_fixed_m_operands(
                qn_max_g,
                k_cent_max,
                k_mean_norm=k_mean_norm,
                recenter=recenter,
            )
        else:
            qn_max_g, kn_max_g = jax.lax.pmax((qn_max, kn_max), ring_axis)
            if use_dynamic_c:
                mk = ring_fixed_m_operands(
                    qn_max_g,
                    kn_max_g,
                    safe_bound=dyn_safe_bound,
                    recenter=recenter,
                )
            else:
                mk = ring_fixed_m_operands(qn_max_g, kn_max_g)

    q_in = q_b[:, :, :s_pad_q, :] if q_b.shape[2] != s_pad_q else q_b
    k_in = k_b[:, :, :s_pad_kv, :] if k_b.shape[2] != s_pad_kv else k_b
    v_in = v_b[:, :, :s_pad_kv, :] if v_b.shape[2] != s_pad_kv else v_b

    def _launch(mk_in: Any, *, uniform: bool) -> Any:
        out_b = blocks.apply(
            q_in,
            k_in,
            v_in,
            ring_axis=ring_axis,
            ring_size=ring_size,
            axis_names=axis_names,
            use_fixed_m=use_fixed_m,
            uniform_fixed_m=uniform,
            mk=mk_in,
            score_scale=kernel_score_scale,
            fixed_m_recenter=recenter,
            skip_device_barrier=skip_device_barrier,
            seq_len=shard_len,
            interpret=interpret,
        )
        return jnp.expand_dims(jnp.swapaxes(out_b, 1, 2), axis=lead_axes)

    if use_fixed_m and uniform_fixed_m:
        assert mk is not None
        all_fixed = jnp.all(mk[1] > 0.5)
        return jax.lax.cond(
            all_fixed,
            lambda mk_in: _launch(mk_in, uniform=True),
            lambda mk_in: _launch(mk_in, uniform=False),
            mk,
        )
    return _launch(mk, uniform=False)


@functools.cache
def _pallas_ring_prep_attention_op(
    outer_size: int,
    ring_size: int,
    uly_size: int,
    scale: float,
    eps_q: float,
    eps_k: float,
    use_fixed_m: bool,
    opt_cfg: Any,
):
    """Builds the torch custom op wrapping fused ring prep + ring attention."""
    import jax
    import numpy as np
    from jax.sharding import PartitionSpec
    from torch_tpu._internal import pallas

    from vllm_omni_torchtpu.attention import (
        _ring_opt_suffix,
        validate_ring_mesh_groups,
    )

    validate_ring_mesh_groups(outer_size, ring_size, uly_size)
    axis_names = ("batch", "ring", "uly")
    mesh = pallas.get_pallas_mesh(
        axis_names=axis_names,
        mesh_shape=(outer_size, ring_size, uly_size),
    )

    sharded_6d_spec = PartitionSpec("batch", "ring", "uly", None, None, None)
    sharded_7d_spec = PartitionSpec("batch", "ring", "uly", None, None, None, None)
    replicated_1d_spec = PartitionSpec(None)
    pinned_keys = (
        "block_q",
        "block_kv",
        "block_kv_compute",
        "block_q_sub",
        "block_kv_compute_in",
    )
    pinned = {
        k: getattr(opt_cfg, k)
        for k in pinned_keys
        if getattr(opt_cfg, k, None) is not None
    } or None

    prep_kwargs: dict[str, Any] = {
        "ring_axis": "ring",
        "axis_names": axis_names,
        "scale": scale,
        "eps_q": eps_q,
        "eps_k": eps_k,
        "head_dim": 128,
        "use_fixed_m": use_fixed_m,
        "uniform_fixed_m": opt_cfg.uniform_fixed_m,
        "use_dynamic_c": opt_cfg.use_dynamic_c,
        "use_k_centering": opt_cfg.use_k_centering,
        "fuse_score_scale": opt_cfg.fuse_score_scale,
        "skip_device_barrier": opt_cfg.skip_device_barrier,
        "pinned": pinned,
    }

    def _fn(
        qkv: jax.Array,
        wq: jax.Array,
        wk: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
    ) -> jax.Array:
        return jax.shard_map(
            functools.partial(ring_prep_attention_sharded, **prep_kwargs),
            mesh=mesh,
            in_specs=(
                sharded_6d_spec,
                replicated_1d_spec,
                replicated_1d_spec,
                sharded_6d_spec,
                sharded_6d_spec,
            ),
            out_specs=sharded_7d_spec,
            check_vma=False,
        )(qkv, wq, wk, cos, sin)

    def _hex64(val: float) -> str:
        return f"{int(np.float64(val).view(np.uint64)):016x}"

    fm_tag = "fm1" if use_fixed_m else "fm0"
    suffix = _ring_opt_suffix(opt_cfg)
    op_name = (
        f"pallas::wan_ring_prep_attn_"
        f"{outer_size}_{ring_size}_{uly_size}_{fm_tag}_"
        f"{_hex64(scale)}_{_hex64(eps_q)}_{_hex64(eps_k)}{suffix}"
    )
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        op_name,
        _fn,
        mesh=mesh,
        input_partition_specs=(
            sharded_6d_spec,
            replicated_1d_spec,
            replicated_1d_spec,
            sharded_6d_spec,
            sharded_6d_spec,
        ),
        output_partition_specs=(sharded_7d_spec,),
    )

    def _fake(
        qkv: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        del wq, wk, cos, sin
        head_dim = 128
        num_heads = (qkv.shape[5] // 3) // head_dim
        return qkv.new_empty((1, 1, 1, qkv.shape[3], qkv.shape[4], num_heads, head_dim))

    op.register_fake(_fake)
    return op


def can_fuse_ring_prep(
    attn: Any,
    hidden_states: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
    attn_metadata: Any | None = None,
) -> bool:
    """Whether a ``WanSelfAttention`` call fits fused ring prep + ICI ring."""
    import torch

    from vllm_omni_torchtpu.attention import (
        _SHORT_SHARD_2D_RING_MAX,
        _ici_ring_kernel_hw_supported,
        _ring_opt_config,
        uses_tpu_flash_diffusion_backend,
    )
    from vllm_omni_torchtpu.rope import can_fuse_qk_norm_rope

    if torch.is_grad_enabled():
        return False
    if hidden_states.device.type != "tpu":
        return False
    if hidden_states.ndim != 3:
        return False
    if not can_fuse_qk_norm_rope(attn, hidden_states, rotary_emb):
        return False
    if getattr(attn, "head_dim", None) != 128:
        return False
    assert rotary_emb is not None
    if len(rotary_emb) != 2:
        return False
    cos, sin = rotary_emb
    if cos.device != hidden_states.device or sin.device != hidden_states.device:
        return False
    if cos.shape != sin.shape or cos.ndim not in (2, 4):
        return False
    if cos.shape[-1] != 64:
        return False
    if not env_bool("VLLM_OMNI_RING_KERNEL", True)():
        return False
    if not _ici_ring_kernel_hw_supported():
        return False

    attn_layer = getattr(attn, "attn", None)
    if attn_layer is None:
        return False
    if not getattr(attn_layer, "use_ring", False):
        return False
    ring_runner = getattr(attn_layer, "ring_runner", None)
    if ring_runner is None:
        return False
    if getattr(attn_layer, "causal", False) or getattr(
        attn_layer, "_explicit_cross_contract", False
    ):
        return False
    if attn_layer.is_paged_kv_active():
        return False
    if not uses_tpu_flash_diffusion_backend(
        getattr(ring_runner, "attn_backend_pref", None)
    ):
        return False

    strategy = attn_layer._get_active_parallel_strategy()
    if strategy is getattr(attn_layer, "_no_parallel_strategy", None):
        return False
    if getattr(strategy, "name", None) == "ulysses":
        return False

    sp_group = getattr(ring_runner, "_sp_group", None)
    ring_size = int(getattr(sp_group, "ring_world_size", 0))
    uly_size = int(getattr(sp_group, "ulysses_world_size", 1))
    if ring_size < 2 or uly_size != 1:
        return False

    seq_len = int(hidden_states.shape[1])
    if seq_len < 256:
        return False
    if ring_size >= 4 and ring_size % 2 == 0 and seq_len <= _SHORT_SHARD_2D_RING_MAX:
        return False

    checked_meta = attn_layer._with_kv_cache_dtype(attn_metadata)
    if checked_meta is not None:
        if (
            getattr(checked_meta, "attn_mask", None) is not None
            or getattr(checked_meta, "joint_query", None) is not None
            or getattr(checked_meta, "joint_key", None) is not None
            or getattr(checked_meta, "joint_value", None) is not None
        ):
            return False
        extra = getattr(checked_meta, "extra", None) or {}
        if (
            extra.get("valid_kv_length") is not None
            or extra.get("gate_compress") is not None
            or extra.get("kv_cache_dtype") not in (None, "float")
        ):
            return False

    opt_cfg = _ring_opt_config()
    return not opt_cfg.log_fixedm_stats


def wan_self_attention_ring_prep(
    attn: Any,
    hidden_states: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    attn_metadata: Any | None = None,
) -> torch.Tensor:
    """Runs ``WanSelfAttention.forward`` with fused ring prep + ICI ring."""
    del attn_metadata
    import torch

    from vllm_omni_torchtpu.attention import _ring_opt_config

    qkv, _ = attn.to_qkv(hidden_states)
    batch, seq, _ = qkv.shape
    cos, sin = rotary_emb
    cos_t = cos.reshape(1 if cos.ndim == 2 else cos.shape[0], seq, -1)
    sin_t = sin.reshape(1 if sin.ndim == 2 else sin.shape[0], seq, -1)
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    if not cos_t.is_contiguous():
        cos_t = cos_t.contiguous()
    if not sin_t.is_contiguous():
        sin_t = sin_t.contiguous()

    attn_layer = attn.attn
    sp_group = attn_layer.ring_runner._sp_group
    ring_size = int(sp_group.ring_world_size)
    uly_size = int(getattr(sp_group, "ulysses_world_size", 1))
    world_size = (
        torch.distributed.get_world_size()
        if torch.distributed.is_initialized()
        else ring_size * uly_size
    )
    outer_size = max(1, world_size // (ring_size * uly_size))
    use_fixed_m = env_bool("VLLM_OMNI_RING_FIXED_M", True)()
    scale = float(attn_layer.softmax_scale)

    op = _pallas_ring_prep_attention_op(
        outer_size,
        ring_size,
        uly_size,
        scale,
        float(attn.norm_q.variance_epsilon),
        float(attn.norm_k.variance_epsilon),
        use_fixed_m,
        _ring_opt_config(),
    )
    out = op(
        qkv.unsqueeze(0).unsqueeze(0).unsqueeze(0),
        attn.norm_q.weight,
        attn.norm_k.weight,
        cos_t.unsqueeze(0).unsqueeze(0).unsqueeze(0),
        sin_t.unsqueeze(0).unsqueeze(0).unsqueeze(0),
    )
    out = out.reshape(batch, seq, attn.num_heads * attn.head_dim).type_as(qkv)
    return attn.dropout(attn.to_out(out))


def apply() -> bool:
    """Install fused Wan ring-prep monkey-patch when ``VLLM_OMNI_RING_FUSED_PREP=1``."""
    if not env_bool(ENV, False)():
        return False

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanSelfAttention,
    )

    if getattr(WanSelfAttention.forward, _RING_PREP_PATCHED, False):
        return False

    orig_forward = WanSelfAttention.forward

    def _ring_prep_self_attention_forward(
        self: Any,
        hidden_states: torch.Tensor,
        rotary_emb: Any = None,
        attn_metadata: Any = None,
    ) -> torch.Tensor:
        if not can_fuse_ring_prep(self, hidden_states, rotary_emb, attn_metadata):
            return orig_forward(self, hidden_states, rotary_emb, attn_metadata)
        return wan_self_attention_ring_prep(
            self, hidden_states, rotary_emb, attn_metadata
        )

    setattr(_ring_prep_self_attention_forward, _RING_PREP_PATCHED, True)
    WanSelfAttention.forward = _ring_prep_self_attention_forward
    logger.info(
        "Applied wan_opt patch: fused q/k RMSNorm + RoPE + ring prep (%s=1).",
        ENV,
    )
    return True
