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

#
# Adapted from a code-reviewed TPU diffusion kernel implementation.
# Changes from the original:
# - Inlined LOG2_E, FIXED_M_RECENTER, FIXED_M_SAFE_BOUND,
#   max_row_norm_per_head(), and fixed_m_operands().
# - Removed the E4M3 QK path (qk_fp8), which is not used here; kept
#   emit_residuals for residual_flash_attention_bhsd and 2D Ring-Ulysses.
# - flash_attention_bshd() replaces attention(): (B, S, H, D) inputs and
#   outputs, block sizes from autotune_block_sizes(), and fixed-m only
#   when K/V spans more than one block. Lane-aligned heads are DMA'd as
#   column blocks of the (B, S, H * D) activations (column_heads) when K/V
#   fits one block (not use_fixed_m), and every multi-block fixed-m call
#   transposes to (B, H, S, D).
# - q and k reach the kernel unscaled and uncentred: the kernel multiplies
#   its f32 scores by scale * log2(e) (score_scale), and fixed_m_operands()
#   bounds raw-key scores via the centred key norm and key-mean norm so
#   neither q nor k is rounded to bf16 a second time.
# - fixed_m_operands() repeats the key norms over GQA query heads.
# - end() broadcasts 1 / l by slicing: pltpu.repeat is not in JAX 0.11.
# - Lowered FIXED_M_SAFE_BOUND from 213.0 to 200.0 so low-norm query rows
#   stay at least 13 log2 units above the f32 flush threshold.
# - Set _splash_vmem_limit_bytes() to 1x physical VMEM and check
#   head_dim % spec.num_lanes.
# ruff: noqa: E741

"""Custom Pallas flash attention kernel for TPU.

A hand-written Pallas kernel using ``exp2`` fused softmax, ``fori_loop`` KV
tiling, and a hybrid per-head fixed-m / online softmax. The device-local
entry point ``flash_attention_bshd`` wraps the kernel body
(``_flash_attention_kernel``) and returns the normalized output. It knows
nothing about a mesh or a runtime: callers own the ``shard_map`` and the
collectives around it.
"""

import functools
import math
import os
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from vllm_torchtpu.envs import env_bool

from vllm_omni_torchtpu.kernels.diffusion_attention.block_sizes import (
    autotune_block_sizes,
    detect_spec,
)

DEFAULT_MASK_VALUE = -0.7 * float(np.finfo(np.dtype("float32")).max)
NUM_SUBLANES = 8
NT_DIM_NUMBERS = (((1,), (1,)), ((), ()))


# ---------------------------------------------------------------------------
# Fixed-m softmax bound helpers.
# ---------------------------------------------------------------------------

# log2(e): the kernels exponentiate with exp2, so natural-log logits are
# scaled by it. One literal, shared by the kernels and the bounds here,
# because the bound must be in exactly the units the kernel forms.
LOG2_E = 1.44269504

# Recenter C in s = exp2(qk - m + C): C=88 maximizes the no-flush window
# (l ~ 2^105, o ~ 2^112 stay in f32). A row flushes (l=0 -> NaN) once
# m - rowmax > C + 126.
FIXED_M_RECENTER = 88.0

# Flat gate: fixed-m only if the head's Cauchy-Schwarz bound <= 200.
# k-smoothing forces rowmax >= 0, and keeping m = ceil(bound) <= 200 leaves at
# least 13 log2 units above the f32 flush threshold (m - (C + 126) <= -13),
# so keys flushed to zero in exp2(qk - (m - C)) sit below 2^-14 of a
# unit-norm row max (avoiding accuracy loss on low-norm query rows near the
# flush ceiling 214). Outlier heads exceed it and keep online softmax.
FIXED_M_SAFE_BOUND = 200.0


def max_row_norm_per_head(x: jax.Array, *, seq_axis: int = 2) -> jax.Array:
    """Max L2 row norm per head over the device-local batch.

    Args:
        x: ``(B, heads, seq, dim)`` (``seq_axis=2``) or ``(B, seq, heads,
            dim)`` (``seq_axis=1``); the d-minor reduce is ~3x faster on
            the seq-major layout.
        seq_axis: which axis is the sequence.

    Returns:
        ``(heads,)`` f32 — max over ``(B, seq)`` of ``|x[..., :]|``.
    """
    # Max over batch too so the prefetch operand stays UNMAPPED under the
    # batch vmap (a mapped operand slows the pallas_call ~1.6x at batch 2).
    return jnp.sqrt((x.astype(jnp.float32) ** 2).sum(axis=-1)).max(axis=(0, seq_axis))


def fixed_m_operands(
    query_scaled: jax.Array, key: jax.Array, *, gate: float, seq_axis: int = 2
) -> jax.Array:
    """Builds the ``(2, heads)`` fixed-m scalar-prefetch operand.

    Splitting ``k = (k - mean(k)) + mean(k)`` bounds raw-key scores without
    rounding ``k - mean(k)`` to bf16 or subtracting a per-row offset:
    ``max_j(q_i . k_j) <= |q_i| (max_j |k_j - mean(k)| + |mean(k)|)`` gives
    the upper bound ``m``, and since ``max_j(q_i . (k_j - mean(k))) >= 0``,
    ``m - max_j(q_i . k_j) <= |q_i| (max_j |k_j - mean(k)| + 2 |mean(k)|)``
    bounds the shift against ``gate``.

    Args:
        query_scaled: query already scaled by ``scale * log2(e)``.
        key: keys, same layout as ``query_scaled``.
        gate: eligibility bound; heads above it fall back to online
            softmax in-kernel.
        seq_axis: sequence axis, per ``max_row_norm_per_head``.

    Returns:
        Row 0 = integral CS bound (the kernel's m), row 1 = flag.
    """
    k32 = key.astype(jnp.float32)
    k_mean = k32.mean(axis=seq_axis, keepdims=True)
    qn_max = max_row_norm_per_head(query_scaled, seq_axis=seq_axis)
    kn_cent_max = max_row_norm_per_head(k32 - k_mean, seq_axis=seq_axis)
    kn_mean_norm = jnp.sqrt((k_mean**2).sum(axis=-1)).max(axis=(0, seq_axis))
    # GQA: each query head takes the norms of the kv head it attends to.
    rep = qn_max.shape[0] // kn_cent_max.shape[0]
    kn_cent_max = jnp.repeat(kn_cent_max, rep)
    kn_mean_norm = jnp.repeat(kn_mean_norm, rep)
    m_bound = qn_max * (kn_cent_max + kn_mean_norm)
    gate_bound = qn_max * (kn_cent_max + 2.0 * kn_mean_norm)
    # Row 0 is the integral bound the kernel uses as m directly; integral
    # so exp2(m) is exact.
    return jnp.stack([jnp.ceil(m_bound), (gate_bound <= gate).astype(jnp.float32)])


@functools.cache
def _splash_vmem_limit_bytes() -> int:
    """Mosaic scoped-VMEM ceiling per pallas_call, adapted to the device.

    Set to physical core VMEM: the block sizes autotune_block_sizes() picks
    may need up to physical VMEM less 1 MiB (see vmem_footprint_bytes), above
    the 32 MiB Mosaic default on libtpu >= 0.0.41; the XLA vmem flag does not
    govern Pallas. Scales across generations.

    Returns:
      The scoped-VMEM limit in bytes.
    """
    return detect_spec().vmem_bytes


def _exp2(x: jax.Array) -> jax.Array:
    return jnp.exp2(x)


# ---------------------------------------------------------------------------
# pylint: disable=too-few-public-methods
class BlockSizes:
    """Pallas grid tiling for one splash-attention call.

    Attributes:
      block_q: Query rows per grid step.
      block_kv: Key/value rows per grid step.
      block_kv_compute: Key/value rows per inner compute step; defaults
        to ``block_kv``, i.e. one compute step per KV tile.
    """

    __slots__ = ("block_q", "block_kv", "block_kv_compute")

    def __init__(
        self, block_q: int, block_kv: int, block_kv_compute: int | None = None
    ):
        self.block_q = block_q
        self.block_kv = block_kv
        self.block_kv_compute = (
            block_kv_compute if block_kv_compute is not None else block_kv
        )


# pylint: disable=too-many-statements
def _flash_attention_kernel(
    mk_ref: Any,  # (2, num_heads) f32 prefetch: [0]=ceil(CS bound), [1]=flag
    q_ref: Any,  # (bq, head_dim_qk) bf16
    k_ref: Any,  # (bkv, head_dim_qk) bf16
    v_ref: Any,  # (bkv, head_dim_v) bf16
    *refs: Any,  # (m, l, o) cross-j scratch, real outputs
    mask_value: float,
    grid_width: int,
    bkv: int,
    bkv_compute: int,
    head_dim_v: int,
    kv_seq_len: int,
    use_fixed_m: bool,
    score_scale: float,
    emit_residuals: bool = False,
) -> None:
    """Hybrid fixed-m / online-softmax flash attention over one (h, i) tile.

    With ``use_fixed_m``, per-head flag ``mk_ref[1]`` routes in-window heads
    onto the fixed-m fast path (``m`` = integral CS bound, no reduce_max /
    alpha-rescale); outliers keep online softmax. Matmuls: bf16 x bf16, f32
    accumulate. Scores are ``score_scale * (q . k)`` in f32.
    """
    float32 = jnp.float32
    # Pallas passes inputs then outputs positionally. The first three
    # "outputs" are the cross-j (m, l, o) scratch, declared as outputs with
    # constant index maps so they persist across the j sweep; the rest are
    # the real outputs.
    m_scratch_ref, l_scratch_ref, o_scratch_ref, *out_refs = refs
    _, rem = divmod(head_dim_v, NUM_SUBLANES)
    if rem != 0:
        raise NotImplementedError(
            f"{head_dim_v=} should be a multiple of {NUM_SUBLANES}"
        )
    sv_dims = (((0,), (0,)), ((), ()))  # V . s contracts over the kv sub-block.

    h = pl.program_id(0)
    j = pl.program_id(2)

    # Per-head dispatch via scalar prefetch; branch at body level only
    # (per-step conditionals are far more expensive).
    is_fixed = mk_ref[1, h] > 0.5 if use_fixed_m else False

    @pl.when(j == 0)
    def init():
        o_scratch_ref[...] = jnp.zeros_like(o_scratch_ref)
        l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)
        if use_fixed_m:

            @pl.when(is_fixed)
            def init_fixed():
                # m = the head's integral Cauchy-Schwarz bound, prefetched as a
                # scalar. Deriving it per q-row in-kernel would expand the whole
                # (bq, head_dim) tile to f32 and reduce it on every (head,
                # q-block) — costly in bf16.
                # The per-head max is a valid m for every row in the tile: the
                # eligibility gate already bounds it inside the no-flush window
                # (see FIXED_M_SAFE_BOUND), and m is a common scale that
                # cancels in o/l. Stored as (m - C) so the hot loop stays
                # exp2(qk - m).
                m_scratch_ref[...] = jnp.full_like(
                    m_scratch_ref, mk_ref[0, h] - FIXED_M_RECENTER
                )

            @pl.when(jnp.logical_not(is_fixed))
            def init_online():
                m_scratch_ref[...] = jnp.full_like(m_scratch_ref, mask_value)

        else:
            m_scratch_ref[...] = jnp.full_like(m_scratch_ref, mask_value)

    def _update(slice_k, fixed: bool):
        """One KV sub-block update; ``fixed`` selects the softmax variant."""
        q = q_ref[...]  # (bq, head_dim) bf16
        k_chunk = k_ref[slice_k, :]  # (bkv_compute, head_dim) bf16
        v_chunk = v_ref[slice_k, :]  # (bkv_compute, head_dim_v) bf16
        # QK matmul: bf16 x bf16 -> f32 accumulate, (bkv_compute, bq).
        qk = lax.dot_general(k_chunk, q, NT_DIM_NUMBERS, preferred_element_type=float32)

        if fixed:
            # Fixed m is a per-head constant: no reduce_max and no alpha
            # rescale — plain accumulate at scale 2^-m. Read it from scalar
            # prefetch, not m_scratch: the scratch tile is (NUM_SUBLANES, bq)
            # f32 and only row 0 carries information.
            s_curr = _exp2(qk * score_scale - (mk_ref[0, h] - FIXED_M_RECENTER))
            s_cast = s_curr.astype(jnp.bfloat16)
            # l comes from an f32 VPU reduce, not the textbook "append a ones
            # row to V and read l out of the PV matmul": s never leaves VREGs,
            # so the reduce is register work rather than a pass over the tile,
            # while the ones row pushes head_dim_v 128 -> 129 into a worse MXU
            # tile. Measured 21.87 ms (this) / 22.61 (matmul) / 23.02 (bf16).
            l_curr = s_curr.sum(axis=0, keepdims=True).astype(float32)
            o_curr = lax.dot_general(
                v_chunk, s_cast, sv_dims, preferred_element_type=float32
            )
            # o_prev read here, not before the matmuls: a longer live range
            # costs VMEM pressure across both dots.
            o_scratch_ref[:] = o_scratch_ref[:] + o_curr
            l_scratch_ref[...] = l_scratch_ref[...] + l_curr
            return

        # Online softmax update (all f32).
        qk = qk * score_scale
        m_prev, l_prev = m_scratch_ref[...], l_scratch_ref[...]
        m_curr = qk.max(axis=0)[None, :]
        m_next = jnp.maximum(m_prev, m_curr)
        s_curr = _exp2(qk - m_next[0:1])
        s_cast = s_curr.astype(jnp.bfloat16)
        l_curr = s_curr.sum(axis=0, keepdims=True)
        alpha = jnp.exp2(m_prev - m_next)
        o_curr = lax.dot_general(
            v_chunk,
            s_cast,
            sv_dims,
            preferred_element_type=float32,
        )
        # alpha[0:1] rescales the running o to the new max before adding.
        o_scratch_ref[:] = alpha[0:1, ...] * o_scratch_ref[:] + o_curr
        m_scratch_ref[...], l_scratch_ref[...] = m_next, l_curr + alpha * l_prev

    def _compute_body(fixed: bool):
        def compute_body(kv_compute_index, _):
            _update(pl.ds(kv_compute_index * bkv_compute, bkv_compute), fixed)

        return compute_body

    compute_online = _compute_body(False)

    def last_compute_body(kv_compute_index):
        # Final partial sub-block when kv_seq_len % bkv_compute != 0.
        slice_len = kv_seq_len % bkv_compute
        _update(pl.ds(kv_compute_index * bkv_compute, slice_len), False)

    assert bkv % bkv_compute == 0

    def _run_main(body_fn):
        lax.fori_loop(0, bkv // bkv_compute, body_fn, None, unroll=True)

    def _run_last():
        # The last KV block always runs the online body (see the note below).
        if kv_seq_len % bkv == 0:
            lax.fori_loop(0, bkv // bkv_compute, compute_online, None, unroll=True)
        else:
            # The last iter may contain padding; handle it separately.
            remain = kv_seq_len % bkv
            iters = (remain + bkv_compute - 1) // bkv_compute
            if remain % bkv_compute == 0:
                lax.fori_loop(0, iters, compute_online, None, unroll=True)
            else:
                lax.fori_loop(0, iters - 1, compute_online, None, unroll=True)
                last_compute_body(iters - 1)

    if use_fixed_m:
        compute_fixed = _compute_body(True)

        @pl.when((j != grid_width - 1) & is_fixed)
        def body_fixed():
            _run_main(compute_fixed)

        @pl.when((j != grid_width - 1) & jnp.logical_not(is_fixed))
        def body_online():
            _run_main(compute_online)

    else:

        @pl.when(j != grid_width - 1)
        def body():
            _run_main(compute_online)

    # Last KV block runs online for EVERY head (exact: fixed heads arrive at
    # scale 2^-m with m_scratch=m, which alpha-rescale absorbs). Must be a
    # single body: a dual fixed+online last branch degrades the Mosaic
    # schedule ~2.5x at most KV edge widths.
    @pl.when(j == grid_width - 1)
    def last_body():
        _run_last()

    @pl.when(j == grid_width - 1)
    def end():
        if emit_residuals:
            o_out_ref, m_out_ref, l_out_ref = out_refs
            o_out_ref[...] = o_scratch_ref[...]
            m_out_ref[...] = m_scratch_ref[...]
            l_out_ref[...] = l_scratch_ref[...]
        else:
            # Normalize by l; the (1, bq) inverse broadcasts up sublanes.
            (o_ref,) = out_refs
            l = l_scratch_ref[...]
            l_inv = 1.0 / l[0:1]
            o_ref[...] = (o_scratch_ref[...] * l_inv).astype(o_ref.dtype)


def _splash_attention_forward(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mk: jax.Array,
    block_sizes: BlockSizes,
    *,
    score_scale: float,
    q_seq_len: int | None = None,
    kv_seq_len: int | None = None,
    use_fixed_m: bool = False,
    column_heads: tuple[int, int] | None = None,
    emit_residuals: bool = False,
):
    """Runs the fused splash kernel over ``(heads, seq, dim)`` q/k/v.

    Args:
        q: ``(num_heads, seq_q, head_dim)`` bf16.
        k, v: ``(num_kv_heads, seq_kv, head_dim)`` bf16.
        mk: ``(2, num_heads)`` f32 fixed-m prefetch operand (row 0 =
            integral CS bound used as m, row 1 = eligibility flag); a
            ``(2, 1)`` zeros placeholder when ``use_fixed_m`` is off.
        block_sizes: kernel block sizes (clamped to seq by the caller).
        score_scale: multiplies the f32 ``q . k`` scores (``scale *
            log2(e)``).
        q_seq_len, kv_seq_len: unpadded lengths (default to the padded
            shapes).
        use_fixed_m: hybrid fixed-m softmax (see the kernel docstring).
        column_heads: ``(num_heads, num_kv_heads)`` when q/k/v are
            ``(seq, heads * dim)`` instead: each head is a lane-aligned
            column block, DMA'd in place with no transposes.
        emit_residuals: when True, skip final normalization and return the
            unnormalized output with its log2 softmax residuals in f32.

    Returns:
        When ``emit_residuals`` is False, the normalized output
        ``(num_heads, head_dim_v, seq_q)`` in ``q.dtype``. When True, a tuple
        ``(o_unnorm, m, l)`` of ``float32`` arrays with shapes
        ``(num_heads, head_dim_v, seq_q)``, ``(num_heads, NUM_SUBLANES, seq_q)``,
        and ``(num_heads, NUM_SUBLANES, seq_q)``, where ``m`` is the log2-scaled
        row max and ``l`` is the ``exp2(scores_log2 - m)`` row sum.
    """
    if column_heads is None:
        num_q_heads, padded_q_seq_len, head_dim_qk = q.shape
        head_dim_v = v.shape[-1]
        num_kv_heads = k.shape[0]
        padded_kv_seq_len = k.shape[1]
    else:
        num_q_heads, num_kv_heads = column_heads
        padded_q_seq_len, padded_kv_seq_len = q.shape[0], k.shape[0]
        head_dim_qk = q.shape[1] // num_q_heads
        head_dim_v = v.shape[1] // num_kv_heads
    bq, bkv = block_sizes.block_q, block_sizes.block_kv
    bkv_compute = block_sizes.block_kv_compute
    # Use original (unpadded) lengths for padding handling inside the kernel.
    actual_q_seq_len = q_seq_len if q_seq_len is not None else padded_q_seq_len
    actual_kv_seq_len = kv_seq_len if kv_seq_len is not None else padded_kv_seq_len
    # GQA broadcast: each q-head reads the kv-head it maps to (MHA has
    # q_heads_per_kv_head == 1, so h // 1 == h).
    q_heads_per_kv_head = num_q_heads // num_kv_heads

    def q_index_map(h, i, j, *_):
        return (h, i, 0)

    def kv_index_map(h, i, j, *_):
        return (h // q_heads_per_kv_head, j, 0)

    def out_index_map(h, i, j, *_):
        return (h, 0, i)

    in_specs = [
        pl.BlockSpec((None, bq, head_dim_qk), q_index_map),
        pl.BlockSpec((None, bkv, head_dim_qk), kv_index_map),
        pl.BlockSpec((None, bkv, head_dim_v), kv_index_map),
    ]
    if column_heads is not None:
        # Head h is column block h of the (seq, heads * dim) operands.
        def q_column_map(h, i, j, *_):
            return (i, h)

        def kv_column_map(h, i, j, *_):
            return (j, h // q_heads_per_kv_head)

        in_specs = [
            pl.BlockSpec((bq, head_dim_qk), q_column_map),
            pl.BlockSpec((bkv, head_dim_qk), kv_column_map),
            pl.BlockSpec((bkv, head_dim_v), kv_column_map),
        ]
    # First three outputs are cross-j scratch (a single block reused per
    # head); the rest are the real per-head outputs. Normalized o keeps
    # q.dtype.
    out_shapes = [
        jax.ShapeDtypeStruct((NUM_SUBLANES, bq), jnp.float32),
        jax.ShapeDtypeStruct((NUM_SUBLANES, bq), jnp.float32),
        jax.ShapeDtypeStruct((head_dim_v, bq), jnp.float32),
    ]
    out_specs = [
        pl.BlockSpec((NUM_SUBLANES, bq), lambda *_: (0, 0)),
        pl.BlockSpec((NUM_SUBLANES, bq), lambda *_: (0, 0)),
        pl.BlockSpec((head_dim_v, bq), lambda *_: (0, 0)),
    ]
    # Index of the first REAL output, after the scratch block above.
    first_out = len(out_shapes)
    o_out_dtype = jnp.float32 if emit_residuals else q.dtype
    out_shapes.append(
        jax.ShapeDtypeStruct((num_q_heads, head_dim_v, actual_q_seq_len), o_out_dtype)
    )
    out_specs.append(pl.BlockSpec((None, head_dim_v, bq), out_index_map))
    if emit_residuals:
        for _ in range(2):
            out_shapes.append(
                jax.ShapeDtypeStruct(
                    (num_q_heads, NUM_SUBLANES, actual_q_seq_len), jnp.float32
                )
            )
            out_specs.append(pl.BlockSpec((None, NUM_SUBLANES, bq), out_index_map))
    # Use actual (unpadded) seq lens with ceiling division.
    grid_width = (actual_kv_seq_len + bkv - 1) // bkv
    grid_height = (actual_q_seq_len + bq - 1) // bq
    grid = (num_q_heads, grid_height, grid_width)

    all_out = pl.pallas_call(
        functools.partial(
            _flash_attention_kernel,
            mask_value=DEFAULT_MASK_VALUE,
            grid_width=grid_width,
            bkv=bkv,
            bkv_compute=bkv_compute,
            head_dim_v=head_dim_v,
            kv_seq_len=actual_kv_seq_len,
            use_fixed_m=use_fixed_m,
            score_scale=score_scale,
            emit_residuals=emit_residuals,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=in_specs,
            out_specs=out_specs,
            grid=grid,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary", "arbitrary"),
            flags={"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
            vmem_limit_bytes=_splash_vmem_limit_bytes(),
        ),
        out_shape=out_shapes,
    )(mk, q, k, v)
    if emit_residuals:
        return tuple(all_out[first_out:])
    return all_out[first_out]


def _local_blocks(
    q_seq_len: int,
    kv_seq_len: int,
    block_q: int,
    block_kv: int,
    block_kv_compute: int,
) -> BlockSizes:
    """Clamps the requested blocks to one device-local call's extents.

    No physical pad: Mosaic masks partial edge blocks and the kernel slices
    the last sub-block itself (padding cost ~20 ms/step). Clamping keeps an
    oversized block from allocating a full tile; a block equal to the array
    dimension is legal regardless of 8/128 alignment.

    Args:
      q_seq_len: Unpadded query length.
      kv_seq_len: Unpadded key/value length.
      block_q: Requested query block.
      block_kv: Requested key/value block.
      block_kv_compute: Requested key/value compute block.

    Returns:
      The clamped block sizes.
    """
    return BlockSizes(
        block_q=min(block_q, q_seq_len),
        block_kv=min(block_kv, kv_seq_len),
        block_kv_compute=min(block_kv_compute, kv_seq_len),
    )


def flash_attention_bshd(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    scale: float | None,
    use_fixed_m: bool = True,
) -> jax.Array:
    """Device-local custom splash attention, normalized.

    Args:
      query: ``(B, seq_q, heads, dim)`` device-local.
      key: ``(B, seq_kv, kv_heads, dim)`` device-local; ``heads`` is a
        multiple of ``kv_heads``.
      value: ``(B, seq_kv, kv_heads, dim)`` device-local.
      scale: Softmax scale; ``None`` means ``1/sqrt(dim)``.
      use_fixed_m: Hybrid fixed-m softmax, used when K/V spans more than one
        block. ``key`` is passed uncentred; ``fixed_m_operands`` splits
        ``k = (k - mean(k)) + mean(k)`` in f32 to bound raw-key scores
        against ``FIXED_M_SAFE_BOUND`` without a second bf16 rounding.

    Returns:
      ``(B, seq_q, heads, dim)`` in ``query``'s dtype.
    """
    q_orig_len, num_heads, head_dim = query.shape[1:]
    kv_orig_len, num_kv_heads, head_dim_v = value.shape[1:]
    spec = detect_spec()
    fixed_tiles = use_fixed_m and kv_orig_len > spec.safe_kv_block
    bsizes = _local_blocks(
        q_orig_len,
        kv_orig_len,
        **autotune_block_sizes(
            q_orig_len,
            head_dim,
            2,
            spec,
            kv_orig_len,
            "fixedm" if fixed_tiles else "online",
        ),
    )
    use_fixed_m = use_fixed_m and kv_orig_len > bsizes.block_kv
    scale_factor = 1.0 / math.sqrt(query.shape[-1]) if scale is None else scale
    # scale and log2(e) (for the exp2-based softmax) multiply the f32 scores
    # in-kernel: pre-scaling q would round it to bf16 a second time.
    score_scale = scale_factor * LOG2_E
    q = query.astype(jnp.bfloat16)
    k = key.astype(jnp.bfloat16)
    v = value.astype(jnp.bfloat16)
    # When K/V spans multiple blocks (use_fixed_m=True), transposing to
    # (B, H, S, D) makes every repeated Q/K/V tile DMA contiguous and runs
    # fixed_m_operands on the faster seq-major axis; for single-block K/V,
    # column blocks on (B, S, H * D) avoid the transpose.
    use_column_heads = (
        head_dim % spec.num_lanes == 0
        and head_dim_v % spec.num_lanes == 0
        and not use_fixed_m
    )
    if not use_column_heads:
        q, k, v = (jnp.swapaxes(x, 1, 2) for x in (q, k, v))
    if use_fixed_m:
        mk_arr = fixed_m_operands(
            q.astype(jnp.float32) * score_scale,
            k,
            gate=FIXED_M_SAFE_BOUND,
            seq_axis=2,
        )
    else:
        mk_arr = jnp.zeros((2, 1), jnp.float32)  # unused placeholder
    if use_column_heads:
        column_heads = (num_heads, num_kv_heads)
        q, k, v = (x.reshape(*x.shape[:2], -1) for x in (q, k, v))
    else:
        column_heads = None

    def _kernel_3d(q_3d, k_3d, v_3d):
        # mk_arr is closed over, so it stays unmapped under the vmap —
        # matching the kernel's (2, heads) prefetch operand.
        return _splash_attention_forward(
            q_3d,
            k_3d,
            v_3d,
            mk_arr,
            bsizes,
            score_scale=score_scale,
            q_seq_len=q_orig_len,
            kv_seq_len=kv_orig_len,
            use_fixed_m=use_fixed_m,
            column_heads=column_heads,
        )

    out = jax.vmap(_kernel_3d, in_axes=(0, 0, 0), out_axes=0)(q, k, v)
    assert isinstance(out, jax.Array)
    # Output is (B, heads, dim, seq) — transpose back to (B, seq, heads, dim).
    return out.transpose(0, 3, 1, 2).astype(query.dtype)


RING_LSE_INIT = -1e30
ATTN_LSE_EPS_ENV = "VLLM_OMNI_TPU_ATTN_LSE_EPS"
# Floor of the fixed-m / LSE normalizer ``o / max(l, LSE_EPS)``. The fixed-m gate
# (FIXED_M_SAFE_BOUND) only guarantees ``l >= 2^-112``, so with the 1e-20
# (2^-66.4) default, rows whose ``l`` lands in between are divided by the floor
# instead of by ``l`` and come out too small. ``VLLM_OMNI_TPU_ATTN_LSE_EPS=1e-37``
# (2^-122.9, below the gate's guarantee) makes the normalization exact for every
# gate-passing row. The default stays 1e-20 so existing outputs are unchanged.
LSE_EPS = float(os.environ.get(ATTN_LSE_EPS_ENV, "1e-20"))


def _lse_eps() -> float:
    raw = os.environ.get(ATTN_LSE_EPS_ENV)
    if raw is not None and raw.strip() != "":
        return float(raw)
    return LSE_EPS


def partial_to_lse(
    o_unnorm: jax.Array,
    m: jax.Array,
    l: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Converts splash residuals (o_unnorm, m, l) to (o_norm, lse) in log2 space."""
    l_safe = jnp.maximum(l, _lse_eps())
    o_norm = jnp.where(l > 0.0, o_unnorm / l_safe, 0.0)
    lse = jnp.where(l > 0.0, m + jnp.log2(l_safe), RING_LSE_INIT)
    return o_norm, lse


def merge_partials(
    o_a: jax.Array,
    lse_a: jax.Array,
    o_b: jax.Array,
    lse_b: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Merges two partial attention outputs using log2-sum-exp."""
    lse_max = jnp.maximum(lse_a, lse_b)
    w_a = jnp.exp2(lse_a - lse_max)
    w_b = jnp.exp2(lse_b - lse_max)
    w_sum = jnp.maximum(w_a + w_b, _lse_eps())
    lse_new = lse_max + jnp.log2(w_sum)
    o_new = (w_a * o_a + w_b * o_b) / w_sum
    return o_new, lse_new


# Measured residual block-size overrides for TPU v7x ring attention steps.
_RING_MEASURED_BLOCK_OVERRIDES: dict[tuple[int, int, int], dict[str, int]] = {
    (7, 37800, 37800): {"block_q": 6400, "block_kv": 2048, "block_kv_compute": 2048},
    (7, 18900, 18900): {"block_q": 9472, "block_kv": 1024, "block_kv_compute": 1024},
    (7, 55800, 55800): {"block_q": 6400, "block_kv": 2048, "block_kv_compute": 2048},
}


def residual_flash_attention_bhsd(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Device-local unnormalized splash attention over ``(B, H, S, D)`` inputs.

    Scores are scaled by ``scale * log2(e)`` and accumulated in base-2
    exponentials (``p_unnorm = exp2(scores_log2 - m)``).

    Returns:
        Tuple ``(o_unnorm, m, l)`` of ``float32`` arrays:
        - ``o_unnorm``: ``(B, H, S_q, D_v)`` unnormalized attention output.
        - ``m``: ``(B, H, S_q, 1)`` row-wise max of log2-scaled scores.
        - ``l``: ``(B, H, S_q, 1)`` row-wise sum of ``exp2(scores_log2 - m)``.
    """
    _, _, q_orig_len, head_dim = query.shape
    _, _, kv_orig_len, _ = value.shape
    spec = detect_spec()
    override = _RING_MEASURED_BLOCK_OVERRIDES.get(
        (spec.generation, q_orig_len, kv_orig_len)
    )
    block_cfg = (
        override
        if override is not None
        else autotune_block_sizes(
            q_orig_len,
            head_dim,
            2,
            spec,
            kv_orig_len,
            "online",
        )
    )
    bsizes = _local_blocks(
        q_orig_len,
        kv_orig_len,
        **block_cfg,
    )
    scale_factor = 1.0 / math.sqrt(head_dim) if scale is None else scale
    score_scale = scale_factor * LOG2_E
    q = query.astype(jnp.bfloat16)
    k = key.astype(jnp.bfloat16)
    v = value.astype(jnp.bfloat16)
    mk_arr = jnp.zeros((2, 1), jnp.float32)

    def _kernel_3d(q_3d, k_3d, v_3d):
        return _splash_attention_forward(
            q_3d,
            k_3d,
            v_3d,
            mk_arr,
            bsizes,
            score_scale=score_scale,
            q_seq_len=q_orig_len,
            kv_seq_len=kv_orig_len,
            use_fixed_m=False,
            column_heads=None,
            emit_residuals=True,
        )

    o_un, m_raw, l_raw = jax.vmap(_kernel_3d, in_axes=(0, 0, 0), out_axes=0)(q, k, v)
    # Transpose o_un to (B, H, S, D) and take sublane 0 of m and l.
    o_un = jnp.swapaxes(o_un, -1, -2)
    m = jnp.swapaxes(m_raw[:, :, 0:1, :], -1, -2)
    l = jnp.swapaxes(l_raw[:, :, 0:1, :], -1, -2)
    return o_un, m, l


def residual_reference_bhsd(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Device-agnostic reference residual attention in log2 space."""
    head_dim = query.shape[-1]
    scale_factor = 1.0 / math.sqrt(head_dim) if scale is None else scale
    score_scale = scale_factor * LOG2_E
    q = query.astype(jnp.float32)
    k = key.astype(jnp.float32)
    v = value.astype(jnp.float32)
    q_heads_per_kv = q.shape[1] // k.shape[1]
    if q_heads_per_kv > 1:
        k = jnp.repeat(k, q_heads_per_kv, axis=1)
        v = jnp.repeat(v, q_heads_per_kv, axis=1)
    scores = (
        jnp.einsum("bhsd,bhkd->bhsk", q, k, precision=jax.lax.Precision.HIGHEST)
        * score_scale
    )
    m = jnp.max(scores, axis=-1, keepdims=True)
    p_unnorm = jnp.exp2(scores - m)
    l = jnp.sum(p_unnorm, axis=-1, keepdims=True)
    o_un = jnp.einsum(
        "bhsk,bhkd->bhsd", p_unnorm, v, precision=jax.lax.Precision.HIGHEST
    )
    return o_un, m, l


def ring_flash_attention_bhsd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    ring_axis: str = "ring",
    scale: float | None = None,
    residual_fn: Callable[..., tuple[jax.Array, jax.Array, jax.Array]] = (
        residual_flash_attention_bhsd
    ),
) -> jax.Array:
    """Ring attention over (B, H, S_local, D) with ppermute K/V rotation.

    Tests inject a CPU reference through ``residual_fn`` in place of the TPU
    Pallas kernel.
    """
    ring_size = lax.axis_size(ring_axis)
    b, h, s_q, _ = q.shape
    d_v = v.shape[-1]
    if ring_size == 1:
        o_un, m, l = residual_fn(q, k, v, scale=scale)
        o_norm, _ = partial_to_lse(o_un, m, l)
        return o_norm.astype(q.dtype)

    perm = [(i, (i + 1) % ring_size) for i in range(ring_size)]
    o_init = jnp.zeros((b, h, s_q, d_v), dtype=jnp.float32)
    lse_init = jnp.full((b, h, s_q, 1), RING_LSE_INIT, dtype=jnp.float32)

    def compute_and_merge(o_acc, lse_acc, k_cur, v_cur):
        o_un, m_part, l_part = residual_fn(q, k_cur, v_cur, scale=scale)
        o_part, lse_part = partial_to_lse(o_un, m_part, l_part)
        return merge_partials(o_acc, lse_acc, o_part, lse_part)

    def scan_body(carry, _):
        o_acc, lse_acc, k_cur, v_cur = carry
        o_acc, lse_acc = compute_and_merge(o_acc, lse_acc, k_cur, v_cur)
        k_next = lax.ppermute(k_cur, axis_name=ring_axis, perm=perm)
        v_next = lax.ppermute(v_cur, axis_name=ring_axis, perm=perm)
        return (o_acc, lse_acc, k_next, v_next), None

    (o_acc, lse_acc, k_last, v_last), _ = lax.scan(
        scan_body,
        (o_init, lse_init, k, v),
        None,
        length=ring_size - 1,
        unroll=True,
    )
    o_final, _ = compute_and_merge(o_acc, lse_acc, k_last, v_last)
    return o_final.astype(q.dtype)


def ring_ulysses_flash_attention_bshd(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    ring_axis: str = "ring",
    uly_axis: str | None = "uly",
    scale: float | None = None,
    residual_fn: Callable[..., tuple[jax.Array, jax.Array, jax.Array]] = (
        residual_flash_attention_bhsd
    ),
) -> jax.Array:
    """2D Ring-Ulysses attention over (B, S_local, H, D) inside shard_map.

    Tests inject a CPU reference through ``residual_fn`` in place of the TPU
    Pallas kernel.
    """
    use_uly = uly_axis is not None and lax.axis_size(uly_axis) > 1
    if use_uly:
        assert uly_axis is not None
        q = jnp.swapaxes(
            lax.all_to_all(query, uly_axis, split_axis=2, concat_axis=1, tiled=True),
            1,
            2,
        )
        k = jnp.swapaxes(
            lax.all_to_all(key, uly_axis, split_axis=2, concat_axis=1, tiled=True),
            1,
            2,
        )
        v = jnp.swapaxes(
            lax.all_to_all(value, uly_axis, split_axis=2, concat_axis=1, tiled=True),
            1,
            2,
        )
    else:
        q = jnp.swapaxes(query, 1, 2)
        k = jnp.swapaxes(key, 1, 2)
        v = jnp.swapaxes(value, 1, 2)
    out = ring_flash_attention_bhsd(
        q,
        k,
        v,
        ring_axis=ring_axis,
        scale=scale,
        residual_fn=residual_fn,
    )
    if use_uly:
        assert uly_axis is not None
        return lax.all_to_all(
            jnp.swapaxes(out, 1, 2), uly_axis, split_axis=1, concat_axis=2, tiled=True
        )
    return jnp.swapaxes(out, 1, 2)


ATTN_FAST_COMPILER_PARAMS_ENV = "VLLM_OMNI_TPU_ATTN_FAST_COMPILER_PARAMS"
ATTN_UNIFORM_FIXED_M_ENV = "VLLM_OMNI_TPU_ATTN_UNIFORM_FIXED_M"
ATTN_DISABLE_BOUNDS_CHECKS_ENV = "VLLM_OMNI_TPU_ATTN_DISABLE_BOUNDS_CHECKS"
ATTN_SKIP_DEVICE_BARRIER_ENV = "VLLM_OMNI_TPU_ATTN_SKIP_DEVICE_BARRIER"
ATTN_COST_ESTIMATE_ENV = "VLLM_OMNI_TPU_ATTN_COST_ESTIMATE"
ATTN_PRESCALE_ENV = "VLLM_OMNI_TPU_ATTN_PRESCALE"


def _resolve_compiler_flags(
    *,
    uniform_fixed_m: bool | None,
    disable_bounds_checks: bool | None,
    skip_device_barrier: bool | None,
    cost_estimate: bool | None,
) -> tuple[bool, bool, bool, bool]:
    fast_compiler = bool(env_bool(ATTN_FAST_COMPILER_PARAMS_ENV, False)())
    use_uniform = (
        bool(env_bool(ATTN_UNIFORM_FIXED_M_ENV, False)())
        if uniform_fixed_m is None
        else bool(uniform_fixed_m)
    )
    use_disable_bc = (
        (fast_compiler or bool(env_bool(ATTN_DISABLE_BOUNDS_CHECKS_ENV, False)()))
        if disable_bounds_checks is None
        else bool(disable_bounds_checks)
    )
    use_skip_barrier = (
        (fast_compiler or bool(env_bool(ATTN_SKIP_DEVICE_BARRIER_ENV, False)()))
        if skip_device_barrier is None
        else bool(skip_device_barrier)
    )
    use_cost_est = (
        bool(env_bool(ATTN_COST_ESTIMATE_ENV, False)())
        if cost_estimate is None
        else bool(cost_estimate)
    )
    return use_uniform, use_disable_bc, use_skip_barrier, use_cost_est


def _uly_split_plan(
    s_local: int,
    kv_seq_len: int | None,
    uly_size: int,
    head_dim: int,
    *,
    zero_q_pad: bool | None = None,
    block_q_override: int | None = None,
) -> tuple[BlockSizes, int, tuple[int, ...]] | None:
    """Returns ``(bsizes, full_tiles, tail_lens)`` if native Ulysses-split applies.

    Native Ulysses-split consumes ``Q/K/V`` directly in the ``(U * H_u, S_local, D)``
    layout produced by ``lax.all_to_all(..., split_axis=0, concat_axis=0)`` (zero
    SparseCore layout transposes) and emits ``(U * H_u, D, S_local)`` directly for
    the reverse ``all_to_all`` (zero output slicing / stacking).
    """
    if (
        uly_size < 2
        or s_local <= 0
        or s_local % 128 != 0
        or head_dim % NUM_SUBLANES != 0
    ):
        return None
    q_total = uly_size * s_local
    eff_kv = q_total if kv_seq_len is None else kv_seq_len
    if eff_kv <= 0 or eff_kv > q_total:
        return None
    spec = detect_spec()
    if eff_kv <= spec.safe_kv_block:
        return None
    block_cfg = autotune_block_sizes(
        q_total,
        head_dim,
        2,
        spec,
        eff_kv,
        "fixedm",
        zero_q_pad=zero_q_pad,
        block_q_override=block_q_override,
    )
    bsizes = _local_blocks(q_total, eff_kv, **block_cfg)
    if eff_kv <= bsizes.block_kv:
        return None
    if s_local % bsizes.block_q != 0:
        return None
    full_tiles = s_local // bsizes.block_kv
    if full_tiles < 1:
        return None
    s_main = full_tiles * bsizes.block_kv
    tail_lens: list[int] = []
    for u in range(uly_size):
        valid_u = max(0, min(s_local, eff_kv - u * s_local))
        if valid_u < s_main:
            return None
        tail_lens.append(valid_u - s_main)
    tot_tail = sum(tail_lens)
    if tot_tail > bsizes.block_kv:
        return None
    return bsizes, full_tiles, tuple(tail_lens)


def can_use_uly_split_residual(
    s_local: int,
    kv_seq_len: int | None,
    uly_size: int,
    head_dim: int,
    *,
    zero_q_pad: bool | None = None,
    block_q_override: int | None = None,
) -> bool:
    """Whether native Ulysses-split attention applies to this shape."""
    return (
        _uly_split_plan(
            s_local,
            kv_seq_len,
            uly_size,
            head_dim,
            zero_q_pad=zero_q_pad,
            block_q_override=block_q_override,
        )
        is not None
    )


def _encode_k_mean_hi_lo(k_mean: jax.Array) -> jax.Array:
    """Encodes ``(total_q_heads, D)`` f32 k_mean as ``(total_q_heads, 16, D)`` bf16.

    Stores ``k_hi = bf16(k_mean)`` in rows ``0:8`` and ``k_lo = bf16(k_mean - k_hi)``
    in rows ``8:16`` so in-kernel ``dot(k_hi, q) + dot(k_lo, q)`` recovers ~16-bit
    mantissa precision with zero ``(bq, D)`` f32 cast or ``(bq, 1) -> (1, bq)``
    transpose.
    """
    km32 = k_mean.astype(jnp.float32)
    k_hi = km32.astype(jnp.bfloat16)
    k_lo = (km32 - k_hi.astype(jnp.float32)).astype(jnp.bfloat16)
    hi_rep = jnp.broadcast_to(
        k_hi[:, None, :], (km32.shape[0], NUM_SUBLANES, km32.shape[1])
    )
    lo_rep = jnp.broadcast_to(
        k_lo[:, None, :], (km32.shape[0], NUM_SUBLANES, km32.shape[1])
    )
    return jnp.concatenate([hi_rep, lo_rep], axis=1)


def _splash_attention_uly_split_forward(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mk: jax.Array,
    bsizes: BlockSizes,
    *,
    uly_size: int,
    full_tiles: int,
    tail_lens: tuple[int, ...],
    score_scale: float,
    uniform_fixed_m: bool,
    o_init: jax.Array | None = None,
    m_init: jax.Array | None = None,
    l_init: jax.Array | None = None,
    emit_norm_dtype: Any | None = None,
    bkv_compute_fixed: int | None = None,
    bkv_compute_online: int | None = None,
    k_mean: jax.Array | None = None,
    disable_bounds_checks: bool | None = None,
    skip_device_barrier: bool | None = None,
    interpret: Any = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """5D-grid native Ulysses-split splash kernel over ``(U * H_u, S_local, D)``."""
    if (o_init is None) != (l_init is None):
        raise ValueError("o_init and l_init must either both be set or both be None")
    has_init = o_init is not None and l_init is not None
    if has_init and not uniform_fixed_m and m_init is None:
        raise ValueError(
            "m_init is required when o_init/l_init and uniform_fixed_m=False"
        )
    emit_norm = emit_norm_dtype is not None

    total_q_heads, s_local, head_dim_qk = q.shape
    total_kv_heads, _, head_dim_v = v.shape
    num_q_heads = total_q_heads // uly_size
    num_kv_heads = total_kv_heads // uly_size
    q_heads_per_kv_head = num_q_heads // num_kv_heads
    bq, bkv, bkv_compute = bsizes.block_q, bsizes.block_kv, bsizes.block_kv_compute
    eff_bkv_fixed = bkv_compute if bkv_compute_fixed is None else int(bkv_compute_fixed)
    eff_bkv_online = (
        bkv_compute if bkv_compute_online is None else int(bkv_compute_online)
    )
    if bkv % eff_bkv_fixed != 0 or bkv % eff_bkv_online != 0:
        raise ValueError(
            f"bkv={bkv} must be divisible by eff_bkv_fixed={eff_bkv_fixed} and "
            f"eff_bkv_online={eff_bkv_online}"
        )
    has_k_mean = k_mean is not None
    km_encoded = _encode_k_mean_hi_lo(k_mean) if k_mean is not None else None
    q_tiles = s_local // bq
    s_main = full_tiles * bkv
    tot_tail = sum(tail_lens)

    _, eff_disable_bc, eff_skip_barrier, _ = _resolve_compiler_flags(
        uniform_fixed_m=uniform_fixed_m,
        disable_bounds_checks=disable_bounds_checks,
        skip_device_barrier=skip_device_barrier,
        cost_estimate=False,
    )

    has_tail = tot_tail > 0
    pad_tail = (
        ((tot_tail + NUM_SUBLANES - 1) // NUM_SUBLANES) * NUM_SUBLANES
        if has_tail
        else 0
    )
    if has_tail:
        k_tail_parts = [
            k[u * num_kv_heads : (u + 1) * num_kv_heads, s_main : s_main + tl, :]
            for u, tl in enumerate(tail_lens)
            if tl > 0
        ]
        v_tail_parts = [
            v[u * num_kv_heads : (u + 1) * num_kv_heads, s_main : s_main + tl, :]
            for u, tl in enumerate(tail_lens)
            if tl > 0
        ]
        k_tail = jnp.concatenate(k_tail_parts, axis=1)
        v_tail = jnp.concatenate(v_tail_parts, axis=1)
        if pad_tail > tot_tail:
            k_tail = jnp.pad(k_tail, ((0, 0), (0, pad_tail - tot_tail), (0, 0)))
            v_tail = jnp.pad(v_tail, ((0, 0), (0, pad_tail - tot_tail), (0, 0)))
    else:
        k_tail = None
        v_tail = None

    skip_m = uniform_fixed_m

    def _kern(mk_ref, q_ref, k_ref, v_ref, *refs):
        float32 = jnp.float32
        sv_dims = (((0,), (0,)), ((), ()))
        idx = 0
        if has_tail:
            kt_ref, vt_ref = refs[idx], refs[idx + 1]
            idx += 2
        else:
            kt_ref = vt_ref = None
        if has_init:
            oi_ref = refs[idx]
            idx += 1
            if m_init is not None:
                mi_ref = refs[idx]
                idx += 1
            else:
                mi_ref = None
            li_ref = refs[idx]
            idx += 1
        else:
            oi_ref = mi_ref = li_ref = None
        if has_k_mean:
            km_ref = refs[idx]
            idx += 1
        else:
            km_ref = None
        if emit_norm:
            m_sc = None if uniform_fixed_m else refs[idx]
            if not uniform_fixed_m:
                idx += 1
            l_sc, o_sc, o_out = refs[idx : idx + 3]
            m_out = None
            l_out = None
        elif skip_m:
            m_sc = None
            l_sc, o_sc, o_out, l_out = refs[idx : idx + 4]
            m_out = None
        else:
            m_sc, l_sc, o_sc, o_out, m_out, l_out = refs[idx : idx + 6]

        h = pl.program_id(0)
        uk = pl.program_id(3)
        j = pl.program_id(4)
        is_fixed = True if uniform_fixed_m else (mk_ref[1, h] > 0.5)

        @pl.when((uk == 0) & (j == 0))
        def init():
            if has_init:
                assert oi_ref is not None and li_ref is not None
                o_sc[...] = oi_ref[...]
                l_sc[...] = li_ref[...]
                if m_sc is not None:
                    assert mi_ref is not None
                    m_sc[...] = mi_ref[...]
            else:
                o_sc[...] = jnp.zeros_like(o_sc)
                l_sc[...] = jnp.zeros_like(l_sc)
                if m_sc is not None:

                    @pl.when(is_fixed)
                    def init_fixed():
                        m_sc[...] = jnp.full_like(m_sc, mk_ref[0, h] - FIXED_M_RECENTER)

                    @pl.when(jnp.logical_not(is_fixed))
                    def init_online():
                        m_sc[...] = jnp.full_like(m_sc, DEFAULT_MASK_VALUE)

        def _upd(k_chunk, v_chunk, *, fixed: bool, valid_len: int | None = None):
            q_tile = q_ref[...]
            if valid_len is not None:
                v_mask = lax.broadcasted_iota(jnp.int32, v_chunk.shape, 0) < valid_len
                v_chunk = jnp.where(v_mask, v_chunk, 0)
            qk = lax.dot_general(
                k_chunk, q_tile, NT_DIM_NUMBERS, preferred_element_type=float32
            )
            qk_scaled = qk if score_scale == 1.0 else qk * score_scale
            if fixed:
                m_eff: Any = mk_ref[0, h] - FIXED_M_RECENTER
                if km_ref is not None:
                    k_hi = km_ref[0:NUM_SUBLANES, :]
                    k_lo = km_ref[NUM_SUBLANES : 2 * NUM_SUBLANES, :]
                    q_shift = (
                        lax.dot_general(
                            k_hi,
                            q_tile,
                            NT_DIM_NUMBERS,
                            preferred_element_type=float32,
                        )
                        + lax.dot_general(
                            k_lo,
                            q_tile,
                            NT_DIM_NUMBERS,
                            preferred_element_type=float32,
                        )
                    )[0:1, :]
                    m_eff = m_eff + q_shift
                logits = qk_scaled - m_eff
                if valid_len is not None:
                    qk_mask = (
                        lax.broadcasted_iota(jnp.int32, logits.shape, 0) < valid_len
                    )
                    logits = jnp.where(qk_mask, logits, DEFAULT_MASK_VALUE)
                s_curr = _exp2(logits)
                s_cast = s_curr.astype(jnp.bfloat16)
                l_sc[...] = l_sc[...] + s_curr.sum(axis=0, keepdims=True).astype(
                    float32
                )
                o_sc[:] = o_sc[:] + lax.dot_general(
                    v_chunk, s_cast, sv_dims, preferred_element_type=float32
                )
                return
            assert m_sc is not None
            if valid_len is not None:
                qk_mask = (
                    lax.broadcasted_iota(jnp.int32, qk_scaled.shape, 0) < valid_len
                )
                qk_scaled = jnp.where(qk_mask, qk_scaled, DEFAULT_MASK_VALUE)
            m_prev, l_prev = m_sc[...], l_sc[...]
            m_next = jnp.maximum(m_prev, qk_scaled.max(axis=0)[None, :])
            s_curr = _exp2(qk_scaled - m_next[0:1])
            s_cast = s_curr.astype(jnp.bfloat16)
            l_curr = s_curr.sum(axis=0, keepdims=True)
            alpha = jnp.exp2(m_prev - m_next)
            o_curr = lax.dot_general(
                v_chunk, s_cast, sv_dims, preferred_element_type=float32
            )
            o_sc[:] = alpha[0:1, ...] * o_sc[:] + o_curr
            m_sc[...], l_sc[...] = m_next, l_curr + alpha * l_prev

        def _run_main(fixed: bool):
            step_bkv = eff_bkv_fixed if fixed else eff_bkv_online
            for k_idx in range(bkv // step_bkv):
                sk = pl.ds(k_idx * step_bkv, step_bkv)
                _upd(k_ref[sk, :], v_ref[sk, :], fixed=fixed)

        if uniform_fixed_m:
            _run_main(True)
        else:

            @pl.when(is_fixed)
            def body_fixed():
                _run_main(True)

            @pl.when(jnp.logical_not(is_fixed))
            def body_online():
                _run_main(False)

        def _run_tail(fixed: bool):
            assert kt_ref is not None and vt_ref is not None
            step_bkv = eff_bkv_fixed if fixed else eff_bkv_online
            full_t = tot_tail // step_bkv
            rem_t = tot_tail % step_bkv
            for t_idx in range(full_t):
                sk = pl.ds(t_idx * step_bkv, step_bkv)
                _upd(kt_ref[sk, :], vt_ref[sk, :], fixed=fixed)
            if rem_t > 0:
                start = full_t * step_bkv
                if rem_t % NUM_SUBLANES == 0:
                    sk = pl.ds(start, rem_t)
                    _upd(kt_ref[sk, :], vt_ref[sk, :], fixed=fixed)
                else:
                    aligned_rem = pad_tail - start
                    sk = pl.ds(start, aligned_rem)
                    _upd(
                        kt_ref[sk, :],
                        vt_ref[sk, :],
                        fixed=fixed,
                        valid_len=rem_t,
                    )

        @pl.when((uk == uly_size - 1) & (j == full_tiles - 1))
        def end():
            if has_tail:
                if uniform_fixed_m:
                    _run_tail(True)
                else:

                    @pl.when(is_fixed)
                    def tail_fixed():
                        _run_tail(True)

                    @pl.when(jnp.logical_not(is_fixed))
                    def tail_online():
                        _run_tail(False)

            if emit_norm:
                o_tot = o_sc[...]
                l_tot = l_sc[...]
                l_safe = jnp.maximum(l_tot, _lse_eps())
                inv_l = 1.0 / l_safe
                o_norm = jnp.where(l_tot[0:1, :] > 0.0, o_tot * inv_l[0:1, :], 0.0)
                o_out[...] = o_norm.astype(emit_norm_dtype)
            else:
                o_out[...] = o_sc[...]
                if m_out is not None and m_sc is not None:
                    m_out[...] = m_sc[...]
                assert l_out is not None
                l_out[...] = l_sc[...]

    in_specs = [
        pl.BlockSpec(
            (None, bq, head_dim_qk),
            lambda h, uq, i, uk, j, *_: (uq * num_q_heads + h, i, 0),
        ),
        pl.BlockSpec(
            (None, bkv, head_dim_qk),
            lambda h, uq, i, uk, j, *_: (
                uk * num_kv_heads + (h // q_heads_per_kv_head),
                j,
                0,
            ),
        ),
        pl.BlockSpec(
            (None, bkv, head_dim_v),
            lambda h, uq, i, uk, j, *_: (
                uk * num_kv_heads + (h // q_heads_per_kv_head),
                j,
                0,
            ),
        ),
    ]
    call_args: list[Any] = [mk, q, k, v]
    if has_tail:
        in_specs.extend(
            [
                pl.BlockSpec(
                    (None, pad_tail, head_dim_qk),
                    lambda h, uq, i, uk, j, *_: (h // q_heads_per_kv_head, 0, 0),
                ),
                pl.BlockSpec(
                    (None, pad_tail, head_dim_v),
                    lambda h, uq, i, uk, j, *_: (h // q_heads_per_kv_head, 0, 0),
                ),
            ]
        )
        call_args.extend([k_tail, v_tail])

    def out_map(h, uq, i, uk, j, *_):
        return (uq * num_q_heads + h, 0, i)

    if has_init:
        in_specs.append(pl.BlockSpec((None, head_dim_v, bq), out_map))
        call_args.append(o_init)
        if m_init is not None:
            in_specs.append(pl.BlockSpec((None, NUM_SUBLANES, bq), out_map))
            call_args.append(m_init)
        in_specs.append(pl.BlockSpec((None, NUM_SUBLANES, bq), out_map))
        call_args.append(l_init)

    if km_encoded is not None:
        in_specs.append(
            pl.BlockSpec(
                (None, 2 * NUM_SUBLANES, head_dim_qk),
                lambda h, uq, i, uk, j, *_: (uq * num_q_heads + h, 0, 0),
            )
        )
        call_args.append(km_encoded)

    if emit_norm:
        if uniform_fixed_m:
            out_shapes = [
                jax.ShapeDtypeStruct((NUM_SUBLANES, bq), jnp.float32),
                jax.ShapeDtypeStruct((head_dim_v, bq), jnp.float32),
                jax.ShapeDtypeStruct(
                    (total_q_heads, head_dim_v, s_local), emit_norm_dtype
                ),
            ]
            out_specs = [
                pl.BlockSpec((NUM_SUBLANES, bq), lambda *_: (0, 0)),
                pl.BlockSpec((head_dim_v, bq), lambda *_: (0, 0)),
                pl.BlockSpec((None, head_dim_v, bq), out_map),
            ]
        else:
            out_shapes = [
                jax.ShapeDtypeStruct((NUM_SUBLANES, bq), jnp.float32),
                jax.ShapeDtypeStruct((NUM_SUBLANES, bq), jnp.float32),
                jax.ShapeDtypeStruct((head_dim_v, bq), jnp.float32),
                jax.ShapeDtypeStruct(
                    (total_q_heads, head_dim_v, s_local), emit_norm_dtype
                ),
            ]
            out_specs = [
                pl.BlockSpec((NUM_SUBLANES, bq), lambda *_: (0, 0)),
                pl.BlockSpec((NUM_SUBLANES, bq), lambda *_: (0, 0)),
                pl.BlockSpec((head_dim_v, bq), lambda *_: (0, 0)),
                pl.BlockSpec((None, head_dim_v, bq), out_map),
            ]
    elif skip_m:
        out_shapes = [
            jax.ShapeDtypeStruct((NUM_SUBLANES, bq), jnp.float32),
            jax.ShapeDtypeStruct((head_dim_v, bq), jnp.float32),
            jax.ShapeDtypeStruct((total_q_heads, head_dim_v, s_local), jnp.float32),
            jax.ShapeDtypeStruct((total_q_heads, NUM_SUBLANES, s_local), jnp.float32),
        ]
        out_specs = [
            pl.BlockSpec((NUM_SUBLANES, bq), lambda *_: (0, 0)),
            pl.BlockSpec((head_dim_v, bq), lambda *_: (0, 0)),
            pl.BlockSpec((None, head_dim_v, bq), out_map),
            pl.BlockSpec((None, NUM_SUBLANES, bq), out_map),
        ]
    else:
        out_shapes = [
            jax.ShapeDtypeStruct((NUM_SUBLANES, bq), jnp.float32),
            jax.ShapeDtypeStruct((NUM_SUBLANES, bq), jnp.float32),
            jax.ShapeDtypeStruct((head_dim_v, bq), jnp.float32),
            jax.ShapeDtypeStruct((total_q_heads, head_dim_v, s_local), jnp.float32),
            jax.ShapeDtypeStruct((total_q_heads, NUM_SUBLANES, s_local), jnp.float32),
            jax.ShapeDtypeStruct((total_q_heads, NUM_SUBLANES, s_local), jnp.float32),
        ]
        out_specs = [
            pl.BlockSpec((NUM_SUBLANES, bq), lambda *_: (0, 0)),
            pl.BlockSpec((NUM_SUBLANES, bq), lambda *_: (0, 0)),
            pl.BlockSpec((head_dim_v, bq), lambda *_: (0, 0)),
            pl.BlockSpec((None, head_dim_v, bq), out_map),
            pl.BlockSpec((None, NUM_SUBLANES, bq), out_map),
            pl.BlockSpec((None, NUM_SUBLANES, bq), out_map),
        ]

    compiler_kwargs: dict[str, Any] = {
        "dimension_semantics": (
            "parallel",
            "arbitrary",
            "arbitrary",
            "arbitrary",
            "arbitrary",
        ),
        "flags": {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
        "vmem_limit_bytes": _splash_vmem_limit_bytes(),
    }
    if eff_disable_bc and s_local % NUM_SUBLANES == 0:
        compiler_kwargs["disable_bounds_checks"] = True
    if eff_skip_barrier:
        compiler_kwargs["skip_device_barrier"] = True

    pallas_kwargs: dict[str, Any] = {
        "grid_spec": pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=in_specs,
            out_specs=out_specs,
            grid=(num_q_heads, uly_size, q_tiles, uly_size, full_tiles),
        ),
        "compiler_params": pltpu.CompilerParams(**compiler_kwargs),
        "out_shape": out_shapes,
    }
    if interpret:
        pallas_kwargs["interpret"] = interpret

    all_out = pl.pallas_call(_kern, **pallas_kwargs)(*call_args)
    if emit_norm:
        o_raw = all_out[2 if uniform_fixed_m else 3]
        return o_raw, o_raw, o_raw
    if skip_m:
        o_raw, l_raw = all_out[2], all_out[3]
        return o_raw, l_raw, l_raw
    return all_out[3], all_out[4], all_out[5]


def residual_flash_attention_uly_split_bhsd(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    uly_size: int,
    mk: jax.Array,
    scale: float | None = None,
    kv_seq_len: int | None = None,
    uniform_fixed_m: bool = True,
    qk_prescaled: bool | None = None,
    o_init: jax.Array | None = None,
    m_init: jax.Array | None = None,
    l_init: jax.Array | None = None,
    emit_norm_dtype: Any | None = None,
    raw_l: bool = False,
    disable_bounds_checks: bool | None = None,
    skip_device_barrier: bool | None = None,
    zero_q_pad: bool | None = None,
    block_q_override: int | None = None,
    block_kv_override: int | None = None,
    bkv_compute_fixed: int | None = None,
    bkv_compute_online: int | None = None,
    k_mean: jax.Array | None = None,
    interpret: Any = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Device-local native Ulysses-split splash attention.

    Consumes ``(B, U * H_u, S_local, D)`` directly from ``all_to_all(split=0,
    concat=0)`` and returns ``(o_un, m, l)`` in ``(B, U * H_u, D|1, S_local)``
    with ``S_local`` minor for zero-transpose reverse ``all_to_all``.

    When ``emit_norm_dtype`` is provided, optional ``(o_init, m_init, l_init)``
    from prior ring hops are carried into VMEM and normalized directly into
    ``emit_norm_dtype`` with no extra HBM pass. When ``raw_l=True`` (and
    ``emit_norm_dtype is None``), ``m`` and ``l`` keep their un-sliced
    ``(B, U * H_u, NUM_SUBLANES, S_local)`` shapes for direct handoff as
    ``m_init`` / ``l_init`` to the next ring hop.
    """
    _, _, s_local, head_dim = query.shape
    plan = _uly_split_plan(
        s_local,
        kv_seq_len,
        uly_size,
        head_dim,
        zero_q_pad=zero_q_pad,
        block_q_override=block_q_override,
    )
    if plan is None:
        raise ValueError(
            f"residual_flash_attention_uly_split_bhsd unsupported for "
            f"s_local={s_local}, kv_seq_len={kv_seq_len}, uly_size={uly_size}, "
            f"head_dim={head_dim}"
        )
    bsizes, full_tiles, tail_lens = plan
    if (
        block_kv_override is not None
        and block_kv_override > 0
        and block_kv_override != bsizes.block_kv
        and block_kv_override % 128 == 0
    ):
        new_full = s_local // block_kv_override
        if new_full >= 1:
            new_s_main = new_full * block_kv_override
            eff_kv_len = uly_size * s_local if kv_seq_len is None else kv_seq_len
            new_tails: list[int] = []
            valid_override = True
            for u in range(uly_size):
                valid_u = max(0, min(s_local, eff_kv_len - u * s_local))
                if valid_u < new_s_main:
                    valid_override = False
                    break
                new_tails.append(valid_u - new_s_main)
            if valid_override and sum(new_tails) <= block_kv_override:
                bsizes = BlockSizes(
                    bsizes.block_q, block_kv_override, bsizes.block_kv_compute
                )
                full_tiles = new_full
                tail_lens = tuple(new_tails)

    use_prescale = (
        bool(env_bool(ATTN_PRESCALE_ENV, False)())
        if qk_prescaled is None
        else bool(qk_prescaled)
    )
    if use_prescale:
        score_scale = 1.0
    else:
        scale_factor = 1.0 / math.sqrt(head_dim) if scale is None else scale
        score_scale = scale_factor * LOG2_E

    q = query.astype(jnp.bfloat16)
    k = key.astype(jnp.bfloat16)
    v = value.astype(jnp.bfloat16)

    if o_init is not None or l_init is not None:
        if o_init is None or l_init is None:
            raise ValueError("o_init and l_init must either both be set or both None")
        if not uniform_fixed_m and m_init is None:
            raise ValueError(
                "m_init is required when o_init/l_init and uniform_fixed_m=False"
            )

        if m_init is not None:

            def _kernel_3d_init_m(q_3d, k_3d, v_3d, oi_3d, mi_3d, li_3d):
                return _splash_attention_uly_split_forward(
                    q_3d,
                    k_3d,
                    v_3d,
                    mk,
                    bsizes,
                    uly_size=uly_size,
                    full_tiles=full_tiles,
                    tail_lens=tail_lens,
                    score_scale=score_scale,
                    uniform_fixed_m=uniform_fixed_m,
                    o_init=oi_3d,
                    m_init=mi_3d,
                    l_init=li_3d,
                    emit_norm_dtype=emit_norm_dtype,
                    bkv_compute_fixed=bkv_compute_fixed,
                    bkv_compute_online=bkv_compute_online,
                    k_mean=k_mean,
                    disable_bounds_checks=disable_bounds_checks,
                    skip_device_barrier=skip_device_barrier,
                    interpret=interpret,
                )

            o_raw, m_raw, l_raw = jax.vmap(
                _kernel_3d_init_m, in_axes=(0, 0, 0, 0, 0, 0), out_axes=0
            )(q, k, v, o_init, m_init, l_init)
        else:

            def _kernel_3d_init(q_3d, k_3d, v_3d, oi_3d, li_3d):
                return _splash_attention_uly_split_forward(
                    q_3d,
                    k_3d,
                    v_3d,
                    mk,
                    bsizes,
                    uly_size=uly_size,
                    full_tiles=full_tiles,
                    tail_lens=tail_lens,
                    score_scale=score_scale,
                    uniform_fixed_m=uniform_fixed_m,
                    o_init=oi_3d,
                    l_init=li_3d,
                    emit_norm_dtype=emit_norm_dtype,
                    bkv_compute_fixed=bkv_compute_fixed,
                    bkv_compute_online=bkv_compute_online,
                    k_mean=k_mean,
                    disable_bounds_checks=disable_bounds_checks,
                    skip_device_barrier=skip_device_barrier,
                    interpret=interpret,
                )

            o_raw, m_raw, l_raw = jax.vmap(
                _kernel_3d_init, in_axes=(0, 0, 0, 0, 0), out_axes=0
            )(q, k, v, o_init, l_init)
    else:

        def _kernel_3d(q_3d, k_3d, v_3d):
            return _splash_attention_uly_split_forward(
                q_3d,
                k_3d,
                v_3d,
                mk,
                bsizes,
                uly_size=uly_size,
                full_tiles=full_tiles,
                tail_lens=tail_lens,
                score_scale=score_scale,
                uniform_fixed_m=uniform_fixed_m,
                emit_norm_dtype=emit_norm_dtype,
                bkv_compute_fixed=bkv_compute_fixed,
                bkv_compute_online=bkv_compute_online,
                k_mean=k_mean,
                disable_bounds_checks=disable_bounds_checks,
                skip_device_barrier=skip_device_barrier,
                interpret=interpret,
            )

        o_raw, m_raw, l_raw = jax.vmap(_kernel_3d, in_axes=(0, 0, 0), out_axes=0)(
            q, k, v
        )

    if emit_norm_dtype is not None:
        return o_raw, m_raw, l_raw
    if raw_l:
        return o_raw, m_raw, l_raw
    return o_raw, m_raw[:, :, 0:1, :], l_raw[:, :, 0:1, :]
