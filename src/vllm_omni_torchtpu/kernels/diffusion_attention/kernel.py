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
# ruff: noqa: E741
"""Custom Pallas flash attention kernel for TPU with switchable G5 variants.

Baseline behavior (all ``VLLM_OMNI_TPU_ATTN_*`` switches unset) matches
``vllm_torchtpu.kernels.diffusion_attention.kernel`` exactly.

Opt-in G5 environment switches (all off by default):
- ``VLLM_OMNI_TPU_ATTN_UNIFORM_FIXED_M=1``: compile a branch-free fixed-m
  kernel (including the ragged last KV block) dispatched via ``jax.lax.cond``
  with a clean single-body online fallback.
- ``VLLM_OMNI_TPU_ATTN_DISABLE_BOUNDS_CHECKS=1``: set
  ``disable_bounds_checks=True`` on ``pltpu.CompilerParams`` when sequence
  lengths are ``NUM_SUBLANES``-aligned.
- ``VLLM_OMNI_TPU_ATTN_SKIP_DEVICE_BARRIER=1``: set
  ``skip_device_barrier=True`` on ``pltpu.CompilerParams``.
- ``VLLM_OMNI_TPU_ATTN_FAST_COMPILER_PARAMS=1``: enables both compiler flags.
- ``VLLM_OMNI_TPU_ATTN_PRESCALE=1``: treat ``(query, key)`` as already scaled by
  ``scale * LOG2_E`` so ``fixed_m_operands`` and the hot loop drop score scaling.
- ``VLLM_OMNI_TPU_ATTN_COST_ESTIMATE=1``: attach ``pl.CostEstimate`` to the
  Pallas call for XLA scheduler accounting.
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

from vllm_omni_torchtpu.kernels.diffusion_attention.block_sizes import (
    autotune_block_sizes,
    detect_spec,
)

DEFAULT_MASK_VALUE = -0.7 * float(np.finfo(np.dtype("float32")).max)
NUM_SUBLANES = 8
NT_DIM_NUMBERS = (((1,), (1,)), ((), ()))

LOG2_E = 1.44269504
FIXED_M_RECENTER = 88.0
FIXED_M_SAFE_BOUND = 200.0

RING_LSE_INIT = -1e30
# Floor of the fixed-m / LSE normalizer ``o / max(l, LSE_EPS)``. The fixed-m gate
# (FIXED_M_SAFE_BOUND) only guarantees ``l >= 2^-112``, so with the 1e-20
# (2^-66.4) default, rows whose ``l`` lands in between are divided by the floor
# instead of by ``l`` and come out too small. ``VLLM_OMNI_TPU_ATTN_LSE_EPS=1e-37``
# (2^-122.9, below the gate's guarantee) makes the normalization exact for every
# gate-passing row. The default stays 1e-20 so existing outputs are unchanged.
LSE_EPS = float(os.environ.get("VLLM_OMNI_TPU_ATTN_LSE_EPS", "1e-20"))

ATTN_UNIFORM_FIXED_M_ENV = "VLLM_OMNI_TPU_ATTN_UNIFORM_FIXED_M"
ATTN_DISABLE_BOUNDS_CHECKS_ENV = "VLLM_OMNI_TPU_ATTN_DISABLE_BOUNDS_CHECKS"
ATTN_SKIP_DEVICE_BARRIER_ENV = "VLLM_OMNI_TPU_ATTN_SKIP_DEVICE_BARRIER"
ATTN_FAST_COMPILER_PARAMS_ENV = "VLLM_OMNI_TPU_ATTN_FAST_COMPILER_PARAMS"
ATTN_PRESCALE_ENV = "VLLM_OMNI_TPU_ATTN_PRESCALE"
ATTN_COST_ESTIMATE_ENV = "VLLM_OMNI_TPU_ATTN_COST_ESTIMATE"


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _slice_seq(x: jax.Array, seq_axis: int, length: int | None) -> jax.Array:
    if length is None or length >= x.shape[seq_axis]:
        return x
    return lax.slice_in_dim(x, 0, length, axis=seq_axis)


def max_row_norm_per_head(x: jax.Array, *, seq_axis: int = 2) -> jax.Array:
    """Max L2 row norm per head over ``(B, seq)``."""
    return jnp.sqrt((x.astype(jnp.float32) ** 2).sum(axis=-1)).max(axis=(0, seq_axis))


def fixed_m_operands(
    query_scaled: jax.Array,
    key: jax.Array,
    *,
    gate: float,
    seq_axis: int = 2,
    q_seq_len: int | None = None,
    kv_seq_len: int | None = None,
) -> jax.Array:
    """Builds the ``(2, heads)`` fixed-m scalar-prefetch operand."""
    q_eff = _slice_seq(query_scaled, seq_axis, q_seq_len)
    k_eff = _slice_seq(key, seq_axis, kv_seq_len)
    k32 = k_eff.astype(jnp.float32)
    k_mean = k32.mean(axis=seq_axis, keepdims=True)
    qn_max = max_row_norm_per_head(q_eff, seq_axis=seq_axis)
    kn_cent_max = max_row_norm_per_head(k32 - k_mean, seq_axis=seq_axis)
    kn_mean_norm = jnp.sqrt((k_mean**2).sum(axis=-1)).max(axis=(0, seq_axis))
    rep = qn_max.shape[0] // kn_cent_max.shape[0]
    kn_cent_max = jnp.repeat(kn_cent_max, rep)
    kn_mean_norm = jnp.repeat(kn_mean_norm, rep)
    m_bound = qn_max * (kn_cent_max + kn_mean_norm)
    gate_bound = qn_max * (kn_cent_max + 2.0 * kn_mean_norm)
    return jnp.stack([jnp.ceil(m_bound), (gate_bound <= gate).astype(jnp.float32)])


@functools.cache
def _splash_vmem_limit_bytes() -> int:
    """Mosaic scoped-VMEM ceiling per pallas_call, adapted to the device."""
    return detect_spec().vmem_bytes


def _exp2(x: jax.Array) -> jax.Array:
    return jnp.exp2(x)


class BlockSizes:
    """Pallas grid tiling for one splash-attention call."""

    __slots__ = ("block_q", "block_kv", "block_kv_compute")

    def __init__(
        self, block_q: int, block_kv: int, block_kv_compute: int | None = None
    ):
        self.block_q = block_q
        self.block_kv = block_kv
        self.block_kv_compute = (
            block_kv_compute if block_kv_compute is not None else block_kv
        )


def _attention_cost_estimate(
    num_heads: int,
    q_len: int,
    kv_len: int,
    head_dim_qk: int,
    head_dim_v: int,
    bytes_accessed: int,
) -> pl.CostEstimate:
    scores = num_heads * q_len * kv_len
    flops = 2 * scores * (head_dim_qk + head_dim_v)
    return pl.CostEstimate(
        flops=int(flops),
        transcendentals=int(scores),
        bytes_accessed=int(bytes_accessed),
    )


def _flash_attention_kernel(
    mk_ref: Any,
    q_ref: Any,
    k_ref: Any,
    v_ref: Any,
    *refs: Any,
    mask_value: float,
    grid_width: int,
    bkv: int,
    bkv_compute: int,
    head_dim_v: int,
    kv_seq_len: int,
    use_fixed_m: bool,
    uniform_fixed_m: bool,
    score_scale: float,
    emit_residuals: bool = False,
) -> None:
    """Flash attention body over one ``(h, i, j)`` Pallas grid cell.

    When ``uniform_fixed_m=True`` and ``use_fixed_m=True``, only the fixed-m
    body is traced (both for main blocks and for the ragged final KV block),
    eliminating online-softmax instructions and multi-branch register pressure.
    """
    float32 = jnp.float32
    m_scratch_ref, l_scratch_ref, o_scratch_ref, *out_refs = refs
    _, rem = divmod(head_dim_v, NUM_SUBLANES)
    if rem != 0:
        raise NotImplementedError(
            f"{head_dim_v=} should be a multiple of {NUM_SUBLANES}"
        )
    sv_dims = (((0,), (0,)), ((), ()))
    h = pl.program_id(0)
    j = pl.program_id(2)

    fixed_only = use_fixed_m and uniform_fixed_m
    is_fixed = (mk_ref[1, h] > 0.5) if (use_fixed_m and not fixed_only) else False

    @pl.when(j == 0)
    def init():
        o_scratch_ref[...] = jnp.zeros_like(o_scratch_ref)
        l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)
        if fixed_only:
            m_scratch_ref[...] = jnp.full_like(
                m_scratch_ref, mk_ref[0, h] - FIXED_M_RECENTER
            )
            return
        if use_fixed_m:

            @pl.when(is_fixed)
            def init_fixed():
                m_scratch_ref[...] = jnp.full_like(
                    m_scratch_ref, mk_ref[0, h] - FIXED_M_RECENTER
                )

            @pl.when(jnp.logical_not(is_fixed))
            def init_online():
                m_scratch_ref[...] = jnp.full_like(m_scratch_ref, mask_value)

            return
        m_scratch_ref[...] = jnp.full_like(m_scratch_ref, mask_value)

    def _update(slice_k, fixed: bool, slice_k_len: int | None = None):
        q = q_ref[...]
        k_chunk = k_ref[slice_k, :]
        v_chunk = v_ref[slice_k, :]
        if slice_k_len is not None:
            v_mask = lax.broadcasted_iota(jnp.int32, v_chunk.shape, 0) < slice_k_len
            v_chunk = jnp.where(v_mask, v_chunk, 0)

        qk = lax.dot_general(k_chunk, q, NT_DIM_NUMBERS, preferred_element_type=float32)
        qk_scaled = qk if score_scale == 1.0 else qk * score_scale

        if fixed:
            logits = qk_scaled - (mk_ref[0, h] - FIXED_M_RECENTER)
            if slice_k_len is not None:
                qk_mask = lax.broadcasted_iota(jnp.int32, logits.shape, 0) < slice_k_len
                logits = jnp.where(qk_mask, logits, mask_value)
            s_curr = _exp2(logits)
            s_cast = s_curr.astype(jnp.bfloat16)
            l_curr = s_curr.sum(axis=0, keepdims=True).astype(float32)
            o_curr = lax.dot_general(
                v_chunk, s_cast, sv_dims, preferred_element_type=float32
            )
            o_scratch_ref[:] = o_scratch_ref[:] + o_curr
            l_scratch_ref[...] = l_scratch_ref[...] + l_curr
            return

        if slice_k_len is not None:
            qk_mask = lax.broadcasted_iota(jnp.int32, qk_scaled.shape, 0) < slice_k_len
            qk_scaled = jnp.where(qk_mask, qk_scaled, mask_value)
        m_prev, l_prev = m_scratch_ref[...], l_scratch_ref[...]
        m_curr = qk_scaled.max(axis=0)[None, :]
        m_next = jnp.maximum(m_prev, m_curr)
        s_curr = _exp2(qk_scaled - m_next[0:1])
        s_cast = s_curr.astype(jnp.bfloat16)
        l_curr = s_curr.sum(axis=0, keepdims=True)
        alpha = jnp.exp2(m_prev - m_next)
        o_curr = lax.dot_general(
            v_chunk, s_cast, sv_dims, preferred_element_type=float32
        )
        o_scratch_ref[:] = alpha[0:1, ...] * o_scratch_ref[:] + o_curr
        m_scratch_ref[...], l_scratch_ref[...] = m_next, l_curr + alpha * l_prev

    def _compute_body(fixed: bool):
        def compute_body(kv_compute_index, _):
            _update(pl.ds(kv_compute_index * bkv_compute, bkv_compute), fixed)

        return compute_body

    def _last_compute_body(kv_compute_index: int, fixed: bool) -> None:
        slice_len = kv_seq_len % bkv_compute
        rem_sub = slice_len % NUM_SUBLANES
        if rem_sub == 0:
            _update(pl.ds(kv_compute_index * bkv_compute, slice_len), fixed)
            return
        aligned_len = slice_len + (NUM_SUBLANES - rem_sub)
        if kv_compute_index * bkv_compute + aligned_len <= bkv:
            _update(
                pl.ds(kv_compute_index * bkv_compute, aligned_len),
                fixed,
                slice_k_len=slice_len,
            )
            return
        _update(pl.ds(kv_compute_index * bkv_compute, slice_len), fixed)

    assert bkv % bkv_compute == 0

    def _run_main(body_fn):
        lax.fori_loop(0, bkv // bkv_compute, body_fn, None, unroll=True)

    def _run_last(fixed: bool):
        body_fn = _compute_body(fixed)
        if kv_seq_len % bkv == 0:
            lax.fori_loop(0, bkv // bkv_compute, body_fn, None, unroll=True)
            return
        remain = kv_seq_len % bkv
        iters = (remain + bkv_compute - 1) // bkv_compute
        if remain % bkv_compute == 0:
            lax.fori_loop(0, iters, body_fn, None, unroll=True)
            return
        lax.fori_loop(0, iters - 1, body_fn, None, unroll=True)
        _last_compute_body(iters - 1, fixed)

    compute_online = _compute_body(False)
    if fixed_only:

        @pl.when(j != grid_width - 1)
        def body_uniform_fixed():
            _run_main(_compute_body(True))

        @pl.when(j == grid_width - 1)
        def last_body_uniform_fixed():
            _run_last(True)

    elif use_fixed_m:

        @pl.when((j != grid_width - 1) & is_fixed)
        def body_fixed():
            _run_main(_compute_body(True))

        @pl.when((j != grid_width - 1) & jnp.logical_not(is_fixed))
        def body_online():
            _run_main(compute_online)

        @pl.when(j == grid_width - 1)
        def last_body():
            _run_last(False)

    else:

        @pl.when(j != grid_width - 1)
        def body():
            _run_main(compute_online)

        @pl.when(j == grid_width - 1)
        def last_body():
            _run_last(False)

    @pl.when(j == grid_width - 1)
    def end():
        if emit_residuals:
            o_out_ref, m_out_ref, l_out_ref = out_refs
            o_out_ref[...] = o_scratch_ref[...]
            m_out_ref[...] = m_scratch_ref[...]
            l_out_ref[...] = l_scratch_ref[...]
            return
        (o_ref,) = out_refs
        l = l_scratch_ref[...]
        l_inv = 1.0 / l[0:1]
        o_ref[...] = (o_scratch_ref[...] * l_inv).astype(o_ref.dtype)


def _resolve_compiler_flags(
    *,
    uniform_fixed_m: bool | None,
    disable_bounds_checks: bool | None,
    skip_device_barrier: bool | None,
    cost_estimate: bool | None,
) -> tuple[bool, bool, bool, bool]:
    fast_compiler = _env_flag(ATTN_FAST_COMPILER_PARAMS_ENV)
    use_uniform = (
        _env_flag(ATTN_UNIFORM_FIXED_M_ENV)
        if uniform_fixed_m is None
        else bool(uniform_fixed_m)
    )
    use_disable_bc = (
        (fast_compiler or _env_flag(ATTN_DISABLE_BOUNDS_CHECKS_ENV))
        if disable_bounds_checks is None
        else bool(disable_bounds_checks)
    )
    use_skip_barrier = (
        (fast_compiler or _env_flag(ATTN_SKIP_DEVICE_BARRIER_ENV))
        if skip_device_barrier is None
        else bool(skip_device_barrier)
    )
    use_cost_est = (
        _env_flag(ATTN_COST_ESTIMATE_ENV)
        if cost_estimate is None
        else bool(cost_estimate)
    )
    return use_uniform, use_disable_bc, use_skip_barrier, use_cost_est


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
    uniform_fixed_m: bool | None = None,
    skip_uniform_cond: bool = False,
    disable_bounds_checks: bool | None = None,
    skip_device_barrier: bool | None = None,
    cost_estimate: bool | None = None,
    interpret: bool = False,
) -> Any:
    """Invokes the Pallas splash attention kernel on one device item."""
    (
        eff_uniform,
        eff_disable_bc,
        eff_skip_barrier,
        eff_cost_est,
    ) = _resolve_compiler_flags(
        uniform_fixed_m=uniform_fixed_m,
        disable_bounds_checks=disable_bounds_checks,
        skip_device_barrier=skip_device_barrier,
        cost_estimate=cost_estimate,
    )

    bq, bkv = block_sizes.block_q, block_sizes.block_kv
    bkv_compute = block_sizes.block_kv_compute
    head_dim_v = v.shape[-1] if column_heads is None else v.shape[-1] // column_heads[1]
    if column_heads is None:
        num_q_heads, padded_q_seq_len, head_dim_qk = q.shape
        num_kv_heads, padded_kv_seq_len, _ = k.shape
    else:
        num_q_heads, num_kv_heads = column_heads
        padded_q_seq_len = q.shape[0]
        padded_kv_seq_len = k.shape[0]
        head_dim_qk = q.shape[-1] // num_q_heads
    actual_q_seq_len = q_seq_len if q_seq_len is not None else padded_q_seq_len
    actual_kv_seq_len = kv_seq_len if kv_seq_len is not None else padded_kv_seq_len
    q_heads_per_kv_head = num_q_heads // num_kv_heads

    if column_heads is None:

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
    else:

        def q_column_map(h, i, j, *_):
            return (i, h)

        def kv_column_map(h, i, j, *_):
            return (j, h // q_heads_per_kv_head)

        def out_index_map(h, i, j, *_):
            return (h, 0, i)

        in_specs = [
            pl.BlockSpec((bq, head_dim_qk), q_column_map),
            pl.BlockSpec((bkv, head_dim_qk), kv_column_map),
            pl.BlockSpec((bkv, head_dim_v), kv_column_map),
        ]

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

    grid_width = (actual_kv_seq_len + bkv - 1) // bkv
    grid_height = (actual_q_seq_len + bq - 1) // bq
    grid = (num_q_heads, grid_height, grid_width)

    # Guard disable_bounds_checks to sublane-aligned extents so out-of-bounds
    # tail DMA reads can never arise on odd unit-test shapes.
    bounds_checks_safe = (
        eff_disable_bc
        and actual_q_seq_len % NUM_SUBLANES == 0
        and actual_kv_seq_len % NUM_SUBLANES == 0
    )
    compiler_kwargs: dict[str, Any] = {
        "dimension_semantics": ("parallel", "arbitrary", "arbitrary"),
        "flags": {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
        "vmem_limit_bytes": _splash_vmem_limit_bytes(),
    }
    if bounds_checks_safe:
        compiler_kwargs["disable_bounds_checks"] = True
    if eff_skip_barrier:
        compiler_kwargs["skip_device_barrier"] = True

    pallas_kwargs: dict[str, Any] = {
        "grid_spec": pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=in_specs,
            out_specs=out_specs,
            grid=grid,
        ),
        "compiler_params": pltpu.CompilerParams(**compiler_kwargs),
        "out_shape": out_shapes,
    }
    if interpret:
        pallas_kwargs["interpret"] = True
    if eff_cost_est:
        itemsize = q.dtype.itemsize
        head_dims = head_dim_qk + head_dim_v
        bytes_acc = itemsize * (
            num_q_heads * actual_q_seq_len * head_dims
            + grid_height * num_kv_heads * actual_kv_seq_len * head_dims
        )
        pallas_kwargs["cost_estimate"] = _attention_cost_estimate(
            num_q_heads,
            actual_q_seq_len,
            actual_kv_seq_len,
            head_dim_qk,
            head_dim_v,
            bytes_acc,
        )

    def _invoke(fixed: bool, uniform: bool, operand):
        mk_op, q_op, k_op, v_op = operand
        return pl.pallas_call(
            functools.partial(
                _flash_attention_kernel,
                mask_value=DEFAULT_MASK_VALUE,
                grid_width=grid_width,
                bkv=bkv,
                bkv_compute=bkv_compute,
                head_dim_v=head_dim_v,
                kv_seq_len=actual_kv_seq_len,
                use_fixed_m=fixed,
                uniform_fixed_m=uniform,
                score_scale=score_scale,
                emit_residuals=emit_residuals,
            ),
            **pallas_kwargs,
        )(mk_op, q_op, k_op, v_op)

    if use_fixed_m and eff_uniform:
        if skip_uniform_cond:
            all_out = _invoke(True, True, (mk, q, k, v))
        else:
            all_fixed = jnp.all(mk[1] > 0.5)
            all_out = lax.cond(
                all_fixed,
                lambda op: _invoke(True, True, op),
                lambda op: _invoke(True, False, op),
                (mk, q, k, v),
            )
    else:
        all_out = _invoke(use_fixed_m, False, (mk, q, k, v))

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
    """Clamps the requested blocks to one device-local call's extents."""
    return BlockSizes(
        block_q=min(block_q, q_seq_len),
        block_kv=min(block_kv, kv_seq_len),
        block_kv_compute=min(block_kv_compute, kv_seq_len),
    )


def _flash_attention_impl(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    is_bhsd: bool,
    scale: float | None,
    q_seq_len: int | None,
    kv_seq_len: int | None,
    use_fixed_m: bool,
    uniform_fixed_m: bool | None,
    disable_bounds_checks: bool | None,
    skip_device_barrier: bool | None,
    qk_prescaled: bool | None,
    zero_q_pad: bool | None,
    block_q_override: int | None,
    cost_estimate: bool | None,
    interpret: bool,
) -> jax.Array:
    """Shared device-local splash attention driver for BSHD and BHSD layouts."""
    if is_bhsd:
        num_heads, q_buf_len, head_dim = q.shape[1:]
        num_kv_heads, kv_buf_len, head_dim_v = v.shape[1:]
    else:
        q_buf_len, num_heads, head_dim = q.shape[1:]
        kv_buf_len, num_kv_heads, head_dim_v = v.shape[1:]

    q_orig_len = q_seq_len if q_seq_len is not None else q_buf_len
    kv_orig_len = kv_seq_len if kv_seq_len is not None else kv_buf_len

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
            zero_q_pad=zero_q_pad,
            block_q_override=block_q_override,
        ),
    )
    use_fixed_m = use_fixed_m and kv_orig_len > bsizes.block_kv

    use_prescale = (
        _env_flag(ATTN_PRESCALE_ENV) if qk_prescaled is None else bool(qk_prescaled)
    )
    if use_prescale:
        score_scale = 1.0
    else:
        scale_factor = 1.0 / math.sqrt(head_dim) if scale is None else scale
        score_scale = scale_factor * LOG2_E

    q = q.astype(jnp.bfloat16)
    k = k.astype(jnp.bfloat16)
    v = v.astype(jnp.bfloat16)

    use_column_heads = (
        not is_bhsd
        and head_dim % spec.num_lanes == 0
        and head_dim_v % spec.num_lanes == 0
        and not use_fixed_m
    )
    if not is_bhsd and not use_column_heads:
        q, k, v = (jnp.swapaxes(x, 1, 2) for x in (q, k, v))

    if use_fixed_m:
        mk_seq_axis = 1 if use_column_heads else 2
        q_for_mk = q if score_scale == 1.0 else q.astype(jnp.float32) * score_scale
        mk_arr = fixed_m_operands(
            q_for_mk,
            k,
            gate=FIXED_M_SAFE_BOUND,
            seq_axis=mk_seq_axis,
            q_seq_len=q_orig_len,
            kv_seq_len=kv_orig_len,
        )
    else:
        mk_arr = jnp.zeros((2, 1), jnp.float32)

    if use_column_heads:
        column_heads = (num_heads, num_kv_heads)
        q, k, v = (x.reshape(*x.shape[:2], -1) for x in (q, k, v))
    else:
        column_heads = None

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
            use_fixed_m=use_fixed_m,
            column_heads=column_heads,
            uniform_fixed_m=uniform_fixed_m,
            disable_bounds_checks=disable_bounds_checks,
            skip_device_barrier=skip_device_barrier,
            cost_estimate=cost_estimate,
            interpret=interpret,
        )

    out = jax.vmap(_kernel_3d, in_axes=(0, 0, 0), out_axes=0)(q, k, v)
    # Kernel returns (B, heads, head_dim_v, q_orig_len).
    if is_bhsd:
        return out.transpose(0, 1, 3, 2).astype(q.dtype)
    return out.transpose(0, 3, 1, 2).astype(q.dtype)


def flash_attention_bshd(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    scale: float | None,
    use_fixed_m: bool = True,
    uniform_fixed_m: bool | None = None,
    disable_bounds_checks: bool | None = None,
    skip_device_barrier: bool | None = None,
    qk_prescaled: bool | None = None,
    zero_q_pad: bool | None = None,
    block_q_override: int | None = None,
    cost_estimate: bool | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Device-local custom splash attention on ``(B, S, H, D)`` inputs."""
    return _flash_attention_impl(
        query,
        key,
        value,
        is_bhsd=False,
        scale=scale,
        q_seq_len=None,
        kv_seq_len=None,
        use_fixed_m=use_fixed_m,
        uniform_fixed_m=uniform_fixed_m,
        disable_bounds_checks=disable_bounds_checks,
        skip_device_barrier=skip_device_barrier,
        qk_prescaled=qk_prescaled,
        zero_q_pad=zero_q_pad,
        block_q_override=block_q_override,
        cost_estimate=cost_estimate,
        interpret=interpret,
    )


def flash_attention_bhsd(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    scale: float | None = None,
    q_seq_len: int | None = None,
    kv_seq_len: int | None = None,
    use_fixed_m: bool = True,
    uniform_fixed_m: bool | None = None,
    disable_bounds_checks: bool | None = None,
    skip_device_barrier: bool | None = None,
    qk_prescaled: bool | None = None,
    zero_q_pad: bool | None = None,
    block_q_override: int | None = None,
    cost_estimate: bool | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Device-local custom splash attention on ``(B, H, S, D)`` inputs."""
    return _flash_attention_impl(
        query,
        key,
        value,
        is_bhsd=True,
        scale=scale,
        q_seq_len=q_seq_len,
        kv_seq_len=kv_seq_len,
        use_fixed_m=use_fixed_m,
        uniform_fixed_m=uniform_fixed_m,
        disable_bounds_checks=disable_bounds_checks,
        skip_device_barrier=skip_device_barrier,
        qk_prescaled=qk_prescaled,
        zero_q_pad=zero_q_pad,
        block_q_override=block_q_override,
        cost_estimate=cost_estimate,
        interpret=interpret,
    )


def partial_to_lse(
    o_unnorm: jax.Array,
    m: jax.Array,
    l: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Converts splash residuals ``(o_unnorm, m, l)`` to ``(o_norm, lse)``."""
    l_safe = jnp.maximum(l, LSE_EPS)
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
    w_sum = jnp.maximum(w_a + w_b, LSE_EPS)
    lse_new = lse_max + jnp.log2(w_sum)
    o_new = (w_a * o_a + w_b * o_b) / w_sum
    return o_new, lse_new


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
    q_seq_len: int | None = None,
    kv_seq_len: int | None = None,
    use_fixed_m: bool = False,
    uniform_fixed_m: bool | None = None,
    skip_uniform_cond: bool = False,
    mk: jax.Array | None = None,
    qk_prescaled: bool | None = None,
    disable_bounds_checks: bool | None = None,
    skip_device_barrier: bool | None = None,
    zero_q_pad: bool | None = None,
    block_q_override: int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Device-local unnormalized splash attention over ``(B, H, S, D)`` inputs."""
    _, num_heads, q_buf_len, head_dim = query.shape
    _, _, kv_buf_len, _ = value.shape
    q_orig_len = q_seq_len if q_seq_len is not None else q_buf_len
    kv_orig_len = kv_seq_len if kv_seq_len is not None else kv_buf_len
    spec = detect_spec()
    override = _RING_MEASURED_BLOCK_OVERRIDES.get(
        (spec.generation, q_orig_len, kv_orig_len)
    )
    eff_fixed = use_fixed_m and kv_orig_len > spec.safe_kv_block
    if override is not None and not eff_fixed and block_q_override is None:
        block_cfg = override
    else:
        block_cfg = autotune_block_sizes(
            q_orig_len,
            head_dim,
            2,
            spec,
            kv_orig_len,
            "fixedm" if eff_fixed else "online",
            zero_q_pad=zero_q_pad,
            block_q_override=block_q_override,
        )
    bsizes = _local_blocks(q_orig_len, kv_orig_len, **block_cfg)
    eff_fixed = use_fixed_m and kv_orig_len > bsizes.block_kv

    use_prescale = (
        _env_flag(ATTN_PRESCALE_ENV) if qk_prescaled is None else bool(qk_prescaled)
    )
    if use_prescale:
        score_scale = 1.0
    else:
        scale_factor = 1.0 / math.sqrt(head_dim) if scale is None else scale
        score_scale = scale_factor * LOG2_E

    q = query.astype(jnp.bfloat16)
    k = key.astype(jnp.bfloat16)
    v = value.astype(jnp.bfloat16)

    if eff_fixed:
        if mk is not None:
            mk_arr = mk
        else:
            q_for_mk = q if score_scale == 1.0 else q.astype(jnp.float32) * score_scale
            mk_arr = fixed_m_operands(
                q_for_mk,
                k,
                gate=FIXED_M_SAFE_BOUND,
                seq_axis=2,
                q_seq_len=q_orig_len,
                kv_seq_len=kv_orig_len,
            )
    else:
        mk_arr = jnp.zeros((2, num_heads), jnp.float32)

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
            use_fixed_m=eff_fixed,
            column_heads=None,
            emit_residuals=True,
            uniform_fixed_m=uniform_fixed_m,
            skip_uniform_cond=skip_uniform_cond,
            disable_bounds_checks=disable_bounds_checks,
            skip_device_barrier=skip_device_barrier,
            interpret=interpret,
        )

    o_un, m_raw, l_raw = jax.vmap(_kernel_3d, in_axes=(0, 0, 0), out_axes=0)(q, k, v)
    o_un = jnp.swapaxes(o_un, -1, -2)
    m = jnp.swapaxes(m_raw[:, :, 0:1, :], -1, -2)
    l = jnp.swapaxes(l_raw[:, :, 0:1, :], -1, -2)
    return o_un, m, l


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
    """Whether ``residual_flash_attention_uly_split_bhsd`` applies to this shape."""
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
    l_init: jax.Array | None = None,
    emit_norm_dtype: Any | None = None,
    disable_bounds_checks: bool | None = None,
    skip_device_barrier: bool | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """5D-grid native Ulysses-split splash kernel over ``(U * H_u, S_local, D)``."""
    if (o_init is None) != (l_init is None):
        raise ValueError("o_init and l_init must either both be set or both be None")
    has_init = o_init is not None and l_init is not None
    emit_norm = emit_norm_dtype is not None
    if (has_init or emit_norm) and not uniform_fixed_m:
        raise ValueError("o_init and emit_norm_dtype require uniform_fixed_m=True")

    total_q_heads, s_local, head_dim_qk = q.shape
    total_kv_heads, _, head_dim_v = v.shape
    num_q_heads = total_q_heads // uly_size
    num_kv_heads = total_kv_heads // uly_size
    q_heads_per_kv_head = num_q_heads // num_kv_heads
    bq, bkv, bkv_compute = bsizes.block_q, bsizes.block_kv, bsizes.block_kv_compute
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
            oi_ref, li_ref = refs[idx], refs[idx + 1]
            idx += 2
        else:
            oi_ref = li_ref = None
        if emit_norm:
            m_sc = None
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
                logits = qk_scaled - (mk_ref[0, h] - FIXED_M_RECENTER)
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
            for k_idx in range(bkv // bkv_compute):
                sk = pl.ds(k_idx * bkv_compute, bkv_compute)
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
            full_t = tot_tail // bkv_compute
            rem_t = tot_tail % bkv_compute
            for t_idx in range(full_t):
                sk = pl.ds(t_idx * bkv_compute, bkv_compute)
                _upd(kt_ref[sk, :], vt_ref[sk, :], fixed=fixed)
            if rem_t > 0:
                start = full_t * bkv_compute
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
                if has_init:
                    assert oi_ref is not None and li_ref is not None
                    o_tot = o_sc[...] + oi_ref[...]
                    l_tot = l_sc[...] + li_ref[...]
                else:
                    o_tot = o_sc[...]
                    l_tot = l_sc[...]
                l_safe = jnp.maximum(l_tot, LSE_EPS)
                inv_l = 1.0 / l_safe
                o_norm = jnp.where(l_tot[0:1, :] > 0.0, o_tot * inv_l[0:1, :], 0.0)
                o_out[...] = o_norm.astype(emit_norm_dtype)
            else:
                if has_init:
                    assert oi_ref is not None and li_ref is not None
                    o_out[...] = o_sc[...] + oi_ref[...]
                    assert l_out is not None
                    l_out[...] = l_sc[...] + li_ref[...]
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
        in_specs.extend(
            [
                pl.BlockSpec((None, head_dim_v, bq), out_map),
                pl.BlockSpec((None, NUM_SUBLANES, bq), out_map),
            ]
        )
        call_args.extend([o_init, l_init])

    if emit_norm:
        out_shapes = [
            jax.ShapeDtypeStruct((NUM_SUBLANES, bq), jnp.float32),
            jax.ShapeDtypeStruct((head_dim_v, bq), jnp.float32),
            jax.ShapeDtypeStruct((total_q_heads, head_dim_v, s_local), emit_norm_dtype),
        ]
        out_specs = [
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
        pallas_kwargs["interpret"] = True

    all_out = pl.pallas_call(_kern, **pallas_kwargs)(*call_args)
    if emit_norm:
        o_raw = all_out[2]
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
    l_init: jax.Array | None = None,
    emit_norm_dtype: Any | None = None,
    raw_l: bool = False,
    disable_bounds_checks: bool | None = None,
    skip_device_barrier: bool | None = None,
    zero_q_pad: bool | None = None,
    block_q_override: int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Device-local native Ulysses-split splash attention.

    Consumes ``(B, U * H_u, S_local, D)`` directly from ``all_to_all(split=0,
    concat=0)`` and returns ``(o_un, m, l)`` in ``(B, U * H_u, D|1, S_local)``
    with ``S_local`` minor for zero-transpose reverse ``all_to_all``.

    When ``emit_norm_dtype`` is provided (requiring ``uniform_fixed_m=True``),
    optional ``(o_init, l_init)`` from prior ring hops are added and normalized
    in VMEM, emitting ``o`` directly in ``emit_norm_dtype`` with no extra HBM
    pass. When ``raw_l=True`` (and ``emit_norm_dtype is None``), ``l`` keeps
    its un-sliced ``(B, U * H_u, NUM_SUBLANES, S_local)`` shape for direct
    handoff as ``l_init`` to the next ring hop.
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

    use_prescale = (
        _env_flag(ATTN_PRESCALE_ENV) if qk_prescaled is None else bool(qk_prescaled)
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


def _ring_compute_and_merge(
    o_acc: jax.Array,
    lse_acc: jax.Array,
    q: jax.Array,
    k_cur: jax.Array,
    v_cur: jax.Array,
    *,
    residual_fn: Callable[..., tuple[jax.Array, jax.Array, jax.Array]],
    scale: float | None,
) -> tuple[jax.Array, jax.Array]:
    o_un, m_part, l_part = residual_fn(q, k_cur, v_cur, scale=scale)
    o_part, lse_part = partial_to_lse(o_un, m_part, l_part)
    return merge_partials(o_acc, lse_acc, o_part, lse_part)


def _ring_scan_step(
    carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    _: Any,
    *,
    q: jax.Array,
    ring_axis: str,
    perm: list[tuple[int, int]],
    residual_fn: Callable[..., tuple[jax.Array, jax.Array, jax.Array]],
    scale: float | None,
) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array], None]:
    o_acc, lse_acc, k_cur, v_cur = carry
    o_acc, lse_acc = _ring_compute_and_merge(
        o_acc,
        lse_acc,
        q,
        k_cur,
        v_cur,
        residual_fn=residual_fn,
        scale=scale,
    )
    k_next = lax.ppermute(k_cur, axis_name=ring_axis, perm=perm)
    v_next = lax.ppermute(v_cur, axis_name=ring_axis, perm=perm)
    return (o_acc, lse_acc, k_next, v_next), None


@functools.partial(
    jax.jit, static_argnames=("ring_axis", "perm", "residual_fn", "scale", "length")
)
def _run_ring_scan(
    o_init: jax.Array,
    lse_init: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    q: jax.Array,
    ring_axis: str,
    perm: tuple[tuple[int, int], ...],
    residual_fn: Callable[..., tuple[jax.Array, jax.Array, jax.Array]],
    scale: float | None,
    length: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    step_fn = functools.partial(
        _ring_scan_step,
        q=q,
        ring_axis=ring_axis,
        perm=list(perm),
        residual_fn=residual_fn,
        scale=scale,
    )
    (o_acc, lse_acc, k_last, v_last), _ = lax.scan(
        step_fn,
        (o_init, lse_init, k, v),
        None,
        length=length,
        unroll=True,
    )
    return o_acc, lse_acc, k_last, v_last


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
    """Ring attention over ``(B, H, S_local, D)`` with ppermute K/V rotation."""
    ring_size = lax.axis_size(ring_axis)
    b, h, s_q, _ = q.shape
    d_v = v.shape[-1]
    if ring_size == 1:
        o_un, m, l = residual_fn(q, k, v, scale=scale)
        o_norm, _ = partial_to_lse(o_un, m, l)
        return o_norm.astype(q.dtype)

    perm = tuple((i, (i + 1) % ring_size) for i in range(ring_size))
    o_init = jnp.zeros((b, h, s_q, d_v), dtype=jnp.float32)
    lse_init = jnp.full((b, h, s_q, 1), RING_LSE_INIT, dtype=jnp.float32)

    o_acc, lse_acc, k_last, v_last = _run_ring_scan(
        o_init,
        lse_init,
        k,
        v,
        q=q,
        ring_axis=ring_axis,
        perm=perm,
        residual_fn=residual_fn,
        scale=scale,
        length=ring_size - 1,
    )
    o_final, _ = _ring_compute_and_merge(
        o_acc,
        lse_acc,
        q,
        k_last,
        v_last,
        residual_fn=residual_fn,
        scale=scale,
    )
    return o_final.astype(q.dtype)


def ring_flash_attention_bshd(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    ring_axis: str = "ring",
    scale: float | None = None,
    residual_fn: Callable[..., tuple[jax.Array, jax.Array, jax.Array]] = (
        residual_flash_attention_bhsd
    ),
) -> jax.Array:
    """Ring attention over ``(B, S_local, H, D)`` inputs inside shard_map."""
    out = ring_flash_attention_bhsd(
        jnp.swapaxes(query, 1, 2),
        jnp.swapaxes(key, 1, 2),
        jnp.swapaxes(value, 1, 2),
        ring_axis=ring_axis,
        scale=scale,
        residual_fn=residual_fn,
    )
    return jnp.swapaxes(out, 1, 2)
