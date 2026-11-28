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
"""Fixed-m ring attention orchestration over Pallas splash attention kernels.

Opt-in environment switch (default OFF -> exact PR #38 online ring parity):
- ``VLLM_OMNI_TPU_RING_FIXED_M=1``: compute ring-global k-centered Cauchy-Schwarz
  fixed-m bounds once before the ring loop, then dispatch via ``jax.lax.cond`` on
  the ring-agreed ``all_fixed_global`` predicate between:
  1. ``_accumulate_scan``: single-body ``uniform_fixed_m=True`` residual kernel
     accumulating unnormalized ``(o_sum, l_sum)`` directly across hops and
     normalizing once inside the branch.
  2. ``_lse_scan``: hybrid per-head ``use_fixed_m=True, uniform_fixed_m=False``
     residual kernel (so clean heads still run ``body_fixed`` while outlier
     heads fall back to online softmax) merged in exact f32 log2-sum-exp.

Both branches issue ``lax.ppermute`` before the residual kernel on every non-last
hop and skip the trailing rotation on the last hop so K/V communication overlaps
the Pallas kernel with zero wasted trailing ICI traffic.
"""

from __future__ import annotations

import functools
import inspect
import math
import os
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from vllm_omni_torchtpu.kernels.diffusion_attention.block_sizes import detect_spec
from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
    ATTN_PRESCALE_ENV,
    FIXED_M_SAFE_BOUND,
    LOG2_E,
    LSE_EPS,
    _slice_seq,
    can_use_uly_split_residual,
    max_row_norm_per_head,
    merge_partials,
    partial_to_lse,
    residual_flash_attention_bhsd,
    residual_flash_attention_uly_split_bhsd,
)
from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
    ring_flash_attention_bhsd as _online_ring_flash_attention_bhsd,
)

RING_FIXED_M_ENV = "VLLM_OMNI_TPU_RING_FIXED_M"
RING_FIXED_M_1PASS_ENV = "VLLM_OMNI_TPU_RING_FIXED_M_1PASS"
RING_ULYSSES_FUSE_FINAL_NORM_ENV = "VLLM_OMNI_TPU_RING_ULYSSES_FUSE_FINAL_NORM"


def ring_fixed_m_enabled() -> bool:
    return _env_flag(RING_FIXED_M_ENV)


def ring_ulysses_fuse_final_norm_enabled() -> bool:
    return _env_flag(RING_ULYSSES_FUSE_FINAL_NORM_ENV)


def _seq_slices(x: jax.Array, split_u: int) -> tuple[jax.Array, ...]:
    """Slice ``x`` into ``split_u`` equal chunks along sequence axis 2."""
    if split_u <= 1:
        return (x,)
    s_total = x.shape[2]
    if s_total % split_u != 0:
        raise ValueError(
            f"Sequence length {s_total} must divide output_uly_split={split_u}"
        )
    s_local = s_total // split_u
    return tuple(x[:, :, u * s_local : (u + 1) * s_local, :] for u in range(split_u))


def _normalize_cast_slices(
    o_slices: tuple[jax.Array, ...] | list[jax.Array],
    *,
    l_slices: tuple[jax.Array, ...] | list[jax.Array] | None = None,
    dtype: Any,
) -> tuple[jax.Array, ...]:
    """Normalize optional unnormalized residual slices and cast to ``dtype``."""
    if l_slices is None:
        return tuple(o_u.astype(dtype) for o_u in o_slices)
    out: list[jax.Array] = []
    for o_u, l_u in zip(o_slices, l_slices):
        l_safe = jnp.maximum(l_u, LSE_EPS)
        out.append(jnp.where(l_u > 0.0, o_u / l_safe, 0.0).astype(dtype))
    return tuple(out)


# Upper bound on |V| across all ring shards ensuring that
# 2^FIXED_M_RECENTER * S_total * |V| stays well below float32 max (2^128).
RING_V_MAX_BOUND = 256.0


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _seq_valid_mask(
    seq_len: int, valid_len: int, ndim: int, seq_axis: int
) -> jax.Array:
    """Broadcastable bool mask selecting ``[0, valid_len)`` along ``seq_axis``."""
    mask_shape = [1] * ndim
    mask_shape[seq_axis] = seq_len
    return (jnp.arange(seq_len, dtype=jnp.int32) < valid_len).reshape(mask_shape)


@functools.cache
def _accepts_kwarg(fn: Callable[..., Any], kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if kwarg in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def ring_fixed_m_operands(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    score_scale: float,
    ring_axis: str,
    gate: float = FIXED_M_SAFE_BOUND,
    v_max_bound: float = RING_V_MAX_BOUND,
    v_ok: jax.Array | None = None,
    seq_axis: int = 2,
    q_seq_len: int | None = None,
    kv_seq_len: int | None = None,
    one_pass: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Computes ring-global k-centered fixed-m metadata and uniform predicate.

    Args:
        query: Local query shard ``(B, H_q, S_q, D)`` (unscaled if
            ``score_scale != 1.0``, or pre-scaled by ``scale * LOG2_E``).
        key: Local key shard ``(B, H_kv, S_kv, D)``.
        value: Local value shard ``(B, H_kv, S_kv, D)``.
        score_scale: Positive scalar converting ``q @ k.T`` to base-2 logits
            (``1.0`` when Q is pre-scaled).
        ring_axis: Collective axis name spanning the ring group.
        gate: Upper bound on ``qn_max * (kn_cent_max + 2 * kn_mean_norm)``.
        v_max_bound: Maximum allowed ``|v|`` for fixed-m accumulation safety.
        seq_axis: Sequence dimension (``2`` for BHSD).
        q_seq_len: Optional unpadded local query length.
        kv_seq_len: Optional unpadded local KV length (assumed equal across ring
            shards).

    Returns:
        ``(mk_arr, all_fixed_global)`` where:
        - ``mk_arr`` has shape ``(2, H_q)`` float32: ``mk_arr[0] = ceil(m_bound)``
          (before subtracting ``FIXED_M_RECENTER`` inside the kernel) and
          ``mk_arr[1]`` is ``1.0`` for eligible heads and ``0.0`` otherwise.
        - ``all_fixed_global`` is a scalar bool agreed across all ranks in
          ``ring_axis`` via ``lax.pmin``.
    """
    eff_one_pass = (
        _env_flag(RING_FIXED_M_1PASS_ENV) if one_pass is None else bool(one_pass)
    )
    effective_q_len = q_seq_len
    if (
        effective_q_len is None
        and kv_seq_len is not None
        and query.shape[seq_axis] == key.shape[seq_axis]
    ):
        effective_q_len = min(query.shape[seq_axis], kv_seq_len)

    if eff_one_pass:
        # Single-pass exact Cauchy-Schwarz + mean lower bound with zero-slice
        # masking on padded buffers. By triangle inequality ||k_j|| <= ||k_j-mu||
        # + ||mu||, both m_bound = Q*K and gate_bound = Q*(K + M) are strictly
        # tighter than the 2-pass k-centered formulas while eliminating the
        # second HBM pass over K.
        q_len = query.shape[seq_axis]
        q_sq = (query.astype(jnp.float32) ** 2).sum(axis=-1)
        if effective_q_len is not None and effective_q_len < q_len:
            q_mask = _seq_valid_mask(q_len, effective_q_len, q_sq.ndim, seq_axis)
            q_sq = jnp.where(q_mask, q_sq, 0.0)
        qn_max = jnp.sqrt(q_sq.max(axis=(0, seq_axis)))
        if score_scale != 1.0:
            qn_max = qn_max * abs(score_scale)

        k_len = key.shape[seq_axis]
        k32 = key.astype(jnp.float32)
        if kv_seq_len is not None and kv_seq_len < k_len:
            if kv_seq_len <= 0:
                raise ValueError(f"kv_seq_len must be positive, got {kv_seq_len}")
            k_mask = _seq_valid_mask(k_len, kv_seq_len, k32.ndim, seq_axis)
            k_masked = jnp.where(k_mask, k32, 0.0)
            k_mean_local = k_masked.sum(axis=seq_axis, keepdims=True) / float(
                kv_seq_len
            )
            k_sq = (k_masked * k_masked).sum(axis=-1)
        else:
            k_mean_local = k32.mean(axis=seq_axis, keepdims=True)
            k_sq = (k32 * k32).sum(axis=-1)
        k_mean_global = lax.pmean(k_mean_local, axis_name=ring_axis)
        kn_max = jnp.sqrt(lax.pmax(k_sq.max(axis=(0, seq_axis)), axis_name=ring_axis))
        kn_mean_norm = jnp.sqrt((k_mean_global**2).sum(axis=-1)).max(axis=(0, seq_axis))
        rep = qn_max.shape[0] // kn_max.shape[0]
        if rep > 1:
            kn_max = jnp.repeat(kn_max, rep)
            kn_mean_norm = jnp.repeat(kn_mean_norm, rep)

        m_bound = qn_max * kn_max
        gate_bound = qn_max * (kn_max + kn_mean_norm)

        if v_ok is None:
            v_abs = jnp.abs(value)
            v_len = value.shape[seq_axis]
            if kv_seq_len is not None and kv_seq_len < v_len:
                v_mask = _seq_valid_mask(v_len, kv_seq_len, v_abs.ndim, seq_axis)
                v_abs = jnp.where(v_mask, v_abs, jnp.asarray(0, dtype=v_abs.dtype))
            v_max_local = jnp.max(v_abs).astype(jnp.float32)
            v_max_global = lax.pmax(v_max_local, axis_name=ring_axis)
            v_ok = v_max_global <= v_max_bound
    else:
        q_eff = _slice_seq(query, seq_axis, effective_q_len)
        k_eff = _slice_seq(key, seq_axis, kv_seq_len)
        v_eff = _slice_seq(value, seq_axis, kv_seq_len)

        # Exact global key mean across all equal-length ring shards: tiny
        # (B, H_kv, 1, D) reduction (~10 KiB for Wan2.2 c2r2u2).
        k32 = k_eff.astype(jnp.float32)
        k_mean_local = k32.mean(axis=seq_axis, keepdims=True)
        k_mean_global = lax.pmean(k_mean_local, axis_name=ring_axis)

        # Ring-global max centered key norm and norm of the global key mean.
        kn_cent_max_local = max_row_norm_per_head(
            k32 - k_mean_global, seq_axis=seq_axis
        )
        kn_cent_max = lax.pmax(kn_cent_max_local, axis_name=ring_axis)
        kn_mean_norm = jnp.sqrt((k_mean_global**2).sum(axis=-1)).max(axis=(0, seq_axis))

        # Each rank only evaluates its own local Q shard against all K shards.
        qn_max = max_row_norm_per_head(q_eff, seq_axis=seq_axis)
        if score_scale != 1.0:
            qn_max = qn_max * abs(score_scale)

        rep = qn_max.shape[0] // kn_cent_max.shape[0]
        if rep > 1:
            kn_cent_max = jnp.repeat(kn_cent_max, rep)
            kn_mean_norm = jnp.repeat(kn_mean_norm, rep)

        # For every local q_i and every global k_j across all ring shards:
        #   q_i . k_j <= qn_max * (kn_cent_max + kn_mean_norm) = m_bound
        #   max_j (q_i . k_j) >= mean_j (q_i . k_j) = q_i . k_mean_global
        #                     >= -qn_max * kn_mean_norm
        # Hence (m_bound - 88) - row_max <= gate_bound - 88 <= 112 < 126, preventing
        # float32 normal underflow while keeping exp2(logit - m_fixed) <= 2^88.
        m_bound = qn_max * (kn_cent_max + kn_mean_norm)
        gate_bound = qn_max * (kn_cent_max + 2.0 * kn_mean_norm)

        # Value magnitude guard computed in native dtype (bf16 abs/max are exact)
        # and reduced across ring_axis so o_sum cannot overflow float32. Callers
        # may supply a precomputed cross-ring-reduced v_ok predicate to avoid a
        # data dependency on V's Ulysses all-to-all.
        if v_ok is None:
            v_max_local = jnp.max(jnp.abs(v_eff)).astype(jnp.float32)
            v_max_global = lax.pmax(v_max_local, axis_name=ring_axis)
            v_ok = v_max_global <= v_max_bound

    head_ok = (gate_bound <= gate) & v_ok
    mk_arr = jnp.stack([jnp.ceil(m_bound), head_ok.astype(jnp.float32)])

    # Every rank in ring_axis must agree on the lax.cond branch before issuing
    # collective ppermute calls inside either branch.
    all_fixed_local = jnp.all(head_ok).astype(jnp.int32)
    all_fixed_global = lax.pmin(all_fixed_local, axis_name=ring_axis) > 0
    return mk_arr, all_fixed_global


def ring_fixed_m_operands_from_stats(
    stats_local: jax.Array,
    *,
    head_dim: int,
    score_scale: float,
    ring_axis: str,
    kv_seq_len: int,
    uly_axis: str | None = None,
    gate: float = FIXED_M_SAFE_BOUND,
    v_max_bound: float = RING_V_MAX_BOUND,
    precomputed_stats_already_uly_exchanged: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Computes ring-global 1-pass fixed-m metadata from precomputed local QKV stats.

    Avoids re-reading full Q/K/V tensors from HBM after the Ulysses all-to-all by
    exchanging only the compact ``(B, H, C)`` float32 statistics tensor produced
    inside ``qkv_norm_rope_bhsd``:

    - ``stats_local[..., :head_dim]``: masked sum of local K rows (float32).
    - ``stats_local[..., head_dim]``: masked max local ``||q||_2^2`` (float32).
    - ``stats_local[..., head_dim + 1]``: masked max local ``||k||_2^2`` (float32).
    - ``stats_local[..., head_dim + 2]``: masked max local ``|v|`` (float32).

    Uses ``lax.all_to_all`` over ``uly_axis`` (when ``uly_size > 1``) with zero
    ``lax.axis_index`` / ``stablehlo.partition_id`` calls so TorchTPU's SPMD
    partitioner compiles it cleanly.
    """
    stats = stats_local.astype(jnp.float32)
    if stats.ndim == 2:
        stats = stats[None]
    if stats.ndim != 3:
        raise ValueError(
            f"precomputed_stats must have shape (B, H, C) or (H, C), got {stats.shape}"
        )
    batch, heads, cols = stats.shape
    if cols < head_dim + 3:
        raise ValueError(
            f"precomputed_stats last dim must be >= head_dim + 3 ({head_dim + 3}), "
            f"got {cols}"
        )
    if kv_seq_len <= 0:
        raise ValueError(f"kv_seq_len must be positive, got {kv_seq_len}")

    uly_size = lax.axis_size(uly_axis) if uly_axis is not None else 1
    if heads % uly_size != 0:
        raise ValueError(f"heads={heads} must be divisible by uly_size={uly_size}")
    heads_per_uly = heads // uly_size

    if uly_size > 1:
        if precomputed_stats_already_uly_exchanged:
            gathered = stats.reshape(batch, uly_size, heads_per_uly, cols)
        else:
            assert uly_axis is not None
            if batch == 1:
                gathered = lax.all_to_all(
                    stats[0].reshape(uly_size, heads_per_uly, cols),
                    uly_axis,
                    split_axis=0,
                    concat_axis=0,
                    tiled=False,
                )[None]
            else:
                gathered = lax.all_to_all(
                    stats.reshape(batch, uly_size, heads_per_uly, cols),
                    uly_axis,
                    split_axis=1,
                    concat_axis=1,
                    tiled=False,
                )
    else:
        gathered = stats[:, None, :, :]

    from vllm_omni_torchtpu.patches.wan_hlo_glue import (
        wan_ring_packed_stats_ar_enabled,
    )

    k_sum_ring = gathered[:, :, :, :head_dim].sum(axis=1)
    k_mean_local = k_sum_ring / float(kv_seq_len)
    q_sq_max = gathered[:, :, :, head_dim].max(axis=(0, 1))
    qn_max = jnp.sqrt(q_sq_max)
    if score_scale != 1.0:
        qn_max = qn_max * abs(score_scale)
    k_sq_max_local = gathered[:, :, :, head_dim + 1].max(axis=(0, 1))
    v_abs_max_local = gathered[:, :, :, head_dim + 2].max(axis=(0, 1))

    if wan_ring_packed_stats_ar_enabled() and lax.axis_size(ring_axis) == 2:
        k_flat = k_mean_local.reshape(-1)
        n_k = k_flat.shape[0]
        n_u = qn_max.shape[0]
        packed = jnp.concatenate(
            [k_flat, qn_max, k_sq_max_local, v_abs_max_local], axis=0
        )
        peer = lax.ppermute(packed, axis_name=ring_axis, perm=[(0, 1), (1, 0)])
        peer_k_mean = peer[:n_k].reshape(k_mean_local.shape)
        peer_qn = peer[n_k : n_k + n_u]
        peer_k_sq = peer[n_k + n_u : n_k + 2 * n_u]
        peer_v_abs = peer[n_k + 2 * n_u : n_k + 3 * n_u]
        k_mean_global = 0.5 * (k_mean_local + peer_k_mean)
        kn_mean_norm = jnp.sqrt((k_mean_global**2).sum(axis=-1)).max(axis=0)
        kn_max = jnp.sqrt(jnp.maximum(k_sq_max_local, peer_k_sq))
        v_ok = jnp.maximum(v_abs_max_local, peer_v_abs) <= v_max_bound
        m_bound = qn_max * kn_max
        gate_bound = qn_max * (kn_max + kn_mean_norm)
        head_ok = (gate_bound <= gate) & v_ok
        mk_arr = jnp.stack([jnp.ceil(m_bound), head_ok.astype(jnp.float32)])
        qn_max_global = jnp.maximum(qn_max, peer_qn)
        gate_bound_global = qn_max_global * (kn_max + kn_mean_norm)
        all_fixed_global = jnp.all((gate_bound_global <= gate) & v_ok)
        return mk_arr, all_fixed_global

    k_mean_global = lax.pmean(k_mean_local, axis_name=ring_axis)
    kn_mean_norm = jnp.sqrt((k_mean_global**2).sum(axis=-1)).max(axis=0)
    kv_max_global = lax.pmax(
        jnp.stack([k_sq_max_local, v_abs_max_local], axis=0),
        axis_name=ring_axis,
    )
    kn_max = jnp.sqrt(kv_max_global[0])
    v_ok = kv_max_global[1] <= v_max_bound

    m_bound = qn_max * kn_max
    gate_bound = qn_max * (kn_max + kn_mean_norm)
    head_ok = (gate_bound <= gate) & v_ok
    mk_arr = jnp.stack([jnp.ceil(m_bound), head_ok.astype(jnp.float32)])

    all_fixed_local = jnp.all(head_ok).astype(jnp.int32)
    all_fixed_global = lax.pmin(all_fixed_local, axis_name=ring_axis) > 0
    return mk_arr, all_fixed_global


def ring_flash_attention_bhsd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    ring_axis: str = "ring",
    uly_axis: str | None = None,
    scale: float | None = None,
    q_seq_len: int | None = None,
    kv_seq_len: int | None = None,
    use_fixed_m: bool | None = None,
    qk_prescaled: bool | None = None,
    disable_bounds_checks: bool | None = None,
    skip_device_barrier: bool | None = None,
    zero_q_pad: bool | None = None,
    block_q_override: int | None = None,
    gate: float = FIXED_M_SAFE_BOUND,
    v_max_bound: float = RING_V_MAX_BOUND,
    v_ok: jax.Array | None = None,
    precomputed_stats: jax.Array | None = None,
    precomputed_stats_already_uly_exchanged: bool = False,
    interpret: bool = False,
    output_uly_split: int = 1,
    residual_fn: Callable[..., tuple[jax.Array, jax.Array, jax.Array]] = (
        residual_flash_attention_bhsd
    ),
) -> jax.Array:
    """Ring attention over ``(B, H, S_local, D)`` with optional fixed-m fast path.

    When ``use_fixed_m`` is ``False`` (the default unless
    ``VLLM_OMNI_TPU_RING_FIXED_M=1`` is set), delegates to the PR #38 online
    ring implementation for exact baseline parity.
    When ``output_uly_split > 1``, returns ``(U, B, H, S_local // U, D)`` in
    ``q.dtype`` so the caller can exchange ``U`` along major axis 0 via
    ``lax.all_to_all(..., split_axis=0, concat_axis=0, tiled=True)``.
    """
    if output_uly_split < 1:
        raise ValueError(f"output_uly_split must be >= 1, got {output_uly_split}")
    if output_uly_split > 1 and q.shape[2] % output_uly_split != 0:
        raise ValueError(
            f"Query seq len {q.shape[2]} must divide "
            f"output_uly_split={output_uly_split}"
        )
    eff_fixed_m = (
        _env_flag(RING_FIXED_M_ENV) if use_fixed_m is None else bool(use_fixed_m)
    )
    use_prescale = (
        _env_flag(ATTN_PRESCALE_ENV) if qk_prescaled is None else bool(qk_prescaled)
    )
    kv_orig_len = kv_seq_len if kv_seq_len is not None else k.shape[2]
    if (
        eff_fixed_m
        and residual_fn is residual_flash_attention_bhsd
        and kv_orig_len <= detect_spec().safe_kv_block
    ):
        # residual_flash_attention_bhsd disables fixed-m when kv_orig_len <=
        # block_kv and returns hop-dependent online m_curr, which must be merged
        # via LSE rather than summed in _accumulate_scan.
        eff_fixed_m = False
    if not eff_fixed_m:
        extra_online: dict[str, Any] = {}
        for k_name, k_val in (
            ("q_seq_len", q_seq_len),
            ("kv_seq_len", kv_seq_len),
            ("qk_prescaled", use_prescale),
            ("disable_bounds_checks", disable_bounds_checks),
            ("skip_device_barrier", skip_device_barrier),
            ("zero_q_pad", zero_q_pad),
            ("interpret", interpret),
        ):
            if _accepts_kwarg(residual_fn, k_name):
                extra_online[k_name] = k_val
        online_residual = (
            functools.partial(residual_fn, **extra_online)
            if extra_online
            else residual_fn
        )
        out_online = _online_ring_flash_attention_bhsd(
            q,
            k,
            v,
            ring_axis=ring_axis,
            scale=scale,
            residual_fn=online_residual,
        )
        if output_uly_split <= 1:
            return out_online
        return jnp.stack(_seq_slices(out_online, output_uly_split), axis=0)

    ring_size = lax.axis_size(ring_axis)
    head_dim = q.shape[-1]
    if use_prescale:
        score_scale = 1.0
    else:
        scale_factor = 1.0 / math.sqrt(head_dim) if scale is None else scale
        score_scale = scale_factor * LOG2_E

    supports_skip_cond = _accepts_kwarg(residual_fn, "skip_uniform_cond")

    def _call_residual(
        q_in: jax.Array,
        k_in: jax.Array,
        v_in: jax.Array,
        *,
        uniform: bool,
        mk_in: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        kwargs: dict[str, Any] = {
            "scale": scale,
            "q_seq_len": q_seq_len,
            "kv_seq_len": kv_seq_len,
            "use_fixed_m": True,
            "uniform_fixed_m": uniform,
            "mk": mk_in,
            "qk_prescaled": use_prescale,
            "disable_bounds_checks": disable_bounds_checks,
            "skip_device_barrier": skip_device_barrier,
            "zero_q_pad": zero_q_pad,
            "block_q_override": block_q_override,
            "interpret": interpret,
        }
        if uniform and supports_skip_cond:
            kwargs["skip_uniform_cond"] = True
        return residual_fn(q_in, k_in, v_in, **kwargs)

    if precomputed_stats is not None:
        if q.shape[1] != k.shape[1]:
            raise ValueError(
                "precomputed_stats requires equal Q and KV head counts, "
                f"got {q.shape[1]} vs {k.shape[1]}"
            )
        mk_arr, all_fixed_global = ring_fixed_m_operands_from_stats(
            precomputed_stats,
            head_dim=head_dim,
            score_scale=score_scale,
            ring_axis=ring_axis,
            uly_axis=uly_axis,
            kv_seq_len=kv_orig_len,
            gate=gate,
            v_max_bound=v_max_bound,
            precomputed_stats_already_uly_exchanged=(
                precomputed_stats_already_uly_exchanged
            ),
        )
    else:
        mk_arr, all_fixed_global = ring_fixed_m_operands(
            q,
            k,
            v,
            score_scale=score_scale,
            ring_axis=ring_axis,
            gate=gate,
            v_max_bound=v_max_bound,
            v_ok=v_ok,
            seq_axis=2,
            q_seq_len=q_seq_len,
            kv_seq_len=kv_seq_len,
        )

    if ring_size == 1:

        def _single_uniform(_: None) -> tuple[jax.Array, ...]:
            mk_u = jnp.stack([mk_arr[0], jnp.ones_like(mk_arr[0])])
            o_un, _, l_un = _call_residual(q, k, v, uniform=True, mk_in=mk_u)
            return _normalize_cast_slices(
                _seq_slices(o_un, output_uly_split),
                l_slices=_seq_slices(l_un, output_uly_split),
                dtype=q.dtype,
            )

        def _single_hybrid(_: None) -> tuple[jax.Array, ...]:
            o_un, m_un, l_un = _call_residual(q, k, v, uniform=False, mk_in=mk_arr)
            if output_uly_split <= 1:
                o_norm, _ = partial_to_lse(o_un, m_un, l_un)
                return (o_norm.astype(q.dtype),)
            parts: list[jax.Array] = []
            for o_u, m_u, l_u in zip(
                _seq_slices(o_un, output_uly_split),
                _seq_slices(m_un, output_uly_split),
                _seq_slices(l_un, output_uly_split),
            ):
                o_norm_u, _ = partial_to_lse(o_u, m_u, l_u)
                parts.append(o_norm_u.astype(q.dtype))
            return tuple(parts)

        single_parts = lax.cond(all_fixed_global, _single_uniform, _single_hybrid, None)
        return (
            single_parts[0]
            if output_uly_split <= 1
            else jnp.stack(single_parts, axis=0)
        )

    perm = [(i, (i + 1) % ring_size) for i in range(ring_size)]

    def _accumulate_scan(_: None) -> tuple[jax.Array, ...]:
        mk_uniform = jnp.stack([mk_arr[0], jnp.ones_like(mk_arr[0])])
        k_cur, v_cur = k, v
        o_slices: list[jax.Array] | None = None
        l_slices: list[jax.Array] | None = None
        for hop in range(ring_size):
            is_last = hop == ring_size - 1
            if not is_last:
                # Start next shard transfer before computing so ICI overlaps
                # the Pallas attention kernel; skip trailing hop rotation.
                k_next = lax.ppermute(k_cur, axis_name=ring_axis, perm=perm)
                v_next = lax.ppermute(v_cur, axis_name=ring_axis, perm=perm)
            o_curr, _, l_curr = _call_residual(
                q, k_cur, v_cur, uniform=True, mk_in=mk_uniform
            )
            # Slice per-hop tensors BEFORE summing and return a tuple out of
            # lax.cond (stacking outside) so XLA fuses per-slice accumulation,
            # normalization, and bf16 cast without materializing an S_total copy.
            o_parts = _seq_slices(o_curr, output_uly_split)
            l_parts = _seq_slices(l_curr, output_uly_split)
            if o_slices is None or l_slices is None:
                o_slices = list(o_parts)
                l_slices = list(l_parts)
            else:
                o_slices = [a + b for a, b in zip(o_slices, o_parts)]
                l_slices = [a + b for a, b in zip(l_slices, l_parts)]
            if not is_last:
                k_cur, v_cur = k_next, v_next
        assert o_slices is not None and l_slices is not None
        return _normalize_cast_slices(
            o_slices,
            l_slices=l_slices,
            dtype=q.dtype,
        )

    def _lse_scan(_: None) -> tuple[jax.Array, ...]:
        k_cur, v_cur = k, v
        o_slices: list[jax.Array] | None = None
        lse_slices: list[jax.Array] | None = None
        for hop in range(ring_size):
            is_last = hop == ring_size - 1
            if not is_last:
                k_next = lax.ppermute(k_cur, axis_name=ring_axis, perm=perm)
                v_next = lax.ppermute(v_cur, axis_name=ring_axis, perm=perm)
            o_curr, m_curr, l_curr = _call_residual(
                q, k_cur, v_cur, uniform=False, mk_in=mk_arr
            )
            o_parts = _seq_slices(o_curr, output_uly_split)
            m_parts = _seq_slices(m_curr, output_uly_split)
            l_parts = _seq_slices(l_curr, output_uly_split)
            if o_slices is None or lse_slices is None:
                o_slices, lse_slices = [], []
                for o_u, m_u, l_u in zip(o_parts, m_parts, l_parts):
                    op_u, lsep_u = partial_to_lse(o_u, m_u, l_u)
                    o_slices.append(op_u)
                    lse_slices.append(lsep_u)
            else:
                next_o: list[jax.Array] = []
                next_lse: list[jax.Array] = []
                for acc_o, acc_lse, o_u, m_u, l_u in zip(
                    o_slices, lse_slices, o_parts, m_parts, l_parts
                ):
                    op_u, lsep_u = partial_to_lse(o_u, m_u, l_u)
                    merged_o, merged_lse = merge_partials(acc_o, acc_lse, op_u, lsep_u)
                    next_o.append(merged_o)
                    next_lse.append(merged_lse)
                o_slices, lse_slices = next_o, next_lse
            if not is_last:
                k_cur, v_cur = k_next, v_next
        assert o_slices is not None
        return _normalize_cast_slices(o_slices, dtype=q.dtype)

    out_parts = lax.cond(all_fixed_global, _accumulate_scan, _lse_scan, None)
    return out_parts[0] if output_uly_split <= 1 else jnp.stack(out_parts, axis=0)


def ring_fixed_m_operands_uly_split(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    uly_size: int,
    score_scale: float,
    ring_axis: str,
    gate: float = FIXED_M_SAFE_BOUND,
    v_max_bound: float = RING_V_MAX_BOUND,
    v_ok: jax.Array | None = None,
    kv_seq_len: int | None = None,
    one_pass: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Ring-global fixed-m metadata directly over ``(B, U * H_u, S_local, D)``."""
    eff_one_pass = (
        _env_flag(RING_FIXED_M_1PASS_ENV) if one_pass is None else bool(one_pass)
    )
    b, uh_q, s_local, d_qk = query.shape
    _, uh_kv, _, d_v = value.shape
    h_q = uh_q // uly_size
    h_kv = uh_kv // uly_size
    s_total = uly_size * s_local
    eff_kv = s_total if kv_seq_len is None else kv_seq_len

    q5 = query.reshape(b, uly_size, h_q, s_local, d_qk)
    k5 = key.reshape(b, uly_size, h_kv, s_local, d_qk)
    v5 = value.reshape(b, uly_size, h_kv, s_local, d_v)

    valid_mask: jax.Array | None = None
    if eff_kv < s_total:
        if eff_kv <= 0:
            raise ValueError(f"kv_seq_len must be positive, got {eff_kv}")
        pos = (
            jnp.arange(uly_size, dtype=jnp.int32)[:, None] * s_local
            + jnp.arange(s_local, dtype=jnp.int32)[None, :]
        )
        valid_mask = (pos < eff_kv)[None, :, None, :]  # (1, U, 1, S_local)

    q_sq = (q5.astype(jnp.float32) ** 2).sum(axis=-1)
    if valid_mask is not None:
        q_sq = jnp.where(valid_mask, q_sq, 0.0)
    qn_max = jnp.sqrt(q_sq.max(axis=(0, 1, 3)))
    if score_scale != 1.0:
        qn_max = qn_max * abs(score_scale)

    k32 = k5.astype(jnp.float32)
    if valid_mask is not None:
        k_masked = jnp.where(valid_mask[..., None], k32, 0.0)
        k_mean_local = k_masked.sum(axis=(1, 3), keepdims=True) / float(eff_kv)
    else:
        k_masked = k32
        k_mean_local = k32.mean(axis=(1, 3), keepdims=True)
    k_mean_global = lax.pmean(k_mean_local, axis_name=ring_axis)
    kn_mean_norm = jnp.sqrt((k_mean_global**2).sum(axis=-1)).max(axis=(0, 1, 3))

    if eff_one_pass:
        k_sq = (k_masked * k_masked).sum(axis=-1)
        kn_max = jnp.sqrt(lax.pmax(k_sq.max(axis=(0, 1, 3)), axis_name=ring_axis))
        rep = qn_max.shape[0] // kn_max.shape[0]
        if rep > 1:
            kn_max = jnp.repeat(kn_max, rep)
            kn_mean_norm = jnp.repeat(kn_mean_norm, rep)
        m_bound = qn_max * kn_max
        gate_bound = qn_max * (kn_max + kn_mean_norm)
    else:
        k_cent = k32 - k_mean_global
        if valid_mask is not None:
            k_cent = jnp.where(valid_mask[..., None], k_cent, 0.0)
        k_cent_sq = (k_cent * k_cent).sum(axis=-1)
        kn_cent_max = jnp.sqrt(
            lax.pmax(k_cent_sq.max(axis=(0, 1, 3)), axis_name=ring_axis)
        )
        rep = qn_max.shape[0] // kn_cent_max.shape[0]
        if rep > 1:
            kn_cent_max = jnp.repeat(kn_cent_max, rep)
            kn_mean_norm = jnp.repeat(kn_mean_norm, rep)
        m_bound = qn_max * (kn_cent_max + kn_mean_norm)
        gate_bound = qn_max * (kn_cent_max + 2.0 * kn_mean_norm)

    if v_ok is None:
        v_abs = jnp.abs(v5)
        if valid_mask is not None:
            v_abs = jnp.where(
                valid_mask[..., None], v_abs, jnp.asarray(0, dtype=v_abs.dtype)
            )
        v_max_local = jnp.max(v_abs).astype(jnp.float32)
        v_max_global = lax.pmax(v_max_local, axis_name=ring_axis)
        v_ok = v_max_global <= v_max_bound

    head_ok = (gate_bound <= gate) & v_ok
    mk_arr = jnp.stack([jnp.ceil(m_bound), head_ok.astype(jnp.float32)])
    all_fixed_local = jnp.all(head_ok).astype(jnp.int32)
    all_fixed_global = lax.pmin(all_fixed_local, axis_name=ring_axis) > 0
    return mk_arr, all_fixed_global


def ring_flash_attention_uly_split_bhsd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    uly_size: int,
    ring_axis: str = "ring",
    uly_axis: str | None = None,
    scale: float | None = None,
    kv_seq_len: int | None = None,
    qk_prescaled: bool | None = None,
    disable_bounds_checks: bool | None = None,
    skip_device_barrier: bool | None = None,
    zero_q_pad: bool | None = None,
    block_q_override: int | None = None,
    gate: float = FIXED_M_SAFE_BOUND,
    v_max_bound: float = RING_V_MAX_BOUND,
    v_ok: jax.Array | None = None,
    precomputed_stats: jax.Array | None = None,
    precomputed_stats_already_uly_exchanged: bool = False,
    fuse_final_norm: bool | None = None,
    use_megakernel: bool = True,
    interpret: bool = False,
    residual_fn: Callable[..., tuple[jax.Array, jax.Array, jax.Array]] = (
        residual_flash_attention_uly_split_bhsd
    ),
) -> jax.Array:
    """Ring attention directly over native Ulysses-split ``(B, U*H_u, S_local, D)``.

    Returns ``(B, U * H_u, D, S_local)`` in ``q.dtype`` (``S_local`` minor) so
    the caller can run ``lax.all_to_all(..., split_axis=0, concat_axis=0)`` with
    zero SparseCore layout transposes and zero output slicing/stacking.
    """
    ring_size = lax.axis_size(ring_axis)
    head_dim = q.shape[-1]
    if (
        use_megakernel
        and residual_fn is residual_flash_attention_uly_split_bhsd
        and ring_size == 2
        and can_use_uly_split_residual(
            q.shape[2],
            kv_seq_len,
            uly_size,
            head_dim,
            zero_q_pad=zero_q_pad,
            block_q_override=block_q_override,
        )
    ):
        from vllm_omni_torchtpu.kernels.megakernels import attn_v4 as _attn_v4

        if _attn_v4.attn_v4_enabled():
            return _attn_v4.ring_flash_attention_uly_split_v4(
                q,
                k,
                v,
                uly_size=uly_size,
                ring_axis=ring_axis,
                uly_axis=uly_axis,
                scale=scale,
                kv_seq_len=kv_seq_len,
                qk_prescaled=qk_prescaled,
                disable_bounds_checks=disable_bounds_checks,
                skip_device_barrier=skip_device_barrier,
                zero_q_pad=zero_q_pad,
                block_q_override=block_q_override,
                gate=gate,
                v_max_bound=v_max_bound,
                v_ok=v_ok,
                precomputed_stats=precomputed_stats,
                precomputed_stats_already_uly_exchanged=(
                    precomputed_stats_already_uly_exchanged
                ),
                fuse_final_norm=fuse_final_norm,
                rev_d2d=False,
                interpret=interpret,
            )

        from vllm_omni_torchtpu.kernels.megakernels import attn_v3 as _attn_v3

        if _attn_v3.attn_v3_enabled():
            return _attn_v3.ring_flash_attention_uly_split_v3(
                q,
                k,
                v,
                uly_size=uly_size,
                ring_axis=ring_axis,
                uly_axis=uly_axis,
                scale=scale,
                kv_seq_len=kv_seq_len,
                qk_prescaled=qk_prescaled,
                disable_bounds_checks=disable_bounds_checks,
                skip_device_barrier=skip_device_barrier,
                zero_q_pad=zero_q_pad,
                block_q_override=block_q_override,
                gate=gate,
                v_max_bound=v_max_bound,
                v_ok=v_ok,
                precomputed_stats=precomputed_stats,
                precomputed_stats_already_uly_exchanged=(
                    precomputed_stats_already_uly_exchanged
                ),
                fuse_final_norm=fuse_final_norm,
                rev_d2d=False,
                interpret=bool(interpret),
            )

    use_prescale = (
        _env_flag(ATTN_PRESCALE_ENV) if qk_prescaled is None else bool(qk_prescaled)
    )
    if use_prescale:
        score_scale = 1.0
    else:
        scale_factor = 1.0 / math.sqrt(head_dim) if scale is None else scale
        score_scale = scale_factor * LOG2_E

    if precomputed_stats is not None:
        if q.shape[1] != k.shape[1]:
            raise ValueError(
                "precomputed_stats requires equal Q and KV head counts, "
                f"got {q.shape[1]} vs {k.shape[1]}"
            )
        kv_orig_len = uly_size * q.shape[2] if kv_seq_len is None else kv_seq_len
        mk_arr, all_fixed_global = ring_fixed_m_operands_from_stats(
            precomputed_stats,
            head_dim=head_dim,
            score_scale=score_scale,
            ring_axis=ring_axis,
            uly_axis=uly_axis,
            kv_seq_len=kv_orig_len,
            gate=gate,
            v_max_bound=v_max_bound,
            precomputed_stats_already_uly_exchanged=(
                precomputed_stats_already_uly_exchanged
            ),
        )
    else:
        mk_arr, all_fixed_global = ring_fixed_m_operands_uly_split(
            q,
            k,
            v,
            uly_size=uly_size,
            score_scale=score_scale,
            ring_axis=ring_axis,
            gate=gate,
            v_max_bound=v_max_bound,
            v_ok=v_ok,
            kv_seq_len=kv_seq_len,
        )

    eff_fuse_norm = (
        ring_ulysses_fuse_final_norm_enabled()
        and residual_fn is residual_flash_attention_uly_split_bhsd
        if fuse_final_norm is None
        else bool(fuse_final_norm)
    )

    def _call_residual(
        q_in: jax.Array,
        k_in: jax.Array,
        v_in: jax.Array,
        *,
        uniform: bool,
        mk_in: jax.Array,
        o_init: jax.Array | None = None,
        l_init: jax.Array | None = None,
        emit_norm_dtype: Any | None = None,
        raw_l: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        extra: dict[str, Any] = {}
        if o_init is not None or l_init is not None:
            extra["o_init"] = o_init
            extra["l_init"] = l_init
        if emit_norm_dtype is not None:
            extra["emit_norm_dtype"] = emit_norm_dtype
        if raw_l:
            extra["raw_l"] = True
        return residual_fn(
            q_in,
            k_in,
            v_in,
            uly_size=uly_size,
            mk=mk_in,
            scale=scale,
            kv_seq_len=kv_seq_len,
            uniform_fixed_m=uniform,
            qk_prescaled=use_prescale,
            disable_bounds_checks=disable_bounds_checks,
            skip_device_barrier=skip_device_barrier,
            zero_q_pad=zero_q_pad,
            block_q_override=block_q_override,
            interpret=interpret,
            **extra,
        )

    if ring_size == 1:

        def _single_uniform(_: None) -> jax.Array:
            mk_u = jnp.stack([mk_arr[0], jnp.ones_like(mk_arr[0])])
            if eff_fuse_norm:
                out, _, _ = _call_residual(
                    q, k, v, uniform=True, mk_in=mk_u, emit_norm_dtype=q.dtype
                )
                return out
            o_un, _, l_un = _call_residual(q, k, v, uniform=True, mk_in=mk_u)
            l_safe = jnp.maximum(l_un, LSE_EPS)
            return jnp.where(l_un > 0.0, o_un / l_safe, 0.0).astype(q.dtype)

        def _single_hybrid(_: None) -> jax.Array:
            o_un, m_un, l_un = _call_residual(q, k, v, uniform=False, mk_in=mk_arr)
            o_norm, _ = partial_to_lse(o_un, m_un, l_un)
            return o_norm.astype(q.dtype)

        return lax.cond(all_fixed_global, _single_uniform, _single_hybrid, None)

    perm = [(i, (i + 1) % ring_size) for i in range(ring_size)]

    def _accumulate_scan(_: None) -> jax.Array:
        mk_uniform = jnp.stack([mk_arr[0], jnp.ones_like(mk_arr[0])])
        k_cur, v_cur = k, v
        if eff_fuse_norm:
            o_acc: jax.Array | None = None
            l_acc: jax.Array | None = None
            for hop in range(ring_size):
                is_last = hop == ring_size - 1
                if not is_last:
                    k_next = lax.ppermute(k_cur, axis_name=ring_axis, perm=perm)
                    v_next = lax.ppermute(v_cur, axis_name=ring_axis, perm=perm)
                o_curr, _, l_curr = _call_residual(
                    q,
                    k_cur,
                    v_cur,
                    uniform=True,
                    mk_in=mk_uniform,
                    o_init=o_acc,
                    l_init=l_acc,
                    emit_norm_dtype=q.dtype if is_last else None,
                    raw_l=not is_last,
                )
                o_acc, l_acc = o_curr, l_curr
                if not is_last:
                    k_cur, v_cur = k_next, v_next
            assert o_acc is not None
            return o_acc

        o_sum: jax.Array | None = None
        l_sum: jax.Array | None = None
        for hop in range(ring_size):
            is_last = hop == ring_size - 1
            if not is_last:
                k_next = lax.ppermute(k_cur, axis_name=ring_axis, perm=perm)
                v_next = lax.ppermute(v_cur, axis_name=ring_axis, perm=perm)
            o_curr, _, l_curr = _call_residual(
                q, k_cur, v_cur, uniform=True, mk_in=mk_uniform
            )
            if o_sum is None or l_sum is None:
                o_sum = o_curr
                l_sum = l_curr
            else:
                o_sum = o_sum + o_curr
                l_sum = l_sum + l_curr
            if not is_last:
                k_cur, v_cur = k_next, v_next
        assert o_sum is not None and l_sum is not None
        l_safe = jnp.maximum(l_sum, LSE_EPS)
        return jnp.where(l_sum > 0.0, o_sum / l_safe, 0.0).astype(q.dtype)

    def _lse_scan(_: None) -> jax.Array:
        k_cur, v_cur = k, v
        o_acc: jax.Array | None = None
        lse_acc: jax.Array | None = None
        for hop in range(ring_size):
            is_last = hop == ring_size - 1
            if not is_last:
                k_next = lax.ppermute(k_cur, axis_name=ring_axis, perm=perm)
                v_next = lax.ppermute(v_cur, axis_name=ring_axis, perm=perm)
            o_curr, m_curr, l_curr = _call_residual(
                q, k_cur, v_cur, uniform=False, mk_in=mk_arr
            )
            o_part, lse_part = partial_to_lse(o_curr, m_curr, l_curr)
            if o_acc is None or lse_acc is None:
                o_acc, lse_acc = o_part, lse_part
            else:
                o_acc, lse_acc = merge_partials(o_acc, lse_acc, o_part, lse_part)
            if not is_last:
                k_cur, v_cur = k_next, v_next
        assert o_acc is not None
        return o_acc.astype(q.dtype)

    return lax.cond(all_fixed_global, _accumulate_scan, _lse_scan, None)


def ring_flash_attention_bshd(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    ring_axis: str = "ring",
    scale: float | None = None,
    q_seq_len: int | None = None,
    kv_seq_len: int | None = None,
    use_fixed_m: bool | None = None,
    qk_prescaled: bool | None = None,
    disable_bounds_checks: bool | None = None,
    skip_device_barrier: bool | None = None,
    zero_q_pad: bool | None = None,
    block_q_override: int | None = None,
    gate: float = FIXED_M_SAFE_BOUND,
    v_max_bound: float = RING_V_MAX_BOUND,
    v_ok: jax.Array | None = None,
    interpret: bool = False,
    residual_fn: Callable[..., tuple[jax.Array, jax.Array, jax.Array]] = (
        residual_flash_attention_bhsd
    ),
) -> jax.Array:
    """Ring attention over ``(B, S_local, H, D)`` inputs inside ``shard_map``."""
    out = ring_flash_attention_bhsd(
        jnp.swapaxes(query, 1, 2),
        jnp.swapaxes(key, 1, 2),
        jnp.swapaxes(value, 1, 2),
        ring_axis=ring_axis,
        scale=scale,
        q_seq_len=q_seq_len,
        kv_seq_len=kv_seq_len,
        use_fixed_m=use_fixed_m,
        qk_prescaled=qk_prescaled,
        disable_bounds_checks=disable_bounds_checks,
        skip_device_barrier=skip_device_barrier,
        zero_q_pad=zero_q_pad,
        block_q_override=block_q_override,
        gate=gate,
        v_max_bound=v_max_bound,
        v_ok=v_ok,
        interpret=interpret,
        residual_fn=residual_fn,
    )
    return jnp.swapaxes(out, 1, 2)
