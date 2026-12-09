# Copyright 2026 The SGLang Authors.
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
# Adapted from sglang-torchtpu sglang_tpu/multimodal_gen/diffusion_ring_attention.py
# (Apache-2.0).
"""TPU Pallas diffusion ring attention with ICI DMA hops and hybrid fixed-m."""

import functools
import inspect
import math
import os
from collections.abc import Mapping
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from vllm_torchtpu.envs import env_bool

LOG2_E = 1.44269504
FIXED_M_RECENTER = 88.0
FIXED_M_SAFE_BOUND = 213.0
FIXED_M_RING_SAFE_BOUND = FIXED_M_SAFE_BOUND / 2.0
DEFAULT_MAX_V_BOUND = 256.0
DEFAULT_LSE_EPS = 1e-20

DEFAULT_MASK_VALUE = -0.7 * float(np.finfo(np.float32).max)
NUM_SUBLANES = 8
NT_DIM_NUMBERS = (((1,), (1,)), ((), ()))
SV_DIM_NUMBERS = (((0,), (0,)), ((), ()))

_COLLECTIVE_ID = 8
VMEM_LIMIT_BYTES = 64 * 2**20
_LANE = 128

_DEFAULT_BLOCK_Q = 512
_DEFAULT_BLOCK_KV = 2048
_INLINE_TAIL_DEFAULT_BKV = 2304
_INLINE_TAIL_ONLINE_BKV_COMPUTE_IN = 256
_UNTUNED_VMEM_BUDGET = 56 * 2**20
_V7X_VMEM_CAP_BYTES = int(63.94 * 2**20)
_HYBRID_RAGGED_SCORE_LIMIT = 8_700_000
_HAS_SKIP_BARRIER = (
    "skip_device_barrier" in inspect.signature(pltpu.CompilerParams).parameters
)


def _inline_tail_enabled() -> bool:
    return bool(env_bool("VLLM_OMNI_RING_INLINE_TAIL", False)())


def _skip_barrier_enabled() -> bool:
    return bool(env_bool("VLLM_OMNI_RING_SKIP_BARRIER", False)())


def _lse_eps() -> float:
    raw = os.environ.get("VLLM_OMNI_TPU_ATTN_LSE_EPS", "").strip()
    return float(raw) if raw else DEFAULT_LSE_EPS


def _inline_tail_bkv() -> int:
    raw = os.environ.get("VLLM_OMNI_RING_INLINE_TAIL_BKV", "").strip()
    if not raw:
        return _INLINE_TAIL_DEFAULT_BKV
    bkv = int(raw)
    if bkv <= 0 or bkv % _LANE != 0:
        raise ValueError(
            f"VLLM_OMNI_RING_INLINE_TAIL_BKV must be a positive multiple of "
            f"{_LANE}, got {bkv}"
        )
    return bkv


def _inline_tail_bkv_compute(
    block_q: int, block_q_sub: int, block_kv: int, head_dim: int
) -> int:
    if (
        estimate_vmem_bytes(
            block_q,
            block_q_sub,
            block_kv,
            block_kv,
            single_buffered_q=True,
            head_dim=head_dim,
        )
        <= _V7X_VMEM_CAP_BYTES
    ):
        return block_kv
    for c in range(block_kv - _LANE, _LANE - 1, -_LANE):
        if block_kv % c == 0 and (
            estimate_vmem_bytes(
                block_q,
                block_q_sub,
                block_kv,
                c,
                single_buffered_q=True,
                head_dim=head_dim,
            )
            <= _V7X_VMEM_CAP_BYTES
        ):
            return c
    return _LANE


def _inline_tail_online_bkv_compute_in() -> int:
    raw = os.environ.get("VLLM_OMNI_RING_INLINE_TAIL_ONLINE_BKV_COMPUTE", "").strip()
    return int(raw) if raw else _INLINE_TAIL_ONLINE_BKV_COMPUTE_IN


# Tuned (block_q, block_kv, block_kv_compute, block_q_sub) tiles on TPU v7x
# keyed by (ring_size, shard_len).
_TUNED_BLOCKS: dict[tuple[int, int], tuple[int, int, int, int]] = {
    (8, 4950): (5120, 2560, 2560, 2560),
    (8, 9450): (9600, 2560, 2560, 3200),
    (8, 13950): (14080, 3584, 3584, 2816),
    (8, 18450): (18816, 2688, 2688, 2688),
    (8, 22950): (23040, 2560, 2560, 2560),
    (4, 9900): (9984, 2560, 2560, 3328),
    (4, 18900): (19200, 3328, 3328, 3200),
    (4, 27900): (28160, 2816, 2816, 2816),
    (4, 36900): (18560, 8192, 2048, 3712),
    (4, 45900): (23040, 2560, 2560, 2560),
    (8, 2145): (2304, 2048, 2048, 1152),
    (8, 4095): (4096, 4096, 4096, 2048),
    (8, 6045): (6144, 6144, 2048, 3072),
    (8, 7995): (8192, 2048, 2048, 4096),
    (8, 9945): (9984, 2048, 2048, 3328),
    (4, 4290): (4352, 4352, 4352, 2176),
    (4, 8190): (8192, 8192, 4096, 2048),
    (4, 12090): (12160, 2432, 2432, 2432),
    (4, 15990): (16000, 2816, 2816, 3200),
    (4, 19890): (19968, 5632, 5632, 1536),
}

# Pure online-softmax tiles when use_fixed_m is False.
_TUNED_ONLINE_BLOCKS: dict[tuple[int, int], tuple[int, int, int, int]] = {
    (4, 8190): (8448, 4096, 4096, 2816),
    (4, 12090): (12544, 6144, 6144, 1792),
    (4, 15990): (16128, 6144, 2048, 5376),
    (4, 19890): (19968, 3328, 3328, 3328),
    (4, 9900): (9984, 3584, 3584, 3328),
    (4, 18900): (19200, 2816, 2816, 3840),
    (4, 36900): (37632, 1024, 1024, 5376),
    (4, 45900): (23040, 3072, 3072, 2304),
}


def auto_block_q_sub(
    block_q: int, lane: int = _LANE, max_q_sub: int | None = None
) -> int:
    """Return the largest lane-multiple divisor of block_q within ceiling."""
    ceiling = max(lane, (block_q // 4) // lane * lane)
    if max_q_sub is not None:
        ceiling = min(ceiling, max_q_sub)
    q_sub = lane
    d = lane
    while d <= block_q:
        if block_q % d == 0:
            if d <= ceiling:
                q_sub = d
            else:
                break
        d += lane
    return q_sub


_SINGLE_BUFFER_Q_MIN = 4608


def is_single_buffered_q(block_q: int, shard_len: int) -> bool:
    """Return True when Q/Out use pl.Buffered(1) on whole-shard tiles > 4608."""
    return block_q >= shard_len and block_q > _SINGLE_BUFFER_Q_MIN


def estimate_vmem_bytes(
    block_q: int,
    block_q_sub: int,
    block_kv: int,
    block_kv_compute: int | None = None,
    *,
    single_buffered_q: bool = True,
    head_dim: int = 128,
) -> int:
    """Estimate scoped-VMEM usage in bytes on TPU v7x."""
    if block_kv_compute is None:
        block_kv_compute = block_kv
    scale = head_dim / 128.0
    ml_bytes_per_row = 2.0 * NUM_SUBLANES * 4.0
    per_row_128 = 1128.8 if single_buffered_q else 1661.9
    per_row = ml_bytes_per_row + (per_row_128 - ml_bytes_per_row) * scale
    est = (
        per_row * block_q
        + 4.28 * block_q_sub * block_kv_compute
        + 1274.0 * scale * block_kv
        - 5.99 * 2**20 * scale
    )
    return max(0, int(est + 0.999999))


def _untuned_q_sub(
    block_q: int,
    block_kv: int,
    head_dim: int,
    *,
    single_buffered_q: bool = True,
) -> int:
    """Choose block_q_sub so the score tile fits within the VMEM budget."""
    min_vmem = estimate_vmem_bytes(
        block_q,
        _LANE,
        block_kv,
        block_kv,
        single_buffered_q=single_buffered_q,
        head_dim=head_dim,
    )
    if min_vmem > _UNTUNED_VMEM_BUDGET:
        raise ValueError(
            f"ring attention block_q={block_q} exceeds the "
            f"{_UNTUNED_VMEM_BUDGET // 2**20} MiB VMEM budget"
        )
    ceiling = max(_LANE, (block_q // 4) // _LANE * _LANE)
    q_sub = _LANE
    for d in range(_LANE, ceiling + 1, _LANE):
        if block_q % d == 0:
            if (
                estimate_vmem_bytes(
                    block_q,
                    d,
                    block_kv,
                    block_kv,
                    single_buffered_q=single_buffered_q,
                    head_dim=head_dim,
                )
                <= _UNTUNED_VMEM_BUDGET
            ):
                q_sub = d
            else:
                break
    return q_sub


def select_untuned_blocks(
    shard_len: int,
    *,
    use_fixed_m: bool | None = None,
    head_dim: int = 128,
) -> tuple[int, int, int, int]:
    """Select (block_q, block_kv, block_kv_compute, block_q_sub) for a shard."""
    fixed_m = use_fixed_m is not False
    r0_full = max(_LANE, -(-shard_len // _LANE) * _LANE)
    max_bkv = 4096 if shard_len >= 7500 else 6144
    bkv_ladder = tuple(
        b
        for b in (
            1024,
            1280,
            1536,
            1792,
            2048,
            2304,
            2560,
            2816,
            3072,
            3328,
            3584,
            3840,
            4096,
            4608,
            5120,
            5632,
            6144,
        )
        if b <= max_bkv
    )
    bkv_aligned = {
        (((shard_len + n - 1) // n + _LANE - 1) // _LANE) * _LANE for n in range(1, 20)
    }
    bkv_cands = sorted(
        {b for b in bkv_ladder if b <= r0_full}
        | {b for b in bkv_aligned if 1024 <= b <= min(r0_full, max_bkv)}
    )
    if not bkv_cands:
        bkv_cands = [min(r0_full, _DEFAULT_BLOCK_KV)]

    if shard_len <= 34_000:
        pass_counts = [1, max(2, -(-shard_len // 23040))]
    else:
        pass_counts = [max(2, -(-shard_len // 23040))]
    vmem_budget = int(0.94 * _V7X_VMEM_CAP_BYTES)

    for n_passes in pass_counts:
        target_q = -(-shard_len // n_passes)
        r0 = -(-target_q // _LANE) * _LANE
        max_pad = 0.035 if target_q >= 4096 else 0.06
        r_max = max(r0, -(-int(target_q * (1.0 + max_pad)) // _LANE) * _LANE)
        q_blocks = range(r0, r_max + 1, _LANE)

        best_score = float("inf")
        best_tuple: tuple[int, int, int, int] | None = None

        for bq in q_blocks:
            single_buf = is_single_buffered_q(bq, shard_len)
            qs_cap = (3840 if target_q >= 7500 else 4096) if fixed_m else 3840
            max_qs = min(qs_cap, max(_LANE, (bq // 2) // _LANE * _LANE))
            min_qs = min(1536, max(_LANE, (bq // 8) // _LANE * _LANE))
            q_subs = [
                d
                for d in range(_LANE, max_qs + 1, _LANE)
                if bq % d == 0 and d >= min_qs
            ]
            if not q_subs:
                continue
            for qs in q_subs:
                n_q = bq // qs
                for bkv in bkv_cands:
                    bkvc_list = [bkv]
                    # Only split bkv when one KV block covers the shard (IMEM limit).
                    if bkv >= shard_len and bkv >= 4096:
                        for c in (2048, 2560, 3072):
                            if c < bkv and bkv % c == 0:
                                bkvc_list.append(c)
                    for bkvc in bkvc_list:
                        if (
                            estimate_vmem_bytes(
                                bq,
                                qs,
                                bkv,
                                bkvc,
                                single_buffered_q=single_buf,
                                head_dim=head_dim,
                            )
                            > vmem_budget
                        ):
                            continue
                        if (
                            fixed_m
                            and (shard_len % bkv != 0)
                            and (qs * bkvc > _HYBRID_RAGGED_SCORE_LIMIT)
                        ):
                            continue
                        n_kv = -(-shard_len // bkv)
                        kv_pad_ratio = (n_kv * bkv) / shard_len
                        q_pad_ratio = (n_passes * bq) / shard_len
                        n_compute = n_kv * (bkv // bkvc)
                        score = (
                            q_pad_ratio * kv_pad_ratio
                            + 0.0060 * n_kv
                            + 0.0025 * n_compute
                            + 0.0022 * n_q
                        )
                        if score < best_score:
                            best_score = score
                            best_tuple = (bq, bkv, bkvc, qs)

        if best_tuple is not None:
            return best_tuple

    bkv = min(r0_full, _DEFAULT_BLOCK_KV)
    qs = _untuned_q_sub(
        r0_full,
        bkv,
        head_dim,
        single_buffered_q=is_single_buffered_q(r0_full, shard_len),
    )
    return (r0_full, bkv, bkv, qs)


def _pad_to_len(tensor: Any, target_len: int, axis: int) -> Any:
    pad = target_len - tensor.shape[axis]
    if pad <= 0:
        return tensor
    widths = [(0, 0)] * tensor.ndim
    widths[axis] = (0, pad)
    return jnp.pad(tensor, widths)


def _pad_seq(tensor: Any, multiple: int, axis: int) -> Any:
    target_len = -(-tensor.shape[axis] // multiple) * multiple
    return _pad_to_len(tensor, target_len, axis)


def max_row_norm_per_head(x: Any, *, seq_axis: int = 2) -> Any:
    """Max L2 row norm per head over batch and sequence."""
    return jnp.sqrt((x.astype(jnp.float32) ** 2).sum(axis=-1)).max(axis=(0, seq_axis))


def max_row_norm_sq_per_head(x: Any, *, seq_axis: int = 2) -> Any:
    """Max squared L2 row norm per head over batch and sequence."""
    return (x.astype(jnp.float32) ** 2).sum(axis=-1).max(axis=(0, seq_axis))


def max_row_norm_sq_per_q_block(q_padded_bhsd: Any, q_block_size: int) -> Any:
    """Max squared L2 row norm per ``(head, Q-block)`` from ``(B, H, S_pad, D)``."""
    batch, num_heads, s_pad, _ = q_padded_bhsd.shape
    if s_pad % q_block_size != 0:
        raise ValueError(
            f"s_pad ({s_pad}) must be divisible by q_block_size ({q_block_size})"
        )
    num_q_blocks = s_pad // q_block_size
    row_sq = (q_padded_bhsd.astype(jnp.float32) ** 2).sum(axis=-1)
    return row_sq.reshape(batch, num_heads, num_q_blocks, q_block_size).max(axis=(0, 3))


def fixed_m_dtype_is_safe(dtype: Any, recenter: float) -> bool:
    """Whether ``dtype`` can hold fixed-m weights up to ``2**recenter``."""
    return float(jnp.finfo(jnp.dtype(dtype)).maxexp) > float(recenter)


def get_fixed_m_constants(
    kv_seq_len: int,
    v_max_bound: float = DEFAULT_MAX_V_BOUND,
) -> tuple[float, float]:
    """Return exact ``(recenter_C, safe_bound)`` for total KV length ``kv_seq_len``.

    Assumes ``max(|V|) <= v_max_bound`` (default ``DEFAULT_MAX_V_BOUND = 256.0``)
    so that ``log2(kv_seq_len) + ceil(log2(v_max_bound)) + recenter <= 127.0``
    prevents FP32 overflow in the unnormalized output accumulator while
    ``recenter - 2 * safe_bound >= -125.0`` prevents subnormal underflow.
    """
    if kv_seq_len <= 0:
        raise ValueError(f"kv_seq_len must be positive, got {kv_seq_len}")
    if v_max_bound <= 0.0:
        raise ValueError(f"v_max_bound must be positive, got {v_max_bound}")
    output_headroom_bits = float(max(0, math.ceil(math.log2(float(v_max_bound)))))
    max_accumulation_bits = float(math.ceil(math.log2(float(kv_seq_len))))
    recenter = 128.0 - max_accumulation_bits - output_headroom_bits - 1.0
    safe_window = recenter + 125.0
    safe_bound = float(int(safe_window // 2))
    if recenter <= 0.0 or safe_bound <= 0.0:
        raise ValueError(
            f"No positive fixed-m headroom for kv_seq_len={kv_seq_len}, "
            f"v_max_bound={v_max_bound} "
            f"(recenter={recenter}, safe_bound={safe_bound})"
        )
    return recenter, safe_bound


def ring_fixed_m_operands(
    qn_max: Any,
    mk_h: Any,
    *,
    safe_bound: float | None = None,
    recenter: float | None = None,
) -> Any:
    """Build the (2, heads) scalar-prefetch array for hybrid/uniform fixed-m."""
    bound = qn_max * mk_h
    if safe_bound is None and recenter is None:
        eff_safe = FIXED_M_RING_SAFE_BOUND
    elif safe_bound is not None:
        eff_safe = safe_bound
    else:
        assert recenter is not None
        eff_safe = float(int((recenter + 125.0) // 2))
    # Keep row 0 constant so scalar prefetch stays off Mosaic's critical path
    # and heads with bound < eff_safe retain 2^(eff_safe - bound) extra |V|
    # overflow headroom.
    m = jnp.full_like(bound, float(math.floor(eff_safe)))
    return jnp.stack([m, (bound <= eff_safe).astype(jnp.float32)])


def ring_fixed_m_operands_per_q_block(
    qn_max_sq: Any,
    mk_h_sq: Any,
    *,
    safe_bound: float,
    recenter: float,
    v_ok: Any = True,
) -> Any:
    """Build the ``(2, num_q_heads, num_q_blocks)`` scalar-prefetch array.

    Row 0 stores the precomputed per-``(head, Q-block)`` stabilizer
    ``m_B = ceil(sqrt(bound_blocks_sq)) - recenter`` (finite even on rejected
    blocks where row 1 is ``0.0``). Row 1 stores the squared-norm eligibility
    predicate ``(bound_blocks_sq <= safe_bound**2) & v_ok``.
    """
    if qn_max_sq.ndim != 2:
        raise ValueError(
            f"qn_max_sq must be 2D (num_q_heads, num_q_blocks), got {qn_max_sq.shape}"
        )
    if mk_h_sq.ndim != 1:
        raise ValueError(
            f"mk_h_sq must be 1D (num_kv_heads,) or (num_q_heads,), got {mk_h_sq.shape}"
        )
    num_q_heads = qn_max_sq.shape[0]
    if mk_h_sq.shape[0] != num_q_heads:
        if num_q_heads % mk_h_sq.shape[0] != 0:
            raise ValueError(
                f"num_q_heads ({num_q_heads}) must be divisible by "
                f"mk_h_sq.shape[0] ({mk_h_sq.shape[0]})"
            )
        mk_h_sq = jnp.repeat(mk_h_sq, num_q_heads // mk_h_sq.shape[0], axis=0)
    bound_blocks_sq = qn_max_sq * mk_h_sq[:, None]
    safe_bound_sq = float(safe_bound) ** 2
    v_gate = jnp.asarray(v_ok, dtype=jnp.bool_)
    fixed_ok = (bound_blocks_sq <= safe_bound_sq) & v_gate
    safe_clamped_sq = jnp.where(fixed_ok, jnp.maximum(bound_blocks_sq, 0.0), 0.0)
    m_base = jnp.ceil(jnp.sqrt(safe_clamped_sq)) - float(recenter)
    return jnp.stack([m_base, fixed_ok.astype(jnp.float32)], axis=0)


def fixed_m_update(qk: Any, v: Any, m: Any) -> tuple[Any, Any]:
    """Compute one KV sub-block's softmax sum and output at a pinned m."""
    s_curr = jnp.exp2(qk - m)
    s_cast = s_curr.astype(jnp.bfloat16)
    l_curr = s_curr.sum(axis=0, keepdims=True).astype(jnp.float32)
    o_curr = lax.dot_general(
        v, s_cast, SV_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    return l_curr, o_curr


def online_update(qk: Any, v: Any, m_prev: Any) -> tuple[Any, Any, Any, Any]:
    """Compute one KV sub-block's online-softmax terms."""
    m_curr = qk.max(axis=0)[None, :]
    m_next = jnp.maximum(m_prev, m_curr)
    s_curr = jnp.exp2(qk - m_next[0:1])
    s_cast = s_curr.astype(jnp.bfloat16)
    l_curr = s_curr.sum(axis=0, keepdims=True)
    alpha = jnp.exp2(m_prev - m_next)
    o_curr = lax.dot_general(
        v, s_cast, SV_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    return m_next, alpha, l_curr, o_curr


class Blocks(NamedTuple):
    """Resolved tiling for one ring attention launch."""

    block_q: int
    block_kv: int
    block_kv_compute: int
    block_kv_compute_in: int
    block_q_sub: int | None

    @classmethod
    def for_shard(
        cls,
        shard_len: int,
        ring_size: int,
        pinned: Mapping[str, Any] | None = None,
        head_dim: int = 128,
        *,
        use_fixed_m: bool | None = None,
    ) -> "Blocks":
        pinned = {k: v for k, v in (pinned or {}).items() if v is not None}
        key = (ring_size, shard_len)
        inline_tail_4_18900 = (
            _inline_tail_enabled()
            and key == (4, 18900)
            and not pinned.keys()
            & {"block_q", "block_kv", "block_kv_compute", "block_q_sub"}
        )
        tuned = (
            (_TUNED_ONLINE_BLOCKS.get(key) or _TUNED_BLOCKS.get(key))
            if use_fixed_m is False
            else _TUNED_BLOCKS.get(key)
        )
        block_q_sub: int | None
        if inline_tail_4_18900:
            block_q = 18944
            block_q_sub = 4736
            block_kv = _inline_tail_bkv()
            tuned_bkvc = _inline_tail_bkv_compute(
                block_q, block_q_sub, block_kv, head_dim
            )
        elif tuned is not None:
            block_q, block_kv, tuned_bkvc, block_q_sub = tuned
        elif not pinned.keys() & {
            "block_q",
            "block_kv",
            "block_kv_compute",
            "block_q_sub",
        }:
            block_q, block_kv, tuned_bkvc, block_q_sub = select_untuned_blocks(
                shard_len, use_fixed_m=use_fixed_m, head_dim=head_dim
            )
        else:
            block_q = -(-shard_len // _DEFAULT_BLOCK_Q) * _DEFAULT_BLOCK_Q
            block_kv = _DEFAULT_BLOCK_KV
            tuned_bkvc = block_kv
            block_q_sub = None
        block_q = int(pinned.get("block_q", block_q))
        block_kv = int(pinned.get("block_kv", block_kv))
        default_bkvc = tuned_bkvc if "block_kv" not in pinned else block_kv
        block_kv_compute = int(pinned.get("block_kv_compute", default_bkvc))
        raw_q_sub = pinned.get("block_q_sub", block_q_sub)
        resolved_q_sub: int | None = int(raw_q_sub) if raw_q_sub is not None else None
        if "block_q_sub" not in pinned and (
            resolved_q_sub is None or block_q % resolved_q_sub != 0
        ):
            resolved_q_sub = _untuned_q_sub(
                block_q,
                block_kv_compute,
                head_dim,
                single_buffered_q=is_single_buffered_q(block_q, shard_len),
            )
        return cls(
            block_q=block_q,
            block_kv=block_kv,
            block_kv_compute=block_kv_compute,
            block_kv_compute_in=int(
                pinned.get("block_kv_compute_in", block_kv_compute)
            ),
            block_q_sub=resolved_q_sub,
        )

    def kv_pad_len(self, shard_len: int, *, inline_tail: bool | None = None) -> int:
        """Return padded KV sequence length required for ``shard_len``."""
        use_inline = _inline_tail_enabled() if inline_tail is None else inline_tail
        if not use_inline:
            return self.block_kv * ((shard_len + self.block_kv - 1) // self.block_kv)
        remain = shard_len % self.block_kv
        if remain == 0:
            return shard_len
        tail_pad = min(self.block_kv, -(-remain // _LANE) * _LANE)
        return (shard_len // self.block_kv) * self.block_kv + tail_pad

    def apply(
        self,
        q: Any,
        k: Any,
        v: Any,
        *,
        ring_axis: str,
        ring_size: int,
        axis_names: tuple[str, ...],
        use_fixed_m: bool = False,
        uniform_fixed_m: bool = False,
        per_q_block: bool = False,
        mk: Any = None,
        fixed_m_recenter: float = FIXED_M_RECENTER,
        enable_cost_estimate: bool | None = None,
        seq_len: int | None = None,
        interpret: Any = False,
    ) -> Any:
        shard_len = q.shape[2] if seq_len is None else seq_len
        if seq_len is None:
            q = _pad_seq(q, self.block_q, axis=2)
            kv_pad_target = self.kv_pad_len(shard_len)
            k = _pad_to_len(k, kv_pad_target, axis=2)
            v = _pad_to_len(v, kv_pad_target, axis=2)
        q_sub = self.block_q_sub or auto_block_q_sub(self.block_q)
        if self.block_q % q_sub:
            raise ValueError(
                f"block_q ({self.block_q}) must be a multiple of block_q_sub ({q_sub})"
            )
        return ring_attention_forward(
            q,
            k,
            v,
            block_q=self.block_q,
            block_kv=self.block_kv,
            block_kv_compute=self.block_kv_compute,
            block_kv_compute_in=self.block_kv_compute_in,
            q_sub_block=q_sub,
            q_seq_len=shard_len,
            kv_seq_len=shard_len,
            ring_axis=ring_axis,
            ring_size=ring_size,
            axis_names=axis_names,
            use_fixed_m=use_fixed_m,
            uniform_fixed_m=uniform_fixed_m,
            per_q_block=per_q_block,
            mk=mk,
            fixed_m_recenter=fixed_m_recenter,
            enable_cost_estimate=enable_cost_estimate,
            interpret=interpret,
        )


def _neighbor(
    axis_names: tuple[str, ...], ring_axis: str, offset: int
) -> tuple[Any, ...]:
    ring_size = lax.axis_size(ring_axis)
    idx = lax.axis_index(ring_axis)
    nxt = lax.rem(idx + offset + ring_size, ring_size)
    return tuple(nxt if a == ring_axis else lax.axis_index(a) for a in axis_names)


def _ring_attention_kernel(
    mk_ref: Any,
    q_ref: Any,
    k_hbm: Any,
    v_hbm: Any,
    o_ref: Any,
    *scratch_refs: Any,
    mask_value: float,
    grid_width: int,
    ring_size: int,
    bkv: int,
    bkv_compute: int,
    bkv_compute_in: int,
    head_dim_v: int,
    kv_seq_len: int,
    tail_pad: int = 0,
    inline_tail: bool = False,
    q_heads_per_kv_head: int,
    num_kv_heads: int,
    use_fixed_m: bool,
    uniform_fixed_m: bool = False,
    per_q_block: bool = False,
    fixed_m_recenter: float = FIXED_M_RECENTER,
    q_sub: int,
    axis_names: tuple[str, ...],
    ring_axis: str,
) -> None:
    float32 = jnp.float32
    fixed_only = use_fixed_m and uniform_fixed_m
    if fixed_only:
        (
            k_buf,
            v_buf,
            l_scratch_ref,
            o_scratch_ref,
            local_sem,
            send_sem,
            recv_sem,
            credit_sem,
        ) = scratch_refs
        m_scratch_ref = None
    else:
        (
            k_buf,
            v_buf,
            m_scratch_ref,
            l_scratch_ref,
            o_scratch_ref,
            local_sem,
            send_sem,
            recv_sem,
            credit_sem,
        ) = scratch_refs
    head_dim_v_repeats, rem = divmod(head_dim_v, NUM_SUBLANES)
    if rem != 0:
        raise NotImplementedError(
            f"{head_dim_v=} should be a multiple of {NUM_SUBLANES}"
        )

    b, h, i, j, r = (pl.program_id(n) for n in range(5))
    num_b, num_h, num_i = (pl.num_programs(n) for n in range(3))

    hk = b * num_kv_heads + h // q_heads_per_kv_head
    q_idx = (b * num_h + h) * num_i + i

    t = (q_idx * grid_width + j) * ring_size + r
    slot = lax.rem(t, 2)
    nslot = 1 - slot

    is_first_hop = (j == 0) & (r == 0)
    is_last_hop = (j == grid_width - 1) & (r == ring_size - 1)
    is_first_step = t == 0
    is_last_step = (q_idx == num_b * num_h * num_i - 1) & is_last_hop

    upstream = _neighbor(axis_names, ring_axis, -1)
    downstream = _neighbor(axis_names, ring_axis, +1)
    has_short_tail_dma = (kv_seq_len % bkv != 0) and (0 < tail_pad < bkv)

    def _local_load(
        dst_slot: Any, kv_head: Any, block: Any, length: int = bkv
    ) -> tuple[Any, Any]:
        src = (pl.ds(kv_head, 1), pl.ds(block * bkv, length))
        dst: Any = (
            pl.ds(dst_slot, 1)
            if length == bkv
            else (pl.ds(dst_slot, 1), pl.ds(0, length))
        )
        return (
            pltpu.make_async_copy(k_hbm.at[src], k_buf.at[dst], local_sem.at[0]),
            pltpu.make_async_copy(v_hbm.at[src], v_buf.at[dst], local_sem.at[1]),
        )

    def _remote_push(
        src_slot: Any, dst_slot: Any, length: int = bkv
    ) -> tuple[Any, Any]:
        if length == bkv:
            src: Any = pl.ds(src_slot, 1)
            dst: Any = pl.ds(dst_slot, 1)
        else:
            src = (pl.ds(src_slot, 1), pl.ds(0, length))
            dst = (pl.ds(dst_slot, 1), pl.ds(0, length))
        return (
            pltpu.make_async_remote_copy(
                k_buf.at[src],
                k_buf.at[dst],
                send_sem.at[0],
                recv_sem.at[0],
                device_id=downstream,
            ),
            pltpu.make_async_remote_copy(
                v_buf.at[src],
                v_buf.at[dst],
                send_sem.at[1],
                recv_sem.at[1],
                device_id=downstream,
            ),
        )

    def _with_tail_len(is_tail: Any, fn: Any) -> None:
        if not has_short_tail_dma:
            fn(bkv)
            return
        if grid_width == 1:
            fn(tail_pad)
            return

        @pl.when(jnp.logical_not(is_tail))
        def _full_dma() -> None:
            fn(bkv)

        @pl.when(is_tail)
        def _tail_dma() -> None:
            fn(tail_pad)

    @pl.when(is_first_step)
    def _barrier() -> None:
        sem = pltpu.get_barrier_semaphore()
        pl.semaphore_signal(sem, 1, device_id=upstream)
        pl.semaphore_signal(sem, 1, device_id=downstream)
        pl.semaphore_wait(sem, 2)

    @pl.when(is_first_step)
    def _prime() -> None:
        first_len = tail_pad if (has_short_tail_dma and grid_width == 1) else bkv
        for dma in _local_load(0, hk, 0, first_len):
            dma.start()
        for dma in _local_load(0, hk, 0, first_len):
            dma.wait()

    @pl.when(jnp.logical_not(is_first_step))
    def _await_current() -> None:
        @pl.when(r == 0)
        def _await_local() -> None:
            def _wait(ln: int) -> None:
                for dma in _local_load(slot, hk, j, ln):
                    dma.wait()

            _with_tail_len(j == grid_width - 1, _wait)

        @pl.when(r > 0)
        def _await_remote() -> None:
            def _wait(ln: int) -> None:
                for dma in _remote_push(nslot, slot, ln):
                    dma.wait_recv()

            _with_tail_len(j == grid_width - 1, _wait)

    @pl.when(r > 0)
    def _retire_send() -> None:
        def _wait(ln: int) -> None:
            for dma in _remote_push(nslot, slot, ln):
                dma.wait_send()

        _with_tail_len(j == grid_width - 1, _wait)

    # Release nslot in hop t's prologue so Mosaic cannot hoist it early.
    @pl.when((r < ring_size - 1) & (ring_size > 1))
    def _release() -> None:
        pl.semaphore_signal(credit_sem, 1, device_id=upstream)

    @pl.when(jnp.logical_not(is_last_step))
    def _prefetch_next() -> None:
        @pl.when(r < ring_size - 1)
        def _push() -> None:
            pl.semaphore_wait(credit_sem, 1)

            def _start(ln: int) -> None:
                for dma in _remote_push(slot, nslot, ln):
                    dma.start()

            _with_tail_len(j == grid_width - 1, _start)

        @pl.when(r == ring_size - 1)
        def _reload_own() -> None:
            at_q_end = j == grid_width - 1
            next_q_idx = q_idx + 1
            next_bh = lax.div(next_q_idx, num_i)
            next_b = lax.div(next_bh, num_h)
            next_h = lax.rem(next_bh, num_h)
            next_hk = next_b * num_kv_heads + lax.div(next_h, q_heads_per_kv_head)
            load_hk = jnp.where(at_q_end, next_hk, hk)
            load_j = jnp.where(at_q_end, 0, j + 1)
            next_is_tail: Any = True if grid_width == 1 else (j == grid_width - 2)

            def _start(ln: int) -> None:
                for dma in _local_load(nslot, load_hk, load_j, ln):
                    dma.start()

            _with_tail_len(next_is_tail, _start)

    n_q = q_ref.shape[0] // q_sub
    two_body_last = (not fixed_only) and (n_q > 1 or grid_width == 1)
    pqb_hybrid_inner = bool(
        per_q_block and use_fixed_m and (not fixed_only) and (n_q > 1)
    )

    if use_fixed_m and not fixed_only and not pqb_hybrid_inner:
        is_fixed: Any = mk_ref[1, h, i] > 0.5 if per_q_block else mk_ref[1, h] > 0.5
    else:
        is_fixed = None

    def _m_fixed() -> Any:
        if per_q_block:
            return mk_ref[0, h, i]
        return mk_ref[0, h] - fixed_m_recenter

    def _for_each_q_chunk(fn: Any) -> None:
        if n_q > 1:

            def _qbody(c: Any, carry: Any) -> Any:
                fn(pl.multiple_of(c * q_sub, _LANE))
                return carry

            lax.fori_loop(0, n_q, _qbody, None)
        else:
            for qs in range(0, q_ref.shape[0], q_sub):
                fn(qs)

    def _for_each_q_chunk_idx(fn: Any) -> None:
        if n_q > 1:

            def _qbody(c: Any, carry: Any) -> Any:
                fn(c, pl.multiple_of(c * q_sub, _LANE))
                return carry

            lax.fori_loop(0, n_q, _qbody, None)
        else:
            fn(0, 0)

    def _init_fixed_chunk(qs: Any) -> None:
        qsl = pl.ds(qs, q_sub)
        o_scratch_ref[:, qsl] = jnp.zeros(
            (o_scratch_ref.shape[0], q_sub), o_scratch_ref.dtype
        )
        l_scratch_ref[:, qsl] = jnp.zeros(
            (l_scratch_ref.shape[0], q_sub), l_scratch_ref.dtype
        )
        if not fixed_only and not two_body_last:
            assert m_scratch_ref is not None
            m_scratch_ref[:, qsl] = jnp.full(
                (m_scratch_ref.shape[0], q_sub), _m_fixed(), m_scratch_ref.dtype
            )

    def _init_online_chunk(qs: Any) -> None:
        assert m_scratch_ref is not None
        qsl = pl.ds(qs, q_sub)
        o_scratch_ref[:, qsl] = jnp.zeros(
            (o_scratch_ref.shape[0], q_sub), o_scratch_ref.dtype
        )
        l_scratch_ref[:, qsl] = jnp.zeros(
            (l_scratch_ref.shape[0], q_sub), l_scratch_ref.dtype
        )
        m_scratch_ref[:, qsl] = jnp.full(
            (m_scratch_ref.shape[0], q_sub), mask_value, m_scratch_ref.dtype
        )

    def _init_pqb_chunk(c: Any, qs: Any) -> None:
        assert m_scratch_ref is not None
        qsl = pl.ds(qs, q_sub)
        o_scratch_ref[:, qsl] = jnp.zeros(
            (o_scratch_ref.shape[0], q_sub), o_scratch_ref.dtype
        )
        l_scratch_ref[:, qsl] = jnp.zeros(
            (l_scratch_ref.shape[0], q_sub), l_scratch_ref.dtype
        )
        q_blk = i * n_q + c
        m_init = jnp.where(mk_ref[1, h, q_blk] > 0.5, mk_ref[0, h, q_blk], mask_value)
        m_scratch_ref[:, qsl] = jnp.full(
            (m_scratch_ref.shape[0], q_sub), m_init, m_scratch_ref.dtype
        )

    @pl.when(is_first_hop)
    def _init() -> None:
        if fixed_only:
            _for_each_q_chunk(_init_fixed_chunk)
        elif pqb_hybrid_inner:
            _for_each_q_chunk_idx(_init_pqb_chunk)
        elif use_fixed_m:
            assert is_fixed is not None

            @pl.when(is_fixed)
            def _init_fixed() -> None:
                _for_each_q_chunk(_init_fixed_chunk)

            @pl.when(jnp.logical_not(is_fixed))
            def _init_online() -> None:
                _for_each_q_chunk(_init_online_chunk)

        else:
            _for_each_q_chunk(_init_online_chunk)

    def _online_inner(
        qk: Any, v_chunk: Any, m_prev: Any, l_prev: Any, o_prev: Any
    ) -> tuple[Any, Any, Any]:
        step = bkv_compute_in
        for c in range(0, qk.shape[0], step):
            m_next, alpha, l_curr, o_curr = online_update(
                qk[c : c + step], v_chunk[c : c + step], m_prev
            )
            o_prev = alpha[0:1, ...] * o_prev + o_curr
            m_prev, l_prev = m_next, l_curr + alpha * l_prev
        return m_prev, l_prev, o_prev

    def _fixed_inner(
        qk: Any, v_chunk: Any, m_fix: Any, l_prev: Any, o_prev: Any
    ) -> tuple[Any, Any]:
        step = bkv_compute_in
        for c in range(0, qk.shape[0], step):
            l_curr, o_curr = fixed_m_update(
                qk[c : c + step], v_chunk[c : c + step], m_fix
            )
            l_prev, o_prev = l_prev + l_curr, o_prev + o_curr
        return l_prev, o_prev

    def _fixed_inner_deferred(qk: Any, v_chunk: Any, m_fix: Any) -> tuple[Any, Any]:
        step = bkv_compute_in
        l_acc: Any = None
        o_acc: Any = None
        for c in range(0, qk.shape[0], step):
            l_curr, o_curr = fixed_m_update(
                qk[c : c + step], v_chunk[c : c + step], m_fix
            )
            if l_acc is None:
                l_acc, o_acc = l_curr, o_curr
            else:
                l_acc, o_acc = l_acc + l_curr, o_acc + o_curr
        assert l_acc is not None and o_acc is not None
        return l_acc, o_acc

    def _step(
        offset: Any, length: int, fixed: bool, valid_len: int | None = None
    ) -> None:
        sl = pl.ds(offset, length)
        k_blk = k_buf[slot, sl, :]
        v_chunk = v_buf[slot, sl, :]
        if valid_len is not None:
            v_mask = lax.broadcasted_iota(jnp.int32, v_chunk.shape, 0) < valid_len
            v_chunk = jnp.where(v_mask, v_chunk, jnp.asarray(0, dtype=v_chunk.dtype))

        def _mask_qk(qk_val: Any) -> Any:
            if valid_len is None:
                return qk_val
            qk_mask = lax.broadcasted_iota(jnp.int32, qk_val.shape, 0) < valid_len
            return jnp.where(qk_mask, qk_val, mask_value)

        if per_q_block and fixed_only:

            def _one_q_chunk_pqb_fixed(c: Any, qs: Any) -> None:
                qsl = pl.ds(qs, q_sub)
                qk = _mask_qk(
                    lax.dot_general(
                        k_blk,
                        q_ref[qsl, :],
                        NT_DIM_NUMBERS,
                        preferred_element_type=float32,
                    )
                )
                l_curr, o_curr = _fixed_inner_deferred(
                    qk, v_chunk, mk_ref[0, h, i * n_q + c]
                )
                l_scratch_ref[:, qsl] = l_scratch_ref[:, qsl] + l_curr
                o_scratch_ref[:, qsl] = o_scratch_ref[:, qsl] + o_curr

            _for_each_q_chunk_idx(_one_q_chunk_pqb_fixed)
            return

        if pqb_hybrid_inner:

            def _one_q_chunk_pqb_hybrid(c: Any, qs: Any) -> None:
                qsl = pl.ds(qs, q_sub)
                q_blk = i * n_q + c
                is_fixed_c = mk_ref[1, h, q_blk] > 0.5

                # Compute qk inside each mutually-exclusive @pl.when branch so
                # Mosaic never keeps the full (bkv_compute, q_sub) f32 tile
                # live across branch boundaries (which would spill ~42 MiB to
                # VMEM at Wan2.2 720p).
                @pl.when(is_fixed_c)
                def _do_fixed() -> None:
                    qk = _mask_qk(
                        lax.dot_general(
                            k_blk,
                            q_ref[qsl, :],
                            NT_DIM_NUMBERS,
                            preferred_element_type=float32,
                        )
                    )
                    l_prev, o_prev = _fixed_inner(
                        qk,
                        v_chunk,
                        mk_ref[0, h, q_blk],
                        l_scratch_ref[:, qsl],
                        o_scratch_ref[:, qsl],
                    )
                    l_scratch_ref[:, qsl] = l_prev
                    o_scratch_ref[:, qsl] = o_prev

                @pl.when(jnp.logical_not(is_fixed_c))
                def _do_online() -> None:
                    assert m_scratch_ref is not None
                    qk = _mask_qk(
                        lax.dot_general(
                            k_blk,
                            q_ref[qsl, :],
                            NT_DIM_NUMBERS,
                            preferred_element_type=float32,
                        )
                    )
                    m_prev, l_prev, o_prev = _online_inner(
                        qk,
                        v_chunk,
                        m_scratch_ref[:, qsl],
                        l_scratch_ref[:, qsl],
                        o_scratch_ref[:, qsl],
                    )
                    m_scratch_ref[:, qsl] = m_prev
                    l_scratch_ref[:, qsl] = l_prev
                    o_scratch_ref[:, qsl] = o_prev

            _for_each_q_chunk_idx(_one_q_chunk_pqb_hybrid)
            return

        def _one_q_chunk(qs: Any) -> None:
            qsl = pl.ds(qs, q_sub)
            qk = _mask_qk(
                lax.dot_general(
                    k_blk, q_ref[qsl, :], NT_DIM_NUMBERS, preferred_element_type=float32
                )
            )
            if fixed:
                if fixed_only:
                    l_curr, o_curr = _fixed_inner_deferred(qk, v_chunk, _m_fixed())
                    l_scratch_ref[:, qsl] = l_scratch_ref[:, qsl] + l_curr
                    o_scratch_ref[:, qsl] = o_scratch_ref[:, qsl] + o_curr
                else:
                    l_prev, o_prev = _fixed_inner(
                        qk,
                        v_chunk,
                        _m_fixed(),
                        l_scratch_ref[:, qsl],
                        o_scratch_ref[:, qsl],
                    )
                    l_scratch_ref[:, qsl] = l_prev
                    o_scratch_ref[:, qsl] = o_prev
            else:
                assert m_scratch_ref is not None
                m_prev, l_prev, o_prev = _online_inner(
                    qk,
                    v_chunk,
                    m_scratch_ref[:, qsl],
                    l_scratch_ref[:, qsl],
                    o_scratch_ref[:, qsl],
                )
                m_scratch_ref[:, qsl] = m_prev
                l_scratch_ref[:, qsl] = l_prev
                o_scratch_ref[:, qsl] = o_prev

        _for_each_q_chunk(_one_q_chunk)

    def compute_body_fixed(kv_compute_index: Any, _: Any) -> None:
        _step(kv_compute_index * bkv_compute, bkv_compute, True)

    def compute_body_online(kv_compute_index: Any, _: Any) -> None:
        _step(kv_compute_index * bkv_compute, bkv_compute, False)

    def _run_full(fixed: bool) -> None:
        n_iters = bkv // bkv_compute
        if fixed_only and n_iters == 1:
            _step(0, bkv_compute, fixed)
        else:
            body = compute_body_fixed if fixed else compute_body_online
            lax.fori_loop(0, n_iters, body, None)

    def _run_tail(fixed: bool) -> None:
        body = compute_body_fixed if fixed else compute_body_online
        if kv_seq_len % bkv == 0:
            if fixed_only:
                _run_full(fixed)
            else:
                lax.fori_loop(0, bkv // bkv_compute, body, None)
            return
        remain = kv_seq_len % bkv
        if inline_tail or has_short_tail_dma:
            remain_pad = min(tail_pad, -(-remain // _LANE) * _LANE)
            n_full = remain // bkv_compute
            last_valid = remain % bkv_compute
            if fixed_only and n_full == 1:
                _step(0, bkv_compute, fixed)
            elif n_full > 0:
                lax.fori_loop(0, n_full, body, None)
            if last_valid > 0:
                last_pad = remain_pad - n_full * bkv_compute
                _step(
                    n_full * bkv_compute,
                    last_pad,
                    fixed,
                    valid_len=(last_valid if last_valid < last_pad else None),
                )
            return
        iter_num = (remain + bkv_compute - 1) // bkv_compute
        if remain % bkv_compute == 0:
            if fixed_only and iter_num == 1:
                _step(0, bkv_compute, fixed)
            else:
                lax.fori_loop(0, iter_num, body, None)
        else:
            if fixed_only and iter_num == 2:
                _step(0, bkv_compute, fixed)
            elif iter_num > 1:
                lax.fori_loop(0, iter_num - 1, body, None)
            _step((iter_num - 1) * bkv_compute, remain % bkv_compute, fixed)

    if fixed_only:
        if grid_width > 1:

            @pl.when(j != grid_width - 1)
            def _body_uniform_fixed() -> None:
                _run_full(True)

        @pl.when(j == grid_width - 1)
        def _last_body_uniform_fixed() -> None:
            _run_tail(True)

    elif not use_fixed_m or pqb_hybrid_inner:
        if grid_width > 1:

            @pl.when(j != grid_width - 1)
            def _body() -> None:
                _run_full(False)

        @pl.when(j == grid_width - 1)
        def _last_body() -> None:
            _run_tail(False)

    else:
        assert is_fixed is not None
        if grid_width > 1:

            @pl.when((j != grid_width - 1) & is_fixed)
            def _body_fixed() -> None:
                _run_full(True)

            @pl.when((j != grid_width - 1) & jnp.logical_not(is_fixed))
            def _body_online() -> None:
                _run_full(False)

        if two_body_last:

            @pl.when((j == grid_width - 1) & is_fixed)
            def _last_body_fixed() -> None:
                _run_tail(True)

            @pl.when((j == grid_width - 1) & jnp.logical_not(is_fixed))
            def _last_body_online() -> None:
                _run_tail(False)

        else:

            @pl.when(j == grid_width - 1)
            def _last_body() -> None:
                _run_tail(False)

    lse_eps = _lse_eps()

    @pl.when(is_last_hop)
    def _write_out() -> None:
        def _write_out_chunk(qs: Any) -> None:
            qsl = pl.ds(qs, q_sub)
            l_val = l_scratch_ref[:, qsl]
            l_safe = jnp.maximum(l_val, lse_eps)
            l_inv = jnp.tile(
                jnp.where(l_val > 0.0, 1.0 / l_safe, 0.0), (head_dim_v_repeats, 1)
            )
            o_ref[:, qsl] = (o_scratch_ref[:, qsl] * l_inv).astype(o_ref.dtype)

        _for_each_q_chunk(_write_out_chunk)


def ring_attention_forward(
    q: Any,
    k: Any,
    v: Any,
    *,
    block_q: int,
    block_kv: int,
    block_kv_compute: int,
    block_kv_compute_in: int,
    q_sub_block: int,
    q_seq_len: int,
    kv_seq_len: int,
    ring_axis: str,
    ring_size: int,
    axis_names: tuple[str, ...],
    use_fixed_m: bool = False,
    uniform_fixed_m: bool = False,
    per_q_block: bool = False,
    mk: Any = None,
    fixed_m_recenter: float = FIXED_M_RECENTER,
    vmem_limit_bytes: int | None = VMEM_LIMIT_BYTES,
    mask_value: float = DEFAULT_MASK_VALUE,
    enable_cost_estimate: bool | None = None,
    interpret: Any = False,
) -> Any:
    """Launch single-call Pallas ring attention over [B, H, S, D] shards."""
    if uniform_fixed_m and not use_fixed_m:
        raise ValueError("uniform_fixed_m requires use_fixed_m")
    fixed_only = bool(use_fixed_m and uniform_fixed_m)
    if enable_cost_estimate is None:
        enable_cost_estimate = fixed_only

    batch, num_q_heads, _, head_dim_qk = q.shape
    num_kv_heads = k.shape[1]
    kv_pad = k.shape[2]
    head_dim_v = v.shape[-1]
    q_heads_per_kv_head = num_q_heads // num_kv_heads

    bq, bkv = block_q, block_kv
    q_sub = q_sub_block
    if bq % q_sub != 0 or q_sub % _LANE != 0:
        raise ValueError(
            f"q_sub_block ({q_sub}) must be a multiple of {_LANE} "
            f"dividing block_q ({bq})"
        )
    if bkv % block_kv_compute != 0:
        raise ValueError(
            f"block_kv_compute ({block_kv_compute}) must divide block_kv ({bkv})"
        )
    grid_width = (kv_seq_len + bkv - 1) // bkv
    grid_height = (q_seq_len + bq - 1) // bq
    inline_tail = _inline_tail_enabled()
    remain_valid = kv_seq_len % bkv
    s_main = (kv_seq_len // bkv) * bkv
    tail_pad = kv_pad - s_main if remain_valid > 0 else 0
    if remain_valid > 0 and tail_pad < remain_valid:
        raise ValueError(
            f"k/v padded seq len ({kv_pad}) is smaller than kv_seq_len ({kv_seq_len})"
        )
    if remain_valid > 0 and tail_pad < bkv and tail_pad % NUM_SUBLANES != 0:
        raise ValueError(
            f"inline tail_pad ({tail_pad}) must be a multiple of {NUM_SUBLANES}"
        )
    eff_bkv_compute_in = block_kv_compute_in
    if (
        not fixed_only
        and inline_tail
        and eff_bkv_compute_in == block_kv_compute
        and q_sub * block_kv_compute > _HYBRID_RAGGED_SCORE_LIMIT
    ):
        online_in = _inline_tail_online_bkv_compute_in()
        if 0 < online_in < block_kv_compute:
            eff_bkv_compute_in = online_in
    if not use_fixed_m:
        mk = jnp.zeros((2, 1), jnp.float32)
    elif mk is None:
        raise ValueError("use_fixed_m requires mk")
    elif per_q_block:
        expected_mk_shape = (2, num_q_heads, grid_height * (bq // q_sub))
        if mk.shape != expected_mk_shape:
            raise ValueError(
                f"per_q_block=True requires mk shape {expected_mk_shape}, "
                f"got {mk.shape}"
            )
    grid = (batch, num_q_heads, grid_height, grid_width, ring_size)

    resident: dict[str, Any] = (
        {"pipeline_mode": pl.Buffered(1)} if is_single_buffered_q(bq, q_seq_len) else {}
    )

    def q_index_map(b: Any, h: Any, i: Any, j: Any, r: Any, *_: Any) -> tuple[Any, ...]:
        del j, r
        return (b, h, i, 0)

    def out_index_map(
        b: Any, h: Any, i: Any, j: Any, r: Any, *_: Any
    ) -> tuple[Any, ...]:
        del j, r
        return (b, h, 0, i)

    in_specs = [
        pl.BlockSpec((None, None, bq, head_dim_qk), q_index_map, **resident),
        pl.BlockSpec(memory_space=pl.ANY),
        pl.BlockSpec(memory_space=pl.ANY),
    ]
    out_specs = pl.BlockSpec((None, None, head_dim_v, bq), out_index_map, **resident)
    out_shape = jax.ShapeDtypeStruct(
        (batch, num_q_heads, head_dim_v, q_seq_len), q.dtype
    )
    scratch_shapes: list[Any] = [
        pltpu.VMEM((2, bkv, head_dim_qk), k.dtype),
        pltpu.VMEM((2, bkv, head_dim_v), v.dtype),
    ]
    if not fixed_only:
        scratch_shapes.append(pltpu.VMEM((NUM_SUBLANES, bq), jnp.float32))
    scratch_shapes.extend(
        [
            pltpu.VMEM((NUM_SUBLANES, bq), jnp.float32),
            pltpu.VMEM((head_dim_v, bq), jnp.float32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.REGULAR,
        ]
    )

    pallas_kwargs: dict[str, Any] = {}
    if enable_cost_estimate and not interpret:
        total_kv_len = kv_seq_len * ring_size
        scores = batch * num_q_heads * q_seq_len * total_kv_len
        flops = 2 * scores * (head_dim_qk + head_dim_v)
        q_bytes = jnp.dtype(q.dtype).itemsize
        k_bytes = jnp.dtype(k.dtype).itemsize
        v_bytes = jnp.dtype(v.dtype).itemsize
        active_q = grid_height * bq
        active_kv = grid_width * bkv
        bytes_accessed = batch * num_q_heads * active_q * (
            head_dim_qk * q_bytes + head_dim_v * v_bytes
        ) + batch * grid_height * num_q_heads * active_kv * (
            head_dim_qk * k_bytes + head_dim_v * v_bytes
        )
        pallas_kwargs["cost_estimate"] = pl.CostEstimate(
            flops=int(flops),
            transcendentals=int(scores),
            bytes_accessed=int(bytes_accessed),
        )

    compiler_kwargs: dict[str, Any] = {
        "dimension_semantics": ("arbitrary",) * 5,
        "flags": {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
        "disable_bounds_checks": True,
        "vmem_limit_bytes": vmem_limit_bytes,
        "collective_id": _COLLECTIVE_ID,
        "has_side_effects": False,
    }
    if _HAS_SKIP_BARRIER and _skip_barrier_enabled():
        compiler_kwargs["skip_device_barrier"] = True

    out = pl.pallas_call(
        functools.partial(
            _ring_attention_kernel,
            mask_value=mask_value,
            grid_width=grid_width,
            ring_size=ring_size,
            bkv=bkv,
            bkv_compute=block_kv_compute,
            bkv_compute_in=eff_bkv_compute_in,
            head_dim_v=head_dim_v,
            kv_seq_len=kv_seq_len,
            tail_pad=tail_pad,
            inline_tail=inline_tail,
            q_heads_per_kv_head=q_heads_per_kv_head,
            num_kv_heads=num_kv_heads,
            use_fixed_m=use_fixed_m,
            uniform_fixed_m=fixed_only,
            per_q_block=per_q_block,
            fixed_m_recenter=fixed_m_recenter,
            q_sub=q_sub,
            axis_names=tuple(axis_names),
            ring_axis=ring_axis,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=in_specs,
            out_specs=out_specs,
            grid=grid,
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(**compiler_kwargs),
        out_shape=out_shape,
        interpret=interpret,
        name=(
            "diffusion_ring_attention_uniform"
            if fixed_only
            else "diffusion_ring_attention"
        ),
        **pallas_kwargs,
    )(
        mk,
        q,
        k.reshape(batch * num_kv_heads, kv_pad, head_dim_qk),
        v.reshape(batch * num_kv_heads, kv_pad, head_dim_v),
    )
    assert isinstance(out, jax.Array)
    return jnp.swapaxes(out, 2, 3)


def _launch_ring_blocks(
    blocks: Blocks,
    q_b: Any,
    k_b: Any,
    v_b: Any,
    *,
    shard_len: int,
    ring_axis: str,
    ring_size: int,
    axis_names: tuple[str, ...],
    use_fixed_m: bool,
    uniform_fixed_m: bool,
    mk: Any,
    fixed_m_recenter: float,
    lead_axes: tuple[int, ...],
    per_q_block: bool = False,
    all_fixed: Any = None,
    interpret: Any = False,
) -> Any:
    """Launch pre-padded BHSD ring attention with optional uniform fixed-m branch."""

    def _run(mk_in: Any, *, uniform: bool) -> Any:
        out_b = blocks.apply(
            q_b,
            k_b,
            v_b,
            ring_axis=ring_axis,
            ring_size=ring_size,
            axis_names=axis_names,
            use_fixed_m=use_fixed_m,
            uniform_fixed_m=uniform,
            per_q_block=per_q_block,
            mk=mk_in,
            fixed_m_recenter=fixed_m_recenter,
            seq_len=shard_len,
            interpret=interpret,
        )
        return jnp.expand_dims(jnp.swapaxes(out_b, 1, 2), axis=lead_axes)

    if use_fixed_m and uniform_fixed_m:
        assert mk is not None
        pred = all_fixed if all_fixed is not None else jnp.all(mk[1] > 0.5)
        return jax.lax.cond(
            pred,
            lambda mk_in: _run(mk_in, uniform=True),
            lambda mk_in: _run(mk_in, uniform=False),
            mk,
        )
    return _run(mk, uniform=False)


def ring_attention_sharded(
    q: Any,
    k: Any,
    v: Any,
    *,
    ring_axis: str,
    axis_names: tuple[str, ...],
    scale: float,
    use_fixed_m: bool = True,
    uniform_fixed_m: bool = False,
    use_dynamic_c: bool = False,
    per_q_block: bool = False,
    pinned: Mapping[str, Any] | None = None,
    interpret: Any = False,
) -> Any:
    """Run shard_map body on [1, ..., B, S_shard, H, D] local shards."""
    lead = len(axis_names)
    lead_axes = tuple(range(lead))
    q_s = jnp.squeeze(q, axis=lead_axes)
    k_s = jnp.squeeze(k, axis=lead_axes)
    v_s = jnp.squeeze(v, axis=lead_axes)

    ring_size = jax.lax.axis_size(ring_axis)
    shard_len = q_s.shape[1]
    head_dim = q_s.shape[-1]
    q_s = (q_s * (scale * LOG2_E)).astype(q_s.dtype)

    blocks = Blocks.for_shard(
        shard_len,
        ring_size,
        pinned,
        head_dim=head_dim,
        use_fixed_m=use_fixed_m,
    )

    recenter = FIXED_M_RECENTER
    dyn_safe_bound: float | None = None
    if use_dynamic_c or per_q_block:
        recenter, dyn_safe_bound = get_fixed_m_constants(shard_len * ring_size)

    mk = None
    all_fixed: Any = None
    s_pad_kv = blocks.kv_pad_len(shard_len)
    if per_q_block:
        if use_fixed_m:
            # Keep v_s outside the Q/K optimization barrier so V projection
            # does not serialize Q/K norm reductions.
            q_s, k_s = jax.lax.optimization_barrier((q_s, k_s))
        q_b = _pad_seq(jnp.swapaxes(q_s, 1, 2), blocks.block_q, axis=2)
        k_b = _pad_to_len(jnp.swapaxes(k_s, 1, 2), s_pad_kv, axis=2)
        v_b = _pad_to_len(jnp.swapaxes(v_s, 1, 2), s_pad_kv, axis=2)
        if use_fixed_m:
            assert dyn_safe_bound is not None
            q_sub = blocks.block_q_sub or auto_block_q_sub(blocks.block_q)
            qn_max_sq_local = max_row_norm_sq_per_q_block(q_b, q_sub)
            mk_h_sq_local = max_row_norm_sq_per_head(k_s, seq_axis=1)
            v_max_sq_local = jnp.max(jnp.square(v_s.astype(jnp.float32)))
            qn_head_max_sq_local = jnp.max(qn_max_sq_local, axis=1)
            qn_head_max_sq_g, mk_h_sq_g, v_max_sq_g = jax.lax.pmax(
                (qn_head_max_sq_local, mk_h_sq_local, v_max_sq_local),
                ring_axis,
            )
            if q_s.shape[2] != k_s.shape[2]:
                mk_h_sq_g = jnp.repeat(mk_h_sq_g, q_s.shape[2] // k_s.shape[2], axis=0)
            dtype_ok = fixed_m_dtype_is_safe(q_s.dtype, recenter)
            v_ok = (v_max_sq_g <= DEFAULT_MAX_V_BOUND**2) & dtype_ok
            mk = ring_fixed_m_operands_per_q_block(
                qn_max_sq_local,
                mk_h_sq_g,
                safe_bound=dyn_safe_bound,
                recenter=recenter,
                v_ok=v_ok,
            )
            all_fixed = (
                jnp.all((qn_head_max_sq_g * mk_h_sq_g) <= (dyn_safe_bound**2)) & v_ok
            )
    else:
        if use_fixed_m:
            # Prevent XLA from duplicating Q/K producers into the norm reductions.
            q_s, k_s = jax.lax.optimization_barrier((q_s, k_s))
            qn_max = max_row_norm_per_head(q_s, seq_axis=1)
            mk_h = max_row_norm_per_head(k_s, seq_axis=1)
            if q_s.shape[2] != k_s.shape[2]:
                mk_h = jnp.repeat(mk_h, q_s.shape[2] // k_s.shape[2], axis=0)
            qn_max, mk_h = jax.lax.pmax((qn_max, mk_h), ring_axis)
            if use_dynamic_c:
                mk = ring_fixed_m_operands(
                    qn_max, mk_h, safe_bound=dyn_safe_bound, recenter=recenter
                )
            else:
                mk = ring_fixed_m_operands(qn_max, mk_h)
        q_b = _pad_seq(jnp.swapaxes(q_s, 1, 2), blocks.block_q, axis=2)
        k_b = _pad_to_len(jnp.swapaxes(k_s, 1, 2), s_pad_kv, axis=2)
        v_b = _pad_to_len(jnp.swapaxes(v_s, 1, 2), s_pad_kv, axis=2)

    return _launch_ring_blocks(
        blocks,
        q_b,
        k_b,
        v_b,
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
        interpret=interpret,
    )
