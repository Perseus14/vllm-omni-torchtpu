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
"""TPU-friendly rotary embeddings for vLLM-Omni Wan and LTX-2 models.

``RotaryEmbeddingWan.forward_native`` rotates (even, odd) pairs through
``x.unflatten(-1, (-1, 2)).unbind(-1)`` and ``torch.stack(..., dim=-1)``.
On TPU the size-2 minor dimension forces sequence-minor relayouts plus
strided copies around every q/k rotation (the XLA "data formatting" and
copy ops around each attention layer in a device profile).

The same rotation is written here on the natural ``(..., head_dim)``
layout::

    out = x * cos2 + (x @ P) * sin2

where ``cos2``/``sin2`` repeat each half-dim frequency for its pair and
``P`` is the signed pair-swap permutation (``(x @ P)[2i] = -x[2i+1]``,
``(x @ P)[2i+1] = x[2i]``). The permutation runs on the otherwise idle
MXU and is exact (one +-1 term per output), so the result matches the
native formula term for term. On a v7x Wan2.2-A14B block at 480p (32760
tokens) this cuts ~7 ms per transformer layer (80.8 -> 73.9 ms).
"""

import contextlib
import functools
import math
import os
from functools import cache as run_once
from typing import Any

import jax
import torch
from torch_tpu._internal import pallas

from vllm_omni_torchtpu.kernels.diffusion_attention.qk_norm_rope import (
    DEFAULT_BLOCK_ROWS,
    DEFAULT_QKV_BLOCK_ROWS,
    DEFAULT_QKV_STATS_BLOCK_ROWS,
    qk_norm_rope,
    qk_norm_rope_bhsd,
    qkv_norm_rope_bhsd,
    qkv_norm_rope_bhsd_with_stats,
)

LOG2_E = 1.4426950408889634
WAN_QKNORM_BHSD_ENV = "VLLM_OMNI_TPU_WAN_QKNORM_BHSD"
WAN_QKV_BHSD_ENV = "VLLM_OMNI_TPU_WAN_QKV_BHSD"
WAN_QKV_PRECOMPUTE_STATS_ENV = "VLLM_OMNI_TPU_WAN_QKV_PRECOMPUTE_STATS"
WAN_QKV_STATS_BLOCK_ROWS_ENV = "VLLM_OMNI_TPU_WAN_QKV_STATS_BLOCK_ROWS"
WAN_QKNORM_BLOCK_ROWS_ENV = "VLLM_OMNI_TPU_WAN_QKNORM_BLOCK_ROWS"
WAN_PRESCALE_QK_ENV = "VLLM_OMNI_TPU_WAN_PRESCALE_QK"
# Signals ulysses_bhsd / ring_ulysses_bhsd not to double-wrap WanSelfAttention.forward.
CALLS_ULYSSES_BHSD = True
CALLS_RING_ULYSSES_BHSD = True


def _env_enabled(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def _wan_qknorm_bhsd_enabled() -> bool:
    return _env_enabled(WAN_QKNORM_BHSD_ENV)


def _wan_qkv_bhsd_enabled() -> bool:
    return _env_enabled(WAN_QKV_BHSD_ENV)


def _wan_qkv_precompute_stats_enabled() -> bool:
    return _env_enabled(WAN_QKV_PRECOMPUTE_STATS_ENV)


def _wan_prescale_qk_enabled() -> bool:
    return _env_enabled(WAN_PRESCALE_QK_ENV)


def _wan_qknorm_block_rows() -> int:
    raw = os.environ.get(WAN_QKNORM_BLOCK_ROWS_ENV, "").strip()
    return int(raw) if raw else DEFAULT_BLOCK_ROWS


def _wan_qkv_block_rows() -> int:
    raw = os.environ.get(WAN_QKNORM_BLOCK_ROWS_ENV, "").strip()
    return int(raw) if raw else DEFAULT_QKV_BLOCK_ROWS


def _wan_qkv_stats_block_rows() -> int:
    raw = os.environ.get(WAN_QKV_STATS_BLOCK_ROWS_ENV, "").strip()
    return int(raw) if raw else DEFAULT_QKV_STATS_BLOCK_ROWS


@functools.cache
def _pair_swap_matrix(
    dim: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    p = torch.zeros(dim, dim, dtype=torch.float32)
    even = torch.arange(0, dim, 2)
    p[even + 1, even] = -1.0
    p[even, even + 1] = 1.0
    return p.to(device=device, dtype=dtype)


def _repeat_pairs(t: torch.Tensor) -> torch.Tensor:
    """``(..., D/2) -> (..., D)`` repeating each entry for its (even, odd) pair."""
    return t.unsqueeze(-1).expand(*t.shape, 2).flatten(-2)


def apply_rotary_pair_swap(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Interleaved RoPE of ``x`` (..., D) with ``cos``/``sin`` (..., D/2 or D).

    In ``torch.bfloat16`` (the dtype Wan and LingBot-World pass after
    ``to(x.dtype)``), ``x @ P`` is bit-exact because each column of ``P``
    has a single ``+-1`` entry. In ``torch.float32``, TPU matmuls default
    to bf16 input rounding unless high precision is configured.
    """
    swapped = torch.matmul(x, _pair_swap_matrix(x.shape[-1], x.dtype, x.device))
    cos_full = cos if cos.shape[-1] == x.shape[-1] else _repeat_pairs(cos)
    sin_full = sin if sin.shape[-1] == x.shape[-1] else _repeat_pairs(sin)
    return (x * cos_full + swapped * sin_full).to(x.dtype)


def rotary_embedding_wan_forward(
    self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Drop-in ``RotaryEmbeddingWan.forward`` for bf16 interleaved tables."""
    if not (self.interleaved and self.half_head_dim) or x.dtype != torch.bfloat16:
        if cos.shape[-1] == x.shape[-1]:
            cos = cos[..., 0::2]
            sin = sin[..., 1::2]
        return self._forward_method(x, cos, sin)
    # vLLM-Omni 0.32 (vllm-omni#8112) lets callers such as LingBot-World pass
    # (tokens, D/2) tables; expand them to (1, S, 1, D/2) as forward_native does.
    # Pre-expanded (1, S, D) tables expand to (1, S, 1, D).
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(2)
        sin = sin.unsqueeze(0).unsqueeze(2)
    elif cos.dim() == 3 and cos.shape[-1] == x.shape[-1]:
        cos = cos.unsqueeze(2)
        sin = sin.unsqueeze(2)
    return apply_rotary_pair_swap(x, cos, sin)


@functools.cache
def _first_half_lanes(width: int, head_dim: int, device: torch.device) -> torch.Tensor:
    # Built on the host (also under a non-host default device) and uploaded,
    # so the cached mask is a device buffer from the start. A device-side
    # arange would be cached as a deferred graph: the first rotation that
    # reads it inlines the arange, later ones take the mask as an input, and
    # the two compile as different programs.
    return (torch.arange(width, device="cpu") % head_dim < head_dim // 2).to(device)


def split_rope_natural_tables(
    cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """LTX-2 split-RoPE tables ``(B, H, T, D/2) -> (B, 1, T, H * D)``.

    Lays the tables out like q/k (head-major channels): entries ``j`` and
    ``j + D/2`` of a head share half-dim frequency ``j``, and the sine table
    carries the sign of each half (``-sin`` then ``sin``). T stays at dim 2,
    where LTX-2's sequence-parallel plan splits the tables.
    """
    b, heads, tokens, half = cos.shape

    def natural(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        return (
            torch.cat([first, second], dim=-1)
            .transpose(1, 2)
            .reshape(b, 1, tokens, heads * 2 * half)
        )

    return natural(cos, cos), natural(-sin, sin)


def apply_split_rotary_half_swap(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, head_dim: int
) -> torch.Tensor:
    """Split RoPE of ``x`` (B, T, H * D) with ``split_rope_natural_tables`` tables.

    Rolling the channels by -D/2 and +D/2 and selecting per lane puts each
    head's other half under every entry, so with the signed sine table
    ``out[j] = x[j] cos[j] - x[j + D/2] sin[j]`` and
    ``out[j + D/2] = x[j + D/2] cos[j] + x[j] sin[j]`` stay elementwise on
    q/k's own (B, T, H * D) layout, with no per-head reshape. As in
    vLLM-Omni's ``apply_split_rotary_emb``, the products and the sum are
    taken in the promoted dtype of ``x`` and the tables (``addcmul_``); the
    result is rounded to ``x.dtype`` once, where vLLM-Omni's attention
    processor casts it.
    """
    half = head_dim // 2
    width = x.shape[-1]
    lanes = (
        torch.arange(width, device=x.device) % head_dim < half
        if torch.compiler.is_compiling()
        else _first_half_lanes(width, head_dim, x.device)
    )
    swapped = torch.where(
        lanes,
        x.roll(-half, dims=-1),
        x.roll(half, dims=-1),
    )
    out = x * cos.squeeze(1)
    out.addcmul_(swapped, sin.squeeze(1))
    return out.to(x.dtype)


@run_once
def _qk_norm_rope_op():
    """Builds the torch custom op wrapping the fused Pallas kernel (once)."""

    def wan_qk_norm_rope(
        qkv: jax.Array,
        wq: jax.Array,
        wk: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        eps: float,
        head_dim: int,
    ) -> tuple[jax.Array, jax.Array]:
        return qk_norm_rope(qkv, wq, wk, cos, sin, eps=eps, head_dim=head_dim)

    op = pallas.jax_op("pallas::wan_qk_norm_rope", wan_qk_norm_rope)

    def fake(qkv, wq, wk, cos, sin, eps, head_dim):
        shape = (qkv.shape[0], qkv.shape[1] // 3)
        return qkv.new_empty(shape), qkv.new_empty(shape)

    op.register_fake(fake)
    return op


@run_once
def _qk_norm_rope_prescaled_op():
    """Builds the torch custom op for ``qk_norm_rope`` with FP32 ``q_scale``."""

    def wan_qk_norm_rope_prescaled(
        qkv: jax.Array,
        wq: jax.Array,
        wk: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        eps: float,
        head_dim: int,
        q_scale: float,
    ) -> tuple[jax.Array, jax.Array]:
        return qk_norm_rope(
            qkv,
            wq,
            wk,
            cos,
            sin,
            eps=eps,
            head_dim=head_dim,
            q_scale=q_scale,
            k_scale=1.0,
        )

    op = pallas.jax_op("pallas::wan_qk_norm_rope_prescaled", wan_qk_norm_rope_prescaled)

    def fake(qkv, wq, wk, cos, sin, eps, head_dim, q_scale):
        shape = (qkv.shape[0], qkv.shape[1] // 3)
        return qkv.new_empty(shape), qkv.new_empty(shape)

    op.register_fake(fake)
    return op


@functools.cache
def _qk_norm_rope_bhsd_op(
    block_rows: int = DEFAULT_BLOCK_ROWS, prescaled: bool = False
):
    """Builds the torch custom op emitting ``(B, H, S, D)`` directly from Pallas."""
    suffix = "" if block_rows == DEFAULT_BLOCK_ROWS else f"_br{block_rows}"
    if prescaled:

        def wan_qk_norm_rope_bhsd_prescaled(
            qkv: jax.Array,
            wq: jax.Array,
            wk: jax.Array,
            cos: jax.Array,
            sin: jax.Array,
            eps: float,
            head_dim: int,
            q_scale: float,
        ) -> tuple[jax.Array, jax.Array]:
            return qk_norm_rope_bhsd(
                qkv,
                wq,
                wk,
                cos,
                sin,
                eps=eps,
                head_dim=head_dim,
                block_rows=block_rows,
                q_scale=q_scale,
                k_scale=1.0,
            )

        op = pallas.jax_op(
            f"pallas::wan_qk_norm_rope_bhsd{suffix}_prescaled",
            wan_qk_norm_rope_bhsd_prescaled,
        )

        def fake_prescaled(qkv, wq, wk, cos, sin, eps, head_dim, q_scale):
            batch, seq, three_dim = qkv.shape
            num_heads = (three_dim // 3) // head_dim
            shape = (batch, num_heads, seq, head_dim)
            return qkv.new_empty(shape), qkv.new_empty(shape)

        op.register_fake(fake_prescaled)
        return op

    def wan_qk_norm_rope_bhsd(
        qkv: jax.Array,
        wq: jax.Array,
        wk: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        eps: float,
        head_dim: int,
    ) -> tuple[jax.Array, jax.Array]:
        return qk_norm_rope_bhsd(
            qkv,
            wq,
            wk,
            cos,
            sin,
            eps=eps,
            head_dim=head_dim,
            block_rows=block_rows,
        )

    op = pallas.jax_op(f"pallas::wan_qk_norm_rope_bhsd{suffix}", wan_qk_norm_rope_bhsd)

    def fake(qkv, wq, wk, cos, sin, eps, head_dim):
        batch, seq, three_dim = qkv.shape
        num_heads = (three_dim // 3) // head_dim
        shape = (batch, num_heads, seq, head_dim)
        return qkv.new_empty(shape), qkv.new_empty(shape)

    op.register_fake(fake)
    return op


@functools.cache
def _qkv_norm_rope_bhsd_op(
    block_rows: int = DEFAULT_QKV_BLOCK_ROWS, *, prescaled: bool = False
):
    """Builds the torch custom op emitting ``(q, k, v)`` in ``(B, H, S, D)``."""
    suffix = "" if block_rows == DEFAULT_QKV_BLOCK_ROWS else f"_br{block_rows}"
    if prescaled:

        def wan_qkv_norm_rope_bhsd_prescaled(
            qkv: jax.Array,
            wq: jax.Array,
            wk: jax.Array,
            cos: jax.Array,
            sin: jax.Array,
            eps: float,
            head_dim: int,
            q_scale: float,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            return qkv_norm_rope_bhsd(
                qkv,
                wq,
                wk,
                cos,
                sin,
                eps=eps,
                head_dim=head_dim,
                block_rows=block_rows,
                q_scale=q_scale,
                k_scale=1.0,
            )

        op = pallas.jax_op(
            f"pallas::wan_qkv_norm_rope_bhsd{suffix}_prescaled",
            wan_qkv_norm_rope_bhsd_prescaled,
        )

        def fake_prescaled(qkv, wq, wk, cos, sin, eps, head_dim, q_scale):
            batch, seq, three_dim = qkv.shape
            num_heads = (three_dim // 3) // head_dim
            shape = (batch, num_heads, seq, head_dim)
            return qkv.new_empty(shape), qkv.new_empty(shape), qkv.new_empty(shape)

        op.register_fake(fake_prescaled)
        return op

    def wan_qkv_norm_rope_bhsd(
        qkv: jax.Array,
        wq: jax.Array,
        wk: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        eps: float,
        head_dim: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return qkv_norm_rope_bhsd(
            qkv,
            wq,
            wk,
            cos,
            sin,
            eps=eps,
            head_dim=head_dim,
            block_rows=block_rows,
        )

    op = pallas.jax_op(
        f"pallas::wan_qkv_norm_rope_bhsd{suffix}", wan_qkv_norm_rope_bhsd
    )

    def fake(qkv, wq, wk, cos, sin, eps, head_dim):
        batch, seq, three_dim = qkv.shape
        num_heads = (three_dim // 3) // head_dim
        shape = (batch, num_heads, seq, head_dim)
        return qkv.new_empty(shape), qkv.new_empty(shape), qkv.new_empty(shape)

    op.register_fake(fake)
    return op


@functools.cache
def _qkv_norm_rope_bhsd_stats_op(
    block_rows: int = DEFAULT_QKV_STATS_BLOCK_ROWS, *, prescaled: bool = False
):
    """Builds the torch custom op emitting ``(q, k, v, stats)`` in ``(B, H, ...)``."""
    suffix = "" if block_rows == DEFAULT_QKV_STATS_BLOCK_ROWS else f"_br{block_rows}"
    if prescaled:

        def wan_qkv_norm_rope_bhsd_stats_prescaled(
            qkv: jax.Array,
            wq: jax.Array,
            wk: jax.Array,
            cos: jax.Array,
            sin: jax.Array,
            valid_local_len: jax.Array,
            eps: float,
            head_dim: int,
            q_scale: float,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return qkv_norm_rope_bhsd_with_stats(
                qkv,
                wq,
                wk,
                cos,
                sin,
                valid_local_len,
                eps=eps,
                head_dim=head_dim,
                block_rows=block_rows,
                q_scale=q_scale,
                k_scale=1.0,
            )

        op = pallas.jax_op(
            f"pallas::wan_qkv_norm_rope_bhsd_stats{suffix}_prescaled",
            wan_qkv_norm_rope_bhsd_stats_prescaled,
        )

        def fake_prescaled(
            qkv, wq, wk, cos, sin, valid_local_len, eps, head_dim, q_scale
        ):
            batch, seq, three_dim = qkv.shape
            num_heads = (three_dim // 3) // head_dim
            shape = (batch, num_heads, seq, head_dim)
            stats_shape = (batch, num_heads, 2 * head_dim)
            return (
                qkv.new_empty(shape),
                qkv.new_empty(shape),
                qkv.new_empty(shape),
                qkv.new_empty(stats_shape, dtype=torch.float32),
            )

        op.register_fake(fake_prescaled)
        return op

    def wan_qkv_norm_rope_bhsd_stats(
        qkv: jax.Array,
        wq: jax.Array,
        wk: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        valid_local_len: jax.Array,
        eps: float,
        head_dim: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return qkv_norm_rope_bhsd_with_stats(
            qkv,
            wq,
            wk,
            cos,
            sin,
            valid_local_len,
            eps=eps,
            head_dim=head_dim,
            block_rows=block_rows,
        )

    op = pallas.jax_op(
        f"pallas::wan_qkv_norm_rope_bhsd_stats{suffix}", wan_qkv_norm_rope_bhsd_stats
    )

    def fake(qkv, wq, wk, cos, sin, valid_local_len, eps, head_dim):
        batch, seq, three_dim = qkv.shape
        num_heads = (three_dim // 3) // head_dim
        shape = (batch, num_heads, seq, head_dim)
        stats_shape = (batch, num_heads, 2 * head_dim)
        return (
            qkv.new_empty(shape),
            qkv.new_empty(shape),
            qkv.new_empty(shape),
            qkv.new_empty(stats_shape, dtype=torch.float32),
        )

    op.register_fake(fake)
    return op


_VALID_LOCAL_LEN_CACHE: dict[tuple[str, int, int], torch.Tensor] = {}


def _resolve_valid_local_len(attn: Any, seq_local: int) -> int:
    """Return this rank's valid local token count ``in [0, seq_local]``."""
    attn_layer = getattr(attn, "attn", None)
    ring_runner = getattr(attn_layer, "ring_runner", None)
    sp_group = getattr(ring_runner, "_sp_group", None)
    if sp_group is None:
        return seq_local
    ring_size = int(getattr(sp_group, "ring_world_size", 1) or 1)
    uly_size = int(getattr(sp_group, "ulysses_world_size", 1) or 1)
    if ring_size <= 0 or uly_size <= 0:
        return seq_local
    try:
        from vllm_omni.diffusion.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )
    except ImportError:
        return seq_local
    if not is_forward_context_available():
        return seq_local
    ctx = get_forward_context()
    orig_seq = getattr(ctx, "sp_original_seq_len", None)
    pad_size = getattr(ctx, "sp_padding_size", 0) or 0
    if (
        not bool(getattr(ctx, "sp_ring_shard_padded", False))
        or pad_size <= 0
        or orig_seq is None
        or orig_seq % ring_size != 0
    ):
        return seq_local
    shard_real = int(orig_seq) // ring_size
    if not (0 < shard_real < seq_local * uly_size):
        return seq_local
    uly_rank = getattr(sp_group, "ulysses_rank", None)
    if uly_rank is None:
        from vllm_omni.diffusion.distributed.parallel_state import (
            get_ulysses_parallel_rank,
        )

        uly_rank = get_ulysses_parallel_rank()
    valid = shard_real - int(uly_rank) * seq_local
    return max(0, min(seq_local, valid))


def _get_valid_local_len_tensor(
    attn: Any, seq_local: int, device: torch.device
) -> torch.Tensor:
    """Return a cached, materialized ``int32[1]`` tensor for ``valid_local_len``."""
    valid_len = _resolve_valid_local_len(attn, seq_local)
    dev_key = f"{device.type}:{device.index if device.index is not None else 0}"
    cache_key = (dev_key, seq_local, valid_len)
    cached = _VALID_LOCAL_LEN_CACHE.get(cache_key)
    if cached is not None:
        return cached
    t = torch.tensor([valid_len], dtype=torch.int32, device=device)
    if device.type == "tpu":
        with contextlib.suppress(Exception):
            import torch_tpu

            torch_tpu.tpu.synchronize_tensors([t], wait=True)
    _VALID_LOCAL_LEN_CACHE[cache_key] = t
    return t


@functools.cache
def _provider_accepts_precomputed_stats(fn: Any) -> bool:
    import inspect

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if "precomputed_stats" in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def qk_norm_rope_op_for(_attn):
    """Return the default BSHD ``wan_qk_norm_rope`` custom op."""
    return _qk_norm_rope_op()


def _resolve_softmax_scale(attn: Any) -> float:
    attn_layer = getattr(attn, "attn", None)
    attn_impl = getattr(attn_layer, "attention", None)
    scale = getattr(attn_impl, "softmax_scale", None)
    if scale is None:
        scale = getattr(attn_layer, "softmax_scale", None)
    if scale is None:
        scale = 1.0 / math.sqrt(attn.head_dim)
    return float(scale)


def _set_qk_prescaled_flag(attn: Any, prescale: bool) -> None:
    """Propagate ``_tpu_qk_prescaled`` to ``attn1``'s layer, impl, and ring runner."""
    attn_layer = getattr(attn, "attn", None)
    for target in (
        attn_layer,
        getattr(attn_layer, "attention", None),
        getattr(attn_layer, "ring_runner", None),
    ):
        if target is not None and hasattr(target, "__dict__"):
            target._tpu_qk_prescaled = prescale


def can_fuse_qk_norm_rope(
    attn, hidden_states: torch.Tensor, rotary_emb: tuple | None
) -> bool:
    """Whether a WanSelfAttention call fits the fused q/k norm + RoPE kernel."""
    # kernel supports bf16 MHA with per-row RMSNorm, no gate compression,
    # head_dim % 128 == 0, half-dim RoPE tables.
    from vllm_omni.diffusion.layers.norm import RMSNorm

    return (
        hidden_states.dtype == torch.bfloat16
        and rotary_emb is not None
        and attn.to_gate_compress is None
        and attn.num_kv_heads == attn.num_heads
        and attn.head_dim % 128 == 0
        and isinstance(attn.norm_q, RMSNorm)
        and isinstance(attn.norm_k, RMSNorm)
    )


def _table_3d(t: torch.Tensor, seq: int, head_dim: int) -> torch.Tensor:
    """Return ``(1 or B, seq, head_dim)`` repeated-pair RoPE table."""
    if t.ndim == 2 and t.shape[-1] == head_dim:
        return t.reshape(-1, seq, head_dim)
    if t.ndim == 3 and t.shape[-1] == head_dim:
        return t
    return _repeat_pairs(t.reshape(t.shape[0], seq, -1))


def _has_plain_ring_metadata(attn_layer: Any, attn_metadata: Any) -> bool:
    with_kv = getattr(attn_layer, "_with_kv_cache_dtype", None)
    if attn_metadata is None:
        eff_meta = with_kv(None) if callable(with_kv) else None
        eff_extra = getattr(eff_meta, "extra", None) or {}
        return eff_extra.get("kv_cache_dtype") in (None, "float")
    if (
        getattr(attn_metadata, "attn_mask", None) is not None
        or getattr(attn_metadata, "joint_attn_mask", None) is not None
        or getattr(attn_metadata, "joint_query", None) is not None
        or getattr(attn_metadata, "joint_key", None) is not None
        or getattr(attn_metadata, "joint_value", None) is not None
        or getattr(attn_metadata, "full_attn_spans", None) is not None
        or getattr(attn_metadata, "query_ranges", None) is not None
        or getattr(attn_metadata, "video_layout", None) is not None
        or getattr(attn_metadata, "packed_padding", None) is not None
    ):
        return False
    extra = getattr(attn_metadata, "extra", None) or {}
    if (
        extra.get("gate_compress") is not None
        or extra.get("minimax_h3_reference_kv_post_parallel") is not None
    ):
        return False
    eff_meta = with_kv(attn_metadata) if callable(with_kv) else attn_metadata
    eff_extra = getattr(eff_meta, "extra", None) or {}
    return eff_extra.get("kv_cache_dtype") in (None, "float")


def _can_use_ring_bhsd(
    attn: Any,
    query_bhsd: torch.Tensor,
    key_bhsd: torch.Tensor,
    attn_metadata: Any,
) -> bool:
    """Whether ``query_bhsd`` / ``key_bhsd`` can bypass BSHD transposes on ring SP."""
    from vllm_omni.diffusion.forward_context import get_ulysses_mode

    from vllm_omni_torchtpu.attention import uses_tpu_flash_diffusion_backend

    attn_layer = getattr(attn, "attn", None)
    if attn_layer is None or not getattr(attn_layer, "use_ring", False):
        return False
    ring_runner = getattr(attn_layer, "ring_runner", None)
    sp_group = getattr(ring_runner, "_sp_group", None)
    if ring_runner is None or sp_group is None:
        return False
    if getattr(attn_layer, "causal", False) or getattr(
        attn_layer, "_explicit_cross_contract", False
    ):
        return False
    is_paged = getattr(attn_layer, "is_paged_kv_active", None)
    if callable(is_paged) and is_paged():
        return False
    uses_hsdp = getattr(attn_layer, "_uses_hsdp_compile_boundary", None)
    if torch.compiler.is_compiling() and callable(uses_hsdp) and uses_hsdp():
        return False
    if not uses_tpu_flash_diffusion_backend(
        getattr(ring_runner, "attn_backend_pref", None)
    ):
        return False
    if (
        query_bhsd.dtype != torch.bfloat16
        or key_bhsd.dtype != torch.bfloat16
        or query_bhsd.shape[-1] % 8 != 0
        or not _has_plain_ring_metadata(attn_layer, attn_metadata)
    ):
        return False

    get_strat = getattr(attn_layer, "_get_active_parallel_strategy", None)
    if callable(get_strat):
        strategy = get_strat()
        if strategy is getattr(attn_layer, "_no_parallel_strategy", None):
            return False
        strat_name = getattr(strategy, "name", "")
        if strat_name == "ulysses":
            if (
                get_ulysses_mode(default="strict") != "strict"
                or getattr(strategy, "_scatter_idx", 2) != 2
                or getattr(strategy, "_gather_idx", 1) != 1
                or getattr(strategy, "_use_sync", False)
                or getattr(strategy, "_ulysses_a2a_permute", False)
            ):
                return False
        elif strat_name != "ring":
            return False

    ring_size = int(sp_group.ring_world_size)
    uly_size = int(sp_group.ulysses_world_size)
    return (
        ring_size >= 1
        and uly_size >= 1
        and query_bhsd.shape[1] % uly_size == 0
        and key_bhsd.shape[1] % uly_size == 0
    )


def _ring_padded_kv_seq_len(q_seq: int, kv_seq: int, *, ring_size: int) -> int | None:
    if q_seq != kv_seq or ring_size <= 0:
        return None
    try:
        from vllm_omni.diffusion.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )
    except ImportError:
        return None
    if not is_forward_context_available():
        return None
    ctx = get_forward_context()
    orig_seq = getattr(ctx, "sp_original_seq_len", None)
    pad_size = getattr(ctx, "sp_padding_size", 0) or 0
    if (
        bool(getattr(ctx, "sp_ring_shard_padded", False))
        and pad_size > 0
        and orig_seq is not None
        and orig_seq % ring_size == 0
    ):
        shard_real = int(orig_seq) // ring_size
        if 0 < shard_real < kv_seq:
            return shard_real
    return None


def _ulysses_ring_flash_attention_bhsd(
    query_bhsd: torch.Tensor,
    key_bhsd: torch.Tensor,
    qkv: torch.Tensor,
    attn: Any,
    *,
    prescale: bool,
) -> torch.Tensor:
    """Run strict Ulysses + TPU Pallas ring attention directly in ``(B, H, S, D)``."""
    from vllm_omni_torchtpu.attention import (
        check_ring_rank_layout,
        tpu_ring_flash_attention_bhsd,
    )
    from vllm_omni_torchtpu.patches.ulysses import _eager_all_to_all_single

    attn_layer = attn.attn
    ring_runner = attn_layer.ring_runner
    sp_group = ring_runner._sp_group
    ring_size = int(sp_group.ring_world_size)
    uly_size = int(sp_group.ulysses_world_size)
    check_ring_rank_layout(sp_group, ring_size, uly_size)

    batch, num_heads, seq_local, head_dim = query_bhsd.shape
    width = num_heads * head_dim
    heads_local = num_heads // uly_size
    seq_uly = uly_size * seq_local

    if uly_size > 1:
        uly_pg = sp_group.ulysses_group

        def _fwd_qk(x_bhsd: torch.Tensor) -> torch.Tensor:
            if batch == 1:
                send_buf = x_bhsd.contiguous().reshape(
                    uly_size, heads_local, seq_local, head_dim
                )
                recv_buf = _eager_all_to_all_single(send_buf, uly_pg)
                return (
                    recv_buf.transpose(0, 1)
                    .contiguous()
                    .reshape(1, heads_local, seq_uly, head_dim)
                )
            send_buf = (
                x_bhsd.reshape(batch, uly_size, heads_local, seq_local, head_dim)
                .permute(1, 0, 2, 3, 4)
                .contiguous()
            )
            recv_buf = _eager_all_to_all_single(send_buf, uly_pg)
            return (
                recv_buf.permute(1, 2, 0, 3, 4)
                .contiguous()
                .reshape(batch, heads_local, seq_uly, head_dim)
            )

        q_uly = _fwd_qk(query_bhsd)
        k_uly = _fwd_qk(key_bhsd)
        v_send = (
            qkv[..., 2 * width :]
            .reshape(batch, seq_local, uly_size, heads_local, head_dim)
            .permute(2, 0, 3, 1, 4)
            .contiguous()
        )
        if batch == 1:
            v_recv = _eager_all_to_all_single(
                v_send.reshape(uly_size, heads_local, seq_local, head_dim), uly_pg
            )
            v_uly = (
                v_recv.transpose(0, 1)
                .contiguous()
                .reshape(1, heads_local, seq_uly, head_dim)
            )
        else:
            v_recv = _eager_all_to_all_single(v_send, uly_pg)
            v_uly = (
                v_recv.permute(1, 2, 0, 3, 4)
                .contiguous()
                .reshape(batch, heads_local, seq_uly, head_dim)
            )
    else:
        q_uly = query_bhsd.contiguous()
        k_uly = key_bhsd.contiguous()
        v_uly = (
            qkv[..., 2 * width :]
            .reshape(batch, seq_local, num_heads, head_dim)
            .transpose(1, 2)
            .contiguous()
        )

    kv_seq_len = _ring_padded_kv_seq_len(
        q_uly.shape[2], k_uly.shape[2], ring_size=ring_size
    )
    out_uly = tpu_ring_flash_attention_bhsd(
        q_uly,
        k_uly,
        v_uly,
        getattr(attn_layer, "softmax_scale", None),
        ring_size=ring_size,
        uly_size=uly_size,
        qk_prescaled=prescale,
        kv_seq_len=kv_seq_len,
    )

    if uly_size > 1:
        uly_pg = sp_group.ulysses_group
        if batch == 1:
            out_send = (
                out_uly.reshape(heads_local, uly_size, seq_local, head_dim)
                .transpose(0, 1)
                .contiguous()
            )
            out_recv = _eager_all_to_all_single(out_send, uly_pg)
            return (
                out_recv.permute(2, 0, 1, 3).contiguous().reshape(1, seq_local, width)
            )
        out_send = (
            out_uly.reshape(batch, heads_local, uly_size, seq_local, head_dim)
            .permute(2, 0, 1, 3, 4)
            .contiguous()
        )
        out_recv = _eager_all_to_all_single(out_send, uly_pg)
        return (
            out_recv.permute(1, 3, 0, 2, 4)
            .contiguous()
            .reshape(batch, seq_local, width)
        )
    return out_uly.transpose(1, 2).contiguous().reshape(batch, seq_local, width)


def wan_self_attention_fused(
    attn, hidden_states: torch.Tensor, rotary_emb: tuple, attn_metadata=None
) -> torch.Tensor:
    """``WanSelfAttention.forward`` with the fused q/k norm + RoPE kernel.

    Same computation as vLLM-Omni's forward (QKV projection, q/k RMSNorm over
    all heads, interleaved half-dim RoPE, attention, output projection).
    """
    qkv, _ = attn.to_qkv(hidden_states)
    batch, seq, width = qkv.shape
    cos, sin = rotary_emb  # (1 or batch, seq, 1, head_dim / 2) or pre-expanded
    cos_3d = _table_3d(cos, seq, attn.head_dim)
    sin_3d = _table_3d(sin, seq, attn.head_dim)
    heads = (attn.num_heads, attn.head_dim)
    emit_bhsd = _wan_qknorm_bhsd_enabled()
    prescale = (
        _wan_prescale_qk_enabled()
        and not getattr(getattr(attn, "attn", None), "causal", False)
        and getattr(attn_metadata, "attn_mask", None) is None
    )
    q_scale = _resolve_softmax_scale(attn) * LOG2_E if prescale else 1.0
    _set_qk_prescaled_flag(attn, prescale)

    from vllm_omni_torchtpu import attention as attn_mod
    from vllm_omni_torchtpu.patches import ulysses as ulysses_patches

    try:
        from vllm_omni_torchtpu import ring_ulysses_bhsd as ring_uly_mod  # type: ignore[attr-defined]
    except ImportError:
        ring_uly_mod = None

    active_ring_uly_provider = None
    for provider in (ring_uly_mod, attn_mod, ulysses_patches):
        if provider is None:
            continue
        can_use_ring_uly = getattr(provider, "can_use_ring_ulysses_bhsd", None)
        if can_use_ring_uly is not None and can_use_ring_uly(
            attn, hidden_states, attn_metadata
        ):
            active_ring_uly_provider = provider
            break

    value_bhsd: torch.Tensor | None = None
    qkv_stats: torch.Tensor | None = None
    use_qkv_stats = (
        emit_bhsd
        and _wan_qkv_bhsd_enabled()
        and _wan_qkv_precompute_stats_enabled()
        and active_ring_uly_provider is not None
        and _provider_accepts_precomputed_stats(
            getattr(active_ring_uly_provider, "ring_ulysses_flash_attention", None)
        )
    )
    if use_qkv_stats:
        valid_len_t = _get_valid_local_len_tensor(attn, seq, qkv.device)
        stats_op = _qkv_norm_rope_bhsd_stats_op(
            _wan_qkv_stats_block_rows(), prescaled=prescale
        )
        if prescale:
            query, key, value_bhsd, qkv_stats = stats_op(
                qkv,
                attn.norm_q.weight,
                attn.norm_k.weight,
                cos_3d,
                sin_3d,
                valid_len_t,
                attn.norm_q.variance_epsilon,
                attn.head_dim,
                q_scale,
            )
        else:
            query, key, value_bhsd, qkv_stats = stats_op(
                qkv,
                attn.norm_q.weight,
                attn.norm_k.weight,
                cos_3d,
                sin_3d,
                valid_len_t,
                attn.norm_q.variance_epsilon,
                attn.head_dim,
            )
    elif emit_bhsd and _wan_qkv_bhsd_enabled():
        qkv_op = _qkv_norm_rope_bhsd_op(_wan_qkv_block_rows(), prescaled=prescale)
        if prescale:
            query, key, value_bhsd = qkv_op(
                qkv,
                attn.norm_q.weight,
                attn.norm_k.weight,
                cos_3d,
                sin_3d,
                attn.norm_q.variance_epsilon,
                attn.head_dim,
                q_scale,
            )
        else:
            query, key, value_bhsd = qkv_op(
                qkv,
                attn.norm_q.weight,
                attn.norm_k.weight,
                cos_3d,
                sin_3d,
                attn.norm_q.variance_epsilon,
                attn.head_dim,
            )
    elif emit_bhsd:
        bhsd_op = _qk_norm_rope_bhsd_op(_wan_qknorm_block_rows(), prescaled=prescale)
        if prescale:
            query, key = bhsd_op(
                qkv,
                attn.norm_q.weight,
                attn.norm_k.weight,
                cos_3d,
                sin_3d,
                attn.norm_q.variance_epsilon,
                attn.head_dim,
                q_scale,
            )
        else:
            query, key = bhsd_op(
                qkv,
                attn.norm_q.weight,
                attn.norm_k.weight,
                cos_3d,
                sin_3d,
                attn.norm_q.variance_epsilon,
                attn.head_dim,
            )
    else:
        cos_2d = cos_3d.expand(batch, seq, attn.head_dim).reshape(batch * seq, -1)
        sin_2d = sin_3d.expand(batch, seq, attn.head_dim).reshape(batch * seq, -1)
        if prescale:
            query, key = _qk_norm_rope_prescaled_op()(
                qkv.reshape(batch * seq, width),
                attn.norm_q.weight,
                attn.norm_k.weight,
                cos_2d,
                sin_2d,
                attn.norm_q.variance_epsilon,
                attn.head_dim,
                q_scale,
            )
        else:
            query, key = _qk_norm_rope_op()(
                qkv.reshape(batch * seq, width),
                attn.norm_q.weight,
                attn.norm_k.weight,
                cos_2d,
                sin_2d,
                attn.norm_q.variance_epsilon,
                attn.head_dim,
            )
        query = query.reshape(batch, seq, *heads)
        key = key.reshape(batch, seq, *heads)

    can_use_bhsd = getattr(ulysses_patches, "can_use_ulysses_bhsd", None)
    if can_use_bhsd is not None and can_use_bhsd(attn, hidden_states, attn_metadata):
        out = ulysses_patches.ulysses_flash_attention(
            query,
            key,
            qkv,
            attn,
            attn_metadata,
            qk_prescaled=prescale,
        )
        return attn.dropout(attn.to_out(out.type_as(qkv)))

    if active_ring_uly_provider is not None:
        ring_kwargs: dict[str, Any] = {"qk_prescaled": prescale}
        if value_bhsd is not None:
            ring_kwargs["value_bhsd"] = value_bhsd
        if qkv_stats is not None:
            ring_kwargs["precomputed_stats"] = qkv_stats
        out = active_ring_uly_provider.ring_ulysses_flash_attention(
            query,
            key,
            qkv,
            attn,
            attn_metadata,
            **ring_kwargs,
        )
        return attn.dropout(attn.to_out(out.type_as(query)))

    if emit_bhsd and _can_use_ring_bhsd(attn, query, key, attn_metadata):
        out = _ulysses_ring_flash_attention_bhsd(
            query,
            key,
            qkv,
            attn,
            prescale=prescale,
        )
        return attn.dropout(attn.to_out(out.type_as(query)))

    if emit_bhsd:
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
    if value_bhsd is not None:
        value = value_bhsd.transpose(1, 2)
    else:
        value = qkv[..., 2 * attn.num_heads * attn.head_dim :].unflatten(2, heads)
    out = attn.attn(query, key, value, attn_metadata)
    out = out.flatten(2, 3).type_as(query)
    return attn.dropout(attn.to_out(out))
