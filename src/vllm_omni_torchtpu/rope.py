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
from functools import cache as run_once
from typing import Any

import jax
import torch
from torch_tpu._internal import pallas
from vllm_torchtpu.envs import env_bool

from vllm_omni_torchtpu.kernels.diffusion_attention.qk_norm_rope import qk_norm_rope

WAN_PRESCALE_QK_ENV = "VLLM_OMNI_TPU_WAN_PRESCALE_QK"
_VALID_LOCAL_LEN_CACHE: dict[tuple[str, int, int], torch.Tensor] = {}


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
    """Interleaved RoPE of ``x`` (..., D) with half-dim ``cos``/``sin`` (..., D/2).

    In ``torch.bfloat16`` (the dtype Wan and LingBot-World pass after
    ``to(x.dtype)``), ``x @ P`` is bit-exact because each column of ``P``
    has a single ``+-1`` entry. In ``torch.float32``, TPU matmuls default
    to bf16 input rounding unless high precision is configured.
    """
    swapped = torch.matmul(x, _pair_swap_matrix(x.shape[-1], x.dtype, x.device))
    return (x * _repeat_pairs(cos) + swapped * _repeat_pairs(sin)).to(x.dtype)


def rotary_embedding_wan_forward(
    self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Drop-in ``RotaryEmbeddingWan.forward`` for bf16 interleaved half-dim tables."""
    if not (self.interleaved and self.half_head_dim) or x.dtype != torch.bfloat16:
        return self._forward_method(x, cos, sin)
    # vLLM-Omni 0.32 (vllm-omni#8112) lets callers such as LingBot-World pass
    # (tokens, D/2) tables; expand them to (1, S, 1, D/2) as forward_native does.
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(2)
        sin = sin.unsqueeze(0).unsqueeze(2)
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


def wan_self_attention_fused(
    attn, hidden_states: torch.Tensor, rotary_emb: tuple, attn_metadata=None
) -> torch.Tensor:
    """``WanSelfAttention.forward`` with the fused q/k norm + RoPE kernel.

    Same computation as vLLM-Omni's forward (QKV projection, q/k RMSNorm over
    all heads, interleaved half-dim RoPE, attention, output projection).
    """
    qkv, _ = attn.to_qkv(hidden_states)
    batch, seq, width = qkv.shape
    cos, sin = rotary_emb  # (1 or batch, seq, 1, head_dim / 2)

    def table(t: torch.Tensor) -> torch.Tensor:
        return (
            _table_3d(t, seq, attn.head_dim)
            .expand(batch, seq, attn.head_dim)
            .reshape(batch * seq, -1)
        )

    query, key = _qk_norm_rope_op()(
        qkv.reshape(batch * seq, width),
        attn.norm_q.weight,
        attn.norm_k.weight,
        table(cos),
        table(sin),
        attn.norm_q.variance_epsilon,
        attn.head_dim,
    )
    heads = (attn.num_heads, attn.head_dim)
    query = query.reshape(batch, seq, *heads)
    key = key.reshape(batch, seq, *heads)
    value = qkv[..., 2 * attn.num_heads * attn.head_dim :].unflatten(2, heads)
    out = attn.attn(query, key, value, attn_metadata)
    out = out.flatten(2, 3).type_as(query)
    return attn.dropout(attn.to_out(out))


def _wan_prescale_qk_enabled() -> bool:
    return bool(env_bool(WAN_PRESCALE_QK_ENV, False)())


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


def _table_3d(t: torch.Tensor, seq: int, head_dim: int) -> torch.Tensor:
    """Return ``(1 or B, seq, head_dim)`` repeated-pair RoPE table."""
    if t.ndim == 2 and t.shape[-1] == head_dim:
        return t.reshape(-1, seq, head_dim)
    if t.ndim == 3 and t.shape[-1] == head_dim:
        return t
    return _repeat_pairs(t.reshape(t.shape[0], seq, -1))
