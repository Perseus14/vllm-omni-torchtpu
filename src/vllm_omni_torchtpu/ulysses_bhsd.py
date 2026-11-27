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
"""BHSD-native Ulysses self-attention for Wan2.2 on TPU (one fused jax op).

Opt-in with ``VLLM_OMNI_TPU_ULYSSES_BHSD=1``; unset (the default) nothing is
patched. Today a Wan self-attention block moves q, k and v through two
relayouts each: ``patches/ulysses.py`` builds a shard-major all-to-all send
buffer (XLA lays it out with D and S swapped), and after the all-to-all the
tensors are transposed back to ``(B, S, H, D)`` only for
``flash_attention_bshd`` to swap them to ``(B, H, S, D)`` again (the block HLO
merges the last two into one ``as_strided`` copy per tensor). The output takes
the reverse trip.

Here the whole Ulysses attention runs as one ``pallas.jax_op`` over the
sequence-parallel group (``jax.shard_map`` on ``get_pallas_mesh``, the
mechanism the ring-attention op uses):

1. q, k and v (v sliced from ``qkv`` inside the op, so XLA fuses the slice)
   are laid out ``(H, S_local, D)``;
2. ``jax.lax.all_to_all(split_axis=heads, concat_axis=seq, tiled=True)``
   lands them directly in the kernel's ``(H / U, U * S_local, D)`` layout;
3. core's unchanged splash kernel runs on that layout (the glue of
   ``flash_attention_bshd`` without its transposes);
4. the kernel's ``(H / U, D, S)`` output goes back with
   ``all_to_all(split_axis=seq, concat_axis=heads)`` and becomes
   ``(S_local, H * D)`` for ``to_out``.

Same kernel, same block sizes, same fixed-m operands: the math is unchanged.
Heads stay in global order (device ``u`` of the Ulysses axis owns heads
``[u * H / U, (u + 1) * H / U)``), as in vLLM-Omni's strict Ulysses.
"""

from __future__ import annotations

import functools
import math
import os
from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax.sharding import PartitionSpec
from torch_tpu._internal import pallas
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ULYSSES_BHSD_ENV = "VLLM_OMNI_TPU_ULYSSES_BHSD"
_PATCHED = "_tpu_ulysses_bhsd_patched"


def ulysses_bhsd_enabled() -> bool:
    return os.environ.get(ULYSSES_BHSD_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _kernel_module() -> Any:
    from vllm_torchtpu.kernels.diffusion_attention import kernel as kernel_mod

    return kernel_mod


def flash_attention_bhsd_local(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    scale: float,
    q_seq_len: int | None = None,
    kv_seq_len: int | None = None,
    qk_prescaled: bool = False,
) -> jax.Array:
    """``flash_attention_bshd`` on ``(B, H, S, D)`` inputs, without transposes.

    Returns the kernel's native ``(B, H, D, q_seq_len)`` output. Mirrors core's
    ``flash_attention_bshd`` (block autotune, fixed-m operands when K/V spans
    more than one block, score scale) for the ``column_heads=None`` path; only
    the ``swapaxes`` in and the output transpose are gone. ``q_seq_len`` /
    ``kv_seq_len`` (default: the array extents) exclude trailing padding: the
    kernel masks K/V beyond ``kv_seq_len`` and the fixed-m operands are built
    on the unpadded rows only.
    """
    km = _kernel_module()
    _, heads, q_len_arr, head_dim = q.shape
    kv_len_arr = k.shape[2]
    q_len = q_len_arr if q_seq_len is None else q_seq_len
    kv_len = kv_len_arr if kv_seq_len is None else kv_seq_len
    spec = km.detect_spec()
    fixed_tiles = kv_len > spec.safe_kv_block
    bsizes = km._local_blocks(
        q_len,
        kv_len,
        **km.autotune_block_sizes(
            q_len, head_dim, 2, spec, kv_len, "fixedm" if fixed_tiles else "online"
        ),
    )
    use_fixed_m = kv_len > bsizes.block_kv
    # With qk_prescaled, q already carries scale * log2(e) (folded in fp32
    # upstream before its single bf16 rounding), so the kernel multiplies by 1.
    score_scale = 1.0 if qk_prescaled else scale * km.LOG2_E
    q = q.astype(jnp.bfloat16)
    k = k.astype(jnp.bfloat16)
    v = v.astype(jnp.bfloat16)
    if use_fixed_m:
        # Fixed-m operands on the real rows only (trailing padding excluded);
        # this is self-attention, so the real query rows are the first kv_len
        # ones.
        real_q = min(q_len, kv_len)
        mk_arr = km.fixed_m_operands(
            q[:, :, :real_q].astype(jnp.float32) * score_scale,
            k[:, :, :kv_len],
            gate=km.FIXED_M_SAFE_BOUND,
            seq_axis=2,
        )
    else:
        mk_arr = jnp.zeros((2, 1), jnp.float32)

    def _kernel_3d(q_3d: jax.Array, k_3d: jax.Array, v_3d: jax.Array) -> jax.Array:
        return km._splash_attention_forward(
            q_3d,
            k_3d,
            v_3d,
            mk_arr,
            bsizes,
            score_scale=score_scale,
            q_seq_len=q_len,
            kv_seq_len=kv_len,
            use_fixed_m=use_fixed_m,
            column_heads=None,
        )

    return jax.vmap(_kernel_3d, in_axes=(0, 0, 0), out_axes=0)(q, k, v)


def _ulysses_attention_body(
    q: jax.Array,
    k: jax.Array,
    qkv: jax.Array,
    *,
    heads: int,
    head_dim: int,
    scale: float,
    axis: str,
    qk_head_major: bool,
    qk_prescaled: bool,
    kv_seq_len: int | None,
) -> jax.Array:
    """One device's Ulysses self-attention.

    ``q`` / ``k``: ``(S_local, H * D)`` (``qk_head_major=False``) or
    ``(H, S_local * D)`` (head-major, a free view of ``(H, S_local, D)``);
    ``qkv``: ``(S_local, 3 * H * D)``, v is its last third. Returns
    ``(S_local, H * D)``. ``qk_prescaled``: q already carries
    ``scale * log2(e)`` (folded upstream in fp32), so the kernel's score scale
    is 1. ``kv_seq_len``: real global length when the sequence is padded at
    its end (keys beyond it are masked by the kernel).
    """
    s_local = qkv.shape[0]
    inner = heads * head_dim

    def to_hsd(x: jax.Array) -> jax.Array:
        return x.reshape(s_local, heads, head_dim).transpose(1, 0, 2)

    def seq_gather(x: jax.Array) -> jax.Array:
        # (H, S_local, D) -> (H / U, U * S_local, D), sequence in rank order.
        return jax.lax.all_to_all(x, axis, split_axis=0, concat_axis=1, tiled=True)

    if qk_head_major:
        qh = q.reshape(heads, s_local, head_dim)
        kh = k.reshape(heads, s_local, head_dim)
    else:
        qh, kh = to_hsd(q), to_hsd(k)
    qh, kh = seq_gather(qh), seq_gather(kh)
    vh = seq_gather(to_hsd(qkv[:, 2 * inner : 3 * inner]))
    out = flash_attention_bhsd_local(
        qh[None],
        kh[None],
        vh[None],
        scale=scale,
        kv_seq_len=kv_seq_len,
        qk_prescaled=qk_prescaled,
    )[0]
    # (H / U, D, U * S_local) -> (H, D, S_local), heads in global order.
    out = jax.lax.all_to_all(out, axis, split_axis=2, concat_axis=0, tiled=True)
    return out.transpose(2, 0, 1).reshape(s_local, inner)


@functools.cache
def _ulysses_attention_op(
    outer_size: int,
    uly_size: int,
    heads: int,
    head_dim: int,
    qk_head_major: bool,
    qk_prescaled: bool,
    kv_seq_len: int | None,
) -> Any:
    """Torch custom op for the fused Ulysses attention, built once per layout."""
    mesh = torch.tpu.pallas.get_pallas_mesh(  # type: ignore[attr-defined]
        axis_names=("outer", "uly"),
        mesh_shape=(outer_size, uly_size),
    )
    spec = PartitionSpec("outer", "uly", None, None)

    def _body(q: jax.Array, k: jax.Array, qkv: jax.Array, scale: float) -> jax.Array:
        out = _ulysses_attention_body(
            q[0, 0],
            k[0, 0],
            qkv[0, 0],
            heads=heads,
            head_dim=head_dim,
            scale=scale,
            axis="uly",
            qk_head_major=qk_head_major,
            qk_prescaled=qk_prescaled,
            kv_seq_len=kv_seq_len,
        )
        return out[None, None]

    def _fn(q: jax.Array, k: jax.Array, qkv: jax.Array, scale: float) -> jax.Array:
        return jax.shard_map(
            functools.partial(_body, scale=scale),
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        )(q, k, qkv)

    name = (
        f"pallas::wan_ulysses_bhsd_attn_{outer_size}_{uly_size}_{heads}_{head_dim}"
        f"_{'hm' if qk_head_major else 'sm'}_{'ps' if qk_prescaled else 'ns'}"
        f"_{kv_seq_len or 0}"
    )
    op = pallas.jax_op(
        name,
        _fn,
        mesh=mesh,
        input_partition_specs=(spec, spec, spec, None),
        output_partition_specs=(spec,),
    )
    op.register_fake(
        lambda q, k, qkv, scale: qkv.new_empty((*qkv.shape[:3], qkv.shape[3] // 3))
    )
    return op


def _ulysses_layout(attn: Any) -> tuple[int, int] | None:
    """``(outer, ulysses)`` sizes if ``attn``'s self-attention is strict Ulysses."""
    from vllm_omni.diffusion.attention.parallel.ulysses import (
        UlyssesParallelAttention,
    )
    from vllm_omni.diffusion.forward_context import (
        get_ulysses_mode,
        is_forward_context_available,
    )

    layer = attn.attn
    strategy = layer._get_active_parallel_strategy()
    if not isinstance(strategy, UlyssesParallelAttention):
        return None
    if getattr(layer, "use_ring", False) or strategy._sp_group.ring_world_size != 1:
        return None
    if (strategy._scatter_idx, strategy._gather_idx) != (2, 1) or strategy._use_sync:
        return None
    if getattr(strategy, "_ulysses_a2a_permute", False):
        return None
    if not is_forward_context_available() or get_ulysses_mode() != "strict":
        return None
    from vllm_omni_torchtpu.attention import TpuFlashAttentionImpl

    if not isinstance(layer.attention, TpuFlashAttentionImpl) or layer.attention.causal:
        return None
    uly = strategy._sp_group.ulysses_world_size
    world = torch.distributed.get_world_size()
    if uly <= 1 or world % uly:
        return None
    return world // uly, uly


def fused_layout(
    attn: Any, hidden_states: torch.Tensor, attn_metadata: Any = None
) -> tuple[int, int] | None:
    """``(outer, ulysses)`` when the fused path applies to this call, else None."""
    if hidden_states.shape[0] != 1 or hidden_states.dtype != torch.bfloat16:
        return None
    if attn_metadata is not None and (
        getattr(attn_metadata, "attn_mask", None) is not None
        or getattr(attn_metadata, "joint_query", None) is not None
        or getattr(attn_metadata, "joint_key", None) is not None
    ):
        return None
    if attn.num_kv_heads != attn.num_heads:
        return None
    layout = _ulysses_layout(attn)
    if layout is None or attn.num_heads % layout[1]:
        return None
    return layout


def _real_kv_len(s_local: int, uly: int) -> int | None:
    """Global real length when the SP sequence was padded at its end."""
    from vllm_omni.diffusion.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )

    if not is_forward_context_available():
        return None
    ctx = get_forward_context()
    real = ctx.sp_original_seq_len
    if real is None or not ctx.sp_padding_size or real >= s_local * uly:
        return None
    return int(real)


def can_use_ulysses_bhsd(
    attn: Any, hidden_states: torch.Tensor, attn_metadata: Any = None
) -> bool:
    """Whether the switch is on and the fused path applies to this call."""
    return ulysses_bhsd_enabled() and (
        fused_layout(attn, hidden_states, attn_metadata) is not None
    )


def ulysses_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    qkv: torch.Tensor,
    attn: Any,
    attn_metadata: Any = None,
    *,
    qk_prescaled: bool = False,
) -> torch.Tensor:
    """Fused Ulysses + flash self-attention for one WanSelfAttention call.

    Args:
      query, key: normalized, rotated q and k, either ``(B, S_local, H, D)``
        (or the flat ``(B * S_local, H * D)``) or head-major ``(B, H, S_local,
        D)``; B must be 1.
      qkv: the ``(1, S_local, 3 * H * D)`` projection (v is its last third).
      attn: the WanSelfAttention module.
      attn_metadata: unused beyond the checks in ``fused_layout``.
      qk_prescaled: q already carries ``softmax_scale * log2(e)``.

    Returns:
      The pre-``to_out`` attention output ``(1, S_local, H * D)``.
    """
    _, s_local, width = qkv.shape
    heads, head_dim = attn.num_heads, attn.head_dim
    layout = fused_layout(attn, qkv, attn_metadata)
    if layout is None:
        raise ValueError("ulysses_flash_attention: fused Ulysses path does not apply")
    outer, uly = layout
    head_major = (
        query.dim() == 4 and query.shape[1] == heads and query.shape[2] == s_local
    )
    op = _ulysses_attention_op(
        outer,
        uly,
        heads,
        head_dim,
        head_major,
        qk_prescaled,
        _real_kv_len(s_local, uly),
    )
    flat = (
        (1, 1, heads, s_local * head_dim)
        if head_major
        else (1, 1, s_local, heads * head_dim)
    )
    scale = attn.attn.attention.softmax_scale
    out = op(
        query.reshape(flat),
        key.reshape(flat),
        qkv.reshape(1, 1, s_local, width),
        float(scale if scale is not None else 1.0 / math.sqrt(head_dim)),
    )
    return out.reshape(1, s_local, heads * head_dim)


def _qkv_norm_rope(
    attn: Any, hidden_states: torch.Tensor, rotary_emb: tuple
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """QKV projection + fused q/k RMSNorm + RoPE, as ``wan_self_attention_fused``.

    Same calls as ``rope.wan_self_attention_fused`` up to the attention call
    (kept here so that file's owner can change its layout independently).
    """
    from vllm_omni_torchtpu import rope as rope_mod

    _repeat_pairs = rope_mod._repeat_pairs
    # wan22/compile adds qk_norm_rope_op_for (pre-built op under torch.compile);
    # on the base this path is eager, where the @run_once builder is right.
    op_for = getattr(rope_mod, "qk_norm_rope_op_for", None)
    qk_op = op_for(attn) if op_for is not None else rope_mod._qk_norm_rope_op()

    qkv, _ = attn.to_qkv(hidden_states)
    batch, seq, width = qkv.shape
    cos, sin = rotary_emb

    def table(t: torch.Tensor) -> torch.Tensor:
        t = _repeat_pairs(t.reshape(t.shape[0], seq, -1))
        return t.expand(batch, seq, attn.head_dim).reshape(batch * seq, -1)

    query, key = qk_op(
        qkv.reshape(batch * seq, width),
        attn.norm_q.weight,
        attn.norm_k.weight,
        table(cos),
        table(sin),
        attn.norm_q.variance_epsilon,
        attn.head_dim,
    )
    return qkv, query, key


def patch_wan_ulysses_bhsd() -> None:
    """Route Wan self-attention through the fused op when opted in.

    Wraps whatever ``WanSelfAttention.forward`` is installed (the fused q/k
    norm + RoPE forward from ``patches``); calls it unchanged whenever the
    fused Ulysses path does not apply.
    """
    if not ulysses_bhsd_enabled():
        return
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanSelfAttention,
    )

    from vllm_omni_torchtpu.rope import can_fuse_qk_norm_rope

    current = WanSelfAttention.forward
    if getattr(current, _PATCHED, False):
        return
    from vllm_omni_torchtpu import rope as rope_mod

    if getattr(rope_mod, "CALLS_ULYSSES_BHSD", False):
        # The fused q/k norm + RoPE call site already routes through
        # ulysses_flash_attention; do not wrap it a second time.
        return

    def _bhsd_forward(
        self: Any,
        hidden_states: torch.Tensor,
        rotary_emb: Any = None,
        attn_metadata: Any = None,
    ) -> torch.Tensor:
        layout = (
            fused_layout(self, hidden_states, attn_metadata)
            if can_fuse_qk_norm_rope(self, hidden_states, rotary_emb)
            else None
        )
        if layout is None:
            return current(self, hidden_states, rotary_emb, attn_metadata)
        qkv, query, key = _qkv_norm_rope(self, hidden_states, rotary_emb)
        out = ulysses_flash_attention(query, key, qkv, self, attn_metadata)
        return self.dropout(self.to_out(out.type_as(qkv)))

    setattr(_bhsd_forward, _PATCHED, True)
    WanSelfAttention.forward = _bhsd_forward
    logger.info(
        "Applied TPU patch: %s (BHSD-native Ulysses attention).", ULYSSES_BHSD_ENV
    )
