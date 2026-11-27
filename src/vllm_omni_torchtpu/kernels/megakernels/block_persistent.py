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
"""Track E: Whole-40-block ``jax.lax.scan`` and Phase E2 persistent block runner.

Phase E1 (``VLLM_OMNI_TPU_WAN_SCAN_BLOCKS=1``, default off):
    Consolidates ``WanTransformer3DModel.blocks[start:end]`` (40 blocks) into a
    single ``pallas.jax_op`` executing ``jax.lax.scan`` inside one distributed
    ``jax.shard_map(mesh=("batch", "ring", "uly"))``. Eliminates per-block HLO
    graph cuts, boundary barriers/pad glue between adjacent blocks, per-layer
    SPMD setup, and 40x compilation multiplication while keeping 100% math
    exactness using existing Pallas primitives (single-pass D-minor
    AdaLN/LayerNorm, ``qkv_norm_rope_bhsd_with_stats``, 2D Ring-Ulysses
    attention, fused Q-norm cross-attention, and FP32 ``lax.tanh`` GELU).

Phase E2 (``WanBlockPhaseCallbacks`` + ``make_wan_persistent_phase_runner``):
    Exposes clean per-phase callbacks (``qkv_fn``, ``attn_fn``,
    ``oproj_xattn_fn``, ``ffn_fn``) over the stacked ``[L, ...]`` weight
    layout so Tracks A–D megakernels plug directly into one cross-layer
    persistent pipeline, plus a reusable ``pl.run_scoped`` +
    ``pltpu.emit_pipeline`` persistent block scaffold.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import functools
import gc
import math
import os
from typing import Any, NamedTuple
import weakref

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import PartitionSpec
import torch
import torch.nn as nn
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

from vllm_omni_torchtpu.kernels.diffusion_attention.cross_attention import (
    fused_cross_attn_q_norm,
    supports_fused_cross_attn_shapes,
)
from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
    LOG2_E,
    can_use_uly_split_residual,
    flash_attention_bhsd,
)
from vllm_omni_torchtpu.kernels.diffusion_attention.qk_norm_rope import (
    DEFAULT_BLOCK_ROWS as DEFAULT_QKV_BLOCK_ROWS,
    qkv_norm_rope_bhsd_with_stats,
)
from vllm_omni_torchtpu.kernels.wan_norm_adaln import wan_layer_norm_adaln

logger = init_logger(__name__)

WAN_SCAN_BLOCKS_ENV = "VLLM_OMNI_TPU_WAN_SCAN_BLOCKS"
WAN_SCAN_KN_ENV = "VLLM_OMNI_TPU_WAN_SCAN_KN"
WAN_SCAN_UNROLL_ENV = "VLLM_OMNI_TPU_WAN_SCAN_UNROLL"
WAN_SCAN_RELEASE_WEIGHTS_ENV = "VLLM_OMNI_TPU_WAN_SCAN_RELEASE_WEIGHTS"
WAN_SCAN_PRECOMPUTE_CROSS_KV_ENV = "VLLM_OMNI_TPU_WAN_SCAN_PRECOMPUTE_CROSS_KV"
WAN_SCAN_VMEM_KIB_ENV = "VLLM_OMNI_TPU_WAN_SCAN_VMEM_KIB"
WAN_SCAN_DOT_F32_ENV = "VLLM_OMNI_TPU_WAN_SCAN_DOT_F32"

DEFAULT_SCAN_VMEM_LIMIT_BYTES = 58 * 1024 * 1024

_PATCHED = "_tpu_wan_scan_blocks_patched"
_STACKED_ATTR = "_tpu_wan_stacked_weights"
_CROSS_KV_CACHE_ATTR = "_tpu_wan_stacked_cross_kv_cache"
_MAX_CROSS_KV_CACHE_ENTRIES = 4
_SUPPORTED_FUSED_CROSS_KV_MIN_S = 8
_SUPPORTED_FUSED_CROSS_KV_MAX_S = 512


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return int(raw)


def wan_scan_blocks_enabled() -> bool:
    return _env_bool(WAN_SCAN_BLOCKS_ENV, default=False)


def wan_scan_kn_enabled() -> bool:
    return _env_bool(WAN_SCAN_KN_ENV, default=False)


def wan_scan_unroll() -> int:
    val = _env_int(WAN_SCAN_UNROLL_ENV, default=1)
    return max(1, val)


def wan_scan_vmem_limit_bytes() -> int:
    kib = _env_int(
        WAN_SCAN_VMEM_KIB_ENV,
        default=DEFAULT_SCAN_VMEM_LIMIT_BYTES // 1024,
    )
    return max(1024 * 1024, kib * 1024)


def wan_scan_dot_f32_enabled() -> bool:
    return _env_bool(WAN_SCAN_DOT_F32_ENV, default=False)


@dataclass(frozen=True)
class WanBlockConfig:
    """Static architecture & lowering config for ``WanTransformerBlock`` scan."""

    num_layers: int
    dim: int
    ffn_dim: int
    num_heads: int
    head_dim: int
    norm1_eps: float
    norm2_eps: float
    norm3_eps: float
    attn1_eps: float
    attn2_eps: float
    attn1_softmax_scale: float
    attn2_softmax_scale: float
    has_norm2: bool = True
    kn_weights: bool = False
    ring_size: int = 1
    uly_size: int = 1
    outer_size: int = 1
    kv_seq_len: int | None = None
    output_slice_a2a: bool = True
    native_uly_split: bool = True
    fuse_final_norm: bool = True
    qkv_block_rows: int = DEFAULT_QKV_BLOCK_ROWS
    vmem_limit_bytes: int | None = DEFAULT_SCAN_VMEM_LIMIT_BYTES
    unroll: int = 1
    interpret: bool = False
    dot_accum_f32: bool = True

    @property
    def attn1_q_scale(self) -> float:
        return float(self.attn1_softmax_scale) * LOG2_E

    def key_tuple(self) -> tuple[Any, ...]:
        return (
            self.num_layers,
            self.dim,
            self.ffn_dim,
            self.num_heads,
            self.head_dim,
            self.norm1_eps,
            self.norm2_eps,
            self.norm3_eps,
            self.attn1_eps,
            self.attn2_eps,
            self.attn1_softmax_scale,
            self.attn2_softmax_scale,
            self.has_norm2,
            self.kn_weights,
            self.ring_size,
            self.uly_size,
            self.outer_size,
            self.kv_seq_len,
            self.output_slice_a2a,
            self.native_uly_split,
            self.fuse_final_norm,
            self.qkv_block_rows,
            self.vmem_limit_bytes,
            self.unroll,
            self.interpret,
            self.dot_accum_f32,
        )


@dataclass
class WanStackedBlockWeights:
    """Stacked ``[L, ...]`` parameter arrays for ``L`` homogeneous Wan blocks."""

    num_layers: int
    dim: int
    ffn_dim: int
    num_heads: int
    head_dim: int
    norm1_eps: float
    norm2_eps: float
    norm3_eps: float
    attn1_eps: float
    attn2_eps: float
    attn1_softmax_scale: float
    attn2_softmax_scale: float
    has_norm2: bool
    kn_weights: bool
    # Stacked tensors ([L, ...]):
    scale_shift_table: torch.Tensor
    attn1_to_qkv_w: torch.Tensor
    attn1_to_qkv_b: torch.Tensor
    attn1_norm_q_w: torch.Tensor
    attn1_norm_k_w: torch.Tensor
    attn1_to_out_w: torch.Tensor
    attn1_to_out_b: torch.Tensor
    norm2_w: torch.Tensor
    norm2_b: torch.Tensor
    attn2_to_q_w: torch.Tensor
    attn2_to_q_b: torch.Tensor
    attn2_norm_q_w: torch.Tensor
    attn2_to_out_w: torch.Tensor
    attn2_to_out_b: torch.Tensor
    ffn_net0_w: torch.Tensor
    ffn_net0_b: torch.Tensor
    ffn_net2_w: torch.Tensor
    ffn_net2_b: torch.Tensor
    # Cross-attention K/V projection weights (used to precompute prompt KV):
    attn2_to_k_w: torch.Tensor
    attn2_to_k_b: torch.Tensor
    attn2_to_v_w: torch.Tensor
    attn2_to_v_b: torch.Tensor
    attn2_norm_k_w: torch.Tensor

    def weight_tuple(self) -> tuple[torch.Tensor, ...]:
        return (
            self.scale_shift_table,
            self.attn1_to_qkv_w,
            self.attn1_to_qkv_b,
            self.attn1_norm_q_w,
            self.attn1_norm_k_w,
            self.attn1_to_out_w,
            self.attn1_to_out_b,
            self.norm2_w,
            self.norm2_b,
            self.attn2_to_q_w,
            self.attn2_to_q_b,
            self.attn2_norm_q_w,
            self.attn2_to_out_w,
            self.attn2_to_out_b,
            self.ffn_net0_w,
            self.ffn_net0_b,
            self.ffn_net2_w,
            self.ffn_net2_b,
        )


class WanBlockLayerSlice(NamedTuple):
    """Single-layer weight slice carried by ``jax.lax.scan``."""

    scale_shift_table: jax.Array
    attn1_to_qkv_w: jax.Array
    attn1_to_qkv_b: jax.Array
    attn1_norm_q_w: jax.Array
    attn1_norm_k_w: jax.Array
    attn1_to_out_w: jax.Array
    attn1_to_out_b: jax.Array
    norm2_w: jax.Array
    norm2_b: jax.Array
    attn2_to_q_w: jax.Array
    attn2_to_q_b: jax.Array
    attn2_norm_q_w: jax.Array
    attn2_to_out_w: jax.Array
    attn2_to_out_b: jax.Array
    ffn_net0_w: jax.Array
    ffn_net0_b: jax.Array
    ffn_net2_w: jax.Array
    ffn_net2_b: jax.Array
    cross_k_hm: jax.Array
    cross_v_hm: jax.Array


@dataclass(frozen=True)
class WanBlockPhaseCallbacks:
    """Optional Track A–D phase overrides plugged into ``run_wan_block_scan_jax``.

    Every callback executes inside the ``jax.lax.scan`` step (and inside the
    single ``jax.shard_map`` over ``("batch", "ring", "uly")`` when distributed)
    so Tracks A–D megakernels chain in-HBM or VMEM without cross-layer Python
    breaks:

    - ``qkv_fn(layer_idx, hidden_states, scale_msa, shift_msa, cos, sin, valid_local_len, lw, cfg)``
      -> ``(q_bhsd, k_bhsd, v_bhsd, qkv_stats)``
    - ``attn_fn(layer_idx, q_bhsd, k_bhsd, v_bhsd, qkv_stats, lw, cfg)``
      -> ``attn1_out`` with shape ``(B, S_loc, D)``
    - ``oproj_xattn_fn(layer_idx, hidden_states, attn1_out, gate_msa, lw, cfg)``
      -> post-cross-attention ``hidden_states`` with shape ``(B, S_loc, D)``
    - ``ffn_fn(layer_idx, hidden_states, c_scale_msa, c_shift_msa, c_gate_msa, lw, cfg)``
      -> post-FFN ``hidden_states`` with shape ``(B, S_loc, D)``
    """

    qkv_fn: Callable[..., tuple[jax.Array, jax.Array, jax.Array, jax.Array]] | None = None
    attn_fn: Callable[..., jax.Array] | None = None
    oproj_xattn_fn: Callable[..., jax.Array] | None = None
    ffn_fn: Callable[..., jax.Array] | None = None


def _exact_tanh_gelu_jax(x: jax.Array) -> jax.Array:
    """FP32 ``stablehlo.tanh(..., HIGHEST)`` GELU matching ``patches/__init__.py``."""
    sqrt_2_over_pi = math.sqrt(2.0 / math.pi)
    cubic_coeff = sqrt_2_over_pi * 0.044715
    xf = x.astype(jnp.float32)
    u = xf * (
        jnp.float32(sqrt_2_over_pi) + jnp.float32(cubic_coeff) * (xf * xf)
    )
    accuracy = getattr(getattr(lax, "AccuracyMode", None), "HIGHEST", None)
    t = lax.tanh(u, accuracy=accuracy) if accuracy is not None else lax.tanh(u)
    return (jnp.float32(0.5) * xf * (jnp.float32(1.0) + t)).astype(x.dtype)


def _linear_3d_jax(
    x: jax.Array,
    w: jax.Array,
    b: jax.Array | None,
    *,
    kn_weights: bool = False,
    accum_f32: bool = True,
) -> jax.Array:
    """Compute ``x @ w.T + b`` (or ``x @ w + b`` when ``kn_weights=True``)."""
    rhs_contract = 0 if kn_weights else 1
    out_dtype = jnp.float32 if accum_f32 else x.dtype
    y = lax.dot_general(
        x,
        w.astype(x.dtype),
        (((x.ndim - 1,), (rhs_contract,)), ((), ())),
        preferred_element_type=out_dtype,
    )
    if b is not None:
        if accum_f32:
            y = y + b.astype(jnp.float32)
        else:
            y = y + b.astype(y.dtype)
    return y.astype(x.dtype)


def _single_chip_self_attn_jax(
    q_bhsd: jax.Array,
    k_bhsd: jax.Array,
    v_bhsd: jax.Array,
    valid_local_len: jax.Array,
    *,
    scale: float,
    qk_prescaled: bool,
    interpret: bool,
) -> jax.Array:
    """Exact self-attention fallback when ``ring_size == 1 and uly_size == 1``."""
    batch, num_heads, seq_len, head_dim = q_bhsd.shape
    if (
        not interpret
        and seq_len >= 128
        and seq_len % 128 == 0
        and head_dim % 128 == 0
    ):
        attn_bhsd = flash_attention_bhsd(
            q_bhsd,
            k_bhsd,
            v_bhsd,
            scale=1.0 if qk_prescaled else scale,
            kv_seq_len=None,
            qk_prescaled=qk_prescaled,
            interpret=interpret,
        )
        return attn_bhsd.transpose(0, 2, 1, 3).reshape(batch, seq_len, num_heads * head_dim)

    q_f32 = q_bhsd.astype(jnp.float32)
    k_f32 = k_bhsd.astype(jnp.float32)
    v_f32 = v_bhsd.astype(jnp.float32)
    logits = jnp.einsum("bhqd,bhkd->bhqk", q_f32, k_f32)
    if not qk_prescaled:
        logits = logits * jnp.float32(scale * LOG2_E)
    pos = jnp.arange(seq_len, dtype=jnp.int32)
    vlen = valid_local_len.reshape(()).astype(jnp.int32)
    mask = pos[None, None, None, :] < vlen
    logits = jnp.where(mask, logits, jnp.float32(-1e30))
    m = jnp.max(logits, axis=-1, keepdims=True)
    p = jnp.exp2(logits - m)
    denom = jnp.maximum(jnp.sum(p, axis=-1, keepdims=True), jnp.float32(1e-20))
    out = jnp.einsum("bhqk,bhkd->bhqd", p / denom, v_f32).astype(q_bhsd.dtype)
    return out.transpose(0, 2, 1, 3).reshape(batch, seq_len, num_heads * head_dim)


def _jax_cross_attn_fallback(
    q_raw: jax.Array,
    k_hm: jax.Array,
    v_hm: jax.Array,
    gamma_scale: jax.Array,
    inv_rms: jax.Array,
) -> jax.Array:
    """Pure-JAX exact cross-attention when fused Pallas tile shape is inapplicable."""
    batch, q_len, inner_dim = q_raw.shape
    num_kv_heads = k_hm.shape[1]
    head_dim = k_hm.shape[3]
    num_heads = inner_dim // head_dim
    heads_per_kv = num_heads // num_kv_heads

    q32 = q_raw.astype(jnp.float32)
    q_norm = (q32 * inv_rms[..., None] * gamma_scale.astype(jnp.float32)[None, None, :]).astype(
        q_raw.dtype
    )
    q_4d = q_norm.reshape(batch, q_len, num_heads, head_dim).transpose(0, 2, 1, 3).astype(jnp.float32)
    k_rep = jnp.repeat(k_hm, heads_per_kv, axis=1).astype(jnp.float32)
    v_rep = jnp.repeat(v_hm, heads_per_kv, axis=1).astype(jnp.float32)
    # gamma_scale already includes (softmax_scale * LOG2_E).
    logits = jnp.einsum("bhqd,bhkd->bhqk", q_4d, k_rep)
    m = jnp.max(logits, axis=-1, keepdims=True)
    p = jnp.exp2(logits - m)
    denom = jnp.maximum(jnp.sum(p, axis=-1, keepdims=True), jnp.float32(1e-20))
    out = jnp.einsum("bhqk,bhkd->bhqd", p / denom, v_rep).astype(q_raw.dtype)
    return out.transpose(0, 2, 1, 3).reshape(batch, q_len, inner_dim)


def _default_qkv_phase(
    _layer_idx: jax.Array,
    hidden_states: jax.Array,
    scale_msa: jax.Array,
    shift_msa: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    valid_local_len: jax.Array,
    lw: WanBlockLayerSlice,
    cfg: WanBlockConfig,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    norm_hs = wan_layer_norm_adaln(
        hidden_states,
        scale_msa,
        shift_msa,
        eps=cfg.norm1_eps,
        has_adaln=True,
        has_weight=False,
        has_bias=False,
        vmem_limit_bytes=cfg.vmem_limit_bytes,
        interpret=cfg.interpret,
    )
    qkv = _linear_3d_jax(
        norm_hs,
        lw.attn1_to_qkv_w,
        lw.attn1_to_qkv_b,
        kn_weights=cfg.kn_weights,
        accum_f32=cfg.dot_accum_f32,
    )
    return qkv_norm_rope_bhsd_with_stats(
        qkv,
        lw.attn1_norm_q_w,
        lw.attn1_norm_k_w,
        cos,
        sin,
        valid_local_len,
        eps=cfg.attn1_eps,
        head_dim=cfg.head_dim,
        block_rows=cfg.qkv_block_rows,
        q_scale=cfg.attn1_q_scale,
        k_scale=1.0,
        vmem_limit_bytes=cfg.vmem_limit_bytes,
        interpret=cfg.interpret,
    )


def _default_attn_phase(
    _layer_idx: jax.Array,
    q_bhsd: jax.Array,
    k_bhsd: jax.Array,
    v_bhsd: jax.Array,
    qkv_stats: jax.Array,
    valid_local_len: jax.Array,
    _lw: WanBlockLayerSlice,
    cfg: WanBlockConfig,
) -> jax.Array:
    if cfg.ring_size > 1:
        from vllm_omni_torchtpu.ring_ulysses_bhsd import _ring_ulysses_attention_body

        out_2d = _ring_ulysses_attention_body(
            q_bhsd[0],
            k_bhsd[0],
            v_bhsd[0],
            heads=cfg.num_heads,
            head_dim=cfg.head_dim,
            scale=cfg.attn1_softmax_scale,
            ring_axis="ring",
            uly_axis="uly",
            qk_head_major=True,
            v_head_major=True,
            qk_prescaled=True,
            kv_seq_len=cfg.kv_seq_len,
            output_slice_a2a=cfg.output_slice_a2a,
            precomputed_stats=qkv_stats[0],
            native_uly_split=cfg.native_uly_split,
            fuse_final_norm=cfg.fuse_final_norm,
        )
        return out_2d[None, :, :]
    return _single_chip_self_attn_jax(
        q_bhsd,
        k_bhsd,
        v_bhsd,
        valid_local_len,
        scale=cfg.attn1_softmax_scale,
        qk_prescaled=True,
        interpret=cfg.interpret,
    )


def _default_oproj_xattn_phase(
    _layer_idx: jax.Array,
    hidden_states: jax.Array,
    attn1_out: jax.Array,
    gate_msa: jax.Array,
    lw: WanBlockLayerSlice,
    cfg: WanBlockConfig,
) -> jax.Array:
    attn1_proj = _linear_3d_jax(
        attn1_out,
        lw.attn1_to_out_w,
        lw.attn1_to_out_b,
        kn_weights=cfg.kn_weights,
        accum_f32=cfg.dot_accum_f32,
    )
    hidden_states = (
        hidden_states + attn1_proj * gate_msa.astype(hidden_states.dtype)
    ).astype(hidden_states.dtype)

    if cfg.has_norm2:
        norm2_out = wan_layer_norm_adaln(
            hidden_states,
            lw.norm2_w,
            lw.norm2_b,
            eps=cfg.norm2_eps,
            has_adaln=False,
            has_weight=True,
            has_bias=True,
            vmem_limit_bytes=cfg.vmem_limit_bytes,
            interpret=cfg.interpret,
        )
    else:
        norm2_out = hidden_states

    q_cross_raw = _linear_3d_jax(
        norm2_out,
        lw.attn2_to_q_w,
        lw.attn2_to_q_b,
        kn_weights=cfg.kn_weights,
        accum_f32=cfg.dot_accum_f32,
    )
    q_cross_f32 = q_cross_raw.astype(jnp.float32)
    mean_sq = jnp.mean(q_cross_f32 * q_cross_f32, axis=-1)
    inv_rms = lax.rsqrt(mean_sq + jnp.float32(cfg.attn2_eps))
    gamma_scale = lw.attn2_norm_q_w.astype(jnp.float32) * jnp.float32(
        cfg.attn2_softmax_scale * LOG2_E
    )

    q_len = int(q_cross_raw.shape[1])
    kv_len = int(lw.cross_k_hm.shape[2])
    num_kv_heads = int(lw.cross_k_hm.shape[1])
    if supports_fused_cross_attn_shapes(
        q_len, kv_len, cfg.num_heads, num_kv_heads, cfg.head_dim
    ):
        xattn_out = fused_cross_attn_q_norm(
            q_cross_raw,
            lw.cross_k_hm,
            lw.cross_v_hm,
            gamma_scale,
            inv_rms,
            kv_head_major=True,
            interpret=cfg.interpret,
            vmem_limit_bytes=cfg.vmem_limit_bytes,
        )
    else:
        xattn_out = _jax_cross_attn_fallback(
            q_cross_raw, lw.cross_k_hm, lw.cross_v_hm, gamma_scale, inv_rms
        )

    attn2_proj = _linear_3d_jax(
        xattn_out,
        lw.attn2_to_out_w,
        lw.attn2_to_out_b,
        kn_weights=cfg.kn_weights,
        accum_f32=cfg.dot_accum_f32,
    )
    return (hidden_states + attn2_proj).astype(hidden_states.dtype)


def _default_ffn_phase(
    _layer_idx: jax.Array,
    hidden_states: jax.Array,
    c_scale_msa: jax.Array,
    c_shift_msa: jax.Array,
    c_gate_msa: jax.Array,
    lw: WanBlockLayerSlice,
    cfg: WanBlockConfig,
) -> jax.Array:
    norm3_out = wan_layer_norm_adaln(
        hidden_states,
        c_scale_msa,
        c_shift_msa,
        eps=cfg.norm3_eps,
        has_adaln=True,
        has_weight=False,
        has_bias=False,
        vmem_limit_bytes=cfg.vmem_limit_bytes,
        interpret=cfg.interpret,
    )
    ffn_h = _linear_3d_jax(
        norm3_out,
        lw.ffn_net0_w,
        lw.ffn_net0_b,
        kn_weights=cfg.kn_weights,
        accum_f32=cfg.dot_accum_f32,
    )
    ffn_act = _exact_tanh_gelu_jax(ffn_h)
    ffn_out = _linear_3d_jax(
        ffn_act,
        lw.ffn_net2_w,
        lw.ffn_net2_b,
        kn_weights=cfg.kn_weights,
        accum_f32=cfg.dot_accum_f32,
    )
    return (
        hidden_states + ffn_out * c_gate_msa.astype(hidden_states.dtype)
    ).astype(hidden_states.dtype)


def _split_temb_modulations(
    scale_shift_row: jax.Array, temb: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute ``scale_shift_table[l] + temb`` split into 6 modulation tensors."""
    mod_dtype = jnp.result_type(scale_shift_row.dtype, temb.dtype)
    if temb.ndim == 4:
        mod = scale_shift_row[None, None, :, :].astype(mod_dtype) + temb.astype(
            mod_dtype
        )
        return tuple(mod[:, :, i, :] for i in range(6))  # type: ignore[return-value]
    mod = scale_shift_row[None, :, :].astype(mod_dtype) + temb.astype(mod_dtype)
    return tuple(mod[:, i : i + 1, :] for i in range(6))  # type: ignore[return-value]


def _wan_scan_step(
    hs: jax.Array,
    item: tuple[jax.Array, WanBlockLayerSlice],
    *,
    temb: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    valid_local_len: jax.Array,
    cfg: WanBlockConfig,
    callbacks: WanBlockPhaseCallbacks,
) -> tuple[jax.Array, None]:
    qkv_fn = callbacks.qkv_fn or _default_qkv_phase
    attn_fn = callbacks.attn_fn or _default_attn_phase
    oproj_xattn_fn = callbacks.oproj_xattn_fn or _default_oproj_xattn_phase
    ffn_fn = callbacks.ffn_fn or _default_ffn_phase

    layer_idx, lw = item
    shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
        _split_temb_modulations(lw.scale_shift_table, temb)
    )
    q_bhsd, k_bhsd, v_bhsd, qkv_stats = qkv_fn(
        layer_idx,
        hs,
        scale_msa,
        shift_msa,
        cos,
        sin,
        valid_local_len,
        lw,
        cfg,
    )
    attn1_out = attn_fn(
        layer_idx, q_bhsd, k_bhsd, v_bhsd, qkv_stats, valid_local_len, lw, cfg
    )
    hs = oproj_xattn_fn(layer_idx, hs, attn1_out, gate_msa, lw, cfg)
    hs = ffn_fn(layer_idx, hs, c_scale_msa, c_shift_msa, c_gate_msa, lw, cfg)
    return hs, None


@functools.partial(jax.jit, static_argnames=("cfg", "callbacks"))
def _run_wan_block_scan_jitted(
    hidden_states: jax.Array,
    temb: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    valid_local_len: jax.Array,
    scan_inputs: tuple[jax.Array, WanBlockLayerSlice],
    *,
    cfg: WanBlockConfig,
    callbacks: WanBlockPhaseCallbacks,
) -> jax.Array:
    step_fn = functools.partial(
        _wan_scan_step,
        temb=temb,
        cos=cos,
        sin=sin,
        valid_local_len=valid_local_len,
        cfg=cfg,
        callbacks=callbacks,
    )
    out_hs, _ = lax.scan(step_fn, hidden_states, scan_inputs, unroll=cfg.unroll)
    return out_hs


def run_wan_block_scan_jax(
    hidden_states: jax.Array,
    temb: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    valid_local_len: jax.Array,
    cross_k_hm: jax.Array,
    cross_v_hm: jax.Array,
    *,
    stacked_weights: tuple[jax.Array, ...],
    cfg: WanBlockConfig,
    callbacks: WanBlockPhaseCallbacks | None = None,
) -> jax.Array:
    """Execute ``cfg.num_layers`` transformer blocks inside ONE ``jax.lax.scan``."""
    cb = callbacks or WanBlockPhaseCallbacks()

    (
        scale_shift_table,
        attn1_to_qkv_w,
        attn1_to_qkv_b,
        attn1_norm_q_w,
        attn1_norm_k_w,
        attn1_to_out_w,
        attn1_to_out_b,
        norm2_w,
        norm2_b,
        attn2_to_q_w,
        attn2_to_q_b,
        attn2_norm_q_w,
        attn2_to_out_w,
        attn2_to_out_b,
        ffn_net0_w,
        ffn_net0_b,
        ffn_net2_w,
        ffn_net2_b,
    ) = stacked_weights

    scan_inputs = (
        jnp.arange(cfg.num_layers, dtype=jnp.int32),
        WanBlockLayerSlice(
            scale_shift_table=scale_shift_table,
            attn1_to_qkv_w=attn1_to_qkv_w,
            attn1_to_qkv_b=attn1_to_qkv_b,
            attn1_norm_q_w=attn1_norm_q_w,
            attn1_norm_k_w=attn1_norm_k_w,
            attn1_to_out_w=attn1_to_out_w,
            attn1_to_out_b=attn1_to_out_b,
            norm2_w=norm2_w,
            norm2_b=norm2_b,
            attn2_to_q_w=attn2_to_q_w,
            attn2_to_q_b=attn2_to_q_b,
            attn2_norm_q_w=attn2_norm_q_w,
            attn2_to_out_w=attn2_to_out_w,
            attn2_to_out_b=attn2_to_out_b,
            ffn_net0_w=ffn_net0_w,
            ffn_net0_b=ffn_net0_b,
            ffn_net2_w=ffn_net2_w,
            ffn_net2_b=ffn_net2_b,
            cross_k_hm=cross_k_hm,
            cross_v_hm=cross_v_hm,
        ),
    )
    return _run_wan_block_scan_jitted(
        hidden_states,
        temb,
        cos,
        sin,
        valid_local_len,
        scan_inputs,
        cfg=cfg,
        callbacks=cb,
    )


def precompute_stacked_cross_kv(
    weights: WanStackedBlockWeights,
    embedded_text: torch.Tensor,
    *,
    kn_weights: bool | None = None,
    accum_f32: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(L, B, H, S_kv, D)`` cross-attention K/V once per prompt."""
    eff_kn = weights.kn_weights if kn_weights is None else kn_weights
    eff_accum_f32 = (
        wan_scan_dot_f32_enabled() if accum_f32 is None else accum_f32
    )
    if embedded_text.device.type == "tpu":
        op = _get_precompute_cross_kv_op(
            weights.num_layers,
            weights.num_heads,
            weights.head_dim,
            weights.attn2_eps,
            eff_kn,
            eff_accum_f32,
        )
        k_hm, v_hm = op(
            embedded_text,
            weights.attn2_to_k_w,
            weights.attn2_to_k_b,
            weights.attn2_to_v_w,
            weights.attn2_to_v_b,
            weights.attn2_norm_k_w,
        )
        synchronize_tensors([k_hm, v_hm], wait=True)
        return k_hm, v_hm

    bsz, s_kv, _ = embedded_text.shape
    ks = []
    vs = []
    for layer_idx in range(weights.num_layers):
        wk = weights.attn2_to_k_w[layer_idx]
        wv = weights.attn2_to_v_w[layer_idx]
        if eff_kn:
            wk = wk.t()
            wv = wv.t()
        k = torch.nn.functional.linear(
            embedded_text, wk, weights.attn2_to_k_b[layer_idx]
        )
        v = torch.nn.functional.linear(
            embedded_text, wv, weights.attn2_to_v_b[layer_idx]
        )
        kf = k.float()
        inv_rms = torch.rsqrt((kf * kf).mean(dim=-1, keepdim=True) + weights.attn2_eps)
        k = (kf * inv_rms * weights.attn2_norm_k_w[layer_idx].float()).to(k.dtype)
        ks.append(
            k.reshape(bsz, s_kv, weights.num_heads, weights.head_dim)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        vs.append(
            v.reshape(bsz, s_kv, weights.num_heads, weights.head_dim)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
    return torch.stack(ks, dim=0), torch.stack(vs, dim=0)


@functools.cache
def _get_precompute_cross_kv_op(
    num_layers: int,
    num_heads: int,
    head_dim: int,
    eps: float,
    kn_weights: bool,
    accum_f32: bool,
) -> Any:
    """Build ``pallas.jax_op`` that projects & RMS-norms text KV across ``L`` layers."""
    from torch.tpu import pallas

    eps_tag = str(eps).replace(".", "_").replace("-", "m")
    op_name = (
        f"pallas::wan_precompute_cross_kv_{num_layers}_{num_heads}"
        f"_{head_dim}_{eps_tag}_{'kn' if kn_weights else 'nk'}"
        f"_{'f32' if accum_f32 else 'bf16'}"
    )

    def wan_precompute_cross_kv(
        embedded_text: jax.Array,
        to_k_w: jax.Array,
        to_k_b: jax.Array,
        to_v_w: jax.Array,
        to_v_b: jax.Array,
        norm_k_w: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        bsz, s_kv, _ = embedded_text.shape

        def _layer(_carry: None, layer_args: tuple[jax.Array, ...]) -> tuple[None, tuple[jax.Array, jax.Array]]:
            wk, bk, wv, bv, wnorm = layer_args
            k = _linear_3d_jax(embedded_text, wk, bk, kn_weights=kn_weights, accum_f32=accum_f32)
            v = _linear_3d_jax(embedded_text, wv, bv, kn_weights=kn_weights, accum_f32=accum_f32)
            kf = k.astype(jnp.float32)
            inv_rms = lax.rsqrt(
                jnp.mean(kf * kf, axis=-1, keepdims=True) + jnp.float32(eps)
            )
            k_norm = (kf * inv_rms * wnorm.astype(jnp.float32)).astype(k.dtype)
            k_hm = k_norm.reshape(bsz, s_kv, num_heads, head_dim).transpose(0, 2, 1, 3)
            v_hm = v.reshape(bsz, s_kv, num_heads, head_dim).transpose(0, 2, 1, 3)
            return None, (k_hm, v_hm)

        _, (k_stack, v_stack) = lax.scan(
            _layer, None, (to_k_w, to_k_b, to_v_w, to_v_b, norm_k_w)
        )
        return k_stack, v_stack

    op = pallas.jax_op(op_name, wan_precompute_cross_kv)
    op.register_fake(
        lambda embedded_text, to_k_w, to_k_b, to_v_w, to_v_b, norm_k_w: (
            embedded_text.new_empty(
                (num_layers, embedded_text.shape[0], num_heads, embedded_text.shape[1], head_dim)
            ),
            embedded_text.new_empty(
                (num_layers, embedded_text.shape[0], num_heads, embedded_text.shape[1], head_dim)
            ),
        )
    )
    return op


def _stack_param_family(
    blocks: Sequence[Any],
    getter: Callable[[Any], torch.Tensor | None],
    clearer: Callable[[Any], None] | None,
    *,
    transpose_2d: bool = False,
    squeeze_dim0: bool = False,
    release_source: bool = False,
    sync_fn: Callable[[Sequence[torch.Tensor]], None] | None = None,
) -> torch.Tensor:
    """Stack one parameter family across ``blocks`` and optionally free sources.

    Stacking and releasing one weight family at a time caps peak transient extra
    HBM overhead at a single projection family (at most ``~6.3 GiB`` on Wan 14B)
    instead of duplicating the entire 28.1 GiB expert in memory.
    """
    slices: list[torch.Tensor] = []
    for blk in blocks:
        t = getter(blk)
        if t is None:
            raise ValueError("Missing parameter while stacking WanTransformerBlock.")
        t = t.detach()
        if squeeze_dim0:
            t = t.squeeze(0)
        if transpose_2d:
            t = t.transpose(0, 1).contiguous()
        slices.append(t)
    stacked = torch.stack(slices, dim=0).contiguous()
    del slices
    if release_source and clearer is not None:
        for blk in blocks:
            clearer(blk)
        gc.collect()
    if sync_fn is not None:
        sync_fn([stacked])
    return stacked


def _clear_param(mod: nn.Module, name: str) -> None:
    if hasattr(mod, "_parameters") and name in mod._parameters:
        mod._parameters[name] = None


def _can_stack_blocks(model: Any) -> bool:
    blocks = getattr(model, "blocks", None)
    if not blocks or len(blocks) == 0:
        return False
    start = getattr(model, "start_layer", 0)
    end = getattr(model, "end_layer", len(blocks))
    target = blocks[start:end]
    if not target:
        return False
    b0 = target[0]
    has_norm2_0 = not isinstance(getattr(b0, "norm2", None), nn.Identity)
    for blk in target:
        a1 = getattr(blk, "attn1", None)
        a2 = getattr(blk, "attn2", None)
        ffn = getattr(blk, "ffn", None)
        if a1 is None or a2 is None or ffn is None:
            return False
        if getattr(a1, "to_gate_compress", None) is not None:
            return False
        if getattr(a2, "add_k_proj", None) is not None:
            return False
        if getattr(a1, "num_heads", 0) != getattr(a1, "num_kv_heads", -1):
            return False
        if getattr(a1, "head_dim", 0) % 128 != 0:
            return False
        has_norm2 = not isinstance(getattr(blk, "norm2", None), nn.Identity)
        if has_norm2 != has_norm2_0:
            return False
        if getattr(a1.to_qkv, "tp_size", 1) != 1 or getattr(ffn.net_2, "tp_size", 1) != 1:
            return False
    return True


def stack_wan_blocks(
    model: Any,
    *,
    kn_weights: bool = False,
    release_source: bool = False,
) -> WanStackedBlockWeights:
    """Stack ``model.blocks[start:end]`` parameters incrementally into ``[L, ...]``."""
    blocks = list(model.blocks[getattr(model, "start_layer", 0) : getattr(model, "end_layer", len(model.blocks))])
    if not _can_stack_blocks(model):
        raise ValueError("Model blocks are not eligible for Wan block stacking.")

    b0 = blocks[0]
    dev = b0.scale_shift_table.device
    is_tpu = dev.type == "tpu"
    sync_fn = (
        (lambda ts: synchronize_tensors(list(ts), wait=True)) if is_tpu else None
    )
    has_norm2 = not isinstance(getattr(b0, "norm2", None), nn.Identity)

    scale_shift_table = _stack_param_family(
        blocks,
        lambda b: b.scale_shift_table,
        lambda b: _clear_param(b, "scale_shift_table"),
        squeeze_dim0=True,
        release_source=release_source,
        sync_fn=sync_fn,
    )
    attn1_to_qkv_w = _stack_param_family(
        blocks,
        lambda b: b.attn1.to_qkv.weight,
        lambda b: _clear_param(b.attn1.to_qkv, "weight"),
        transpose_2d=kn_weights,
        release_source=release_source,
        sync_fn=sync_fn,
    )
    attn1_to_qkv_b = _stack_param_family(
        blocks,
        lambda b: b.attn1.to_qkv.bias,
        lambda b: _clear_param(b.attn1.to_qkv, "bias"),
        release_source=release_source,
        sync_fn=sync_fn,
    )
    attn1_norm_q_w = _stack_param_family(
        blocks,
        lambda b: b.attn1.norm_q.weight,
        lambda b: _clear_param(b.attn1.norm_q, "weight"),
        release_source=release_source,
        sync_fn=sync_fn,
    )
    attn1_norm_k_w = _stack_param_family(
        blocks,
        lambda b: b.attn1.norm_k.weight,
        lambda b: _clear_param(b.attn1.norm_k, "weight"),
        release_source=release_source,
        sync_fn=sync_fn,
    )
    attn1_to_out_w = _stack_param_family(
        blocks,
        lambda b: b.attn1.to_out.weight,
        lambda b: _clear_param(b.attn1.to_out, "weight"),
        transpose_2d=kn_weights,
        release_source=release_source,
        sync_fn=sync_fn,
    )
    attn1_to_out_b = _stack_param_family(
        blocks,
        lambda b: b.attn1.to_out.bias,
        lambda b: _clear_param(b.attn1.to_out, "bias"),
        release_source=release_source,
        sync_fn=sync_fn,
    )

    if has_norm2:
        norm2_w = _stack_param_family(
            blocks,
            lambda b: b.norm2.weight,
            lambda b: _clear_param(b.norm2, "weight"),
            release_source=release_source,
            sync_fn=sync_fn,
        )
        norm2_b = _stack_param_family(
            blocks,
            lambda b: b.norm2.bias,
            lambda b: _clear_param(b.norm2, "bias"),
            release_source=release_source,
            sync_fn=sync_fn,
        )
    else:
        dim = int(b0.attn1.dim)
        norm2_w = torch.ones((len(blocks), dim), dtype=b0.scale_shift_table.dtype, device=dev)
        norm2_b = torch.zeros((len(blocks), dim), dtype=b0.scale_shift_table.dtype, device=dev)

    attn2_to_q_w = _stack_param_family(
        blocks,
        lambda b: b.attn2.to_q.weight,
        lambda b: _clear_param(b.attn2.to_q, "weight"),
        transpose_2d=kn_weights,
        release_source=release_source,
        sync_fn=sync_fn,
    )
    attn2_to_q_b = _stack_param_family(
        blocks,
        lambda b: b.attn2.to_q.bias,
        lambda b: _clear_param(b.attn2.to_q, "bias"),
        release_source=release_source,
        sync_fn=sync_fn,
    )
    attn2_norm_q_w = _stack_param_family(
        blocks,
        lambda b: b.attn2.norm_q.weight,
        lambda b: _clear_param(b.attn2.norm_q, "weight"),
        release_source=release_source,
        sync_fn=sync_fn,
    )
    attn2_to_out_w = _stack_param_family(
        blocks,
        lambda b: b.attn2.to_out.weight,
        lambda b: _clear_param(b.attn2.to_out, "weight"),
        transpose_2d=kn_weights,
        release_source=release_source,
        sync_fn=sync_fn,
    )
    attn2_to_out_b = _stack_param_family(
        blocks,
        lambda b: b.attn2.to_out.bias,
        lambda b: _clear_param(b.attn2.to_out, "bias"),
        release_source=release_source,
        sync_fn=sync_fn,
    )
    ffn_net0_w = _stack_param_family(
        blocks,
        lambda b: b.ffn.net_0.proj.weight,
        lambda b: _clear_param(b.ffn.net_0.proj, "weight"),
        transpose_2d=kn_weights,
        release_source=release_source,
        sync_fn=sync_fn,
    )
    ffn_net0_b = _stack_param_family(
        blocks,
        lambda b: b.ffn.net_0.proj.bias,
        lambda b: _clear_param(b.ffn.net_0.proj, "bias"),
        release_source=release_source,
        sync_fn=sync_fn,
    )
    ffn_net2_w = _stack_param_family(
        blocks,
        lambda b: b.ffn.net_2.weight,
        lambda b: _clear_param(b.ffn.net_2, "weight"),
        transpose_2d=kn_weights,
        release_source=release_source,
        sync_fn=sync_fn,
    )
    ffn_net2_b = _stack_param_family(
        blocks,
        lambda b: b.ffn.net_2.bias,
        lambda b: _clear_param(b.ffn.net_2, "bias"),
        release_source=release_source,
        sync_fn=sync_fn,
    )
    attn2_to_k_w = _stack_param_family(
        blocks,
        lambda b: b.attn2.to_k.weight,
        lambda b: _clear_param(b.attn2.to_k, "weight"),
        transpose_2d=kn_weights,
        release_source=release_source,
        sync_fn=sync_fn,
    )
    attn2_to_k_b = _stack_param_family(
        blocks,
        lambda b: b.attn2.to_k.bias,
        lambda b: _clear_param(b.attn2.to_k, "bias"),
        release_source=release_source,
        sync_fn=sync_fn,
    )
    attn2_to_v_w = _stack_param_family(
        blocks,
        lambda b: b.attn2.to_v.weight,
        lambda b: _clear_param(b.attn2.to_v, "weight"),
        transpose_2d=kn_weights,
        release_source=release_source,
        sync_fn=sync_fn,
    )
    attn2_to_v_b = _stack_param_family(
        blocks,
        lambda b: b.attn2.to_v.bias,
        lambda b: _clear_param(b.attn2.to_v, "bias"),
        release_source=release_source,
        sync_fn=sync_fn,
    )
    attn2_norm_k_w = _stack_param_family(
        blocks,
        lambda b: b.attn2.norm_k.weight,
        lambda b: _clear_param(b.attn2.norm_k, "weight"),
        release_source=release_source,
        sync_fn=sync_fn,
    )

    head_dim = int(b0.attn1.head_dim)
    attn1_scale = getattr(getattr(b0.attn1.attn, "attention", None), "softmax_scale", None)
    if attn1_scale is None:
        attn1_scale = getattr(b0.attn1.attn, "softmax_scale", 1.0 / math.sqrt(head_dim))
    attn2_scale = getattr(b0.attn2.attn, "softmax_scale", 1.0 / math.sqrt(head_dim))

    return WanStackedBlockWeights(
        num_layers=len(blocks),
        dim=int(b0.attn1.dim),
        ffn_dim=int(ffn_net0_b.shape[-1]),
        num_heads=int(b0.attn1.num_heads),
        head_dim=head_dim,
        norm1_eps=float(getattr(b0.norm1, "eps", 1e-6)),
        norm2_eps=float(getattr(b0.norm2, "eps", 1e-6)) if has_norm2 else 1e-6,
        norm3_eps=float(getattr(b0.norm3, "eps", 1e-6)),
        attn1_eps=float(b0.attn1.norm_q.variance_epsilon),
        attn2_eps=float(b0.attn2.norm_q.variance_epsilon),
        attn1_softmax_scale=float(attn1_scale),
        attn2_softmax_scale=float(attn2_scale),
        has_norm2=has_norm2,
        kn_weights=kn_weights,
        scale_shift_table=scale_shift_table,
        attn1_to_qkv_w=attn1_to_qkv_w,
        attn1_to_qkv_b=attn1_to_qkv_b,
        attn1_norm_q_w=attn1_norm_q_w,
        attn1_norm_k_w=attn1_norm_k_w,
        attn1_to_out_w=attn1_to_out_w,
        attn1_to_out_b=attn1_to_out_b,
        norm2_w=norm2_w,
        norm2_b=norm2_b,
        attn2_to_q_w=attn2_to_q_w,
        attn2_to_q_b=attn2_to_q_b,
        attn2_norm_q_w=attn2_norm_q_w,
        attn2_to_out_w=attn2_to_out_w,
        attn2_to_out_b=attn2_to_out_b,
        ffn_net0_w=ffn_net0_w,
        ffn_net0_b=ffn_net0_b,
        ffn_net2_w=ffn_net2_w,
        ffn_net2_b=ffn_net2_b,
        attn2_to_k_w=attn2_to_k_w,
        attn2_to_k_b=attn2_to_k_b,
        attn2_to_v_w=attn2_to_v_w,
        attn2_to_v_b=attn2_to_v_b,
        attn2_norm_k_w=attn2_norm_k_w,
    )


def make_wan_persistent_phase_runner(
    cfg: WanBlockConfig,
    callbacks: WanBlockPhaseCallbacks | None = None,
) -> Any:
    """Build (or reuse from cache) the ``pallas.jax_op`` executing ``L`` Wan blocks.

    This is the primary integration entrypoint for both Phase E1 (default Pallas
    phases) and Phase E2 (Tracks A–D custom phase callbacks).
    """
    return _build_wan_scan_op_cached(cfg.key_tuple(), callbacks)


@functools.cache
def _build_wan_scan_op_cached(
    cfg_key: tuple[Any, ...],
    callbacks: WanBlockPhaseCallbacks | None,
) -> Any:
    from torch.tpu import pallas

    cfg = WanBlockConfig(*cfg_key)
    distributed = cfg.ring_size > 1 or cfg.uly_size > 1 or cfg.outer_size > 1
    op_tag = (
        f"pallas::wan_scan_blocks_{cfg.num_layers}_{cfg.dim}_{cfg.ffn_dim}"
        f"_{cfg.num_heads}_{cfg.head_dim}_{cfg.outer_size}_{cfg.ring_size}_{cfg.uly_size}"
        f"_{'kn' if cfg.kn_weights else 'nk'}_{cfg.kv_seq_len or 0}"
        f"_u{cfg.unroll}"
    )

    if not distributed:

        def wan_scan_single(
            hidden_states: jax.Array,
            temb: jax.Array,
            cos: jax.Array,
            sin: jax.Array,
            valid_local_len: jax.Array,
            cross_k_hm: jax.Array,
            cross_v_hm: jax.Array,
            scale_shift_table: jax.Array,
            attn1_to_qkv_w: jax.Array,
            attn1_to_qkv_b: jax.Array,
            attn1_norm_q_w: jax.Array,
            attn1_norm_k_w: jax.Array,
            attn1_to_out_w: jax.Array,
            attn1_to_out_b: jax.Array,
            norm2_w: jax.Array,
            norm2_b: jax.Array,
            attn2_to_q_w: jax.Array,
            attn2_to_q_b: jax.Array,
            attn2_norm_q_w: jax.Array,
            attn2_to_out_w: jax.Array,
            attn2_to_out_b: jax.Array,
            ffn_net0_w: jax.Array,
            ffn_net0_b: jax.Array,
            ffn_net2_w: jax.Array,
            ffn_net2_b: jax.Array,
        ) -> jax.Array:
            weights_tuple = (
                scale_shift_table,
                attn1_to_qkv_w,
                attn1_to_qkv_b,
                attn1_norm_q_w,
                attn1_norm_k_w,
                attn1_to_out_w,
                attn1_to_out_b,
                norm2_w,
                norm2_b,
                attn2_to_q_w,
                attn2_to_q_b,
                attn2_norm_q_w,
                attn2_to_out_w,
                attn2_to_out_b,
                ffn_net0_w,
                ffn_net0_b,
                ffn_net2_w,
                ffn_net2_b,
            )
            return run_wan_block_scan_jax(
                hidden_states,
                temb,
                cos,
                sin,
                valid_local_len,
                cross_k_hm,
                cross_v_hm,
                stacked_weights=weights_tuple,
                cfg=cfg,
                callbacks=callbacks,
            )

        op = pallas.jax_op(op_tag, wan_scan_single)
        op.register_fake(
            lambda hidden_states, *_rest: hidden_states.new_empty(hidden_states.shape)
        )
        return op

    mesh = pallas.get_pallas_mesh(
        axis_names=("batch", "ring", "uly"),
        mesh_shape=(cfg.outer_size, cfg.ring_size, cfg.uly_size),
    )
    spec_3d = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_1d = PartitionSpec("batch", "ring", "uly", None)
    spec_temb_3d = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_cross = PartitionSpec("batch", "ring", "uly", None, None, None, None, None)
    spec_rep: Any = None
    spec_rep_sm = PartitionSpec()

    # Use uniform rank-local partition specs on distributed activations;
    # replicate weights across all 8 TPU chips via empty PartitionSpec().
    in_specs_pallas = (
        spec_3d,
        spec_temb_3d,
        spec_3d,
        spec_3d,
        spec_1d,
        spec_cross,
        spec_cross,
        *([spec_rep] * 18),
    )
    in_specs_sm = (
        spec_3d,
        spec_temb_3d,
        spec_3d,
        spec_3d,
        spec_1d,
        spec_cross,
        spec_cross,
        *([spec_rep_sm] * 18),
    )

    def _dist_body(
        hidden_states: jax.Array,
        temb: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        valid_local_len: jax.Array,
        cross_k_hm: jax.Array,
        cross_v_hm: jax.Array,
        *weights_tuple: jax.Array,
    ) -> jax.Array:
        out_local = run_wan_block_scan_jax(
            hidden_states[0, 0, 0],
            temb[0, 0, 0],
            cos[0, 0, 0],
            sin[0, 0, 0],
            valid_local_len[0, 0, 0],
            cross_k_hm[0, 0, 0],
            cross_v_hm[0, 0, 0],
            stacked_weights=weights_tuple,
            cfg=cfg,
            callbacks=callbacks,
        )
        return out_local[None, None, None]

    def wan_scan_distributed(
        hidden_states: jax.Array,
        temb: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        valid_local_len: jax.Array,
        cross_k_hm: jax.Array,
        cross_v_hm: jax.Array,
        scale_shift_table: jax.Array,
        attn1_to_qkv_w: jax.Array,
        attn1_to_qkv_b: jax.Array,
        attn1_norm_q_w: jax.Array,
        attn1_norm_k_w: jax.Array,
        attn1_to_out_w: jax.Array,
        attn1_to_out_b: jax.Array,
        norm2_w: jax.Array,
        norm2_b: jax.Array,
        attn2_to_q_w: jax.Array,
        attn2_to_q_b: jax.Array,
        attn2_norm_q_w: jax.Array,
        attn2_to_out_w: jax.Array,
        attn2_to_out_b: jax.Array,
        ffn_net0_w: jax.Array,
        ffn_net0_b: jax.Array,
        ffn_net2_w: jax.Array,
        ffn_net2_b: jax.Array,
    ) -> jax.Array:
        return jax.shard_map(
            _dist_body,
            mesh=mesh,
            in_specs=in_specs_sm,
            out_specs=spec_3d,
            check_vma=False,
        )(
            hidden_states,
            temb,
            cos,
            sin,
            valid_local_len,
            cross_k_hm,
            cross_v_hm,
            scale_shift_table,
            attn1_to_qkv_w,
            attn1_to_qkv_b,
            attn1_norm_q_w,
            attn1_norm_k_w,
            attn1_to_out_w,
            attn1_to_out_b,
            norm2_w,
            norm2_b,
            attn2_to_q_w,
            attn2_to_q_b,
            attn2_norm_q_w,
            attn2_to_out_w,
            attn2_to_out_b,
            ffn_net0_w,
            ffn_net0_b,
            ffn_net2_w,
            ffn_net2_b,
        )

    op = pallas.jax_op(
        op_tag,
        wan_scan_distributed,
        mesh=mesh,
        input_partition_specs=in_specs_pallas,
        output_partition_specs=(spec_3d,),
    )
    op.register_fake(lambda hidden_states, *_rest: hidden_states.new_empty(hidden_states.shape))
    return op


def _pallas_persistent_weight_stream_kernel(
    x_ref: jax.Ref,
    w_ref: jax.Ref,
    b_ref: jax.Ref,
    out_ref: jax.Ref,
    *,
    num_layers: int,
    block_m: int,
    dim_k: int,
    block_n: int,
) -> None:
    """Phase E2 persistent Pallas template chaining ``run_scoped`` + ``emit_pipeline``.

    Streams stacked weights ``[L, K, N]`` (double-buffered via ``Buffered(2)``)
    across ``num_layers`` iterations inside VMEM without re-emitting per-layer
    HBM stalls, keeping every MXU operand tile ``M >= 256`` and ``N % 128 == 0``.
    """
    layer_idx = pl.program_id(0)
    m_idx = pl.program_id(1)
    del layer_idx, m_idx

    def _compute_phase(acc_vmem: jax.Ref) -> None:
        acc_vmem[...] = jnp.zeros((block_m, block_n), dtype=jnp.float32)

        def _k_body(k_ref: jax.Ref, wk_ref: jax.Ref) -> None:
            x_tile = k_ref[...]
            w_tile = wk_ref[...]
            acc_vmem[...] += lax.dot_general(
                x_tile,
                w_tile,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

        k_block = min(512, dim_k)
        k_steps = dim_k // k_block
        pipeline = pltpu.emit_pipeline(
            _k_body,
            grid=(k_steps,),
            in_specs=[
                pl.BlockSpec((block_m, k_block), lambda k: (0, k)),
                pl.BlockSpec((k_block, block_n), lambda k: (k, 0)),
            ],
        )
        pipeline(x_ref, w_ref)
        out_ref[...] = (acc_vmem[...] + b_ref[0:1, :].astype(jnp.float32)).astype(
            out_ref.dtype
        )

    pl.run_scoped(
        _compute_phase,
        pltpu.VMEM((block_m, block_n), jnp.float32),
    )


def run_persistent_linear_layers_jax(
    x: jax.Array,
    w_stack: jax.Array,
    b_stack: jax.Array,
    *,
    block_m: int = 512,
    block_n: int = 512,
    vmem_limit_bytes: int = DEFAULT_SCAN_VMEM_LIMIT_BYTES,
    interpret: bool = False,
) -> jax.Array:
    """Phase E2 persistent multi-layer Pallas linear streaming verification kernel."""
    num_layers, dim_k, dim_n = w_stack.shape
    seq_m = int(x.shape[0])
    eff_m = min(block_m, seq_m)
    eff_n = min(block_n, dim_n)
    b_bcast = jnp.broadcast_to(b_stack[:, None, :], (num_layers, 8, dim_n))
    return pl.pallas_call(
        functools.partial(
            _pallas_persistent_weight_stream_kernel,
            num_layers=num_layers,
            block_m=eff_m,
            dim_k=dim_k,
            block_n=eff_n,
        ),
        grid=(num_layers, pl.cdiv(seq_m, eff_m), pl.cdiv(dim_n, eff_n)),
        in_specs=[
            pl.BlockSpec((eff_m, dim_k), lambda _l, m, _n: (m, 0)),
            pl.BlockSpec(
                (None, dim_k, eff_n),
                lambda l, _m, n: (l, 0, n),
                pipeline_mode=pl.Buffered(2),
            ),
            pl.BlockSpec((None, 8, eff_n), lambda l, _m, n: (l, 0, n)),
        ],
        out_specs=pl.BlockSpec((None, eff_m, eff_n), lambda l, m, n: (l, m, n)),
        out_shape=jax.ShapeDtypeStruct((num_layers, seq_m, dim_n), x.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        interpret=interpret,
    )(x, w_stack, b_bcast)


@dataclass
class _CrossKVCacheEntry:
    raw_ref: weakref.ReferenceType[torch.Tensor]
    version: int
    meta: tuple[Any, ...]
    k_hm: torch.Tensor
    v_hm: torch.Tensor


def _get_or_compute_cross_kv(
    model: Any,
    weights: WanStackedBlockWeights,
    cache_key_tensor: torch.Tensor,
    embedded_text: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cache: OrderedDict[int, _CrossKVCacheEntry] | None = getattr(
        model, _CROSS_KV_CACHE_ATTR, None
    )
    if cache is None:
        cache = OrderedDict()
        setattr(model, _CROSS_KV_CACHE_ATTR, cache)
    key = id(cache_key_tensor)
    version = (
        -1
        if cache_key_tensor.is_inference()
        else int(getattr(cache_key_tensor, "_version", 0))
    )
    meta = (
        cache_key_tensor.shape,
        cache_key_tensor.dtype,
        cache_key_tensor.device,
        embedded_text.shape,
    )
    entry = cache.get(key)
    if (
        entry is not None
        and entry.raw_ref() is cache_key_tensor
        and entry.version == version
        and entry.meta == meta
    ):
        cache.move_to_end(key)
        return entry.k_hm, entry.v_hm

    k_hm, v_hm = precompute_stacked_cross_kv(weights, embedded_text)
    entry = _CrossKVCacheEntry(
        raw_ref=weakref.ref(cache_key_tensor),
        version=version,
        meta=meta,
        k_hm=k_hm,
        v_hm=v_hm,
    )
    cache[key] = entry
    cache.move_to_end(key)
    while len(cache) > _MAX_CROSS_KV_CACHE_ENTRIES:
        cache.popitem(last=False)
    return k_hm, v_hm


def clear_wan_scan_caches(model: Any) -> None:
    """Drop per-model stacked cross-KV caches cleanly between expert switches."""
    cache = getattr(model, _CROSS_KV_CACHE_ATTR, None)
    if isinstance(cache, OrderedDict):
        cache.clear()


def _resolve_model_block_config(
    model: Any,
    weights: WanStackedBlockWeights,
    hidden_states: torch.Tensor,
) -> WanBlockConfig:
    from vllm_omni_torchtpu import ring_ulysses_bhsd as ring_mod

    template_blk = model.blocks[getattr(model, "start_layer", 0)]
    attn1 = template_blk.attn1
    layout = ring_mod.ring_ulysses_layout(attn1, hidden_states, None)
    if layout is not None:
        outer_size, ring_size, uly_size = layout
        s_local = int(hidden_states.shape[1])
        kv_seq_len = ring_mod._ring_padded_kv_seq_len(
            s_local, ring_size=ring_size, uly_size=uly_size
        )
        native_uly_split = (
            ring_mod.ring_ulysses_native_split_enabled()
            and ring_mod.ring_fixed_m_enabled()
            and uly_size > 1
            and can_use_uly_split_residual(
                s_local, kv_seq_len, uly_size, weights.head_dim
            )
        )
        fuse_final_norm = (
            native_uly_split and ring_mod.ring_ulysses_fuse_final_norm_enabled()
        )
        output_slice_a2a = (
            ring_mod.ring_output_slice_a2a_enabled()
            and uly_size > 1
            and s_local % 128 == 0
        )
    else:
        outer_size, ring_size, uly_size = 1, 1, 1
        kv_seq_len = None
        native_uly_split = False
        fuse_final_norm = False
        output_slice_a2a = False

    qkv_block_rows = _env_int("VLLM_OMNI_TPU_WAN_QKNORM_BLOCK_ROWS", DEFAULT_QKV_BLOCK_ROWS)
    return WanBlockConfig(
        num_layers=weights.num_layers,
        dim=weights.dim,
        ffn_dim=weights.ffn_dim,
        num_heads=weights.num_heads,
        head_dim=weights.head_dim,
        norm1_eps=weights.norm1_eps,
        norm2_eps=weights.norm2_eps,
        norm3_eps=weights.norm3_eps,
        attn1_eps=weights.attn1_eps,
        attn2_eps=weights.attn2_eps,
        attn1_softmax_scale=weights.attn1_softmax_scale,
        attn2_softmax_scale=weights.attn2_softmax_scale,
        has_norm2=weights.has_norm2,
        kn_weights=weights.kn_weights,
        ring_size=ring_size,
        uly_size=uly_size,
        outer_size=outer_size,
        kv_seq_len=kv_seq_len,
        output_slice_a2a=output_slice_a2a,
        native_uly_split=native_uly_split,
        fuse_final_norm=fuse_final_norm,
        qkv_block_rows=qkv_block_rows,
        vmem_limit_bytes=wan_scan_vmem_limit_bytes(),
        unroll=wan_scan_unroll(),
        interpret=False,
        dot_accum_f32=wan_scan_dot_f32_enabled(),
    )


def _run_model_blocks_with_scan(
    model: Any,
    hidden_states: torch.Tensor,
    raw_encoder_hidden_states: torch.Tensor,
    embedded_encoder_hidden_states: torch.Tensor,
    timestep_proj: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    *,
    callbacks: WanBlockPhaseCallbacks | None = None,
) -> torch.Tensor:
    """Execute ``model.blocks[start:end]`` via stacked ``jax.lax.scan``."""
    from vllm_omni_torchtpu import rope as rope_mod

    weights: WanStackedBlockWeights | None = getattr(model, _STACKED_ATTR, None)
    if weights is None:
        release = (
            _env_bool(WAN_SCAN_RELEASE_WEIGHTS_ENV, default=True)
            and hidden_states.device.type == "tpu"
        )
        weights = stack_wan_blocks(
            model,
            kn_weights=wan_scan_kn_enabled(),
            release_source=release,
        )
        setattr(model, _STACKED_ATTR, weights)

    cfg = _resolve_model_block_config(model, weights, hidden_states)
    template_blk = model.blocks[getattr(model, "start_layer", 0)]
    seq_local = int(hidden_states.shape[1])
    cos_raw, sin_raw = rotary_emb
    cos_3d = rope_mod._table_3d(cos_raw, seq_local, weights.head_dim)
    sin_3d = rope_mod._table_3d(sin_raw, seq_local, weights.head_dim)
    valid_len_t = rope_mod._get_valid_local_len_tensor(
        template_blk.attn1, seq_local, hidden_states.device
    )

    if _env_bool(WAN_SCAN_PRECOMPUTE_CROSS_KV_ENV, default=True):
        k_hm, v_hm = _get_or_compute_cross_kv(
            model, weights, raw_encoder_hidden_states, embedded_encoder_hidden_states
        )
    else:
        k_hm, v_hm = precompute_stacked_cross_kv(
            weights, embedded_encoder_hidden_states
        )

    op = make_wan_persistent_phase_runner(cfg, callbacks=callbacks)
    distributed = cfg.ring_size > 1 or cfg.uly_size > 1 or cfg.outer_size > 1
    if distributed:
        out = op(
            hidden_states.reshape(1, 1, 1, *hidden_states.shape),
            timestep_proj.reshape(1, 1, 1, *timestep_proj.shape),
            cos_3d.reshape(1, 1, 1, *cos_3d.shape),
            sin_3d.reshape(1, 1, 1, *sin_3d.shape),
            valid_len_t.reshape(1, 1, 1, *valid_len_t.shape),
            k_hm.reshape(1, 1, 1, *k_hm.shape),
            v_hm.reshape(1, 1, 1, *v_hm.shape),
            *weights.weight_tuple(),
        )
        return out.reshape(hidden_states.shape)

    return op(
        hidden_states,
        timestep_proj,
        cos_3d,
        sin_3d,
        valid_len_t,
        k_hm,
        v_hm,
        *weights.weight_tuple(),
    )


def patch_wan_scan_blocks(
    callbacks: WanBlockPhaseCallbacks | None = None,
) -> None:
    """Install the opt-in ``WanTransformer3DModel`` 40-block ``jax.lax.scan`` driver."""
    if not wan_scan_blocks_enabled():
        return

    import vllm_omni.diffusion.models.wan2_2.wan2_2_transformer as wan_mod
    from diffusers.models.modeling_outputs import Transformer2DModelOutput
    from vllm_omni.diffusion.distributed.parallel_state import (
        is_pipeline_first_stage,
        is_pipeline_last_stage,
    )
    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformer3DModel,
    )

    if getattr(WanTransformer3DModel.forward, _PATCHED, False):
        return

    orig_forward = WanTransformer3DModel.forward
    WanTransformer3DModel._tpu_orig_scan_forward = orig_forward

    @functools.wraps(orig_forward)
    def _scan_model_forward(
        self: Any,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        return_dict: bool = True,
        attention_kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if (
            type(self) is not WanTransformer3DModel
            or self.training
            or torch.compiler.is_compiling()
            or hidden_states.device.type != "tpu"
            or hidden_states.dtype != torch.bfloat16
            or encoder_hidden_states_image is not None
            or not _can_stack_blocks(self)
        ):
            return orig_forward(
                self,
                hidden_states,
                timestep,
                encoder_hidden_states,
                encoder_hidden_states_image=encoder_hidden_states_image,
                intermediate_tensors=intermediate_tensors,
                return_dict=return_dict,
                attention_kwargs=attention_kwargs,
            )

        ctx = wan_mod.get_forward_context()
        parallel_config = ctx.omni_diffusion_config.parallel_config
        if (
            parallel_config is not None
            and parallel_config.sequence_parallel_size > 1
            and parallel_config.mask_sp_padding
        ):
            return orig_forward(
                self,
                hidden_states,
                timestep,
                encoder_hidden_states,
                encoder_hidden_states_image=encoder_hidden_states_image,
                intermediate_tensors=intermediate_tensors,
                return_dict=return_dict,
                attention_kwargs=attention_kwargs,
            )

        if isinstance(timestep, torch.Tensor):
            if timestep.device.type != hidden_states.device.type:
                timestep = timestep.to(hidden_states.device)
            else:
                timestep = timestep.clone()
                synchronize_tensors(timestep, wait=False)

        batch_size, _, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.config.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w

        freqs_cos, freqs_sin = self.rope(hidden_states)
        rotary_emb = (
            freqs_cos[..., 0::2].to(hidden_states.dtype),
            freqs_sin[..., 1::2].to(hidden_states.dtype),
        )
        self._hidden_states_shape = hidden_states.shape

        if is_pipeline_first_stage():
            hidden_states = self.patch_embedding(hidden_states)
            hidden_states = hidden_states.flatten(2).transpose(1, 2)
            hidden_states = self._sp_shard_point(hidden_states)
        else:
            if intermediate_tensors is None:
                raise RuntimeError(
                    "intermediate_tensors must be provided for non-first PP stages"
                )
            hidden_states = intermediate_tensors["hidden_states"]

        if timestep.ndim == 2:
            ts_seq_len = timestep.shape[1]
            timestep = timestep.flatten()
        else:
            ts_seq_len = None

        raw_encoder = encoder_hidden_states
        temb, timestep_proj, encoder_hidden_states, _ = self.condition_embedder(
            timestep,
            encoder_hidden_states,
            None,
            timestep_seq_len=ts_seq_len,
        )
        timestep_proj = self.timestep_proj_prepare(timestep_proj, ts_seq_len)

        hidden_states = _run_model_blocks_with_scan(
            self,
            hidden_states,
            raw_encoder,
            encoder_hidden_states,
            timestep_proj,
            rotary_emb,
            callbacks=callbacks,
        )

        if not is_pipeline_last_stage():
            return wan_mod.IntermediateTensors({"hidden_states": hidden_states})

        shift, scale = self.output_scale_shift_prepare(temb)
        if shift.ndim == 2:
            shift = shift.unsqueeze(1)
            scale = scale.unsqueeze(1)

        hidden_states = self.norm_out(hidden_states, scale, shift).type_as(
            hidden_states
        )
        hidden_states = self.proj_out(hidden_states)

        hidden_states = hidden_states.reshape(
            batch_size,
            post_patch_num_frames,
            post_patch_height,
            post_patch_width,
            p_t,
            p_h,
            p_w,
            -1,
        )
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

    setattr(_scan_model_forward, _PATCHED, True)
    WanTransformer3DModel.forward = _scan_model_forward  # type: ignore[method-assign]

    if not getattr(Wan22Pipeline.predict_noise, _PATCHED, False):
        orig_predict_noise = Wan22Pipeline.predict_noise

        @functools.wraps(orig_predict_noise)
        def _scan_predict_noise(
            self: Any, current_model: Any = None, **kwargs: Any
        ) -> Any:
            t1 = getattr(self, "transformer", None)
            t2 = getattr(self, "transformer_2", None)
            if t1 is not None and current_model is t2 and t1 is not t2:
                clear_wan_scan_caches(t1)
            return orig_predict_noise(self, current_model=current_model, **kwargs)

        setattr(_scan_predict_noise, _PATCHED, True)
        Wan22Pipeline.predict_noise = _scan_predict_noise  # type: ignore[method-assign]

    if not getattr(Wan22Pipeline.diffuse, _PATCHED, False):
        orig_diffuse = Wan22Pipeline.diffuse

        @functools.wraps(orig_diffuse)
        def _scan_diffuse(self: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                return orig_diffuse(self, *args, **kwargs)
            finally:
                clear_wan_scan_caches(getattr(self, "transformer", None))
                clear_wan_scan_caches(getattr(self, "transformer_2", None))

        setattr(_scan_diffuse, _PATCHED, True)
        Wan22Pipeline.diffuse = _scan_diffuse  # type: ignore[method-assign]

    logger.info(
        "Applied TPU patch: %s (40-block jax.lax.scan driver, unroll=%d, kn=%s).",
        WAN_SCAN_BLOCKS_ENV,
        wan_scan_unroll(),
        wan_scan_kn_enabled(),
    )
