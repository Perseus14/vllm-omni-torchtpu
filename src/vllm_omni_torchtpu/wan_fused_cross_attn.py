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
"""Opt-in fused Wan cross-attention with inline Q RMSNorm for TPU.

Enabled via ``VLLM_OMNI_TPU_WAN_FUSED_CROSS_ATTN=1`` (off by default). When
eligible (unmasked non-causal text cross-attention with ``D == 128``,
``S_kv <= 512`` divisible by 8, ``S_q`` divisible by 128, local Q/KV without TP
or I2V image tokens), routes ``WanCrossAttention`` through:

1. Input barrier on ``hidden_states`` (fences upstream ``norm2`` out of
   ``to_q``), then unwrapped ``to_q`` (no post-barrier) followed by FP32
   ``inv_rms`` computation so XLA fuses ``sum(q_raw^2)`` into ``to_q``'s
   matmul epilogue.
2. Single-tile Pallas ``fused_cross_attn_q_norm`` normalizing Q in VMEM with
   pre-scaled ``norm_q.weight * softmax_scale * LOG2_E`` and computing exact
   ``S_kv``-wide softmax + value contraction.
3. ``to_out`` + ``dropout``.

Composes with both ``VLLM_OMNI_TPU_WAN_CACHE_CROSS_ATTN_KV=1`` (consuming
pre-cached head-major ``(B, H, S_kv, D)`` K/V tensors) and uncached calls.
"""

from __future__ import annotations

import functools
import math
from functools import cache as run_once
from typing import Any

import jax
import torch
from torch_tpu._internal import pallas
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu.attention import (
    TpuFlashAttentionImpl,
    uses_tpu_flash_diffusion_backend,
)
from vllm_omni_torchtpu.kernels.diffusion_attention.cross_attention import (
    fused_cross_attn_q_norm,
    supports_fused_cross_attn_shapes,
)

logger = init_logger(__name__)

WAN_FUSED_CROSS_ATTN_ENV = "VLLM_OMNI_TPU_WAN_FUSED_CROSS_ATTN"
LOG2_E = 1.4426950408889634
_PATCHED = "_tpu_wan_fused_cross_attn_patched"


def is_wan_fused_cross_attn_enabled() -> bool:
    """Return whether ``VLLM_OMNI_TPU_WAN_FUSED_CROSS_ATTN`` is enabled."""
    return bool(env_bool(WAN_FUSED_CROSS_ATTN_ENV, False)())


@run_once
def _optimization_barrier_op() -> Any:
    from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
        optimization_barrier_op,
    )

    return optimization_barrier_op()


@run_once
def _cross_attn_op(kv_head_major: bool = False):
    """Build the torch custom op wrapping the fused cross-attention kernel."""
    op_name = (
        "pallas::wan_fused_cross_attn_kv_hm"
        if kv_head_major
        else "pallas::wan_fused_cross_attn"
    )

    def _wan_fused_cross_attn(
        q_raw: jax.Array,
        k: jax.Array,
        v: jax.Array,
        gamma_scale: jax.Array,
        inv_rms: jax.Array,
    ) -> jax.Array:
        return fused_cross_attn_q_norm(
            q_raw,
            k,
            v,
            gamma_scale,
            inv_rms,
            kv_head_major=kv_head_major,
        )

    op = pallas.jax_op(op_name, _wan_fused_cross_attn)
    op.register_fake(
        lambda q_raw, k, v, gamma_scale, inv_rms: q_raw.new_empty(q_raw.shape)
    )
    return op


def _has_plain_attn_metadata(attn_layer: Any, attn_metadata: Any) -> bool:
    with_kv = getattr(attn_layer, "_with_kv_cache_dtype", None)
    eff_meta = with_kv(attn_metadata) if callable(with_kv) else attn_metadata
    if attn_metadata is not None:
        for attr in (
            "attn_mask",
            "joint_attn_mask",
            "joint_query",
            "joint_key",
            "joint_value",
            "full_attn_spans",
            "query_ranges",
            "video_layout",
            "packed_padding",
        ):
            if getattr(attn_metadata, attr, None) is not None:
                return False
        extra = getattr(attn_metadata, "extra", None) or {}
        if (
            extra.get("gate_compress") is not None
            or extra.get("minimax_h3_reference_kv_post_parallel") is not None
        ):
            return False
    eff_extra = getattr(eff_meta, "extra", None) or {}
    return eff_extra.get("kv_cache_dtype") in (None, "float")


def _is_cross_attn_compatible(
    cross_attn: Any,
    hidden_states: torch.Tensor,
    attn_metadata: Any,
) -> bool:
    if not is_wan_fused_cross_attn_enabled():
        return False
    if (
        hidden_states.device.type != "tpu"
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.ndim != 3
    ):
        return False
    if getattr(cross_attn, "add_k_proj", None) is not None:
        return False
    if getattr(getattr(cross_attn, "to_q", None), "return_bias", False):
        return False
    if getattr(getattr(cross_attn, "to_out", None), "return_bias", False):
        return False

    norm_q = getattr(cross_attn, "norm_q", None)
    if (
        norm_q is None
        or norm_q.__class__.__name__ == "DistributedRMSNorm"
        or not isinstance(getattr(norm_q, "weight", None), torch.Tensor)
        or not hasattr(norm_q, "variance_epsilon")
    ):
        return False

    num_heads = getattr(cross_attn, "num_heads", 0)
    head_dim = getattr(cross_attn, "head_dim", 0)
    if (
        not isinstance(num_heads, int)
        or not isinstance(head_dim, int)
        or num_heads <= 0
        or head_dim <= 0
    ):
        return False
    if norm_q.weight.shape != (num_heads * head_dim,):
        return False

    dropout = getattr(cross_attn, "dropout", None)
    if getattr(dropout, "p", 0.0) != 0.0:
        return False

    attn_layer = getattr(cross_attn, "attn", None)
    if attn_layer is None:
        return False
    if (
        getattr(attn_layer, "causal", False)
        or getattr(attn_layer, "use_ring", False)
        or getattr(attn_layer, "_has_custom_attention", False)
        or getattr(attn_layer, "_cross_head_limitation", None) is not None
        or getattr(attn_layer, "_cross_mask_limitation", None) is not None
    ):
        return False

    attn_impl = getattr(attn_layer, "attention", None)
    if attn_impl is not None and not isinstance(attn_impl, TpuFlashAttentionImpl):
        return False
    if not uses_tpu_flash_diffusion_backend(getattr(attn_layer, "backend_pref", None)):
        return False

    is_paged = getattr(attn_layer, "is_paged_kv_active", None)
    if callable(is_paged) and is_paged():
        return False
    uses_hsdp = getattr(attn_layer, "_uses_hsdp_compile_boundary", None)
    if torch.compiler.is_compiling() and callable(uses_hsdp) and uses_hsdp():
        return False
    if getattr(attn_layer, "_kv_cache_dtype", None) not in (None, "float"):
        return False
    return _has_plain_attn_metadata(attn_layer, attn_metadata)


def can_use_fused_cross_attn_with_kv(
    cross_attn: Any,
    hidden_states: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_metadata: Any = None,
    *,
    kv_head_major: bool = False,
) -> bool:
    """Return whether ``cross_attn`` can execute via fused Q-norm + Pallas attn."""
    if not _is_cross_attn_compatible(cross_attn, hidden_states, attn_metadata):
        return False
    if (
        key.device.type != "tpu"
        or value.device.type != "tpu"
        or key.dtype != torch.bfloat16
        or value.dtype != torch.bfloat16
        or key.ndim != 4
        or value.shape != key.shape
    ):
        return False

    batch, q_len, _ = hidden_states.shape
    if kv_head_major:
        batch_kv, num_kv_heads, kv_len, head_dim = key.shape
    else:
        batch_kv, kv_len, num_kv_heads, head_dim = key.shape
    if batch_kv not in (1, batch) or head_dim != cross_attn.head_dim:
        return False
    return supports_fused_cross_attn_shapes(
        q_len, kv_len, cross_attn.num_heads, num_kv_heads, head_dim
    )


@functools.cache
def _cached_f32_scalar(val: float, device: torch.device) -> torch.Tensor:
    # Build on host and upload once so TorchTPU emits a constant f32 operand
    # instead of runtime f64 -> X64SplitLow custom-calls per block.
    return torch.tensor(float(val), dtype=torch.float32).to(device)


def maybe_run_fused_wan_cross_attn_with_kv(
    cross_attn: Any,
    hidden_states: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_metadata: Any = None,
    *,
    kv_head_major: bool = False,
) -> torch.Tensor | None:
    """Execute fused ``to_q -> inline norm_q -> cross_attn -> to_out``, or None."""
    if not can_use_fused_cross_attn_with_kv(
        cross_attn,
        hidden_states,
        key,
        value,
        attn_metadata,
        kv_head_major=kv_head_major,
    ):
        return None

    from vllm_omni_torchtpu.patches.wan_hlo_glue import (
        wan_cross_attn_f32_scalars_enabled,
    )

    norm_q = cross_attn.norm_q
    attn_layer = cross_attn.attn
    head_dim = cross_attn.head_dim
    softmax_scale = float(
        getattr(attn_layer, "softmax_scale", 1.0 / math.sqrt(head_dim))
    )

    # Fence upstream norm2 from to_q while keeping to_q's output unfenced so
    # XLA folds sum(q_raw^2) directly into to_q's multiply_reduce_fusion.
    x_in = _optimization_barrier_op()(hidden_states)
    to_q_fn = getattr(cross_attn.to_q, "_tpu_orig_forward", cross_attn.to_q)
    q_raw = to_q_fn(x_in)

    q_f32 = q_raw.to(torch.float32)
    mean_sq = (q_f32 * q_f32).mean(dim=-1)
    use_f32_scalars = (
        wan_cross_attn_f32_scalars_enabled()
        and type(q_raw) is torch.Tensor
        and isinstance(q_raw.device, torch.device)
        and q_raw.device.type == "tpu"
        and not torch.compiler.is_compiling()
    )
    eps_val = float(norm_q.variance_epsilon)
    scale_val = softmax_scale * LOG2_E
    if use_f32_scalars:
        eps_arg: float | torch.Tensor = _cached_f32_scalar(eps_val, q_raw.device)
        scale_arg: float | torch.Tensor = _cached_f32_scalar(scale_val, q_raw.device)
    else:
        eps_arg = eps_val
        scale_arg = scale_val
    inv_rms = torch.rsqrt(mean_sq + eps_arg)
    gamma_scale = norm_q.weight.to(torch.float32) * scale_arg

    attn_out = _cross_attn_op(kv_head_major=kv_head_major)(
        q_raw, key, value, gamma_scale, inv_rms
    )
    out = cross_attn.to_out(attn_out)
    return cross_attn.dropout(out)


def _can_prepare_uncached_fused_cross_attn(
    cross_attn: Any,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    attn_metadata: Any,
) -> bool:
    if not _is_cross_attn_compatible(cross_attn, hidden_states, attn_metadata):
        return False
    if (
        encoder_hidden_states.device.type != "tpu"
        or encoder_hidden_states.dtype != torch.bfloat16
        or encoder_hidden_states.ndim != 3
    ):
        return False
    batch, q_len, _ = hidden_states.shape
    batch_kv, kv_len, _ = encoder_hidden_states.shape
    if batch_kv not in (1, batch):
        return False
    return supports_fused_cross_attn_shapes(
        q_len,
        kv_len,
        cross_attn.num_heads,
        cross_attn.num_heads,
        cross_attn.head_dim,
    )


def patch_wan_fused_cross_attn() -> None:
    """Wrap ``WanCrossAttention.forward`` with fused cross-attention dispatch.

    No-op unless ``VLLM_OMNI_TPU_WAN_FUSED_CROSS_ATTN`` is enabled. Apply
    before ``patch_wan_cross_attn_kv_cache()`` so cached cross-KV runs outer
    and bypasses ``to_k``/``to_v`` on cache hits while still delegating to
    ``maybe_run_fused_wan_cross_attn_with_kv``.
    """
    if not is_wan_fused_cross_attn_enabled():
        return

    try:
        from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
            WanCrossAttention,
        )
    except ImportError:
        return

    if getattr(WanCrossAttention.forward, _PATCHED, False):
        return

    orig_cross_forward = WanCrossAttention.forward
    WanCrossAttention._tpu_orig_fused_cross_attn_forward = orig_cross_forward

    @functools.wraps(orig_cross_forward)
    def _fused_cross_attn_forward(
        self: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attn_metadata: Any = None,
    ) -> torch.Tensor:
        if not _can_prepare_uncached_fused_cross_attn(
            self, hidden_states, encoder_hidden_states, attn_metadata
        ):
            return orig_cross_forward(
                self, hidden_states, encoder_hidden_states, attn_metadata
            )

        key = self.to_k(encoder_hidden_states)
        value = self.to_v(encoder_hidden_states)
        key = self.norm_k(key)
        key = key.unflatten(2, (self.num_heads, self.head_dim))
        value = value.unflatten(2, (self.num_heads, self.head_dim))

        fused = maybe_run_fused_wan_cross_attn_with_kv(
            self,
            hidden_states,
            key,
            value,
            attn_metadata,
            kv_head_major=False,
        )
        if fused is not None:
            return fused

        query = self.to_q(hidden_states)
        query = self.norm_q(query)
        query = query.unflatten(2, (self.num_heads, self.head_dim))
        out = self.attn(query, key, value, attn_metadata)
        out = out.flatten(2, 3).type_as(query)
        out = self.to_out(out)
        return self.dropout(out)

    setattr(_fused_cross_attn_forward, _PATCHED, True)
    WanCrossAttention.forward = _fused_cross_attn_forward  # type: ignore[method-assign]
    logger.info(
        "Applied TPU patch: %s (fused cross-attention + inline Q RMSNorm).",
        WAN_FUSED_CROSS_ATTN_ENV,
    )
