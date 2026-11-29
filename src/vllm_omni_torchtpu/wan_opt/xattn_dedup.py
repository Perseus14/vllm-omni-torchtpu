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
"""Deduplicated padded text keys for Wan2.2 cross-attention.

When ``VLLM_OMNI_WAN_XATTN_DEDUP=1`` (default off), collapses trailing
identical padding tokens in ``encoder_hidden_states`` (zero-padded by
``Wan22Pipeline.encode_prompt`` to 512) down to a single representative pad row
weighted by ``log2(512 - L_real)`` inside a static bucket (128 or 256).

Because ``condition_embedder.text_embedder`` and ``WanCrossAttention``
``to_k`` / ``norm_k`` / ``to_v`` are strictly token-wise, slicing
``encoder_hidden_states`` to the bucket length shrinks those projections as
well as the Pallas cross-attention kernel while matching the 512-key softmax
up to float32 summation order.

Numerical caveat:
    Collapsing repeated pad keys into a single ``log2(pad_count)``-biased slot
    changes BF16/float32 softmax summation order relative to 512-key stock
    cross-attention, which shifts 40-step video trajectories (non-bit-exact,
    same class as ``mega_ffn``; per-op ``rel_l2`` vs float32 is within
    ``< 1e-3``). Speedup is prompt-length dependent (long prompts exceeding the
    256-token bucket fall back automatically to stock cross-attention). Keep
    ``VLLM_OMNI_WAN_XATTN_DEDUP=0`` (default) for the parity-clean exact stack.
"""

from __future__ import annotations

import contextvars
import functools
import math
import weakref
from typing import Any

import jax
import numpy as np
import torch
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ENV = "VLLM_OMNI_WAN_XATTN_DEDUP"

_XATTN_DEDUP_MODEL_PATCHED = "_wan_opt_xattn_dedup_model_patched"
_XATTN_DEDUP_MODEL_ORIG = "_wan_opt_xattn_dedup_model_orig"
_XATTN_DEDUP_ATTN_PATCHED = "_wan_opt_xattn_dedup_attn_patched"
_XATTN_DEDUP_ATTN_ORIG = "_wan_opt_xattn_dedup_attn_orig"

_LOG2_E = 1.44269504
_MASK_VALUE = -0.7 * float(np.finfo(np.float32).max)
_DEFAULT_BUCKETS = (128, 256)
_DEFAULT_BQ = 4736
_BIAS_LANES = 128

_ACTIVE_KV_BIAS: contextvars.ContextVar[torch.Tensor | None] = contextvars.ContextVar(
    "wan_opt_xattn_dedup_kv_bias", default=None
)

# Maps tensor id -> (weakref, version, data_ptr, orig_len, result).
_ENC_CACHE: dict[int, tuple[Any, ...]] = {}
_LOGGED_BUCKETS: set[tuple[int, int, int]] = set()


def _dedup_xattn_kernel(
    q_ref: Any,
    k_ref: Any,
    v_ref: Any,
    bias_ref: Any,
    o_ref: Any,
    *,
    score_scale: float,
) -> None:
    import jax.numpy as jnp
    from jax import lax

    q = q_ref[...]
    k = k_ref[...]
    v = v_ref[...]
    bias = bias_ref[:, 0:1]
    qk = lax.dot_general(
        k, q, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )
    qk = qk * score_scale + bias
    m = qk.max(axis=0, keepdims=True)
    s = jnp.exp2(qk - m)
    l_inv = 1.0 / s.sum(axis=0, keepdims=True)
    o = lax.dot_general(
        v,
        s.astype(jnp.bfloat16),
        (((0,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    o_ref[...] = (o * l_inv).astype(o_ref.dtype)


def dedup_cross_attention_bshd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    kv_bias: jax.Array,
    *,
    scale: float,
    head_dim: int = 128,
    bq: int = _DEFAULT_BQ,
    interpret: Any = False,
) -> jax.Array:
    """Run single-block Pallas cross-attention with per-key log2 weights.

    Args:
        q: ``(B, S_q, H * D)`` bfloat16 queries.
        k: ``(B, bucket_len, H * D)`` bfloat16 keys.
        v: ``(B, bucket_len, H * D)`` bfloat16 values.
        kv_bias: ``(B, bucket_len, 128)`` float32 log2 weights / mask values.
        scale: Attention softmax scale (e.g. ``head_dim ** -0.5``).
        head_dim: Per-head channel dimension (must be 128).
        bq: Query block tile size (clamped to ``S_q`` when smaller).
        interpret: Pallas interpret parameter (``False`` on TPU).

    Returns:
        ``(B, S_q, H * D)`` attention output in ``q.dtype``.
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    _, sq, width = q.shape
    bkv = k.shape[1]
    if bq <= 0 or bq % 128 != 0:
        raise ValueError(f"bq must be a positive multiple of 128, got {bq}")
    if bkv <= 0 or bkv % 8 != 0:
        raise ValueError(f"bucket_len must be a positive multiple of 8, got {bkv}")
    if head_dim <= 0 or width % head_dim != 0:
        raise ValueError(f"width={width} must be divisible by head_dim={head_dim}")
    num_heads = width // head_dim
    eff_bq = min(bq, ((sq + 127) // 128) * 128)
    score_scale = float(scale) * _LOG2_E
    grid_h = (sq + eff_bq - 1) // eff_bq

    def _run_one(
        q_2d: jax.Array, k_2d: jax.Array, v_2d: jax.Array, bias_2d: jax.Array
    ) -> jax.Array:
        out_hdq = pl.pallas_call(
            functools.partial(_dedup_xattn_kernel, score_scale=score_scale),
            grid=(num_heads, grid_h),
            in_specs=[
                pl.BlockSpec((eff_bq, head_dim), lambda h, i: (i, h)),
                pl.BlockSpec((bkv, head_dim), lambda h, i: (0, h)),
                pl.BlockSpec((bkv, head_dim), lambda h, i: (0, h)),
                pl.BlockSpec((bkv, _BIAS_LANES), lambda h, i: (0, 0)),
            ],
            out_specs=pl.BlockSpec((None, head_dim, eff_bq), lambda h, i: (h, 0, i)),
            out_shape=jax.ShapeDtypeStruct((num_heads, head_dim, sq), q_2d.dtype),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
                flags={"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
            ),
            interpret=interpret,
            name="wan_dedup_cross_attn",
        )(q_2d, k_2d, v_2d, bias_2d)
        return jnp.transpose(out_hdq, (2, 0, 1)).reshape(sq, width)

    return jax.vmap(_run_one)(q, k, v, kv_bias)


@functools.cache
def _pallas_dedup_xattn_op(scale: float, head_dim: int, bq: int):
    """Build custom op wrapping ``dedup_cross_attention_bshd``."""
    from torch_tpu._internal import pallas

    def _fn(q: jax.Array, k: jax.Array, v: jax.Array, kv_bias: jax.Array) -> jax.Array:
        return dedup_cross_attention_bshd(
            q, k, v, kv_bias, scale=scale, head_dim=head_dim, bq=bq
        )

    scale_hex = f"{int(np.float64(scale).view(np.uint64)):016x}"
    op = pallas.jax_op(
        f"pallas::wan_dedup_cross_attn_d{head_dim}_bq{bq}_{scale_hex}",
        _fn,
    )
    op.register_fake(lambda q, k, v, kv_bias: q.new_empty(q.shape))
    return op


def build_dedup_kv_bias(
    real_len: int,
    orig_len: int,
    bucket_len: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Build ``(1, bucket_len, 128)`` float32 log2 bias for deduped cross-attn."""
    if not 0 <= real_len < bucket_len <= orig_len:
        raise ValueError(
            f"Invalid dedup lengths: real_len={real_len}, "
            f"bucket_len={bucket_len}, orig_len={orig_len}"
        )
    pad_count = orig_len - real_len
    bias_1d = torch.full((bucket_len,), _MASK_VALUE, dtype=torch.float32)
    if real_len > 0:
        bias_1d[:real_len] = 0.0
    bias_1d[real_len] = math.log2(float(pad_count))
    bias_3d = bias_1d.view(1, bucket_len, 1).expand(1, bucket_len, _BIAS_LANES)
    return bias_3d.contiguous().to(device)


def select_bucket_len(
    real_len: int,
    orig_len: int,
    buckets: tuple[int, ...] = _DEFAULT_BUCKETS,
) -> int | None:
    """Return smallest bucket ``< orig_len`` fitting ``real_len + 1``."""
    needed = real_len + 1
    for b in buckets:
        if b < orig_len and needed <= b:
            return b
    return None


def detect_trailing_pad_real_len(encoder_hidden_states: torch.Tensor) -> int:
    """Return ``L_real`` where rows ``[L_real, L)`` match the final row."""
    last_row = encoder_hidden_states[0, -1:]
    # Copy 512-byte mask to CPU so nonzero never emits dynamic TPU shapes.
    same_as_last = (encoder_hidden_states[0] == last_row).all(dim=-1).cpu()
    non_pad = (~same_as_last).nonzero(as_tuple=False)
    if non_pad.numel() == 0:
        return 0
    return int(non_pad[-1].item()) + 1


def _get_cached_dedup(
    encoder_hidden_states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return ``(enc_dedup, kv_bias)`` if ``encoder_hidden_states`` fits a bucket."""
    key = id(encoder_hidden_states)
    version = (
        None if encoder_hidden_states.is_inference() else encoder_hidden_states._version
    )
    data_ptr = encoder_hidden_states.data_ptr()
    orig_len = int(encoder_hidden_states.shape[1])

    entry = _ENC_CACHE.get(key)
    if entry is not None:
        ref, cached_ver, cached_ptr, cached_len, cached_out = entry
        if (
            ref() is encoder_hidden_states
            and cached_ver == version
            and cached_ptr == data_ptr
            and cached_len == orig_len
        ):
            return cached_out

    real_len = detect_trailing_pad_real_len(encoder_hidden_states)
    bucket_len = select_bucket_len(real_len, orig_len)
    if bucket_len is None:
        result: tuple[torch.Tensor, torch.Tensor] | None = None
    else:
        enc_dedup = encoder_hidden_states[:, :bucket_len, :].contiguous()
        kv_bias = build_dedup_kv_bias(
            real_len, orig_len, bucket_len, device=encoder_hidden_states.device
        )
        result = (enc_dedup, kv_bias)
        log_key = (real_len, orig_len, bucket_len)
        if log_key not in _LOGGED_BUCKETS and len(_LOGGED_BUCKETS) < 8:
            _LOGGED_BUCKETS.add(log_key)
            logger.info(
                "xattn_dedup activated: real_len=%d orig_len=%d bucket=%d",
                real_len,
                orig_len,
                bucket_len,
            )

    if len(_ENC_CACHE) >= 16:
        _ENC_CACHE.clear()
    _ENC_CACHE[key] = (
        weakref.ref(encoder_hidden_states, lambda _r, k=key: _ENC_CACHE.pop(k, None)),
        version,
        data_ptr,
        orig_len,
        result,
    )
    return result


def _is_cross_attn_eligible(
    attn: Any,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    attn_metadata: Any | None,
) -> bool:
    if torch.is_grad_enabled():
        return False
    if hidden_states.device.type != "tpu":
        return False
    if (
        hidden_states.dtype != torch.bfloat16
        or encoder_hidden_states.dtype != torch.bfloat16
    ):
        return False
    if hidden_states.ndim != 3 or encoder_hidden_states.ndim != 3:
        return False
    if hidden_states.shape[0] != encoder_hidden_states.shape[0]:
        return False
    if getattr(attn, "add_k_proj", None) is not None:
        return False
    if getattr(attn, "head_dim", None) != 128:
        return False
    num_heads = getattr(attn, "num_heads", 0)
    if num_heads <= 0:
        return False
    attn_layer = getattr(attn, "attn", None)
    if attn_layer is None or getattr(attn_layer, "use_ring", False):
        return False
    if getattr(attn_layer, "num_kv_heads", num_heads) != num_heads:
        return False
    if getattr(attn_layer, "is_paged_kv_active", lambda: False)():
        return False
    if getattr(attn_layer, "causal", False):
        return False
    return not (
        attn_metadata is not None
        and getattr(attn_metadata, "attn_mask", None) is not None
    )


def _is_model_dedup_eligible(
    model: Any,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    encoder_hidden_states_image: torch.Tensor | None,
) -> bool:
    if torch.is_grad_enabled():
        return False
    if hidden_states.device.type != "tpu":
        return False
    if encoder_hidden_states_image is not None:
        return False
    if (
        hidden_states.dtype != torch.bfloat16
        or encoder_hidden_states.dtype != torch.bfloat16
    ):
        return False
    if hidden_states.ndim != 5 or hidden_states.shape[0] != 1:
        return False
    if encoder_hidden_states.ndim != 3 or encoder_hidden_states.shape[0] != 1:
        return False
    if encoder_hidden_states.shape[1] != 512:
        return False

    from vllm.model_executor.models.utils import PPMissingLayer

    for block in getattr(model, "blocks", ()):
        if isinstance(block, PPMissingLayer):
            continue
        attn2 = getattr(block, "attn2", None)
        if attn2 is None or getattr(attn2, "add_k_proj", None) is not None:
            return False
        if getattr(attn2, "head_dim", None) != 128:
            return False
        attn_layer = getattr(attn2, "attn", None)
        if attn_layer is None or getattr(attn_layer, "use_ring", False):
            return False
    return True


def apply() -> bool:
    """Install ``VLLM_OMNI_WAN_XATTN_DEDUP=1`` patches on Wan transformer & attn2."""
    if not env_bool(ENV, False)():
        return False

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanCrossAttention,
        WanTransformer3DModel,
    )

    if getattr(WanTransformer3DModel.forward, _XATTN_DEDUP_MODEL_PATCHED, False):
        return False

    orig_model_fwd = getattr(
        WanTransformer3DModel, _XATTN_DEDUP_MODEL_ORIG, WanTransformer3DModel.forward
    )
    orig_attn_fwd = getattr(
        WanCrossAttention, _XATTN_DEDUP_ATTN_ORIG, WanCrossAttention.forward
    )
    setattr(WanTransformer3DModel, _XATTN_DEDUP_MODEL_ORIG, orig_model_fwd)
    setattr(WanCrossAttention, _XATTN_DEDUP_ATTN_ORIG, orig_attn_fwd)
    logged_kernel = False

    def _dedup_model_forward(
        self: Any,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        return_dict: bool = True,
        attention_kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if not _is_model_dedup_eligible(
            self, hidden_states, encoder_hidden_states, encoder_hidden_states_image
        ):
            return orig_model_fwd(
                self,
                hidden_states,
                timestep,
                encoder_hidden_states,
                encoder_hidden_states_image=encoder_hidden_states_image,
                intermediate_tensors=intermediate_tensors,
                return_dict=return_dict,
                attention_kwargs=attention_kwargs,
            )

        deduped = _get_cached_dedup(encoder_hidden_states)
        if deduped is None:
            return orig_model_fwd(
                self,
                hidden_states,
                timestep,
                encoder_hidden_states,
                encoder_hidden_states_image=encoder_hidden_states_image,
                intermediate_tensors=intermediate_tensors,
                return_dict=return_dict,
                attention_kwargs=attention_kwargs,
            )

        enc_dedup, kv_bias = deduped
        token = _ACTIVE_KV_BIAS.set(kv_bias)
        try:
            return orig_model_fwd(
                self,
                hidden_states,
                timestep,
                enc_dedup,
                encoder_hidden_states_image=encoder_hidden_states_image,
                intermediate_tensors=intermediate_tensors,
                return_dict=return_dict,
                attention_kwargs=attention_kwargs,
            )
        finally:
            _ACTIVE_KV_BIAS.reset(token)

    def _dedup_cross_attn_forward(
        self: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attn_metadata: Any | None = None,
    ) -> torch.Tensor:
        kv_bias = _ACTIVE_KV_BIAS.get()
        if (
            kv_bias is None
            or encoder_hidden_states.ndim != 3
            or encoder_hidden_states.shape[0] != kv_bias.shape[0]
            or encoder_hidden_states.shape[1] != kv_bias.shape[1]
            or not _is_cross_attn_eligible(
                self, hidden_states, encoder_hidden_states, attn_metadata
            )
        ):
            return orig_attn_fwd(
                self, hidden_states, encoder_hidden_states, attn_metadata
            )

        query = self.norm_q(self.to_q(hidden_states))
        key = self.norm_k(self.to_k(encoder_hidden_states))
        value = self.to_v(encoder_hidden_states)

        nonlocal logged_kernel
        scale = float(self.attn.softmax_scale)
        op = _pallas_dedup_xattn_op(scale, int(self.head_dim), _DEFAULT_BQ)
        if not logged_kernel:
            logged_kernel = True
            logger.info(
                "xattn_dedup kernel dispatched: q=%s k=%s heads=%d bq=%d",
                tuple(query.shape),
                tuple(key.shape),
                int(self.num_heads),
                _DEFAULT_BQ,
            )
        out = op(query.contiguous(), key.contiguous(), value.contiguous(), kv_bias)
        return self.dropout(self.to_out(out))

    setattr(_dedup_model_forward, _XATTN_DEDUP_MODEL_PATCHED, True)
    setattr(_dedup_cross_attn_forward, _XATTN_DEDUP_ATTN_PATCHED, True)
    WanTransformer3DModel.forward = _dedup_model_forward
    WanCrossAttention.forward = _dedup_cross_attn_forward
    logger.info("Applied wan_opt patch: deduplicated Wan cross-attention (%s=1).", ENV)
    return True
