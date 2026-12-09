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
"""Opt-in fused Wan cross-attention with inline Q RMSNorm for TPU."""

import functools
import math
from functools import cache as run_once
from typing import Any

import jax
import torch
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu.kernels.diffusion_attention import cross_attention as _ca

logger = init_logger(__name__)
WAN_FUSED_CROSS_ATTN_ENV = "VLLM_OMNI_TPU_WAN_FUSED_CROSS_ATTN"
_LOG2_E, _MIN_Q_LEN, _PATCHED = 1.4426950408889634, 512, "_tpu_wan_fused_cross_attn"
_NON_FLASH = frozenset({"sdpa", "tpu_sdpa", "torch_sdpa"})


def wan_fused_cross_attn_enabled() -> bool:
    """Return whether ``VLLM_OMNI_TPU_WAN_FUSED_CROSS_ATTN`` is enabled."""
    return bool(env_bool(WAN_FUSED_CROSS_ATTN_ENV, False)())


@run_once
def _cross_attn_op() -> Any:
    import jax.numpy as jnp
    from torch_tpu._internal import pallas

    def _fn(
        q: jax.Array, k: jax.Array, v: jax.Array, g: jax.Array, inv: jax.Array
    ) -> jax.Array:
        q_len, pad = q.shape[1], (-q.shape[1]) % _ca.NUM_LANES
        if pad:
            q = jnp.pad(q, ((0, 0), (0, pad), (0, 0)))
            inv = jnp.pad(inv, ((0, 0), (0, pad)), constant_values=1.0)
        out = _ca.fused_cross_attn_q_norm(q, k, v, g, inv, kv_head_major=False)
        return out[:, :q_len, :] if pad else out

    op = pallas.jax_op("pallas::wan_fused_cross_attn", _fn)
    op.register_fake(lambda q, k, v, g, inv: q.new_empty(q.shape))
    return op


def _tpu_bf16(t: Any, ndim: int) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.ndim == ndim
        and (t.device.type == "tpu" and t.dtype == torch.bfloat16)
    )


def _can_fuse(
    ca: Any, hs: Any, meta: Any, kv_b: int, kv_l: int, kv_h: int, d: int
) -> bool:
    g = getattr
    nq, nh, attn = g(ca, "norm_q", None), g(ca, "num_heads", 0), g(ca, "attn", None)
    w = g(nq, "weight", None)
    pref, impl = g(attn, "backend_pref", None), g(attn, "attention", None)
    return all(
        [
            wan_fused_cross_attn_enabled(),
            not torch.is_grad_enabled() and not torch.compiler.is_compiling(),
            _tpu_bf16(hs, 3) and hs.shape[1] >= _MIN_Q_LEN,
            _tpu_bf16(hs, 3) and kv_b in (1, hs.shape[0]),
            g(ca, "add_k_proj", None) is None and nq is not None and attn is not None,
            nq is not None and type(nq).__name__ != "DistributedRMSNorm",
            hasattr(nq, "variance_epsilon") and type(nh) is int and nh > 0,
            isinstance(w, torch.Tensor) and type(nh) is int and w.shape == (nh * d,),
            g(ca, "head_dim", 0) == d == 128
            and not g(g(ca, "dropout", None), "p", 0.0),
            not g(g(ca, "to_q", None), "return_bias", False),
            not g(g(ca, "to_out", None), "return_bias", False),
            not g(attn, "causal", False) and not g(attn, "use_ring", False),
            pref is None or str(pref).lower() not in _NON_FLASH,
            impl is None or type(impl).__name__ == "TpuFlashAttentionImpl",
            meta is None or g(meta, "attn_mask", None) is None,
        ]
    ) and _ca.supports_fused_cross_attn_shapes(
        ((hs.shape[1] + 127) // 128) * 128, kv_l, nh, kv_h, d
    )


def maybe_run_fused_wan_cross_attn_with_kv(
    ca: Any, hs: torch.Tensor, key: torch.Tensor, val: torch.Tensor, meta: Any = None
) -> torch.Tensor | None:
    """Run ``to_q -> fused_cross_attn_q_norm -> to_out -> dropout`` or None."""
    if not (_tpu_bf16(key, 4) and _tpu_bf16(val, 4) and val.shape == key.shape):
        return None
    kv_b, kv_l, kv_h, d = key.shape
    if not _can_fuse(ca, hs, meta, kv_b, kv_l, kv_h, d):
        return None
    raw_s = getattr(ca.attn, "softmax_scale", None)
    scale = float(1.0 / math.sqrt(d) if raw_s is None else raw_s)
    q_raw = ca.to_q(hs)
    q32 = q_raw.to(torch.float32)
    inv = torch.rsqrt((q32 * q32).mean(dim=-1) + float(ca.norm_q.variance_epsilon))
    gamma = ca.norm_q.weight.to(torch.float32) * (scale * _LOG2_E)
    return ca.dropout(ca.to_out(_cross_attn_op()(q_raw, key, val, gamma, inv)))


def patch_wan_fused_cross_attn() -> None:
    """Wrap ``WanCrossAttention.forward`` with fused cross-attention dispatch."""
    if not wan_fused_cross_attn_enabled():
        return
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import WanCrossAttention

    if getattr(WanCrossAttention.forward, _PATCHED, False):
        return
    orig_forward = WanCrossAttention.forward
    WanCrossAttention._tpu_orig_fused_cross_attn_forward = orig_forward

    @functools.wraps(orig_forward)
    def _fused_forward(
        self: Any, hs: torch.Tensor, enc: torch.Tensor, meta: Any = None
    ):
        kv_h = getattr(self, "num_kv_heads", getattr(self, "num_heads", 0))
        d = getattr(self, "head_dim", 0)
        if _tpu_bf16(enc, 3) and _can_fuse(
            self, hs, meta, enc.shape[0], enc.shape[1], kv_h, d
        ):
            k = self.norm_k(self.to_k(enc)).unflatten(2, (-1, d))
            v = self.to_v(enc).unflatten(2, (-1, d))
            out = maybe_run_fused_wan_cross_attn_with_kv(self, hs, k, v, meta)
            if out is not None:
                return out
        return orig_forward(self, hs, enc, meta)

    setattr(_fused_forward, _PATCHED, True)
    WanCrossAttention.forward = _fused_forward  # type: ignore[method-assign]
    logger.info("Applied TPU patch: %s.", WAN_FUSED_CROSS_ATTN_ENV)
