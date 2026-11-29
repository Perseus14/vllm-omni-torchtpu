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
"""P5-3a: Fused JAX/XLA op for Wan2.2 DiT AdaLN3 + FFN + gate2 residual.

Gated on ``VLLM_OMNI_WAN_MEGA_FFN=1`` (default off). Replaces the trailing FFN
block in ``WanTransformerBlock.forward``::

    a = bf16(LayerNorm(x) * (1 + c_scale) + c_shift)
    ff = gelu_tanh(a @ W1 + b1) @ W2 + b2
    out = bf16(x + c_gate * ff)

with a single ``pallas.jax_op`` lowering to two XLA ``kOutput`` fusions
(AdaLN3 + W1 + b1 + tanh-GELU and W2 + b2 + gate2 residual) with native
K-major/N-major ``lax.dot_general`` layouts and zero Python weight copies.

Numerical caveat:
    Because intermediate matmul outputs, GELU, and the residual stay in
    ``float32`` inside the fused graph rather than rounding to ``bfloat16`` at
    each PyTorch op boundary, this opt-in shifts 40-step video trajectories
    (while keeping per-layer ``rel_l2`` vs float64 at or below stock) and
    exceeds upstream ``tests/models/wan/test_wan_components.py`` tight
    ``max_abs`` bounds on two BF16 cases (``t2v`` ``1.616e-2 > 1.60e-2``,
    ``i2v-a14b`` ``1.855e-2 > 1.80e-2``). Keep ``VLLM_OMNI_WAN_MEGA_FFN=0``
    (default) when strict upstream component parity (17/17) is required.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
import torch
import torch.nn as nn
from jax import lax
from torch_tpu._internal import pallas
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ENV = "VLLM_OMNI_WAN_MEGA_FFN"

_MEGA_FFN_PATCHED = "_tpu_wan_mega_ffn_patched"
_MEGA_FFN_ORIG_ATTR = "_tpu_wan_mega_ffn_orig_forward"

_FALLBACK_LOGGED_REASONS: set[str] = set()


def _log_fallback_once(reason: str) -> None:
    if reason not in _FALLBACK_LOGGED_REASONS:
        _FALLBACK_LOGGED_REASONS.add(reason)
        logger.warning("wan_opt.mega_ffn falling back to stock path: %s", reason)


def mega_ffn_jax(
    x: jax.Array,
    c_scale: jax.Array,
    c_shift: jax.Array,
    c_gate: jax.Array,
    w1: jax.Array,
    b1: jax.Array,
    w2: jax.Array,
    b2: jax.Array,
    *,
    eps: float = 1e-6,
    w1_flipped: bool = True,
    w2_flipped: bool = True,
) -> jax.Array:
    """Compute ``AdaLN3 + FFN(tanh-GELU) + gate2 * x`` in one XLA graph.

    Args:
        x: Hidden states ``[B, S, D]`` in bfloat16.
        c_scale: AdaLN3 scale ``[B, 1, D]`` in bfloat16.
        c_shift: AdaLN3 shift ``[B, 1, D]`` in bfloat16.
        c_gate: Residual gate ``[B, 1, D]`` in bfloat16.
        w1: First linear weight ``[D, FFN]`` if ``w1_flipped`` else ``[FFN, D]``.
        b1: First linear bias ``[FFN]`` in bfloat16.
        w2: Second linear weight ``[FFN, D]`` if ``w2_flipped`` else ``[D, FFN]``.
        b2: Second linear bias ``[D]`` in bfloat16.
        eps: LayerNorm epsilon.
        w1_flipped: Whether ``w1`` is stored in K-major ``(D, FFN)`` layout.
        w2_flipped: Whether ``w2`` is stored in K-major ``(FFN, D)`` layout.
    """
    xf = x.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    centered = xf - mean
    rstd = lax.rsqrt(jnp.mean(centered * centered, axis=-1, keepdims=True) + eps)
    normed = centered * rstd
    adaln = (
        normed * (1.0 + c_scale.astype(jnp.float32)) + c_shift.astype(jnp.float32)
    ).astype(jnp.bfloat16)

    w1_k_dim = 0 if w1_flipped else 1
    w2_k_dim = 0 if w2_flipped else 1
    up = lax.dot_general(
        adaln,
        w1,
        (((2,), (w1_k_dim,)), ((), ())),
        preferred_element_type=jnp.float32,
    ) + b1.astype(jnp.float32)
    hidden = jax.nn.gelu(up, approximate=True).astype(jnp.bfloat16)
    ff = lax.dot_general(
        hidden,
        w2,
        (((2,), (w2_k_dim,)), ((), ())),
        preferred_element_type=jnp.float32,
    ) + b2.astype(jnp.float32)
    return (xf + c_gate.astype(jnp.float32) * ff).astype(jnp.bfloat16)


@functools.lru_cache(maxsize=8)
def _mega_ffn_op(w1_flipped: bool, w2_flipped: bool) -> Any:
    """Create and cache the ``pallas.jax_op`` for a weight-flip pair."""

    def wan_mega_ffn(
        x: jax.Array,
        c_scale: jax.Array,
        c_shift: jax.Array,
        c_gate: jax.Array,
        w1: jax.Array,
        b1: jax.Array,
        w2: jax.Array,
        b2: jax.Array,
        eps: float,
    ) -> jax.Array:
        return mega_ffn_jax(
            x,
            c_scale,
            c_shift,
            c_gate,
            w1,
            b1,
            w2,
            b2,
            eps=eps,
            w1_flipped=w1_flipped,
            w2_flipped=w2_flipped,
        )

    op = pallas.jax_op(
        f"pallas::wan_mega_ffn_{int(w1_flipped)}_{int(w2_flipped)}",
        wan_mega_ffn,
    )
    op.register_fake(
        lambda x, c_scale, c_shift, c_gate, w1, b1, w2, b2, eps: x.new_empty(x.shape)
    )
    return op


def _check_block_eligible(
    block: Any, hidden_states: torch.Tensor, temb: torch.Tensor
) -> str | None:
    """Return None if eligible for fused FFN, else a short fallback reason."""
    if torch.is_grad_enabled():
        return "autograd enabled"
    if hidden_states.dtype != torch.bfloat16:
        return f"dtype={hidden_states.dtype}"
    if hidden_states.ndim != 3:
        return f"hidden_states.ndim={hidden_states.ndim}"
    if temb.ndim != 3:
        return f"temb.ndim={temb.ndim}"
    batch, seq_len, hidden_dim = hidden_states.shape
    if batch == 0 or seq_len == 0:
        return f"shape={tuple(hidden_states.shape)}"

    norm3 = getattr(block, "norm3", None)
    if norm3 is None or getattr(norm3, "elementwise_affine", True):
        return "norm3 has elementwise_affine or is missing"

    ffn = getattr(block, "ffn", None)
    net_0 = getattr(ffn, "net_0", None)
    net_1 = getattr(ffn, "net_1", None)
    net_2 = getattr(ffn, "net_2", None)
    if net_0 is None or net_2 is None or not isinstance(net_1, nn.Identity):
        return "unexpected ffn structure"
    if getattr(net_0, "approximate", None) != "tanh":
        return f"gelu approximate={getattr(net_0, 'approximate', None)!r}"

    w1_layer = getattr(net_0, "proj", None)
    if w1_layer is None:
        return "missing net_0.proj"

    for name, layer in (("net_0.proj", w1_layer), ("net_2", net_2)):
        if getattr(layer, "tp_size", 1) != 1:
            return f"{name}.tp_size={getattr(layer, 'tp_size', 1)}"
        if getattr(layer, "_wan_fp8_active", False):
            return f"{name} is FP8-quantized"
        if getattr(layer, "return_bias", False) or getattr(
            layer, "skip_bias_add", False
        ):
            return f"{name} has return_bias/skip_bias_add"
        quant_method = getattr(layer, "quant_method", None)
        if (
            quant_method is not None
            and quant_method.__class__.__name__ != "UnquantizedLinearMethod"
        ):
            return f"{name} quant_method={quant_method.__class__.__name__}"
        weight = getattr(layer, "weight", None)
        if (
            not isinstance(weight, torch.Tensor)
            or weight.ndim != 2
            or weight.dtype != torch.bfloat16
        ):
            return f"{name} weight invalid"

    w1_flipped = bool(getattr(w1_layer, WEIGHT_FLIPPED_ATTR, False))
    ffn_dim = w1_layer.weight.shape[1] if w1_flipped else w1_layer.weight.shape[0]
    w1_in = w1_layer.weight.shape[0] if w1_flipped else w1_layer.weight.shape[1]
    w2_flipped = bool(getattr(net_2, WEIGHT_FLIPPED_ATTR, False))
    w2_in = net_2.weight.shape[0] if w2_flipped else net_2.weight.shape[1]
    w2_out = net_2.weight.shape[1] if w2_flipped else net_2.weight.shape[0]
    if w1_in != hidden_dim or w2_in != ffn_dim or w2_out != hidden_dim:
        return "ffn weight shape mismatch"
    return None


def fused_ffn_residual_torch(
    block: Any,
    hidden_states: torch.Tensor,
    c_scale: torch.Tensor,
    c_shift: torch.Tensor,
    c_gate: torch.Tensor,
    *,
    op: Any = None,
) -> torch.Tensor:
    """Invoke the fused ``pallas::wan_mega_ffn`` op on ``block``'s FFN."""
    w1_layer = block.ffn.net_0.proj
    w2_layer = block.ffn.net_2

    w1_flipped = bool(getattr(w1_layer, WEIGHT_FLIPPED_ATTR, False))
    w2_flipped = bool(getattr(w2_layer, WEIGHT_FLIPPED_ATTR, False))
    w1 = w1_layer.weight
    w2 = w2_layer.weight
    ffn_dim = w1.shape[1] if w1_flipped else w1.shape[0]
    hidden_dim = w2.shape[1] if w2_flipped else w2.shape[0]

    b1 = getattr(w1_layer, "bias", None)
    if b1 is None:
        b1 = hidden_states.new_zeros((ffn_dim,))
    b2 = getattr(w2_layer, "bias", None)
    if b2 is None:
        b2 = hidden_states.new_zeros((hidden_dim,))

    if op is None:
        op = _mega_ffn_op(w1_flipped, w2_flipped)

    hs = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    eps = float(getattr(block.norm3, "eps", 1e-6))
    return op(
        hs,
        c_scale.contiguous(),
        c_shift.contiguous(),
        c_gate.contiguous(),
        w1,
        b1,
        w2,
        b2,
        eps,
    )


def apply() -> bool:
    """Install the fused XLA FFN wrapper on ``WanTransformerBlock``."""
    if not env_bool(ENV, False)():
        return False

    from vllm_omni.diffusion.attention.backends.abstract import (
        AttentionMetadata,
        VideoTokenLayout,
    )
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    if getattr(WanTransformerBlock.forward, _MEGA_FFN_PATCHED, False):
        return False

    # Pre-register all layout variants outside torch.compile trace.
    for w1_flipped in (False, True):
        for w2_flipped in (False, True):
            _mega_ffn_op(w1_flipped, w2_flipped)

    orig_forward = getattr(
        WanTransformerBlock, _MEGA_FFN_ORIG_ATTR, WanTransformerBlock.forward
    )
    setattr(WanTransformerBlock, _MEGA_FFN_ORIG_ATTR, orig_forward)

    def _mega_ffn_block_forward(
        self: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        hidden_states_mask: torch.Tensor | None = None,
        vsa_dit_seq_shape: tuple[int, int, int] | None = None,
        preserve_vsa_all_blocks: bool = False,
    ) -> torch.Tensor:
        reason = _check_block_eligible(self, hidden_states, temb)
        if reason is not None:
            _log_fallback_once(reason)
            return orig_forward(
                self,
                hidden_states,
                encoder_hidden_states,
                temb,
                rotary_emb,
                hidden_states_mask=hidden_states_mask,
                vsa_dit_seq_shape=vsa_dit_seq_shape,
                preserve_vsa_all_blocks=preserve_vsa_all_blocks,
            )

        (
            shift_msa,
            scale_msa,
            gate_msa,
            c_shift_msa,
            c_scale_msa,
            c_gate_msa,
        ) = (self.scale_shift_table + temb).chunk(6, dim=1)

        # 1. Self-attention
        norm_hidden_states = self.norm1(hidden_states, scale_msa, shift_msa).type_as(
            hidden_states
        )
        self_attn_extra: dict[str, Any] = {}
        if vsa_dit_seq_shape is not None:
            self_attn_extra["vsa_dit_seq_shape"] = vsa_dit_seq_shape
        if preserve_vsa_all_blocks:
            self_attn_extra["preserve_vsa_all_blocks"] = True
        video_layout = None
        if vsa_dit_seq_shape is not None:
            grid = tuple(int(dim) for dim in vsa_dit_seq_shape)
            video_layout = VideoTokenLayout(
                prefix_len=0, latent_grid=grid, used_len=math.prod(grid)
            )
        self_attn_metadata = AttentionMetadata(
            attn_mask=hidden_states_mask,
            extra=self_attn_extra,
            video_layout=video_layout,
        )
        attn_output = self.attn1(norm_hidden_states, rotary_emb, self_attn_metadata)
        hidden_states = (hidden_states + attn_output * gate_msa).type_as(hidden_states)

        # 2. Cross-attention
        norm_hidden_states = self.norm2(hidden_states).type_as(hidden_states)
        attn_output = self.attn2(norm_hidden_states, encoder_hidden_states, None)
        hidden_states = hidden_states + attn_output

        # 3. Fused AdaLN3 + FFN + gate2 residual
        return fused_ffn_residual_torch(
            self,
            hidden_states,
            c_scale_msa,
            c_shift_msa,
            c_gate_msa,
        )

    setattr(_mega_ffn_block_forward, _MEGA_FFN_PATCHED, True)
    WanTransformerBlock.forward = _mega_ffn_block_forward
    logger.info("Applied TPU patch: wan_opt P5-3a fused XLA FFN.")
    return True
