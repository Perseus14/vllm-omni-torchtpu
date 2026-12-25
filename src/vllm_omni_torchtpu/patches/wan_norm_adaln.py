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
"""Opt-in Pallas AdaLN ``norm1`` and block-boundary flush for WanTransformerBlock.

Ported from upstream PR #54 by Jitendra Jalwaniya (``wan_norm_adaln`` plus the
``VLLM_OMNI_TPU_WAN_BLOCK_BOUNDARY`` block forward it was used with).

Off by default. ``VLLM_OMNI_TPU_WAN_NORM_ADALN=1`` replaces
``WanTransformerBlock.forward`` (3D ``temb`` path) with a copy of the
vLLM-Omni 0.34.0 forward that:

- runs ``norm1`` (AdaLayerNorm) through the single-pass Pallas kernel in
  ``vllm_omni_torchtpu.kernels.wan_norm_adaln``;
- drops ``attn_output`` and the modulation locals and ends the block with
  ``synchronize_tensors([hidden_states], wait=False)``.

Why both: under torch_tpu ``DEFER_AND_FUSE``, the repeated-op heuristic cuts
the deferred graph inside the stock block, right after ``attn_output *
gate_msa`` while ``attn_output`` is still live. The ``attn1.to_out`` fusion
then writes two (S, D) tensors and the residual add and ``norm2`` statistics
run as separate HBM passes. Cutting at the block boundary lets XLA fuse the
gate and residual into the ``to_out`` epilogue, but XLA then also fuses the
``norm1`` apply into the ``to_qkv`` operand, recomputing it per output tile
(~0.8 ms per block at 18,900 tokens on v7x). The Pallas ``norm1`` materializes
it once instead. ``norm2`` and ``norm3`` stay stock: XLA fuses their apply into
the ``attn2.to_q`` / FFN up-projection operands, which beats a standalone
kernel.

``norm1`` falls back to the stock module unless it runs eagerly (no autograd,
not under ``torch.compile``) on TPU with ``(B, S, D)`` BF16/FP32 input,
``S >= 8``, ``D % 128 == 0``, and ``scale``/``shift`` of the same dtype as
``x`` broadcast over ``S`` (``(D,)``, ``(1, D)`` or ``(B|1, 1, D)``). The 4D
``temb`` (TI2V) path runs the stock forward with the Pallas ``norm1``.
"""

from __future__ import annotations

import math
from functools import cache as run_once
from typing import Any

import torch
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

WAN_NORM_ADALN_ENV = "VLLM_OMNI_TPU_WAN_NORM_ADALN"
_PATCHED = "_tpu_wan_norm_adaln_patched"
_WRAPPED = "_tpu_wan_norm_adaln_wrapped"


def wan_norm_adaln_enabled() -> bool:
    return bool(env_bool(WAN_NORM_ADALN_ENV, False)())


@run_once
def _wan_adaln_op() -> Any:
    """Build the torch custom op for the single-pass Pallas AdaLN."""
    from torch_tpu._internal import pallas

    from vllm_omni_torchtpu.kernels import wan_norm_adaln as kernel

    # jax_op resolves the function's type hints, so the JAX entry points live
    # in the kernel module, where ``jax`` is a module global (with
    # ``from __future__ import annotations`` a locally imported ``jax`` here
    # would raise NameError at op-build time).
    op = pallas.jax_op("pallas::wan_adaln", kernel.wan_adaln_jax_op_fn)
    op.register_fake(lambda x, p1, p2, eps: x.new_empty(x.shape))
    return op


def _on_tpu(t: torch.Tensor) -> bool:
    return t.device.type == "tpu"


# TODO: share with patches/wan_ffn_megakernel.py once both have landed.
def _is_broadcast_mod(t: Any, x: torch.Tensor) -> bool:
    """``t`` is an S-broadcast modulation for ``x`` with ``x``'s dtype."""
    batch, dim = x.shape[0], x.shape[2]
    if not isinstance(t, torch.Tensor) or not _on_tpu(t):
        return False
    if t.dtype != x.dtype:
        # The kernel's BF16 path rounds (1 + scale) and shift to BF16; stock
        # promotes BF16 x with FP32 modulation to FP32 instead.
        return False
    if t.ndim == 1:
        return t.shape[0] == dim
    if t.ndim == 2:
        # torch right-aligns (B, D) against (B, S, D), i.e. per-token when
        # S == B and a broadcast error otherwise; only (1, D) is per-sample-safe.
        return t.shape[0] == 1 and t.shape[1] == dim
    if t.ndim == 3:
        return t.shape[0] in (1, batch) and t.shape[1] == 1 and t.shape[2] == dim
    return False


def _is_wan_norm_supported(x: Any) -> bool:
    return (
        not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and isinstance(x, torch.Tensor)
        and _on_tpu(x)
        and x.ndim == 3
        and x.shape[0] >= 1
        and x.shape[1] >= 8
        and x.shape[2] >= 128
        and x.shape[2] % 128 == 0
        and x.dtype in (torch.bfloat16, torch.float32)
    )


def _wrap_wan_norm1(norm: Any) -> None:
    """Route ``AdaLayerNorm`` ``norm1`` through the Pallas AdaLN kernel."""
    if getattr(norm.forward, _WRAPPED, False):
        return
    if norm.elementwise_affine:
        raise ValueError(
            "Wan norm1 AdaLayerNorm expected elementwise_affine=False, "
            f"got {norm.elementwise_affine!r}"
        )
    eps = float(norm.eps)
    orig_forward = norm.forward

    def _fused_forward(
        x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
    ) -> torch.Tensor:
        if (
            _is_wan_norm_supported(x)
            and _is_broadcast_mod(scale, x)
            and _is_broadcast_mod(shift, x)
        ):
            return _wan_adaln_op()(x, scale, shift, eps)
        return orig_forward(x, scale, shift)

    setattr(_fused_forward, _WRAPPED, True)
    norm._tpu_orig_norm_adaln_forward = orig_forward
    norm.forward = _fused_forward


def _fused_norm_block_forward(
    self: Any,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    hidden_states_mask: torch.Tensor | None = None,
    vsa_dit_seq_shape: tuple[int, int, int] | None = None,
    preserve_vsa_all_blocks: bool = False,
) -> torch.Tensor:
    """``WanTransformerBlock.forward`` (vLLM-Omni 0.34.0), 3D ``temb`` path,
    with the Pallas ``norm1`` and a block-boundary graph cut."""
    _wrap_wan_norm1(self.norm1)
    if temb.ndim != 3:
        return type(self)._tpu_orig_norm_adaln_forward(
            self,
            hidden_states,
            encoder_hidden_states,
            temb,
            rotary_emb,
            hidden_states_mask,
            vsa_dit_seq_shape,
            preserve_vsa_all_blocks,
        )
    from vllm_omni.diffusion.attention.backends.abstract import (
        AttentionMetadata,
        VideoTokenLayout,
    )

    sync = _on_tpu(hidden_states) and not torch.compiler.is_compiling()
    if sync:
        # Cut before the block too (a no-op after the previous block's cut), so
        # whatever ran before the first block (embeddings, the previous step or
        # request) gets its own program and every block compiles the same one.
        synchronize_tensors([hidden_states], wait=False)
    shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
        self.scale_shift_table + temb
    ).chunk(6, dim=1)

    # 1. Self-attention
    norm_hidden_states = self.norm1(hidden_states, scale_msa, shift_msa).type_as(
        hidden_states
    )
    self_attn_extra: dict[str, Any] = {}
    video_layout = None
    if vsa_dit_seq_shape is not None:
        self_attn_extra["vsa_dit_seq_shape"] = vsa_dit_seq_shape
        grid = tuple(int(dim) for dim in vsa_dit_seq_shape)
        video_layout = VideoTokenLayout(
            prefix_len=0, latent_grid=grid, used_len=math.prod(grid)
        )
    if preserve_vsa_all_blocks:
        self_attn_extra["preserve_vsa_all_blocks"] = True
    attn_output = self.attn1(
        norm_hidden_states,
        rotary_emb,
        AttentionMetadata(
            attn_mask=hidden_states_mask,
            extra=self_attn_extra,
            video_layout=video_layout,
        ),
    )
    hidden_states = (hidden_states + attn_output * gate_msa).type_as(hidden_states)
    # Drop the reference so the deferred graph does not keep attn_output live.
    del attn_output

    # 2. Cross-attention
    norm_hidden_states = self.norm2(hidden_states).type_as(hidden_states)
    hidden_states = hidden_states + self.attn2(
        norm_hidden_states, encoder_hidden_states, None
    )

    # 3. Feed-forward
    norm_hidden_states = self.norm3(hidden_states, c_scale_msa, c_shift_msa).type_as(
        hidden_states
    )
    hidden_states = (hidden_states + self.ffn(norm_hidden_states) * c_gate_msa).type_as(
        hidden_states
    )
    del norm_hidden_states, shift_msa, scale_msa, gate_msa
    del c_shift_msa, c_scale_msa, c_gate_msa
    if sync:
        # Cut the deferred graph here, with only hidden_states live.
        synchronize_tensors([hidden_states], wait=False)
    return hidden_states


def patch_wan_norm_adaln() -> bool:
    """Install the Pallas-``norm1`` / block-boundary WanTransformerBlock forward."""
    if not wan_norm_adaln_enabled():
        return False

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    if getattr(WanTransformerBlock, _PATCHED, False) or getattr(
        WanTransformerBlock.forward, _PATCHED, False
    ):
        return False

    WanTransformerBlock._tpu_orig_norm_adaln_forward = WanTransformerBlock.forward
    setattr(WanTransformerBlock, _PATCHED, True)
    setattr(_fused_norm_block_forward, _PATCHED, True)
    WanTransformerBlock.forward = _fused_norm_block_forward
    logger.info(
        "Applied TPU patch: %s (Pallas norm1, block-boundary graph cut).",
        WAN_NORM_ADALN_ENV,
    )
    return True
