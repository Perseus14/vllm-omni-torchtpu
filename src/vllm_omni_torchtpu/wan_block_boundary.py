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
"""Block-boundary flush and dead-tensor elimination for WanTransformerBlock.

Opt-in with ``VLLM_OMNI_TPU_WAN_BLOCK_BOUNDARY=1``; unset (the default) nothing
is patched.

In eager ``DEFER_AND_FUSE`` execution, ``torch_tpu`` currently cuts the lazy IR
graph right after ``attn_output * gate_msa`` inside ``WanTransformerBlock``
while the Python local ``attn_output`` is still live in scope. That emits a
two-output ``multiply_bitcast_fusion`` (storing an extra unused 193.5 MB
tensor), leaves the residual ``add`` unfused (~180 us/blk), and leaves
``norm2``/``norm3`` stats unfused (~155 us/blk).

Dropping the intermediate ``attn_output`` / ``ff_output`` local references and
calling ``synchronize_tensors([hidden_states], wait=False)`` at the end of each
block moves the lazy graph cut cleanly to the block boundary so ``attn1.to_out``
and ``attn2.to_out`` can fuse their gate, residual add, and following norm
reductions into one epilogue without ``torch.compile`` overhead.
"""

from __future__ import annotations

import math
import os
from typing import Any

import torch
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

WAN_BLOCK_BOUNDARY_ENV = "VLLM_OMNI_TPU_WAN_BLOCK_BOUNDARY"
_PATCHED = "_tpu_wan_block_boundary_patched"


def wan_block_boundary_enabled() -> bool:
    return os.environ.get(WAN_BLOCK_BOUNDARY_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def patch_wan_block_boundary() -> None:
    """Move lazy-graph flush to the end of WanTransformerBlock.forward."""
    if not wan_block_boundary_enabled():
        return
    from vllm_omni.diffusion.attention.backends.abstract import (
        AttentionMetadata,
        VideoTokenLayout,
    )
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    current = WanTransformerBlock.forward
    if getattr(current, _PATCHED, False):
        return

    def _block_boundary_forward(
        self: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        hidden_states_mask: torch.Tensor | None = None,
        vsa_dit_seq_shape: tuple[int, int, int] | None = None,
        preserve_vsa_all_blocks: bool = False,
    ) -> torch.Tensor:
        if temb.ndim == 4:
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table.unsqueeze(0) + temb
            ).chunk(6, dim=2)
            shift_msa = shift_msa.squeeze(2)
            scale_msa = scale_msa.squeeze(2)
            gate_msa = gate_msa.squeeze(2)
            c_shift_msa = c_shift_msa.squeeze(2)
            c_scale_msa = c_scale_msa.squeeze(2)
            c_gate_msa = c_gate_msa.squeeze(2)
        else:
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table + temb
            ).chunk(6, dim=1)

        # 1. Self-attention (inline attn1 result so no dead tensor stays live).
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
        from vllm_omni_torchtpu.kernels.megakernels.qkv_rope_d2d import (
            can_use_mk_qkv,
            wan_mk_qkv_enabled,
            wan_self_attention_mk_qkv,
        )

        if (
            temb.ndim != 4
            and wan_mk_qkv_enabled()
            and can_use_mk_qkv(
                self,
                hidden_states,
                scale_msa,
                shift_msa,
                rotary_emb=rotary_emb,
                attn_metadata=self_attn_metadata,
            )
        ):
            hidden_states = (
                hidden_states
                + wan_self_attention_mk_qkv(
                    self,
                    hidden_states,
                    scale_msa,
                    shift_msa,
                    rotary_emb,
                    self_attn_metadata,
                )
                * gate_msa
            ).type_as(hidden_states)
        else:
            norm_hidden_states = self.norm1(
                hidden_states, scale_msa, shift_msa
            ).type_as(hidden_states)
            hidden_states = (
                hidden_states
                + self.attn1(norm_hidden_states, rotary_emb, self_attn_metadata)
                * gate_msa
            ).type_as(hidden_states)

        # 2. Cross-attention
        norm_hidden_states = self.norm2(hidden_states).type_as(hidden_states)
        hidden_states = hidden_states + self.attn2(
            norm_hidden_states, encoder_hidden_states, None
        )

        # 3. Feed-forward
        norm_hidden_states = self.norm3(
            hidden_states, c_scale_msa, c_shift_msa
        ).type_as(hidden_states)
        hidden_states = (
            hidden_states + self.ffn(norm_hidden_states) * c_gate_msa
        ).type_as(hidden_states)

        if not torch.compiler.is_compiling() and hidden_states.device.type == "tpu":
            del (
                norm_hidden_states,
                shift_msa,
                scale_msa,
                gate_msa,
                c_shift_msa,
                c_scale_msa,
                c_gate_msa,
            )
            synchronize_tensors([hidden_states], wait=False)
        return hidden_states

    setattr(_block_boundary_forward, _PATCHED, True)
    WanTransformerBlock.forward = _block_boundary_forward
    logger.info(
        "Applied TPU patch: %s (block-boundary flush and inline residuals).",
        WAN_BLOCK_BOUNDARY_ENV,
    )
