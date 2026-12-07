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
"""Opt-in 128-lane sequence padding for Wan 2.2 Ring attention.

Off by default. Enable with ``VLLM_OMNI_WAN_SEQ_PAD_128=1``.

At Wan 2.2 720p under CFG 2 x Ring 4 (``S_local = 18,900``),
``18,900 % 128 = 84 != 0``, causing an 84-lane ragged tail on every linear,
norm, cross-attention, and FFN across all 40 DiT layers (plus 80 per-layer
pad/slice ops inside ``ffn_nouter_v2``).

When enabled on eligible Ring-only (``ring_degree >= 2, ulysses_degree == 1``)
calls with ``S_local % 128 != 0``, this patch:

1. Zero-pads ``hidden_states`` and ``rotary_emb`` ``(cos, sin)`` ONCE on entry
   to the first transformer block from ``S_local`` to
   ``S_pad = ceil(S_local / 128) * 128`` (e.g. ``18,900 -> 18,944``, which is
   also an exact multiple of 512 for ``ffn_nouter_v2``).
2. Exposes ``real_seq_len = S_local`` via a context variable so TPU ICI ring
   attention (both ``ring_prep_attention_sharded`` and
   ``ring_attention_sharded``) masks rows ``>= real_seq_len`` to zero in Q/K/V
   and row-norm bounds, and sets ``kv_seq_len = real_seq_len`` so pad keys are
   never attended to.
3. Slices ``hidden_states[:, :S_local, :]`` ONCE on exit from the last
   transformer block, before ``norm_out`` and ``proj_out`` (which all-gathers
   across the SP group).
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

WAN_SEQ_PAD_ENV = "VLLM_OMNI_WAN_SEQ_PAD_128"
SEQ_PAD_ALIGN = 128

_PATCHED = "_tpu_wan_seq_pad_patched"
_ORIG_ATTR = "_tpu_wan_seq_pad_orig_forward"
_HOOKS_INSTALLED = "_tpu_wan_seq_pad_hooks_installed"


@dataclass
class _SeqPadState:
    real_seq_len: int | None = None
    padded_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None
    real_seq_token: Token[int | None] | None = None


_ACTIVE_STATE: ContextVar[_SeqPadState | None] = ContextVar(
    "vllm_omni_wan_seq_pad_state", default=None
)
_ACTIVE_REAL_SEQ_LEN: ContextVar[int | None] = ContextVar(
    "vllm_omni_wan_seq_pad_real_seq_len", default=None
)


def get_active_wan_real_seq_len() -> int | None:
    """Return the active unpadded local sequence length, or ``None`` if inactive."""
    return _ACTIVE_REAL_SEQ_LEN.get()


def _pad_rotary_table(t: torch.Tensor, pad_rows: int) -> torch.Tensor:
    if t.ndim == 2:
        return F.pad(t, (0, 0, 0, pad_rows))
    if t.ndim == 4:
        return F.pad(t, (0, 0, 0, 0, 0, pad_rows))
    raise ValueError(f"Unsupported rotary table shape {tuple(t.shape)}")


def _rotary_emb_matches_seq(
    rotary_emb: Any, batch_size: int, seq_len: int, device: Any
) -> bool:
    if not isinstance(rotary_emb, (tuple, list)) or len(rotary_emb) != 2:
        return False
    cos, sin = rotary_emb
    if not isinstance(cos, torch.Tensor) or not isinstance(sin, torch.Tensor):
        return False
    if cos.shape != sin.shape:
        return False
    if cos.device != device or sin.device != device:
        return False
    if cos.ndim == 2:
        return int(cos.shape[0]) == seq_len and int(cos.shape[1]) == 64
    if cos.ndim == 4:
        return (
            int(cos.shape[0]) in (1, batch_size)
            and int(cos.shape[1]) == seq_len
            and int(cos.shape[2]) == 1
            and int(cos.shape[3]) == 64
        )
    return False


def _can_seq_pad_block0(
    block: Any,
    hidden_states: Any,
    temb: Any,
    rotary_emb: Any,
    hidden_states_mask: Any,
) -> int:
    """Return pad_rows (> 0) if eligible for 128-lane sequence padding, else 0."""
    from vllm_omni_torchtpu.attention import (
        _SHORT_SHARD_2D_RING_MAX,
        _ici_ring_kernel_hw_supported,
        uses_tpu_flash_diffusion_backend,
    )

    if torch.is_grad_enabled():
        return 0
    if not isinstance(hidden_states, torch.Tensor):
        return 0
    if hidden_states.device.type != "tpu":
        return 0
    if hidden_states.ndim != 3 or hidden_states.dtype != torch.bfloat16:
        return 0
    batch_size = int(hidden_states.shape[0])
    seq_len = int(hidden_states.shape[1])
    pad_rows = (-seq_len) % SEQ_PAD_ALIGN
    if pad_rows == 0 or seq_len < 256:
        return 0
    if hidden_states_mask is not None:
        return 0
    # Skip 4D per-token modulation (TI2V).
    if not isinstance(temb, torch.Tensor) or temb.ndim != 3:
        return 0
    if not _rotary_emb_matches_seq(
        rotary_emb, batch_size, seq_len, hidden_states.device
    ):
        return 0
    if (
        not env_bool("VLLM_OMNI_RING_KERNEL", True)()
        or not _ici_ring_kernel_hw_supported()
    ):
        return 0

    attn1 = getattr(block, "attn1", None)
    if attn1 is None or getattr(attn1, "head_dim", None) != 128:
        return 0
    attn_layer = getattr(attn1, "attn", None)
    ring_runner = getattr(attn_layer, "ring_runner", None)
    if (
        attn_layer is None
        or not getattr(attn_layer, "use_ring", False)
        or ring_runner is None
        or getattr(attn_layer, "causal", False)
        or getattr(attn_layer, "_explicit_cross_contract", False)
        or attn_layer.is_paged_kv_active()
        or not uses_tpu_flash_diffusion_backend(
            getattr(ring_runner, "attn_backend_pref", None)
        )
    ):
        return 0

    strategy = attn_layer._get_active_parallel_strategy()
    if strategy is getattr(attn_layer, "_no_parallel_strategy", None):
        return 0
    if getattr(strategy, "name", None) == "ulysses":
        return 0

    sp_group = getattr(ring_runner, "_sp_group", None)
    ring_size = int(getattr(sp_group, "ring_world_size", 0))
    uly_size = int(getattr(sp_group, "ulysses_world_size", 1))
    if ring_size < 2 or uly_size != 1:
        return 0
    if ring_size >= 4 and ring_size % 2 == 0 and seq_len <= _SHORT_SHARD_2D_RING_MAX:
        return 0

    return pad_rows


def _extract_block_args(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[Any, Any, Any, Any]:
    hidden_states = args[0] if len(args) > 0 else kwargs.get("hidden_states")
    temb = args[2] if len(args) > 2 else kwargs.get("temb")
    rotary_emb = args[3] if len(args) > 3 else kwargs.get("rotary_emb")
    hidden_states_mask = args[4] if len(args) > 4 else kwargs.get("hidden_states_mask")
    return hidden_states, temb, rotary_emb, hidden_states_mask


def _replace_block_args(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    hidden_states: Any = None,
    rotary_emb: Any = None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    new_args = list(args)
    new_kwargs = dict(kwargs)
    if hidden_states is not None:
        if len(new_args) > 0:
            new_args[0] = hidden_states
        else:
            new_kwargs["hidden_states"] = hidden_states
    if rotary_emb is not None:
        if len(new_args) > 3:
            new_args[3] = rotary_emb
        else:
            new_kwargs["rotary_emb"] = rotary_emb
    return tuple(new_args), new_kwargs


def _install_seq_pad_hooks(model: Any) -> None:
    setattr(model, _HOOKS_INSTALLED, True)
    blocks = getattr(model, "blocks", None)
    if not blocks:
        return
    num_blocks = len(blocks)
    start_layer = int(getattr(model, "start_layer", 0))
    end_layer = int(getattr(model, "end_layer", num_blocks))
    if start_layer != 0 or end_layer != num_blocks:
        return

    def _first_block_pre_hook(
        module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
        state = _ACTIVE_STATE.get()
        if state is None:
            return None
        hidden_states, temb, rotary_emb, hidden_states_mask = _extract_block_args(
            args, kwargs
        )
        pad_rows = _can_seq_pad_block0(
            module, hidden_states, temb, rotary_emb, hidden_states_mask
        )
        if pad_rows <= 0:
            return None
        real_seq_len = int(hidden_states.shape[1])
        padded_hs = F.pad(hidden_states, (0, 0, 0, pad_rows))
        cos, sin = rotary_emb
        padded_rope = (
            _pad_rotary_table(cos, pad_rows),
            _pad_rotary_table(sin, pad_rows),
        )
        state.real_seq_len = real_seq_len
        state.padded_rotary_emb = padded_rope
        state.real_seq_token = _ACTIVE_REAL_SEQ_LEN.set(real_seq_len)
        return _replace_block_args(
            args, kwargs, hidden_states=padded_hs, rotary_emb=padded_rope
        )

    def _other_block_pre_hook(
        module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
        del module
        state = _ACTIVE_STATE.get()
        if state is None or state.padded_rotary_emb is None:
            return None
        return _replace_block_args(args, kwargs, rotary_emb=state.padded_rotary_emb)

    def _last_block_post_hook(module: Any, args: tuple[Any, ...], output: Any) -> Any:
        del module, args
        state = _ACTIVE_STATE.get()
        if state is None or state.real_seq_len is None:
            return output
        real_seq_len = state.real_seq_len
        state.real_seq_len = None
        state.padded_rotary_emb = None
        if state.real_seq_token is not None:
            _ACTIVE_REAL_SEQ_LEN.reset(state.real_seq_token)
            state.real_seq_token = None
        if isinstance(output, torch.Tensor) and output.ndim == 3:
            return output[:, :real_seq_len, :]
        return output

    blocks[0].register_forward_pre_hook(_first_block_pre_hook, with_kwargs=True)
    for idx in range(1, num_blocks):
        blocks[idx].register_forward_pre_hook(_other_block_pre_hook, with_kwargs=True)
    blocks[-1].register_forward_hook(_last_block_post_hook)


def apply_wan_seq_pad_patch() -> bool:
    """Install opt-in 128-lane sequence padding on ``WanTransformer3DModel``."""
    if not env_bool(WAN_SEQ_PAD_ENV, False)():
        return False

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformer3DModel,
    )

    if getattr(WanTransformer3DModel.forward, _PATCHED, False):
        return False

    orig_forward = getattr(
        WanTransformer3DModel, _ORIG_ATTR, WanTransformer3DModel.forward
    )
    setattr(WanTransformer3DModel, _ORIG_ATTR, orig_forward)

    def _seq_pad_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not getattr(self, _HOOKS_INSTALLED, False):
            _install_seq_pad_hooks(self)
        state = _SeqPadState()
        state_token = _ACTIVE_STATE.set(state)
        try:
            return orig_forward(self, *args, **kwargs)
        finally:
            if state.real_seq_token is not None:
                _ACTIVE_REAL_SEQ_LEN.reset(state.real_seq_token)
                state.real_seq_token = None
            _ACTIVE_STATE.reset(state_token)

    setattr(_seq_pad_forward, _PATCHED, True)
    WanTransformer3DModel.forward = _seq_pad_forward
    logger.info(
        "Applied TPU patch: 128-lane sequence padding for Wan Ring attention (%s=1).",
        WAN_SEQ_PAD_ENV,
    )
    return True
