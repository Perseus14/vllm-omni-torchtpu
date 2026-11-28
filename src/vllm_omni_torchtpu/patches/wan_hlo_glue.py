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
"""Opt-in Wan2.2 DiT HLO glue eliminations and patch_embedding linear rewrite.

Enabled via ``VLLM_OMNI_TPU_WAN_HLO_GLUE=1`` (default OFF) or individual flags:

1. ``VLLM_OMNI_TPU_WAN_PATCH_EMBED_OPT`` (default follows ``WAN_HLO_GLUE``):
   Replaces ``WanTransformer3DModel.patch_embedding`` (``Conv3d`` with
   ``kernel_size == stride == (1, ph, pw)``, zero padding, ``groups == 1``)
   with explicit spatial stride slices + ``F.linear`` over cached reshaped
   weights, eliminating the ``SparseCore`` 5D->8D data-formatting stall
   (~12.8 ms/step on Wan2.2 720p) while staying BF16 math-exact.
2. ``VLLM_OMNI_TPU_WAN_PREEXPAND_ROPE`` (default follows ``WAN_HLO_GLUE``):
   Precomputes and caches the already pair-repeated ``(1, S_local, D)`` RoPE
   ``(cos, sin)`` tables once per resolution on ``WanTransformer3DModel``
   (also fixing upstream omission of ``_cached_rope_resolution`` assignment),
   eliminating both per-step ``WanRotaryPosEmbed`` recomputation and per-block
   ``_repeat_pairs`` broadcast + layout ``copy`` glue across all 40 layers.
"""

from __future__ import annotations

import functools
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

WAN_HLO_GLUE_ENV = "VLLM_OMNI_TPU_WAN_HLO_GLUE"
WAN_PATCH_EMBED_OPT_ENV = "VLLM_OMNI_TPU_WAN_PATCH_EMBED_OPT"
WAN_PREEXPAND_ROPE_ENV = "VLLM_OMNI_TPU_WAN_PREEXPAND_ROPE"
WAN_LANE_PAD_CONTIGUOUS_ENV = "VLLM_OMNI_TPU_WAN_LANE_PAD_CONTIGUOUS"
WAN_CROSS_ATTN_F32_SCALARS_ENV = "VLLM_OMNI_TPU_WAN_CROSS_ATTN_F32_SCALARS"
WAN_RING_PACKED_STATS_AR_ENV = "VLLM_OMNI_TPU_RING_PACKED_STATS_AR"

_PATCHED = "_tpu_wan_hlo_glue_patched"
_ROPE_KEY_ATTR = "_tpu_preexpanded_rope_key"
_PATCH_WEIGHT_CACHE_ATTR = "_tpu_patch_embed_flat_weight"


def _env_enabled(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def wan_hlo_glue_enabled() -> bool:
    return _env_enabled(WAN_HLO_GLUE_ENV, False)


def wan_patch_embed_opt_enabled() -> bool:
    return _env_enabled(WAN_PATCH_EMBED_OPT_ENV, wan_hlo_glue_enabled())


def wan_preexpand_rope_enabled() -> bool:
    return _env_enabled(WAN_PREEXPAND_ROPE_ENV, wan_hlo_glue_enabled())


def wan_lane_pad_contiguous_enabled() -> bool:
    return _env_enabled(WAN_LANE_PAD_CONTIGUOUS_ENV, wan_hlo_glue_enabled())


def wan_cross_attn_f32_scalars_enabled() -> bool:
    return _env_enabled(WAN_CROSS_ATTN_F32_SCALARS_ENV, wan_hlo_glue_enabled())


def wan_ring_packed_stats_ar_enabled() -> bool:
    return _env_enabled(WAN_RING_PACKED_STATS_AR_ENV, wan_hlo_glue_enabled())


def _weight_version(tensor: torch.Tensor) -> int:
    return -1 if tensor.is_inference() else int(getattr(tensor, "_version", 0))


def _clear_hlo_glue_caches(model: Any) -> None:
    if model is None:
        return
    if hasattr(model, _ROPE_KEY_ATTR):
        setattr(model, _ROPE_KEY_ATTR, None)
    if getattr(model, "_cached_rope_resolution", None) is not None:
        model._cached_rope_resolution = None
    if getattr(model, "_cached_rope_emb", None) is not None:
        model._cached_rope_emb = None
    pe = getattr(model, "patch_embedding", None)
    if pe is not None and hasattr(pe, _PATCH_WEIGHT_CACHE_ATTR):
        delattr(pe, _PATCH_WEIGHT_CACHE_ATTR)


def _get_flattened_conv3d_weight(conv: nn.Conv3d) -> torch.Tensor:
    weight = conv.weight
    ver = _weight_version(weight)
    cached = getattr(conv, _PATCH_WEIGHT_CACHE_ATTR, None)
    if cached is not None:
        ref, c_ver, c_dtype, c_dev, w_flat = cached
        if (
            ref is weight
            and c_ver == ver
            and c_dtype == weight.dtype
            and c_dev == weight.device
        ):
            return w_flat
    out_c, in_c, kt, kh, kw = weight.shape
    del kt
    # Weight layout (C_out, C_in, 1, kh, kw) -> (C_out, kh, kw, C_in) matches
    # concatenated [x[..., kh::sh, kw::sw] for kh in .. for kw in ..].
    w_flat = (
        weight.detach()[:, :, 0, :, :]
        .permute(0, 2, 3, 1)
        .reshape(out_c, kh * kw * in_c)
        .contiguous()
    )
    setattr(
        conv,
        _PATCH_WEIGHT_CACHE_ATTR,
        (weight, ver, weight.dtype, weight.device, w_flat),
    )
    return w_flat


def _can_use_linear_patch_embed(conv: Any, x: torch.Tensor) -> bool:
    if not isinstance(conv, nn.Conv3d):
        return False
    if x.device.type != "tpu" or x.ndim != 5:
        return False
    if conv.training or torch.compiler.is_compiling():
        return False
    if conv.groups != 1 or conv.padding != (0, 0, 0) or conv.dilation != (1, 1, 1):
        return False
    kt, kh, kw = conv.kernel_size
    if kt != 1 or tuple(conv.stride) != (1, kh, kw):
        return False
    if kh <= 0 or kw <= 0 or (kh == 1 and kw == 1):
        return False
    if x.shape[1] != conv.in_channels:
        return False
    return x.shape[3] % kh == 0 and x.shape[4] % kw == 0


def _run_linear_patch_embed(conv: nn.Conv3d, x: torch.Tensor) -> torch.Tensor:
    """Compute stride-(1, ph, pw) Conv3d patch embedding via F.linear."""
    _, ph, pw = conv.kernel_size
    b_sz, in_c, f_dim, h_dim, w_dim = x.shape
    h_out = h_dim // ph
    w_out = w_dim // pw
    slices = [x[:, :, :, kh::ph, kw::pw] for kh in range(ph) for kw in range(pw)]
    patches = (
        torch.cat(slices, dim=1)
        .permute(0, 2, 3, 4, 1)
        .reshape(b_sz, f_dim * h_out * w_out, ph * pw * in_c)
    )
    w_flat = _get_flattened_conv3d_weight(conv)
    out = F.linear(patches, w_flat, conv.bias)
    return out.transpose(1, 2).reshape(b_sz, conv.out_channels, f_dim, h_out, w_out)


def _maybe_wrap_patch_embedding(model: Any) -> None:
    conv = getattr(model, "patch_embedding", None)
    if conv is None or getattr(conv.forward, _PATCHED, False):
        return
    if not isinstance(conv, nn.Conv3d):
        return
    orig_conv_forward = conv.forward

    @functools.wraps(orig_conv_forward)
    def _linear_patch_forward(x: torch.Tensor) -> torch.Tensor:
        if not _can_use_linear_patch_embed(conv, x):
            return orig_conv_forward(x)
        return _run_linear_patch_embed(conv, x)

    setattr(_linear_patch_forward, _PATCHED, True)
    conv._tpu_orig_hlo_glue_forward = orig_conv_forward
    conv.forward = _linear_patch_forward


def _maybe_preexpand_rope(model: Any, hidden_states: Any) -> None:
    if (
        not isinstance(hidden_states, torch.Tensor)
        or hidden_states.ndim != 5
        or hidden_states.device.type != "tpu"
        or hidden_states.dtype != torch.bfloat16
    ):
        return
    rope_mod = getattr(model, "rope", None)
    cfg = getattr(model, "config", None)
    patch_size = getattr(cfg, "patch_size", None)
    if rope_mod is None or patch_size is None or len(patch_size) != 3:
        return
    p_t, p_h, p_w = patch_size
    _, _, num_frames, height, width = hidden_states.shape
    res = (num_frames // p_t, height // p_h, width // p_w)
    cache_key = (res, hidden_states.dtype, hidden_states.device)
    if (
        getattr(model, _ROPE_KEY_ATTR, None) == cache_key
        and getattr(model, "_cached_rope_resolution", None) == res
        and getattr(model, "_cached_rope_emb", None) is not None
    ):
        return

    from vllm_omni_torchtpu.rope import _repeat_pairs

    freqs_cos, freqs_sin = rope_mod(hidden_states)
    cos_half = freqs_cos[..., 0::2].to(hidden_states.dtype)
    sin_half = freqs_sin[..., 1::2].to(hidden_states.dtype)
    s_local = cos_half.shape[1]
    cos_3d = _repeat_pairs(
        cos_half.reshape(cos_half.shape[0], s_local, -1)
    ).contiguous()
    sin_3d = _repeat_pairs(
        sin_half.reshape(sin_half.shape[0], s_local, -1)
    ).contiguous()
    if hidden_states.device.type == "tpu":
        synchronize_tensors([cos_3d, sin_3d], wait=False)
    model._cached_rope_resolution = res
    model._hidden_states_shape = hidden_states.shape
    model._cached_rope_emb = (cos_3d, sin_3d)
    setattr(model, _ROPE_KEY_ATTR, cache_key)


def patch_wan_hlo_glue() -> None:
    """Install opt-in Wan2.2 DiT HLO glue cleanups and patch_embedding rewrite."""
    use_patch_embed = wan_patch_embed_opt_enabled()
    use_preexpand_rope = wan_preexpand_rope_enabled()
    if not (use_patch_embed or use_preexpand_rope):
        return

    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformer3DModel,
    )

    if not getattr(WanTransformer3DModel.forward, _PATCHED, False):
        orig_model_forward = WanTransformer3DModel.forward

        @functools.wraps(orig_model_forward)
        def _hlo_glue_model_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
            hidden_states = kwargs.get("hidden_states", args[0] if args else None)
            if (
                type(self) is WanTransformer3DModel
                and not self.training
                and not torch.compiler.is_compiling()
            ):
                if use_patch_embed:
                    _maybe_wrap_patch_embedding(self)
                if use_preexpand_rope:
                    _maybe_preexpand_rope(self, hidden_states)
            return orig_model_forward(self, *args, **kwargs)

        setattr(_hlo_glue_model_forward, _PATCHED, True)
        WanTransformer3DModel._tpu_orig_hlo_glue_forward = orig_model_forward
        WanTransformer3DModel.forward = _hlo_glue_model_forward  # type: ignore[method-assign]

    if not getattr(WanTransformer3DModel.load_weights, _PATCHED, False):
        orig_load_weights = WanTransformer3DModel.load_weights

        @functools.wraps(orig_load_weights)
        def _clearing_load_weights(self: Any, *args: Any, **kwargs: Any) -> Any:
            res = orig_load_weights(self, *args, **kwargs)
            _clear_hlo_glue_caches(self)
            return res

        setattr(_clearing_load_weights, _PATCHED, True)
        WanTransformer3DModel.load_weights = _clearing_load_weights  # type: ignore[method-assign]

    if not getattr(Wan22Pipeline.diffuse, _PATCHED, False):
        orig_diffuse = Wan22Pipeline.diffuse

        @functools.wraps(orig_diffuse)
        def _clearing_diffuse(self: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                return orig_diffuse(self, *args, **kwargs)
            finally:
                _clear_hlo_glue_caches(getattr(self, "transformer", None))
                _clear_hlo_glue_caches(getattr(self, "transformer_2", None))

        setattr(_clearing_diffuse, _PATCHED, True)
        Wan22Pipeline.diffuse = _clearing_diffuse  # type: ignore[method-assign]

    logger.info(
        "Applied TPU patch: Wan2.2 HLO glue (patch_embed=%s, preexpand_rope=%s).",
        use_patch_embed,
        use_preexpand_rope,
    )
