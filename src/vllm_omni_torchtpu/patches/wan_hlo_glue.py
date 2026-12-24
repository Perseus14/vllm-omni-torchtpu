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
"""Opt-in Wan2.2 DiT sharded patch_embedding + RoPE resolution cache fix.

Ported from upstream PR #54 by Jitendra Jalwaniya.

Enabled via ``VLLM_OMNI_TPU_WAN_HLO_GLUE=1`` (default OFF):
1. Defers ``WanTransformer3DModel.patch_embedding`` (``kt=1``, zero padding,
   unit dilation, ``stride == (1, kh, kw)``) to ``SequenceParallelSplitHook``
   so each SP rank runs ``Conv3d`` only on the latent frames overlapping its
   ``[g_start, g_end)`` shard (~5-6 frames instead of all 21 on Wan2.2 720p),
   eliminating full-volume SparseCore reformatting while remaining 0-ULP
   bit-exact.
2. Fixes upstream ``WanTransformer3DModel.forward`` leaving
   ``_cached_rope_resolution`` unset (so ``self.rope(hidden_states)`` is
   computed once per resolution/dtype/device and flushed non-blockingly on TPU
   instead of recomputed on every denoising step).
"""

from __future__ import annotations

import contextvars
import dataclasses
import functools
from typing import Any

import torch
from torch import nn
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

WAN_HLO_GLUE_ENV = "VLLM_OMNI_TPU_WAN_HLO_GLUE"
_PATCHED = "_tpu_wan_hlo_glue_patched"
_SP_SHARD_PATCHED = "_tpu_wan_hlo_glue_sp_shard_patched"
_ROPE_META_ATTR = "_tpu_rope_cache_meta"


@dataclasses.dataclass(slots=True)
class _PendingPatchEmbed:
    x: torch.Tensor
    orig_conv_forward: Any
    batch: int
    total_tokens: int
    out_channels: int
    tokens_per_frame: int


_DEFER_MODEL: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "_tpu_wan_hlo_glue_defer_model", default=None
)
_PENDING_PATCH_EMBED: contextvars.ContextVar[_PendingPatchEmbed | None] = (
    contextvars.ContextVar("_tpu_wan_hlo_glue_pending_patch_embed", default=None)
)


def wan_hlo_glue_enabled() -> bool:
    return env_bool(WAN_HLO_GLUE_ENV, False)()


def _clear_rope_cache(model: Any) -> None:
    if model is None:
        return
    if hasattr(model, _ROPE_META_ATTR):
        setattr(model, _ROPE_META_ATTR, None)
    if getattr(model, "_cached_rope_resolution", None) is not None:
        model._cached_rope_resolution = None
    if getattr(model, "_cached_rope_emb", None) is not None:
        model._cached_rope_emb = None


def _is_patch_conv3d(conv: Any) -> bool:
    if isinstance(conv, nn.Conv3d):
        return True
    return getattr(conv, "num_dim", None) == 3 and all(
        hasattr(conv, a)
        for a in (
            "in_channels",
            "out_channels",
            "kernel_size",
            "stride",
            "padding",
            "dilation",
            "groups",
        )
    )


def _can_slice_patch_embed_frames(
    conv: Any, x: torch.Tensor, *, require_tpu: bool = True
) -> bool:
    if not _is_patch_conv3d(conv):
        return False
    if require_tpu and x.device.type != "tpu":
        return False
    if x.ndim != 5 or conv.training or torch.compiler.is_compiling():
        return False
    if conv.groups != 1 or conv.padding != (0, 0, 0) or conv.dilation != (1, 1, 1):
        return False
    kt, kh, kw = conv.kernel_size
    if kt != 1 or tuple(conv.stride) != (1, kh, kw):
        return False
    if kh <= 0 or kw <= 0 or conv.out_channels <= 1:
        return False
    return (
        x.shape[1] == conv.in_channels and x.shape[3] % kh == 0 and x.shape[4] % kw == 0
    )


def _compute_sp_patch_slice_params(total_tokens: int) -> tuple[int, int] | None:
    """Return ``(g_start, g_end)`` for global ``total_tokens`` if evenly sharded."""
    from vllm_omni.diffusion.distributed.parallel_state import (
        get_ring_parallel_rank,
        get_ring_parallel_world_size,
        get_sequence_parallel_world_size,
        get_ulysses_parallel_rank,
        get_ulysses_parallel_world_size,
    )
    from vllm_omni.diffusion.forward_context import is_forward_context_available

    if not is_forward_context_available():
        return None
    world_size = get_sequence_parallel_world_size()
    ring_size = get_ring_parallel_world_size()
    uly_size = get_ulysses_parallel_world_size()
    if (
        world_size <= 1
        or ring_size <= 0
        or uly_size <= 0
        or world_size != ring_size * uly_size
        or total_tokens % world_size != 0
    ):
        return None

    ring_real = total_tokens // ring_size
    uly_len = ring_real // uly_size
    g_start = (
        get_ring_parallel_rank() * ring_real + get_ulysses_parallel_rank() * uly_len
    )
    return g_start, g_start + uly_len


def _has_sp_split_hook(model: Any) -> bool:
    from vllm_omni.diffusion.hooks import sequence_parallel as sp_hooks

    if not getattr(
        sp_hooks.SequenceParallelSplitHook._shard_with_auto_pad,
        _SP_SHARD_PATCHED,
        False,
    ):
        return False
    sp_point = getattr(model, "_sp_shard_point", None)
    hooks = getattr(getattr(sp_point, "_hook_registry", None), "_hooks", None)
    return isinstance(hooks, dict) and any(
        isinstance(h, sp_hooks.SequenceParallelSplitHook) for h in hooks.values()
    )


def _patch_sp_split_hook() -> None:
    from vllm_omni.diffusion.hooks import sequence_parallel as sp_hooks

    split_cls = sp_hooks.SequenceParallelSplitHook
    orig_shard = split_cls._shard_with_auto_pad
    if getattr(orig_shard, _SP_SHARD_PATCHED, False):
        return

    def _hlo_glue_shard_with_auto_pad(
        self: Any, x: torch.Tensor, dim: int, shard_group: str | None
    ) -> torch.Tensor:
        pending = _PENDING_PATCH_EMBED.get()
        if (
            pending is not None
            and dim == 1
            and x.ndim == 3
            and x.shape == (pending.batch, pending.total_tokens, 1)
        ):
            _PENDING_PATCH_EMBED.set(None)
            bounds = (
                _compute_sp_patch_slice_params(pending.total_tokens)
                if shard_group is None
                else None
            )
            if bounds is None:
                full = pending.orig_conv_forward(pending.x).flatten(2).transpose(1, 2)
                return orig_shard(self, full, dim, shard_group)

            g_start, g_end = bounds
            tpf = pending.tokens_per_frame
            f0 = g_start // tpf
            f1 = (g_end + tpf - 1) // tpf
            loc0 = g_start - f0 * tpf
            loc1 = loc0 + (g_end - g_start)
            sub = pending.x[:, :, f0:f1, :, :].contiguous()
            tokens = pending.orig_conv_forward(sub).flatten(2).transpose(1, 2)
            # Clone so LazyTensor/XLA receives a zero-offset standalone buffer
            # instead of a sliced multi-frame backing tensor.
            return tokens[:, loc0:loc1, :].clone(memory_format=torch.contiguous_format)
        return orig_shard(self, x, dim, shard_group)

    setattr(_hlo_glue_shard_with_auto_pad, _SP_SHARD_PATCHED, True)
    split_cls._tpu_hlo_glue_orig_shard = orig_shard
    split_cls._shard_with_auto_pad = _hlo_glue_shard_with_auto_pad


def _maybe_wrap_patch_embedding(model: Any) -> None:
    conv = getattr(model, "patch_embedding", None)
    if (
        conv is None
        or getattr(conv.forward, _PATCHED, False)
        or not _is_patch_conv3d(conv)
    ):
        return
    orig_conv_forward = conv.forward

    @functools.wraps(orig_conv_forward)
    def _deferred_patch_forward(x: torch.Tensor) -> torch.Tensor:
        if (
            _DEFER_MODEL.get() is model
            and _can_slice_patch_embed_frames(conv, x)
            and _has_sp_split_hook(model)
        ):
            _, kh, kw = conv.kernel_size
            b_sz, _, f_dim, h_dim, w_dim = x.shape
            h_out, w_out = h_dim // kh, w_dim // kw
            tpf = h_out * w_out
            total_tokens = f_dim * tpf
            if _compute_sp_patch_slice_params(total_tokens) is not None:
                _PENDING_PATCH_EMBED.set(
                    _PendingPatchEmbed(
                        x=x,
                        orig_conv_forward=orig_conv_forward,
                        batch=b_sz,
                        total_tokens=total_tokens,
                        out_channels=conv.out_channels,
                        tokens_per_frame=tpf,
                    )
                )
                return x.new_empty((b_sz, 1, f_dim, h_out, w_out))
        return orig_conv_forward(x)

    setattr(_deferred_patch_forward, _PATCHED, True)
    conv._tpu_orig_hlo_glue_forward = orig_conv_forward
    conv.forward = _deferred_patch_forward


def _rope_resolution(model: Any, hidden_states: Any) -> tuple[int, int, int] | None:
    if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 5:
        return None
    patch_size = getattr(getattr(model, "config", None), "patch_size", None)
    if patch_size is None or len(patch_size) != 3:
        return None
    p_t, p_h, p_w = int(patch_size[0]), int(patch_size[1]), int(patch_size[2])
    if p_t <= 0 or p_h <= 0 or p_w <= 0:
        return None
    return (
        hidden_states.shape[2] // p_t,
        hidden_states.shape[3] // p_h,
        hidden_states.shape[4] // p_w,
    )


def patch_wan_hlo_glue() -> None:
    """Install opt-in Wan2.2 sharded patch_embedding and RoPE cache fix."""
    if not wan_hlo_glue_enabled():
        return

    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformer3DModel,
    )

    _patch_sp_split_hook()

    if not getattr(WanTransformer3DModel.forward, _PATCHED, False):
        orig_model_forward = WanTransformer3DModel.forward

        @functools.wraps(orig_model_forward)
        def _hlo_glue_model_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
            hidden_states = kwargs.get("hidden_states", args[0] if args else None)
            defer = False
            rope_meta: tuple[Any, ...] | None = None
            rope_hit = False
            if (
                type(self) is WanTransformer3DModel
                and not self.training
                and not torch.compiler.is_compiling()
            ):
                _maybe_wrap_patch_embedding(self)
                defer = True
                res = _rope_resolution(self, hidden_states)
                if res is not None:
                    rope_meta = (res, hidden_states.dtype, str(hidden_states.device))
                    prev_meta = getattr(self, _ROPE_META_ATTR, None)
                    if prev_meta is not None and prev_meta != rope_meta:
                        self._cached_rope_resolution = None
                        self._cached_rope_emb = None
                    rope_hit = (
                        getattr(self, "_cached_rope_resolution", None) == res
                        and getattr(self, "_cached_rope_emb", None) is not None
                    )

            if not defer:
                out = orig_model_forward(self, *args, **kwargs)
            else:
                tok_model = _DEFER_MODEL.set(self)
                tok_pending = _PENDING_PATCH_EMBED.set(None)
                try:
                    out = orig_model_forward(self, *args, **kwargs)
                finally:
                    _PENDING_PATCH_EMBED.reset(tok_pending)
                    _DEFER_MODEL.reset(tok_model)

            if rope_meta is not None and not rope_hit:
                emb = getattr(self, "_cached_rope_emb", None)
                if emb is not None:
                    self._cached_rope_resolution = rope_meta[0]
                    setattr(self, _ROPE_META_ATTR, rope_meta)
                    to_sync = [
                        t
                        for t in emb
                        if isinstance(t, torch.Tensor) and t.device.type == "tpu"
                    ]
                    if to_sync:
                        synchronize_tensors(to_sync, wait=False)
            return out

        setattr(_hlo_glue_model_forward, _PATCHED, True)
        WanTransformer3DModel._tpu_orig_hlo_glue_forward = orig_model_forward
        WanTransformer3DModel.forward = _hlo_glue_model_forward  # type: ignore[method-assign]

    if not getattr(WanTransformer3DModel.load_weights, _PATCHED, False):
        orig_load_weights = WanTransformer3DModel.load_weights

        @functools.wraps(orig_load_weights)
        def _clearing_load_weights(self: Any, *args: Any, **kwargs: Any) -> Any:
            res = orig_load_weights(self, *args, **kwargs)
            _clear_rope_cache(self)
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
                _clear_rope_cache(getattr(self, "transformer", None))
                _clear_rope_cache(getattr(self, "transformer_2", None))

        setattr(_clearing_diffuse, _PATCHED, True)
        Wan22Pipeline.diffuse = _clearing_diffuse  # type: ignore[method-assign]

    logger.info(
        "Applied TPU patch: %s (sharded patch_embedding + RoPE resolution cache).",
        WAN_HLO_GLUE_ENV,
    )
