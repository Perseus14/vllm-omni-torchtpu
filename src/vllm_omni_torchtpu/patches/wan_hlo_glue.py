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
   ``[g_start, g_end)`` shard (at most 6 of 21 frames at SP=4 on Wan2.2
   720p), eliminating full-volume SparseCore reformatting. The shard matches
   upstream ``sp_shard`` (``chunk(sp_world_size)[sp_rank]``) and is only
   taken when the token count divides evenly (no auto-pad). Per-frame
   slicing is exact on CPU (see tests); on TPU v7x the Wan2.2 720p video is
   byte-identical to the flag-off run.
2. Fixes upstream ``WanTransformer3DModel.forward`` (vllm-omni 0.34.0) never
   assigning ``_cached_rope_resolution``, which makes its RoPE cache miss on
   every step. ``self.rope(hidden_states)`` is now computed once per
   ``(resolution, dtype, device)`` and flushed non-blockingly on TPU.
"""

from __future__ import annotations

import contextvars
import dataclasses
import functools
from typing import Any, NamedTuple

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
    tokens_per_frame: int


class _SpShardBounds(NamedTuple):
    g_start: int
    g_end: int


_engaged_logged = False


_DEFER_MODEL: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "_tpu_wan_hlo_glue_defer_model", default=None
)
_PENDING_PATCH_EMBED: contextvars.ContextVar[_PendingPatchEmbed | None] = (
    contextvars.ContextVar("_tpu_wan_hlo_glue_pending_patch_embed", default=None)
)


def wan_hlo_glue_enabled() -> bool:
    return env_bool(WAN_HLO_GLUE_ENV, False)()


def _clear_rope_cache(model: Any) -> None:
    # ``None`` is legitimate: Wan22Pipeline sets ``transformer_2 = None`` for
    # single-expert checkpoints. Otherwise the upstream attributes must exist.
    if model is None:
        return
    setattr(model, _ROPE_META_ATTR, None)
    model._cached_rope_resolution = None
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


def _compute_sp_patch_slice_params(total_tokens: int) -> _SpShardBounds | None:
    """Global token range of this rank's shard, or None if not evenly sharded.

    Mirrors ``SequenceParallelSplitHook._shard_with_auto_pad`` with no padding,
    which calls ``sp_shard`` = ``x.chunk(sp_world_size, dim)[sp_rank]``. Using
    the SP group rank (not ring/ulysses ranks) keeps this correct for every
    group layout (``use_ulysses_low`` either way, Ulysses x AllGather-KV).
    """
    from vllm_omni.diffusion.distributed.parallel_state import (
        get_sequence_parallel_rank,
        get_sequence_parallel_world_size,
    )
    from vllm_omni.diffusion.forward_context import is_forward_context_available

    if not is_forward_context_available():
        return None
    world_size = get_sequence_parallel_world_size()
    if world_size <= 1 or total_tokens % world_size != 0:
        return None
    shard_len = total_tokens // world_size
    g_start = get_sequence_parallel_rank() * shard_len
    return _SpShardBounds(g_start, g_start + shard_len)


def _sp_shard_point_routes_to_hook(model: Any) -> bool:
    """Whether ``model._sp_shard_point`` will call the patched shard hook.

    The deferred patch_embedding returns an uninitialized placeholder, so it
    is only safe when the ``_sp_shard_point`` split hook is guaranteed to
    reach ``_shard_with_auto_pad`` with ``shard_group=None`` (upstream 0.34.0:
    ``SequenceParallelInput(split_dim=1, expected_dims=3, split_output=True,
    auto_pad=True)``).
    """
    from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelInput
    from vllm_omni.diffusion.hooks import sequence_parallel as sp_hooks

    split_cls = sp_hooks.SequenceParallelSplitHook
    if not getattr(split_cls._shard_with_auto_pad, _SP_SHARD_PATCHED, False):
        return False
    # No registry simply means SP hooks were not applied (SP off).
    registry = getattr(model._sp_shard_point, "_hook_registry", None)
    if registry is None:
        return False
    hook = registry.get_hook(sp_hooks._SP_INPUT_HOOK_TEMPLATE.format("_sp_shard_point"))
    if not isinstance(hook, split_cls):
        return False
    spec = hook.metadata.get(0)
    return (
        isinstance(spec, SequenceParallelInput)
        and spec.split_dim == 1
        and spec.expected_dims == 3
        and spec.split_output
        and spec.auto_pad
        and spec.shard_group is None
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
            # No chunk() call in this path, so check the range explicitly.
            if not 0 <= g_start < g_end <= pending.total_tokens:
                raise RuntimeError(
                    f"{WAN_HLO_GLUE_ENV}: SP shard [{g_start}, {g_end}) outside "
                    f"[0, {pending.total_tokens})."
                )
            tpf = pending.tokens_per_frame
            f0 = g_start // tpf
            f1 = (g_end + tpf - 1) // tpf
            loc0 = g_start - f0 * tpf
            loc1 = loc0 + (g_end - g_start)
            sub = pending.x[:, :, f0:f1, :, :]
            tokens = pending.orig_conv_forward(sub).flatten(2).transpose(1, 2)
            # Return the view, as upstream ``sp_shard`` does. A ``.clone()``
            # here materializes the bf16 shard as its own buffer, which on v7x
            # cost ~15 ms per DiT forward and changed the output bits.
            return tokens[:, loc0:loc1, :]
        return orig_shard(self, x, dim, shard_group)

    setattr(_hlo_glue_shard_with_auto_pad, _SP_SHARD_PATCHED, True)
    split_cls._tpu_hlo_glue_orig_shard = orig_shard
    split_cls._shard_with_auto_pad = _hlo_glue_shard_with_auto_pad


def _maybe_wrap_patch_embedding(model: Any) -> None:
    # Non-first PP stages hold a PPMissingLayer, which _is_patch_conv3d rejects.
    conv = model.patch_embedding
    if getattr(conv.forward, _PATCHED, False) or not _is_patch_conv3d(conv):
        return
    orig_conv_forward = conv.forward

    @functools.wraps(orig_conv_forward)
    def _deferred_patch_forward(x: torch.Tensor) -> torch.Tensor:
        if (
            _DEFER_MODEL.get() is model
            and _can_slice_patch_embed_frames(conv, x)
            and _sp_shard_point_routes_to_hook(model)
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
                        tokens_per_frame=tpf,
                    )
                )
                global _engaged_logged
                if not _engaged_logged:
                    _engaged_logged = True
                    logger.info(
                        "%s: deferring Wan patch_embedding to the SP split hook "
                        "(%d frames, %d tokens/frame).",
                        WAN_HLO_GLUE_ENV,
                        f_dim,
                        tpf,
                    )
                # Placeholder only; must be replaced by the SP split hook.
                return x.new_empty((b_sz, 1, f_dim, h_out, w_out))
        return orig_conv_forward(x)

    setattr(_deferred_patch_forward, _PATCHED, True)
    conv._tpu_orig_hlo_glue_forward = orig_conv_forward
    conv.forward = _deferred_patch_forward


def _rope_resolution(model: Any, hidden_states: Any) -> tuple[int, int, int] | None:
    if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 5:
        return None
    # Same access as upstream WanTransformer3DModel.forward.
    p_t, p_h, p_w = (int(p) for p in model.config.patch_size)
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
                    unconsumed = _PENDING_PATCH_EMBED.get() is not None
                finally:
                    _PENDING_PATCH_EMBED.reset(tok_pending)
                    _DEFER_MODEL.reset(tok_model)
                if unconsumed:
                    # The placeholder patch_embedding output reached the
                    # blocks, so ``out`` is garbage. Fail instead of returning it.
                    raise RuntimeError(
                        f"{WAN_HLO_GLUE_ENV}: deferred patch_embedding was never "
                        "consumed by SequenceParallelSplitHook; the upstream "
                        "_sp_shard_point path changed. Unset the env var."
                    )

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
                _clear_rope_cache(self.transformer)
                _clear_rope_cache(self.transformer_2)

        setattr(_clearing_diffuse, _PATCHED, True)
        Wan22Pipeline.diffuse = _clearing_diffuse  # type: ignore[method-assign]

    logger.info(
        "Applied TPU patch: %s (sharded patch_embedding + RoPE resolution cache).",
        WAN_HLO_GLUE_ENV,
    )
