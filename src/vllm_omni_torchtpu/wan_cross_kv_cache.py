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
"""Opt-in exact cross-attention text K/V precompute cache for Wan2.2 T2V.

Across all denoising steps of a Wan2.2 T2V request, ``encoder_hidden_states``
(prompt / negative prompt embeddings) is constant, yet every step recomputes
``condition_embedder.text_embedder`` and per-block ``attn2.to_k`` /
``attn2.norm_k`` / ``attn2.to_v``.

When ``VLLM_OMNI_TPU_WAN_CACHE_CROSS_ATTN_KV=1`` (default off):
- On the first step of an expert for a given ``encoder_hidden_states`` tensor,
  ``text_embedder`` and all blocks' ``attn2`` ``(k, v)`` tensors are computed
  once (using the exact same modules and ``H-W5`` norm patches if active),
  flushed once non-blockingly on TPU, and cached on the transformer instance.
- Subsequent steps of the same generation reuse the exact cached ``(k, v)``
  tensors while keeping every block graph identical across steps 0..N-1.
- Switching from ``transformer`` to ``transformer_2`` clears the first
  expert's cache (~405 MiB peak across 40 blocks), and exiting
  ``Wan22Pipeline.diffuse`` or reloading weights clears all cached tensors.
"""

from __future__ import annotations

import functools
import os
import threading
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

WAN_CACHE_CROSS_ATTN_KV_ENV = "VLLM_OMNI_TPU_WAN_CACHE_CROSS_ATTN_KV"
_PATCHED = "_tpu_wan_cross_kv_cache_patched"
_CACHE_ATTR = "_tpu_cross_kv_cache"
_MAX_CACHE_ENTRIES = 2  # Sequential CFG holds at most pos + neg prompts.


def wan_cross_kv_cache_enabled() -> bool:
    return os.environ.get(WAN_CACHE_CROSS_ATTN_KV_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


@dataclass(frozen=True)
class _CacheEntry:
    ref: weakref.ref[torch.Tensor]
    version: int
    meta: tuple[torch.Size, torch.dtype, torch.device]
    embedded_text: torch.Tensor
    kv_by_attn: dict[int, tuple[torch.Tensor, torch.Tensor]]
    kv_hm_by_attn: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class _ActiveCrossKVContext:
    text_embedder_id: int
    raw_text: torch.Tensor
    embedded_text: torch.Tensor
    kv_by_attn: dict[int, tuple[torch.Tensor, torch.Tensor]]
    kv_hm_by_attn: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict
    )


_ACTIVE_STATE = threading.local()


@contextmanager
def _activate_cross_kv(ctx: _ActiveCrossKVContext | None):
    prev = getattr(_ACTIVE_STATE, "current", None)
    _ACTIVE_STATE.current = ctx
    try:
        yield
    finally:
        _ACTIVE_STATE.current = prev


def clear_wan_cross_kv_cache(model: Any) -> None:
    """Clear any cached cross-attention K/V tensors on ``model``."""
    cache = getattr(model, _CACHE_ATTR, None)
    if isinstance(cache, OrderedDict):
        cache.clear()


def _extract_transformer_inputs(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[torch.Tensor | None, Any]:
    raw_enc = kwargs.get(
        "encoder_hidden_states", args[2] if len(args) >= 3 else None
    )
    raw_img = kwargs.get(
        "encoder_hidden_states_image", args[3] if len(args) >= 4 else None
    )
    return raw_enc if isinstance(raw_enc, torch.Tensor) else None, raw_img


def _precompute_cross_kv(
    model: Any,
    raw_encoder_hidden_states: torch.Tensor,
) -> tuple[
    torch.Tensor,
    dict[int, tuple[torch.Tensor, torch.Tensor]],
    dict[int, tuple[torch.Tensor, torch.Tensor]],
]:
    from vllm_omni_torchtpu.wan_fused_cross_attn import (
        is_wan_fused_cross_attn_enabled,
    )

    embedded = model.condition_embedder.text_embedder(raw_encoder_hidden_states)
    kv_by_attn: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    kv_hm_by_attn: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    precompute_hm = (
        is_wan_fused_cross_attn_enabled()
        and raw_encoder_hidden_states.device.type == "tpu"
    )
    blocks = getattr(model, "blocks", ())
    start = getattr(model, "start_layer", 0)
    end = getattr(model, "end_layer", len(blocks))
    for blk in blocks[start:end]:
        attn2 = getattr(blk, "attn2", None)
        if attn2 is None or getattr(attn2, "add_k_proj", None) is not None:
            continue
        k = attn2.to_k(embedded)
        v = attn2.to_v(embedded)
        k = attn2.norm_k(k)
        k = k.unflatten(2, (attn2.num_heads, attn2.head_dim))
        v = v.unflatten(2, (attn2.num_heads, attn2.head_dim))
        kv_by_attn[id(attn2)] = (k, v)
        if (
            precompute_hm
            and k.dtype == torch.bfloat16
            and v.dtype == torch.bfloat16
            and 8 <= k.shape[1] <= 512
            and k.shape[1] % 8 == 0
            and k.shape[3] == 128
        ):
            kv_hm_by_attn[id(attn2)] = (
                k.permute(0, 2, 1, 3).contiguous(),
                v.permute(0, 2, 1, 3).contiguous(),
            )
    if raw_encoder_hidden_states.device.type == "tpu" and kv_by_attn:
        to_sync = [embedded]
        for k, v in kv_by_attn.values():
            to_sync.append(k)
            to_sync.append(v)
        for k_hm, v_hm in kv_hm_by_attn.values():
            to_sync.append(k_hm)
            to_sync.append(v_hm)
        synchronize_tensors(to_sync, wait=False)
    return embedded, kv_by_attn, kv_hm_by_attn


def _get_or_compute_entry(
    model: Any,
    raw_encoder_hidden_states: torch.Tensor,
) -> _CacheEntry:
    cache: OrderedDict[int, _CacheEntry] | None = getattr(model, _CACHE_ATTR, None)
    if cache is None:
        cache = OrderedDict()
        setattr(model, _CACHE_ATTR, cache)
    key = id(raw_encoder_hidden_states)
    # Inference tensors (used by DiffusionWorker) do not track _version counters;
    # encoder_hidden_states is read-only across diffuse() steps and cleared on exit.
    version = (
        -1
        if raw_encoder_hidden_states.is_inference()
        else int(getattr(raw_encoder_hidden_states, "_version", 0))
    )
    meta = (
        raw_encoder_hidden_states.shape,
        raw_encoder_hidden_states.dtype,
        raw_encoder_hidden_states.device,
    )
    entry = cache.get(key)
    if (
        entry is not None
        and entry.ref() is raw_encoder_hidden_states
        and entry.version == version
        and entry.meta == meta
    ):
        cache.move_to_end(key)
        return entry
    embedded, kv_by_attn, kv_hm_by_attn = _precompute_cross_kv(
        model, raw_encoder_hidden_states
    )
    entry = _CacheEntry(
        ref=weakref.ref(raw_encoder_hidden_states),
        version=version,
        meta=meta,
        embedded_text=embedded,
        kv_by_attn=kv_by_attn,
        kv_hm_by_attn=kv_hm_by_attn,
    )
    cache[key] = entry
    cache.move_to_end(key)
    while len(cache) > _MAX_CACHE_ENTRIES:
        cache.popitem(last=False)
    return entry


def patch_wan_cross_attn_kv_cache() -> None:
    """Install the opt-in exact cross-attention text KV cache for Wan2.2."""
    if not wan_cross_kv_cache_enabled():
        return

    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanCrossAttention,
        WanTimeTextImageEmbedding,
        WanTransformer3DModel,
    )

    if not getattr(WanTimeTextImageEmbedding.forward, _PATCHED, False):
        orig_embed_forward = WanTimeTextImageEmbedding.forward

        @functools.wraps(orig_embed_forward)
        def _cached_embed_forward(
            self: Any,
            timestep: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            encoder_hidden_states_image: torch.Tensor | None = None,
            timestep_seq_len: int | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
            ctx: _ActiveCrossKVContext | None = getattr(_ACTIVE_STATE, "current", None)
            if (
                ctx is None
                or encoder_hidden_states_image is not None
                or id(self.text_embedder) != ctx.text_embedder_id
                or encoder_hidden_states is not ctx.raw_text
            ):
                return orig_embed_forward(
                    self,
                    timestep,
                    encoder_hidden_states,
                    encoder_hidden_states_image=encoder_hidden_states_image,
                    timestep_seq_len=timestep_seq_len,
                )
            timestep = self.timesteps_proj(timestep)
            if timestep_seq_len is not None:
                timestep = timestep.unflatten(0, (-1, timestep_seq_len))
            time_embedder_dtype = next(iter(self.time_embedder.parameters())).dtype
            if (
                timestep.dtype != time_embedder_dtype
                and time_embedder_dtype != torch.int8
            ):
                timestep = timestep.to(time_embedder_dtype)
            temb = self.time_embedder(timestep).type_as(encoder_hidden_states)
            timestep_proj = self.time_proj(self.act_fn(temb))
            return temb, timestep_proj, ctx.embedded_text, None

        setattr(_cached_embed_forward, _PATCHED, True)
        WanTimeTextImageEmbedding.forward = _cached_embed_forward  # type: ignore[method-assign]

    if not getattr(WanCrossAttention.forward, _PATCHED, False):
        orig_cross_forward = WanCrossAttention.forward

        @functools.wraps(orig_cross_forward)
        def _cached_cross_attn_forward(
            self: Any,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            attn_metadata: Any = None,
        ) -> torch.Tensor:
            ctx: _ActiveCrossKVContext | None = getattr(_ACTIVE_STATE, "current", None)
            if (
                ctx is None
                or self.add_k_proj is not None
                or encoder_hidden_states is not ctx.embedded_text
            ):
                return orig_cross_forward(
                    self, hidden_states, encoder_hidden_states, attn_metadata
                )
            kv = ctx.kv_by_attn.get(id(self))
            if kv is None:
                return orig_cross_forward(
                    self, hidden_states, encoder_hidden_states, attn_metadata
                )
            from vllm_omni_torchtpu.wan_fused_cross_attn import (
                maybe_run_fused_wan_cross_attn_with_kv,
            )

            key, value = kv
            kv_hm = ctx.kv_hm_by_attn.get(id(self))
            fused_key, fused_val = kv_hm if kv_hm is not None else (key, value)
            fused_out = maybe_run_fused_wan_cross_attn_with_kv(
                self,
                hidden_states,
                fused_key,
                fused_val,
                attn_metadata,
                kv_head_major=kv_hm is not None,
            )
            if fused_out is not None:
                return fused_out
            query = self.to_q(hidden_states)
            query = self.norm_q(query)
            query = query.unflatten(2, (self.num_heads, self.head_dim))
            hidden_states = self.attn(query, key, value, attn_metadata)
            hidden_states = hidden_states.flatten(2, 3)
            hidden_states = hidden_states.type_as(query)
            hidden_states = self.to_out(hidden_states)
            hidden_states = self.dropout(hidden_states)
            return hidden_states

        setattr(_cached_cross_attn_forward, _PATCHED, True)
        WanCrossAttention.forward = _cached_cross_attn_forward  # type: ignore[method-assign]

    if not getattr(WanTransformer3DModel.forward, _PATCHED, False):
        orig_model_forward = WanTransformer3DModel.forward

        @functools.wraps(orig_model_forward)
        def _cached_model_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
            raw_enc, raw_img = _extract_transformer_inputs(args, kwargs)
            embedder = getattr(self, "condition_embedder", None)
            if (
                type(self) is not WanTransformer3DModel
                or self.training
                or torch.compiler.is_compiling()
                or raw_enc is None
                or raw_enc.ndim != 3
                or raw_img is not None
                or type(embedder) is not WanTimeTextImageEmbedding
                or getattr(embedder, "text_embedder", None) is None
            ):
                return orig_model_forward(self, *args, **kwargs)
            entry = _get_or_compute_entry(self, raw_enc)
            ctx = _ActiveCrossKVContext(
                text_embedder_id=id(embedder.text_embedder),
                raw_text=raw_enc,
                embedded_text=entry.embedded_text,
                kv_by_attn=entry.kv_by_attn,
                kv_hm_by_attn=entry.kv_hm_by_attn,
            )
            with _activate_cross_kv(ctx):
                return orig_model_forward(self, *args, **kwargs)

        setattr(_cached_model_forward, _PATCHED, True)
        WanTransformer3DModel.forward = _cached_model_forward  # type: ignore[method-assign]

    if not getattr(WanTransformer3DModel.load_weights, _PATCHED, False):
        orig_load_weights = WanTransformer3DModel.load_weights

        @functools.wraps(orig_load_weights)
        def _clearing_load_weights(self: Any, *args: Any, **kwargs: Any) -> Any:
            res = orig_load_weights(self, *args, **kwargs)
            clear_wan_cross_kv_cache(self)
            return res

        setattr(_clearing_load_weights, _PATCHED, True)
        WanTransformer3DModel.load_weights = _clearing_load_weights  # type: ignore[method-assign]

    if not getattr(Wan22Pipeline.predict_noise, _PATCHED, False):
        orig_predict_noise = Wan22Pipeline.predict_noise

        @functools.wraps(orig_predict_noise)
        def _clearing_predict_noise(
            self: Any, current_model: Any = None, **kwargs: Any
        ) -> Any:
            t1 = getattr(self, "transformer", None)
            t2 = getattr(self, "transformer_2", None)
            if t1 is not None and current_model is t2 and t1 is not t2:
                clear_wan_cross_kv_cache(t1)
            return orig_predict_noise(self, current_model=current_model, **kwargs)

        setattr(_clearing_predict_noise, _PATCHED, True)
        Wan22Pipeline.predict_noise = _clearing_predict_noise  # type: ignore[method-assign]

    if not getattr(Wan22Pipeline.diffuse, _PATCHED, False):
        orig_diffuse = Wan22Pipeline.diffuse

        @functools.wraps(orig_diffuse)
        def _clearing_diffuse(self: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                return orig_diffuse(self, *args, **kwargs)
            finally:
                clear_wan_cross_kv_cache(getattr(self, "transformer", None))
                clear_wan_cross_kv_cache(getattr(self, "transformer_2", None))

        setattr(_clearing_diffuse, _PATCHED, True)
        Wan22Pipeline.diffuse = _clearing_diffuse  # type: ignore[method-assign]

    logger.info(
        "Applied TPU patch: %s (cross-attn text KV cache).",
        WAN_CACHE_CROSS_ATTN_KV_ENV,
    )
