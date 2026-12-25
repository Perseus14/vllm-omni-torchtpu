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
"""Opt-in exact cross-attention text K/V precompute cache for Wan2.2 T2V and I2V.

Ported from upstream PR #54 by Jitendra Jalwaniya.

Across all denoising steps of a Wan2.2 T2V or I2V-A14B request,
``encoder_hidden_states`` (prompt / negative prompt embeddings) is constant,
yet every step recomputes ``condition_embedder.text_embedder`` and per-block
``attn2.to_k`` / ``attn2.norm_k`` / ``attn2.to_v``.

When ``VLLM_OMNI_TPU_WAN_CACHE_CROSS_ATTN_KV=1`` (default off):
- On the first step of an expert for a given ``encoder_hidden_states`` tensor
  (with ``encoder_hidden_states_image is None``), ``text_embedder`` and all
  blocks' ``attn2`` ``(k, v)`` tensors are computed once, flushed
  non-blockingly on TPU, and cached on the transformer instance.
- Subsequent steps reuse the exact cached ``(k, v)`` tensors while keeping
  every block graph identical across steps.
- Switching between ``transformer`` and ``transformer_2`` clears the inactive
  expert's cache, and exiting ``diffuse`` on ``Wan22Pipeline`` /
  ``Wan22I2VPipeline`` (and sibling/subclass Wan pipelines) or reloading
  weights clears all cached tensors.

Scope and limits:
- Only exact ``WanTransformer3DModel`` instances are cached. Subclasses such as
  VACE's ``WanVACETransformer3DModel`` always run the stock path (the VACE
  pipeline only gets the clearing hooks).
- The cache is keyed on the ``encoder_hidden_states`` tensor object. Upstream
  CFG batching (``enable_cfg_batching``) passes a fresh ``torch.cat`` of the
  positive and negative prompts every step, so every step misses; entries
  whose tensor has been freed are dropped before each lookup so freed prompts
  do not pin their K/V.
- Under ``torch.compile`` tracing of the whole transformer
  (``VLLM_OMNI_COMPILE=full``) the cache is bypassed.
"""

from __future__ import annotations

import functools
import importlib
import threading
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

WAN_CACHE_CROSS_ATTN_KV_ENV = "VLLM_OMNI_TPU_WAN_CACHE_CROSS_ATTN_KV"
_PATCHED = "_tpu_wan_cross_kv_cache_patched"
_CACHE_ATTR = "_tpu_cross_kv_cache"
_DEAD_STREAK_ATTR = "_tpu_cross_kv_dead_streak"
_BYPASS_ATTR = "_tpu_cross_kv_ephemeral_bypass"
_MAX_CACHE_ENTRIES = 2  # Sequential CFG holds at most pos + neg prompts.
_EPHEMERAL_DEAD_STREAK_LIMIT = 2


def wan_cross_kv_cache_enabled() -> bool:
    return env_bool(WAN_CACHE_CROSS_ATTN_KV_ENV, False)()


@dataclass(frozen=True)
class _CacheEntry:
    ref: weakref.ref[torch.Tensor]
    version: int
    meta: tuple[torch.Size, torch.dtype, torch.device]
    embedded_text: torch.Tensor
    kv_by_attn: dict[int, tuple[torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class _ActiveCrossKVContext:
    text_embedder_id: int
    raw_text: torch.Tensor
    embedded_text: torch.Tensor
    kv_by_attn: dict[int, tuple[torch.Tensor, torch.Tensor]]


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
    if model is not None:
        if hasattr(model, _DEAD_STREAK_ATTR):
            setattr(model, _DEAD_STREAK_ATTR, 0)
        if hasattr(model, _BYPASS_ATTR):
            setattr(model, _BYPASS_ATTR, False)


def _is_tp_sharded(model: Any) -> bool:
    """Return True if any active block's attn2 K/V path is tensor-parallel sharded."""
    for blk in model.blocks[model.start_layer : model.end_layer]:
        attn2 = blk.attn2
        if (
            getattr(attn2.to_k, "tp_size", 1) != 1
            or getattr(attn2.to_v, "tp_size", 1) != 1
            or type(attn2.norm_k).__name__ == "DistributedRMSNorm"
        ):
            return True
    return False


def _extract_transformer_inputs(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[torch.Tensor | None, Any]:
    raw_enc = kwargs.get("encoder_hidden_states", args[2] if len(args) >= 3 else None)
    raw_img = kwargs.get("encoder_hidden_states_image")
    # Not a WanTransformer3DModel.forward kwarg in vLLM-Omni 0.34.0 (only
    # WanCrossAttention uses that name); checked defensively for callers
    # passing it through **kwargs.
    if raw_img is None:
        raw_img = kwargs.get("encoder_hidden_states_img")
    if raw_img is None and len(args) >= 4:
        raw_img = args[3]
    return raw_enc if isinstance(raw_enc, torch.Tensor) else None, raw_img


def _precompute_cross_kv(
    model: Any,
    raw_encoder_hidden_states: torch.Tensor,
) -> tuple[torch.Tensor, dict[int, tuple[torch.Tensor, torch.Tensor]]]:
    embedded = model.condition_embedder.text_embedder(raw_encoder_hidden_states)
    kv_by_attn: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for blk in model.blocks[model.start_layer : model.end_layer]:
        attn2 = blk.attn2
        if attn2.add_k_proj is not None:
            continue
        k = attn2.norm_k(attn2.to_k(embedded))
        v = attn2.to_v(embedded)
        k = k.unflatten(2, (attn2.num_heads, attn2.head_dim))
        v = v.unflatten(2, (attn2.num_heads, attn2.head_dim))
        kv_by_attn[id(attn2)] = (k, v)
    if raw_encoder_hidden_states.device.type == "tpu" and kv_by_attn:
        to_sync = [embedded]
        for k, v in kv_by_attn.values():
            to_sync.append(k)
            to_sync.append(v)
        synchronize_tensors(to_sync, wait=False)
    return embedded, kv_by_attn


def _get_or_compute_entry(
    model: Any,
    raw_encoder_hidden_states: torch.Tensor,
) -> _CacheEntry | None:
    if getattr(model, _BYPASS_ATTR, False):
        return None
    cache: OrderedDict[int, _CacheEntry] | None = getattr(model, _CACHE_ATTR, None)
    if cache is None:
        cache = OrderedDict()
        setattr(model, _CACHE_ATTR, cache)
    key = id(raw_encoder_hidden_states)
    # Inference tensors do not track _version counters; encoder_hidden_states
    # is read-only across diffuse() steps and cleared on exit.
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
    # Drop entries whose source tensor was freed (e.g. the per-step torch.cat
    # built by CFG batching) so their K/V tensors are not kept alive.
    dead_keys = [k for k, e in cache.items() if e.ref() is None]
    for dead_key in dead_keys:
        del cache[dead_key]
    entry = cache.get(key)
    if (
        entry is not None
        and entry.ref() is raw_encoder_hidden_states
        and entry.version == version
        and entry.meta == meta
    ):
        setattr(model, _DEAD_STREAK_ATTR, 0)
        cache.move_to_end(key)
        return entry
    if dead_keys:
        streak = int(getattr(model, _DEAD_STREAK_ATTR, 0)) + 1
        setattr(model, _DEAD_STREAK_ATTR, streak)
        if streak >= _EPHEMERAL_DEAD_STREAK_LIMIT:
            cache.clear()
            setattr(model, _BYPASS_ATTR, True)
            logger.info_once(
                "%s: detected ephemeral per-step encoder_hidden_states "
                "(e.g. CFG batching); bypassing cache for this request.",
                WAN_CACHE_CROSS_ATTN_KV_ENV,
            )
            return None
    else:
        setattr(model, _DEAD_STREAK_ATTR, 0)
    embedded, kv_by_attn = _precompute_cross_kv(model, raw_encoder_hidden_states)
    logger.info_once(
        "%s: precomputed cross-attn text K/V for %d blocks.",
        WAN_CACHE_CROSS_ATTN_KV_ENV,
        len(kv_by_attn),
    )
    entry = _CacheEntry(
        ref=weakref.ref(raw_encoder_hidden_states),
        version=version,
        meta=meta,
        embedded_text=embedded,
        kv_by_attn=kv_by_attn,
    )
    cache[key] = entry
    cache.move_to_end(key)
    while len(cache) > _MAX_CACHE_ENTRIES:
        cache.popitem(last=False)
    return entry


def _clear_pipeline_cross_kv_caches(pipeline: Any) -> None:
    clear_wan_cross_kv_cache(getattr(pipeline, "transformer", None))
    clear_wan_cross_kv_cache(getattr(pipeline, "transformer_2", None))


def _collect_wan_pipeline_classes() -> list[type[Any]]:
    from vllm_omni.diffusion.models.wan2_2 import pipeline_wan2_2

    classes: list[type[Any]] = [pipeline_wan2_2.Wan22Pipeline]
    for attr in ("WanT2VDMD2Pipeline", "WanPipeline"):
        cls = getattr(pipeline_wan2_2, attr, None)
        if isinstance(cls, type):
            classes.append(cls)

    optional_modules = (
        (
            "vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_i2v",
            ("Wan22I2VPipeline", "WanI2VDMD2Pipeline", "WanImageToVideoPipeline"),
        ),
        (
            "vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_vace",
            ("Wan22VACEPipeline",),
        ),
    )
    for mod_name, attrs in optional_modules:
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            if exc.name == mod_name or (
                exc.name is not None and mod_name.startswith(f"{exc.name}.")
            ):
                continue
            raise
        for attr in attrs:
            cls = getattr(mod, attr, None)
            if isinstance(cls, type):
                classes.append(cls)

    try:
        wan2_2_pkg = importlib.import_module("vllm_omni.diffusion.models.wan2_2")
    except ModuleNotFoundError:
        wan2_2_pkg = None
    if wan2_2_pkg is not None:
        for attr in (
            "Wan22Pipeline",
            "Wan22I2VPipeline",
            "WanPipeline",
            "WanImageToVideoPipeline",
            "WanT2VDMD2Pipeline",
            "WanI2VDMD2Pipeline",
            "Wan22VACEPipeline",
        ):
            cls = getattr(wan2_2_pkg, attr, None)
            if isinstance(cls, type):
                classes.append(cls)

    deduped: list[type[Any]] = []
    seen: set[int] = set()
    for cls in classes:
        if id(cls) not in seen:
            seen.add(id(cls))
            deduped.append(cls)
    # Patch base classes before subclasses so inherited methods are not re-wrapped.
    deduped.sort(key=lambda cls: len(cls.__mro__))
    return deduped


def _patch_wan_pipeline_class(pipeline_cls: type[Any]) -> None:
    predict_noise = getattr(pipeline_cls, "predict_noise", None)
    if predict_noise is not None and not getattr(predict_noise, _PATCHED, False):
        orig_predict_noise = predict_noise

        @functools.wraps(orig_predict_noise)
        def _clearing_predict_noise(
            self: Any, current_model: Any = None, **kwargs: Any
        ) -> Any:
            t1 = getattr(self, "transformer", None)
            t2 = getattr(self, "transformer_2", None)
            if t1 is not None and t2 is not None and t1 is not t2:
                if current_model is t2:
                    clear_wan_cross_kv_cache(t1)
                elif current_model is t1 or current_model is None:
                    clear_wan_cross_kv_cache(t2)
            return orig_predict_noise(self, current_model=current_model, **kwargs)

        setattr(_clearing_predict_noise, _PATCHED, True)
        pipeline_cls.predict_noise = _clearing_predict_noise

    diffuse = getattr(pipeline_cls, "diffuse", None)
    if diffuse is not None and not getattr(diffuse, _PATCHED, False):
        orig_diffuse = diffuse

        @functools.wraps(orig_diffuse)
        def _clearing_diffuse(self: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                return orig_diffuse(self, *args, **kwargs)
            finally:
                _clear_pipeline_cross_kv_caches(self)

        setattr(_clearing_diffuse, _PATCHED, True)
        pipeline_cls.diffuse = _clearing_diffuse


def patch_wan_cross_attn_kv_cache() -> None:
    """Install the opt-in exact cross-attention text KV cache for Wan2.2."""
    if not wan_cross_kv_cache_enabled():
        return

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
            kv = None
            if (
                ctx is not None
                and self.add_k_proj is None
                and encoder_hidden_states is ctx.embedded_text
            ):
                kv = ctx.kv_by_attn.get(id(self))
            if kv is None:
                return orig_cross_forward(
                    self, hidden_states, encoder_hidden_states, attn_metadata
                )
            from vllm_omni_torchtpu.patches.wan_fused_cross_attn import (
                maybe_run_fused_wan_cross_attn_with_kv as _fused_xattn,
            )

            key, value = kv
            out = _fused_xattn(self, hidden_states, key, value, attn_metadata)
            if out is not None:
                return out
            query = self.norm_q(self.to_q(hidden_states)).unflatten(
                2, (self.num_heads, self.head_dim)
            )
            hidden_states = self.attn(query, key, value, attn_metadata)
            hidden_states = hidden_states.flatten(2, 3).type_as(query)
            return self.dropout(self.to_out(hidden_states))

        setattr(_cached_cross_attn_forward, _PATCHED, True)
        WanCrossAttention.forward = _cached_cross_attn_forward  # type: ignore[method-assign]

    if not getattr(WanTransformer3DModel.forward, _PATCHED, False):
        orig_model_forward = WanTransformer3DModel.forward

        @functools.wraps(orig_model_forward)
        def _cached_model_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
            raw_enc, raw_img = _extract_transformer_inputs(args, kwargs)
            if (
                type(self) is not WanTransformer3DModel
                or self.training
                or torch.compiler.is_compiling()
                or raw_enc is None
                or raw_enc.ndim != 3
                or raw_img is not None
                or type(self.condition_embedder) is not WanTimeTextImageEmbedding
            ):
                return orig_model_forward(self, *args, **kwargs)
            if _is_tp_sharded(self):
                logger.info_once(
                    "%s: bypassing cache because attn2 is tensor-parallel sharded.",
                    WAN_CACHE_CROSS_ATTN_KV_ENV,
                )
                return orig_model_forward(self, *args, **kwargs)
            entry = _get_or_compute_entry(self, raw_enc)
            if entry is None:
                return orig_model_forward(self, *args, **kwargs)
            ctx = _ActiveCrossKVContext(
                text_embedder_id=id(self.condition_embedder.text_embedder),
                raw_text=raw_enc,
                embedded_text=entry.embedded_text,
                kv_by_attn=entry.kv_by_attn,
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

    pipeline_classes = _collect_wan_pipeline_classes()
    for pipeline_cls in pipeline_classes:
        _patch_wan_pipeline_class(pipeline_cls)

    logger.info(
        "Applied TPU patch: %s (cross-attn text KV cache; pipelines=%s).",
        WAN_CACHE_CROSS_ATTN_KV_ENV,
        [cls.__name__ for cls in pipeline_classes],
    )
