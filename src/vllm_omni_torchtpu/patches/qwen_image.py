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
"""TPU patch for Qwen-Image one-shot prompt mask resolution."""

from __future__ import annotations

from typing import Any

import torch
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_QWEN_IMAGE_MASK_ONCE_PATCHED = "_tpu_qwen_image_mask_once_patched"
_QWEN_INPUT_BATCH_REFRESH_PATCHED = "_tpu_qwen_input_batch_refresh_patched"
_STEP_ENTRY_FLUSH_HOOK_REGISTERED = "_tpu_step_entry_flush_hook_registered"
_QWEN_ENCODER_MASK_CACHE_MAXSIZE = 8
_QWEN_MASK_EPOCH = 0
_QWEN_IMAGE_FORWARD_PARAMS = (
    "self",
    "hidden_states",
    "encoder_hidden_states",
    "encoder_hidden_states_mask",
    "timestep",
    "img_shapes",
    "txt_seq_lens",
    "guidance",
    "attention_kwargs",
    "additional_t_cond",
    "return_dict",
)


def _storage_data_ptr(tensor: torch.Tensor) -> int:
    try:
        return int(tensor.untyped_storage().data_ptr())
    except RuntimeError:
        return int(tensor.data_ptr())


def _mask_cache_key(mask: torch.Tensor) -> tuple[Any, ...]:
    version = None if mask.is_inference() else mask._version
    return (
        _storage_data_ptr(mask),
        version,
        mask.storage_offset(),
        tuple(mask.shape),
        tuple(mask.stride()),
        mask.dtype,
        mask.device,
        _QWEN_MASK_EPOCH,
    )


def _resolve_qwen_encoder_mask(
    model: Any,
    mask: torch.Tensor | None,
) -> torch.Tensor | None:
    if mask is None or mask.numel() == 0:
        return None
    cache: dict[tuple[Any, ...], tuple[torch.Tensor, bool]] | None = (
        model._tpu_encoder_mask_cache
    )
    if cache is None:
        cache = {}
        model._tpu_encoder_mask_cache = cache
    key = _mask_cache_key(mask)
    if key[0] != 0:
        cached = cache.get(key)
        if cached is not None and _storage_data_ptr(cached[0]) == key[0]:
            cache[key] = cache.pop(key)
            return None if cached[1] else mask
    is_all_true = bool(mask.all())
    if key[0] != 0:
        if len(cache) >= _QWEN_ENCODER_MASK_CACHE_MAXSIZE and key not in cache:
            del cache[next(iter(cache))]
        cache[key] = (mask, is_all_true)
    return None if is_all_true else mask


def _patch_input_batch_refresh() -> None:
    try:
        from vllm_omni.diffusion.worker.input_batch import InputBatch
    except ImportError as exc:
        raise RuntimeError(
            "Missing vllm_omni.diffusion.worker.input_batch.InputBatch; cannot "
            "invalidate Qwen-Image encoder mask cache on batch refresh."
        ) from exc

    orig_refresh = getattr(InputBatch, "_refresh_static_fields", None)
    if not callable(orig_refresh):
        raise RuntimeError(
            "Missing vllm_omni.diffusion.worker.input_batch."
            "InputBatch._refresh_static_fields; cannot invalidate Qwen-Image "
            "encoder mask cache on batch refresh."
        )
    if getattr(orig_refresh, _QWEN_INPUT_BATCH_REFRESH_PATCHED, False):
        return

    def _refresh_static_fields(self: Any, *args: Any, **kwargs: Any) -> Any:
        global _QWEN_MASK_EPOCH
        _QWEN_MASK_EPOCH += 1
        return orig_refresh(self, *args, **kwargs)

    setattr(_refresh_static_fields, _QWEN_INPUT_BATCH_REFRESH_PATCHED, True)
    InputBatch._refresh_static_fields = _refresh_static_fields


def _is_tpu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == "tpu"


def _step_entry_flush_pre_hook(
    _module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> None:
    hidden_states = kwargs.get("hidden_states")
    if hidden_states is None and args:
        hidden_states = args[0]
    if not _is_tpu_tensor(hidden_states):
        return

    from vllm_torchtpu.utils import synchronize_tensors

    rotary = kwargs.get("image_rotary_emb")
    if isinstance(rotary, (tuple, list)):
        rotary_items: tuple[Any, ...] = tuple(rotary)
    else:
        rotary_items = (rotary,)

    candidates = (
        hidden_states,
        kwargs.get("encoder_hidden_states"),
        kwargs.get("temb"),
        *rotary_items,
        kwargs.get("modulate_index"),
        kwargs.get("hidden_states_mask"),
    )
    sync_tensors = [t for t in candidates if _is_tpu_tensor(t)]
    if sync_tensors:
        synchronize_tensors(sync_tensors, wait=False)


def _ensure_block0_step_entry_flush_hook(model: Any) -> None:
    blocks = getattr(model, "transformer_blocks", None)
    if not blocks:
        return
    block0 = blocks[0]
    if getattr(block0, _STEP_ENTRY_FLUSH_HOOK_REGISTERED, False):
        return
    block0.register_forward_pre_hook(_step_entry_flush_pre_hook, with_kwargs=True)
    setattr(block0, _STEP_ENTRY_FLUSH_HOOK_REGISTERED, True)


def _patch_qwen_image_mask_once() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once vLLM-Omni resolves the Qwen-Image prompt mask without
    # a per-step .all() device-to-host synchronization (wraps
    # QwenImageTransformer2DModel.forward from vllm-omni 0.32.0rc1 across
    # QwenImagePipeline, QwenImageEditPipeline, QwenImageEditPlusPipeline, and
    # QwenImageLayeredPipeline).
    # Upstream: https://github.com/vllm-project/vllm-omni/blob/119044e4754673a77f6ea440a6a66027e27298f3/vllm_omni/diffusion/models/qwen_image/qwen_image_transformer.py#L1664-L1690
    #
    # Problem: QwenImageTransformer2DModel.forward evaluates
    #   encoder_hidden_states_mask.all() on every denoising step after queueing
    #   image/text input projections and timestep embeddings, forcing a
    #   mid-step TPU device-to-host sync across all steps even though
    #   cfg_parallel and the pipeline pass the same prompt mask tensor each
    #   step.
    # Fix: Wrap QwenImageTransformer2DModel.forward to resolve
    #   encoder_hidden_states_mask once per tensor storage/version/layout/epoch
    #   (holding the tensor reference in a bounded LRU cache so freed addresses
    #   are never falsely matched under torch.inference_mode(), and bumping the
    #   epoch whenever InputBatch._refresh_static_fields refills static mask
    #   buffers in place), passing None upstream when the mask is all-True and
    #   leaving the mask unchanged otherwise. Register a one-time forward
    #   pre-hook on transformer_blocks[0] to issue a non-blocking step-entry
    #   flush with synchronize_tensors(..., wait=False); without this flush,
    #   removing the blocking .all() merges all denoising steps into one lazy
    #   graph.
    # Limitation: Because this patch wraps upstream forward rather than copying
    #   it, the sequence-parallel padding hidden_states_mask.all() sync
    #   (ctx.sp_padding_size > 0) is no longer removed (the wrapper cannot
    #   reach it).
    # -------------------------------------------------------------------------
    import inspect

    from vllm_omni.diffusion.models.qwen_image import (
        qwen_image_transformer as qwen_mod,
    )

    cls = qwen_mod.QwenImageTransformer2DModel
    if getattr(cls.forward, _QWEN_IMAGE_MASK_ONCE_PATCHED, False):
        _patch_input_batch_refresh()
        return

    try:
        params = tuple(inspect.signature(cls.forward).parameters)
    except (TypeError, ValueError) as exc:
        logger.warning(
            "Skipping TPU patch _patch_qwen_image_mask_once: could not inspect "
            "QwenImageTransformer2DModel.forward (%s).",
            exc,
        )
        return

    if params != _QWEN_IMAGE_FORWARD_PARAMS:
        logger.warning(
            "Skipping TPU patch _patch_qwen_image_mask_once: "
            "QwenImageTransformer2DModel.forward signature drifted "
            "(params=%s, expected=%s).",
            params,
            _QWEN_IMAGE_FORWARD_PARAMS,
        )
        return

    orig_forward = cls.forward

    def _forward(
        self: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        encoder_hidden_states_mask: torch.Tensor | None = None,
        timestep: torch.Tensor | None = None,
        img_shapes: list[tuple[int, int, int]] | None = None,
        txt_seq_lens: list[int] | None = None,
        guidance: torch.Tensor | None = None,
        attention_kwargs: dict[str, Any] | None = None,
        additional_t_cond: Any = None,
        return_dict: bool = True,
    ) -> Any:
        _ensure_block0_step_entry_flush_hook(self)
        encoder_hidden_states_mask = _resolve_qwen_encoder_mask(
            self, encoder_hidden_states_mask
        )
        return orig_forward(
            self,
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            encoder_hidden_states_mask=encoder_hidden_states_mask,
            timestep=timestep,
            img_shapes=img_shapes,
            txt_seq_lens=txt_seq_lens,
            guidance=guidance,
            attention_kwargs=attention_kwargs,
            additional_t_cond=additional_t_cond,
            return_dict=return_dict,
        )

    _patch_input_batch_refresh()
    cls._tpu_encoder_mask_cache = None
    setattr(_forward, _QWEN_IMAGE_MASK_ONCE_PATCHED, True)
    cls.forward = _forward
    logger.info("Applied TPU patch: Qwen-Image one-shot mask resolution.")
