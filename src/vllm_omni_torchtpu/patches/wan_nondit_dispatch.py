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
"""Slim 0-ULP bit-exact non-DiT optimizations for Wan2.2 on TPU.

Ported from upstream PR #54 (credit: Jitendra Jalwaniya), omitting
``WAN_UMT5_BIAS_OPT=onehot`` (which breaks fp32 parity) and keeping
``Wan22I2VPipeline`` isolated. All optimizations are default OFF and gated by
``VLLM_OMNI_TPU_WAN_NONDIT_SLIM=1`` (or individual sub-flags):

1. ``VLLM_OMNI_TPU_WAN_UMT5_NO_D2H_MASK``: pre-computes ``all_ones`` on CPU to
   eliminate ``padding_mask.all()`` D2H syncs inside UMT5 bidirectional SDPA.
2. ``VLLM_OMNI_TPU_WAN_UMT5_PRETOK_OPT`` / ``VLLM_OMNI_TPU_WAN_UMT5_CFG_BRANCH_OPT``:
   pre-tokenizes pos+neg prompts and, under CFG-2 with ``guidance_low > 1``
   and ``guidance_high > 1``, encodes only the positive branch on ``cfg_rank=0``
   and only the negative branch on ``cfg_rank=1``.
3. ``VLLM_OMNI_TPU_WAN_ASYNC_PREPARE_LATENTS`` / ``VLLM_OMNI_TPU_WAN_FLAT_LATENTS_H2D``:
   overlaps CPU ``randn_tensor`` for T2V ``prepare_latents`` with UMT5 encoding
   and copies the latent buffer to TPU as a flat 1-D tensor before ``view``.
4. ``VLLM_OMNI_TPU_WAN_VAE_DISPATCH_OPT``: caches single-parameter
   ``AutoencoderKLWan.dtype`` probe and flushes ``WanDecoder3d`` midpoint.
"""

from __future__ import annotations

import functools
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import torch
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

WAN_NONDIT_SLIM_ENV = "VLLM_OMNI_TPU_WAN_NONDIT_SLIM"
WAN_UMT5_NO_D2H_MASK_ENV = "VLLM_OMNI_TPU_WAN_UMT5_NO_D2H_MASK"
WAN_UMT5_PRETOK_OPT_ENV = "VLLM_OMNI_TPU_WAN_UMT5_PRETOK_OPT"
WAN_UMT5_CFG_BRANCH_OPT_ENV = "VLLM_OMNI_TPU_WAN_UMT5_CFG_BRANCH_OPT"
WAN_ASYNC_PREPARE_LATENTS_ENV = "VLLM_OMNI_TPU_WAN_ASYNC_PREPARE_LATENTS"
WAN_FLAT_LATENTS_H2D_ENV = "VLLM_OMNI_TPU_WAN_FLAT_LATENTS_H2D"
WAN_VAE_DISPATCH_OPT_ENV = "VLLM_OMNI_TPU_WAN_VAE_DISPATCH_OPT"

_PATCHED_ATTR = "_tpu_wan_nondit_slim_patched"
_MASK_TAG_ATTR = "_tpu_mask_all_ones"
_VAE_HOOK_ATTR = "_tpu_wan_vae_mid_flush_hooked"
_VAE_DTYPE_PROBE_ATTR = "_tpu_dtype_probe_param"
_UMT5_PRETOK_ATTR = "_tpu_pretok_encode"
_UMT5_CFG_FWD_ATTR = "_tpu_umt5_cfg_branch_fwd"

_ASYNC_LATENTS_CTX = threading.local()
_MASK_META_CTX = threading.local()
_CFG_BRANCH_CTX = threading.local()

_RANDN_LOCK = threading.Lock()
_RANDN_EXECUTOR: ThreadPoolExecutor | None = None


def wan_nondit_slim_enabled() -> bool:
    """Return True when the master slim non-DiT flag is enabled."""
    return bool(env_bool(WAN_NONDIT_SLIM_ENV, False)())


def _subflag_enabled(name: str, *, default_env: str = WAN_NONDIT_SLIM_ENV) -> bool:
    default = bool(env_bool(default_env, False)())
    return bool(env_bool(name, default)())


def _get_randn_executor() -> ThreadPoolExecutor:
    global _RANDN_EXECUTOR
    with _RANDN_LOCK:
        if _RANDN_EXECUTOR is None:
            _RANDN_EXECUTOR = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="wan-async-randn"
            )
        return _RANDN_EXECUTOR


def _patch_umt5_no_d2h_mask() -> bool:
    """Eliminate ``padding_mask.all()`` D2H sync inside UMT5 bidirectional SDPA."""
    if not _subflag_enabled(WAN_UMT5_NO_D2H_MASK_ENV):
        return False

    try:
        from transformers import masking_utils
    except ImportError:
        return False

    orig_ignore = getattr(masking_utils, "_ignore_bidirectional_mask_sdpa", None)
    if orig_ignore is not None and not getattr(orig_ignore, _PATCHED_ATTR, False):

        @functools.wraps(orig_ignore)
        def _tpu_ignore_bidirectional_mask_sdpa(
            padding_mask: torch.Tensor | None,
            kv_length: int,
            local_attention_size: int | None = None,
        ) -> bool:
            if _subflag_enabled(WAN_UMT5_NO_D2H_MASK_ENV):
                cached_all_ones = getattr(padding_mask, _MASK_TAG_ATTR, None)
                if cached_all_ones is None and padding_mask is not None:
                    active = getattr(_MASK_META_CTX, "active_mask", None)
                    if active is not None and tuple(padding_mask.shape) == active[0]:
                        cached_all_ones = active[1]
                if cached_all_ones is not None:
                    if not cached_all_ones:
                        return False
                    return (
                        local_attention_size is None or kv_length < local_attention_size
                    )
            return orig_ignore(padding_mask, kv_length, local_attention_size)

        setattr(_tpu_ignore_bidirectional_mask_sdpa, _PATCHED_ATTR, True)
        masking_utils._tpu_orig_ignore_bidirectional_mask_sdpa = orig_ignore
        masking_utils._ignore_bidirectional_mask_sdpa = (
            _tpu_ignore_bidirectional_mask_sdpa
        )

    try:
        from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline
    except ImportError:
        return True

    orig_encode = Wan22Pipeline.encode_prompt
    if not getattr(orig_encode, _PATCHED_ATTR, False):

        @functools.wraps(orig_encode)
        def _nondit_mask_encode_prompt(self: Any, *args: Any, **kwargs: Any) -> Any:
            if not _subflag_enabled(WAN_UMT5_NO_D2H_MASK_ENV):
                return orig_encode(self, *args, **kwargs)
            tokenizer = getattr(self, "tokenizer", None)
            text_encoder = getattr(self, "text_encoder", None)
            if tokenizer is None or text_encoder is None:
                return orig_encode(self, *args, **kwargs)

            tok_cls = type(tokenizer)
            if not getattr(tok_cls.__call__, _PATCHED_ATTR, False):
                orig_tok_call = tok_cls.__call__

                @functools.wraps(orig_tok_call)
                def _recording_tok_call(
                    tok_self: Any, *t_args: Any, **t_kwargs: Any
                ) -> Any:
                    out = orig_tok_call(tok_self, *t_args, **t_kwargs)
                    queue: list[tuple[tuple[int, ...], bool]] | None = getattr(
                        _MASK_META_CTX, "masks", None
                    )
                    attn_mask = (
                        out.get("attention_mask")
                        if hasattr(out, "get")
                        else getattr(out, "attention_mask", None)
                    )
                    if (
                        queue is not None
                        and isinstance(attn_mask, torch.Tensor)
                        and attn_mask.device.type == "cpu"
                    ):
                        all_ones = bool((attn_mask != 0).all().item())
                        queue.append((tuple(attn_mask.shape), all_ones))
                    return out

                setattr(_recording_tok_call, _PATCHED_ATTR, True)
                tok_cls._tpu_orig_tok_call = orig_tok_call
                tok_cls.__call__ = _recording_tok_call  # type: ignore[method-assign]

            orig_te_fwd = getattr(text_encoder, "_tpu_orig_te_fwd", None)
            if orig_te_fwd is None:
                orig_te_fwd = text_encoder.forward

                def _tagging_te_fwd(*e_args: Any, **e_kwargs: Any) -> Any:
                    queue: list[tuple[tuple[int, ...], bool]] | None = getattr(
                        _MASK_META_CTX, "masks", None
                    )
                    attn_mask = (
                        e_kwargs.get("attention_mask")
                        if "attention_mask" in e_kwargs
                        else (e_args[1] if len(e_args) >= 2 else None)
                    )
                    prev_active = getattr(_MASK_META_CTX, "active_mask", None)
                    if (
                        queue
                        and isinstance(attn_mask, torch.Tensor)
                        and attn_mask.device.type != "cpu"
                    ):
                        expected_shape, all_ones = queue[0]
                        if tuple(attn_mask.shape) == expected_shape:
                            queue.pop(0)
                            setattr(attn_mask, _MASK_TAG_ATTR, all_ones)
                            _MASK_META_CTX.active_mask = (expected_shape, all_ones)
                    try:
                        return orig_te_fwd(*e_args, **e_kwargs)
                    finally:
                        _MASK_META_CTX.active_mask = prev_active

                text_encoder._tpu_orig_te_fwd = orig_te_fwd
                text_encoder.forward = _tagging_te_fwd

            prev_masks = getattr(_MASK_META_CTX, "masks", None)
            _MASK_META_CTX.masks = []
            try:
                return orig_encode(self, *args, **kwargs)
            finally:
                _MASK_META_CTX.masks = prev_masks

        setattr(_nondit_mask_encode_prompt, _PATCHED_ATTR, True)
        Wan22Pipeline._tpu_orig_mask_encode_prompt = orig_encode  # type: ignore[attr-defined]
        Wan22Pipeline.encode_prompt = _nondit_mask_encode_prompt  # type: ignore[method-assign]

    return True


def _tokenize_t5_inputs(
    tokenizer: Any,
    texts: list[str],
    max_sequence_length: int,
) -> tuple[torch.Tensor, torch.Tensor, list[int], bool]:
    encoded = tokenizer(
        texts,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    input_ids, attn_mask = encoded.input_ids, encoded.attention_mask
    seq_lens = attn_mask.gt(0).sum(dim=1).tolist()
    all_ones = bool((attn_mask != 0).all().item())
    return input_ids, attn_mask, seq_lens, all_ones


def _run_text_encoder_with_mask(
    text_encoder: Any,
    input_ids_dev: torch.Tensor,
    attn_mask_dev: torch.Tensor,
    all_ones: bool,
) -> torch.Tensor:
    prev_active = getattr(_MASK_META_CTX, "active_mask", None)
    setattr(attn_mask_dev, _MASK_TAG_ATTR, all_ones)
    _MASK_META_CTX.active_mask = (tuple(attn_mask_dev.shape), all_ones)
    try:
        return text_encoder(input_ids_dev, attn_mask_dev).last_hidden_state
    finally:
        _MASK_META_CTX.active_mask = prev_active


def _can_split_cfg_text_encode(pipeline: Any, req: Any) -> bool:
    if getattr(pipeline, "encode_only", False) or getattr(pipeline, "is_dmd", False):
        return False
    stage_role = getattr(getattr(pipeline, "stage_role", None), "name", None)
    if stage_role in ("ENCODE", "DENOISE", "DENOISE_DECODE"):
        return False
    sampling_params_list = getattr(req, "sampling_params_list", None)
    prompts = getattr(req, "prompts", None)
    if not sampling_params_list or not prompts:
        return False
    try:
        from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import (
            DiffusionRequestBatch,
            resolve_wan_guidance_scales,
        )

        guidance_low, guidance_high = resolve_wan_guidance_scales(
            sampling_params_list[0],
            default_guidance_scale=4.0,
        )
        if guidance_low <= 1.0 or guidance_high <= 1.0:
            return False
        prompt_fields = DiffusionRequestBatch.collate_prompt_field_map(
            prompts,
            {"prompt_embeds": None, "negative_prompt_embeds": None},
        )
        return (
            prompt_fields.get("prompt_embeds") is None
            and prompt_fields.get("negative_prompt_embeds") is None
        )
    except Exception:
        return False


def _active_cfg_branch_only() -> str | None:
    if not _subflag_enabled(WAN_UMT5_CFG_BRANCH_OPT_ENV):
        return None
    if not getattr(_CFG_BRANCH_CTX, "allow_branch_only", False):
        return None
    try:
        from vllm_omni.diffusion.distributed.parallel_state import (
            get_classifier_free_guidance_rank,
            get_classifier_free_guidance_world_size,
            is_cfg_group_initialized,
        )

        if (
            not is_cfg_group_initialized()
            or get_classifier_free_guidance_world_size() != 2
        ):
            return None
        cfg_rank = int(get_classifier_free_guidance_rank())
    except Exception:
        return None
    if cfg_rank == 0:
        return "pos"
    if cfg_rank == 1:
        return "neg"
    return None


def _finalize_t5_embeds(
    raw_embeds: torch.Tensor,
    seq_lens: list[int],
    max_sequence_length: int,
    batch_size: int,
    num_videos_per_prompt: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    embeds = raw_embeds.to(dtype=dtype, device=device)
    sliced = [u[: int(v)] for u, v in zip(embeds, seq_lens)]
    stacked = torch.stack(
        [
            torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))])
            for u in sliced
        ],
        dim=0,
    )
    _, seq_len, _ = stacked.shape
    return stacked.repeat(1, num_videos_per_prompt, 1).view(
        batch_size * num_videos_per_prompt, seq_len, -1
    )


def _patch_umt5_pretok_opt() -> bool:
    if not (
        _subflag_enabled(WAN_UMT5_PRETOK_OPT_ENV)
        or _subflag_enabled(WAN_UMT5_CFG_BRANCH_OPT_ENV)
    ):
        return False
    try:
        from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline
    except ImportError:
        return False

    if not getattr(Wan22Pipeline.encode_prompt, _UMT5_PRETOK_ATTR, False):
        orig_encode = Wan22Pipeline.encode_prompt

        @functools.wraps(orig_encode)
        def _pretok_encode_prompt(
            self: Any,
            prompt: str | list[str],
            negative_prompt: str | list[str] | None = None,
            do_classifier_free_guidance: bool = True,
            num_videos_per_prompt: int = 1,
            max_sequence_length: int = 512,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            if not (
                _subflag_enabled(WAN_UMT5_PRETOK_OPT_ENV)
                or _subflag_enabled(WAN_UMT5_CFG_BRANCH_OPT_ENV)
            ):
                return orig_encode(
                    self,
                    prompt,
                    negative_prompt=negative_prompt,
                    do_classifier_free_guidance=do_classifier_free_guidance,
                    num_videos_per_prompt=num_videos_per_prompt,
                    max_sequence_length=max_sequence_length,
                    device=device,
                    dtype=dtype,
                )

            target_device = device or self.device
            target_dtype = dtype or self.text_encoder.dtype

            prompt_list = [prompt] if isinstance(prompt, str) else list(prompt)
            prompt_clean = [self._prompt_clean(p) for p in prompt_list]
            batch_size = len(prompt_clean)

            branch_only = (
                _active_cfg_branch_only() if do_classifier_free_guidance else None
            )
            need_pos = branch_only != "neg"
            need_neg = do_classifier_free_guidance and branch_only != "pos"

            ids_pos = mask_pos = None
            seq_lens_pos: list[int] = []
            pos_all_ones = False
            if need_pos:
                ids_pos, mask_pos, seq_lens_pos, pos_all_ones = _tokenize_t5_inputs(
                    self.tokenizer, prompt_clean, max_sequence_length
                )

            ids_neg = mask_neg = None
            seq_lens_neg: list[int] = []
            neg_all_ones = False
            if need_neg:
                neg_prompt = negative_prompt or ""
                neg_list = (
                    batch_size * [neg_prompt]
                    if isinstance(neg_prompt, str)
                    else list(neg_prompt)
                )
                neg_clean = [self._prompt_clean(p or "") for p in neg_list]
                ids_neg, mask_neg, seq_lens_neg, neg_all_ones = _tokenize_t5_inputs(
                    self.tokenizer, neg_clean, max_sequence_length
                )

            ids_pos_dev = ids_pos.to(target_device) if ids_pos is not None else None
            mask_pos_dev = mask_pos.to(target_device) if mask_pos is not None else None
            ids_neg_dev = ids_neg.to(target_device) if ids_neg is not None else None
            mask_neg_dev = mask_neg.to(target_device) if mask_neg is not None else None

            pos_raw = (
                _run_text_encoder_with_mask(
                    self.text_encoder, ids_pos_dev, mask_pos_dev, pos_all_ones
                )
                if ids_pos_dev is not None and mask_pos_dev is not None
                else None
            )
            neg_raw = (
                _run_text_encoder_with_mask(
                    self.text_encoder, ids_neg_dev, mask_neg_dev, neg_all_ones
                )
                if ids_neg_dev is not None and mask_neg_dev is not None
                else None
            )

            prompt_embeds = (
                _finalize_t5_embeds(
                    pos_raw,
                    seq_lens_pos,
                    max_sequence_length,
                    batch_size,
                    num_videos_per_prompt,
                    target_dtype,
                    target_device,
                )
                if pos_raw is not None
                else None
            )
            negative_prompt_embeds = (
                _finalize_t5_embeds(
                    neg_raw,
                    seq_lens_neg,
                    max_sequence_length,
                    batch_size,
                    num_videos_per_prompt,
                    target_dtype,
                    target_device,
                )
                if neg_raw is not None
                else None
            )
            if branch_only == "pos" and prompt_embeds is not None:
                return prompt_embeds, prompt_embeds
            if branch_only == "neg" and negative_prompt_embeds is not None:
                return negative_prompt_embeds, negative_prompt_embeds
            assert prompt_embeds is not None
            return prompt_embeds, negative_prompt_embeds

        setattr(_pretok_encode_prompt, _UMT5_PRETOK_ATTR, True)
        Wan22Pipeline._tpu_orig_pretok_encode_prompt = orig_encode  # type: ignore[attr-defined]
        Wan22Pipeline.encode_prompt = _pretok_encode_prompt  # type: ignore[method-assign]

    if not getattr(Wan22Pipeline.forward, _UMT5_CFG_FWD_ATTR, False):
        orig_forward = Wan22Pipeline.forward

        @functools.wraps(orig_forward)
        def _cfg_branch_umt5_forward(
            self: Any, req: Any, *args: Any, **kwargs: Any
        ) -> Any:
            prev_allow = getattr(_CFG_BRANCH_CTX, "allow_branch_only", False)
            _CFG_BRANCH_CTX.allow_branch_only = _can_split_cfg_text_encode(self, req)
            try:
                return orig_forward(self, req, *args, **kwargs)
            finally:
                _CFG_BRANCH_CTX.allow_branch_only = prev_allow

        setattr(_cfg_branch_umt5_forward, _UMT5_CFG_FWD_ATTR, True)
        Wan22Pipeline._tpu_orig_cfg_forward = orig_forward  # type: ignore[attr-defined]
        Wan22Pipeline.forward = _cfg_branch_umt5_forward  # type: ignore[method-assign]

    return True


def _is_cpu_generator_spec(generator: Any) -> bool:
    if isinstance(generator, torch.Generator):
        return generator.device.type == "cpu"
    if isinstance(generator, list) and generator:
        return all(
            isinstance(g, torch.Generator) and g.device.type == "cpu" for g in generator
        )
    return False


def _same_generator_spec(a: Any, b: Any) -> bool:
    """Compare generator specs by underlying ``Generator`` object identity."""
    if a is b:
        return True
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return all(x is y for x, y in zip(a, b, strict=True))
    if isinstance(a, list) and len(a) == 1 and a[0] is b:
        return True
    return isinstance(b, list) and len(b) == 1 and b[0] is a


def _expected_t2v_latent_shape(
    pipeline: Any, req: Any
) -> tuple[tuple[int, int, int, int, int], Any] | None:
    """Return ``(shape, generator)`` when T2V ``prepare_latents`` can prefetch."""
    if getattr(pipeline, "encode_only", False) or getattr(
        pipeline, "expand_timesteps", False
    ):
        return None
    sampling_params_list = getattr(req, "sampling_params_list", None)
    if not sampling_params_list:
        return None
    common = sampling_params_list[0]
    prompts = getattr(req, "prompts", None)
    if not prompts:
        return None

    try:
        from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import (
            DiffusionRequestBatch,
            effective_wan_dimensions,
        )

        prompt_fields = DiffusionRequestBatch.collate_prompt_field_map(
            prompts, {"prompt_embeds": None}
        )
        if prompt_fields.get("prompt_embeds") is not None:
            return None
        num_outputs = getattr(common, "num_outputs_per_prompt", None) or 1
        if req.collate_request_tensors("latents", None) is not None:
            return None
        generator = req.collate_request_generators(num_outputs, None)
        if not _is_cpu_generator_spec(generator):
            return None
        height, width, num_frames = effective_wan_dimensions(
            common,
            pipeline.vae_scale_factor_spatial,
            pipeline.vae_scale_factor_temporal,
            pipeline.transformer_config.patch_size,
        )
        in_channels = int(pipeline.transformer_config.in_channels)
    except Exception:
        return None

    batch_size = len(prompts) * int(num_outputs)
    num_latent_frames = (int(num_frames) - 1) // int(
        pipeline.vae_scale_factor_temporal
    ) + 1
    shape = (
        batch_size,
        in_channels,
        num_latent_frames,
        int(height) // int(pipeline.vae_scale_factor_spatial),
        int(width) // int(pipeline.vae_scale_factor_spatial),
    )
    return shape, generator


def _patch_async_prepare_latents() -> bool:
    """Overlap CPU ``randn_tensor`` in ``prepare_latents`` with ``encode_prompt``."""
    if not (
        _subflag_enabled(WAN_ASYNC_PREPARE_LATENTS_ENV)
        or _subflag_enabled(WAN_FLAT_LATENTS_H2D_ENV)
    ):
        return False

    try:
        from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import (
            Wan22Pipeline,
            randn_tensor,
        )
    except ImportError:
        return False

    if not getattr(Wan22Pipeline.prepare_latents, _PATCHED_ATTR, False):
        orig_prepare = Wan22Pipeline.prepare_latents

        @functools.wraps(orig_prepare)
        def _async_prepare_latents(
            self: Any,
            batch_size: int,
            num_channels_latents: int,
            height: int,
            width: int,
            num_frames: int,
            dtype: torch.dtype | None,
            device: torch.device | None,
            generator: torch.Generator | list[torch.Generator] | None,
            latents: torch.Tensor | None = None,
        ) -> torch.Tensor:
            state: dict[str, Any] | None = getattr(_ASYNC_LATENTS_CTX, "state", None)
            num_latent_frames = (num_frames - 1) // self.vae_scale_factor_temporal + 1
            expected_shape = (
                batch_size,
                num_channels_latents,
                num_latent_frames,
                int(height) // self.vae_scale_factor_spatial,
                int(width) // self.vae_scale_factor_spatial,
            )
            if state is not None and state.get("future") is not None:
                fut: Future[torch.Tensor] = state.pop("future")
                latents_cpu = fut.result()
                if (
                    latents is None
                    and dtype == torch.float32
                    and tuple(state["shape"]) == expected_shape
                    and _same_generator_spec(state["generator"], generator)
                ):
                    if _subflag_enabled(WAN_FLAT_LATENTS_H2D_ENV):
                        return (
                            latents_cpu.contiguous()
                            .view(-1)
                            .to(device=device, dtype=dtype)
                            .view(expected_shape)
                        )
                    return latents_cpu.to(device=device, dtype=dtype)
            if (
                latents is None
                and dtype == torch.float32
                and _subflag_enabled(WAN_FLAT_LATENTS_H2D_ENV)
                and _is_cpu_generator_spec(generator)
            ):
                latents_cpu = randn_tensor(
                    expected_shape,
                    generator=generator,
                    device=torch.device("cpu"),
                    dtype=torch.float32,
                )
                return (
                    latents_cpu.contiguous()
                    .view(-1)
                    .to(device=device, dtype=dtype)
                    .view(expected_shape)
                )
            return orig_prepare(
                self,
                batch_size,
                num_channels_latents,
                height,
                width,
                num_frames,
                dtype,
                device,
                generator,
                latents=latents,
            )

        setattr(_async_prepare_latents, _PATCHED_ATTR, True)
        Wan22Pipeline._tpu_orig_prepare_latents = orig_prepare  # type: ignore[attr-defined]
        Wan22Pipeline.prepare_latents = _async_prepare_latents  # type: ignore[method-assign]

    orig_encode = Wan22Pipeline.encode_prompt
    if not getattr(orig_encode, "_tpu_wan_nondit_async_enc_patched", False):

        @functools.wraps(orig_encode)
        def _async_latents_encode_prompt(self: Any, *args: Any, **kwargs: Any) -> Any:
            state: dict[str, Any] | None = getattr(_ASYNC_LATENTS_CTX, "state", None)
            if (
                _subflag_enabled(WAN_ASYNC_PREPARE_LATENTS_ENV)
                and state is not None
                and not state.get("started", False)
                and state.get("future") is None
            ):
                state["started"] = True
                shape = state["shape"]
                generator = state["generator"]
                state["future"] = _get_randn_executor().submit(
                    randn_tensor,
                    shape,
                    generator=generator,
                    device=torch.device("cpu"),
                    dtype=torch.float32,
                )
            return orig_encode(self, *args, **kwargs)

        _async_latents_encode_prompt._tpu_wan_nondit_async_enc_patched = True  # type: ignore[attr-defined]
        Wan22Pipeline._tpu_orig_async_encode_prompt = orig_encode  # type: ignore[attr-defined]
        Wan22Pipeline.encode_prompt = _async_latents_encode_prompt  # type: ignore[method-assign]

    orig_forward = Wan22Pipeline.forward
    if not getattr(orig_forward, _PATCHED_ATTR, False):

        @functools.wraps(orig_forward)
        def _async_latents_forward(
            self: Any, req: Any, *args: Any, **kwargs: Any
        ) -> Any:
            if not _subflag_enabled(WAN_ASYNC_PREPARE_LATENTS_ENV):
                return orig_forward(self, req, *args, **kwargs)
            spec = _expected_t2v_latent_shape(self, req)
            if spec is None:
                return orig_forward(self, req, *args, **kwargs)
            shape, generator = spec
            prev_state = getattr(_ASYNC_LATENTS_CTX, "state", None)
            state: dict[str, Any] = {
                "shape": shape,
                "generator": generator,
                "started": False,
                "future": None,
            }
            _ASYNC_LATENTS_CTX.state = state
            try:
                return orig_forward(self, req, *args, **kwargs)
            finally:
                leftover = state.pop("future", None)
                if leftover is not None:
                    leftover.result()
                _ASYNC_LATENTS_CTX.state = prev_state

        setattr(_async_latents_forward, _PATCHED_ATTR, True)
        Wan22Pipeline._tpu_orig_async_forward = orig_forward  # type: ignore[attr-defined]
        Wan22Pipeline.forward = _async_latents_forward  # type: ignore[method-assign]

    return True


def _patch_vae_dispatch_opt() -> bool:
    """Eliminate VAE full-model ``dtype`` scan and early-chunk host stalls."""
    if not _subflag_enabled(WAN_VAE_DISPATCH_OPT_ENV):
        return False

    try:
        from diffusers.models.autoencoders import autoencoder_kl_wan as akw
    except ImportError:
        return False

    vae_cls = getattr(akw, "AutoencoderKLWan", None)
    if vae_cls is not None and not getattr(
        getattr(vae_cls.dtype, "fget", None), _PATCHED_ATTR, False
    ):
        orig_dtype_prop = vae_cls.dtype

        def _fast_vae_dtype_fget(self: Any) -> torch.dtype:
            if _subflag_enabled(WAN_VAE_DISPATCH_OPT_ENV):
                probe = getattr(self, _VAE_DTYPE_PROBE_ATTR, None)
                if probe is not None:
                    return probe.dtype
                probe = next(self.parameters(), None)
                if probe is not None:
                    object.__setattr__(self, _VAE_DTYPE_PROBE_ATTR, probe)
                    return probe.dtype
            return orig_dtype_prop.fget(self)

        setattr(_fast_vae_dtype_fget, _PATCHED_ATTR, True)
        vae_cls._tpu_orig_dtype_prop = orig_dtype_prop
        vae_cls.dtype = property(_fast_vae_dtype_fget)  # type: ignore[assignment]

        orig_apply = vae_cls._apply

        @functools.wraps(orig_apply)
        def _clearing_apply(self: Any, *args: Any, **kwargs: Any) -> Any:
            object.__setattr__(self, _VAE_DTYPE_PROBE_ATTR, None)
            return orig_apply(self, *args, **kwargs)

        if not getattr(orig_apply, _PATCHED_ATTR, False):
            setattr(_clearing_apply, _PATCHED_ATTR, True)
            vae_cls._tpu_orig_apply = orig_apply
            vae_cls._apply = _clearing_apply

    dec_cls = getattr(akw, "WanDecoder3d", None)
    if dec_cls is not None and not getattr(dec_cls.forward, _PATCHED_ATTR, False):
        orig_dec_forward = dec_cls.forward

        @functools.wraps(orig_dec_forward)
        def _mid_flush_decoder_forward(
            self: Any,
            x: torch.Tensor,
            feat_cache: list[Any] | None = None,
            feat_idx: list[int] | None = None,
            first_chunk: bool = False,
        ) -> torch.Tensor:
            up_blocks = getattr(self, "up_blocks", None)
            if (
                _subflag_enabled(WAN_VAE_DISPATCH_OPT_ENV)
                and up_blocks is not None
                and len(up_blocks) >= 2
                and not getattr(self, _VAE_HOOK_ATTR, False)
            ):
                mid_idx = max(0, len(up_blocks) // 2 - 1)
                mid_block = up_blocks[mid_idx]

                def _mid_flush_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                    if (
                        _subflag_enabled(WAN_VAE_DISPATCH_OPT_ENV)
                        and isinstance(out, torch.Tensor)
                        and out.device.type == "tpu"
                        and not torch.compiler.is_compiling()
                    ):
                        from vllm_torchtpu.utils import synchronize_tensors

                        synchronize_tensors([out], wait=False)
                    return out

                mid_block.register_forward_hook(_mid_flush_hook)
                setattr(self, _VAE_HOOK_ATTR, True)

            return orig_dec_forward(
                self,
                x,
                feat_cache=feat_cache,
                feat_idx=feat_idx,
                first_chunk=first_chunk,
            )

        setattr(_mid_flush_decoder_forward, _PATCHED_ATTR, True)
        dec_cls._tpu_orig_nondit_decoder_forward = orig_dec_forward
        dec_cls.forward = _mid_flush_decoder_forward

    return True


def patch_wan_nondit_dispatch() -> None:
    """Apply opt-in exact-math slim non-DiT optimizations."""
    applied: list[str] = []
    if _patch_umt5_no_d2h_mask():
        applied.append("umt5_no_d2h_mask")
    if _patch_umt5_pretok_opt():
        applied.append("umt5_pretok_cfg_branch")
    if _patch_async_prepare_latents():
        applied.append("async_prepare_latents_flat_h2d")
    if _patch_vae_dispatch_opt():
        applied.append("vae_dispatch_opt")
    if applied:
        logger.info(
            "Applied TPU patch: Wan2.2 slim non-DiT optimizations (%s).",
            ", ".join(applied),
        )
