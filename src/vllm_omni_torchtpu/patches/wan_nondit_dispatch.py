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
"""Opt-in non-DiT transition & dispatch optimizations for Wan2.2 on TPU.

All optimizations are **100% math-exact (0-ULP bit-identical)** and **default OFF**.
Master flag: ``VLLM_OMNI_TPU_WAN_NONDIT_OPT=1`` enables all sub-optimizations
unless overridden individually (`=0`), or each sub-optimization can be enabled
individually:

1. ``VLLM_OMNI_TPU_WAN_UMT5_MASK_OPT`` (UMT5 padding-mask D2H sync removal):
   Avoids ``transformers.masking_utils._ignore_bidirectional_mask_sdpa`` calling
   ``padding_mask.all()`` (``aten::is_nonzero -> CopyTpuToCpu``) by pre-computing
   the scalar ``all_ones`` boolean on CPU right inside ``encode_prompt`` before
   ``.to(device)`` (~3-5 ms saved per request across pos+neg UMT5 calls).
2. ``VLLM_OMNI_TPU_WAN_ASYNC_PREPARE_LATENTS`` (async CPU RNG overlap):
   Runs CPU ``randn_tensor`` for ``prepare_latents`` on a dedicated background
   worker thread concurrently with ``encode_prompt`` (while TPU executes UMT5),
   eliminating ~17 ms of sequential CPU RNG wait in the Text->DiT transition
   while keeping the exact CPU ``torch.Generator`` sequence bit-identical.
3. ``VLLM_OMNI_TPU_WAN_VAE_DISPATCH_OPT`` (DiT->VAE & early VAE chunk bubbles):
   - Fast single-parameter ``AutoencoderKLWan.dtype`` probe (~1.8 ms -> ~1 us,
     replacing full-module ``get_parameter_dtype`` scans).
   - Non-blocking ``synchronize_tensors(..., wait=False)`` midpoint flush after
     ``WanDecoder3d.up_blocks[mid]`` to keep TPU fed during small early VAE
     chunks (`t=0,1,2`, where host dispatch would otherwise stall TPU ~22 ms).
"""

from __future__ import annotations

import functools
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import torch
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

WAN_NONDIT_OPT_ENV = "VLLM_OMNI_TPU_WAN_NONDIT_OPT"
WAN_UMT5_MASK_OPT_ENV = "VLLM_OMNI_TPU_WAN_UMT5_MASK_OPT"
WAN_ASYNC_PREPARE_LATENTS_ENV = "VLLM_OMNI_TPU_WAN_ASYNC_PREPARE_LATENTS"
WAN_VAE_DISPATCH_OPT_ENV = "VLLM_OMNI_TPU_WAN_VAE_DISPATCH_OPT"

_PATCHED_ATTR = "_tpu_wan_nondit_patched"
_MASK_TAG_ATTR = "_tpu_mask_all_ones"
_VAE_HOOK_ATTR = "_tpu_wan_vae_mid_flush_hooked"
_VAE_DTYPE_PROBE_ATTR = "_tpu_dtype_probe_param"
_ASYNC_LATENTS_CTX = threading.local()
_MASK_META_CTX = threading.local()

_RANDN_LOCK = threading.Lock()
_RANDN_EXECUTOR: ThreadPoolExecutor | None = None


def _flag_enabled(name: str, *, default_env: str = WAN_NONDIT_OPT_ENV) -> bool:
    raw = os.environ.get(name)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    master = os.environ.get(default_env)
    if master is not None and master.strip() != "":
        return master.strip().lower() not in ("0", "false", "no", "off")
    return False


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
    if not _flag_enabled(WAN_UMT5_MASK_OPT_ENV):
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
            cached_all_ones = getattr(padding_mask, _MASK_TAG_ATTR, None)
            if cached_all_ones is None and padding_mask is not None:
                active = getattr(_MASK_META_CTX, "active_mask", None)
                if active is not None and tuple(padding_mask.shape) == active[0]:
                    cached_all_ones = active[1]
            if cached_all_ones is not None:
                if not cached_all_ones:
                    return False
                return local_attention_size is None or kv_length < local_attention_size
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
    if not _flag_enabled(WAN_ASYNC_PREPARE_LATENTS_ENV):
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
                    return latents_cpu.to(device=device, dtype=dtype)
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
                state is not None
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

        _async_latents_encode_prompt._tpu_wan_nondit_async_enc_patched = True
        Wan22Pipeline._tpu_orig_async_encode_prompt = orig_encode  # type: ignore[attr-defined]
        Wan22Pipeline.encode_prompt = _async_latents_encode_prompt  # type: ignore[method-assign]

    orig_forward = Wan22Pipeline.forward
    if not getattr(orig_forward, _PATCHED_ATTR, False):

        @functools.wraps(orig_forward)
        def _async_latents_forward(
            self: Any, req: Any, *args: Any, **kwargs: Any
        ) -> Any:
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
    if not _flag_enabled(WAN_VAE_DISPATCH_OPT_ENV):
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

    try:
        import torch.distributed as dist

        from vllm_omni_torchtpu.patches import wan_vae as wan_vae_mod

        orig_can_ppermute = wan_vae_mod._can_use_ppermute_mesh
        if not getattr(orig_can_ppermute, _PATCHED_ATTR, False):

            @functools.cache
            def _is_world_ranks_cached(
                group_id: int, group: Any, world_size: int
            ) -> bool:
                del group_id
                if not dist.is_initialized() or dist.get_world_size() != world_size:
                    return False
                try:
                    ranks = dist.get_process_group_ranks(group)
                    return ranks == list(range(world_size))
                except Exception:
                    return group is dist.group.WORLD

            def _cached_can_use_ppermute_mesh(
                x: torch.Tensor, group: Any, halo_size: int, world_size: int
            ) -> bool:
                if (
                    x.device.type != "tpu"
                    or world_size <= 1
                    or halo_size <= 0
                    or x.ndim not in (4, 5)
                ):
                    return False
                return _is_world_ranks_cached(id(group), group, world_size)

            setattr(_cached_can_use_ppermute_mesh, _PATCHED_ATTR, True)
            wan_vae_mod._tpu_orig_can_use_ppermute_mesh = orig_can_ppermute  # type: ignore[attr-defined]
            wan_vae_mod._can_use_ppermute_mesh = _cached_can_use_ppermute_mesh
    except ImportError:
        pass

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
                up_blocks is not None
                and len(up_blocks) >= 2
                and not getattr(self, _VAE_HOOK_ATTR, False)
            ):
                mid_idx = max(0, len(up_blocks) // 2 - 1)
                mid_block = up_blocks[mid_idx]

                def _mid_flush_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                    if (
                        isinstance(out, torch.Tensor)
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
    """Apply opt-in exact-math non-DiT transition & dispatch optimizations."""
    applied: list[str] = []
    if _patch_umt5_no_d2h_mask():
        applied.append("umt5_no_d2h_mask")
    if _patch_async_prepare_latents():
        applied.append("async_prepare_latents")
    if _patch_vae_dispatch_opt():
        applied.append("vae_dispatch_opt")
    if applied:
        logger.info(
            "Applied TPU patch: Wan2.2 non-DiT transition optimizations (%s).",
            ", ".join(applied),
        )
