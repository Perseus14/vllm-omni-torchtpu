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
"""Opt-in batched CFG text encoding for Wan22Pipeline (prompt + negative_prompt).

Enabled with ``VLLM_OMNI_TPU_WAN_BATCH_TEXT_ENCODE=1`` (default off). When
classifier-free guidance is active and ``batch_size == 1`` (or any shared
``max_sequence_length`` batch), merges the separate positive and negative
``self.text_encoder(...)`` calls into a single batched ``(2 * B, L)`` forward
pass while keeping padding and ``attention_mask`` semantics identical.
"""

from __future__ import annotations

import functools
import os
from typing import Any

import torch
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

WAN_BATCH_TEXT_ENCODE_ENV = "VLLM_OMNI_TPU_WAN_BATCH_TEXT_ENCODE"
_PATCHED = "_tpu_wan_batch_text_encode_patched"


def wan_batch_text_encode_enabled() -> bool:
    return os.environ.get(WAN_BATCH_TEXT_ENCODE_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _pad_and_repeat_embeds(
    raw_embeds: torch.Tensor,
    seq_lens: torch.Tensor,
    max_sequence_length: int,
    num_videos_per_prompt: int,
    batch_size: int,
) -> torch.Tensor:
    packed = []
    for u, v in zip(raw_embeds, seq_lens):
        trimmed = u[:v]
        pad_len = max_sequence_length - trimmed.size(0)
        if pad_len > 0:
            trimmed = torch.cat(
                [trimmed, trimmed.new_zeros(pad_len, trimmed.size(1))],
                dim=0,
            )
        packed.append(trimmed)
    out = torch.stack(packed, dim=0)
    _, seq_len, _ = out.shape
    out = out.repeat(1, num_videos_per_prompt, 1)
    return out.view(batch_size * num_videos_per_prompt, seq_len, -1)


def patch_wan_batch_text_encode() -> None:
    """Batch positive + negative prompt encoding in ``Wan22Pipeline.encode_prompt``."""
    if not wan_batch_text_encode_enabled():
        return

    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline

    orig_encode = Wan22Pipeline.encode_prompt
    if getattr(orig_encode, _PATCHED, False):
        return

    @functools.wraps(orig_encode)
    def _batched_encode_prompt(
        self: Any,
        prompt: str | list[str],
        negative_prompt: str | list[str] | None = None,
        do_classifier_free_guidance: bool = True,
        num_videos_per_prompt: int = 1,
        max_sequence_length: int = 512,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not do_classifier_free_guidance:
            return orig_encode(
                self,
                prompt,
                negative_prompt=negative_prompt,
                do_classifier_free_guidance=False,
                num_videos_per_prompt=num_videos_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )

        target_device = device or self.device
        target_dtype = dtype or self.text_encoder.dtype

        pos_list = [prompt] if isinstance(prompt, str) else list(prompt)
        pos_clean = [self._prompt_clean(p) for p in pos_list]
        batch_size = len(pos_clean)

        neg_in = negative_prompt or ""
        neg_list = (
            batch_size * [neg_in] if isinstance(neg_in, str) else list(neg_in)
        )
        neg_clean = [self._prompt_clean(p or "") for p in neg_list]
        if len(neg_clean) != batch_size:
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

        text_inputs = self.tokenizer(
            pos_clean + neg_clean,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        ids = text_inputs.input_ids
        mask = text_inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()

        all_embeds = self.text_encoder(
            ids.to(target_device), mask.to(target_device)
        ).last_hidden_state
        all_embeds = all_embeds.to(dtype=target_dtype, device=target_device)

        prompt_embeds = _pad_and_repeat_embeds(
            all_embeds[:batch_size],
            seq_lens[:batch_size],
            max_sequence_length,
            num_videos_per_prompt,
            batch_size,
        )
        negative_prompt_embeds = _pad_and_repeat_embeds(
            all_embeds[batch_size:],
            seq_lens[batch_size:],
            max_sequence_length,
            num_videos_per_prompt,
            batch_size,
        )
        return prompt_embeds, negative_prompt_embeds

    setattr(_batched_encode_prompt, _PATCHED, True)
    Wan22Pipeline._tpu_orig_encode_prompt = orig_encode  # type: ignore[attr-defined]
    Wan22Pipeline.encode_prompt = _batched_encode_prompt  # type: ignore[method-assign]
    logger.info(
        "Applied TPU patch: %s (batched CFG text encoding).",
        WAN_BATCH_TEXT_ENCODE_ENV,
    )
