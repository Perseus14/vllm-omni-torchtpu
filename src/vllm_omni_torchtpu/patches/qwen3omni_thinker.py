# Copyright 2026 Google LLC
# Copyright 2025 The Qwen team.
# Copyright 2023 The vLLM team.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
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
"""TPU static-shape bucketing patch for ``Qwen3OmniMoeAudioEncoder``.

Hooks ``forward_with_encoder_metadata`` using host ``chunk_lengths`` and
``aftercnn_lens`` from ``prepare_encoder_metadata`` so both
``_process_audio_input`` and ``forward`` split clips along 128-window
boundaries, pack into power-of-2 buckets ``(8, 16, 32, 64, 128)``, and execute
one ``torch.compile(backend="tpu", fullgraph=True, dynamic=False)`` graph per
bucket.

TODO(https://github.com/vllm-project/vllm-omni/issues/12465): remove once
Omni models expose TPU-compatible audio encoding via ``SupportsEncoderCudaGraph``
and ``MMEncoderManager`` supports native TPU audio bucketing (also tracked in
vllm-project/vllm-omni#7452 and vllm-project/vllm-omni#9566).
"""

from __future__ import annotations

import functools
import itertools
import types
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from vllm.utils.math_utils import cdiv
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

_QWEN3_OMNI_ARCHS = frozenset(
    {
        "Qwen3OmniMoeForConditionalGeneration",
        "Qwen3OmniMoeThinkerForConditionalGeneration",
    }
)
# 128 100-frame windows = 1,664 (13 * 128) post-CNN tokens: Pallas FlashAttention
# 128-token block multiple before quadratic 2D masked-tile overhead grows at 256+.
_AUDIO_CHUNK_BUCKETS: tuple[int, ...] = (8, 16, 32, 64, 128)
# Fixed 128-entry int32 buffer (512 B); reserves leading 0 + trailing sentinel.
_CU_SEQLENS_BLOCK_SIZE = 128
_CU_SEQLENS_RESERVED_ENTRIES = 2
_AUDIO_BUCKET_FN_IDS = itertools.count()


class _AudioSlice(NamedTuple):
    """Contiguous frame range of an audio clip fitting within one bucket."""

    frame_start: int
    frame_len: int
    num_chunks: int
    valid_tokens: int


def _pad_cu_seqlens(
    cu_cpu: list[int], padded_total: int, device: torch.device
) -> torch.Tensor:
    """Pad ``cu_seqlens`` to ``_CU_SEQLENS_BLOCK_SIZE`` with ``padded_total``."""
    pad_len = _CU_SEQLENS_BLOCK_SIZE - len(cu_cpu)
    assert pad_len > 0 or (pad_len == 0 and cu_cpu[-1] == padded_total), (
        f"cu_seqlens length ({len(cu_cpu)}) exceeds {_CU_SEQLENS_BLOCK_SIZE}."
    )
    return torch.tensor(cu_cpu + [padded_total] * pad_len, dtype=torch.int32).to(
        device=device
    )


@functools.cache
def _chunks_per_attn_window(
    n_window_infer: int, window_size: int, max_bucket: int
) -> int:
    """Return CNN chunks per attention window, rejecting misaligned geometries."""
    if n_window_infer <= 0 or n_window_infer % window_size != 0:
        raise ValueError(
            f"n_window_infer ({n_window_infer}) must be a positive multiple "
            f"of 2 * n_window ({window_size})."
        )
    chunks = n_window_infer // window_size
    if max_bucket % chunks != 0:
        raise ValueError(
            f"max_bucket ({max_bucket}) must be divisible by {chunks} "
            "to preserve attention window boundaries."
        )
    max_entries = max_bucket // chunks + _CU_SEQLENS_RESERVED_ENTRIES
    if max_entries > _CU_SEQLENS_BLOCK_SIZE:
        raise ValueError(
            f"{max_bucket}-window clip needs {max_entries} cu_seqlens entries, "
            f"exceeding _CU_SEQLENS_BLOCK_SIZE ({_CU_SEQLENS_BLOCK_SIZE})."
        )
    return chunks


def _tokens_per_chunk(encoder: Any, window_size: int) -> int:
    """Return cached post-CNN token count for one full ``window_size`` chunk."""
    cache = encoder.__dict__.setdefault("_tpu_tokens_per_chunk", {})
    if window_size not in cache:
        cache[window_size] = int(encoder._get_cnn_output_lengths(window_size))
    return cache[window_size]


def _extract_audio_slices(
    chunk_lengths: Sequence[int],
    aftercnn_lens: Sequence[int],
    window_size: int,
    tokens_per_chunk: int,
    max_bucket: int,
) -> tuple[list[_AudioSlice], int]:
    """Validate host metadata and split clips into ``<= max_bucket`` frame slices."""
    chunk_lens = [int(c) for c in chunk_lengths]
    aftercnn_list = [int(a) for a in aftercnn_lens]
    if any(c <= 0 or c > window_size for c in chunk_lens):
        raise ValueError(
            f"chunk_lengths entries must be in [1, {window_size}], got {chunk_lens}."
        )
    if any(a < 0 for a in aftercnn_list):
        raise ValueError(
            f"aftercnn_lens entries must be non-negative, got {aftercnn_list}."
        )

    slices: list[_AudioSlice] = []
    chunk_offset = 0
    frame_offset = 0
    for clip_tokens in aftercnn_list:
        if clip_tokens == 0:
            continue
        num_chunks = cdiv(clip_tokens, tokens_per_chunk)
        clip_chunks = chunk_lens[chunk_offset : chunk_offset + num_chunks]
        if len(clip_chunks) != num_chunks:
            raise ValueError(
                f"chunk_lengths has {len(chunk_lens)} chunks, but aftercnn_lens "
                f"requires at least {chunk_offset + num_chunks} chunks."
            )
        if any(c != window_size for c in clip_chunks[:-1]):
            raise ValueError(
                f"Non-final chunks in clip must equal window_size ({window_size}), "
                f"got {clip_chunks}."
            )
        clip_len = sum(clip_chunks)
        for chunk_start in range(0, num_chunks, max_bucket):
            slice_chunks = min(max_bucket, num_chunks - chunk_start)
            clip_frame_offset = chunk_start * window_size
            clip_token_offset = chunk_start * tokens_per_chunk
            slices.append(
                _AudioSlice(
                    frame_start=frame_offset + clip_frame_offset,
                    frame_len=min(
                        slice_chunks * window_size, clip_len - clip_frame_offset
                    ),
                    num_chunks=slice_chunks,
                    valid_tokens=min(
                        slice_chunks * tokens_per_chunk,
                        clip_tokens - clip_token_offset,
                    ),
                )
            )
        chunk_offset += num_chunks
        frame_offset += clip_len

    if chunk_offset != len(chunk_lens):
        raise ValueError(
            f"chunk_lengths has {len(chunk_lens)} chunks, but aftercnn_lens "
            f"accounted for {chunk_offset} chunks."
        )
    return slices, frame_offset


def _group_audio_slices(
    slices: Sequence[_AudioSlice], max_bucket: int, window_aftercnn: int
) -> list[list[_AudioSlice]]:
    """Greedily pack slices into groups fitting ``max_bucket`` and ``cu_seqlens``."""
    groups: list[list[_AudioSlice]] = []
    current_group: list[_AudioSlice] = []
    current_chunks = 0
    current_cu_entries = _CU_SEQLENS_RESERVED_ENTRIES
    for item in slices:
        item_cu_entries = cdiv(item.valid_tokens, window_aftercnn) + 1
        if current_group and (
            current_chunks + item.num_chunks > max_bucket
            or current_cu_entries + item_cu_entries > _CU_SEQLENS_BLOCK_SIZE
        ):
            groups.append(current_group)
            current_group = []
            current_chunks = 0
            current_cu_entries = _CU_SEQLENS_RESERVED_ENTRIES
        current_group.append(item)
        current_chunks += item.num_chunks
        current_cu_entries += item_cu_entries
    if current_group:
        groups.append(current_group)
    return groups


def _build_bucket_inputs(
    feats_u8_np: np.ndarray,
    dtype: torch.dtype,
    group: Sequence[_AudioSlice],
    window_size: int,
    tokens_per_chunk: int,
    window_aftercnn: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]], int]:
    """Pack one slice group into a static bucket tensor and ``cu_seqlens``."""
    mel_bins = feats_u8_np.shape[0]
    elem_size = dtype.itemsize
    row_bytes = window_size * elem_size
    group_chunks = sum(item.num_chunks for item in group)
    bucket_chunks = next(b for b in _AUDIO_CHUNK_BUCKETS if group_chunks <= b)
    # Single-threaded NumPy packing avoids PyTorch OpenMP overhead on small copies.
    # TODO(vllm-project/vllm-omni-torchtpu#72): revisit host-buffer reuse once
    # input_audio_features stays on host (fresh buffers avoid aliasing across
    # async multi-pass uploads).
    padded_np = np.zeros((bucket_chunks, 1, mel_bins, row_bytes), dtype=np.uint8)
    cu_list = [0]
    valid_spans: list[tuple[int, int]] = []
    chunk_offset = 0
    for idx, item in enumerate(group):
        full_chunks, tail_frames = divmod(item.frame_len, window_size)
        if full_chunks:
            start_byte = item.frame_start * elem_size
            padded_np[chunk_offset : chunk_offset + full_chunks, 0] = (
                feats_u8_np[:, start_byte : start_byte + full_chunks * row_bytes]
                .reshape(mel_bins, full_chunks, row_bytes)
                .transpose(1, 0, 2)
            )
        if tail_frames:
            tail_bytes = tail_frames * elem_size
            tail_start_byte = (item.frame_start + full_chunks * window_size) * elem_size
            padded_np[chunk_offset + full_chunks, 0, :, :tail_bytes] = feats_u8_np[
                :, tail_start_byte : tail_start_byte + tail_bytes
            ]
        row_start = chunk_offset * tokens_per_chunk
        row_valid_end = row_start + item.valid_tokens
        row_chunk_end = (chunk_offset + item.num_chunks) * tokens_per_chunk
        if valid_spans and valid_spans[-1][1] == row_start:
            valid_spans[-1] = (valid_spans[-1][0], row_valid_end)
        else:
            valid_spans.append((row_start, row_valid_end))
        cu_list.extend(
            range(row_start + window_aftercnn, row_valid_end, window_aftercnn)
        )
        cu_list.append(row_valid_end)
        # Fence dead tail tokens of a partial chunk before the next packed slice.
        if idx + 1 < len(group) and row_valid_end < row_chunk_end:
            cu_list.append(row_chunk_end)
        chunk_offset += item.num_chunks

    padded_tensor = torch.from_numpy(padded_np).view(dtype).to(device=device)
    cu_seqlens = _pad_cu_seqlens(cu_list, bucket_chunks * tokens_per_chunk, device)
    return padded_tensor, cu_seqlens, valid_spans, bucket_chunks


def _run_static_bucket_pass(
    encoder: Any, padded_feature: torch.Tensor, cu_seqlens: torch.Tensor
) -> torch.Tensor:
    """Execute one static-shape Conv2d + Transformer + MLP pass.

    Copied from upstream ``vllm-omni@0.34.0``
    (``Qwen3OmniMoeAudioEncoder.forward_chunks``) with TPU edits noted inline.
    """
    # TPU: caller passes 4D [batch, 1, freq, time] directly with batch <= max_bucket.
    padded_embed = F.gelu(encoder.conv2d1(padded_feature))
    padded_embed = F.gelu(encoder.conv2d2(padded_embed))
    padded_embed = F.gelu(encoder.conv2d3(padded_embed))
    batch_size, channels, freq_bins, time_steps = padded_embed.size()
    padded_embed = (
        padded_embed.permute(0, 3, 1, 2)
        .contiguous()
        .view(batch_size, time_steps, channels * freq_bins)
    )
    padded_embed, _ = encoder.conv_out(padded_embed)
    # TPU: move positional_embedding explicitly to padded_embed.device and dtype.
    pos_embed = (
        encoder.positional_embedding.positional_embedding[: padded_embed.shape[1], :]
        .unsqueeze(0)
        .to(device=padded_embed.device, dtype=padded_embed.dtype)
    )
    # TPU: flatten static [batch * time, dim] instead of dynamic index_select.
    hidden = (padded_embed + pos_embed).reshape(batch_size * time_steps, -1)
    # TPU: pass max_seqlen=None to avoid host sync inside fullgraph torch.compile.
    for layer in encoder.layers:
        hidden = layer(hidden, cu_seqlens, None)
    hidden, _ = encoder.proj1(encoder.ln_post(hidden))
    hidden, _ = encoder.proj2(encoder.act(hidden))
    return hidden


def _get_compiled_bucket_fn(
    encoder: Any, bucket_chunks: int
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Cache one ``torch.compile(backend="tpu")`` callable with a unique CodeType.

    ``vllm-omni@0.34.0`` gates ``_enable_audio_encoder_cudagraph`` on CUDA with
    a 1-window cap (104 tokens at ``n_window_infer=800``; 52 at ``400``),
    blocking direct ``MMEncoderManager`` reuse.
    """
    cache: dict[
        tuple[int, torch.dtype], Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    ] = encoder.__dict__.setdefault("_tpu_compiled_buckets", {})
    key = (bucket_chunks, encoder.dtype)
    compiled_fn = cache.get(key)
    if compiled_fn is None:

        def _bucket_forward(x_in: torch.Tensor, cu_in: torch.Tensor) -> torch.Tensor:
            return _run_static_bucket_pass(encoder, x_in, cu_in)

        fn_id = next(_AUDIO_BUCKET_FN_IDS)
        unique_fn = types.FunctionType(
            _bucket_forward.__code__.replace(
                co_name=f"_audio_bucket_{bucket_chunks}_{fn_id}"
            ),
            _bucket_forward.__globals__,
            name=f"_audio_bucket_{bucket_chunks}",
            closure=_bucket_forward.__closure__,
        )
        compiled_fn = torch.compile(
            unique_fn, backend="tpu", fullgraph=True, dynamic=False
        )
        cache[key] = compiled_fn
    return compiled_fn


def _prepare_audio_encoder_metadata(
    self: Any, feature_lens: Sequence[int] | torch.Tensor
) -> dict[str, list[int]]:
    # Upstream prepare_encoder_metadata also builds valid_index and cu_seqlens
    # and copies both from CPU to TPU via async_tensor_h2d. Our bucketed forward
    # path builds its own fixed-size padded cu_seqlens and slices valid outputs
    # directly, so only compute chunk_lengths and aftercnn_lens on CPU here.
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
        _get_feat_extract_output_lengths,
    )

    chunk_size = self.n_window * 2
    chunk_lengths: list[int] = []
    aftercnn_lens: list[int] = []
    for raw_len in torch.as_tensor(feature_lens).tolist():
        length = int(raw_len)
        if length < 0:
            raise ValueError(
                f"feature_lens entries must be non-negative, got {length}."
            )
        if length == 0:
            aftercnn_lens.append(0)
            continue
        num_chunks = cdiv(length, chunk_size)
        chunk_lengths.extend([chunk_size] * (num_chunks - 1))
        chunk_lengths.append(length - chunk_size * (num_chunks - 1))
        aftercnn_lens.append(int(_get_feat_extract_output_lengths(length)))
    return {"chunk_lengths": chunk_lengths, "aftercnn_lens": aftercnn_lens}


def _padded_audio_forward_with_encoder_metadata(
    self: Any, input_features: torch.Tensor, metadata: Mapping[str, Any]
) -> torch.Tensor:
    """Run ``Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata`` in buckets."""
    window_size = self.n_window * 2
    max_bucket = _AUDIO_CHUNK_BUCKETS[-1]
    conv_chunksize = getattr(self, "conv_chunksize", None)
    if conv_chunksize is not None and max_bucket > conv_chunksize:
        raise ValueError(
            f"max_bucket ({max_bucket}) exceeds conv_chunksize ({conv_chunksize})."
        )
    chunks_per_window = _chunks_per_attn_window(
        self.n_window_infer, window_size, max_bucket
    )
    tokens_per_chunk = _tokens_per_chunk(self, window_size)
    slices, total_frames = _extract_audio_slices(
        metadata["chunk_lengths"],
        metadata["aftercnn_lens"],
        window_size,
        tokens_per_chunk,
        max_bucket,
    )
    device = self.device
    dtype = self.dtype
    if not slices:
        return torch.empty((0, self.proj2.output_size), device=device, dtype=dtype)
    if input_features.ndim != 2 or input_features.shape[1] < total_frames:
        raise ValueError(
            f"Expected 2D input_features with >= {total_frames} frames, "
            f"got shape {tuple(input_features.shape)}."
        )

    # TODO(vllm-project/vllm-omni-torchtpu#72): keep input_audio_features on
    # host before audio encoding to eliminate the D2H round-trip.
    cpu_features = input_features.to(device="cpu", dtype=dtype).detach().contiguous()
    feats_u8_np = cpu_features.view(torch.uint8).numpy()
    window_aftercnn = tokens_per_chunk * chunks_per_window
    groups = _group_audio_slices(slices, max_bucket, window_aftercnn)
    is_tpu = device.type == "tpu"
    use_compiled = is_tpu and not self._tpu_enforce_eager
    outputs: list[torch.Tensor] = []
    for group in groups:
        padded_features, cu_seqlens, valid_spans, bucket_chunks = _build_bucket_inputs(
            feats_u8_np,
            dtype,
            group,
            window_size,
            tokens_per_chunk,
            window_aftercnn,
            device,
        )
        hidden = (
            _get_compiled_bucket_fn(self, bucket_chunks)(padded_features, cu_seqlens)
            if use_compiled
            else _run_static_bucket_pass(self, padded_features, cu_seqlens)
        )
        if is_tpu:
            synchronize_tensors(hidden, wait=False)
        outputs.extend(hidden[start:end] for start, end in valid_spans)
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


def maybe_patch_qwen3_omni_thinker(
    architectures: Sequence[str] | None = None, *, enforce_eager: bool = False
) -> bool:
    """Apply TPU patches when a Qwen3-Omni Thinker architecture is loaded.

    Args:
        architectures: Architecture names, or ``None`` to skip patching.
        enforce_eager: Whether patched bucket passes stay eager on TPU.

    Returns:
        ``True`` if newly patched, ``False`` if skipped or already patched.
    """
    if not architectures or not _QWEN3_OMNI_ARCHS.intersection(architectures):
        return False
    from vllm_omni.model_executor.models.qwen3_omni import qwen3_omni_moe_thinker

    encoder_cls = qwen3_omni_moe_thinker.Qwen3OmniMoeAudioEncoder
    encoder_cls._tpu_enforce_eager = enforce_eager
    if (
        encoder_cls.forward_with_encoder_metadata
        is _padded_audio_forward_with_encoder_metadata
        and encoder_cls.prepare_encoder_metadata is _prepare_audio_encoder_metadata
    ):
        return False
    encoder_cls.prepare_encoder_metadata = _prepare_audio_encoder_metadata
    encoder_cls.forward_with_encoder_metadata = (
        _padded_audio_forward_with_encoder_metadata
    )
    logger.info("Applied TPU patch: Qwen3-Omni Thinker audio encoder static bucketing.")
    return True


def _reachable_audio_buckets(
    audio_tower: Any, max_audio_tokens: int
) -> tuple[int, ...]:
    """Return audio buckets reachable within ``max_audio_tokens`` (multi-clip safe)."""
    if max_audio_tokens <= 0:
        return ()
    tokens_per_chunk = _tokens_per_chunk(audio_tower, audio_tower.n_window * 2)
    max_partial_clips = (_CU_SEQLENS_BLOCK_SIZE - _CU_SEQLENS_RESERVED_ENTRIES) // 2
    partial_clips = min(max_audio_tokens, max_partial_clips)
    max_chunks = partial_clips + (max_audio_tokens - partial_clips) // tokens_per_chunk
    last_bucket = next(
        (b for b in _AUDIO_CHUNK_BUCKETS if max_chunks <= b), _AUDIO_CHUNK_BUCKETS[-1]
    )
    return tuple(b for b in _AUDIO_CHUNK_BUCKETS if b <= last_bucket)


@torch.no_grad()
def maybe_precompile_qwen3_omni_audio_encoder(
    model: Any,
    max_audio_tokens: int,
    *,
    timed: Callable[[str], AbstractContextManager[Any]] | None = None,
) -> tuple[int, ...]:
    """Precompile reachable static audio buckets if a patched encoder is loaded.

    Args:
        model: Stage model exposing ``audio_tower`` directly or via ``thinker``.
        max_audio_tokens: Per-step audio token budget (``<= 0`` skips warmup).
        timed: Optional timer context factory (``None`` disables timing).

    Returns:
        Warmed bucket chunk counts, or ``()`` when warmup is skipped.
    """
    audio_tower = getattr(getattr(model, "thinker", None) or model, "audio_tower", None)
    if audio_tower is None or getattr(audio_tower, "_tpu_enforce_eager", False):
        return ()
    forward_with_metadata = getattr(audio_tower, "forward_with_encoder_metadata", None)
    if (
        getattr(forward_with_metadata, "__func__", forward_with_metadata)
        is not _padded_audio_forward_with_encoder_metadata
    ):
        logger.warning_once(
            "Skipping Qwen3-Omni audio encoder warmup: %s is not patched with "
            "static bucketing.",
            type(audio_tower).__name__,
        )
        return ()
    buckets = _reachable_audio_buckets(audio_tower, max_audio_tokens)
    if not buckets:
        return ()
    dtype = audio_tower.dtype
    window_size = audio_tower.n_window * 2
    tokens_per_chunk = _tokens_per_chunk(audio_tower, window_size)
    timer = timed("multimodal audio encoder") if timed is not None else nullcontext()
    with timer:
        for bucket in buckets:
            num_frames = bucket * window_size
            features = torch.zeros((audio_tower.num_mel_bins, num_frames), dtype=dtype)
            metadata = {
                "chunk_lengths": [window_size] * bucket,
                "aftercnn_lens": [bucket * tokens_per_chunk],
            }
            output = audio_tower.forward_with_encoder_metadata(features, metadata)
            if output.device.type == "tpu":
                synchronize_tensors(output)
    return buckets
