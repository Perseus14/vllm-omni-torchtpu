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
"""TPU vs. float32 CPU parity and recompile tests for the Qwen3-Omni Audio Encoder."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from transformers import Qwen3OmniMoeAudioEncoderConfig
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder as HfQwen3OmniMoeAudioEncoder,
)
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeAudioEncoder,
    _get_feat_extract_output_lengths,
)

from tests.omni_test_utils import (
    assert_all_loaded,
    assert_parity,
    restore_class_attrs,
)
from vllm_omni_torchtpu.patches.qwen3omni_thinker import (
    _padded_audio_forward_with_encoder_metadata,
    maybe_patch_qwen3_omni_thinker,
    maybe_precompile_qwen3_omni_audio_encoder,
)

AUDIO_CONFIG = Qwen3OmniMoeAudioEncoderConfig(
    num_mel_bins=128,
    d_model=128,
    encoder_layers=2,
    encoder_attention_heads=4,
    encoder_ffn_dim=256,
    downsample_hidden_size=64,
    output_dim=128,
    n_window=50,
    n_window_infer=400,
)

# Exercises all 5 buckets (8, 16, 32, 64, 128), sub-second odd/even CNN widths
# ([50], [79]), multi-clip packing ([800, 801], [801, 800], [2000, 2000]), and
# >128 multi-pass splits with dead-segment isolation ([12801, 200], [25601, 200]).
PARITY_CASES = [
    pytest.param([50], [8], id="50"),
    pytest.param([79], [8], id="79"),
    pytest.param([800], [8], id="800"),
    pytest.param([801], [16], id="801"),
    pytest.param([800, 801], [32], id="800_801"),
    pytest.param([801, 800], [32], id="801_800"),
    pytest.param([2000, 2000], [64], id="2000_2000"),
    pytest.param([12800], [128], id="12800"),
    pytest.param([12801, 200], [128, 8], id="12801_200"),
    pytest.param([25601, 200], [128, 128, 8], id="25601_200"),
]

# (max relative L2, max abs) vs float32 HF CPU reference on TPU v6e and v7x.
ATTN_LIMITS = (1.0e-2, 3.0e-3)
LAYER_LIMITS = (8.0e-3, 5.5e-2)
END_TO_END_LIMITS = (1.5e-2, 3.5e-3)

_PATCHED_ATTRS = (
    "forward_with_encoder_metadata",
    "prepare_encoder_metadata",
    "_tpu_enforce_eager",
)


class _TrackingBuckets(
    dict[tuple[int, torch.dtype], Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]
):
    """Dict subclass recording each compiled bucket key used during a forward call."""

    def __init__(self) -> None:
        super().__init__()
        self.used: list[int] = []

    def get(self, key: tuple[int, torch.dtype], default: Any = None) -> Any:
        val = super().get(key, default)
        if val is not None:
            self.used.append(key[0])
        return val

    def __setitem__(
        self,
        key: tuple[int, torch.dtype],
        value: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> None:
        self.used.append(key[0])
        super().__setitem__(key, value)


def _make_mel_features(n_frames: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(AUDIO_CONFIG.num_mel_bins, n_frames, generator=generator)


def _run_tpu_audio_with_metadata(
    encoder: Qwen3OmniMoeAudioEncoder,
    clip_lengths: list[int],
    *,
    features: torch.Tensor | None = None,
) -> torch.Tensor:
    if features is None:
        features = torch.cat(
            [_make_mel_features(n, seed=idx) for idx, n in enumerate(clip_lengths)],
            dim=1,
        )
    metadata = encoder.prepare_encoder_metadata(clip_lengths)
    out = encoder.forward_with_encoder_metadata(
        features.to(device="tpu", dtype=torch.bfloat16), metadata
    )
    torch.accelerator.synchronize()
    return out


def _assert_audio_parity(
    tpu: Qwen3OmniMoeAudioEncoder,
    ref: HfQwen3OmniMoeAudioEncoder,
    clip_lengths: list[int],
    *,
    label: str,
    features: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> None:
    if features is None:
        features = torch.cat(
            [_make_mel_features(n, seed=idx) for idx, n in enumerate(clip_lengths)],
            dim=1,
        )
    ref_lens = torch.tensor(clip_lengths, dtype=torch.long)
    reference = ref(features, ref_lens).last_hidden_state
    if out is None:
        out = _run_tpu_audio_with_metadata(tpu, clip_lengths, features=features)
    expected_tokens = int(_get_feat_extract_output_lengths(ref_lens).sum())
    assert out.device.type == "tpu"
    assert out.shape == (expected_tokens, AUDIO_CONFIG.output_dim)
    assert_parity(
        out,
        reference,
        name=label,
        max_rel_l2=END_TO_END_LIMITS[0],
        max_abs=END_TO_END_LIMITS[1],
    )


@pytest.fixture(scope="module")
def encoders(
    omni_ctx: None,
) -> Iterator[
    tuple[
        Qwen3OmniMoeAudioEncoder,
        HfQwen3OmniMoeAudioEncoder,
        Callable[..., torch.Tensor],
        Callable[..., Any],
    ]
]:
    if not torch.accelerator.is_available():
        pytest.fail("Needs a TPU.")

    cls = Qwen3OmniMoeAudioEncoder
    upstream_forward_with_metadata = cls.forward_with_encoder_metadata
    upstream_prepare_metadata = cls.prepare_encoder_metadata
    assert (
        upstream_forward_with_metadata
        is not _padded_audio_forward_with_encoder_metadata
    )

    with restore_class_attrs(cls, _PATCHED_ATTRS):
        maybe_patch_qwen3_omni_thinker(["Qwen3OmniMoeForConditionalGeneration"])
        assert (
            cls.forward_with_encoder_metadata
            is _padded_audio_forward_with_encoder_metadata
        )

        torch.manual_seed(0)
        ref = HfQwen3OmniMoeAudioEncoder(AUDIO_CONFIG).eval()

        tpu = cls(AUDIO_CONFIG).eval()
        loaded = tpu.load_weights(ref.named_parameters())
        assert_all_loaded(loaded, tpu)
        tpu = tpu.to(device="tpu", dtype=torch.bfloat16)
        tpu._tpu_compiled_buckets = _TrackingBuckets()
        yield tpu, ref, upstream_forward_with_metadata, upstream_prepare_metadata


@contextmanager
def _assert_no_tpu_compiles(context: str) -> Iterator[None]:
    torch.accelerator.synchronize()
    xla_before = len(torch.tpu._get_cache_stats().per_entry_stats)
    dynamo_before = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    yield
    torch.accelerator.synchronize()
    xla_after = len(torch.tpu._get_cache_stats().per_entry_stats)
    dynamo_after = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    assert xla_after == xla_before, f"{context}: XLA {xla_before} -> {xla_after}"
    assert dynamo_after == dynamo_before, (
        f"{context}: Dynamo {dynamo_before} -> {dynamo_after}"
    )


@torch.no_grad()
def test_audio_encoder_layer_matches_cpu_reference(encoders) -> None:
    tpu, ref, _, _ = encoders
    generator = torch.Generator().manual_seed(0)
    hidden = torch.randn(105, AUDIO_CONFIG.d_model, generator=generator)
    cu_seqlens_cpu = torch.tensor([0, 104, 105], dtype=torch.int32)
    cu_seqlens_tpu = cu_seqlens_cpu.to("tpu")
    max_seqlen = 104

    ref_attn = ref.layers[0].self_attn(hidden, cu_seqlens_cpu, max_seqlen=max_seqlen)
    tpu_attn = tpu.layers[0].self_attn(
        hidden.to(device="tpu", dtype=torch.bfloat16),
        cu_seqlens_tpu,
        max_seqlen=max_seqlen,
    )
    assert_parity(
        tpu_attn,
        ref_attn,
        name="layers.0.self_attn",
        max_rel_l2=ATTN_LIMITS[0],
        max_abs=ATTN_LIMITS[1],
    )

    ref_layer = ref.layers[0](hidden, cu_seqlens_cpu, max_seqlen=max_seqlen)[0]
    tpu_layer = tpu.layers[0](
        hidden.to(device="tpu", dtype=torch.bfloat16),
        cu_seqlens_tpu,
        max_seqlen=max_seqlen,
    )
    assert_parity(
        tpu_layer,
        ref_layer,
        name="layers.0",
        max_rel_l2=LAYER_LIMITS[0],
        max_abs=LAYER_LIMITS[1],
    )


@pytest.mark.parametrize(
    ("max_audio_tokens", "expected_buckets", "probe_frames", "probe_bucket"),
    [(64, [8, 16, 32, 64], 250, 8), (8192, [8, 16, 32, 64, 128], 9500, 128)],
    ids=["budget_64", "budget_8192"],
)
@torch.no_grad()
def test_audio_encoder_precompile_warms_reachable_buckets_on_tpu(
    encoders,
    monkeypatch: pytest.MonkeyPatch,
    max_audio_tokens: int,
    expected_buckets: list[int],
    probe_frames: int,
    probe_bucket: int,
) -> None:
    """Verify runner audio precompile warms cold TPU buckets before unseen lengths."""
    tpu, ref, _, _ = encoders
    tracking = _TrackingBuckets()
    monkeypatch.setattr(tpu, "_tpu_compiled_buckets", tracking)

    warmed = maybe_precompile_qwen3_omni_audio_encoder(
        SimpleNamespace(audio_tower=tpu), max_audio_tokens
    )
    assert list(warmed) == expected_buckets
    assert tracking.used == expected_buckets
    assert sorted(bucket for bucket, _ in tracking) == expected_buckets

    features = _make_mel_features(probe_frames, seed=0)
    probe_key = (probe_bucket, tpu.dtype)
    compiled_fn_before = tracking[probe_key]
    tracking.used.clear()
    with _assert_no_tpu_compiles(f"precompiled bucket {probe_bucket}"):
        out = _run_tpu_audio_with_metadata(tpu, [probe_frames], features=features)
    assert tracking.used == [probe_bucket]
    assert tracking[probe_key] is compiled_fn_before
    _assert_audio_parity(
        tpu,
        ref,
        [probe_frames],
        label=f"precompiled audio encoder ({probe_frames} frames)",
        features=features,
        out=out,
    )


@pytest.mark.parametrize(("clip_lengths", "expected_buckets"), PARITY_CASES)
@torch.no_grad()
def test_audio_encoder_matches_cpu_reference(
    encoders, clip_lengths: list[int], expected_buckets: list[int]
) -> None:
    tpu, ref, _, _ = encoders
    tracking = tpu._tpu_compiled_buckets
    tracking.used.clear()
    _assert_audio_parity(
        tpu, ref, clip_lengths, label=f"audio encoder ({clip_lengths} frames)"
    )
    assert tracking.used == expected_buckets


@torch.no_grad()
def test_audio_encoder_forward_entrypoint_matches_cpu_reference(encoders) -> None:
    """Verify forward() with TPU feature_lens routes through static bucketing."""
    tpu, ref, _, _ = encoders
    clip_lengths = [800, 801]
    features = torch.cat(
        [_make_mel_features(n, seed=idx) for idx, n in enumerate(clip_lengths)],
        dim=1,
    )
    feature_lens = torch.tensor(clip_lengths, dtype=torch.long, device="tpu")
    aftercnn_lens = _get_feat_extract_output_lengths(
        torch.tensor(clip_lengths, dtype=torch.long)
    ).to("tpu")
    tracking = tpu._tpu_compiled_buckets
    tracking.used.clear()
    out = tpu(
        features.to(device="tpu", dtype=torch.bfloat16), feature_lens, aftercnn_lens
    )
    torch.accelerator.synchronize()
    assert tracking.used == [32]
    _assert_audio_parity(
        tpu,
        ref,
        clip_lengths,
        label="audio encoder forward() ([800, 801] frames)",
        features=features,
        out=out,
    )


@torch.no_grad()
def test_audio_encoder_empty_inputs_on_tpu(encoders) -> None:
    tpu, _, _, _ = encoders
    out = tpu.forward_with_encoder_metadata(
        torch.zeros((AUDIO_CONFIG.num_mel_bins, 0), device="tpu", dtype=torch.bfloat16),
        {"chunk_lengths": [], "aftercnn_lens": []},
    )
    assert out.device.type == "tpu"
    assert out.dtype == torch.bfloat16
    assert out.shape == (0, AUDIO_CONFIG.output_dim)


@torch.no_grad()
def test_audio_encoder_enforce_eager_on_tpu(
    encoders, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify enforce_eager=True skips bucket compilation while preserving parity."""
    tpu, ref, _, _ = encoders
    monkeypatch.setattr(Qwen3OmniMoeAudioEncoder, "_tpu_enforce_eager", True)
    monkeypatch.setattr(tpu, "_tpu_compiled_buckets", {})
    _assert_audio_parity(tpu, ref, [250], label="audio encoder eager (250 frames)")
    assert tpu._tpu_compiled_buckets == {}


@torch.no_grad()
def test_audio_encoder_static_bucketing_avoids_tpu_recompiles(
    encoders, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Varied clip lengths within a warmed bucket trigger 0 TPU recompiles."""
    tpu, _, upstream_forward_with_metadata, upstream_prepare_metadata = encoders
    _run_tpu_audio_with_metadata(tpu, [420])
    _run_tpu_audio_with_metadata(tpu, [920])

    with _assert_no_tpu_compiles("varied clip lengths within warmed buckets"):
        for clip_lengths in ([520], [620], [720], [1120], [1320], [1520]):
            _run_tpu_audio_with_metadata(tpu, clip_lengths)

    # Confirm unpatched upstream recompiles on a distinct length (non-vacuous).
    monkeypatch.setattr(
        Qwen3OmniMoeAudioEncoder,
        "forward_with_encoder_metadata",
        upstream_forward_with_metadata,
    )
    monkeypatch.setattr(
        Qwen3OmniMoeAudioEncoder,
        "prepare_encoder_metadata",
        upstream_prepare_metadata,
    )
    _run_tpu_audio_with_metadata(tpu, [420])
    before = len(torch.tpu._get_cache_stats().per_entry_stats)
    _run_tpu_audio_with_metadata(tpu, [620])
    assert len(torch.tpu._get_cache_stats().per_entry_stats) > before
