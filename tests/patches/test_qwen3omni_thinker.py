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
"""Unit tests for src/vllm_omni_torchtpu/patches/qwen3omni_thinker.py."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from transformers import Qwen3OmniMoeAudioEncoderConfig
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.attention import mm_encoder_attention
from vllm.v1.attention.ops.vit_attn_wrappers import torch_sdpa_wrapper
from vllm_omni.model_executor.models.qwen3_omni import qwen3_omni_moe_thinker
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeAudioEncoder,
    Qwen3OmniMoeConditionalGenerationMixin,
    _get_feat_extract_output_lengths,
)
from vllm_omni.model_executor.models.registry import _OMNI_MODELS

from tests.omni_test_utils import restore_class_attrs
from vllm_omni_torchtpu.patches import (
    apply_omni_ar_model_patches,
    precompile_omni_ar_encoders,
    qwen3omni_thinker,
)
from vllm_omni_torchtpu.patches.qwen3omni_thinker import (
    _AUDIO_CHUNK_BUCKETS,
    _CU_SEQLENS_BLOCK_SIZE,
    _QWEN3_OMNI_ARCHS,
    _chunks_per_attn_window,
    _extract_audio_slices,
    _get_compiled_bucket_fn,
    _padded_audio_forward_with_encoder_metadata,
    _prepare_audio_encoder_metadata,
    _reachable_audio_buckets,
    maybe_patch_qwen3_omni_thinker,
    maybe_precompile_qwen3_omni_audio_encoder,
)

TINY_AUDIO_CONFIG = Qwen3OmniMoeAudioEncoderConfig(
    num_mel_bins=16,
    d_model=32,
    encoder_layers=2,
    encoder_attention_heads=4,
    encoder_ffn_dim=64,
    downsample_hidden_size=16,
    output_dim=32,
    n_window=50,
    n_window_infer=400,
)
_PATCHED_ATTRS = (
    "forward_with_encoder_metadata",
    "prepare_encoder_metadata",
    "_tpu_enforce_eager",
)


def _make_timed_recorder(
    labels: list[str],
) -> Callable[[str], AbstractContextManager[None]]:
    def _timed(label: str) -> AbstractContextManager[None]:
        labels.append(label)
        return nullcontext()

    return _timed


@contextmanager
def _record_conv_buckets(encoder: Qwen3OmniMoeAudioEncoder) -> Iterator[list[int]]:
    seen: list[int] = []

    def _record_bucket(_module: Any, inputs: tuple[Any, ...]) -> None:
        seen.append(int(inputs[0].shape[0]))

    handle = encoder.conv2d1.register_forward_pre_hook(_record_bucket)
    try:
        yield seen
    finally:
        handle.remove()


@pytest.fixture
def patched_audio_encoder() -> Iterator[None]:
    with restore_class_attrs(Qwen3OmniMoeAudioEncoder, _PATCHED_ATTRS):
        maybe_patch_qwen3_omni_thinker(["Qwen3OmniMoeForConditionalGeneration"])
        yield


@pytest.fixture(scope="module")
def tiny_audio_encoder(omni_ctx: None) -> Iterator[Qwen3OmniMoeAudioEncoder]:
    torch.manual_seed(0)
    enc = Qwen3OmniMoeAudioEncoder(TINY_AUDIO_CONFIG).eval()
    with torch.no_grad():
        for name, param in enc.named_parameters():
            if "norm" in name and param.ndim == 1 and name.endswith("weight"):
                torch.nn.init.ones_(param)
            else:
                torch.nn.init.normal_(param, std=0.02)
    for module in enc.modules():
        if isinstance(module, CustomOp):
            module._forward_method = module.forward_native
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mm_encoder_attention, "vit_torch_sdpa_wrapper", torch_sdpa_wrapper)
        yield enc


@pytest.mark.parametrize(
    ("architectures", "expected"),
    [
        (["Qwen3OmniMoeForConditionalGeneration"], True),
        (["Qwen3OmniMoeThinkerForConditionalGeneration"], True),
        (["Qwen2_5OmniForConditionalGeneration"], False),
        (["LlamaForCausalLM"], False),
        ([], False),
        (None, False),
    ],
)
def test_maybe_patch_qwen3_omni_thinker_scoping(
    architectures: list[str] | None, expected: bool
) -> None:
    with restore_class_attrs(Qwen3OmniMoeAudioEncoder, _PATCHED_ATTRS):
        orig_forward = Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata
        orig_prepare = Qwen3OmniMoeAudioEncoder.prepare_encoder_metadata
        assert maybe_patch_qwen3_omni_thinker(architectures) is expected
        if expected:
            assert (
                Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata
                is _padded_audio_forward_with_encoder_metadata
            )
            assert (
                Qwen3OmniMoeAudioEncoder.prepare_encoder_metadata
                is _prepare_audio_encoder_metadata
            )
            assert Qwen3OmniMoeAudioEncoder._tpu_enforce_eager is False
            assert (
                apply_omni_ar_model_patches(architectures, enforce_eager=True) is False
            )
            assert Qwen3OmniMoeAudioEncoder._tpu_enforce_eager is True
        else:
            assert (
                Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata is orig_forward
            )
            assert Qwen3OmniMoeAudioEncoder.prepare_encoder_metadata is orig_prepare


def test_qwen3_omni_archs_pinned_to_omni_registry() -> None:
    assert _QWEN3_OMNI_ARCHS.issubset(_OMNI_MODELS)
    qwen3_omni_registered = {
        arch for arch, (pkg, _, _) in _OMNI_MODELS.items() if pkg == "qwen3_omni"
    }
    non_thinker_archs = {
        "Qwen3OmniMoeTalkerForConditionalGeneration",
        "Qwen3OmniMoeCode2Wav",
    }
    assert qwen3_omni_registered == _QWEN3_OMNI_ARCHS | non_thinker_archs


def test_prepare_encoder_metadata_patch_skips_device_uploads(
    patched_audio_encoder: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_h2d(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("async_tensor_h2d must not be called")

    monkeypatch.setattr(qwen3_omni_moe_thinker, "async_tensor_h2d", _fail_h2d)
    fake_encoder = SimpleNamespace(n_window=50)
    meta = Qwen3OmniMoeAudioEncoder.prepare_encoder_metadata(
        fake_encoder, [50, 200, 0, 801]
    )
    assert meta == {
        "chunk_lengths": [50, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 1],
        "aftercnn_lens": [7, 26, 0, 105],
    }
    assert (
        Qwen3OmniMoeAudioEncoder.prepare_encoder_metadata(
            fake_encoder, torch.tensor([50, 200, 0, 801])
        )
        == meta
    )
    assert Qwen3OmniMoeAudioEncoder.prepare_encoder_metadata(fake_encoder, []) == {
        "chunk_lengths": [],
        "aftercnn_lens": [],
    }
    with pytest.raises(ValueError, match="non-negative"):
        Qwen3OmniMoeAudioEncoder.prepare_encoder_metadata(fake_encoder, [-1])


@pytest.mark.parametrize(
    "clip_lengths",
    [[800, 801], [12801, 200]],
    ids=["800_801", "12801_200"],
)
@torch.no_grad()
def test_audio_encoder_matches_upstream_cpu(
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    clip_lengths: list[int],
) -> None:
    """Float32 CPU parity vs. upstream forward_with_encoder_metadata (no TPU)."""
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(
        TINY_AUDIO_CONFIG.num_mel_bins, sum(clip_lengths), generator=generator
    )
    upstream_prepare = Qwen3OmniMoeAudioEncoder.prepare_encoder_metadata
    upstream_forward = Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata
    assert upstream_forward is not _padded_audio_forward_with_encoder_metadata

    upstream_meta = upstream_prepare(tiny_audio_encoder, clip_lengths)
    expected = upstream_forward(tiny_audio_encoder, features, upstream_meta)

    with restore_class_attrs(Qwen3OmniMoeAudioEncoder, _PATCHED_ATTRS):
        maybe_patch_qwen3_omni_thinker(["Qwen3OmniMoeForConditionalGeneration"])
        patched_meta = tiny_audio_encoder.prepare_encoder_metadata(clip_lengths)
        actual = tiny_audio_encoder.forward_with_encoder_metadata(
            features, patched_meta
        )

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


_FULL_WIN_CU = list(range(0, 1665, 52))


@pytest.mark.parametrize(
    ("clip_lengths", "expected_buckets", "expected_cu_seqlens"),
    [
        pytest.param([50], [8], [[0, 7]], id="50"),
        pytest.param([800], [8], [[0, 52, 104]], id="800"),
        pytest.param([801], [16], [[0, 52, 104, 105]], id="801"),
        pytest.param([800, 801], [32], [[0, 52, 104, 156, 208, 209]], id="800_801"),
        pytest.param(
            [801, 800], [32], [[0, 52, 104, 105, 117, 169, 221]], id="801_800"
        ),
        pytest.param([2000, 2000], [64], [list(range(0, 521, 52))], id="2000_2000"),
        pytest.param([12800], [128], [_FULL_WIN_CU], id="12800"),
        pytest.param([12801, 200], [128, 8], [_FULL_WIN_CU, [0, 1, 13, 39]], id="mp2"),
        pytest.param(
            [25601, 200],
            [128, 128, 8],
            [_FULL_WIN_CU, _FULL_WIN_CU, [0, 1, 13, 39]],
            id="mp3",
        ),
    ],
)
@torch.no_grad()
def test_audio_encoder_static_bucketing_and_packing(
    patched_audio_encoder: None,
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    clip_lengths: list[int],
    expected_buckets: list[int],
    expected_cu_seqlens: list[list[int]],
) -> None:
    seen_cu: list[list[int]] = []

    def _record_cu_prefix(_module: Any, inputs: tuple[Any, ...]) -> None:
        assert inputs[1].dtype == torch.int32
        values = inputs[1].tolist()
        assert len(values) == _CU_SEQLENS_BLOCK_SIZE
        seen_cu.append(
            [
                int(val)
                for idx, val in enumerate(values)
                if idx == 0 or val != values[idx - 1]
            ]
        )

    layer_handle = tiny_audio_encoder.layers[0].register_forward_pre_hook(
        _record_cu_prefix
    )
    try:
        with _record_conv_buckets(tiny_audio_encoder) as seen_buckets:
            feats = torch.randn(TINY_AUDIO_CONFIG.num_mel_bins, sum(clip_lengths))
            meta = tiny_audio_encoder.prepare_encoder_metadata(clip_lengths)
            out = tiny_audio_encoder.forward_with_encoder_metadata(feats, meta)
    finally:
        layer_handle.remove()

    expected_tok = sum(int(_get_feat_extract_output_lengths(n)) for n in clip_lengths)
    assert out.shape == (expected_tok, TINY_AUDIO_CONFIG.output_dim)
    assert seen_buckets == expected_buckets
    for got, expected, bucket in zip(
        seen_cu, expected_cu_seqlens, expected_buckets, strict=True
    ):
        padded = bucket * 13
        assert got == (expected if expected[-1] == padded else [*expected, padded])


@torch.no_grad()
def test_process_audio_input_uses_static_bucketing(
    patched_audio_encoder: None, tiny_audio_encoder: Qwen3OmniMoeAudioEncoder
) -> None:
    with _record_conv_buckets(tiny_audio_encoder) as seen_buckets:
        outputs = Qwen3OmniMoeConditionalGenerationMixin._process_audio_input(
            SimpleNamespace(audio_tower=tiny_audio_encoder),
            {
                "input_features": torch.randn(TINY_AUDIO_CONFIG.num_mel_bins, 1601),
                "audio_feature_lengths": torch.tensor([800, 801], dtype=torch.long),
            },
        )
    assert seen_buckets == [32]
    assert [tuple(t.shape) for t in outputs] == [
        (104, TINY_AUDIO_CONFIG.output_dim),
        (105, TINY_AUDIO_CONFIG.output_dim),
    ]


@pytest.mark.parametrize(
    ("chunk_lengths", "aftercnn_lens"),
    [([], []), ([], [0]), ([], [0, 0])],
    ids=["empty", "single_zero", "two_zeros"],
)
@torch.no_grad()
def test_empty_audio_metadata_returns_empty_tensor(
    patched_audio_encoder: None,
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    chunk_lengths: list[int],
    aftercnn_lens: list[int],
) -> None:
    out = tiny_audio_encoder.forward_with_encoder_metadata(
        torch.zeros(TINY_AUDIO_CONFIG.num_mel_bins, 0),
        {"chunk_lengths": chunk_lengths, "aftercnn_lens": aftercnn_lens},
    )
    assert out.shape == (0, TINY_AUDIO_CONFIG.output_dim)


@pytest.mark.parametrize(
    ("chunk_lengths", "aftercnn_lens", "match"),
    [
        ([0], [1], "chunk_lengths entries must be in"),
        ([101], [13], "chunk_lengths entries must be in"),
        ([50], [-1], "aftercnn_lens entries must be non-negative"),
        ([100], [26], "requires at least 2 chunks"),
        ([50, 100], [20], "Non-final chunks in clip"),
        ([100, 50], [13], "accounted for 1 chunks"),
    ],
)
def test_extract_audio_slices_rejects_invalid_metadata(
    chunk_lengths: list[int], aftercnn_lens: list[int], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _extract_audio_slices(chunk_lengths, aftercnn_lens, 100, 13, 128)


@pytest.mark.parametrize(
    ("n_window_infer", "window_size", "max_bucket", "match"),
    [
        (0, 100, 128, "positive multiple"),
        (150, 100, 128, "positive multiple"),
        (300, 100, 128, "must be divisible"),
        (100, 100, 128, "exceeding _CU_SEQLENS_BLOCK_SIZE"),
    ],
)
def test_chunks_per_attn_window_rejects_invalid_geometry(
    n_window_infer: int, window_size: int, max_bucket: int, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _chunks_per_attn_window(n_window_infer, window_size, max_bucket)


@torch.no_grad()
def test_truncated_input_features_raises(
    patched_audio_encoder: None, tiny_audio_encoder: Qwen3OmniMoeAudioEncoder
) -> None:
    meta = tiny_audio_encoder.prepare_encoder_metadata([100])
    with pytest.raises(ValueError, match="Expected 2D input_features with >= 100"):
        tiny_audio_encoder.forward_with_encoder_metadata(
            torch.zeros(TINY_AUDIO_CONFIG.num_mel_bins, 50), meta
        )


@torch.no_grad()
def test_small_conv_chunksize_raises(
    patched_audio_encoder: None,
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tiny_audio_encoder, "conv_chunksize", 64)
    meta = tiny_audio_encoder.prepare_encoder_metadata([100])
    with pytest.raises(ValueError, match="exceeds conv_chunksize"):
        tiny_audio_encoder.forward_with_encoder_metadata(
            torch.zeros(TINY_AUDIO_CONFIG.num_mel_bins, 100), meta
        )


def test_compiled_bucket_fn_caches_per_encoder_and_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compiled: list[tuple[str, dict[str, Any]]] = []

    def _fake_compile(fn: Any, **kwargs: Any) -> Any:
        compiled.append((fn.__code__.co_name, kwargs))
        return fn

    monkeypatch.setattr(torch, "compile", _fake_compile)
    encoder_a = SimpleNamespace(dtype=torch.bfloat16)
    encoder_b = SimpleNamespace(dtype=torch.bfloat16)
    fn_a8 = _get_compiled_bucket_fn(encoder_a, 8)
    assert _get_compiled_bucket_fn(encoder_a, 8) is fn_a8
    fn_a16 = _get_compiled_bucket_fn(encoder_a, 16)
    fn_b8 = _get_compiled_bucket_fn(encoder_b, 8)
    encoder_a.dtype = torch.float32
    fn_a8_fp32 = _get_compiled_bucket_fn(encoder_a, 8)
    assert len({fn_a8, fn_a16, fn_b8, fn_a8_fp32}) == 4
    names = [name for name, _ in compiled]
    assert len(set(names)) == 4
    assert [name.rsplit("_", 1)[0] for name in names] == [
        "_audio_bucket_8",
        "_audio_bucket_16",
        "_audio_bucket_8",
        "_audio_bucket_8",
    ]
    assert all(
        kwargs == {"backend": "tpu", "fullgraph": True, "dynamic": False}
        for _, kwargs in compiled
    )


def test_cu_seqlens_grouping_respects_block_size() -> None:
    slices = [
        qwen3omni_thinker._AudioSlice(
            frame_start=idx * 50, frame_len=50, num_chunks=1, valid_tokens=7
        )
        for idx in range(70)
    ]
    groups = qwen3omni_thinker._group_audio_slices(slices, _AUDIO_CHUNK_BUCKETS[-1], 52)
    assert len(groups) == 2
    assert all(len(group) * 2 + 2 <= _CU_SEQLENS_BLOCK_SIZE for group in groups)


@pytest.mark.parametrize(
    ("max_audio_tokens", "expected"),
    [
        (0, ()),
        (8, (8,)),
        (9, (8, 16)),
        (32, (8, 16, 32)),
        (64, (8, 16, 32, 64)),
        (76, (8, 16, 32, 64)),
        (89, (8, 16, 32, 64, 128)),
        (8192, (8, 16, 32, 64, 128)),
    ],
)
def test_reachable_audio_buckets_respects_token_budget(
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    max_audio_tokens: int,
    expected: tuple[int, ...],
) -> None:
    assert _reachable_audio_buckets(tiny_audio_encoder, max_audio_tokens) == expected


@pytest.mark.parametrize(
    ("wrapped", "max_audio_tokens", "expected_buckets"),
    [
        pytest.param(False, 32, [8, 16, 32], id="standalone_32"),
        pytest.param(True, 64, [8, 16, 32, 64], id="wrapped_64"),
        pytest.param(False, 8192, [8, 16, 32, 64, 128], id="standalone_all"),
    ],
)
@torch.no_grad()
def test_maybe_precompile_audio_encoder_warms_reachable_buckets(
    patched_audio_encoder: None,
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    monkeypatch: pytest.MonkeyPatch,
    wrapped: bool,
    max_audio_tokens: int,
    expected_buckets: list[int],
) -> None:
    def _fail_prepare(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("warmup must build host metadata directly")

    monkeypatch.setattr(tiny_audio_encoder, "prepare_encoder_metadata", _fail_prepare)
    labels: list[str] = []
    thinker = SimpleNamespace(audio_tower=tiny_audio_encoder)
    model = SimpleNamespace(thinker=thinker) if wrapped else thinker
    with _record_conv_buckets(tiny_audio_encoder) as seen:
        warmed = maybe_precompile_qwen3_omni_audio_encoder(
            model, max_audio_tokens, timed=_make_timed_recorder(labels)
        )
    assert labels == ["multimodal audio encoder"]
    assert list(warmed) == expected_buckets
    assert seen == expected_buckets


@pytest.mark.parametrize(
    "skip_reason",
    [
        "no_audio_encoder",
        "talker_thinker_none",
        "unpatched_audio_encoder",
        "enforce_eager",
        "zero_budget",
    ],
)
@torch.no_grad()
def test_maybe_precompile_audio_encoder_skips_when_not_applicable(
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    monkeypatch: pytest.MonkeyPatch,
    skip_reason: str,
) -> None:
    labels: list[str] = []
    warnings: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        qwen3omni_thinker.logger,
        "warning_once",
        lambda *args: warnings.append(args),
    )
    with restore_class_attrs(Qwen3OmniMoeAudioEncoder, _PATCHED_ATTRS):
        if skip_reason != "unpatched_audio_encoder":
            maybe_patch_qwen3_omni_thinker(
                ["Qwen3OmniMoeForConditionalGeneration"],
                enforce_eager=(skip_reason == "enforce_eager"),
            )
        if skip_reason == "no_audio_encoder":
            model: Any = SimpleNamespace()
        elif skip_reason == "talker_thinker_none":
            model = SimpleNamespace(thinker=None)
        else:
            model = SimpleNamespace(
                thinker=SimpleNamespace(audio_tower=tiny_audio_encoder)
            )
        with _record_conv_buckets(tiny_audio_encoder) as seen:
            warmed = maybe_precompile_qwen3_omni_audio_encoder(
                model,
                0 if skip_reason == "zero_budget" else 2048,
                timed=_make_timed_recorder(labels),
            )
    assert warmed == ()
    assert labels == []
    assert seen == []
    assert len(warnings) == (1 if skip_reason == "unpatched_audio_encoder" else 0)


@pytest.mark.parametrize(
    ("audio_limit", "expect_called"),
    [(None, True), (1, True), (0, False)],
    ids=["no_mm_config", "audio_enabled", "audio_disabled"],
)
def test_precompile_omni_ar_encoders_respects_audio_limit(
    monkeypatch: pytest.MonkeyPatch, audio_limit: int | None, expect_called: bool
) -> None:
    calls: list[tuple[Any, int, Any]] = []

    def _record_precompile(
        model: Any, budget: int, *, timed: Any = None
    ) -> tuple[int, ...]:
        calls.append((model, budget, timed))
        return ()

    monkeypatch.setattr(
        qwen3omni_thinker,
        "maybe_precompile_qwen3_omni_audio_encoder",
        _record_precompile,
    )
    mm_config = (
        SimpleNamespace(
            get_limit_per_prompt=lambda m: audio_limit if m == "audio" else 0
        )
        if audio_limit is not None
        else None
    )
    sentinel = SimpleNamespace()
    timed = _make_timed_recorder([])
    precompile_omni_ar_encoders(sentinel, 512, multimodal_config=mm_config, timed=timed)
    assert calls == ([(sentinel, 512, timed)] if expect_called else [])
