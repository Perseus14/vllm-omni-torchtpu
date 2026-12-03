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
"""CPU unit tests for ``patches.wan_uint8_output``."""

from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm_omni.diffusion import ipc
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.media import (
    DiffusionMediaOutput,
    FloatVideoConsumer,
    VideoMediaOutput,
    VideoTensorEncoding,
    VideoTensorLayout,
    VideoTensorSpec,
    VideoTransportConstraints,
    VideoValueRange,
)
from vllm_omni.diffusion.postprocess import device_reduction
from vllm_omni.diffusion.postprocess.media import finalize_diffusion_media
from vllm_omni.diffusion.worker import diffusion_model_runner
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

from vllm_omni_torchtpu.patches import wan_uint8_output

_ORIG_REDUCE = device_reduction.reduce_video_to_uint8_frames
_ORIG_PREPARE = device_reduction.prepare_diffusion_media_for_transport
_ORIG_RUNNER_PREPARE = diffusion_model_runner.prepare_diffusion_media_for_transport


@pytest.fixture
def clean_uint8_output(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(device_reduction, "reduce_video_to_uint8_frames", _ORIG_REDUCE)
    monkeypatch.setattr(
        device_reduction, "prepare_diffusion_media_for_transport", _ORIG_PREPARE
    )
    monkeypatch.setattr(
        diffusion_model_runner,
        "prepare_diffusion_media_for_transport",
        _ORIG_RUNNER_PREPARE,
    )
    for attr in (
        wan_uint8_output._ORIG_REDUCE_ATTR,
        wan_uint8_output._ORIG_PREPARE_ATTR,
    ):
        if hasattr(device_reduction, attr):
            monkeypatch.delattr(device_reduction, attr)
    yield
    monkeypatch.setattr(device_reduction, "reduce_video_to_uint8_frames", _ORIG_REDUCE)
    monkeypatch.setattr(
        device_reduction, "prepare_diffusion_media_for_transport", _ORIG_PREPARE
    )
    monkeypatch.setattr(
        diffusion_model_runner,
        "prepare_diffusion_media_for_transport",
        _ORIG_RUNNER_PREPARE,
    )


def test_uint8_output_apply_gated_and_idempotent(
    clean_uint8_output: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_uint8_output
    monkeypatch.delenv(wan_uint8_output.ENV, raising=False)
    assert wan_uint8_output.apply_wan_uint8_output_patch() is False
    assert device_reduction.reduce_video_to_uint8_frames is _ORIG_REDUCE
    assert device_reduction.prepare_diffusion_media_for_transport is _ORIG_PREPARE
    assert (
        diffusion_model_runner.prepare_diffusion_media_for_transport
        is _ORIG_RUNNER_PREPARE
    )

    monkeypatch.setenv(wan_uint8_output.ENV, "0")
    assert wan_uint8_output.apply_wan_uint8_output_patch() is False

    monkeypatch.setenv(wan_uint8_output.ENV, "1")
    assert wan_uint8_output.apply_wan_uint8_output_patch() is True
    patched_reduce = device_reduction.reduce_video_to_uint8_frames
    patched_prepare = device_reduction.prepare_diffusion_media_for_transport
    assert patched_reduce is not _ORIG_REDUCE
    assert patched_prepare is not _ORIG_PREPARE
    assert (
        diffusion_model_runner.prepare_diffusion_media_for_transport is patched_prepare
    )
    assert (
        getattr(patched_reduce, wan_uint8_output._UINT8_REDUCE_PATCHED, False) is True
    )
    assert (
        getattr(patched_prepare, wan_uint8_output._UINT8_PREPARE_PATCHED, False) is True
    )

    assert wan_uint8_output.apply_wan_uint8_output_patch() is False
    assert device_reduction.reduce_video_to_uint8_frames is patched_reduce
    assert device_reduction.prepare_diffusion_media_for_transport is patched_prepare


def test_uint8_output_drift_guard_skips_cleanly(
    clean_uint8_output: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_uint8_output
    monkeypatch.setenv(wan_uint8_output.ENV, "1")

    def _drifted_reduce(x):
        return x

    monkeypatch.setattr(
        device_reduction, "reduce_video_to_uint8_frames", _drifted_reduce
    )
    assert wan_uint8_output.apply_wan_uint8_output_patch() is False
    assert device_reduction.reduce_video_to_uint8_frames is _drifted_reduce
    assert device_reduction.prepare_diffusion_media_for_transport is _ORIG_PREPARE


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("do_denormalize", [True, False])
@pytest.mark.parametrize("preserve_input_dtype", [True, False])
def test_video_to_uint8_jax_matches_upstream_exact(
    dtype: torch.dtype,
    do_denormalize: bool,
    preserve_input_dtype: bool,
) -> None:
    torch.manual_seed(11)
    video = torch.randn(1, 3, 5, 16, 20, dtype=dtype) * 1.15
    ref = _ORIG_REDUCE(
        video,
        do_denormalize=do_denormalize,
        preserve_input_dtype=preserve_input_dtype,
    ).numpy()

    j_dtype = jnp.bfloat16 if dtype == torch.bfloat16 else jnp.float32
    j_video = jnp.asarray(video.to(torch.float32).numpy(), dtype=j_dtype)
    got = np.asarray(
        wan_uint8_output.video_to_uint8_jax(
            j_video,
            do_denormalize=do_denormalize,
            preserve_input_dtype=preserve_input_dtype,
        )
    )
    assert got.dtype == np.uint8
    assert got.shape == ref.shape
    assert np.array_equal(got, ref)


def test_uint8_output_prepare_and_shm_roundtrip(
    clean_uint8_output: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_uint8_output
    monkeypatch.setenv(wan_uint8_output.ENV, "1")
    assert wan_uint8_output.apply_wan_uint8_output_patch() is True

    torch.manual_seed(3)
    # Exceeds ipc._SHM_TENSOR_THRESHOLD (1 MB) even after uint8 reduction.
    vid = torch.randn(1, 3, 17, 128, 192, dtype=torch.bfloat16).clamp(-1.0, 1.0)
    ref_u8 = _ORIG_REDUCE(vid, do_denormalize=True, preserve_input_dtype=False).numpy()

    media = DiffusionMediaOutput(
        video=VideoMediaOutput(
            tensor=vid,
            spec=VideoTensorSpec(
                layout=VideoTensorLayout.BCTHW,
                encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                value_range=VideoValueRange.NEGATIVE_ONE_TO_ONE,
            ),
        ),
        prepared_for_transport=False,
    )
    disabled_cfg = SimpleNamespace(
        video_output_transport=SimpleNamespace(enable_device_postprocess=False)
    )
    params = OmniDiffusionSamplingParams(output_type="np")
    prepared = device_reduction.prepare_diffusion_media_for_transport(
        media, od_config=disabled_cfg, sampling_params=params
    )
    assert prepared.prepared_for_transport is True
    assert prepared.video.spec.encoding is VideoTensorEncoding.UINT8_FRAMES
    assert prepared.video.spec.layout is VideoTensorLayout.BTHWC
    assert prepared.video.tensor.dtype == torch.uint8

    out = DiffusionOutput(media=prepared)
    packed = ipc.pack_diffusion_output_shm(out)
    handle = packed.media["video"]["tensor"]
    assert handle["__tensor_shm__"] is True
    assert handle["numpy_dtype"] == "uint8"

    unpacked = ipc.unpack_diffusion_output_shm(packed)
    finalized = finalize_diffusion_media(unpacked.media, sampling_params=params)
    frames = finalized["payload"]["video"]
    assert frames.dtype == np.uint8
    assert frames.shape == (1, 17, 128, 192, 3)
    assert np.array_equal(frames, ref_u8)

    # Non-np output_type or pending float consumers keep NORMALIZED_FLOAT.
    pil_prepared = device_reduction.prepare_diffusion_media_for_transport(
        media,
        od_config=disabled_cfg,
        sampling_params=OmniDiffusionSamplingParams(output_type="pil"),
    )
    assert pil_prepared.video.spec.encoding is VideoTensorEncoding.NORMALIZED_FLOAT

    rife_media = DiffusionMediaOutput(
        video=VideoMediaOutput(
            tensor=vid,
            spec=VideoTensorSpec(
                layout=VideoTensorLayout.BCTHW,
                encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                value_range=VideoValueRange.NEGATIVE_ONE_TO_ONE,
            ),
            constraints=VideoTransportConstraints(
                pending_float_consumers=frozenset(
                    {FloatVideoConsumer.FRAME_INTERPOLATION}
                )
            ),
        ),
        prepared_for_transport=False,
    )
    rife_prepared = device_reduction.prepare_diffusion_media_for_transport(
        rife_media, od_config=disabled_cfg, sampling_params=params
    )
    assert rife_prepared.video.spec.encoding is VideoTensorEncoding.NORMALIZED_FLOAT


def test_uint8_output_non_cpu_routes_to_jax_op(
    clean_uint8_output: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_uint8_output
    monkeypatch.setenv(wan_uint8_output.ENV, "1")
    assert wan_uint8_output.apply_wan_uint8_output_patch() is True

    op_calls: list[tuple[tuple[int, ...], bool, bool]] = []

    def _fake_op(video, do_denormalize, preserve_input_dtype):
        op_calls.append((tuple(video.shape), do_denormalize, preserve_input_dtype))
        return torch.zeros(
            (
                video.shape[0],
                video.shape[2],
                video.shape[3],
                video.shape[4],
                video.shape[1],
            ),
            dtype=torch.uint8,
        )

    monkeypatch.setattr(wan_uint8_output, "_get_video_to_uint8_op", lambda: _fake_op)

    fake_tpu_tensor = SimpleNamespace(
        device=SimpleNamespace(type="tpu"),
        ndim=5,
        numel=lambda: 48,
        contiguous=lambda: torch.zeros(1, 3, 2, 2, 4, dtype=torch.bfloat16),
    )
    with torch.no_grad():
        out = device_reduction.reduce_video_to_uint8_frames(
            fake_tpu_tensor, do_denormalize=True, preserve_input_dtype=True
        )
    assert out.dtype == torch.uint8
    assert op_calls == [((1, 3, 2, 2, 4), True, True)]

    # Grad-enabled path falls back to stock PyTorch reduction.
    grad_tensor = torch.zeros(1, 3, 2, 2, 4, dtype=torch.float32, requires_grad=True)
    out_grad = device_reduction.reduce_video_to_uint8_frames(
        grad_tensor, do_denormalize=True, preserve_input_dtype=False
    )
    assert out_grad.dtype == torch.uint8
    assert len(op_calls) == 1


def test_get_video_to_uint8_op_fake_tensor_trace() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    op = wan_uint8_output._get_video_to_uint8_op()
    with FakeTensorMode():
        fake_in = torch.empty((1, 3, 5, 16, 20), dtype=torch.bfloat16)
        fake_out = op(fake_in, True, False)
    assert fake_out.shape == (1, 5, 16, 20, 3)
    assert fake_out.dtype == torch.uint8
