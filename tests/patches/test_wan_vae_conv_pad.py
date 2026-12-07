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
"""CPU unit tests for ``patches.wan_vae_conv_pad``."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d

from vllm_omni_torchtpu.patches import wan_vae_conv_pad

_UPSTREAM_WAN_CONV_FORWARD = WanCausalConv3d._conv_forward


@pytest.fixture
def clean_vae_conv_pad(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(WanCausalConv3d, "_conv_forward", _UPSTREAM_WAN_CONV_FORWARD)
    yield
    monkeypatch.setattr(WanCausalConv3d, "_conv_forward", _UPSTREAM_WAN_CONV_FORWARD)


@pytest.fixture
def pad_on_cpu(monkeypatch: pytest.MonkeyPatch):
    """Lets the TPU-only padded path run on CPU for the parity tests."""
    monkeypatch.setattr(wan_vae_conv_pad, "_PAD_DEVICE_TYPES", frozenset({"cpu"}))
    yield


def _assert_conv_close(out: torch.Tensor, ref: torch.Tensor) -> None:
    # A 128-channel conv reduces in a different order than a 3-channel one.
    scale = max(ref.abs().max().item(), 1e-6)
    if out.dtype == torch.bfloat16:
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2 * scale)
    else:
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5 * scale)


def test_vae_conv_pad_apply_gated_and_idempotent(
    clean_vae_conv_pad: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_vae_conv_pad
    monkeypatch.delenv(wan_vae_conv_pad.ENV, raising=False)
    assert wan_vae_conv_pad.apply_wan_vae_conv_pad_patch() is False
    assert WanCausalConv3d._conv_forward is _UPSTREAM_WAN_CONV_FORWARD

    monkeypatch.setenv(wan_vae_conv_pad.ENV, "0")
    assert wan_vae_conv_pad.apply_wan_vae_conv_pad_patch() is False
    assert WanCausalConv3d._conv_forward is _UPSTREAM_WAN_CONV_FORWARD

    monkeypatch.setenv(wan_vae_conv_pad.ENV, "1")
    assert wan_vae_conv_pad.apply_wan_vae_conv_pad_patch() is True
    patched = WanCausalConv3d._conv_forward
    assert patched is not _UPSTREAM_WAN_CONV_FORWARD
    assert (
        getattr(patched, wan_vae_conv_pad._CONV_OUT_LANE_PADDING_PATCHED, False) is True
    )

    # Idempotent: second apply() returns False without re-wrapping.
    assert wan_vae_conv_pad.apply_wan_vae_conv_pad_patch() is False
    assert WanCausalConv3d._conv_forward is patched


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("out_channels", [3, 12, 96])
@pytest.mark.parametrize("cached_frames", [None, 1, 2])
@pytest.mark.parametrize("frames", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_vae_conv_pad_matches_reference(
    clean_vae_conv_pad: None,
    pad_on_cpu: None,
    monkeypatch: pytest.MonkeyPatch,
    batch: int,
    out_channels: int,
    cached_frames: int | None,
    frames: int,
    dtype: torch.dtype,
) -> None:
    del clean_vae_conv_pad, pad_on_cpu
    torch.manual_seed(0)
    conv = WanCausalConv3d(96, out_channels, kernel_size=3, padding=1).to(dtype=dtype)
    x = torch.randn(batch, 96, frames, 8, 8, dtype=dtype)
    cache_x = (
        None
        if cached_frames is None
        else torch.randn(batch, 96, cached_frames, 8, 8, dtype=dtype)
    )
    with torch.inference_mode():
        ref = conv(x, cache_x=cache_x)

    monkeypatch.setenv(wan_vae_conv_pad.ENV, "1")
    assert wan_vae_conv_pad.apply_wan_vae_conv_pad_patch() is True
    with torch.inference_mode():
        out = conv(x, cache_x=cache_x)

    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    if out_channels == 3:
        _assert_conv_close(out, ref)
        assert out.is_contiguous()
        assert out.untyped_storage().nbytes() == out.numel() * out.element_size()
        assert conv._tpu_padded_weight.shape == (128, 96, 3, 3, 3)
        assert conv._tpu_padded_bias.shape == (128,)
    else:
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        assert "_tpu_padded_weight" not in vars(conv)


def test_vae_conv_pad_weight_cache_and_groups_bypass(
    clean_vae_conv_pad: None, pad_on_cpu: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_vae_conv_pad, pad_on_cpu
    monkeypatch.setenv(wan_vae_conv_pad.ENV, "1")
    assert wan_vae_conv_pad.apply_wan_vae_conv_pad_patch() is True

    torch.manual_seed(1)
    conv = WanCausalConv3d(96, 3, kernel_size=3, padding=1)
    conv.bias = None
    x = torch.randn(1, 96, 2, 8, 8)
    with torch.no_grad():
        conv(x)
        first = conv._tpu_padded_weight
        assert conv._tpu_padded_bias is None
        conv(x)
        assert conv._tpu_padded_weight is first

        # Restore bias and verify bias caching/invalidation too.
        conv.bias = nn.Parameter(torch.randn(3))
        out_b = conv(x)
        assert conv._tpu_padded_bias is not None
        assert conv._tpu_padded_bias.shape == (128,)
        ref_b = F.conv3d(F.pad(x, conv._padding), conv.weight, conv.bias)
        _assert_conv_close(out_b, ref_b)
        first = conv._tpu_padded_weight

        # Replacing weight rebuilds the padded tensor.
        conv.weight = nn.Parameter(torch.randn_like(conv.weight))
        out = conv(x)
        assert conv._tpu_padded_weight is not first
        ref = F.conv3d(F.pad(x, conv._padding), conv.weight, conv.bias)
        _assert_conv_close(out, ref)

        # In-place mutation of weight also invalidates cache via _version.
        prev = conv._tpu_padded_weight
        conv.weight.mul_(2.0)
        out2 = conv(x)
        assert conv._tpu_padded_weight is not prev
        ref2 = F.conv3d(F.pad(x, conv._padding), conv.weight, conv.bias)
        _assert_conv_close(out2, ref2)

    # Grouped 3-channel conv (groups=3) is bypassed untouched.
    grouped = WanCausalConv3d(96, 3, kernel_size=3, padding=1)
    grouped.groups = 3
    grouped.weight = nn.Parameter(torch.randn(3, 32, 3, 3, 3))
    with torch.no_grad():
        out_g = grouped(x)
        ref_g = F.conv3d(
            F.pad(x, grouped._padding), grouped.weight, grouped.bias, groups=3
        )
    torch.testing.assert_close(out_g, ref_g, rtol=0, atol=0)
    assert "_tpu_padded_weight" not in vars(grouped)


def test_vae_conv_pad_skips_when_conv_forward_missing(
    clean_vae_conv_pad: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_vae_conv_pad
    monkeypatch.setattr(WanCausalConv3d, "_conv_forward", None)
    monkeypatch.setenv(wan_vae_conv_pad.ENV, "1")
    assert wan_vae_conv_pad.apply_wan_vae_conv_pad_patch() is False
    assert WanCausalConv3d._conv_forward is None


def test_vae_conv_pad_bypasses_non_tpu_device_by_default(
    clean_vae_conv_pad: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_vae_conv_pad
    assert "cpu" not in wan_vae_conv_pad._PAD_DEVICE_TYPES
    torch.manual_seed(2)
    conv = WanCausalConv3d(96, 3, kernel_size=3, padding=1)
    x = torch.randn(1, 96, 2, 8, 8)
    with torch.inference_mode():
        ref = conv(x)

    monkeypatch.setenv(wan_vae_conv_pad.ENV, "1")
    assert wan_vae_conv_pad.apply_wan_vae_conv_pad_patch() is True
    with torch.inference_mode():
        out = conv(x)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    assert "_tpu_padded_weight" not in vars(conv)
    assert "_tpu_padded_weight_src" not in vars(conv)


def test_vae_conv_pad_bypasses_grad_enabled(
    clean_vae_conv_pad: None, pad_on_cpu: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_vae_conv_pad, pad_on_cpu
    torch.manual_seed(3)
    conv = WanCausalConv3d(96, 3, kernel_size=3, padding=1)
    x = torch.randn(1, 96, 2, 8, 8)
    ref = conv(x)

    monkeypatch.setenv(wan_vae_conv_pad.ENV, "1")
    assert wan_vae_conv_pad.apply_wan_vae_conv_pad_patch() is True
    assert torch.is_grad_enabled()
    out = conv(x)
    assert out.requires_grad
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    assert "_tpu_padded_weight" not in vars(conv)

    # The same module is padded once autograd is off.
    with torch.no_grad():
        out_ng = conv(x)
    assert conv._tpu_padded_weight.shape == (128, 96, 3, 3, 3)
    _assert_conv_close(out_ng, ref.detach())


def test_tensor_cache_key_includes_device_and_shape() -> None:
    weight = torch.zeros(3, 96, 3, 3, 3)
    key = wan_vae_conv_pad._tensor_cache_key(weight)
    assert key is not None
    assert weight.device in key
    assert tuple(weight.shape) in key
    assert key != wan_vae_conv_pad._tensor_cache_key(weight.view(3, -1))
    assert wan_vae_conv_pad._tensor_cache_key(None) is None


def test_storage_data_ptr_runtime_error_fallback() -> None:
    class _FakeTensor:
        def untyped_storage(self):
            raise RuntimeError("no storage")

        def data_ptr(self) -> int:
            return 12345

    assert wan_vae_conv_pad._storage_data_ptr(_FakeTensor()) == 12345  # type: ignore[arg-type]
