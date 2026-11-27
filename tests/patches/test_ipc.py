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
"""Unit tests for src/vllm_omni_torchtpu/patches/ipc.py."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import torch
from vllm_omni.diffusion import ipc as diffusion_ipc

from vllm_omni_torchtpu.patches import ipc as ipc_patches

_UPSTREAM_PACK_TENSOR_IF_LARGE = diffusion_ipc._pack_tensor_if_large


@pytest.mark.parametrize(
    ("n_pixels", "channels", "expected"),
    [
        # Wan2.2 720p (1, 81, 720, 1280, 3) -> exact T(8, 128): (29160, 1920)
        (81 * 720 * 1280, 3, (29160, 2560, 1920)),
        # Wan2.2 480p (1, 81, 480, 832, 3) -> cols % 128 == 0: (12636, 1920)
        (81 * 480 * 832, 3, (12636, 2560, 1920)),
        # LTX-2 (1, 121, 512, 768, 3) -> exact T(8, 128): (15488, 2304)
        (121 * 512 * 768, 3, (15488, 3072, 2304)),
        # RGBA (1, 16, 64, 128, 4) -> exact T(8, 128): (64, 2048)
        (16 * 64 * 128, 4, (64, 2048, 2048)),
        # Small exact unaligned fallback
        (12, 3, (1, 12, 9)),
        # Not divisible by 4 bytes -> rejected
        (5, 3, None),
        # Unsupported channel count -> rejected
        (1024, 2, None),
        (0, 3, None),
    ],
)
def test_choose_u8_pack_shape(
    n_pixels: int,
    channels: int,
    expected: tuple[int, int, int] | None,
) -> None:
    got = ipc_patches._choose_u8_pack_shape(n_pixels, channels)
    assert got == expected
    if got is not None:
        rows, pixels_per_row, cols = got
        assert rows * pixels_per_row == n_pixels
        assert rows * cols * 4 == n_pixels * channels


@pytest.mark.parametrize(
    "shape",
    [
        (1, 2, 16, 32, 3),
        (2, 4, 8, 12, 3),
        (1, 4, 32, 64, 3),
        (1, 4, 16, 32, 4),
        (64, 3),
    ],
)
def test_pack_u8_to_i32_bit_exact_cpu(shape: tuple[int, ...]) -> None:
    torch.manual_seed(42)
    x = torch.randint(0, 256, shape, dtype=torch.uint8)
    packed = ipc_patches.pack_u8_to_i32_for_d2h(x)
    assert packed is not None
    assert packed.dtype == torch.int32
    assert packed.ndim == 2
    assert packed.numel() * 4 == x.numel()

    unpacked = ipc_patches.unpack_i32_to_u8(packed, shape)
    assert unpacked.dtype == torch.uint8
    assert tuple(unpacked.shape) == shape
    assert torch.equal(unpacked, x)
    # Zero-copy view shares underlying storage with packed int32 tensor.
    assert unpacked.data_ptr() == packed.data_ptr()


def test_pack_u8_to_i32_all_byte_values_and_sign_bit_lanes() -> None:
    # Exercise all 256 byte values (including 0x80..0xFF sign-bit boundary)
    # in every byte lane (0, 1, 2, 3) under torch.inference_mode().
    vals = torch.arange(256, dtype=torch.uint8)
    # 4 * 256 * 3 bytes = 3072 bytes; each byte appears in multiple lanes.
    raw = torch.cat(
        [
            vals,
            torch.roll(vals, 1),
            torch.roll(vals, 2),
            torch.roll(vals, 3),
        ]
    ).repeat(3)
    x = raw.reshape(1, 4, 16, 16, 3).contiguous()
    with torch.inference_mode():
        packed = ipc_patches.pack_u8_to_i32_for_d2h(x)
        assert packed is not None
        unpacked = ipc_patches.unpack_i32_to_u8(packed, tuple(x.shape))
    assert torch.equal(unpacked, x)


def test_pack_u8_to_i32_rejects_ineligible_tensors() -> None:
    # Non-uint8
    assert ipc_patches.pack_u8_to_i32_for_d2h(torch.zeros((1, 8, 8, 3), dtype=torch.float32)) is None
    # Non-contiguous
    non_contig = torch.zeros((1, 3, 8, 8), dtype=torch.uint8).permute(0, 2, 3, 1)
    assert not non_contig.is_contiguous()
    assert ipc_patches.pack_u8_to_i32_for_d2h(non_contig) is None
    # Unsupported last dim
    assert ipc_patches.pack_u8_to_i32_for_d2h(torch.zeros((1, 8, 8, 5), dtype=torch.uint8)) is None
    # 1D tensor
    assert ipc_patches.pack_u8_to_i32_for_d2h(torch.zeros(12, dtype=torch.uint8)) is None
    # Below min_bytes threshold
    small = torch.zeros((1, 4, 8, 8, 3), dtype=torch.uint8)
    assert not ipc_patches.can_pack_u8_to_i32_for_d2h(small)
    assert ipc_patches.can_pack_u8_to_i32_for_d2h(small, min_bytes=1)


def test_fast_u8_d2h_default_off_and_env_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        diffusion_ipc, "_pack_tensor_if_large", _UPSTREAM_PACK_TENSOR_IF_LARGE
    )
    ipc_patches._patch_diffusion_ipc_cpu_pack()
    ipc_patches._patch_diffusion_ipc_cpu_pack()  # idempotent

    # Default OFF: strict False when unset or "0"; never calls pack_u8_to_i32_for_d2h.
    monkeypatch.delenv("VLLM_OMNI_TPU_FAST_U8_D2H", raising=False)
    assert ipc_patches._fast_u8_d2h_enabled() is False
    monkeypatch.setenv("VLLM_OMNI_TPU_FAST_U8_D2H", "0")
    assert ipc_patches._fast_u8_d2h_enabled() is False
    pack_called = False

    def spy_pack(val: torch.Tensor) -> torch.Tensor | None:
        nonlocal pack_called
        pack_called = True
        return ipc_patches.pack_u8_to_i32_for_d2h(val)

    monkeypatch.setattr(ipc_patches, "pack_u8_to_i32_for_d2h", spy_pack)
    monkeypatch.setattr(diffusion_ipc, "_tensor_to_shm", lambda val, **kwargs: val)

    cpu_t = torch.randint(0, 256, (1, 1, 512, 768, 3), dtype=torch.uint8)
    mock_tpu = MagicMock()
    mock_tpu.cpu.return_value = cpu_t
    res = diffusion_ipc._pack_tensor_if_large(mock_tpu)
    mock_tpu.cpu.assert_called_once_with()
    assert res is cpu_t
    assert not pack_called

    # Enabled via env var: strict True; still falls back cleanly for CPU tensors.
    monkeypatch.setenv("VLLM_OMNI_TPU_FAST_U8_D2H", "1")
    assert ipc_patches._fast_u8_d2h_enabled() is True
    res_cpu = diffusion_ipc._pack_tensor_if_large(cpu_t)
    assert torch.equal(res_cpu, cpu_t)
    assert not pack_called


def test_pack_u8_to_i32_bit_exact_tpu() -> None:
    """Verify 0-ULP bit-exact packing + D2H on real TPU hardware when available."""
    try:
        import torch_tpu  # noqa: F401
    except ImportError:
        pytest.skip("torch_tpu not available")

    try:
        device = torch.device("tpu:0")
        _ = torch.zeros(1, device=device)
    except RuntimeError:
        pytest.skip("TPU device not available in this test process")

    torch.manual_seed(7)
    # Include both a small tile-aligned shape and a Wan2.2-like multi-frame shape
    for shape in ((1, 4, 32, 64, 3), (1, 4, 128, 256, 3), (1, 4, 32, 64, 4)):
        ref = torch.randint(0, 256, shape, dtype=torch.uint8)
        t_tpu = ref.to(device)
        with torch.inference_mode():
            packed = ipc_patches.pack_u8_to_i32_for_d2h(t_tpu)
            assert packed is not None
            assert packed.dtype == torch.int32
            unpacked = ipc_patches.unpack_i32_to_u8(packed.cpu(), shape)
        assert torch.equal(unpacked, ref)
