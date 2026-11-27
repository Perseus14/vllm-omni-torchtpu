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
"""TPU runtime patches for fast diffusion IPC D2H transfers."""

from __future__ import annotations

import functools
import sys
from typing import Any

import torch
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_FAST_U8_D2H_ENV = "VLLM_OMNI_TPU_FAST_U8_D2H"
# Match vllm_omni.diffusion.ipc._SHM_TENSOR_THRESHOLD (1 MB): small tensors
# do not hit the large-buffer TpuLinearizer transpose/repack bottleneck.
_FAST_U8_D2H_MIN_BYTES = 1_000_000
_TARGET_PACK_PIXELS = 2560
_MAX_PACK_PIXELS = 4096
_TPU_TILE_ROWS = 8
_TPU_TILE_COLS = 128

_IPC_CPU_PACK_PATCHED = "_tpu_ipc_cpu_pack_patched"


_fast_u8_d2h_enabled = env_bool(_FAST_U8_D2H_ENV, False)


def _choose_u8_pack_shape(
    n_pixels: int,
    channels: int,
) -> tuple[int, int, int] | None:
    """Choose ``(rows, pixels_per_row, i32_cols)`` for 4-byte TPU packing.

    Packing 4 contiguous ``uint8`` bytes into one little-endian ``int32`` on TPU
    avoids ``TpuLinearizer::DelinearizeInto``'s single-threaded subtile unpack
    (``RepackToHostLayout<4,128>``) and non-memcpy byte transpose on channel-last
    ``C=3`` layouts (e.g. ``u8[1, 81, 720, 1280, 3]{3,2,4,1,0}``).

    Returns ``(rows, P, cols)`` where:
      - ``rows * P == n_pixels``
      - ``cols == (P * channels) // 4``
      - ``rows * cols * 4 == n_pixels * channels`` (zero padding)

    Prefers ``P <= 4096`` closest to ``2560`` such that ``cols % 128 == 0`` and
    ``rows % 8 == 0`` (exact ``T(8, 128)`` TPU tile alignment with identity
    ``{1, 0}`` host layout, e.g. ``(29160, 2560, 1920)`` for Wan2.2 720p).
    """
    if channels not in (3, 4) or n_pixels <= 0 or (n_pixels * channels) % 4 != 0:
        return None

    # Step required so (P * channels) is divisible by 4.
    p_step = 4 if channels == 3 else 1
    # Step required so cols = (P * channels) // 4 is divisible by 128.
    aligned_step = 512 if channels == 3 else 128

    max_p = min(n_pixels, _MAX_PACK_PIXELS)

    # Pass 1 & 2: prefer cols % 128 == 0 (and rows % 8 == 0 in pass 1).
    both_aligned: list[int] = []
    col_aligned: list[int] = []
    for p in range(aligned_step, max_p + 1, aligned_step):
        if n_pixels % p != 0:
            continue
        rows = n_pixels // p
        if rows % _TPU_TILE_ROWS == 0:
            both_aligned.append(p)
        else:
            col_aligned.append(p)

    if both_aligned:
        best_p = min(both_aligned, key=lambda p: (abs(p - _TARGET_PACK_PIXELS), -p))
        return n_pixels // best_p, best_p, (best_p * channels) // 4
    if col_aligned:
        best_p = min(col_aligned, key=lambda p: (abs(p - _TARGET_PACK_PIXELS), -p))
        return n_pixels // best_p, best_p, (best_p * channels) // 4

    # Pass 3: exact unaligned fallback (for small/non-standard resolutions).
    for p in range(max_p - (max_p % p_step), p_step - 1, -p_step):
        if p > 0 and n_pixels % p == 0:
            return n_pixels // p, p, (p * channels) // 4
    return None


@functools.lru_cache(maxsize=16)
def _rgb_gather_indices(pixels_per_row: int, device_str: str) -> torch.Tensor:
    """Cached 1D gather indices mapping planar ``[R(P), G(P), B(P)]`` to 4 byte lanes.

    Returns an ``int32`` tensor of length ``3 * pixels_per_row`` ordered as
    ``[lane0(cols), lane1(cols), lane2(cols), lane3(cols)]`` so a single
    ``index_select(1, idx)`` followed by ``split(cols, dim=1)`` yields the 4
    byte planes needed to assemble little-endian ``int32`` words in row-major
    interleaved RGB order.
    """
    n_row_bytes = pixels_per_row * 3
    with torch.no_grad():
        byte_pos = torch.arange(n_row_bytes, dtype=torch.int32)
        planar_offset = (byte_pos % 3) * pixels_per_row + (byte_pos // 3)
        packed_indices = torch.cat(
            (
                planar_offset[0::4],
                planar_offset[1::4],
                planar_offset[2::4],
                planar_offset[3::4],
            ),
            dim=0,
        )
        return packed_indices.to(device=torch.device(device_str))


def can_pack_u8_to_i32_for_d2h(
    val: Any,
    *,
    min_bytes: int = _FAST_U8_D2H_MIN_BYTES,
) -> bool:
    """Return True if *val* qualifies for fast TPU ``uint8 -> int32`` D2H packing."""
    if sys.byteorder != "little":
        return False
    if not isinstance(val, torch.Tensor):
        return False
    if val.dtype != torch.uint8 or val.ndim < 2:
        return False
    channels = val.shape[-1]
    if channels not in (3, 4):
        return False
    nbytes = val.numel()
    if nbytes < min_bytes or nbytes % 4 != 0:
        return False
    if not val.is_contiguous():
        return False
    return _choose_u8_pack_shape(nbytes // channels, channels) is not None


def pack_u8_to_i32_for_d2h(val: torch.Tensor) -> torch.Tensor | None:
    """Bit-exact pack of a contiguous channel-last ``uint8`` tensor into 2D ``int32``.

    Every 4 consecutive bytes ``[b0, b1, b2, b3]`` in row-major order are packed
    into one little-endian ``int32`` word ``b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)``.
    Unpacking on a little-endian host is a zero-copy
    ``packed_cpu.view(torch.uint8).reshape(val.shape)``.

    Uses channel-planar ``movedim(-1, 0)`` before gathering/packing so TPU XLA
    keeps the spatial width dimension minor and avoids ``C=3`` minor-dimension
    padding bloat and sub-byte strided slicing.
    """
    if (
        sys.byteorder != "little"
        or val.dtype != torch.uint8
        or val.ndim < 2
        or not val.is_contiguous()
    ):
        return None
    channels = val.shape[-1]
    nbytes = val.numel()
    if channels not in (3, 4) or nbytes == 0 or nbytes % 4 != 0:
        return None
    pack_shape = _choose_u8_pack_shape(nbytes // channels, channels)
    if pack_shape is None:
        return None

    rows, pixels_per_row, cols = pack_shape
    src = val.detach()

    if channels == 4:
        planar = src.movedim(-1, 0).reshape(4, rows, pixels_per_row).to(torch.int32)
        return (
            planar[0]
            | (planar[1] << 8)
            | (planar[2] << 16)
            | (planar[3] << 24)
        )

    # channels == 3 (RGB): single gather over planar [R(P), G(P), B(P)] rows.
    planar = (
        src.movedim(-1, 0)
        .reshape(3, rows, pixels_per_row)
        .permute(1, 0, 2)
        .reshape(rows, pixels_per_row * 3)
    )
    gather_idx = _rgb_gather_indices(pixels_per_row, str(src.device))
    gathered = planar.index_select(1, gather_idx).to(torch.int32)
    b0, b1, b2, b3 = gathered.split(cols, dim=1)
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)


def unpack_i32_to_u8(
    packed_cpu: torch.Tensor,
    orig_shape: tuple[int, ...],
) -> torch.Tensor:
    """Zero-copy reinterpret of a little-endian ``int32`` CPU tensor as ``uint8``."""
    return packed_cpu.view(torch.uint8).reshape(orig_shape)


def _tensor_to_cpu_for_ipc(val: Any) -> Any:
    """Transfer *val* to CPU, using fast ``u8 -> i32`` packing when enabled."""
    if (
        _fast_u8_d2h_enabled()
        and isinstance(val, torch.Tensor)
        and val.device.type != "cpu"
        and can_pack_u8_to_i32_for_d2h(val)
    ):
        packed = pack_u8_to_i32_for_d2h(val)
        if packed is not None:
            return unpack_i32_to_u8(packed.cpu(), tuple(val.shape))
    return val.cpu()


def _patch_diffusion_ipc_cpu_pack() -> None:
    """Patch ``vllm_omni.diffusion.ipc._pack_tensor_if_large`` for safe/fast TPU D2H.

    Upstream provenance (vllm-omni): ``vllm_omni/diffusion/ipc.py``
    (``_pack_tensor_if_large``).

    Upstream torch_tpu Root Cause Tracking:
    1. Pickling a device tensor aborts process: calling ``pickle.dumps`` on a
       device tensor hits ``ABSL_CHECK(tensor.storage().allocator() == nullptr)``
       in ``csrc/eager/tensor_to_buffer.cc:260-261``, terminating the worker
       with SIGABRT (exit code 134).
    2. libtpu per-process lockfile prevents cross-process init: holding TPU
       tensors across process boundaries causes the CPU-only orchestrator to
       trigger PJRT init during unpickling, colliding on ``/tmp/libtpu_lockfile``.
    3. Optional fast ``uint8`` D2H (``VLLM_OMNI_TPU_FAST_U8_D2H=1``, default
       off): channel-last ``u8[B,T,H,W,3]`` tensors with ``W``-minor TPU layout
       hit single-threaded ``RepackToHostLayout<4,128>`` and non-memcpy
       ``ParallelTranspose`` in ``TpuLinearizer::DelinearizeInto``. Bit-exact
       4-byte packing into tile-aligned 2D ``int32`` on TPU bypasses both.

    REMOVAL / FIX CONDITION:
    Remove once torch_tpu supports safe cross-process tensor serialization and
    parallel/memcpy delinearization for packed ``u8`` tensors.
    """
    from vllm_omni.diffusion import ipc

    if getattr(ipc._pack_tensor_if_large, _IPC_CPU_PACK_PATCHED, False):
        return

    orig_pack_tensor = ipc._pack_tensor_if_large

    def _safe_pack_tensor_if_large(
        val: torch.Tensor, *args: Any, **kwargs: Any
    ) -> Any:
        return orig_pack_tensor(_tensor_to_cpu_for_ipc(val), *args, **kwargs)

    setattr(_safe_pack_tensor_if_large, _IPC_CPU_PACK_PATCHED, True)
    ipc._pack_tensor_if_large = _safe_pack_tensor_if_large
    logger.info("Applied TPU patch: safe CPU serialization for diffusion IPC tensors.")
