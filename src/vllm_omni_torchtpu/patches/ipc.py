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

import atexit
import functools
import mmap
import os
import sys
import threading
from multiprocessing import shared_memory
from typing import Any

import numpy as np
import torch
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

try:
    import _posixshmem  # type: ignore[import-not-found]
except ImportError:
    _posixshmem = None

logger = init_logger(__name__)

_FAST_U8_D2H_ENV = "VLLM_OMNI_TPU_FAST_U8_D2H"
_ZERO_COPY_SHM_IPC_ENV = "VLLM_OMNI_TPU_ZERO_COPY_SHM_IPC"
_ZERO_COPY_SHM_SLOTS_ENV = "VLLM_OMNI_TPU_ZERO_COPY_SHM_SLOTS"

# Match vllm_omni.diffusion.ipc._SHM_TENSOR_THRESHOLD (1 MB): small tensors
# do not hit the large-buffer TpuLinearizer transpose/repack bottleneck.
_FAST_U8_D2H_MIN_BYTES = 1_000_000
_TARGET_PACK_PIXELS = 2560
_MAX_PACK_PIXELS = 4096
_TPU_TILE_ROWS = 8
_TPU_TILE_COLS = 128

# Persistent SHM pool slot layout:
# - Page 0 (4096 bytes): byte 0 is the occupancy flag (0 = free, 1 = occupied).
# - Bytes [4096 : 4096 + capacity]: page-aligned tensor payload.
_POOL_HEADER_BYTES = 4096
_DEFAULT_POOL_SLOTS = 2
_POOLED_SHM_KEY = "_tpu_pooled_shm"

_IPC_CPU_PACK_PATCHED = "_tpu_ipc_cpu_pack_patched"
_IPC_POOLED_UNPACK_PATCHED = "_tpu_ipc_pooled_unpack_patched"
_IPC_POOLED_UNLINK_PATCHED = "_tpu_ipc_pooled_unlink_patched"


_fast_u8_d2h_enabled = env_bool(_FAST_U8_D2H_ENV, False)
_zero_copy_shm_ipc_enabled = env_bool(_ZERO_COPY_SHM_IPC_ENV, False)


def _zero_copy_shm_max_slots() -> int:
    raw = os.environ.get(_ZERO_COPY_SHM_SLOTS_ENV)
    if raw is None or not raw.strip():
        return _DEFAULT_POOL_SLOTS
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(
            "Invalid %s=%r; falling back to %d.",
            _ZERO_COPY_SHM_SLOTS_ENV,
            raw,
            _DEFAULT_POOL_SLOTS,
        )
        return _DEFAULT_POOL_SLOTS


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


class _TpuShmSlot:
    """One persistent worker-owned POSIX shared-memory slot."""

    def __init__(self, shm: shared_memory.SharedMemory, capacity: int) -> None:
        self.shm = shm
        self.name = shm.name
        self.capacity = capacity
        self._closed = False

    def is_free(self) -> bool:
        return (not self._closed) and self.shm.buf[0] == 0

    def mark_occupied(self) -> None:
        self.shm.buf[0] = 1

    def mark_free(self) -> None:
        if not self._closed:
            try:
                self.shm.buf[0] = 0
            except (BufferError, ValueError):
                pass

    def close_and_unlink(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.shm.close()
        except (BufferError, ValueError):
            pass
        try:
            self.shm.unlink()
        except (FileNotFoundError, OSError):
            pass


class _TpuShmPool:
    """Worker-side pool of pre-faulted POSIX shared-memory slots for TPU D2H.

    Eliminates per-request tmpfs page-faulting (~137 ms for 224 MB) and host
    double-copying while remaining safe across concurrent/retained requests:
    each slot carries an occupancy byte at offset 0. Only slots with byte 0 == 0
    are reused; if all pooled slots are still leased by the parent, packing
    falls back cleanly to a one-shot ``SharedMemory(create=True)`` segment.

    Segments are owned by the worker (registered with its ``resource_tracker``
    for crash cleanup and unlinked cleanly via ``atexit`` on normal exit).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._slots: list[_TpuShmSlot] = []

    def acquire(self, nbytes: int, *, max_slots: int | None = None) -> _TpuShmSlot | None:
        limit = _zero_copy_shm_max_slots() if max_slots is None else max(0, max_slots)
        if limit <= 0 or nbytes <= 0:
            return None

        with self._lock:
            # Prefer the smallest free slot that fits nbytes.
            candidates = [
                slot for slot in self._slots if slot.capacity >= nbytes and slot.is_free()
            ]
            if candidates:
                best = min(candidates, key=lambda s: s.capacity)
                best.mark_occupied()
                return best

            # If at capacity, reclaim one undersized free slot before creating a larger one.
            if len(self._slots) >= limit:
                undersized = next(
                    (slot for slot in self._slots if slot.capacity < nbytes and slot.is_free()),
                    None,
                )
                if undersized is None:
                    return None
                self._slots.remove(undersized)
                undersized.close_and_unlink()

            shm = shared_memory.SharedMemory(
                create=True, size=_POOL_HEADER_BYTES + nbytes
            )
            slot = _TpuShmSlot(shm, nbytes)
            slot.mark_occupied()
            self._slots.append(slot)
            return slot

    def release_by_name(self, name: str) -> bool:
        with self._lock:
            for slot in self._slots:
                if slot.name == name:
                    slot.mark_free()
                    return True
        return False

    def close_all(self) -> None:
        with self._lock:
            slots = list(self._slots)
            self._slots.clear()
        for slot in slots:
            slot.close_and_unlink()


_TPU_SHM_POOL = _TpuShmPool()
atexit.register(_TPU_SHM_POOL.close_all)


class _BorrowedShmMapping:
    """Parent-side mmap of a worker-owned pooled SHM segment.

    Opens via ``_posixshmem.shm_open`` + ``mmap.mmap`` rather than
    ``multiprocessing.shared_memory.SharedMemory(name=...)`` so the parent does
    not register the worker-owned segment in ``resource_tracker`` (avoiding
    double-unregister ``KeyError`` and premature unlink on parent exit).
    """

    def __init__(self, name: str, size: int) -> None:
        self._closed = False
        self._mmap: mmap.mmap | None = None
        self._shm: shared_memory.SharedMemory | None = None

        if _posixshmem is not None:
            shm_name = name if name.startswith("/") else f"/{name}"
            fd = _posixshmem.shm_open(shm_name, os.O_RDWR, 0o600)
            try:
                self._mmap = mmap.mmap(fd, size)
            finally:
                os.close(fd)
            self.buf: Any = self._mmap
        else:
            self._shm = shared_memory.SharedMemory(name=name)
            self.buf = self._shm.buf

    @property
    def closed(self) -> bool:
        if self._mmap is not None:
            return self._mmap.closed
        return self._closed

    def release_and_close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.buf[0] = 0
        except (BufferError, ValueError):
            pass
        if self._mmap is not None:
            try:
                self._mmap.close()
            except (BufferError, ValueError):
                pass
        elif self._shm is not None:
            try:
                self._shm.close()
            except (BufferError, ValueError):
                pass


class _PooledSharedMemoryLease:
    """Keep a borrowed pooled SHM mapping alive while views exist; release on GC."""

    def __init__(self, mapping: _BorrowedShmMapping, array: np.ndarray) -> None:
        self._mapping = mapping
        self.__array_interface__ = array.__array_interface__

    def __del__(self) -> None:
        self._mapping.release_and_close()


def _release_pooled_shm_handle(handle: dict[str, Any]) -> None:
    """Release a pooled SHM slot on packing error without unlinking the segment."""
    name = handle.get("name")
    if not name:
        return
    if _TPU_SHM_POOL.release_by_name(name):
        return
    # Cross-process fallback: clear occupancy byte directly without unlinking.
    try:
        mapping = _BorrowedShmMapping(name, _POOL_HEADER_BYTES)
        mapping.release_and_close()
    except (FileNotFoundError, OSError):
        pass


def _copy_tensor_into_buffer(
    src: torch.Tensor,
    buf: Any,
    offset: int,
    nbytes: int,
    copy_shape: tuple[int, ...],
    copy_np_dtype: np.dtype[Any],
    *,
    view_dtype: torch.dtype | None = None,
) -> None:
    """Copy *src* directly into ``buf[offset : offset + nbytes]`` without keeping views."""
    mv = memoryview(buf)
    payload_mv = None
    arr = None
    host_tensor = None
    try:
        payload_mv = mv[offset : offset + nbytes]
        arr = np.ndarray(copy_shape, dtype=copy_np_dtype, buffer=payload_mv)
        host_tensor = torch.from_numpy(arr)
        if view_dtype is not None:
            host_tensor = host_tensor.view(view_dtype)
        with torch.no_grad():
            host_tensor.copy_(src)
    finally:
        del host_tensor, arr
        if payload_mv is not None:
            payload_mv.release()
        mv.release()


def _direct_tpu_tensor_to_shm(
    val: torch.Tensor,
    *,
    created: list[dict[str, Any]] | None = None,
    pool: _TpuShmPool | None = None,
    min_u8_pack_bytes: int = _FAST_U8_D2H_MIN_BYTES,
) -> dict[str, Any] | None:
    """Copy a device tensor directly into POSIX SHM (pooled when free, else one-shot).

    Combines cleanly with O1 (``VLLM_OMNI_TPU_FAST_U8_D2H=1``): when enabled on
    eligible RGB/RGBA ``uint8`` tensors, copies the TPU-packed 2D ``int32``
    directly into the SHM payload and emits a logical ``uint8`` handle so the
    parent unpacks the exact ``uint8`` tensor zero-copy.
    """
    original_dtype = val.dtype
    logical_shape = list(val.shape)
    torch_dtype_view = False
    view_dtype: torch.dtype | None = None

    if _fast_u8_d2h_enabled() and can_pack_u8_to_i32_for_d2h(
        val, min_bytes=min_u8_pack_bytes
    ):
        packed = pack_u8_to_i32_for_d2h(val)
    else:
        packed = None

    if packed is not None:
        src = packed
        copy_shape = tuple(packed.shape)
        copy_np_dtype = np.dtype(np.int32)
        logical_np_dtype = "uint8"
        nbytes = val.numel()
    else:
        if original_dtype == torch.bfloat16:
            copy_np_dtype = np.dtype(np.uint16)
            logical_np_dtype = "uint16"
            torch_dtype_view = True
            view_dtype = torch.bfloat16
        else:
            try:
                copy_np_dtype = torch.empty((), dtype=original_dtype).numpy().dtype
            except (TypeError, RuntimeError):
                return None
            logical_np_dtype = str(copy_np_dtype)
        src = val.detach()
        if not src.is_contiguous():
            src = src.contiguous()
        copy_shape = tuple(src.shape)
        nbytes = src.nelement() * src.element_size()

    if nbytes <= 0:
        return None

    active_pool = _TPU_SHM_POOL if pool is None else pool
    slot = active_pool.acquire(nbytes)
    if slot is not None:
        try:
            _copy_tensor_into_buffer(
                src,
                slot.shm.buf,
                _POOL_HEADER_BYTES,
                nbytes,
                copy_shape,
                copy_np_dtype,
                view_dtype=view_dtype,
            )
        except BaseException:
            slot.mark_free()
            raise
        handle: dict[str, Any] = {
            "name": slot.name,
            "shape": logical_shape,
            "numpy_dtype": logical_np_dtype,
            "nbytes": nbytes,
            "offset": _POOL_HEADER_BYTES,
            _POOLED_SHM_KEY: True,
            "__tensor_shm__": True,
            "torch_dtype": str(original_dtype),
            "torch_dtype_view": torch_dtype_view,
        }
        if created is not None:
            created.append(handle)
        return handle

    # Fallback (O2a): all pooled slots occupied or pooling disabled -> one-shot
    # SHM segment with upstream borrow_on_unpack=True (zero-copy parent unpack).
    shm = shared_memory.SharedMemory(create=True, size=nbytes)
    succeeded = False
    try:
        _copy_tensor_into_buffer(
            src,
            shm.buf,
            0,
            nbytes,
            copy_shape,
            copy_np_dtype,
            view_dtype=view_dtype,
        )
        handle = {
            "name": shm.name,
            "shape": logical_shape,
            "numpy_dtype": logical_np_dtype,
            "nbytes": nbytes,
            "borrow_on_unpack": True,
            "__tensor_shm__": True,
            "torch_dtype": str(original_dtype),
            "torch_dtype_view": torch_dtype_view,
        }
        succeeded = True
    finally:
        try:
            shm.close()
        except (BufferError, ValueError):
            pass
        if not succeeded:
            try:
                shm.unlink()
            except (FileNotFoundError, OSError):
                pass

    if created is not None:
        created.append(handle)
    return handle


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


def _patch_diffusion_ipc_pooled_unpack() -> None:
    """Install parent + worker hooks for pooled zero-copy TPU SHM handles.

    Called from ``apply_omni_tpu_patches()`` (which runs in both the parent
    orchestrator and worker processes via ``OmniTpuPlatform.__init__``) so the
    parent can unpack pooled handles zero-copy and release slots on GC, while
    failure-atomic cleanup in ``pack_diffusion_output_shm`` releases pooled
    slots without unlinking them. Completely inert for non-pooled handles.
    """
    from vllm_omni.diffusion import ipc

    if not getattr(ipc._array_from_shm, _IPC_POOLED_UNPACK_PATCHED, False):
        orig_array_from_shm = ipc._array_from_shm

        def _tpu_array_from_shm(handle: dict[str, Any]) -> np.ndarray:
            if not handle.get(_POOLED_SHM_KEY):
                return orig_array_from_shm(handle)
            offset = int(handle.get("offset", _POOL_HEADER_BYTES))
            nbytes = int(handle["nbytes"])
            mapping = _BorrowedShmMapping(handle["name"], offset + nbytes)
            mv = None
            payload_mv = None
            array = None
            try:
                mv = memoryview(mapping.buf)
                payload_mv = mv[offset : offset + nbytes]
                array = np.ndarray(
                    handle["shape"],
                    dtype=np.dtype(handle["numpy_dtype"]),
                    buffer=payload_mv,
                )
                lease = _PooledSharedMemoryLease(mapping, array)
                borrowed = np.asarray(lease)
            except BaseException:
                del array
                if payload_mv is not None:
                    payload_mv.release()
                if mv is not None:
                    mv.release()
                mapping.release_and_close()
                raise
            del array
            payload_mv.release()
            mv.release()
            return borrowed

        setattr(_tpu_array_from_shm, _IPC_POOLED_UNPACK_PATCHED, True)
        ipc._array_from_shm = _tpu_array_from_shm

    if not getattr(ipc._unlink_shm_handle, _IPC_POOLED_UNLINK_PATCHED, False):
        orig_unlink_shm_handle = ipc._unlink_shm_handle

        def _tpu_unlink_shm_handle(handle: dict[str, Any]) -> None:
            if handle.get(_POOLED_SHM_KEY):
                _release_pooled_shm_handle(handle)
                return
            orig_unlink_shm_handle(handle)

        setattr(_tpu_unlink_shm_handle, _IPC_POOLED_UNLINK_PATCHED, True)
        ipc._unlink_shm_handle = _tpu_unlink_shm_handle


def _patch_diffusion_ipc_cpu_pack() -> None:
    """Patch ``vllm_omni.diffusion.ipc._pack_tensor_if_large`` for safe/fast TPU D2H.

    Upstream provenance (vllm-omni): ``vllm_omni/diffusion/ipc.py``
    (``_pack_tensor_if_large``, ``_array_from_shm``, ``_unlink_shm_handle``).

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
    4. Optional zero-copy SHM IPC (``VLLM_OMNI_TPU_ZERO_COPY_SHM_IPC=1``,
       default off): copies large TPU tensors directly into pre-faulted
       persistent POSIX shared memory slots (with safe occupancy-gated reuse
       and one-shot ``borrow_on_unpack=True`` fallback), removing the host
       double-copy and cold tmpfs page-fault overhead (~192 ms for 224 MB).

    REMOVAL / FIX CONDITION:
    Remove once torch_tpu supports safe cross-process tensor serialization,
    parallel/memcpy delinearization for packed ``u8`` tensors, and upstream
    vLLM-Omni supports registered/pooled SHM for TPU devices.
    """
    from vllm_omni.diffusion import ipc

    _patch_diffusion_ipc_pooled_unpack()

    if getattr(ipc._pack_tensor_if_large, _IPC_CPU_PACK_PATCHED, False):
        return

    orig_pack_tensor = ipc._pack_tensor_if_large

    def _safe_pack_tensor_if_large(
        val: torch.Tensor, *args: Any, **kwargs: Any
    ) -> Any:
        if (
            _zero_copy_shm_ipc_enabled()
            and isinstance(val, torch.Tensor)
            and val.device.type != "cpu"
        ):
            view_bytes = val.nelement() * val.element_size()
            try:
                storage_bytes = val.untyped_storage().nbytes()
            except (RuntimeError, AttributeError):
                storage_bytes = view_bytes
            if max(view_bytes, storage_bytes) > ipc._SHM_TENSOR_THRESHOLD:
                created = (
                    kwargs["created"]
                    if "created" in kwargs
                    else (args[1] if len(args) >= 2 else None)
                )
                handle = _direct_tpu_tensor_to_shm(val, created=created)
                if handle is not None:
                    return handle
        return orig_pack_tensor(_tensor_to_cpu_for_ipc(val), *args, **kwargs)

    setattr(_safe_pack_tensor_if_large, _IPC_CPU_PACK_PATCHED, True)
    ipc._pack_tensor_if_large = _safe_pack_tensor_if_large
    logger.info("Applied TPU patch: safe CPU serialization for diffusion IPC tensors.")
