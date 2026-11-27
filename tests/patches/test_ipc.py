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

import gc
import multiprocessing as mp
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from vllm_omni.diffusion import ipc as diffusion_ipc
from vllm_omni.diffusion.data import DiffusionOutput

from vllm_omni_torchtpu.patches import apply_omni_tpu_patches
from vllm_omni_torchtpu.patches import ipc as ipc_patches

_UPSTREAM_PACK_TENSOR_IF_LARGE = diffusion_ipc._pack_tensor_if_large
_UPSTREAM_ARRAY_FROM_SHM = diffusion_ipc._array_from_shm
_UPSTREAM_UNLINK_SHM_HANDLE = diffusion_ipc._unlink_shm_handle


def _spawn_parent_unpack_worker(
    q_in: mp.Queue,  # type: ignore[type-arg]
    q_out: mp.Queue,  # type: ignore[type-arg]
) -> None:
    """Simulated CPU-only orchestrator process unpacking pooled SHM handles."""
    apply_omni_tpu_patches()
    held: list[torch.Tensor] = []
    while True:
        msg = q_in.get()
        if msg is None:
            held.clear()
            gc.collect()
            break
        cmd = msg["cmd"]
        if cmd == "unpack":
            tensor = diffusion_ipc._tensor_from_shm(msg["handle"])
            checksum = int(tensor.to(torch.int64).sum().item())
            first = int(tensor.reshape(-1)[0].item())
            last = int(tensor.reshape(-1)[-1].item())
            shape = tuple(tensor.shape)
            dtype_str = str(tensor.dtype)
            if msg.get("hold"):
                held.append(tensor)
            else:
                del tensor
                gc.collect()
            q_out.put(
                {
                    "checksum": checksum,
                    "first": first,
                    "last": last,
                    "shape": shape,
                    "dtype": dtype_str,
                }
            )
        elif cmd == "release_held":
            checksums = [int(t.to(torch.int64).sum().item()) for t in held]
            held.clear()
            gc.collect()
            q_out.put({"checksums": checksums})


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


def test_pack_u8_to_i32_batch_slice_with_storage_offset() -> None:
    torch.manual_seed(11)
    batch = torch.randint(0, 256, (2, 4, 16, 32, 3), dtype=torch.uint8)
    second = batch[1]
    assert second.storage_offset() > 0
    assert second.is_contiguous()
    packed = ipc_patches.pack_u8_to_i32_for_d2h(second)
    assert packed is not None
    unpacked = ipc_patches.unpack_i32_to_u8(packed, tuple(second.shape))
    assert torch.equal(unpacked, second)


def test_pack_u8_to_i32_rejects_ineligible_tensors() -> None:
    assert (
        ipc_patches.pack_u8_to_i32_for_d2h(torch.zeros((1, 8, 8, 3), dtype=torch.float32))
        is None
    )
    non_contig = torch.zeros((1, 3, 8, 8), dtype=torch.uint8).permute(0, 2, 3, 1)
    assert not non_contig.is_contiguous()
    assert ipc_patches.pack_u8_to_i32_for_d2h(non_contig) is None
    assert (
        ipc_patches.pack_u8_to_i32_for_d2h(torch.zeros((1, 8, 8, 5), dtype=torch.uint8))
        is None
    )
    assert ipc_patches.pack_u8_to_i32_for_d2h(torch.zeros(12, dtype=torch.uint8)) is None
    small = torch.zeros((1, 4, 8, 8, 3), dtype=torch.uint8)
    assert not ipc_patches.can_pack_u8_to_i32_for_d2h(small)
    assert ipc_patches.can_pack_u8_to_i32_for_d2h(small, min_bytes=1)


def test_fast_u8_d2h_and_zero_copy_shm_default_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        diffusion_ipc, "_pack_tensor_if_large", _UPSTREAM_PACK_TENSOR_IF_LARGE
    )
    ipc_patches._patch_diffusion_ipc_cpu_pack()
    ipc_patches._patch_diffusion_ipc_cpu_pack()  # idempotent

    monkeypatch.delenv("VLLM_OMNI_TPU_FAST_U8_D2H", raising=False)
    monkeypatch.delenv("VLLM_OMNI_TPU_ZERO_COPY_SHM_IPC", raising=False)
    assert ipc_patches._fast_u8_d2h_enabled() is False
    assert ipc_patches._zero_copy_shm_ipc_enabled() is False

    monkeypatch.setenv("VLLM_OMNI_TPU_FAST_U8_D2H", "0")
    monkeypatch.setenv("VLLM_OMNI_TPU_ZERO_COPY_SHM_IPC", "0")
    assert ipc_patches._fast_u8_d2h_enabled() is False
    assert ipc_patches._zero_copy_shm_ipc_enabled() is False

    pack_called = False
    direct_called = False

    def spy_pack(val: torch.Tensor) -> torch.Tensor | None:
        nonlocal pack_called
        pack_called = True
        return ipc_patches.pack_u8_to_i32_for_d2h(val)

    def spy_direct(val: torch.Tensor, **kwargs) -> dict | None:
        nonlocal direct_called
        direct_called = True
        return ipc_patches._direct_tpu_tensor_to_shm(val, **kwargs)

    monkeypatch.setattr(ipc_patches, "pack_u8_to_i32_for_d2h", spy_pack)
    monkeypatch.setattr(ipc_patches, "_direct_tpu_tensor_to_shm", spy_direct)
    monkeypatch.setattr(diffusion_ipc, "_tensor_to_shm", lambda val, **kwargs: val)

    cpu_t = torch.randint(0, 256, (1, 1, 512, 768, 3), dtype=torch.uint8)
    mock_tpu = MagicMock()
    mock_tpu.cpu.return_value = cpu_t
    res = diffusion_ipc._pack_tensor_if_large(mock_tpu)
    mock_tpu.cpu.assert_called_once_with()
    assert res is cpu_t
    assert not pack_called
    assert not direct_called

    # Enabled via env vars: flags return strict True; CPU tensors still bypass device paths.
    monkeypatch.setenv("VLLM_OMNI_TPU_FAST_U8_D2H", "1")
    monkeypatch.setenv("VLLM_OMNI_TPU_ZERO_COPY_SHM_IPC", "1")
    assert ipc_patches._fast_u8_d2h_enabled() is True
    assert ipc_patches._zero_copy_shm_ipc_enabled() is True
    res_cpu = diffusion_ipc._pack_tensor_if_large(cpu_t)
    assert torch.equal(res_cpu, cpu_t)
    assert not pack_called
    assert not direct_called


@pytest.mark.parametrize("enable_o1", [False, True])
def test_o2_pooled_shm_roundtrip_reuse_and_retention(
    monkeypatch: pytest.MonkeyPatch,
    enable_o1: bool,
) -> None:
    monkeypatch.setattr(diffusion_ipc, "_array_from_shm", _UPSTREAM_ARRAY_FROM_SHM)
    monkeypatch.setattr(
        diffusion_ipc, "_unlink_shm_handle", _UPSTREAM_UNLINK_SHM_HANDLE
    )
    ipc_patches._patch_diffusion_ipc_pooled_unpack()
    ipc_patches._patch_diffusion_ipc_pooled_unpack()  # idempotent

    if enable_o1:
        monkeypatch.setenv("VLLM_OMNI_TPU_FAST_U8_D2H", "1")
    else:
        monkeypatch.delenv("VLLM_OMNI_TPU_FAST_U8_D2H", raising=False)
    monkeypatch.setenv("VLLM_OMNI_TPU_ZERO_COPY_SHM_SLOTS", "2")

    pool = ipc_patches._TpuShmPool()
    try:
        # 1. Sequential requests with release -> single slot reused with zero growth.
        slot_names: list[str] = []
        for step in range(3):
            torch.manual_seed(100 + step)
            src = torch.randint(0, 256, (1, 2, 16, 32, 3), dtype=torch.uint8)
            handle = ipc_patches._direct_tpu_tensor_to_shm(
                src, pool=pool, min_u8_pack_bytes=1
            )
            assert handle is not None
            assert handle[ipc_patches._POOLED_SHM_KEY] is True
            slot_names.append(handle["name"])
            assert len(pool._slots) == 1
            assert not pool._slots[0].is_free()

            out = diffusion_ipc._tensor_from_shm(handle)
            assert out.dtype == torch.uint8
            assert tuple(out.shape) == tuple(src.shape)
            assert torch.equal(out, src)
            del out
            gc.collect()
            assert pool._slots[0].is_free()

        assert len(set(slot_names)) == 1

        # 2. Overlapping retained outputs (4 simultaneous outputs with 2 pooled slots):
        #    slots 0 & 1 serve outputs 0 & 1; outputs 2 & 3 spill cleanly to one-shot
        #    borrow_on_unpack=True segments without corrupting any earlier output!
        refs: list[torch.Tensor] = []
        unpacked: list[torch.Tensor] = []
        handles: list[dict] = []
        for idx in range(4):
            torch.manual_seed(200 + idx)
            src = torch.randint(0, 256, (1, 2, 16, 32, 3), dtype=torch.uint8)
            h = ipc_patches._direct_tpu_tensor_to_shm(
                src, pool=pool, min_u8_pack_bytes=1
            )
            assert h is not None
            refs.append(src)
            handles.append(h)
            unpacked.append(diffusion_ipc._tensor_from_shm(h))

        assert len(pool._slots) == 2
        assert handles[0].get(ipc_patches._POOLED_SHM_KEY) is True
        assert handles[1].get(ipc_patches._POOLED_SHM_KEY) is True
        assert handles[2].get("borrow_on_unpack") is True
        assert handles[3].get("borrow_on_unpack") is True
        assert handles[0]["name"] != handles[1]["name"]

        # Verify ALL 4 simultaneously retained outputs are 0-ULP bit-exact.
        for got, want in zip(unpacked, refs, strict=True):
            assert torch.equal(got, want)

        # Dropping all 4 releases both pooled slots back to FREE.
        unpacked.clear()
        gc.collect()
        assert all(slot.is_free() for slot in pool._slots)

        # Next request reuses an existing pooled slot immediately.
        src_next = torch.randint(0, 256, (1, 2, 16, 32, 3), dtype=torch.uint8)
        h_next = ipc_patches._direct_tpu_tensor_to_shm(
            src_next, pool=pool, min_u8_pack_bytes=1
        )
        assert h_next is not None
        assert h_next["name"] in {pool._slots[0].name, pool._slots[1].name}
        out_next = diffusion_ipc._tensor_from_shm(h_next)
        assert torch.equal(out_next, src_next)
        del out_next
        gc.collect()
    finally:
        created_names = [s.name for s in pool._slots]
        pool.close_all()
        # Verify zero leftover /dev/shm files after close_all().
        for name in created_names:
            assert not Path("/dev/shm", name).exists()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16, torch.int32])
def test_o2_pooled_shm_dtypes_and_non_contiguous_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
) -> None:
    monkeypatch.setattr(diffusion_ipc, "_array_from_shm", _UPSTREAM_ARRAY_FROM_SHM)
    ipc_patches._patch_diffusion_ipc_pooled_unpack()
    monkeypatch.setenv("VLLM_OMNI_TPU_ZERO_COPY_SHM_SLOTS", "1")

    pool = ipc_patches._TpuShmPool()
    try:
        torch.manual_seed(77)
        if dtype == torch.int32:
            src = torch.randint(-10_000, 10_000, (4, 8, 16), dtype=dtype).transpose(0, 1)
        else:
            src = torch.randn((4, 8, 16), dtype=dtype).transpose(0, 1)
        assert not src.is_contiguous()
        handle = ipc_patches._direct_tpu_tensor_to_shm(src, pool=pool)
        assert handle is not None
        out = diffusion_ipc._tensor_from_shm(handle)
        assert out.dtype == dtype
        assert tuple(out.shape) == tuple(src.shape)
        if dtype == torch.bfloat16:
            assert torch.equal(out.view(torch.int16), src.contiguous().view(torch.int16))
        else:
            assert torch.equal(out, src)
        del out
        gc.collect()
        assert pool._slots[0].is_free()
    finally:
        pool.close_all()


def test_o2_pooled_shm_size_growth_and_unlink_after_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(diffusion_ipc, "_array_from_shm", _UPSTREAM_ARRAY_FROM_SHM)
    ipc_patches._patch_diffusion_ipc_pooled_unpack()
    monkeypatch.setenv("VLLM_OMNI_TPU_ZERO_COPY_SHM_SLOTS", "1")

    pool = ipc_patches._TpuShmPool()
    try:
        small = torch.randint(0, 256, (1, 2, 8, 16, 3), dtype=torch.uint8)
        h_small = ipc_patches._direct_tpu_tensor_to_shm(
            small, pool=pool, min_u8_pack_bytes=1
        )
        assert h_small is not None
        old_name = h_small["name"]
        out_small = diffusion_ipc._tensor_from_shm(h_small)
        assert torch.equal(out_small, small)
        del out_small
        gc.collect()

        # Larger tensor with max_slots=1 must cleanly unlink old slot and allocate new one.
        large = torch.randint(0, 256, (1, 4, 16, 32, 3), dtype=torch.uint8)
        h_large = ipc_patches._direct_tpu_tensor_to_shm(
            large, pool=pool, min_u8_pack_bytes=1
        )
        assert h_large is not None
        new_name = h_large["name"]
        assert new_name != old_name
        assert not Path("/dev/shm", old_name).exists()
        assert len(pool._slots) == 1

        # Even if worker calls close_all() while parent still holds the borrowed
        # array, POSIX mmap remains valid and readable bit-for-bit!
        out_large = diffusion_ipc._tensor_from_shm(h_large)
        pool.close_all()
        assert not Path("/dev/shm", new_name).exists()
        assert torch.equal(out_large, large)
        del out_large
        gc.collect()
    finally:
        pool.close_all()


def test_o2_failure_atomicity_releases_pooled_slot_without_unlinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(diffusion_ipc, "_array_from_shm", _UPSTREAM_ARRAY_FROM_SHM)
    monkeypatch.setattr(
        diffusion_ipc, "_unlink_shm_handle", _UPSTREAM_UNLINK_SHM_HANDLE
    )
    monkeypatch.setattr(
        diffusion_ipc, "_pack_tensor_if_large", _UPSTREAM_PACK_TENSOR_IF_LARGE
    )
    ipc_patches._patch_diffusion_ipc_cpu_pack()

    pool = ipc_patches._TpuShmPool()
    monkeypatch.setattr(ipc_patches, "_TPU_SHM_POOL", pool)
    monkeypatch.setenv("VLLM_OMNI_TPU_ZERO_COPY_SHM_SLOTS", "1")
    try:
        t1 = torch.randint(0, 256, (1, 2, 16, 32, 3), dtype=torch.uint8)
        t2 = torch.zeros((4, 4), dtype=torch.float32)
        call_count = 0

        def fail_on_second(val: torch.Tensor, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            created = kwargs.get("created")
            if call_count == 1:
                return ipc_patches._direct_tpu_tensor_to_shm(
                    val, created=created, pool=pool, min_u8_pack_bytes=1
                )
            raise RuntimeError("simulated mid-payload packing failure")

        monkeypatch.setattr(diffusion_ipc, "_pack_tensor_if_large", fail_on_second)
        out_obj = DiffusionOutput(output=t1, trajectory_latents=t2)
        with pytest.raises(RuntimeError, match="simulated mid-payload"):
            diffusion_ipc.pack_diffusion_output_shm(out_obj)

        # Slot must be freed (not stuck occupied) AND still exist in /dev/shm!
        assert len(pool._slots) == 1
        assert pool._slots[0].is_free()
        assert Path("/dev/shm", pool._slots[0].name).exists()
        # Original DiffusionOutput must remain untouched (failure-atomic).
        assert out_obj.output is t1
        assert out_obj.trajectory_latents is t2

        # Next request cleanly reuses the exact same pooled slot.
        h_next = ipc_patches._direct_tpu_tensor_to_shm(
            t1, pool=pool, min_u8_pack_bytes=1
        )
        assert h_next is not None
        assert h_next["name"] == pool._slots[0].name
        got = diffusion_ipc._tensor_from_shm(h_next)
        assert torch.equal(got, t1)
        del got
        gc.collect()
    finally:
        pool.close_all()


def test_o2_cross_process_spawn_roundtrip_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real multi-process (spawn) Worker -> Parent pooled SHM IPC."""
    monkeypatch.setenv("VLLM_OMNI_TPU_FAST_U8_D2H", "1")
    monkeypatch.setenv("VLLM_OMNI_TPU_ZERO_COPY_SHM_SLOTS", "2")

    pool = ipc_patches._TpuShmPool()
    ctx = mp.get_context("spawn")
    q_in = ctx.Queue()
    q_out = ctx.Queue()
    proc = ctx.Process(target=_spawn_parent_unpack_worker, args=(q_in, q_out))
    proc.start()
    created_names: list[str] = []
    try:
        # Request 0: unpacked and released immediately -> Slot 0 freed.
        torch.manual_seed(300)
        t0 = torch.randint(0, 256, (1, 2, 16, 32, 3), dtype=torch.uint8)
        h0 = ipc_patches._direct_tpu_tensor_to_shm(t0, pool=pool, min_u8_pack_bytes=1)
        assert h0 is not None
        q_in.put({"cmd": "unpack", "handle": h0, "hold": False})
        r0 = q_out.get(timeout=30)
        assert r0["checksum"] == int(t0.to(torch.int64).sum().item())
        assert r0["shape"] == tuple(t0.shape)
        assert pool._slots[0].is_free()

        # Request 1 (held) + Request 2 (held) + Request 3 (spills to O2a):
        # all 3 held simultaneously in parent with zero corruption!
        held_refs = []
        for idx in range(3):
            torch.manual_seed(301 + idx)
            ti = torch.randint(0, 256, (1, 2, 16, 32, 3), dtype=torch.uint8)
            hi = ipc_patches._direct_tpu_tensor_to_shm(
                ti, pool=pool, min_u8_pack_bytes=1
            )
            assert hi is not None
            held_refs.append(ti)
            q_in.put({"cmd": "unpack", "handle": hi, "hold": True})
            ri = q_out.get(timeout=30)
            assert ri["checksum"] == int(ti.to(torch.int64).sum().item())

        assert len(pool._slots) == 2
        assert all(not s.is_free() for s in pool._slots)

        # Parent verifies all 3 held tensors STILL have exact checksums, then releases.
        q_in.put({"cmd": "release_held"})
        rel = q_out.get(timeout=30)
        assert rel["checksums"] == [
            int(t.to(torch.int64).sum().item()) for t in held_refs
        ]
        assert all(s.is_free() for s in pool._slots)
        created_names = [s.name for s in pool._slots]
    finally:
        q_in.put(None)
        proc.join(timeout=30)
        assert proc.exitcode == 0
        pool.close_all()
        for name in created_names:
            assert not Path("/dev/shm", name).exists()


def test_o1_and_o2_bit_exact_tpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 0-ULP bit-exact O1, O2, and O1+O2 on real TPU hardware when available."""
    try:
        import torch_tpu  # noqa: F401
    except ImportError:
        pytest.skip("torch_tpu not available")

    try:
        device = torch.device("tpu:0")
        _ = torch.zeros(1, device=device)
    except RuntimeError:
        pytest.skip("TPU device not available in this test process")

    monkeypatch.setattr(
        diffusion_ipc, "_pack_tensor_if_large", _UPSTREAM_PACK_TENSOR_IF_LARGE
    )
    monkeypatch.setattr(diffusion_ipc, "_array_from_shm", _UPSTREAM_ARRAY_FROM_SHM)
    monkeypatch.setattr(
        diffusion_ipc, "_unlink_shm_handle", _UPSTREAM_UNLINK_SHM_HANDLE
    )
    ipc_patches._patch_diffusion_ipc_cpu_pack()

    pool = ipc_patches._TpuShmPool()
    monkeypatch.setattr(ipc_patches, "_TPU_SHM_POOL", pool)
    monkeypatch.setenv("VLLM_OMNI_TPU_ZERO_COPY_SHM_SLOTS", "2")
    try:
        torch.manual_seed(7)
        # 0. Default OFF on a real >1 MB TPU tensor: uses upstream SHM (no pooled slot).
        monkeypatch.delenv("VLLM_OMNI_TPU_FAST_U8_D2H", raising=False)
        monkeypatch.delenv("VLLM_OMNI_TPU_ZERO_COPY_SHM_IPC", raising=False)
        big_shape = (1, 4, 256, 512, 3)  # 1,572,864 bytes > 1 MB threshold
        ref_default = torch.randint(0, 256, big_shape, dtype=torch.uint8)
        h_default = diffusion_ipc._pack_tensor_if_large(ref_default.to(device))
        assert isinstance(h_default, dict)
        assert not h_default.get(ipc_patches._POOLED_SHM_KEY)
        assert not h_default.get("borrow_on_unpack")
        assert len(pool._slots) == 0
        assert torch.equal(diffusion_ipc._tensor_from_shm(h_default), ref_default)

        # 1. O1 standalone (VLLM_OMNI_TPU_FAST_U8_D2H=1, O2 OFF)
        monkeypatch.setenv("VLLM_OMNI_TPU_FAST_U8_D2H", "1")
        monkeypatch.delenv("VLLM_OMNI_TPU_ZERO_COPY_SHM_IPC", raising=False)
        for shape in ((1, 4, 32, 64, 3), (1, 4, 128, 256, 3), (1, 4, 32, 64, 4)):
            ref = torch.randint(0, 256, shape, dtype=torch.uint8)
            with torch.inference_mode():
                t_tpu = ref.to(device)
                packed = ipc_patches.pack_u8_to_i32_for_d2h(t_tpu)
                assert packed is not None
                assert packed.dtype == torch.int32
                unpacked = ipc_patches.unpack_i32_to_u8(packed.cpu(), shape)
            assert torch.equal(unpacked, ref)

        # 2. O1 + O2 stacked via _pack_tensor_if_large (> 1 MB uint8 tensor):
        #    tensor created inside inference_mode(), packed outside (matches WorkerProc).
        monkeypatch.setenv("VLLM_OMNI_TPU_FAST_U8_D2H", "1")
        monkeypatch.setenv("VLLM_OMNI_TPU_ZERO_COPY_SHM_IPC", "1")
        big_shape = (1, 4, 256, 512, 3)  # 1,572,864 bytes > 1 MB threshold
        ref_big = torch.randint(0, 256, big_shape, dtype=torch.uint8)
        with torch.inference_mode():
            t_big = ref_big.to(device)
        handle = diffusion_ipc._pack_tensor_if_large(t_big)
        assert isinstance(handle, dict)
        assert handle.get(ipc_patches._POOLED_SHM_KEY) is True
        got_big = diffusion_ipc._tensor_from_shm(handle)
        assert got_big.dtype == torch.uint8
        assert tuple(got_big.shape) == big_shape
        assert torch.equal(got_big, ref_big)
        del got_big
        gc.collect()
        assert pool._slots[0].is_free()

        # 3. O2 standalone on bfloat16 (> 1 MB) inside inference_mode().
        bf16_ref = torch.randn((1, 4, 256, 512), dtype=torch.bfloat16)
        with torch.inference_mode():
            bf16_tpu = bf16_ref.to(device)
            h_bf16 = diffusion_ipc._pack_tensor_if_large(bf16_tpu)
        assert isinstance(h_bf16, dict)
        got_bf16 = diffusion_ipc._tensor_from_shm(h_bf16)
        assert got_bf16.dtype == torch.bfloat16
        assert torch.equal(got_bf16.view(torch.int16), bf16_ref.view(torch.int16))
        del got_bf16
        gc.collect()
    finally:
        names = [s.name for s in pool._slots]
        pool.close_all()
        for name in names:
            assert not Path("/dev/shm", name).exists()
        # Keep test environment clean of our env vars.
        os.environ.pop("VLLM_OMNI_TPU_FAST_U8_D2H", None)
        os.environ.pop("VLLM_OMNI_TPU_ZERO_COPY_SHM_IPC", None)
        os.environ.pop("VLLM_OMNI_TPU_ZERO_COPY_SHM_SLOTS", None)
