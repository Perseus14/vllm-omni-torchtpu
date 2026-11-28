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
"""CPU unit tests for ``wan_opt.vae_parallel``."""

from __future__ import annotations

import os
import socket
from types import SimpleNamespace
from unittest.mock import MagicMock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from vllm_omni.diffusion.distributed.autoencoders import (
    autoencoder_kl_wan as wan_vae_mod,
)
from vllm_omni.diffusion.distributed.autoencoders import (
    distributed_vae_executor as dve,
)

from vllm_omni_torchtpu.wan_opt import vae_parallel


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _restore_executor_methods() -> None:
    cls = dve.DistributedVaeExecutor
    for orig_attr, target_attr in (
        (vae_parallel._ORIG_SYNC_ERRORS_ATTR, "_sync_errors"),
        (
            vae_parallel._ORIG_COMPUTE_SHAPE_ATTR,
            "_compute_global_padding_shape",
        ),
        (vae_parallel._ORIG_UNPACK_TILES_ATTR, "_unpack_tiles"),
        (vae_parallel._ORIG_EXECUTE_ATTR, "execute"),
    ):
        if hasattr(cls, orig_attr):
            setattr(cls, target_attr, getattr(cls, orig_attr))
            delattr(cls, orig_attr)
    if hasattr(cls, vae_parallel._PATCH_ATTR):
        delattr(cls, vae_parallel._PATCH_ATTR)

    wan_cls = wan_vae_mod.DistributedAutoencoderKLWan
    for orig_attr, target_attr in (
        (vae_parallel._ORIG_BLEND_V_ATTR, "blend_v"),
        (vae_parallel._ORIG_BLEND_H_ATTR, "blend_h"),
        (vae_parallel._ORIG_TILE_MERGE_ATTR, "tile_merge"),
        (vae_parallel._ORIG_TILE_SPLIT_ATTR, "tile_split"),
    ):
        if hasattr(wan_cls, orig_attr):
            setattr(wan_cls, target_attr, getattr(wan_cls, orig_attr))
            delattr(wan_cls, orig_attr)
    for flag_attr in (vae_parallel._WAN_PATCH_ATTR, vae_parallel._WAN_SPLIT_PATCH_ATTR):
        if hasattr(wan_cls, flag_attr):
            delattr(wan_cls, flag_attr)


class _DummyWanVae:
    """Minimal ``DistributedAutoencoderKLWan`` stand-in for CPU merge/split tests."""

    def __init__(
        self,
        *,
        patch_size: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        world_size: int = 8,
    ) -> None:
        self.config = SimpleNamespace(patch_size=patch_size)
        self.dtype = dtype
        self.spatial_compression_ratio = 8
        self.tile_sample_min_height = 256
        self.tile_sample_min_width = 256
        self.tile_sample_stride_height = 192
        self.tile_sample_stride_width = 192
        self.distributed_executor = SimpleNamespace(
            parallel_size=world_size,
            world_size=world_size,
        )
        self.clear_cache_calls = 0

    def clear_cache(self) -> None:
        self.clear_cache_calls += 1


def _upstream_blend_v(
    a: torch.Tensor, b: torch.Tensor, blend_extent: int
) -> torch.Tensor:
    blend_extent = min(a.shape[-2], b.shape[-2], blend_extent)
    for y in range(blend_extent):
        b[:, :, :, y, :] = a[:, :, :, -blend_extent + y, :] * (
            1 - y / blend_extent
        ) + b[:, :, :, y, :] * (y / blend_extent)
    return b


def _upstream_blend_h(
    a: torch.Tensor, b: torch.Tensor, blend_extent: int
) -> torch.Tensor:
    blend_extent = min(a.shape[-1], b.shape[-1], blend_extent)
    for x in range(blend_extent):
        b[:, :, :, :, x] = a[:, :, :, :, -blend_extent + x] * (
            1 - x / blend_extent
        ) + b[:, :, :, :, x] * (x / blend_extent)
    return b


def _upstream_tile_merge(
    coord_tensor_map: dict[tuple[int, ...], torch.Tensor],
    grid_spec: dve.GridSpec,
    *,
    patch_size: int | None = None,
) -> torch.Tensor:
    grid_h, grid_w = grid_spec.grid_shape
    cur = {k: v.clone() for k, v in coord_tensor_map.items()}
    result_rows: list[torch.Tensor] = []
    for i in range(grid_h):
        result_row: list[torch.Tensor] = []
        for j in range(grid_w):
            tile = cur[(i, j)]
            if i > 0:
                tile = _upstream_blend_v(
                    cur[(i - 1, j)], tile, grid_spec.tile_spec["blend_height"]
                )
            if j > 0:
                tile = _upstream_blend_h(
                    cur[(i, j - 1)], tile, grid_spec.tile_spec["blend_width"]
                )
            result_row.append(
                tile[
                    :,
                    :,
                    :,
                    : grid_spec.tile_spec["tile_sample_stride_height"],
                    : grid_spec.tile_spec["tile_sample_stride_width"],
                ]
            )
        result_rows.append(torch.cat(result_row, dim=-1))

    dec = torch.cat(result_rows, dim=3)[
        :,
        :,
        :,
        : grid_spec.tile_spec["sample_height"],
        : grid_spec.tile_spec["sample_width"],
    ]
    if patch_size is not None and patch_size > 1:
        dec = wan_vae_mod.unpatchify(dec, patch_size=patch_size)
    return torch.clamp(dec, min=-1.0, max=1.0)


def test_vae_parallel_gate_and_idempotency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _restore_executor_methods()
    wan_cls = wan_vae_mod.DistributedAutoencoderKLWan
    orig_sync = dve.DistributedVaeExecutor._sync_errors
    orig_shape = dve.DistributedVaeExecutor._compute_global_padding_shape
    orig_exec = dve.DistributedVaeExecutor.execute
    orig_merge = wan_cls.tile_merge
    orig_blend_v = wan_cls.blend_v
    orig_blend_h = wan_cls.blend_h
    orig_split = wan_cls.tile_split

    mock_info = MagicMock()
    mock_warn = MagicMock()
    monkeypatch.setattr(vae_parallel.logger, "info", mock_info)
    monkeypatch.setattr(vae_parallel.logger, "warning", mock_warn)

    try:
        monkeypatch.delenv(vae_parallel._ENV_FLAG, raising=False)
        monkeypatch.delenv(vae_parallel._FAST_MERGE_ENV_FLAG, raising=False)
        monkeypatch.delenv(vae_parallel._TILE_2X4_ENV_FLAG, raising=False)
        assert vae_parallel.apply() is False
        assert dve.DistributedVaeExecutor._sync_errors is orig_sync
        assert dve.DistributedVaeExecutor._compute_global_padding_shape is orig_shape
        assert dve.DistributedVaeExecutor.execute is orig_exec
        assert wan_cls.tile_merge is orig_merge
        assert wan_cls.tile_split is orig_split

        # Sub-gate VLLM_OMNI_WAN_VAE_FAST_MERGE=0 leaves Wan merge unpatched.
        monkeypatch.setenv(vae_parallel._ENV_FLAG, "1")
        monkeypatch.setenv(vae_parallel._FAST_MERGE_ENV_FLAG, "0")
        assert vae_parallel.apply() is True
        assert mock_info.call_count == 1
        assert wan_cls.tile_merge is orig_merge
        assert wan_cls.blend_v is orig_blend_v
        assert wan_cls.blend_h is orig_blend_h
        assert wan_cls.tile_split is orig_split

        # Default FAST_MERGE=1 patches DistributedAutoencoderKLWan merge idempotently.
        monkeypatch.delenv(vae_parallel._FAST_MERGE_ENV_FLAG)
        assert vae_parallel.apply() is True
        assert mock_info.call_count == 2
        assert mock_warn.call_count == 0
        patched_sync = dve.DistributedVaeExecutor._sync_errors
        patched_shape = dve.DistributedVaeExecutor._compute_global_padding_shape
        patched_exec = dve.DistributedVaeExecutor.execute
        patched_merge = wan_cls.tile_merge
        assert patched_sync is not orig_sync
        assert patched_shape is not orig_shape
        assert patched_exec is not orig_exec
        assert patched_merge is not orig_merge
        assert wan_cls.blend_v is not orig_blend_v
        assert wan_cls.blend_h is not orig_blend_h
        assert wan_cls.tile_split is orig_split

        assert vae_parallel.apply() is True
        assert mock_info.call_count == 2
        assert dve.DistributedVaeExecutor._sync_errors is patched_sync
        assert dve.DistributedVaeExecutor._compute_global_padding_shape is patched_shape
        assert dve.DistributedVaeExecutor.execute is patched_exec
        assert wan_cls.tile_merge is patched_merge
    finally:
        _restore_executor_methods()


def _gloo_worker(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ[vae_parallel._ENV_FLAG] = "1"
    os.environ[vae_parallel._FAST_MERGE_ENV_FLAG] = "1"
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    try:
        cpu_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")
        dev_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")

        orig_get_world_group = dve.get_world_group
        dve.get_world_group = lambda: SimpleNamespace(
            device_group=dev_group,
            cpu_group=cpu_group,
        )
        try:
            assert vae_parallel.apply() is True
            executor = dve.DistributedVaeExecutor()
            executor.set_parallel_size(world_size, mode="tile")

            # 1. Execute parity with uneven tile shapes and empty ranks (5 / 8).
            tile_specs = [
                (0, (0, 0), (1, 3, 4, 8, 8)),
                (1, (0, 1), (1, 3, 4, 8, 5)),
                (2, (1, 0), (1, 3, 4, 6, 8)),
                (3, (1, 1), (1, 3, 4, 6, 5)),
                (4, (1, 2), (1, 3, 4, 6, 4)),
            ]
            torch.manual_seed(42)
            full_tiles = {
                coord: torch.randn(shape, dtype=torch.float32)
                for _, coord, shape in tile_specs
            }

            def split_fn(_z: torch.Tensor):
                tasks = [
                    dve.TileTask(
                        tile_id=tid,
                        grid_coord=coord,
                        tensor=full_tiles[coord],
                        workload=shape[-2] * shape[-1],
                    )
                    for tid, coord, shape in tile_specs
                ]
                grid = dve.GridSpec(
                    split_dims=(3, 4),
                    grid_shape=(2, 3),
                    output_dtype=torch.float32,
                )
                return tasks, grid

            exec_calls: list[int] = []

            def exec_fn(task: dve.TileTask) -> torch.Tensor:
                exec_calls.append(task.tile_id)
                return task.tensor * 2.0 + 1.0

            def merge_fn(
                coord_map: dict[tuple[int, ...], torch.Tensor],
                _grid: dve.GridSpec,
            ) -> torch.Tensor:
                parts = [coord_map[coord].flatten() for _, coord, _ in tile_specs]
                return torch.cat(parts, dim=0)

            op = dve.DistributedOperator(
                split=split_fn,
                exec=exec_fn,
                merge=merge_fn,
            )
            out = executor.execute(
                torch.zeros((1, 3, 4, 14, 17)),
                op,
                broadcast_result=False,
            )
            # Empty ranks (ranks 5-7) must not speculatively run operator.exec.
            expected_calls = 1 if rank < len(tile_specs) else 0
            assert len(exec_calls) == expected_calls

            if rank == 0:
                expected = torch.cat(
                    [(full_tiles[c] * 2.0 + 1.0).flatten() for _, c, _ in tile_specs],
                    dim=0,
                )
                torch.testing.assert_close(out, expected, rtol=0.0, atol=0.0)
            else:
                assert out.numel() == 0

            # 2. Execute parity with DistributedAutoencoderKLWan.tile_merge on 4x7 grid.
            wan_vae = _DummyWanVae(dtype=torch.bfloat16, world_size=world_size)
            grid_4x7 = dve.GridSpec(
                split_dims=(3, 4),
                grid_shape=(4, 7),
                tile_spec={
                    "sample_height": 45,
                    "sample_width": 80,
                    "blend_height": 4,
                    "blend_width": 4,
                    "tile_sample_stride_height": 12,
                    "tile_sample_stride_width": 12,
                },
                output_dtype=torch.bfloat16,
            )
            torch.manual_seed(7)
            tiles_4x7 = {
                (i, j): torch.randn(
                    (1, 3, 2, 9 if i == 3 else 16, 8 if j == 6 else 16),
                    dtype=torch.bfloat16,
                )
                * 0.7
                for i in range(4)
                for j in range(7)
            }

            def split_wan(_z: torch.Tensor):
                tasks = [
                    dve.TileTask(
                        tile_id=i * 7 + j,
                        grid_coord=(i, j),
                        tensor=tiles_4x7[(i, j)],
                        workload=tiles_4x7[(i, j)].shape[-2]
                        * tiles_4x7[(i, j)].shape[-1],
                    )
                    for i in range(4)
                    for j in range(7)
                ]
                return tasks, grid_4x7

            wan_merge_bound = (
                wan_vae_mod.DistributedAutoencoderKLWan.tile_merge.__get__(
                    wan_vae, _DummyWanVae
                )
            )
            wan_op = dve.DistributedOperator(
                split=split_wan,
                exec=lambda task: task.tensor,
                merge=wan_merge_bound,
            )
            wan_out = executor.execute(
                torch.zeros((1, 3, 2, 45, 80), dtype=torch.bfloat16),
                wan_op,
                broadcast_result=False,
            )
            if rank == 0:
                ref_out = _upstream_tile_merge(tiles_4x7, grid_4x7)
                torch.testing.assert_close(wan_out, ref_out, rtol=0.0, atol=0.0)
                assert wan_vae.clear_cache_calls == 1
            else:
                assert wan_out.numel() == 0

            # 3. _sync_errors precedence: RuntimeError (2) on rank 1 beats OOM (1).
            expected_msg = "boom" if rank == 1 else "another rank failed"
            with (
                pytest.raises(RuntimeError, match=expected_msg),
                executor._sync_errors("test"),
            ):
                if rank == 0:
                    raise torch.OutOfMemoryError("oom")
                if rank == 1:
                    raise ValueError("boom")
        finally:
            dve.get_world_group = orig_get_world_group
            _restore_executor_methods()
    finally:
        dist.destroy_process_group()


def test_gloo_execute_parity_and_error_precedence() -> None:
    port = _find_free_port()
    mp.spawn(
        _gloo_worker,
        args=(8, port),
        nprocs=8,
        join=True,
    )


@pytest.mark.parametrize(
    "case_name,grid_shape,tile_shapes,tile_spec,dtype,channels,patch_size,max_rel_l2",
    [
        (
            "4x7_1280x720_bf16",
            (4, 7),
            {
                (i, j): (144 if i == 3 else 256, 128 if j == 6 else 256)
                for i in range(4)
                for j in range(7)
            },
            {
                "sample_height": 720,
                "sample_width": 1280,
                "blend_height": 64,
                "blend_width": 64,
                "tile_sample_stride_height": 192,
                "tile_sample_stride_width": 192,
            },
            torch.bfloat16,
            3,
            None,
            0.0,
        ),
        (
            "2x4_1280x720_bf16",
            (2, 4),
            {
                (i, j): (352 if i == 1 else 432, 320 if j == 3 else 384)
                for i in range(2)
                for j in range(4)
            },
            {
                "sample_height": 720,
                "sample_width": 1280,
                "blend_height": 64,
                "blend_width": 64,
                "tile_sample_stride_height": 368,
                "tile_sample_stride_width": 320,
            },
            torch.bfloat16,
            3,
            None,
            0.0,
        ),
        (
            "1x1_bf16",
            (1, 1),
            {(0, 0): (64, 96)},
            {
                "sample_height": 64,
                "sample_width": 96,
                "blend_height": 16,
                "blend_width": 16,
                "tile_sample_stride_height": 48,
                "tile_sample_stride_width": 80,
            },
            torch.bfloat16,
            3,
            None,
            0.0,
        ),
        (
            "patch2_nonpow2_f32",
            (2, 2),
            {(0, 0): (60, 60), (0, 1): (60, 18), (1, 0): (20, 60), (1, 1): (20, 18)},
            {
                "sample_height": 68,
                "sample_width": 66,
                "blend_height": 12,
                "blend_width": 12,
                "tile_sample_stride_height": 48,
                "tile_sample_stride_width": 48,
            },
            torch.float32,
            12,
            2,
            1e-6,
        ),
    ],
)
def test_jax_and_torch_tile_merge_parity(
    case_name: str,
    grid_shape: tuple[int, int],
    tile_shapes: dict[tuple[int, int], tuple[int, int]],
    tile_spec: dict[str, int],
    dtype: torch.dtype,
    channels: int,
    patch_size: int | None,
    max_rel_l2: float,
) -> None:
    del case_name
    torch.manual_seed(123)
    grid_h, grid_w = grid_shape
    frames = 3
    world_size = 8
    max_h = max(h for h, _ in tile_shapes.values())
    max_w = max(w for _, w in tile_shapes.values())
    max_tiles = max(1, (len(tile_shapes) + world_size - 1) // world_size)

    tile_gather_pt = [
        torch.zeros((max_tiles, 1, channels, frames, max_h, max_w), dtype=dtype)
        for _ in range(world_size)
    ]
    coord_map: dict[tuple[int, ...], torch.Tensor] = {}
    ranks: list[int] = []
    indices: list[int] = []
    heights: list[int] = []
    widths: list[int] = []
    tid = 0
    for i in range(grid_h):
        for j in range(grid_w):
            h, w = tile_shapes[(i, j)]
            tile = torch.randn((1, channels, frames, h, w), dtype=dtype) * 0.7
            coord_map[(i, j)] = tile
            r = tid % world_size
            slot = tid // world_size
            tile_gather_pt[r][slot, :, :, :, :h, :w] = tile
            ranks.append(r)
            indices.append(slot)
            heights.append(h)
            widths.append(w)
            tid += 1

    grid_spec = dve.GridSpec(
        split_dims=(3, 4),
        grid_shape=grid_shape,
        tile_spec=tile_spec,
        output_dtype=dtype,
    )
    ref = _upstream_tile_merge(coord_map, grid_spec, patch_size=patch_size)

    # 1. Pure-functional vectorized PyTorch path.
    out_torch = vae_parallel._merge_tiles_torch(
        coord_map,
        grid_shape,
        tile_spec,
        patch_size=patch_size or 1,
    )
    diff_torch = (ref.float() - out_torch.float()).abs()
    rel_l2_torch = (diff_torch.norm() / (ref.float().norm() + 1e-12)).item()
    assert rel_l2_torch <= max_rel_l2

    # 2. Vectorized in-place blend_v / blend_h.
    if grid_h > 1 and grid_w > 1:
        a = coord_map[(0, 0)].clone()
        b_ref = coord_map[(1, 0)].clone()
        b_vec = coord_map[(1, 0)].clone()
        _upstream_blend_v(a, b_ref, tile_spec["blend_height"])
        vae_parallel._blend_v_vectorized(None, a, b_vec, tile_spec["blend_height"])
        assert (b_ref.float() - b_vec.float()).abs().max().item() <= (
            1e-6 if dtype == torch.float32 else 0.0
        )
        c_ref = coord_map[(0, 1)].clone()
        c_vec = coord_map[(0, 1)].clone()
        _upstream_blend_h(a, c_ref, tile_spec["blend_width"])
        vae_parallel._blend_h_vectorized(None, a, c_vec, tile_spec["blend_width"])
        assert (c_ref.float() - c_vec.float()).abs().max().item() <= (
            1e-6 if dtype == torch.float32 else 0.0
        )

    # 3. Single-graph JAX gather + list merge paths (compiled with jax.jit).
    j_dtype = jnp.bfloat16 if dtype == torch.bfloat16 else jnp.float32
    tile_gather_jax = [
        jnp.asarray(t.float().numpy(), dtype=j_dtype) for t in tile_gather_pt
    ]
    tiles_list_jax = [
        jnp.asarray(coord_map[(i, j)].float().numpy(), dtype=j_dtype)
        for i in range(grid_h)
        for j in range(grid_w)
    ]

    gather_fn = jax.jit(
        vae_parallel._merge_tiles_from_gather_jax,
        static_argnums=tuple(range(1, 14)),
    )
    out_jax_gather = gather_fn(
        tile_gather_jax,
        tuple(ranks),
        tuple(indices),
        tuple(heights),
        tuple(widths),
        grid_h,
        grid_w,
        tile_spec["tile_sample_stride_height"],
        tile_spec["tile_sample_stride_width"],
        tile_spec["blend_height"],
        tile_spec["blend_width"],
        tile_spec["sample_height"],
        tile_spec["sample_width"],
        patch_size or 1,
    )

    list_fn = jax.jit(
        vae_parallel._merge_tiles_from_list_jax,
        static_argnums=tuple(range(1, 10)),
    )
    out_jax_list = list_fn(
        tiles_list_jax,
        grid_h,
        grid_w,
        tile_spec["tile_sample_stride_height"],
        tile_spec["tile_sample_stride_width"],
        tile_spec["blend_height"],
        tile_spec["blend_width"],
        tile_spec["sample_height"],
        tile_spec["sample_width"],
        patch_size or 1,
    )

    for out_jax in (out_jax_gather, out_jax_list):
        out_pt = torch.from_numpy(np.array(out_jax.astype(jnp.float32), copy=True)).to(
            dtype
        )
        diff_jax = (ref.float() - out_pt.float()).abs()
        rel_l2_jax = (diff_jax.norm() / (ref.float().norm() + 1e-12)).item()
        assert rel_l2_jax <= max_rel_l2


def test_jax_op_schema_registration() -> None:
    op_gather = vae_parallel._get_jax_merge_from_gather_op()
    op_list = vae_parallel._get_jax_merge_from_tiles_op()
    assert op_gather is not None
    assert op_list is not None


def test_tile_2x4_split_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    _restore_executor_methods()
    wan_cls = wan_vae_mod.DistributedAutoencoderKLWan
    try:
        monkeypatch.setenv(vae_parallel._ENV_FLAG, "1")
        monkeypatch.setenv(vae_parallel._TILE_2X4_ENV_FLAG, "1")
        assert vae_parallel.apply() is True
        assert wan_cls.tile_split is vae_parallel._tile_split_2x4

        dummy = _DummyWanVae(patch_size=None, dtype=torch.bfloat16, world_size=8)
        dummy._conv_idx = [0]
        z = torch.zeros((1, 16, 4, 90, 160), dtype=torch.bfloat16)

        tasks, grid = wan_cls.tile_split(dummy, z)
        assert grid.grid_shape == (2, 4)
        assert len(tasks) == 8
        assert grid.tile_spec["sample_height"] == 720
        assert grid.tile_spec["sample_width"] == 1280
        assert grid.tile_spec["blend_height"] == 64
        assert grid.tile_spec["blend_width"] == 64
        # Non-720p latents (e.g. startup dummy run / 480p) fall back to orig_split.
        z_480p = torch.zeros((1, 16, 4, 60, 104), dtype=torch.bfloat16)
        tasks_480p, grid_480p = wan_cls.tile_split(dummy, z_480p)
        assert grid_480p.grid_shape == (3, 5)
        assert len(tasks_480p) == 15

        # Restores original tile_sample_* attributes after split.
        assert dummy.tile_sample_min_height == 256
        assert dummy.tile_sample_min_width == 256
        assert dummy.tile_sample_stride_height == 192
        assert dummy.tile_sample_stride_width == 192
    finally:
        _restore_executor_methods()
