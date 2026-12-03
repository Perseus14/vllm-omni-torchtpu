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
"""CPU unit tests for ``patches.wan_vae_tile_merge``."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm_omni.diffusion.distributed.autoencoders import (
    autoencoder_kl_wan as wan_vae_mod,
)
from vllm_omni.diffusion.distributed.autoencoders import (
    distributed_vae_executor as dve,
)

from vllm_omni_torchtpu.patches import wan_vae_tile_merge


def _restore_wan_methods() -> None:
    wan_cls = wan_vae_mod.DistributedAutoencoderKLWan
    for orig_attr, target_attr in (
        (wan_vae_tile_merge._ORIG_BLEND_V_ATTR, "blend_v"),
        (wan_vae_tile_merge._ORIG_BLEND_H_ATTR, "blend_h"),
        (wan_vae_tile_merge._ORIG_TILE_MERGE_ATTR, "tile_merge"),
        (wan_vae_tile_merge._ORIG_TILE_SPLIT_ATTR, "tile_split"),
    ):
        if hasattr(wan_cls, orig_attr):
            setattr(wan_cls, target_attr, getattr(wan_cls, orig_attr))
            delattr(wan_cls, orig_attr)
    for flag_attr in (
        wan_vae_tile_merge._WAN_PATCH_ATTR,
        wan_vae_tile_merge._WAN_SPLIT_PATCH_ATTR,
    ):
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


def test_vae_tile_merge_gate_and_idempotency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _restore_wan_methods()
    wan_cls = wan_vae_mod.DistributedAutoencoderKLWan
    orig_merge = wan_cls.tile_merge
    orig_blend_v = wan_cls.blend_v
    orig_blend_h = wan_cls.blend_h
    orig_split = wan_cls.tile_split

    mock_info = MagicMock()
    mock_warn = MagicMock()
    monkeypatch.setattr(wan_vae_tile_merge.logger, "info", mock_info)
    monkeypatch.setattr(wan_vae_tile_merge.logger, "warning", mock_warn)

    try:
        # Both gates default OFF.
        monkeypatch.delenv(wan_vae_tile_merge._FAST_MERGE_ENV_FLAG, raising=False)
        monkeypatch.delenv(wan_vae_tile_merge._TILE_2X4_ENV_FLAG, raising=False)
        assert wan_vae_tile_merge.apply_wan_vae_tile_merge_patches() is False
        assert wan_cls.tile_merge is orig_merge
        assert wan_cls.blend_v is orig_blend_v
        assert wan_cls.blend_h is orig_blend_h
        assert wan_cls.tile_split is orig_split

        # FAST_MERGE=1 patches blend_v, blend_h, tile_merge only.
        monkeypatch.setenv(wan_vae_tile_merge._FAST_MERGE_ENV_FLAG, "1")
        assert wan_vae_tile_merge.apply_wan_vae_tile_merge_patches() is True
        assert mock_info.call_count == 1
        assert mock_warn.call_count == 0
        assert wan_cls.tile_merge is wan_vae_tile_merge._tile_merge_fast
        assert wan_cls.blend_v is wan_vae_tile_merge._blend_v_vectorized
        assert wan_cls.blend_h is wan_vae_tile_merge._blend_h_vectorized
        assert wan_cls.tile_split is orig_split

        # Idempotent second call.
        assert wan_vae_tile_merge.apply_wan_vae_tile_merge_patches() is False

        # Enabling TILE_2X4=1 patches tile_split independently.
        monkeypatch.setenv(wan_vae_tile_merge._TILE_2X4_ENV_FLAG, "1")
        assert wan_vae_tile_merge.apply_wan_vae_tile_merge_patches() is True
        assert mock_info.call_count == 2
        assert wan_cls.tile_split is wan_vae_tile_merge._tile_split_2x4
        assert wan_vae_tile_merge.apply_wan_vae_tile_merge_patches() is False
    finally:
        _restore_wan_methods()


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
    coord_map: dict[tuple[int, ...], torch.Tensor] = {}
    for i in range(grid_h):
        for j in range(grid_w):
            h, w = tile_shapes[(i, j)]
            tile = torch.randn((1, channels, frames, h, w), dtype=dtype) * 0.7
            coord_map[(i, j)] = tile

    grid_spec = dve.GridSpec(
        split_dims=(3, 4),
        grid_shape=grid_shape,
        tile_spec=tile_spec,
        output_dtype=dtype,
    )
    ref = _upstream_tile_merge(coord_map, grid_spec, patch_size=patch_size)

    # 1. Pure-functional vectorized PyTorch path.
    out_torch = wan_vae_tile_merge._merge_tiles_torch(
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
        wan_vae_tile_merge._blend_v_vectorized(
            None, a, b_vec, tile_spec["blend_height"]
        )
        assert (b_ref.float() - b_vec.float()).abs().max().item() <= (
            1e-6 if dtype == torch.float32 else 0.0
        )
        c_ref = coord_map[(0, 1)].clone()
        c_vec = coord_map[(0, 1)].clone()
        _upstream_blend_h(a, c_ref, tile_spec["blend_width"])
        wan_vae_tile_merge._blend_h_vectorized(None, a, c_vec, tile_spec["blend_width"])
        assert (c_ref.float() - c_vec.float()).abs().max().item() <= (
            1e-6 if dtype == torch.float32 else 0.0
        )

    # 3. Single-graph JAX list merge path (compiled with jax.jit).
    j_dtype = jnp.bfloat16 if dtype == torch.bfloat16 else jnp.float32
    tiles_list_jax = [
        jnp.asarray(coord_map[(i, j)].float().numpy(), dtype=j_dtype)
        for i in range(grid_h)
        for j in range(grid_w)
    ]

    list_fn = jax.jit(
        wan_vae_tile_merge._merge_tiles_from_list_jax,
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

    out_pt = torch.from_numpy(np.array(out_jax_list.astype(jnp.float32), copy=True)).to(
        dtype
    )
    diff_jax = (ref.float() - out_pt.float()).abs()
    rel_l2_jax = (diff_jax.norm() / (ref.float().norm() + 1e-12)).item()
    assert rel_l2_jax <= max_rel_l2


def test_jax_op_schema_registration_and_fake_trace() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    op_list = wan_vae_tile_merge._get_jax_merge_from_tiles_op()
    assert op_list is not None

    with FakeTensorMode():
        fake_tiles = [torch.empty((1, 3, 2, 16, 16), dtype=torch.bfloat16)] * 4
        out = op_list(fake_tiles, 2, 2, 12, 12, 4, 4, 24, 24, 1)
    assert out.shape == (1, 3, 2, 24, 24)
    assert out.dtype == torch.bfloat16


def test_tile_merge_fast_method_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    _restore_wan_methods()
    wan_cls = wan_vae_mod.DistributedAutoencoderKLWan
    try:
        monkeypatch.setenv(wan_vae_tile_merge._FAST_MERGE_ENV_FLAG, "1")
        assert wan_vae_tile_merge.apply_wan_vae_tile_merge_patches() is True
        wan_vae = _DummyWanVae(dtype=torch.bfloat16, world_size=8)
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
        out = wan_cls.tile_merge(wan_vae, tiles_4x7, grid_4x7)
        ref = _upstream_tile_merge(tiles_4x7, grid_4x7)
        torch.testing.assert_close(out, ref, rtol=0.0, atol=0.0)
        assert wan_vae.clear_cache_calls == 1
    finally:
        _restore_wan_methods()


def test_tile_2x4_split_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    _restore_wan_methods()
    wan_cls = wan_vae_mod.DistributedAutoencoderKLWan
    try:
        monkeypatch.setenv(wan_vae_tile_merge._TILE_2X4_ENV_FLAG, "1")
        assert wan_vae_tile_merge.apply_wan_vae_tile_merge_patches() is True
        assert wan_cls.tile_split is wan_vae_tile_merge._tile_split_2x4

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
        _restore_wan_methods()
