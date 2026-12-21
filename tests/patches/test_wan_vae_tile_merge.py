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
from typing import Any
from unittest.mock import MagicMock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from diffusers.models.autoencoders import AutoencoderKLWan
from vllm_omni.diffusion.distributed.autoencoders import (
    autoencoder_kl_wan as wan_vae_mod,
)
from vllm_omni.diffusion.distributed.autoencoders import (
    distributed_vae_executor as dve,
)

from vllm_omni_torchtpu.patches import wan_vae_tile_merge

_WAN_CLS = wan_vae_mod.DistributedAutoencoderKLWan
_PATCHED_NAMES = ("blend_v", "blend_h", "tile_merge", "tile_split")
_PATCH_FLAG_ATTRS = (
    wan_vae_tile_merge._WAN_PATCH_ATTR,
    wan_vae_tile_merge._WAN_SPLIT_PATCH_ATTR,
)
# Stock implementations, captured before any test installs the patch.
_STOCK_TILE_MERGE = _WAN_CLS.tile_merge
_STOCK_ENCODE_TILE_MERGE = _WAN_CLS.encode_tile_merge
_STOCK_TILE_SPLIT = _WAN_CLS.tile_split


@pytest.fixture
def wan_cls():
    """Yields ``DistributedAutoencoderKLWan`` and undoes any patch afterwards."""
    missing = object()
    names = _PATCHED_NAMES + _PATCH_FLAG_ATTRS
    saved = {name: _WAN_CLS.__dict__.get(name, missing) for name in names}
    yield _WAN_CLS
    for name, value in saved.items():
        if value is not missing:
            setattr(_WAN_CLS, name, value)
        elif name in _WAN_CLS.__dict__:
            delattr(_WAN_CLS, name)


class _DummyWanVae:
    """Minimal ``DistributedAutoencoderKLWan`` stand-in for CPU merge/split tests.

    ``blend_v`` / ``blend_h`` dispatch to whatever is currently installed on
    ``DistributedAutoencoderKLWan`` (stock or patched).
    """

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

    def blend_v(self, a: torch.Tensor, b: torch.Tensor, extent: int) -> torch.Tensor:
        return _WAN_CLS.blend_v(self, a, b, extent)

    def blend_h(self, a: torch.Tensor, b: torch.Tensor, extent: int) -> torch.Tensor:
        return _WAN_CLS.blend_h(self, a, b, extent)


class _StockWanVae(_DummyWanVae):
    """Stand-in that always uses the upstream diffusers blend loops."""

    blend_v = AutoencoderKLWan.blend_v
    blend_h = AutoencoderKLWan.blend_h


def _clone_map(
    coord_tensor_map: dict[tuple[int, ...], torch.Tensor],
) -> dict[tuple[int, ...], torch.Tensor]:
    # Stock blend_v / blend_h write into their second argument.
    return {k: v.clone() for k, v in coord_tensor_map.items()}


def _stock_tile_merge(
    coord_tensor_map: dict[tuple[int, ...], torch.Tensor],
    grid_spec: dve.GridSpec,
    *,
    patch_size: int | None = None,
) -> torch.Tensor:
    """Runs the unpatched upstream ``tile_merge`` with upstream blends."""
    vae = _StockWanVae(patch_size=patch_size)
    return _STOCK_TILE_MERGE(vae, _clone_map(coord_tensor_map), grid_spec)


class _FakeTpuTile:
    """Tensor stand-in that reports a TPU device, for routing tests."""

    def __init__(self, name: str, ndim: int = 5) -> None:
        self.name = name
        self.ndim = ndim
        self.device = SimpleNamespace(type="tpu")

    def contiguous(self) -> _FakeTpuTile:
        return self


def test_vae_tile_merge_gate_and_idempotency(
    wan_cls: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    orig_merge = wan_cls.tile_merge
    orig_blend_v = wan_cls.blend_v
    orig_blend_h = wan_cls.blend_h
    orig_split = wan_cls.tile_split

    mock_info = MagicMock()
    mock_warn = MagicMock()
    monkeypatch.setattr(wan_vae_tile_merge.logger, "info", mock_info)
    monkeypatch.setattr(wan_vae_tile_merge.logger, "warning", mock_warn)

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
    fast_merge = wan_cls.tile_merge
    assert fast_merge is not orig_merge
    assert fast_merge.__wrapped__ is orig_merge
    assert wan_cls.blend_v is wan_vae_tile_merge._blend_v_vectorized
    assert wan_cls.blend_h is wan_vae_tile_merge._blend_h_vectorized
    assert wan_cls.tile_split is orig_split

    # Idempotent second call.
    assert wan_vae_tile_merge.apply_wan_vae_tile_merge_patches() is False
    assert wan_cls.tile_merge is fast_merge

    # Enabling TILE_2X4=1 patches tile_split independently.
    monkeypatch.setenv(wan_vae_tile_merge._TILE_2X4_ENV_FLAG, "1")
    assert wan_vae_tile_merge.apply_wan_vae_tile_merge_patches() is True
    assert mock_info.call_count == 2
    fast_split = wan_cls.tile_split
    assert fast_split is not orig_split
    assert fast_split.__wrapped__ is orig_split
    assert wan_vae_tile_merge.apply_wan_vae_tile_merge_patches() is False
    assert wan_cls.tile_split is fast_split
    assert wan_cls.tile_merge is fast_merge


def test_drift_guards_skip_cleanly(
    wan_cls: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_warn = MagicMock()
    monkeypatch.setattr(wan_vae_tile_merge.logger, "warning", mock_warn)
    monkeypatch.setenv(wan_vae_tile_merge._FAST_MERGE_ENV_FLAG, "1")
    monkeypatch.setenv(wan_vae_tile_merge._TILE_2X4_ENV_FLAG, "1")
    monkeypatch.setattr(wan_cls, "tile_merge", None)
    monkeypatch.setattr(wan_cls, "tile_split", None)
    orig_blend_v = wan_cls.blend_v

    assert wan_vae_tile_merge.apply_wan_vae_tile_merge_patches() is False
    assert mock_warn.call_count == 2
    assert wan_cls.blend_v is orig_blend_v
    assert wan_cls.tile_merge is None
    assert wan_cls.tile_split is None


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
def test_jax_merge_and_vectorized_blend_parity(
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
    ref = _stock_tile_merge(coord_map, grid_spec, patch_size=patch_size)
    max_abs = 1e-6 if dtype == torch.float32 else 0.0

    # 1. Vectorized in-place blend_v / blend_h vs upstream AutoencoderKLWan.
    if grid_h > 1 and grid_w > 1:
        a = coord_map[(0, 0)].clone()
        b_ref = coord_map[(1, 0)].clone()
        b_vec = coord_map[(1, 0)].clone()
        AutoencoderKLWan.blend_v(None, a, b_ref, tile_spec["blend_height"])
        wan_vae_tile_merge._blend_v_vectorized(
            None, a, b_vec, tile_spec["blend_height"]
        )
        assert (b_ref.float() - b_vec.float()).abs().max().item() <= max_abs
        c_ref = coord_map[(0, 1)].clone()
        c_vec = coord_map[(0, 1)].clone()
        AutoencoderKLWan.blend_h(None, a, c_ref, tile_spec["blend_width"])
        wan_vae_tile_merge._blend_h_vectorized(None, a, c_vec, tile_spec["blend_width"])
        assert (c_ref.float() - c_vec.float()).abs().max().item() <= max_abs

    # 2. Single-graph JAX list merge path (compiled with jax.jit).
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
    if dtype == torch.bfloat16 and jax.default_backend() != "cpu":
        # On TPU, XLA fuses `a * w_a + b * w_b` in FP32 VPU registers before a
        # single BF16 round, whereas eager PyTorch CPU rounds each intermediate
        # BF16 product separately (up to ~1-2 BF16 ULPs on blended overlaps).
        assert rel_l2_jax <= 3e-3
        assert diff_jax.max().item() <= 2.5e-2
    else:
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


def _grid_4x7_small(dtype: torch.dtype) -> tuple[dict, dve.GridSpec]:
    grid = dve.GridSpec(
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
        output_dtype=dtype,
    )
    torch.manual_seed(7)
    tiles = {
        (i, j): torch.randn(
            (1, 3, 2, 9 if i == 3 else 16, 8 if j == 6 else 16),
            dtype=dtype,
        )
        * 0.7
        for i in range(4)
        for j in range(7)
    }
    return tiles, grid


def test_tile_merge_cpu_uses_stock_merge_and_matches_stock(
    wan_cls: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(wan_vae_tile_merge._FAST_MERGE_ENV_FLAG, "1")
    assert wan_vae_tile_merge.apply_wan_vae_tile_merge_patches() is True
    monkeypatch.setattr(
        wan_vae_tile_merge,
        "_get_jax_merge_from_tiles_op",
        lambda: pytest.fail("CPU tiles must not reach the JAX merge op"),
    )

    tiles, grid = _grid_4x7_small(torch.bfloat16)
    ref = _stock_tile_merge(tiles, grid)

    wan_vae = _DummyWanVae(dtype=torch.bfloat16, world_size=8)
    out = wan_cls.tile_merge(wan_vae, _clone_map(tiles), grid)
    torch.testing.assert_close(out, ref, rtol=0.0, atol=0.0)
    # The stock tile_merge clears the cache itself; the wrapper must not add one.
    assert wan_vae.clear_cache_calls == 1


def test_tile_merge_routing(wan_cls: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    orig_calls: list[tuple[Any, Any, Any]] = []

    def _spy_orig_merge(self: Any, coord_tensor_map: Any, grid_spec: Any) -> str:
        orig_calls.append((self, coord_tensor_map, grid_spec))
        return "stock"

    op_calls: list[tuple[Any, ...]] = []

    def _fake_op(*args: Any) -> str:
        op_calls.append(args)
        return "fast"

    monkeypatch.setattr(wan_cls, "tile_merge", _spy_orig_merge)
    monkeypatch.setenv(wan_vae_tile_merge._FAST_MERGE_ENV_FLAG, "1")
    assert wan_vae_tile_merge.apply_wan_vae_tile_merge_patches() is True
    monkeypatch.setattr(
        wan_vae_tile_merge, "_get_jax_merge_from_tiles_op", lambda: _fake_op
    )
    # The patched method must not depend on the env flag after install.
    monkeypatch.delenv(wan_vae_tile_merge._FAST_MERGE_ENV_FLAG)

    tile_spec = {
        "sample_height": 30,
        "sample_width": 50,
        "blend_height": 4,
        "blend_width": 6,
        "tile_sample_stride_height": 12,
        "tile_sample_stride_width": 10,
    }
    grid = dve.GridSpec(split_dims=(3, 4), grid_shape=(2, 3), tile_spec=tile_spec)
    tpu_tiles = {(i, j): _FakeTpuTile(f"t{i}{j}") for i in range(2) for j in range(3)}

    # TPU 5-D tiles on a 2-D grid: one op call, row-major tiles, no stock call.
    vae = _DummyWanVae(patch_size=2)
    assert wan_cls.tile_merge(vae, tpu_tiles, grid) == "fast"
    assert orig_calls == []
    assert vae.clear_cache_calls == 1
    assert len(op_calls) == 1
    tiles_arg, *scalars = op_calls[0]
    assert [t.name for t in tiles_arg] == ["t00", "t01", "t02", "t10", "t11", "t12"]
    assert scalars == [2, 3, 12, 10, 4, 6, 30, 50, 2]

    # patch_size=None is passed to the op as 1.
    assert wan_cls.tile_merge(_DummyWanVae(), tpu_tiles, grid) == "fast"
    assert op_calls[1][-1] == 1
    del op_calls[:]

    # CPU tiles, non-5-D tiles and non-2-D grids all go to the stock tile_merge.
    cpu_tiles = {k: torch.zeros((1, 3, 1, 16, 16)) for k in tpu_tiles}
    tiles_4d = {k: _FakeTpuTile("t4d", ndim=4) for k in tpu_tiles}
    grid_1d = dve.GridSpec(split_dims=(4,), grid_shape=(6,), tile_spec=tile_spec)
    tiles_1d = {(0,): _FakeTpuTile("t1d")}
    for tiles, grid_spec in (
        (cpu_tiles, grid),
        (tiles_4d, grid),
        (tiles_1d, grid_1d),
    ):
        vae = _DummyWanVae()
        assert wan_cls.tile_merge(vae, tiles, grid_spec) == "stock"
        assert orig_calls[-1] == (vae, tiles, grid_spec)
        assert vae.clear_cache_calls == 0
    assert len(orig_calls) == 3
    assert op_calls == []


@pytest.mark.parametrize(
    "dtype,max_abs", [(torch.bfloat16, 0.0), (torch.float32, 1e-6)]
)
def test_encode_tile_merge_with_vectorized_blends_matches_stock(
    wan_cls: Any, monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, max_abs: float
) -> None:
    grid = dve.GridSpec(
        split_dims=(3, 4),
        grid_shape=(3, 4),
        tile_spec={
            "latent_height": 45,
            "latent_width": 80,
            "blend_height": 8,
            "blend_width": 8,
            "tile_latent_stride_height": 24,
            "tile_latent_stride_width": 24,
        },
    )
    torch.manual_seed(11)
    tiles = {
        (i, j): torch.randn(
            (1, 16, 2, 13 if i == 2 else 32, 24 if j == 3 else 32), dtype=dtype
        )
        for i in range(3)
        for j in range(4)
    }
    ref = _STOCK_ENCODE_TILE_MERGE(_StockWanVae(), _clone_map(tiles), grid)
    assert ref.shape == (1, 16, 2, 45, 80)

    monkeypatch.setenv(wan_vae_tile_merge._FAST_MERGE_ENV_FLAG, "1")
    assert wan_vae_tile_merge.apply_wan_vae_tile_merge_patches() is True
    assert wan_cls.encode_tile_merge is _STOCK_ENCODE_TILE_MERGE
    out = wan_cls.encode_tile_merge(_DummyWanVae(), _clone_map(tiles), grid)
    assert out.dtype == ref.dtype
    assert (out.float() - ref.float()).abs().max().item() <= max_abs


def test_tile_2x4_split_geometry(wan_cls: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(wan_vae_tile_merge._TILE_2X4_ENV_FLAG, "1")
    assert wan_vae_tile_merge.apply_wan_vae_tile_merge_patches() is True
    assert wan_cls.tile_split.__wrapped__ is _STOCK_TILE_SPLIT
    # The patched method must not depend on the env flag after install.
    monkeypatch.delenv(wan_vae_tile_merge._TILE_2X4_ENV_FLAG)

    dummy = _DummyWanVae(patch_size=None, dtype=torch.bfloat16, world_size=8)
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


@pytest.mark.parametrize(
    "world_size,patch_size", [(4, None), (7, None), (16, None), (8, 2), (16, 2)]
)
def test_tile_2x4_split_gating_keeps_stock_grid(
    wan_cls: Any,
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    patch_size: int | None,
) -> None:
    z = torch.zeros((1, 16, 4, 90, 160), dtype=torch.bfloat16)
    ref_tasks, ref_grid = _STOCK_TILE_SPLIT(
        _DummyWanVae(patch_size=patch_size, world_size=world_size), z
    )
    assert ref_grid.grid_shape == (4, 7)

    monkeypatch.setenv(wan_vae_tile_merge._TILE_2X4_ENV_FLAG, "1")
    assert wan_vae_tile_merge.apply_wan_vae_tile_merge_patches() is True
    tasks, grid = wan_cls.tile_split(
        _DummyWanVae(patch_size=patch_size, world_size=world_size), z
    )
    assert grid == ref_grid
    assert len(tasks) == len(ref_tasks) == 28


def test_tile_2x4_split_restores_attrs_when_orig_split_raises(
    wan_cls: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[int, int, int, int]] = []

    def _raising_split(self: Any, z: torch.Tensor) -> Any:
        seen.append(
            (
                self.tile_sample_min_height,
                self.tile_sample_stride_height,
                self.tile_sample_min_width,
                self.tile_sample_stride_width,
            )
        )
        raise RuntimeError("split failed")

    monkeypatch.setattr(wan_cls, "tile_split", _raising_split)
    monkeypatch.setenv(wan_vae_tile_merge._TILE_2X4_ENV_FLAG, "1")
    assert wan_vae_tile_merge.apply_wan_vae_tile_merge_patches() is True

    dummy = _DummyWanVae(patch_size=None, dtype=torch.bfloat16, world_size=8)
    z = torch.zeros((1, 16, 4, 90, 160), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="split failed"):
        wan_cls.tile_split(dummy, z)

    assert seen == [(432, 368, 384, 320)]
    assert dummy.tile_sample_min_height == 256
    assert dummy.tile_sample_stride_height == 192
    assert dummy.tile_sample_min_width == 256
    assert dummy.tile_sample_stride_width == 192
