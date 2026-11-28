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

"""TPU compatibility and fast rank-0 merge for distributed tile VAE decoding.

``vllm_omni``'s ``DistributedVaeExecutor`` uses ``dist.all_reduce(...,
op=dist.ReduceOp.MAX)`` in both ``_sync_errors`` and
``_compute_global_padding_shape``. On ``torch_tpu``, XLA lowering currently
supports only ``ReduceOp.SUM`` for device ``all_reduce``, causing
``vae_parallel_mode="tile"`` to fail compilation. In addition, running
``execute`` asynchronously without device synchronization across collectives
and rank-0-only merge causes PJRT collective wave hangs on startup dummy runs.

Finally, upstream ``AutoencoderKLWan.blend_v`` / ``blend_h`` run 64-iteration
Python loops of per-row / per-column slice writes, dispatching thousands of
small eager XLA ops during rank-0 ``tile_merge``.

When ``VLLM_OMNI_WAN_VAE_PP_FIX=1`` is set, this module idempotently patches
``DistributedVaeExecutor`` (and ``DistributedAutoencoderKLWan``) to:
- Replace ``ReduceOp.MAX`` with ``dist.all_gather_single`` + local ``.max()``.
- Synchronize the TPU stream around collective boundaries in ``execute``
  (including rank-0 merge completion inside ``_sync_errors("tile merge")``).
- Batch-read tile metadata via ``.tolist()`` in ``_unpack_tiles`` instead of
  per-element scalar device-to-host syncs.
- Run rank-0 ``tile_merge`` vectorized in a single compiled TPU graph via
  ``pallas.jax_op`` directly from ``tile_gather`` (when
  ``VLLM_OMNI_WAN_VAE_FAST_MERGE`` is enabled, default ``1``), with a
  vectorized PyTorch fallback on CPU or custom operators.
- Optionally use a 1-tile-per-rank 2x4 tile grid for 1280x720 decoding when
  ``VLLM_OMNI_WAN_VAE_TILE_2X4=1``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache as run_once
from typing import TYPE_CHECKING, Any

from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    import torch

logger = init_logger(__name__)

_ENV_FLAG = "VLLM_OMNI_WAN_VAE_PP_FIX"
_FAST_MERGE_ENV_FLAG = "VLLM_OMNI_WAN_VAE_FAST_MERGE"
_TILE_2X4_ENV_FLAG = "VLLM_OMNI_WAN_VAE_TILE_2X4"

_PATCH_ATTR = "_wan_opt_vae_pp_patched"
_ORIG_SYNC_ERRORS_ATTR = "_wan_opt_orig_sync_errors"
_ORIG_COMPUTE_SHAPE_ATTR = "_wan_opt_orig_compute_global_padding_shape"
_ORIG_EXECUTE_ATTR = "_wan_opt_orig_execute"
_ORIG_UNPACK_TILES_ATTR = "_wan_opt_orig_unpack_tiles"

_WAN_PATCH_ATTR = "_wan_opt_vae_merge_patched"
_WAN_SPLIT_PATCH_ATTR = "_wan_opt_vae_split_patched"
_ORIG_BLEND_V_ATTR = "_wan_opt_orig_blend_v"
_ORIG_BLEND_H_ATTR = "_wan_opt_orig_blend_h"
_ORIG_TILE_MERGE_ATTR = "_wan_opt_orig_tile_merge"
_ORIG_TILE_SPLIT_ATTR = "_wan_opt_orig_tile_split"

# 1-tile-per-rank geometry for 1280x720 (90x160 latents) on pp_size=8.
_TILE_2X4_MIN_H = 432
_TILE_2X4_STRIDE_H = 368
_TILE_2X4_MIN_W = 384
_TILE_2X4_STRIDE_W = 320


def _sync_device(device: torch.device) -> None:
    import torch

    if device.type != "cpu" and hasattr(torch, "accelerator"):
        torch.accelerator.synchronize()


def _fast_merge_enabled() -> bool:
    return env_bool(_FAST_MERGE_ENV_FLAG, default=True)()


def _tile_2x4_enabled() -> bool:
    return env_bool(_TILE_2X4_ENV_FLAG, default=False)()


@functools.lru_cache(maxsize=64)
def _get_blend_weights_torch(
    extent: int,
    dtype: torch.dtype,
    device_type: str,
    device_index: int | None,
    axis: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    device = (
        torch.device(device_type)
        if device_index is None
        else torch.device(device_type, device_index)
    )
    # Build on CPU in float64 to match Python's ``y / extent`` rounding and avoid
    # allocating float64 tensors on TPU devices.
    ramp = torch.arange(extent, dtype=torch.float64) / extent
    w_b = ramp.to(dtype=dtype).to(device=device)
    w_a = (1.0 - ramp).to(dtype=dtype).to(device=device)
    shape = (1, 1, 1, extent, 1) if axis == -2 else (1, 1, 1, 1, extent)
    return w_a.view(shape), w_b.view(shape)


def _blend_v_vectorized(
    self: Any,
    a: torch.Tensor,
    b: torch.Tensor,
    blend_extent: int,
) -> torch.Tensor:
    """Vectorized vertical overlap blend matching ``AutoencoderKLWan.blend_v``."""
    bh = min(a.shape[-2], b.shape[-2], int(blend_extent))
    if bh > 0:
        w_a, w_b = _get_blend_weights_torch(
            bh, b.dtype, b.device.type, b.device.index, -2
        )
        b[:, :, :, :bh, :] = a[:, :, :, -bh:, :] * w_a + b[:, :, :, :bh, :] * w_b
    return b


def _blend_h_vectorized(
    self: Any,
    a: torch.Tensor,
    b: torch.Tensor,
    blend_extent: int,
) -> torch.Tensor:
    """Vectorized horizontal overlap blend matching ``AutoencoderKLWan.blend_h``."""
    bw = min(a.shape[-1], b.shape[-1], int(blend_extent))
    if bw > 0:
        w_a, w_b = _get_blend_weights_torch(
            bw, b.dtype, b.device.type, b.device.index, -1
        )
        b[:, :, :, :, :bw] = a[:, :, :, :, -bw:] * w_a + b[:, :, :, :, :bw] * w_b
    return b


def _merge_tiles_torch(
    coord_tensor_map: dict[tuple[int, ...], torch.Tensor],
    grid_shape: tuple[int, int],
    tile_spec: dict[str, Any],
    patch_size: int = 1,
) -> torch.Tensor:
    """Pure-functional vectorized PyTorch tile merge matching ``tile_merge``."""
    import torch

    grid_h, grid_w = grid_shape
    stride_h = int(tile_spec["tile_sample_stride_height"])
    stride_w = int(tile_spec["tile_sample_stride_width"])
    blend_h = int(tile_spec["blend_height"])
    blend_w = int(tile_spec["blend_width"])
    sample_h = int(tile_spec["sample_height"])
    sample_w = int(tile_spec["sample_width"])

    cur_grid: list[list[torch.Tensor | None]] = [[None] * grid_w for _ in range(grid_h)]
    rows: list[torch.Tensor] = []

    for i in range(grid_h):
        row_slices: list[torch.Tensor] = []
        for j in range(grid_w):
            tile = coord_tensor_map[(i, j)]
            if i > 0:
                above = cur_grid[i - 1][j]
                assert above is not None
                bh = min(above.shape[-2], tile.shape[-2], blend_h)
                if bh > 0:
                    w_a, w_b = _get_blend_weights_torch(
                        bh, tile.dtype, tile.device.type, tile.device.index, -2
                    )
                    top = above[:, :, :, -bh:, :] * w_a + tile[:, :, :, :bh, :] * w_b
                    tile = (
                        top
                        if bh == tile.shape[-2]
                        else torch.cat((top, tile[:, :, :, bh:, :]), dim=-2)
                    )
            if j > 0:
                left = cur_grid[i][j - 1]
                assert left is not None
                bw = min(left.shape[-1], tile.shape[-1], blend_w)
                if bw > 0:
                    w_a, w_b = _get_blend_weights_torch(
                        bw, tile.dtype, tile.device.type, tile.device.index, -1
                    )
                    lhs = left[:, :, :, :, -bw:] * w_a + tile[:, :, :, :, :bw] * w_b
                    tile = (
                        lhs
                        if bw == tile.shape[-1]
                        else torch.cat((lhs, tile[:, :, :, :, bw:]), dim=-1)
                    )
            cur_grid[i][j] = tile
            row_slices.append(tile[:, :, :, :stride_h, :stride_w])
        rows.append(
            row_slices[0] if len(row_slices) == 1 else torch.cat(row_slices, dim=-1)
        )

    dec = (rows[0] if len(rows) == 1 else torch.cat(rows, dim=3))[
        :, :, :, :sample_h, :sample_w
    ]
    if patch_size > 1:
        from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify

        dec = unpatchify(dec, patch_size=patch_size)
    return torch.clamp(dec, min=-1.0, max=1.0)


def _merge_tile_grid_jax(
    get_tile: Callable[[int, int], Any],
    grid_h: int,
    grid_w: int,
    stride_h: int,
    stride_w: int,
    blend_h: int,
    blend_w: int,
    sample_h: int,
    sample_w: int,
    patch_size: int,
) -> Any:
    """Single-graph JAX implementation of Wan ``tile_merge``."""
    import jax.numpy as jnp
    import numpy as np

    cur_grid: list[list[Any]] = [[None] * grid_w for _ in range(grid_h)]
    rows: list[Any] = []
    weights_cache: dict[tuple[int, Any, int], tuple[Any, Any]] = {}

    def get_weights(extent: int, dtype: Any, axis: int) -> tuple[Any, Any]:
        key = (extent, dtype, axis)
        if key not in weights_cache:
            ramp = np.arange(extent, dtype=np.float64) / extent
            w_b = jnp.asarray(ramp, dtype=dtype)
            w_a = jnp.asarray(1.0 - ramp, dtype=dtype)
            shape = (1, 1, 1, extent, 1) if axis == -2 else (1, 1, 1, 1, extent)
            weights_cache[key] = (w_a.reshape(shape), w_b.reshape(shape))
        return weights_cache[key]

    for i in range(grid_h):
        row_slices: list[Any] = []
        for j in range(grid_w):
            tile = get_tile(i, j)
            if i > 0:
                above = cur_grid[i - 1][j]
                bh = min(above.shape[-2], tile.shape[-2], blend_h)
                if bh > 0:
                    w_a, w_b = get_weights(bh, tile.dtype, -2)
                    top = above[:, :, :, -bh:, :] * w_a + tile[:, :, :, :bh, :] * w_b
                    tile = (
                        top
                        if bh == tile.shape[-2]
                        else jnp.concatenate((top, tile[:, :, :, bh:, :]), axis=-2)
                    )
            if j > 0:
                left = cur_grid[i][j - 1]
                bw = min(left.shape[-1], tile.shape[-1], blend_w)
                if bw > 0:
                    w_a, w_b = get_weights(bw, tile.dtype, -1)
                    lhs = left[:, :, :, :, -bw:] * w_a + tile[:, :, :, :, :bw] * w_b
                    tile = (
                        lhs
                        if bw == tile.shape[-1]
                        else jnp.concatenate((lhs, tile[:, :, :, :, bw:]), axis=-1)
                    )
            cur_grid[i][j] = tile
            row_slices.append(
                tile[
                    :,
                    :,
                    :,
                    : min(stride_h, tile.shape[-2]),
                    : min(stride_w, tile.shape[-1]),
                ]
            )
        rows.append(
            row_slices[0]
            if len(row_slices) == 1
            else jnp.concatenate(row_slices, axis=-1)
        )

    dec = (rows[0] if len(rows) == 1 else jnp.concatenate(rows, axis=-2))[
        :, :, :, :sample_h, :sample_w
    ]
    if patch_size > 1:
        b, c_patches, frames, height, width = dec.shape
        channels = c_patches // (patch_size * patch_size)
        dec = dec.reshape(b, channels, patch_size, patch_size, frames, height, width)
        dec = jnp.transpose(dec, (0, 1, 4, 5, 3, 6, 2))
        dec = dec.reshape(b, channels, frames, height * patch_size, width * patch_size)

    lo = jnp.asarray(-1.0, dtype=dec.dtype)
    hi = jnp.asarray(1.0, dtype=dec.dtype)
    return jnp.clip(dec, lo, hi)


def _merge_tiles_from_gather_jax(
    tile_gather: Any,
    tile_ranks: Any,
    tile_indices: Any,
    tile_heights: Any,
    tile_widths: Any,
    grid_h: int,
    grid_w: int,
    stride_h: int,
    stride_w: int,
    blend_h: int,
    blend_w: int,
    sample_h: int,
    sample_w: int,
    patch_size: int,
) -> Any:
    """Slices gathered padded tiles and merges them in one XLA graph."""

    def get_tile(i: int, j: int) -> Any:
        flat_idx = i * grid_w + j
        r = tile_ranks[flat_idx]
        idx = tile_indices[flat_idx]
        h = tile_heights[flat_idx]
        w = tile_widths[flat_idx]
        return tile_gather[r][idx, :, :, :, :h, :w]

    return _merge_tile_grid_jax(
        get_tile,
        grid_h=grid_h,
        grid_w=grid_w,
        stride_h=stride_h,
        stride_w=stride_w,
        blend_h=blend_h,
        blend_w=blend_w,
        sample_h=sample_h,
        sample_w=sample_w,
        patch_size=patch_size,
    )


def _merge_tiles_from_list_jax(
    tiles: Any,
    grid_h: int,
    grid_w: int,
    stride_h: int,
    stride_w: int,
    blend_h: int,
    blend_w: int,
    sample_h: int,
    sample_w: int,
    patch_size: int,
) -> Any:
    """Merges a flat row-major list of tiles in one XLA graph."""

    def get_tile(i: int, j: int) -> Any:
        return tiles[i * grid_w + j]

    return _merge_tile_grid_jax(
        get_tile,
        grid_h=grid_h,
        grid_w=grid_w,
        stride_h=stride_h,
        stride_w=stride_w,
        blend_h=blend_h,
        blend_w=blend_w,
        sample_h=sample_h,
        sample_w=sample_w,
        patch_size=patch_size,
    )


@run_once
def _get_jax_merge_from_gather_op() -> Any:
    import jax
    from torch_tpu._internal import pallas

    _merge_tiles_from_gather_jax.__annotations__ = {
        "tile_gather": list[jax.Array],
        "tile_ranks": list[int],
        "tile_indices": list[int],
        "tile_heights": list[int],
        "tile_widths": list[int],
        "grid_h": int,
        "grid_w": int,
        "stride_h": int,
        "stride_w": int,
        "blend_h": int,
        "blend_w": int,
        "sample_h": int,
        "sample_w": int,
        "patch_size": int,
        "return": jax.Array,
    }
    op = pallas.jax_op("wan_opt::vae_tile_merge_gather", _merge_tiles_from_gather_jax)

    def _fake(
        tile_gather: list[torch.Tensor],
        tile_ranks: list[int],
        tile_indices: list[int],
        tile_heights: list[int],
        tile_widths: list[int],
        grid_h: int,
        grid_w: int,
        stride_h: int,
        stride_w: int,
        blend_h: int,
        blend_w: int,
        sample_h: int,
        sample_w: int,
        patch_size: int,
    ) -> torch.Tensor:
        del tile_ranks, tile_indices, tile_heights, tile_widths
        del grid_h, grid_w, stride_h, stride_w, blend_h, blend_w
        t0 = tile_gather[0]
        b, c, frames = t0.shape[1], t0.shape[2], t0.shape[3]
        if patch_size > 1:
            return t0.new_empty(
                (
                    b,
                    c // (patch_size * patch_size),
                    frames,
                    sample_h * patch_size,
                    sample_w * patch_size,
                )
            )
        return t0.new_empty((b, c, frames, sample_h, sample_w))

    op.register_fake(_fake)
    return op


@run_once
def _get_jax_merge_from_tiles_op() -> Any:
    import jax
    from torch_tpu._internal import pallas

    _merge_tiles_from_list_jax.__annotations__ = {
        "tiles": list[jax.Array],
        "grid_h": int,
        "grid_w": int,
        "stride_h": int,
        "stride_w": int,
        "blend_h": int,
        "blend_w": int,
        "sample_h": int,
        "sample_w": int,
        "patch_size": int,
        "return": jax.Array,
    }
    op = pallas.jax_op("wan_opt::vae_tile_merge_list", _merge_tiles_from_list_jax)

    def _fake(
        tiles: list[torch.Tensor],
        grid_h: int,
        grid_w: int,
        stride_h: int,
        stride_w: int,
        blend_h: int,
        blend_w: int,
        sample_h: int,
        sample_w: int,
        patch_size: int,
    ) -> torch.Tensor:
        del grid_h, grid_w, stride_h, stride_w, blend_h, blend_w
        t0 = tiles[0]
        b, c, frames = t0.shape[0], t0.shape[1], t0.shape[2]
        if patch_size > 1:
            return t0.new_empty(
                (
                    b,
                    c // (patch_size * patch_size),
                    frames,
                    sample_h * patch_size,
                    sample_w * patch_size,
                )
            )
        return t0.new_empty((b, c, frames, sample_h, sample_w))

    op.register_fake(_fake)
    return op


def _tile_merge_fast(
    self: Any,
    coord_tensor_map: dict[tuple[int, ...], torch.Tensor],
    grid_spec: Any,
) -> torch.Tensor:
    """Fast vectorized / single-graph ``DistributedAutoencoderKLWan.tile_merge``."""
    self.clear_cache()
    grid_h, grid_w = grid_spec.grid_shape
    raw_patch = getattr(getattr(self, "config", None), "patch_size", None)
    patch_size = int(raw_patch) if raw_patch is not None else 1

    first_tile = coord_tensor_map[(0, 0)]
    if (
        _fast_merge_enabled()
        and first_tile.device.type != "cpu"
        and first_tile.ndim == 5
        and len(grid_spec.grid_shape) == 2
    ):
        tiles = [coord_tensor_map[(i, j)] for i in range(grid_h) for j in range(grid_w)]
        if all(t.is_contiguous() for t in tiles):
            tile_spec = grid_spec.tile_spec
            return _get_jax_merge_from_tiles_op()(
                tiles,
                int(grid_h),
                int(grid_w),
                int(tile_spec["tile_sample_stride_height"]),
                int(tile_spec["tile_sample_stride_width"]),
                int(tile_spec["blend_height"]),
                int(tile_spec["blend_width"]),
                int(tile_spec["sample_height"]),
                int(tile_spec["sample_width"]),
                patch_size,
            )

    return _merge_tiles_torch(
        coord_tensor_map,
        (int(grid_h), int(grid_w)),
        grid_spec.tile_spec,
        patch_size=patch_size,
    )


def _tile_split_2x4(self: Any, z: torch.Tensor) -> Any:
    """Optionally switches 1280x720 Wan tile split to a 2x4 (1 tile/rank) grid."""
    from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import (
        DistributedAutoencoderKLWan,
    )

    orig_split = getattr(
        DistributedAutoencoderKLWan,
        _ORIG_TILE_SPLIT_ATTR,
        None,
    )
    if orig_split is None:
        orig_split = getattr(self, _ORIG_TILE_SPLIT_ATTR)

    exec_obj = getattr(self, "distributed_executor", None)
    pp_size = min(
        int(getattr(exec_obj, "parallel_size", 1)),
        int(getattr(exec_obj, "world_size", 1)),
    )
    raw_patch = getattr(getattr(self, "config", None), "patch_size", None)
    spatial_ratio = int(getattr(self, "spatial_compression_ratio", 8))

    if (
        not _tile_2x4_enabled()
        or pp_size < 8
        or raw_patch is not None
        or spatial_ratio != 8
        or z.ndim != 5
        or z.shape[-2] * spatial_ratio != 720
        or z.shape[-1] * spatial_ratio != 1280
    ):
        return orig_split(self, z)

    saved = (
        self.tile_sample_min_height,
        self.tile_sample_stride_height,
        self.tile_sample_min_width,
        self.tile_sample_stride_width,
    )
    try:
        self.tile_sample_min_height = _TILE_2X4_MIN_H
        self.tile_sample_stride_height = _TILE_2X4_STRIDE_H
        self.tile_sample_min_width = _TILE_2X4_MIN_W
        self.tile_sample_stride_width = _TILE_2X4_STRIDE_W
        return orig_split(self, z)
    finally:
        (
            self.tile_sample_min_height,
            self.tile_sample_stride_height,
            self.tile_sample_min_width,
            self.tile_sample_stride_width,
        ) = saved


def _is_wan_tile_merge(operator: Any) -> tuple[bool, Any]:
    merge_fn = getattr(operator, "merge", None)
    vae_model = getattr(merge_fn, "__self__", None)
    merge_func = getattr(merge_fn, "__func__", None)
    if vae_model is None or merge_func is None:
        return False, None
    cls = type(vae_model)
    orig_merge = getattr(cls, _ORIG_TILE_MERGE_ATTR, None)
    if merge_func in (_tile_merge_fast, orig_merge):
        return True, vae_model
    return False, None


def _merge_rank0(
    executor: Any,
    meta_gather: list[torch.Tensor],
    tile_gather: list[torch.Tensor],
    grid_spec: Any,
    tid_coord_map: dict[int, tuple[int, ...]],
    operator: Any,
    device: torch.device,
) -> torch.Tensor:
    is_wan_merge, vae_model = _is_wan_tile_merge(operator)
    if (
        is_wan_merge
        and _fast_merge_enabled()
        and device.type != "cpu"
        and len(grid_spec.grid_shape) == 2
        and tuple(grid_spec.split_dims) == (3, 4)
        and tile_gather
        and tile_gather[0].ndim == 6
    ):
        grid_h, grid_w = (int(grid_spec.grid_shape[0]), int(grid_spec.grid_shape[1]))
        coord_loc: dict[tuple[int, ...], tuple[int, int, int, int]] = {}
        for r in range(executor.world_size):
            meta_rows = meta_gather[r].tolist()
            for idx, row in enumerate(meta_rows):
                tid = int(row[0])
                if tid < 0:
                    continue
                coord_loc[tid_coord_map[tid]] = (r, idx, int(row[1]), int(row[2]))

        if len(coord_loc) == grid_h * grid_w and all(
            (i, j) in coord_loc for i in range(grid_h) for j in range(grid_w)
        ):
            tile_ranks: list[int] = []
            tile_indices: list[int] = []
            tile_heights: list[int] = []
            tile_widths: list[int] = []
            for i in range(grid_h):
                for j in range(grid_w):
                    r, idx, h, w = coord_loc[(i, j)]
                    tile_ranks.append(r)
                    tile_indices.append(idx)
                    tile_heights.append(h)
                    tile_widths.append(w)

            tile_spec = grid_spec.tile_spec
            raw_patch = getattr(getattr(vae_model, "config", None), "patch_size", None)
            patch_size = int(raw_patch) if raw_patch is not None else 1
            vae_model.clear_cache()
            return _get_jax_merge_from_gather_op()(
                tile_gather,
                tile_ranks,
                tile_indices,
                tile_heights,
                tile_widths,
                grid_h,
                grid_w,
                int(tile_spec["tile_sample_stride_height"]),
                int(tile_spec["tile_sample_stride_width"]),
                int(tile_spec["blend_height"]),
                int(tile_spec["blend_width"]),
                int(tile_spec["sample_height"]),
                int(tile_spec["sample_width"]),
                patch_size,
            )

    coord_tensor_map = executor._unpack_tiles(
        meta_gather, tile_gather, grid_spec, tid_coord_map
    )
    return operator.merge(coord_tensor_map, grid_spec)


@contextmanager
def _sync_errors_all_gather(self: Any, stage: str) -> Iterator[None]:
    """Agrees on local-stage failures without ``ReduceOp.MAX`` collectives.

    Args:
      self: ``DistributedVaeExecutor`` instance.
      stage: Human-readable stage name included in raised error messages.

    Yields:
      Control to the wrapped stage block on every rank before error reduction.
    """
    import torch
    import torch.distributed as dist

    status = 0
    message = ""
    try:
        yield
    except torch.OutOfMemoryError as error:
        status = 1
        message = str(error)
    except Exception as error:
        # Matches upstream DistributedVaeExecutor._sync_errors: every rank must
        # catch local failures and participate in the collective below so peer
        # ranks do not deadlock waiting on all_gather_single. Non-OOM errors
        # take precedence over OOM on another rank.
        status = 2
        message = f"{type(error).__name__}: {error}"

    self._error_status.fill_(status)
    # Allocate only on the CPU error buffer so OOM reporting stays off-device.
    gathered = torch.empty(
        (self.world_size,),
        dtype=self._error_status.dtype,
        device=self._error_status.device,
    )
    dist.all_gather_single(
        gathered,
        self._error_status.reshape(1),
        group=self._error_group,
    )
    global_status = int(gathered.max().item())
    if global_status == 2:
        detail = message if status == 2 else "another rank failed"
        raise RuntimeError(f"Distributed VAE {stage} failed: {detail}")
    if global_status == 1:
        detail = message if status == 1 else "another rank ran out of memory"
        raise torch.OutOfMemoryError(f"Distributed VAE {stage} failed: {detail}")


def _compute_global_padding_shape_all_gather(
    self: Any,
    local_results: list[tuple[int, torch.Tensor]],
    output_ndim: int,
    device: torch.device,
) -> list[int]:
    """Computes global tile padding shape via ``all_gather_single`` + max.

    Args:
      self: ``DistributedVaeExecutor`` instance.
      local_results: List of ``(tile_id, tile_tensor)`` pairs decoded locally.
      output_ndim: Rank of the decoded output tensor.
      device: Execution device for the collective tensor.

    Returns:
      Maximum ``[tile_count, *tile_dims]`` across all ranks.
    """
    import torch
    import torch.distributed as dist

    with self._sync_errors("shape preparation"):
        local_tile_max_dims = [0] * output_ndim
        for _, tile_tensor in local_results:
            for dim_idx, dim_size in enumerate(tile_tensor.shape):
                local_tile_max_dims[dim_idx] = max(
                    local_tile_max_dims[dim_idx], dim_size
                )
        local_shape_stat = torch.tensor(
            [len(local_results), *local_tile_max_dims],
            dtype=torch.int64,
            device=device,
        )

    gathered = torch.empty(
        (self.world_size, local_shape_stat.numel()),
        dtype=local_shape_stat.dtype,
        device=device,
    )
    dist.all_gather_single(
        gathered,
        local_shape_stat.unsqueeze(0),
        group=self.group,
    )
    return gathered.max(dim=0).values.tolist()


def _unpack_tiles_batched(
    self: Any,
    meta_gather: list[torch.Tensor],
    tile_gather: list[torch.Tensor],
    grid_spec: Any,
    tid_coord_map: dict[int, tuple[int, ...]],
) -> dict[tuple[int, ...], torch.Tensor]:
    """Unpacks gathered tiles after converting per-rank metadata once.

    Args:
      self: ``DistributedVaeExecutor`` instance.
      meta_gather: Per-rank tile metadata tensors from ``gather_tensors``.
      tile_gather: Per-rank padded tile tensors from ``gather_tensors``.
      grid_spec: Grid specification describing ``split_dims``.
      tid_coord_map: Mapping from ``tile_id`` to grid coordinate tuple.

    Returns:
      Mapping from grid coordinate tuple to unpadded tile tensor.
    """
    coord_tensor_map: dict[tuple[int, ...], torch.Tensor] = {}
    for r in range(self.world_size):
        meta_rows = meta_gather[r].tolist()
        tiles_src = tile_gather[r]
        for idx, row in enumerate(meta_rows):
            tid = int(row[0])
            if tid < 0:
                continue
            slices_list = [slice(None)] * tiles_src[idx].ndim
            for i, dim in enumerate(grid_spec.split_dims):
                slices_list[dim] = slice(0, int(row[i + 1]))
            coord_tensor_map[tid_coord_map[tid]] = tiles_src[idx][tuple(slices_list)]
    return coord_tensor_map


def _execute_patched(
    self: Any,
    z: torch.Tensor,
    operator: Any,
    broadcast_result: bool = True,
) -> torch.Tensor:
    """Executes distributed tiles with device syncs around TPU collectives.

    Args:
      self: ``DistributedVaeExecutor`` instance.
      z: Input latent tensor.
      operator: ``DistributedOperator`` with ``split``, ``exec``, ``merge``.
      broadcast_result: Whether rank 0 broadcasts the merged result to all ranks.

    Returns:
      Merged output tensor (on rank 0, or all ranks if ``broadcast_result``).
    """
    import torch

    pp_size = min(self.parallel_size, self.world_size)
    dev = z.device
    _sync_device(dev)

    with self._sync_errors("tile decode"):
        tiletask_list, grid_spec = operator.split(z)
        tid_coord_map = {task.tile_id: task.grid_coord for task in tiletask_list}
        assigned = self._balance_tasks(tiletask_list, pp_size)
        local_tasks = assigned[self.rank] if self.rank < pp_size else []
        local_results = [(t.tile_id, operator.exec(t)) for t in local_tasks]
        _sync_device(dev)

    global_padding_shape = self._compute_global_padding_shape(
        local_results, z.ndim, dev
    )

    output_dtype = (
        grid_spec.output_dtype if grid_spec.output_dtype is not None else z.dtype
    )
    with self._sync_errors("tile packing"):
        local_tile_tensor, local_meta_tensor = self._pack_local_tiles(
            local_results, global_padding_shape, grid_spec, dev, output_dtype
        )
        _sync_device(dev)

    meta_gather = self.gather_tensors(local_meta_tensor)
    tile_gather = self.gather_tensors(local_tile_tensor)
    _sync_device(dev)

    with self._sync_errors("tile merge"):
        if self.rank != 0:
            result = torch.empty(0, device=dev)
        else:
            result = _merge_rank0(
                self,
                meta_gather,
                tile_gather,
                grid_spec,
                tid_coord_map,
                operator,
                dev,
            )
        _sync_device(dev)

    if broadcast_result:
        result = self._sync_final_result(result, z.ndim, dev, output_dtype)
        _sync_device(dev)

    return result


def apply() -> bool:
    """Installs the TPU tile-VAE collective and fast-merge patches when enabled.

    Returns:
      ``True`` if ``DistributedVaeExecutor`` is patched, ``False`` if disabled.
    """
    if not env_bool(_ENV_FLAG, default=False)():
        return False

    from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import (
        DistributedAutoencoderKLWan,
    )
    from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
        DistributedVaeExecutor,
    )

    if not getattr(DistributedVaeExecutor, _PATCH_ATTR, False):
        setattr(
            DistributedVaeExecutor,
            _ORIG_SYNC_ERRORS_ATTR,
            DistributedVaeExecutor._sync_errors,
        )
        setattr(
            DistributedVaeExecutor,
            _ORIG_COMPUTE_SHAPE_ATTR,
            DistributedVaeExecutor._compute_global_padding_shape,
        )
        setattr(
            DistributedVaeExecutor,
            _ORIG_UNPACK_TILES_ATTR,
            DistributedVaeExecutor._unpack_tiles,
        )
        setattr(
            DistributedVaeExecutor,
            _ORIG_EXECUTE_ATTR,
            DistributedVaeExecutor.execute,
        )
        DistributedVaeExecutor._sync_errors = _sync_errors_all_gather
        DistributedVaeExecutor._compute_global_padding_shape = (
            _compute_global_padding_shape_all_gather
        )
        DistributedVaeExecutor._unpack_tiles = _unpack_tiles_batched
        DistributedVaeExecutor.execute = _execute_patched

        setattr(DistributedVaeExecutor, _PATCH_ATTR, True)
        logger.info(
            "Applied TPU patch: wan_opt DistributedVaeExecutor all_gather "
            "collective sync."
        )

    if _fast_merge_enabled() and not getattr(
        DistributedAutoencoderKLWan, _WAN_PATCH_ATTR, False
    ):
        setattr(
            DistributedAutoencoderKLWan,
            _ORIG_BLEND_V_ATTR,
            DistributedAutoencoderKLWan.blend_v,
        )
        setattr(
            DistributedAutoencoderKLWan,
            _ORIG_BLEND_H_ATTR,
            DistributedAutoencoderKLWan.blend_h,
        )
        setattr(
            DistributedAutoencoderKLWan,
            _ORIG_TILE_MERGE_ATTR,
            DistributedAutoencoderKLWan.tile_merge,
        )
        DistributedAutoencoderKLWan.blend_v = _blend_v_vectorized
        DistributedAutoencoderKLWan.blend_h = _blend_h_vectorized
        DistributedAutoencoderKLWan.tile_merge = _tile_merge_fast
        setattr(DistributedAutoencoderKLWan, _WAN_PATCH_ATTR, True)
        logger.info(
            "Applied TPU patch: wan_opt vectorized / single-graph Wan VAE tile merge."
        )

    if _tile_2x4_enabled() and not getattr(
        DistributedAutoencoderKLWan, _WAN_SPLIT_PATCH_ATTR, False
    ):
        setattr(
            DistributedAutoencoderKLWan,
            _ORIG_TILE_SPLIT_ATTR,
            DistributedAutoencoderKLWan.tile_split,
        )
        DistributedAutoencoderKLWan.tile_split = _tile_split_2x4
        setattr(DistributedAutoencoderKLWan, _WAN_SPLIT_PATCH_ATTR, True)
        logger.info("Applied TPU patch: wan_opt 2x4 (1-tile/rank) Wan VAE tile split.")

    return True
