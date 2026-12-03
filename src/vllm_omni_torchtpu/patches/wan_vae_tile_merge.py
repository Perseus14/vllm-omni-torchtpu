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
"""TPU runtime patch for vectorized / single-graph Wan VAE tile merge & 2x4 split.

Upstream ``AutoencoderKLWan.blend_v`` / ``blend_h`` run 64-iteration Python
loops of per-row / per-column slice writes, dispatching thousands of small
eager XLA ops during rank-0 ``tile_merge``.

Opt-in environment flags (both default OFF):
- ``VLLM_OMNI_WAN_VAE_FAST_MERGE=1``: patches ``DistributedAutoencoderKLWan``
  with vectorized ``blend_v`` / ``blend_h`` and a single-graph JAX
  ``tile_merge`` (``vllm_omni_torchtpu::vae_tile_merge_list``) on TPU, with a
  vectorized PyTorch fallback on CPU.
- ``VLLM_OMNI_WAN_VAE_TILE_2X4=1``: switches 1280x720 decoding on ``pp_size >= 8``
  to a 1-tile-per-rank 2x4 tile grid.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from functools import cache as run_once
from typing import TYPE_CHECKING, Any

from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    import torch

logger = init_logger(__name__)

_FAST_MERGE_ENV_FLAG = "VLLM_OMNI_WAN_VAE_FAST_MERGE"
_TILE_2X4_ENV_FLAG = "VLLM_OMNI_WAN_VAE_TILE_2X4"

_WAN_PATCH_ATTR = "_tpu_wan_vae_merge_patched"
_WAN_SPLIT_PATCH_ATTR = "_tpu_wan_vae_split_patched"
_ORIG_BLEND_V_ATTR = "_tpu_wan_orig_blend_v"
_ORIG_BLEND_H_ATTR = "_tpu_wan_orig_blend_h"
_ORIG_TILE_MERGE_ATTR = "_tpu_wan_orig_tile_merge"
_ORIG_TILE_SPLIT_ATTR = "_tpu_wan_orig_tile_split"

# 1-tile-per-rank geometry for 1280x720 (90x160 latents) on pp_size=8.
_TILE_2X4_MIN_H = 432
_TILE_2X4_STRIDE_H = 368
_TILE_2X4_MIN_W = 384
_TILE_2X4_STRIDE_W = 320


def _fast_merge_enabled() -> bool:
    return env_bool(_FAST_MERGE_ENV_FLAG, default=False)()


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
    op = pallas.jax_op(
        "vllm_omni_torchtpu::vae_tile_merge_list", _merge_tiles_from_list_jax
    )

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
        tiles = [
            coord_tensor_map[(i, j)].contiguous()
            for i in range(grid_h)
            for j in range(grid_w)
        ]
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


def apply_wan_vae_tile_merge_patches() -> bool:
    """Install fast Wan VAE tile merge and optional 2x4 tile split when enabled.

    Returns:
        True if at least one patch was installed, False if both flags are OFF,
        already applied, or skipped due to upstream API drift.
    """
    fast_merge = _fast_merge_enabled()
    tile_2x4 = _tile_2x4_enabled()
    if not fast_merge and not tile_2x4:
        return False

    from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import (
        DistributedAutoencoderKLWan,
    )

    changed = False
    if fast_merge and not getattr(DistributedAutoencoderKLWan, _WAN_PATCH_ATTR, False):
        orig_blend_v = getattr(DistributedAutoencoderKLWan, "blend_v", None)
        orig_blend_h = getattr(DistributedAutoencoderKLWan, "blend_h", None)
        orig_tile_merge = getattr(DistributedAutoencoderKLWan, "tile_merge", None)
        if not (
            callable(orig_blend_v)
            and callable(orig_blend_h)
            and callable(orig_tile_merge)
        ):
            logger.warning(
                "Skipping TPU patch apply_wan_vae_tile_merge_patches (fast merge): "
                "DistributedAutoencoderKLWan merge methods drifted."
            )
        else:
            setattr(DistributedAutoencoderKLWan, _ORIG_BLEND_V_ATTR, orig_blend_v)
            setattr(DistributedAutoencoderKLWan, _ORIG_BLEND_H_ATTR, orig_blend_h)
            setattr(DistributedAutoencoderKLWan, _ORIG_TILE_MERGE_ATTR, orig_tile_merge)
            DistributedAutoencoderKLWan.blend_v = _blend_v_vectorized
            DistributedAutoencoderKLWan.blend_h = _blend_h_vectorized
            DistributedAutoencoderKLWan.tile_merge = _tile_merge_fast
            setattr(DistributedAutoencoderKLWan, _WAN_PATCH_ATTR, True)
            logger.info(
                "Applied TPU patch: vectorized / single-graph Wan VAE tile merge."
            )
            changed = True

    if tile_2x4 and not getattr(
        DistributedAutoencoderKLWan, _WAN_SPLIT_PATCH_ATTR, False
    ):
        orig_tile_split = getattr(DistributedAutoencoderKLWan, "tile_split", None)
        if not callable(orig_tile_split):
            logger.warning(
                "Skipping TPU patch apply_wan_vae_tile_merge_patches (2x4 split): "
                "DistributedAutoencoderKLWan.tile_split drifted."
            )
        else:
            setattr(DistributedAutoencoderKLWan, _ORIG_TILE_SPLIT_ATTR, orig_tile_split)
            DistributedAutoencoderKLWan.tile_split = _tile_split_2x4
            setattr(DistributedAutoencoderKLWan, _WAN_SPLIT_PATCH_ATTR, True)
            logger.info("Applied TPU patch: 2x4 (1-tile/rank) Wan VAE tile split.")
            changed = True

    return changed
