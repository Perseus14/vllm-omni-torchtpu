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
"""TPU runtime optimizations for spatially-sharded Wan2.2 VAE decode.

All patches are opt-in via environment variables (off by default):

- ``VLLM_OMNI_WAN_VAE_NATIVE_SPATIAL_PAD=1``:
  Moves symmetric non-split spatial zero padding in ``WanDistCausalConv3d`` and
  ``WanDistConv2d`` into native ``nn.Conv{2,3}d.padding`` instead of ``F.pad``,
  eliminating XLA ``constant_pad_nd`` ``pad(-inf) + maximum`` fusions on the
  non-split spatial axis (0-ULP bit-exact). Requires
  ``VLLM_OMNI_WAN_VAE_FUNCTIONAL_ASSEMBLE=1`` on ``WanDistCausalConv3d``.
- ``VLLM_OMNI_WAN_VAE_PPERMUTE_HALO=1``:
  Replaces the 8-way ``dist.all_gather_into_tensor`` + ``index_select`` +
  ``torch.where`` halo exchange inside ``_functional_halo_cat`` with a single
  ``pallas.jax_op`` issuing acyclic nearest-neighbor ``jax.lax.ppermute``
  transfers (0-ULP bit-exact).
- ``VLLM_OMNI_WAN_VAE_SUBPIXEL_UPSAMPLE=1``:
  Algebraically folds ``WanUpsample(scale_factor=(2, 2), mode="nearest-exact")``
  followed by a 3x3 ``WanDistConv2d`` into four 2x2 sub-pixel convolutions on a
  single halo-exchanged input, eliminating 2x2 spatial replication and reducing
  convolution FLOPs by 2.25x.
- ``VLLM_OMNI_WAN_VAE_FUSED_RMS_SILU=1``:
  Fuses channel-first ``WanRMS_norm`` (with scalar float scale and no tensor
  bias) and ``nn.SiLU`` in ``WanResidualBlock`` and ``WanDecoder3d`` into a
  single ``pallas.jax_op`` using compile-time float32 constants (eliminating
  runtime ``X64SplitLow`` scalar casts and intermediate HBM roundtrips).
"""

import os
import struct
from functools import cache as _cache
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_WAN_VAE_PPERMUTE_HALO_PATCHED = "_tpu_wan_vae_ppermute_halo_patched"
_WAN_VAE_NATIVE_SPATIAL_PAD_PATCHED = "_tpu_wan_vae_native_spatial_pad_patched"
_WAN_VAE_SUBPIXEL_UPSAMPLE_PATCHED = "_tpu_wan_vae_subpixel_upsample_patched"
_WAN_VAE_FUSED_RMS_SILU_PATCHED = "_tpu_wan_vae_fused_rms_silu_patched"


def _split_symmetric_non_split_padding(
    left: int, right: int, top: int, bottom: int
) -> tuple[int, int, int, int, int, int]:
    """Extract symmetric H/W padding for native Conv{2,3}d padding.

    Returns ``(rem_left, rem_right, rem_top, rem_bottom, nat_h, nat_w)``.
    """
    nat_h = 0
    nat_w = 0
    if top > 0 and top == bottom:
        nat_h = top
        top = 0
        bottom = 0
    if left > 0 and left == right:
        nat_w = left
        left = 0
        right = 0
    return left, right, top, bottom, nat_h, nat_w


def _can_use_ppermute_mesh(
    x: torch.Tensor, group: Any, halo_size: int, world_size: int
) -> bool:
    if x.device.type != "tpu" or world_size <= 1 or halo_size <= 0:
        return False
    if x.ndim not in (4, 5):
        return False
    if not dist.is_initialized() or dist.get_world_size() != world_size:
        return False
    try:
        ranks = dist.get_process_group_ranks(group)
    except Exception:
        return group is dist.group.WORLD
    return ranks == list(range(world_size))


@_cache
def _build_halo_ppermute_cat_op(
    world_size: int, ndim: int, axis: int, halo_size: int
) -> Any:
    """Build a ``pallas.jax_op`` for nearest-neighbor ``lax.ppermute`` halo cat."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec
    from torch.tpu import pallas

    mesh = pallas.get_pallas_mesh(axis_names=("sp",), mesh_shape=(world_size,))
    spec = PartitionSpec("sp", *([None] * ndim))
    # Acyclic permutations: XLA zero-fills rank 0's top_halo and rank W-1's bottom_halo.
    fwd_perm = [(i, i + 1) for i in range(world_size - 1)]
    bwd_perm = [(i + 1, i) for i in range(world_size - 1)]

    def _body(x_sharded: jax.Array) -> jax.Array:
        x_local = x_sharded[0]
        extent = x_local.shape[axis]
        top_edge = jax.lax.slice_in_dim(x_local, 0, halo_size, axis=axis)
        bottom_edge = jax.lax.slice_in_dim(
            x_local, extent - halo_size, extent, axis=axis
        )
        top_halo = jax.lax.ppermute(bottom_edge, axis_name="sp", perm=fwd_perm)
        bottom_halo = jax.lax.ppermute(top_edge, axis_name="sp", perm=bwd_perm)
        return jnp.concatenate([top_halo, x_local, bottom_halo], axis=axis)[None]

    def _fn(x_sharded: jax.Array) -> jax.Array:
        return jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(spec,),
            out_specs=spec,
            check_vma=False,
        )(x_sharded)

    op = pallas.jax_op(
        f"pallas::wan_vae_halo_ppermute_w{world_size}_d{ndim}_a{axis}_h{halo_size}",
        _fn,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=(spec,),
    )

    def _fake(x_in: torch.Tensor) -> torch.Tensor:
        shape = list(x_in.shape)
        shape[axis + 1] += 2 * halo_size
        return x_in.new_empty(shape)

    op.register_fake(_fake)
    return op


def _patch_wan_vae_ppermute_halo() -> None:
    """Replace all-gather halo cat with nearest-neighbor ``lax.ppermute`` on TPU."""
    if not env_bool("VLLM_OMNI_WAN_VAE_PPERMUTE_HALO", False)():
        return

    from vllm_omni_torchtpu import patches

    orig_halo_cat = getattr(patches, "_functional_halo_cat", None)
    if orig_halo_cat is None or getattr(
        orig_halo_cat, _WAN_VAE_PPERMUTE_HALO_PATCHED, False
    ):
        return

    def _ppermute_halo_cat(
        wan_spatial_shard: Any,
        x: torch.Tensor,
        *,
        group: Any,
        halo_size: int,
        dim: int,
        rank: int,
        world_size: int,
    ) -> torch.Tensor:
        if _can_use_ppermute_mesh(x, group, halo_size, world_size):
            axis = dim if dim >= 0 else dim + x.ndim
            op = _build_halo_ppermute_cat_op(world_size, x.ndim, axis, halo_size)
            return op(x.unsqueeze(0)).squeeze(0)
        return orig_halo_cat(
            wan_spatial_shard,
            x,
            group=group,
            halo_size=halo_size,
            dim=dim,
            rank=rank,
            world_size=world_size,
        )

    setattr(_ppermute_halo_cat, _WAN_VAE_PPERMUTE_HALO_PATCHED, True)
    patches._tpu_orig_functional_halo_cat = orig_halo_cat
    patches._functional_halo_cat = _ppermute_halo_cat
    logger.info("Applied TPU patch: nearest-neighbor ppermute halo for Wan VAE.")


def _patch_wan_vae_native_spatial_pad() -> None:
    """Move symmetric non-split spatial padding into native Conv{2,3}d padding."""
    if not env_bool("VLLM_OMNI_WAN_VAE_NATIVE_SPATIAL_PAD", False)():
        return
    if not env_bool("VLLM_OMNI_WAN_VAE_FUNCTIONAL_ASSEMBLE", False)():
        logger.warning(
            "Skipping TPU patch: VLLM_OMNI_WAN_VAE_NATIVE_SPATIAL_PAD requires "
            "VLLM_OMNI_WAN_VAE_FUNCTIONAL_ASSEMBLE=1."
        )
        return

    try:
        from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard
    except ImportError:
        return

    from vllm_omni_torchtpu import patches

    conv3d_cls = getattr(wan_spatial_shard, "WanDistCausalConv3d", None)
    conv2d_cls = getattr(wan_spatial_shard, "WanDistConv2d", None)
    if conv3d_cls is None:
        return

    if not getattr(
        conv3d_cls._assemble_input, _WAN_VAE_NATIVE_SPATIAL_PAD_PATCHED, False
    ):
        orig_conv3d_assemble = conv3d_cls._assemble_input

        def _native_pad_conv3d_assemble(
            self: Any, x: torch.Tensor, cache_x: torch.Tensor | None
        ) -> tuple[torch.Tensor, int]:
            if getattr(self, "padding_mode", "zeros") != "zeros":
                return orig_conv3d_assemble(self, x, cache_x)

            pad_w0, pad_w1, pad_h0, pad_h1, pad_t0, pad_t1 = self._padding
            if cache_x is not None and pad_t0 > 0:
                if cache_x.device != x.device:
                    cache_x = cache_x.to(x.device)
                cache_frames = int(cache_x.shape[2])
                pad_t0 -= cache_frames
                assert pad_t0 >= 0, "Wan temporal cache exceeds the causal padding"
                buf = torch.cat([cache_x, x], dim=2)
            else:
                assert pad_t0 >= 0, "Wan temporal cache exceeds the causal padding"
                buf = x

            pad_w0, pad_w1, pad_h0, pad_h1, nat_h, nat_w = (
                _split_symmetric_non_split_padding(pad_w0, pad_w1, pad_h0, pad_h1)
            )
            # Only non-split axis padding is non-zero in self._padding when halo > 0,
            # except halo_size == 0 where _padding == _source_padding (symmetric H/W).
            target_pad = (0, nat_h, nat_w)
            if self.padding != target_pad:
                self.padding = target_pad

            if pad_w0 or pad_w1 or pad_h0 or pad_h1 or pad_t0 or pad_t1:
                buf = F.pad(buf, (pad_w0, pad_w1, pad_h0, pad_h1, pad_t0, pad_t1))

            rank, world_size = wan_spatial_shard._rank_world(self.group)
            halo = self.halo_size if world_size > 1 else 0
            dim = self.split_tensor_dim
            local_extent = int(buf.shape[dim])
            if halo > 0:
                buf = patches._functional_halo_cat(
                    wan_spatial_shard,
                    buf,
                    group=self.group,
                    halo_size=halo,
                    dim=dim,
                    rank=rank,
                    world_size=world_size,
                )
            return buf, local_extent

        setattr(_native_pad_conv3d_assemble, _WAN_VAE_NATIVE_SPATIAL_PAD_PATCHED, True)
        conv3d_cls._tpu_orig_native_pad_assemble = orig_conv3d_assemble
        conv3d_cls._assemble_input = _native_pad_conv3d_assemble

    if conv2d_cls is not None and not getattr(
        conv2d_cls.forward, _WAN_VAE_NATIVE_SPATIAL_PAD_PATCHED, False
    ):
        orig_conv2d_forward = conv2d_cls.forward

        def _native_pad_conv2d_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
            if getattr(self, "padding_mode", "zeros") != "zeros":
                return orig_conv2d_forward(self, x)

            left, right, top, bottom = self._non_split_padding
            left, right, top, bottom, nat_h, nat_w = _split_symmetric_non_split_padding(
                left, right, top, bottom
            )
            target_pad = (nat_h, nat_w)
            if self.padding != target_pad:
                self.padding = target_pad

            rem_pad = (left, right, top, bottom)
            buf = F.pad(x, rem_pad) if any(rem_pad) else x

            rank, world_size = wan_spatial_shard._rank_world(self.group)
            halo = self.halo_size if world_size > 1 else 0
            dim = self.split_tensor_dim
            local_extent = int(buf.shape[dim])
            if halo > 0:
                buf = patches._functional_halo_cat(
                    wan_spatial_shard,
                    buf,
                    group=self.group,
                    halo_size=halo,
                    dim=dim,
                    rank=rank,
                    world_size=world_size,
                )
            shift, start, upper_bound = self._get_trim_params(local_extent)
            if shift:
                buf = wan_spatial_shard._narrow_along_dim(
                    buf,
                    self.split_tensor_dim,
                    shift,
                    buf.shape[self.split_tensor_dim] - shift,
                )
            out = nn.Conv2d.forward(self, buf)
            out = wan_spatial_shard._trim_local_conv_output(
                out, self.halo_size, start, upper_bound, split_dim=self.split_dim
            )
            return wan_spatial_shard._zero_invalid_extent(out, split_dim=self.split_dim)

        setattr(_native_pad_conv2d_forward, _WAN_VAE_NATIVE_SPATIAL_PAD_PATCHED, True)
        conv2d_cls._tpu_orig_native_pad_forward = orig_conv2d_forward
        conv2d_cls.forward = _native_pad_conv2d_forward

    logger.info("Applied TPU patch: native spatial padding for Wan VAE DistConv.")


def _fold_upsample2x_conv3x3_subkernels(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fold 2x2 nearest-exact upsampling + 3x3 conv into four 2x2 sub-pixel kernels."""
    wf = weight.float()
    w00 = torch.stack(
        [
            torch.stack([wf[:, :, 0, 0], wf[:, :, 0, 1] + wf[:, :, 0, 2]], dim=-1),
            torch.stack(
                [
                    wf[:, :, 1, 0] + wf[:, :, 2, 0],
                    wf[:, :, 1, 1] + wf[:, :, 1, 2] + wf[:, :, 2, 1] + wf[:, :, 2, 2],
                ],
                dim=-1,
            ),
        ],
        dim=-2,
    )
    w01 = torch.stack(
        [
            torch.stack([wf[:, :, 0, 0] + wf[:, :, 0, 1], wf[:, :, 0, 2]], dim=-1),
            torch.stack(
                [
                    wf[:, :, 1, 0] + wf[:, :, 1, 1] + wf[:, :, 2, 0] + wf[:, :, 2, 1],
                    wf[:, :, 1, 2] + wf[:, :, 2, 2],
                ],
                dim=-1,
            ),
        ],
        dim=-2,
    )
    w10 = torch.stack(
        [
            torch.stack(
                [
                    wf[:, :, 0, 0] + wf[:, :, 1, 0],
                    wf[:, :, 0, 1] + wf[:, :, 0, 2] + wf[:, :, 1, 1] + wf[:, :, 1, 2],
                ],
                dim=-1,
            ),
            torch.stack([wf[:, :, 2, 0], wf[:, :, 2, 1] + wf[:, :, 2, 2]], dim=-1),
        ],
        dim=-2,
    )
    w11 = torch.stack(
        [
            torch.stack(
                [
                    wf[:, :, 0, 0] + wf[:, :, 0, 1] + wf[:, :, 1, 0] + wf[:, :, 1, 1],
                    wf[:, :, 0, 2] + wf[:, :, 1, 2],
                ],
                dim=-1,
            ),
            torch.stack([wf[:, :, 2, 0] + wf[:, :, 2, 1], wf[:, :, 2, 2]], dim=-1),
        ],
        dim=-2,
    )
    return (
        w00.to(weight.dtype).contiguous(),
        w01.to(weight.dtype).contiguous(),
        w10.to(weight.dtype).contiguous(),
        w11.to(weight.dtype).contiguous(),
    )


def _subpixel_pack_mode() -> str:
    raw = os.environ.get("VLLM_OMNI_WAN_VAE_SUBPIXEL_PACK", "0").strip().lower()
    if raw in ("2", "conv3x3", "packed"):
        return "conv3x3"
    if raw in ("1", "shuffle", "pixel_shuffle"):
        return "shuffle"
    return "off"


def _build_packed_conv3x3_subpixel_weights(
    w00: torch.Tensor,
    w01: torch.Tensor,
    w10: torch.Tensor,
    w11: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pack four 2x2 sub-pixel kernels into one ``(4*C_out, C_in, 3, 3)`` conv."""
    c_out, c_in, _, _ = w00.shape
    w_packed = w00.new_zeros((c_out, 4, c_in, 3, 3))
    w_packed[:, 0, :, 0:2, 0:2] = w00
    w_packed[:, 1, :, 0:2, 1:3] = w01
    w_packed[:, 2, :, 1:3, 0:2] = w10
    w_packed[:, 3, :, 1:3, 1:3] = w11
    w_packed = w_packed.reshape(c_out * 4, c_in, 3, 3).contiguous()
    if bias is None:
        return w_packed, None
    b_packed = bias[:, None].expand(c_out, 4).reshape(c_out * 4).contiguous()
    return w_packed, b_packed


class _SubPixelDistUpsampleConv2d(nn.Module):
    """Algebraically fused 2x2 nearest(-exact) upsample + 3x3 WanDistConv2d."""

    def __init__(self, conv2d: Any) -> None:
        super().__init__()
        self.group = conv2d.group
        self.split_dim = conv2d.split_dim
        self.split_tensor_dim = conv2d.split_tensor_dim
        self.c_out = conv2d.out_channels
        self.c_in = conv2d.in_channels
        self.pack_mode = _subpixel_pack_mode()
        w00, w01, w10, w11 = _fold_upsample2x_conv3x3_subkernels(conv2d.weight.detach())
        bias = conv2d.bias.detach().contiguous() if conv2d.bias is not None else None
        if self.pack_mode == "conv3x3":
            w_packed, b_packed = _build_packed_conv3x3_subpixel_weights(
                w00, w01, w10, w11, bias
            )
            self.register_buffer("w_packed", w_packed)
            if b_packed is not None:
                self.register_buffer("bias_packed", b_packed)
            else:
                self.bias_packed = None
        else:
            self.register_buffer("w00", w00)
            self.register_buffer("w01", w01)
            self.register_buffer("w10", w10)
            self.register_buffer("w11", w11)
            if bias is not None:
                self.register_buffer("bias_orig", bias)
            else:
                self.bias_orig = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard

        from vllm_omni_torchtpu import patches

        n, _, h, w = x.shape
        rank, world_size = wan_spatial_shard._rank_world(self.group)
        if world_size > 1:
            x_halo = patches._functional_halo_cat(
                wan_spatial_shard,
                x,
                group=self.group,
                halo_size=1,
                dim=self.split_tensor_dim,
                rank=rank,
                world_size=world_size,
            )
        elif self.split_dim == "width":
            x_halo = F.pad(x, (1, 1, 0, 0))
        else:
            x_halo = F.pad(x, (0, 0, 1, 1))

        xp = F.pad(x_halo, (0, 0, 1, 1) if self.split_dim == "width" else (1, 1, 0, 0))
        if self.pack_mode == "conv3x3":
            packed = F.conv2d(xp, self.w_packed, self.bias_packed)
            out = F.pixel_shuffle(packed, 2)
            return wan_spatial_shard._zero_invalid_extent(out, split_dim=self.split_dim)

        y00 = F.conv2d(xp[:, :, :-1, :-1], self.w00, self.bias_orig)
        y01 = F.conv2d(xp[:, :, :-1, 1:], self.w01, self.bias_orig)
        y10 = F.conv2d(xp[:, :, 1:, :-1], self.w10, self.bias_orig)
        y11 = F.conv2d(xp[:, :, 1:, 1:], self.w11, self.bias_orig)

        if self.pack_mode == "shuffle":
            stacked = torch.stack([y00, y01, y10, y11], dim=2).reshape(
                n, self.c_out * 4, h, w
            )
            out = F.pixel_shuffle(stacked, 2)
            return wan_spatial_shard._zero_invalid_extent(out, split_dim=self.split_dim)

        top = torch.stack([y00, y01], dim=-1).reshape(n, self.c_out, h, w * 2)
        bot = torch.stack([y10, y11], dim=-1).reshape(n, self.c_out, h, w * 2)
        out = torch.stack([top, bot], dim=3).reshape(n, self.c_out, h * 2, w * 2)
        return wan_spatial_shard._zero_invalid_extent(out, split_dim=self.split_dim)


def _is_eligible_subpixel_upsample(
    seq: Any, upsample_cls: Any, dist_conv2d_cls: Any
) -> bool:
    if not isinstance(seq, nn.Sequential) or len(seq) != 2:
        return False
    up, conv = seq[0], seq[1]
    if not isinstance(up, upsample_cls) or not isinstance(conv, dist_conv2d_cls):
        return False
    if up.size is not None or up.mode not in ("nearest", "nearest-exact"):
        return False
    from vllm_omni_torchtpu.patches import _parse_int_scale_2d

    if _parse_int_scale_2d(up.scale_factor) != (2, 2):
        return False
    if (
        conv.kernel_size != (3, 3)
        or conv.stride != (1, 1)
        or conv.dilation != (1, 1)
        or conv.groups != 1
        or conv.padding_mode != "zeros"
        or conv.halo_size != 1
        or (conv.split_pad_left, conv.split_pad_right) != (1, 1)
    ):
        return False
    expected_non_split = (0, 0, 1, 1) if conv.split_dim == "width" else (1, 1, 0, 0)
    return tuple(conv._non_split_padding) == expected_non_split


def _patch_wan_vae_subpixel_upsample() -> None:
    """Fold 2x2 WanUpsample + 3x3 WanDistConv2d into sub-pixel 2x2 convolutions."""
    if not env_bool("VLLM_OMNI_WAN_VAE_SUBPIXEL_UPSAMPLE", False)():
        return
    if env_bool("VLLM_OMNI_WAN_VAE_JAX_WHOLE", False)():
        logger.info(
            "Skipping TPU patch: sub-pixel upsampling skipped when "
            "VLLM_OMNI_WAN_VAE_JAX_WHOLE=1 (preserves raw 3x3 resample weights)."
        )
        return

    try:
        from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard
    except ImportError:
        return

    from diffusers.models.autoencoders.autoencoder_kl_wan import (
        WanResample,
        WanUpsample,
    )

    orig_patch_decoder = getattr(wan_spatial_shard, "_patch_decoder_modules", None)
    dist_conv2d_cls = getattr(wan_spatial_shard, "WanDistConv2d", None)
    if orig_patch_decoder is None or dist_conv2d_cls is None:
        return
    if getattr(orig_patch_decoder, _WAN_VAE_SUBPIXEL_UPSAMPLE_PATCHED, False):
        return

    def _subpixel_patch_decoder_modules(
        module: nn.Module,
        group: dist.ProcessGroup,
        split_dim: str,
        inside_attention: bool = False,
    ) -> None:
        orig_patch_decoder(module, group, split_dim, inside_attention=inside_attention)
        if inside_attention:
            return
        for child in module.modules():
            if isinstance(child, WanResample) and child.mode in (
                "upsample2d",
                "upsample3d",
            ):
                seq = getattr(child, "resample", None)
                if _is_eligible_subpixel_upsample(seq, WanUpsample, dist_conv2d_cls):
                    child.resample = _SubPixelDistUpsampleConv2d(seq[1])

    setattr(_subpixel_patch_decoder_modules, _WAN_VAE_SUBPIXEL_UPSAMPLE_PATCHED, True)
    wan_spatial_shard._tpu_orig_patch_decoder_modules = orig_patch_decoder
    wan_spatial_shard._patch_decoder_modules = _subpixel_patch_decoder_modules
    logger.info("Applied TPU patch: algebraic 4x2x2 sub-pixel upsampling for Wan VAE.")


@_cache
def _build_rms_silu_jax_op(scale_bits: int, dtype_key: str) -> Any:
    """Build fused channel-first WanRMS_norm + SiLU ``pallas.jax_op``."""
    import jax
    import jax.numpy as jnp
    from torch.tpu import pallas

    scale_val = struct.unpack("<f", struct.pack("<I", scale_bits))[0]
    out_jnp_dtype = jnp.bfloat16 if dtype_key == "bfloat16" else jnp.float32

    def _rms_silu_jax(x: jax.Array, gamma: jax.Array) -> jax.Array:
        xf = x.astype(jnp.float32)
        sum_sq = jnp.sum(xf * xf, axis=1, keepdims=True)
        denom = jnp.maximum(jnp.sqrt(sum_sq), jnp.float32(1e-12))
        normed = (xf / denom).astype(out_jnp_dtype)
        y = (
            normed
            * jnp.asarray(scale_val, dtype=out_jnp_dtype)
            * gamma.astype(out_jnp_dtype)
        ).astype(jnp.float32)
        return (y * jax.nn.sigmoid(y)).astype(out_jnp_dtype)

    op = pallas.jax_op(
        f"pallas::wan_vae_rms_silu_{dtype_key}_{scale_bits:08x}", _rms_silu_jax
    )
    op.register_fake(lambda x, gamma: x.new_empty(x.shape))
    return op


def _can_use_fused_rms_silu(
    norm_mod: Any, act_mod: Any, x: torch.Tensor, rms_cls: type
) -> bool:
    return (
        x.device.type == "tpu"
        and x.dtype in (torch.bfloat16, torch.float32)
        and x.ndim >= 2
        and isinstance(norm_mod, rms_cls)
        and bool(getattr(norm_mod, "channel_first", False))
        and not isinstance(getattr(norm_mod, "bias", None), torch.Tensor)
        and isinstance(getattr(norm_mod, "gamma", None), torch.Tensor)
        and isinstance(act_mod, nn.SiLU)
    )


def _run_norm_silu(
    norm_mod: Any, act_mod: Any, x: torch.Tensor, rms_cls: type
) -> torch.Tensor:
    if _can_use_fused_rms_silu(norm_mod, act_mod, x, rms_cls):
        scale_bits = struct.unpack("<I", struct.pack("<f", float(norm_mod.scale)))[0]
        dtype_key = "bfloat16" if x.dtype == torch.bfloat16 else "float32"
        return _build_rms_silu_jax_op(scale_bits, dtype_key)(x, norm_mod.gamma)
    return act_mod(norm_mod(x))


def _apply_causal_conv_step(
    conv: Any,
    x: torch.Tensor,
    feat_cache: list[Any] | None,
    feat_idx: list[int],
    cache_t: int,
) -> torch.Tensor:
    if feat_cache is None:
        return conv(x)
    idx = feat_idx[0]
    cache_x = x[:, :, -cache_t:, :, :].clone()
    if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
        cache_x = torch.cat(
            [
                feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                cache_x,
            ],
            dim=2,
        )
    out = conv(x, feat_cache[idx])
    feat_cache[idx] = cache_x
    feat_idx[0] += 1
    return out


def _patch_wan_vae_fused_rms_silu() -> None:
    """Fuse WanRMS_norm + SiLU in WanResidualBlock and WanDecoder3d on TPU."""
    if not env_bool("VLLM_OMNI_WAN_VAE_FUSED_RMS_SILU", False)():
        return

    from diffusers.models.autoencoders import autoencoder_kl_wan as akw

    res_cls = getattr(akw, "WanResidualBlock", None)
    dec_cls = getattr(akw, "WanDecoder3d", None)
    rms_cls = getattr(akw, "WanRMS_norm", None)
    cache_t = getattr(akw, "CACHE_T", 2)
    if res_cls is None or dec_cls is None or rms_cls is None:
        return

    if not getattr(res_cls.forward, _WAN_VAE_FUSED_RMS_SILU_PATCHED, False):
        orig_res_forward = res_cls.forward

        def _fused_resblock_forward(
            self: Any,
            x: torch.Tensor,
            feat_cache: list[Any] | None = None,
            feat_idx: list[int] | None = None,
        ) -> torch.Tensor:
            if feat_idx is None:
                feat_idx = [0]
            h = self.conv_shortcut(x)
            x = _run_norm_silu(self.norm1, self.nonlinearity, x, rms_cls)
            x = _apply_causal_conv_step(self.conv1, x, feat_cache, feat_idx, cache_t)
            x = _run_norm_silu(self.norm2, self.nonlinearity, x, rms_cls)
            x = self.dropout(x)
            x = _apply_causal_conv_step(self.conv2, x, feat_cache, feat_idx, cache_t)
            return x + h

        setattr(_fused_resblock_forward, _WAN_VAE_FUSED_RMS_SILU_PATCHED, True)
        res_cls._tpu_orig_fused_rms_silu_forward = orig_res_forward
        res_cls.forward = _fused_resblock_forward

    if not getattr(dec_cls.forward, _WAN_VAE_FUSED_RMS_SILU_PATCHED, False):
        orig_dec_forward = dec_cls.forward

        def _fused_decoder_forward(
            self: Any,
            x: torch.Tensor,
            feat_cache: list[Any] | None = None,
            feat_idx: list[int] | None = None,
            first_chunk: bool = False,
        ) -> torch.Tensor:
            if feat_idx is None:
                feat_idx = [0]
            x = _apply_causal_conv_step(self.conv_in, x, feat_cache, feat_idx, cache_t)
            x = self.mid_block(x, feat_cache=feat_cache, feat_idx=feat_idx)
            for up_block in self.up_blocks:
                x = up_block(
                    x,
                    feat_cache=feat_cache,
                    feat_idx=feat_idx,
                    first_chunk=first_chunk,
                )
            x = _run_norm_silu(self.norm_out, self.nonlinearity, x, rms_cls)
            return _apply_causal_conv_step(
                self.conv_out, x, feat_cache, feat_idx, cache_t
            )

        setattr(_fused_decoder_forward, _WAN_VAE_FUSED_RMS_SILU_PATCHED, True)
        dec_cls._tpu_orig_fused_rms_silu_forward = orig_dec_forward
        dec_cls.forward = _fused_decoder_forward

    logger.info("Applied TPU patch: fused WanRMS_norm + SiLU for Wan VAE.")


def patch_wan_vae_v2() -> None:
    """Apply all opt-in Wan2.2 VAE v2 optimizations (each default OFF)."""
    _patch_wan_vae_ppermute_halo()
    _patch_wan_vae_native_spatial_pad()
    _patch_wan_vae_subpixel_upsample()
    _patch_wan_vae_fused_rms_silu()
    from vllm_omni_torchtpu.patches.wan_vae_megakernel import (
        patch_wan_vae_jax_whole,
    )

    patch_wan_vae_jax_whole()
