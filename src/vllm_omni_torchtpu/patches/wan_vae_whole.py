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
"""Opt-in runtime hooks for whole-VAE Pallas Mosaic 8-TC Wan2.2 720p decode.

Ported from upstream ``vllm-omni-torchtpu`` PR #54 (credit: Jitendra Jalwaniya).

Default OFF. Enable via:
  - ``VLLM_OMNI_WAN_VAE_JAX_WHOLE=1``: intercept 8-rank Wan2.2 720p decode in
    ``DistributedAutoencoderKLWan.tiled_decode`` (taking precedence over
    ``vae_parallel_mode="tile"`` and ``"spatial_shard_*"``) as well as
    ``wan_spatial_shard.spatial_shard_decode``, executing a single 8-rank
    ``torch.tpu.pallas.jax_op`` over a 1D ``("sp",)`` mesh with explicit
    2D ``(2, 4)`` spatial sharding (``360x320`` pixels/TC at 720p).
  - ``VLLM_OMNI_WAN_VAE_JAX_WHOLE_OPT``: ``"O1"`` (default, ~20-25 s cold
    compile vs ~86 s baseline) or ``"O2"`` (max warm decode speed).
  - ``VLLM_OMNI_WAN_VAE_JAX_WHOLE_VMEM_KIB``: scoped VMEM limit in KiB applied
    exclusively to the VAE ``jax_op`` (default ``60416``; DiT and scheduler
    scopes remain completely isolated).

Any unsupported configuration (``on_chunk`` callback, ``patch_size != None``,
``pixel_policy != None``, non-BF16, non-8 world size, unsupported shape or
decoder topology, a chip whose VMEM is smaller than the kernel budget, or a
``torch_tpu`` wheel without ``torch.tpu.pallas.get_pallas_mesh`` or
``torch.tpu.compiler.custom_compiler_options``) falls back to the original
decode path and logs the reason once per VAE.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
from vllm_torchtpu.envs import env_bool, env_int, env_with_choices
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

from vllm_omni_torchtpu.kernels.megakernels.wan_vae_whole import (
    _MESH_H,
    _MESH_W,
    _WORLD_SIZE,
    _build_whole_vae_jax_op,
    _get_or_pack_weights,
)

logger = init_logger(__name__)

WAN_VAE_JAX_WHOLE_ENV = "VLLM_OMNI_WAN_VAE_JAX_WHOLE"
WAN_VAE_JAX_WHOLE_OPT_ENV = "VLLM_OMNI_WAN_VAE_JAX_WHOLE_OPT"
WAN_VAE_JAX_WHOLE_VMEM_KIB_ENV = "VLLM_OMNI_WAN_VAE_JAX_WHOLE_VMEM_KIB"

_PATCHED_ATTR = "_tpu_wan_vae_jax_whole_patched"
_ORIG_TILED_DECODE_ATTR = "_tpu_wan_vae_jax_whole_orig_tiled_decode"
_ORIG_SPATIAL_DECODE_ATTR = "_tpu_orig_spatial_shard_decode"
_FALLBACK_LOGGED_ATTR = "_tpu_wan_vae_jax_whole_fallback_logged"
_VALID_OPT_LEVELS = ["O0", "O1", "O2", "O3"]


def _read_opt_level() -> str:
    val = (
        env_with_choices(
            WAN_VAE_JAX_WHOLE_OPT_ENV,
            "O1",
            _VALID_OPT_LEVELS,
            case_sensitive=False,
        )()
        or "O1"
    )
    return val.upper()


def _read_vmem_kib() -> int:
    val = env_int(WAN_VAE_JAX_WHOLE_VMEM_KIB_ENV, 60416)()
    if val < 32768:
        raise ValueError(
            f"{WAN_VAE_JAX_WHOLE_VMEM_KIB_ENV} must be >= 32768, got {val}"
        )
    return val


def _fast_path_decline_reason(
    vae: Any,
    z: torch.Tensor,
    group: Any,
    on_chunk: Any,
) -> tuple[str | None, int]:
    """Return ``(reason, rank)``; ``reason`` is ``None`` when eligible."""
    if on_chunk is not None:
        return "an on_chunk callback was requested", -1
    if z.device.type != "tpu" or z.dtype != torch.bfloat16 or z.ndim != 5:
        return "latents are not a 5D BF16 tensor on a TPU device", -1
    bsz, ch, t_lat, h_lat, w_lat = z.shape
    if bsz != 1 or ch != 16 or h_lat != 90 or w_lat != 160:
        return "latent shape is not (1, 16, T, 90, 160) (single 720p video)", -1
    t_rem = t_lat - 1
    # Require >= 2 blocks/kernel for exact double-buffered drain.
    if t_rem < 4 or (t_rem * 2) % 4 != 0 or (t_rem * 4) % 8 != 0:
        return "latent frame count is not 2k+1 with k >= 2", -1
    cfg = getattr(vae, "config", None)
    if getattr(cfg, "patch_size", None) is not None:
        return "VAE config.patch_size is set", -1
    if not dist.is_initialized() or dist.get_world_size() != _WORLD_SIZE:
        return f"torch.distributed world size is not {_WORLD_SIZE}", -1
    try:
        ranks = dist.get_process_group_ranks(group)
    except Exception:
        if group is not dist.group.WORLD:
            return f"process group is not ranks 0..{_WORLD_SIZE - 1}", -1
        ranks = list(range(_WORLD_SIZE))
    if ranks != list(range(_WORLD_SIZE)):
        return f"process group is not ranks 0..{_WORLD_SIZE - 1}", -1
    try:
        from vllm_omni.diffusion.models.lingbot_world.pixel_output import (
            current_pixel_output_policy,
        )

        if current_pixel_output_policy() is not None:
            return "a pixel output policy is active", -1
    except ImportError:
        return None, dist.get_rank(group)
    return None, dist.get_rank(group)


def _can_use_whole_vae_fast_path(
    vae: Any,
    z: torch.Tensor,
    group: Any,
    on_chunk: Any,
) -> tuple[bool, int]:
    """Return ``(eligible, rank)`` with strict exactness guards."""
    reason, rank = _fast_path_decline_reason(vae, z, group, on_chunk)
    if reason is not None:
        _log_fallback_once(vae, reason)
        return False, -1
    return True, rank


def _runtime_unsupported_reason(vmem_limit_bytes: int) -> str | None:
    """Return why this host cannot run the kernel, or ``None`` if it can.

    Mirrors the checks in ``_build_whole_vae_jax_op`` so that an unsupported
    chip or ``torch_tpu`` wheel declines to the original decode instead of
    failing inside it.
    """
    try:
        from torch.tpu import pallas
    except ImportError:
        return "torch.tpu.pallas is not importable"
    if not hasattr(pallas, "get_pallas_mesh"):
        return "torch.tpu.pallas.get_pallas_mesh is not available"
    try:
        from torch.tpu import compiler as tpu_compiler
    except ImportError:
        return "torch.tpu.compiler is not importable"
    if not hasattr(tpu_compiler, "custom_compiler_options"):
        return "torch.tpu.compiler.custom_compiler_options is not available"

    from vllm_omni_torchtpu.kernels.diffusion_attention import block_sizes

    spec = block_sizes.detect_spec()
    if vmem_limit_bytes > spec.vmem_bytes:
        return (
            f"kernel VMEM budget {vmem_limit_bytes // (1024 * 1024)} MiB exceeds "
            f"detected {spec.name} VMEM {spec.vmem_bytes // (1024 * 1024)} MiB"
        )
    return None


def _log_fallback_once(vae: Any, reason: str) -> None:
    """Warn once per VAE and reason that the fast path was declined."""
    logged = getattr(vae, _FALLBACK_LOGGED_ATTR, None)
    if not isinstance(logged, set):
        logged = set()
        try:
            setattr(vae, _FALLBACK_LOGGED_ATTR, logged)
        except Exception:
            return
    if reason in logged:
        return
    logged.add(reason)
    logger.warning("Wan VAE whole-Pallas fast path falling back to default: %s", reason)


def _assemble_video(shards: list[torch.Tensor]) -> torch.Tensor:
    """Assemble 8 ``(t_out, 360, 320, 3)`` tiles into ``(1, 3, t_out, 720, 1280)``."""
    t_out = shards[0].shape[0]
    return (
        torch.stack(shards)
        .reshape(_MESH_H, _MESH_W, t_out, 360, 320, 3)
        .permute(5, 2, 0, 3, 1, 4)
        .reshape(1, 3, t_out, _MESH_H * 360, _MESH_W * 320)
        .contiguous()
    )


def _gather_video_to_rank0(out_loc: torch.Tensor, rank: int) -> torch.Tensor | None:
    """Gather per-rank ``(1, t_out, 360, 320, 3)`` tiles onto rank 0 only.

    Uses the host (gloo) world group: a device ``dist.gather`` deadlocks under
    torch_tpu DEFER_AND_FUSE. The assembled video stays on CPU on rank 0 (the
    caller post-processes it on host anyway); other ranks return ``None``.
    """
    from vllm_omni.diffusion.distributed.parallel_state import get_world_group

    shard = out_loc.squeeze(0).cpu()
    gather_list = (
        [torch.empty_like(shard) for _ in range(_WORLD_SIZE)] if rank == 0 else None
    )
    dist.gather(
        shard, gather_list=gather_list, dst=0, group=get_world_group().cpu_group
    )
    return _assemble_video(gather_list) if gather_list is not None else None


def _try_whole_vae_decode(
    vae: Any,
    z: torch.Tensor,
    *,
    group: dist.ProcessGroup,
    return_dict: bool,
    on_chunk: Any,
    vmem_limit_bytes: int,
    compiler_opts: dict[str, str],
) -> tuple[bool, Any]:
    """Run whole-VAE Pallas decode if ``vae`` and ``z`` are eligible."""
    eligible, rank = _can_use_whole_vae_fast_path(vae, z, group, on_chunk)
    if not eligible:
        return False, None

    unsupported = _runtime_unsupported_reason(vmem_limit_bytes)
    if unsupported is not None:
        _log_fallback_once(vae, unsupported)
        return False, None

    weights = _get_or_pack_weights(vae)
    if weights is None:
        _log_fallback_once(
            vae, "decoder weight topology did not match canonical Wan2.2"
        )
        return False, None

    if hasattr(vae, "clear_cache"):
        vae.clear_cache()

    rh, rw = rank // _MESH_W, rank % _MESH_W
    hl, wl = z.shape[3] // _MESH_H, z.shape[4] // _MESH_W
    z_loc = (
        z[:, :, :, rh * hl : (rh + 1) * hl, rw * wl : (rw + 1) * wl]
        .permute(0, 2, 3, 4, 1)
        .contiguous()
        .unsqueeze(0)
    )
    op = _build_whole_vae_jax_op(int(z.shape[2]), vmem_limit_bytes)
    rank_cache: dict[tuple[int, str], torch.Tensor] | None = getattr(
        vae, "_tpu_wan_vae_jax_whole_rank_cache", None
    )
    if rank_cache is None:
        rank_cache = {}
        vae._tpu_wan_vae_jax_whole_rank_cache = rank_cache
    rank_key = (rank, str(z.device))
    rank_sh = rank_cache.get(rank_key)
    from torch.tpu.compiler import custom_compiler_options

    if rank_sh is None:
        rank_sh = torch.tensor([rank], dtype=torch.int32, device=z.device)
        synchronize_tensors([rank_sh], wait=False)
        rank_cache[rank_key] = rank_sh

    synchronize_tensors([z_loc], wait=False)
    with custom_compiler_options(compiler_opts):
        out_loc = op(z_loc, rank_sh, *weights)
        synchronize_tensors([out_loc], wait=False)

    out = _gather_video_to_rank0(out_loc, rank)
    if out is None:
        out = z.new_zeros(0)

    if not return_dict:
        return True, (out,)
    from diffusers.models.autoencoders.vae import DecoderOutput

    return True, DecoderOutput(sample=out)


def apply_wan_vae_whole_patches() -> bool:
    """Install opt-in whole-VAE Pallas hooks when enabled by env.

    Hooks both ``DistributedAutoencoderKLWan.tiled_decode`` (taking precedence
    over ``vae_parallel_mode="tile"`` / ``"spatial_shard_*"``) and
    ``wan_spatial_shard.spatial_shard_decode``.

    Returns:
        True if at least one hook was installed, False if disabled or already
        applied.
    """
    if not env_bool(WAN_VAE_JAX_WHOLE_ENV, False)():
        return False

    opt_level = _read_opt_level()
    vmem_kib = _read_vmem_kib()
    vmem_limit_bytes = min(56 * 1024 * 1024, (vmem_kib - 2048) * 1024)

    from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard
    from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import (
        DistributedAutoencoderKLWan,
    )

    compiler_opts = {
        "xla_tpu_scoped_vmem_limit_kib": str(vmem_kib),
        "xla_optimization_level": opt_level,
    }
    changed = False

    orig_tiled_decode = DistributedAutoencoderKLWan.tiled_decode
    if not getattr(orig_tiled_decode, _PATCHED_ATTR, False):

        def _whole_tiled_decode(
            self: Any, z: torch.Tensor, return_dict: bool = True
        ) -> Any:
            exec_obj = getattr(self, "distributed_executor", None)
            if (
                self.is_distributed_enabled()
                and exec_obj is not None
                and int(getattr(exec_obj, "parallel_size", 1)) >= _WORLD_SIZE
            ):
                handled, result = _try_whole_vae_decode(
                    self,
                    z,
                    group=exec_obj.group,
                    return_dict=return_dict,
                    on_chunk=None,
                    vmem_limit_bytes=vmem_limit_bytes,
                    compiler_opts=compiler_opts,
                )
                if handled:
                    return result
            return orig_tiled_decode(self, z, return_dict=return_dict)

        setattr(_whole_tiled_decode, _PATCHED_ATTR, True)
        setattr(
            DistributedAutoencoderKLWan,
            _ORIG_TILED_DECODE_ATTR,
            orig_tiled_decode,
        )
        DistributedAutoencoderKLWan.tiled_decode = _whole_tiled_decode
        changed = True

    orig_spatial_decode = wan_spatial_shard.spatial_shard_decode
    if not getattr(orig_spatial_decode, _PATCHED_ATTR, False):

        def _whole_spatial_shard_decode(
            vae: Any,
            z: torch.Tensor,
            *,
            group: dist.ProcessGroup,
            return_dict: bool = True,
            split_dim: str = "height",
            on_chunk: Any = None,
        ) -> Any:
            handled, result = _try_whole_vae_decode(
                vae,
                z,
                group=group,
                return_dict=return_dict,
                on_chunk=on_chunk,
                vmem_limit_bytes=vmem_limit_bytes,
                compiler_opts=compiler_opts,
            )
            if handled:
                return result
            return orig_spatial_decode(
                vae,
                z,
                group=group,
                return_dict=return_dict,
                split_dim=split_dim,
                on_chunk=on_chunk,
            )

        setattr(_whole_spatial_shard_decode, _PATCHED_ATTR, True)
        setattr(wan_spatial_shard, _ORIG_SPATIAL_DECODE_ATTR, orig_spatial_decode)
        wan_spatial_shard.spatial_shard_decode = _whole_spatial_shard_decode
        changed = True

    if changed:
        logger.info(
            "Applied TPU patch: whole-VAE Pallas megakernel "
            "(%s=1, opt=%s, vmem=%d KiB).",
            WAN_VAE_JAX_WHOLE_ENV,
            opt_level,
            vmem_kib,
        )
    return changed
