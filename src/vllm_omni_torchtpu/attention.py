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
"""Diffusion attention backends for TPU execution.

``TpuFlashAttentionBackend`` (the default) runs unmasked, non-causal
bf16 attention through a Pallas flash kernel tuned for diffusion
sequence lengths. Masked, causal, or non-bf16 calls fall back with a
one-time warning to ``TpuSDPAImpl`` (PyTorch SDPA). ``TpuSDPAImpl`` runs
query-broadcast masked calls under ``sdpa_kernel(SDPBackend.MATH)``, which on torch_tpu
selects the StableHLO SDPA lowering.
"""

import functools
import math
from contextlib import nullcontext
from functools import cache as run_once
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax.sharding import PartitionSpec
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch_tpu._internal import pallas
from torch_tpu._internal.utils import hardware
from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend, SDPAImpl
from vllm_omni.diffusion.forward_context import get_ulysses_mode
from vllm_torchtpu.envs import env_bool, env_positive_int_or_none
from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
    flash_attention_bshd,
    ring_ulysses_flash_attention_bshd,
)
from vllm_omni_torchtpu.kernels.diffusion_attention.ring_kernel import (
    _emit_fixedm_stats,
    get_fixed_m_constants,
    ring_attention_sharded,
)

logger = init_logger(__name__)


class RingCfgLaneMismatchError(RuntimeError):
    """Raised when ring attention partners do not belong to the same CFG lane."""


@functools.cache
def _validate_ring_mesh_ranks_cached(
    outer_size: int, ring_size: int, uly_size: int
) -> None:
    from vllm_omni.diffusion.distributed import parallel_state as ps

    rank = int(torch.distributed.get_rank())
    world = int(torch.distributed.get_world_size())
    if world != outer_size * ring_size * uly_size:
        raise RingCfgLaneMismatchError(
            f"World size {world} does not match ring mesh shape "
            f"({outer_size}, {ring_size}, {uly_size})."
        )
    sp_group = ps.get_sp_group()
    ring_ranks = [
        int(r) for r in torch.distributed.get_process_group_ranks(sp_group.ring_group)
    ]
    uly_ranks = [
        int(r)
        for r in torch.distributed.get_process_group_ranks(sp_group.ulysses_group)
    ]
    mesh = np.arange(world).reshape(outer_size, ring_size, uly_size)
    b_idx, r_idx, u_idx = np.unravel_index(rank, mesh.shape)
    ring_fiber = mesh[b_idx, :, u_idx].tolist()
    uly_fiber = mesh[b_idx, r_idx, :].tolist()
    if ps.is_cfg_group_initialized():
        cfg_ranks = [int(r) for r in ps.get_cfg_group().ranks]
        overlap = sorted(
            ((set(ring_ranks) | set(ring_fiber)) & set(cfg_ranks)) - {rank}
        )
        if overlap:
            raise RingCfgLaneMismatchError(
                f"Rank {rank} ring partners {ring_ranks} (mesh fiber {ring_fiber}) "
                f"span multiple CFG lanes (overlap CFG group {cfg_ranks} on {overlap})."
            )
    if ring_ranks != ring_fiber or uly_ranks != uly_fiber:
        raise RingCfgLaneMismatchError(
            f"Rank {rank} distributed SP groups (ring={ring_ranks}, uly={uly_ranks}) "
            f"do not match rank-aligned mesh ({outer_size}, {ring_size}, {uly_size}) "
            f"fibers (ring={ring_fiber}, uly={uly_fiber})."
        )


def validate_ring_mesh_groups(outer_size: int, ring_size: int, uly_size: int) -> None:
    """Checks that upstream ring/Ulysses/CFG groups match the rank-aligned mesh."""
    if ring_size <= 1 or not torch.distributed.is_initialized():
        return
    from vllm_omni.diffusion.distributed import parallel_state as ps

    if getattr(ps, "_SP", None) is None:
        return
    _validate_ring_mesh_ranks_cached(outer_size, ring_size, uly_size)


class TpuSDPAImpl(SDPAImpl):
    """TPU implementation of SDPA attention for diffusion models."""

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: Any | None = None,
    ) -> torch.Tensor:
        # ---------------------------------------------------------------------
        # TODO: Remove the math-backend pin, and its canary
        # test_torch_tpu_still_misreads_query_broadcast_attn_mask, once the
        # pinned torch_tpu release has the fix for
        # google-pytorch/torch_tpu#5677 (on torch_tpu main, not in 0.2.0).
        #
        # Problem: torch_tpu 0.2.0's default SDPA lowering, its flash kernel,
        #   misreads an attn_mask of size 1 along the query dim, such as a
        #   (B, 1, 1, K) or (B, H, 1, K) key-padding mask, bool or additive.
        #   The output is wrong even for a mask that keeps every key, and NaN
        #   for some shapes. A mask with a full query dim is read correctly.
        # Fix: (B, 1, 1, K) key-padding masks — along with 1D [K], 2D [B, K]
        #   (reshaped to [B, 1, 1, K]), and any 3D/4D mask with shape[-2] == 1
        #   — now take the SDPBackend.MATH path, which on torch_tpu selects
        #   the StableHLO SDPA lowering (not ATen math). This path materializes
        #   the full [B, H, Sq, Sk] scores, so an OOM or slowdown on long
        #   LTX-2/Wan sequences can be traced to this pin.
        # Effect: masked calls match a float64 reference. Before, LTX-2 under
        #   Ulysses, which pads the audio latents to a multiple of the SP size
        #   and sends a key-padding mask to audio self-attention and
        #   audio-to-video attention, got a NaN row from audio-to-video
        #   attention at per-rank batch >= 2 (LTX-2.3 multi-guidance at
        #   CFG-parallel 2): blank video and NaN audio. At batch 1 the audio
        #   was finite but wrong.
        # ---------------------------------------------------------------------
        mask = attn_metadata.attn_mask if attn_metadata is not None else None
        query_broadcast_mask = mask is not None and (
            mask.ndim < 3 or mask.shape[-2] == 1
        )
        with sdpa_kernel(SDPBackend.MATH) if query_broadcast_mask else nullcontext():
            return self._forward_impl(
                query, key, value, attn_metadata, mask_mode="broadcast_k"
            )


class TpuSDPABackend(SDPABackend):
    """TPU attention backend for diffusion models using PyTorch SDPA."""

    @staticmethod
    def get_name() -> str:
        return "TPU_SDPA"

    @staticmethod
    def get_impl_cls() -> type[TpuSDPAImpl]:
        return TpuSDPAImpl


@run_once
def _flash_attention_op():
    """Builds the torch custom op wrapping the Pallas kernel (once, eagerly)."""

    def diffusion_flash_attention(
        q: jax.Array, k: jax.Array, v: jax.Array, scale: float
    ) -> jax.Array:
        return flash_attention_bshd(q, k, v, scale=scale)

    op = pallas.jax_op("pallas::diffusion_flash_attention", diffusion_flash_attention)
    op.register_fake(lambda q, k, v, scale: q.new_empty((*q.shape[:3], v.shape[-1])))
    return op


class TpuFlashAttentionImpl(TpuSDPAImpl):
    """Pallas flash attention for diffusion transformers on TPU."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Build the op outside any compiled region.
        self._op = _flash_attention_op()

    def _needs_sdpa_fallback(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        attn_metadata: Any | None,
    ) -> bool:
        attn_mask = attn_metadata.attn_mask if attn_metadata is not None else None
        # TODO: Revisit this fallback once torch_tpu SDPA lets callers select its
        # flash kernel and supports masks; until then masked, causal and non-bf16
        # calls take PyTorch SDPA.
        if self.causal:
            reason = "causal=True"
        elif attn_mask is not None:
            reason = "attn_mask is not None"
        elif query.dtype != torch.bfloat16:
            reason = f"query.dtype={query.dtype} (requires torch.bfloat16)"
        else:
            return False
        logger.warning_once(
            "TpuFlashAttentionImpl falling back to PyTorch SDPA (%s).",
            reason,
        )
        return True

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: Any | None = None,
    ) -> torch.Tensor:
        if query.shape[2] % key.shape[2] != 0:
            # Neither path supports it: vLLM-Omni's SDPA raises the same way.
            raise ValueError(
                f"num_heads ({query.shape[2]}) must be a multiple of "
                f"num_kv_heads ({key.shape[2]})"
            )
        if self._needs_sdpa_fallback(query, key, attn_metadata):
            return super().forward(query, key, value, attn_metadata)
        return self._op(query, key, value, self.softmax_scale)


class TpuFlashAttentionBackend(SDPABackend):
    """TPU diffusion attention backend using a Pallas flash kernel."""

    @staticmethod
    def get_name() -> str:
        return "TPU_FLASH_ATTN"

    @staticmethod
    def get_impl_cls() -> type[TpuFlashAttentionImpl]:
        return TpuFlashAttentionImpl


_NON_TPU_FLASH_BACKEND_PREFS = frozenset({"sdpa", "tpu_sdpa", "torch_sdpa"})


def uses_tpu_flash_diffusion_backend(backend_name: str | None) -> bool:
    """Whether ``backend_name`` selects the TPU Pallas flash attention path."""
    return (
        backend_name is None
        or str(backend_name).lower() not in _NON_TPU_FLASH_BACKEND_PREFS
    )


@functools.cache
def _ring_ulysses_attention_op(
    outer_size: int,
    ring_size: int,
    uly_size: int,
    fuse_ulysses: bool,
):
    """Builds the torch custom op wrapping the 2D Ring-Ulysses Pallas kernel."""
    validate_ring_mesh_groups(outer_size, ring_size, uly_size)
    mesh = pallas.get_pallas_mesh(
        axis_names=("batch", "ring", "uly"),
        mesh_shape=(outer_size, ring_size, uly_size),
    )
    spec = PartitionSpec("batch", "ring", "uly", None, None, None, None)
    uly_axis = "uly" if fuse_ulysses else None

    def _body(q: jax.Array, k: jax.Array, v: jax.Array, scale: float) -> jax.Array:
        out = ring_ulysses_flash_attention_bshd(
            q[0, 0, 0],
            k[0, 0, 0],
            v[0, 0, 0],
            ring_axis="ring",
            uly_axis=uly_axis,
            scale=scale,
        )
        return out[None, None, None]

    def _fn(q: jax.Array, k: jax.Array, v: jax.Array, scale: float) -> jax.Array:
        return jax.shard_map(
            functools.partial(_body, scale=scale),
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        )(q, k, v)

    mode = "ring_ulysses" if fuse_ulysses else "ring"
    op_name = f"pallas::diffusion_{mode}_attn_{outer_size}_{ring_size}_{uly_size}"
    # jax_op's stub types partition specs as tuple[tuple[str, ...], ...].
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        op_name,
        _fn,
        mesh=mesh,
        input_partition_specs=(spec, spec, spec, None),
        output_partition_specs=(spec,),
    )
    op.register_fake(lambda q, k, v, scale: q.new_empty((*q.shape[:6], v.shape[-1])))
    return op


# Per-rank sequence shard threshold up to which uly_size=1 even-ring calls
# dispatch to _short_2d_ring_attention_op.
_SHORT_SHARD_2D_RING_MAX = 4096

# The ICI-DMA ring kernel asks for 64 MiB of scoped VMEM and its tile tables
# were tuned on TPU v7x. Other TPU generations use the ppermute ring path.
_ICI_RING_KERNEL_TPU_VERSION = hardware.TpuVersion.V7
_ici_ring_kernel_hw_ok: bool | None = None


def _ici_ring_kernel_hw_supported() -> bool:
    """Whether the attached TPU is the generation the ICI ring kernel targets."""
    global _ici_ring_kernel_hw_ok
    supported = _ici_ring_kernel_hw_ok
    if supported is None:
        # PCI scan only; it does not start a TPU runtime. Unlike
        # tpu_info.get_chip_version(), which defaults unknown accelerator
        # strings to TPU_7X, this returns UNKNOWN so the check stays False on
        # unknown hosts.
        version = hardware.get_tpu_version()
        supported = version is _ICI_RING_KERNEL_TPU_VERSION
        _ici_ring_kernel_hw_ok = supported
        if not supported:
            logger.info(
                "Pallas ICI-DMA ring attention kernel is tuned for %s; using the "
                "ppermute ring path on %s.",
                _ICI_RING_KERNEL_TPU_VERSION.value,
                version.value,
            )
    return supported


class _RingOptConfig(NamedTuple):
    """Environment-gated Phase 4 options for ICI-DMA ring attention."""

    uniform_fixed_m: bool = False
    use_dynamic_c: bool = False
    use_k_centering: bool = False
    fuse_score_scale: bool = False
    skip_device_barrier: bool = False
    log_fixedm_stats: bool = False
    block_q: int | None = None
    block_kv: int | None = None
    block_kv_compute: int | None = None
    block_q_sub: int | None = None
    block_kv_compute_in: int | None = None


def _ring_opt_config() -> _RingOptConfig:
    return _RingOptConfig(
        uniform_fixed_m=env_bool("VLLM_OMNI_RING_UNIFORM", False)(),
        use_dynamic_c=env_bool("VLLM_OMNI_RING_DYNAMIC_C", False)(),
        use_k_centering=env_bool("VLLM_OMNI_RING_K_CENTER", False)(),
        fuse_score_scale=env_bool("VLLM_OMNI_RING_FUSE_SCALE", False)(),
        skip_device_barrier=env_bool("VLLM_OMNI_RING_SKIP_BARRIER", False)(),
        log_fixedm_stats=env_bool("VLLM_OMNI_RING_FIXEDM_STATS", False)(),
        block_q=env_positive_int_or_none("VLLM_OMNI_RING_BQ")(),
        block_kv=env_positive_int_or_none("VLLM_OMNI_RING_BKV")(),
        block_kv_compute=env_positive_int_or_none("VLLM_OMNI_RING_BKVC")(),
        block_q_sub=(
            env_positive_int_or_none("VLLM_OMNI_RING_BQC")()
            or env_positive_int_or_none("VLLM_OMNI_RING_BQ_SUB")()
        ),
        block_kv_compute_in=env_positive_int_or_none("VLLM_OMNI_RING_BKVC_IN")(),
    )


def _ring_opt_suffix(cfg: _RingOptConfig) -> str:
    if cfg == _RingOptConfig():
        return ""
    parts: list[str] = []
    if cfg.uniform_fixed_m:
        parts.append("u1")
    if cfg.use_dynamic_c:
        parts.append("dc1")
    if cfg.use_k_centering:
        parts.append("kc1")
    if cfg.fuse_score_scale:
        parts.append("fs1")
    if cfg.skip_device_barrier:
        parts.append("sb1")
    if cfg.log_fixedm_stats:
        parts.append("st1")
    for tag, val in (
        ("bq", cfg.block_q),
        ("bkv", cfg.block_kv),
        ("bkvc", cfg.block_kv_compute),
        ("bqc", cfg.block_q_sub),
        ("bi", cfg.block_kv_compute_in),
    ):
        if val is not None:
            parts.append(f"{tag}{val}")
    return "_" + "_".join(parts)


@functools.cache
def _build_pallas_ring_attention_op(
    outer_size: int,
    ring_size: int,
    uly_size: int,
    fuse_ulysses: bool,
    scale: float,
    use_fixed_m: bool,
    opt_cfg: _RingOptConfig,
):
    """Builds the torch custom op for ICI-DMA Pallas ring attention."""
    validate_ring_mesh_groups(outer_size, ring_size, uly_size)
    axis_names = ("batch", "ring", "uly")
    mesh = pallas.get_pallas_mesh(
        axis_names=axis_names,
        mesh_shape=(outer_size, ring_size, uly_size),
    )
    spec = PartitionSpec("batch", "ring", "uly", None, None, None, None)
    do_fuse = bool(fuse_ulysses and uly_size > 1)
    # pallas.jax_op uses jax.export.export, which does not serialize
    # jax.debug.callback; use tensor-returning return_fixedm_stats instead.
    emit_stats = bool(opt_cfg.log_fixedm_stats)
    stats_spec = PartitionSpec("batch", "ring", "uly", None)
    pinned_raw = {
        "block_q": opt_cfg.block_q,
        "block_kv": opt_cfg.block_kv,
        "block_kv_compute": opt_cfg.block_kv_compute,
        "block_q_sub": opt_cfg.block_q_sub,
        "block_kv_compute_in": opt_cfg.block_kv_compute_in,
    }
    pinned = {k: v for k, v in pinned_raw.items() if v is not None} or None
    ring_kwargs: dict[str, Any] = {
        "ring_axis": "ring",
        "axis_names": axis_names,
        "scale": scale,
        "use_fixed_m": use_fixed_m,
        "uniform_fixed_m": opt_cfg.uniform_fixed_m,
        "use_dynamic_c": opt_cfg.use_dynamic_c,
        "use_k_centering": opt_cfg.use_k_centering,
        "fuse_score_scale": opt_cfg.fuse_score_scale,
        "skip_device_barrier": opt_cfg.skip_device_barrier,
        "return_fixedm_stats": emit_stats,
        "pinned": pinned,
    }

    def _body(q: jax.Array, k: jax.Array, v: jax.Array) -> Any:
        if do_fuse:
            lead = (0, 1, 2)
            q_u = jax.lax.all_to_all(
                jnp.squeeze(q, axis=lead),
                "uly",
                split_axis=2,
                concat_axis=1,
                tiled=True,
            )
            k_u = jax.lax.all_to_all(
                jnp.squeeze(k, axis=lead),
                "uly",
                split_axis=2,
                concat_axis=1,
                tiled=True,
            )
            v_u = jax.lax.all_to_all(
                jnp.squeeze(v, axis=lead),
                "uly",
                split_axis=2,
                concat_axis=1,
                tiled=True,
            )
            res = ring_attention_sharded(
                jnp.expand_dims(q_u, axis=lead),
                jnp.expand_dims(k_u, axis=lead),
                jnp.expand_dims(v_u, axis=lead),
                **ring_kwargs,
            )
            if emit_stats:
                out_u, raw_b, kc_s = res
            else:
                out_u = res
            out_s = jax.lax.all_to_all(
                jnp.squeeze(out_u, axis=lead),
                "uly",
                split_axis=1,
                concat_axis=2,
                tiled=True,
            )
            out_7d = jnp.expand_dims(out_s, axis=lead)
            return (
                (out_7d, raw_b[None, None, None, :], kc_s[None, None, None, :])
                if emit_stats
                else out_7d
            )
        res = ring_attention_sharded(q, k, v, **ring_kwargs)
        if emit_stats:
            out_s, raw_b, kc_s = res
            return out_s, raw_b[None, None, None, :], kc_s[None, None, None, :]
        return res

    out_specs = (spec, stats_spec, stats_spec) if emit_stats else spec

    if emit_stats:

        def _fn(
            q: jax.Array, k: jax.Array, v: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            return jax.shard_map(
                _body,
                mesh=mesh,
                in_specs=(spec, spec, spec),
                out_specs=out_specs,
                check_vma=False,
            )(q, k, v)
    else:

        def _fn(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
            return jax.shard_map(
                _body,
                mesh=mesh,
                in_specs=(spec, spec, spec),
                out_specs=out_specs,
                check_vma=False,
            )(q, k, v)

    scale_hex = f"{int(np.float64(scale).view(np.uint64)):016x}"
    fm_tag = "fm1" if use_fixed_m else "fm0"
    mode = "ring_ulysses_ici" if do_fuse else "ring_ici"
    suffix = _ring_opt_suffix(opt_cfg)
    op_name = (
        f"pallas::diffusion_{mode}_attn_"
        f"{outer_size}_{ring_size}_{uly_size}_{fm_tag}_{scale_hex}{suffix}"
    )
    out_pspecs = (spec, stats_spec, stats_spec) if emit_stats else (spec,)
    # jax_op's stub types partition specs as tuple[tuple[str, ...], ...].
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        op_name,
        _fn,
        mesh=mesh,
        input_partition_specs=(spec, spec, spec),
        output_partition_specs=out_pspecs,
    )
    if emit_stats:
        op.register_fake(
            lambda q, k, v: (
                q.new_empty(q.shape),
                q.new_empty(
                    (1, 1, 1, q.shape[5] // uly_size if do_fuse else q.shape[5]),
                    dtype=torch.float32,
                ),
                q.new_empty(
                    (1, 1, 1, q.shape[5] // uly_size if do_fuse else q.shape[5]),
                    dtype=torch.float32,
                ),
            )
        )
    else:
        op.register_fake(lambda q, k, v: q.new_empty(q.shape))
    return op


def _pallas_ring_attention_op(
    outer_size: int,
    ring_size: int,
    uly_size: int,
    fuse_ulysses: bool,
    scale: float,
    use_fixed_m: bool,
):
    """Builds the env-configured torch custom op for ICI-DMA Pallas ring attention."""
    return _build_pallas_ring_attention_op(
        outer_size,
        ring_size,
        uly_size,
        fuse_ulysses,
        scale,
        use_fixed_m,
        _ring_opt_config(),
    )


_pallas_ring_attention_op.cache_clear = _build_pallas_ring_attention_op.cache_clear  # type: ignore[attr-defined]


@functools.cache
def _short_2d_ring_attention_op(
    outer_size: int,
    ring_size: int,
    scale: float,
):
    """Builds intra-chip Ulysses=2 + ppermute ring op for short shards."""
    # Upstream SP has ring_world_size=ring_size and ulysses_world_size=1; check
    # against the flattened (outer_size, ring_size, 1) ring slice.
    validate_ring_mesh_groups(outer_size, ring_size, 1)
    axis_names = ("batch", "ring", "uly")
    mesh = pallas.get_pallas_mesh(
        axis_names=axis_names,
        mesh_shape=(outer_size, ring_size // 2, 2),
    )
    spec = PartitionSpec("batch", "ring", "uly", None, None, None, None)

    def _body(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
        out = ring_ulysses_flash_attention_bshd(
            q[0, 0, 0],
            k[0, 0, 0],
            v[0, 0, 0],
            ring_axis="ring",
            uly_axis="uly",
            scale=scale,
        )
        return out[None, None, None]

    def _fn(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
        return jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        )(q, k, v)

    scale_hex = f"{int(np.float64(scale).view(np.uint64)):016x}"
    op_name = (
        f"pallas::diffusion_short_2d_ring_attn_{outer_size}_{ring_size}_{scale_hex}"
    )
    # jax_op's stub types partition specs as tuple[tuple[str, ...], ...].
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        op_name,
        _fn,
        mesh=mesh,
        input_partition_specs=(spec, spec, spec),
        output_partition_specs=(spec,),
    )
    op.register_fake(lambda q, k, v: q.new_empty(q.shape))
    return op


def _can_use_ici_ring_kernel(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    ring_size: int,
    uly_size: int,
    fuse_ulysses: bool,
) -> bool:
    """Whether a ring attention call fits the ICI-DMA Pallas ring kernel."""
    if not env_bool("VLLM_OMNI_RING_KERNEL", True)() or ring_size < 2:
        return False
    if query.device.type != "tpu":
        return False
    if not _ici_ring_kernel_hw_supported():
        return False
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        return False
    batch, q_seq, num_q_heads, head_dim = query.shape
    kv_batch, kv_seq, num_kv_heads, k_dim = key.shape
    if batch != kv_batch or q_seq != kv_seq:
        return False
    if head_dim != 128 or k_dim != 128 or value.shape != key.shape:
        return False
    if not (query.dtype == key.dtype == value.dtype == torch.bfloat16):
        return False
    if fuse_ulysses and uly_size > 1:
        if num_q_heads % uly_size != 0 or num_kv_heads % uly_size != 0:
            return False
        q_seq_eff = q_seq * uly_size
        q_heads_eff = num_q_heads // uly_size
        kv_heads_eff = num_kv_heads // uly_size
    else:
        q_seq_eff = q_seq
        q_heads_eff = num_q_heads
        kv_heads_eff = num_kv_heads
    return q_seq_eff >= 256 and kv_heads_eff > 0 and q_heads_eff % kv_heads_eff == 0


def tpu_ring_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None,
    *,
    ring_size: int,
    uly_size: int = 1,
    outer_size: int | None = None,
    fuse_ulysses: bool = False,
) -> torch.Tensor:
    """Runs 1D ring or fused 2D Ring-Ulysses flash attention on TPU."""
    if query.shape[2] % key.shape[2] != 0:
        raise ValueError(
            f"num_heads ({query.shape[2]}) must be a multiple of "
            f"num_kv_heads ({key.shape[2]})"
        )
    if scale is None:
        scale = 1.0 / math.sqrt(query.shape[-1])
    if outer_size is None:
        world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_initialized()
            else ring_size * uly_size
        )
        outer_size = max(1, world_size // (ring_size * uly_size))
    fuse = bool(fuse_ulysses and uly_size > 1)
    q = query.contiguous().unsqueeze(0).unsqueeze(0).unsqueeze(0)
    k = key.contiguous().unsqueeze(0).unsqueeze(0).unsqueeze(0)
    v = value.contiguous().unsqueeze(0).unsqueeze(0).unsqueeze(0)

    if _can_use_ici_ring_kernel(
        query,
        key,
        value,
        ring_size=ring_size,
        uly_size=uly_size,
        fuse_ulysses=fuse,
    ):
        if (
            not fuse
            and uly_size == 1
            and ring_size >= 4
            and ring_size % 2 == 0
            and query.shape[1] <= _SHORT_SHARD_2D_RING_MAX
            and query.shape[2] % 2 == 0
            and key.shape[2] % 2 == 0
        ):
            short_op = _short_2d_ring_attention_op(outer_size, ring_size, float(scale))
            return short_op(q, k, v).reshape(*query.shape[:3], value.shape[-1])
        ring_op = _pallas_ring_attention_op(
            outer_size,
            ring_size,
            uly_size,
            fuse,
            float(scale),
            env_bool("VLLM_OMNI_RING_FIXED_M", True)(),
        )
        res = ring_op(q, k, v)
        if isinstance(res, tuple):
            out_t, raw_b, kc_s = res
            if not query.is_meta and not torch.compiler.is_compiling():
                raw_np = raw_b.detach().float().cpu().numpy().reshape(-1)
                kc_np = kc_s.detach().float().cpu().numpy().reshape(-1)
                ring_idx = (
                    0
                    if not torch.distributed.is_initialized()
                    or torch.distributed.get_rank() == 0
                    else 1
                )
                if ring_idx == 0:
                    shard_len_eff = int(query.shape[1]) * (uly_size if fuse else 1)
                    num_q_eff = int(query.shape[2]) // (uly_size if fuse else 1)
                    num_kv_eff = int(key.shape[2]) // (uly_size if fuse else 1)
                    recenter, safe_bound = get_fixed_m_constants(
                        shard_len_eff * ring_size
                    )
                    _emit_fixedm_stats(
                        raw_np,
                        kc_np,
                        ring_idx,
                        shard_len=shard_len_eff,
                        ring_size=ring_size,
                        num_q_heads=num_q_eff,
                        num_kv_heads=num_kv_eff,
                        recenter=recenter,
                        safe_bound=safe_bound,
                        log_fn=logger.warning,
                    )
            return out_t.reshape(*query.shape[:3], value.shape[-1])
        return res.reshape(*query.shape[:3], value.shape[-1])

    op = _ring_ulysses_attention_op(outer_size, ring_size, uly_size, fuse)
    out = op(q, k, v, float(scale))
    return out.reshape(*query.shape[:3], value.shape[-1])


def can_run_tpu_ring_attention(
    ring_runner: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_metadata: Any | None,
    *,
    causal: bool = False,
) -> bool:
    """Whether a RingParallelAttention call fits the TPU Pallas ring kernel."""
    pref = getattr(ring_runner, "attn_backend_pref", None)
    if not uses_tpu_flash_diffusion_backend(pref):
        return False
    if (
        causal
        or query.dtype != torch.bfloat16
        or key.dtype != torch.bfloat16
        or value.dtype != torch.bfloat16
        or query.ndim != 4
        or key.ndim != 4
        or value.ndim != 4
    ):
        return False
    if (
        key.shape[2] <= 0
        or query.shape[2] % key.shape[2] != 0
        or key.shape[2] != value.shape[2]
        or query.shape[-1] != key.shape[-1]
        or value.shape[-1] % 8 != 0
    ):
        return False
    if attn_metadata is not None:
        if (
            getattr(attn_metadata, "attn_mask", None) is not None
            or getattr(attn_metadata, "joint_query", None) is not None
            or getattr(attn_metadata, "joint_key", None) is not None
            or getattr(attn_metadata, "joint_value", None) is not None
        ):
            return False
        extra = getattr(attn_metadata, "extra", None) or {}
        if (
            extra.get("valid_kv_length") is not None
            or extra.get("gate_compress") is not None
            or extra.get("kv_cache_dtype") not in (None, "float")
        ):
            return False
    sp_group = getattr(ring_runner, "_sp_group", None)
    return int(getattr(sp_group, "ring_world_size", 0)) >= 1


def can_fuse_tpu_ring_ulysses(
    attn_layer: Any,
    strategy: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_metadata: Any | None,
) -> bool:
    """Whether an Attention forward call can fuse Ulysses all-to-all with Ring."""
    ring_runner = getattr(attn_layer, "ring_runner", None)
    if not getattr(attn_layer, "use_ring", False) or ring_runner is None:
        return False
    if get_ulysses_mode(default="strict") != "strict":
        return False
    if (
        strategy is getattr(attn_layer, "_no_parallel_strategy", None)
        or getattr(strategy, "name", None) != "ulysses"
        or getattr(attn_layer, "_explicit_cross_contract", False)
        or attn_layer.is_paged_kv_active()
    ):
        return False
    skip = getattr(getattr(attn_layer, "attention", None), "skip", None)
    if skip is not None and getattr(skip, "configured", False):
        return False
    if (
        getattr(strategy, "_scatter_idx", 2) != 2
        or getattr(strategy, "_gather_idx", 1) != 1
    ):
        return False
    sp_group = getattr(ring_runner, "_sp_group", None)
    uly_size = int(getattr(sp_group, "ulysses_world_size", 1))
    if (
        uly_size <= 1
        or query.shape[2] % uly_size != 0
        or key.shape[2] % uly_size != 0
        or value.shape[2] % uly_size != 0
        or (query.shape[2] // uly_size) % (key.shape[2] // uly_size) != 0
    ):
        return False
    return can_run_tpu_ring_attention(
        ring_runner,
        query,
        key,
        value,
        attn_metadata,
        causal=bool(getattr(attn_layer, "causal", False)),
    )
