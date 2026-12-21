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
from typing import Any

import jax
import numpy as np
import torch
from jax.sharding import PartitionSpec
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch_tpu._internal import pallas
from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend, SDPAImpl
from vllm_omni.diffusion.forward_context import get_ulysses_mode
from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
    LOG2_E,
    flash_attention_bshd,
    ring_ulysses_flash_attention_bshd,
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


_flash_attention: Any = None


def _flash_attention_op():
    """Builds the torch custom op wrapping the Pallas kernel (once).

    Not functools.cache: Dynamo ignores that wrapper and re-traces the op
    builder inside compiled DiT forwards (a graph break). After the first
    eager call, Dynamo reads the built op from this global.
    """
    global _flash_attention
    if _flash_attention is None:
        _flash_attention = _build_flash_attention_op()
    return _flash_attention


def _build_flash_attention_op():
    def diffusion_flash_attention(
        q: jax.Array, k: jax.Array, v: jax.Array, scale: float
    ) -> jax.Array:
        return flash_attention_bshd(q, k, v, scale=scale)

    op = pallas.jax_op("pallas::diffusion_flash_attention", diffusion_flash_attention)
    op.register_fake(lambda q, k, v, scale: q.new_empty((*q.shape[:3], v.shape[-1])))
    return op


# AttentionMetadata.extra flag signaling that query already carries
# softmax_scale * log2(e); only TpuFlashAttentionImpl.forward honours it.
Q_PRESCALED_LOG2_KEY = "_tpu_q_prescaled_log2"


class TpuFlashAttentionImpl(TpuSDPAImpl):
    """Pallas flash attention for diffusion transformers on TPU."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Build the op outside any compiled region.
        self._op = _flash_attention_op()

    def _sdpa_fallback_reason(
        self,
        dtype: torch.dtype,
        attn_metadata: Any | None,
    ) -> str | None:
        attn_mask = attn_metadata.attn_mask if attn_metadata is not None else None
        # TODO: Revisit this fallback once torch_tpu SDPA lets callers select its
        # flash kernel and supports masks; until then masked, causal and non-bf16
        # calls take PyTorch SDPA.
        if self.causal:
            return "causal=True"
        if attn_mask is not None:
            return "attn_mask is not None"
        if dtype != torch.bfloat16:
            return f"query.dtype={dtype} (requires torch.bfloat16)"
        return None

    def _needs_sdpa_fallback(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        attn_metadata: Any | None,
    ) -> bool:
        reason = self._sdpa_fallback_reason(query.dtype, attn_metadata)
        if reason is None:
            return False
        # Logging inside a compiled DiT forward is a graph break.
        if not torch.compiler.is_compiling():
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
        extra = (
            getattr(attn_metadata, "extra", None) if attn_metadata is not None else None
        )
        prescaled = isinstance(extra, dict) and bool(extra.get(Q_PRESCALED_LOG2_KEY))
        if self._needs_sdpa_fallback(query, key, attn_metadata):
            if prescaled:
                raise RuntimeError(
                    "Q_PRESCALED_LOG2_KEY was set on a call that fell back to "
                    "SDPA; keep rope._q_prescale_factor in sync with "
                    "_needs_sdpa_fallback."
                )
            return super().forward(query, key, value, attn_metadata)
        eff_scale = 1.0 / LOG2_E if prescaled else self.softmax_scale
        return self._op(query, key, value, eff_scale)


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
    op = _ring_ulysses_attention_op(outer_size, ring_size, uly_size, fuse)
    q = query.contiguous().unsqueeze(0).unsqueeze(0).unsqueeze(0)
    k = key.contiguous().unsqueeze(0).unsqueeze(0).unsqueeze(0)
    v = value.contiguous().unsqueeze(0).unsqueeze(0).unsqueeze(0)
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
