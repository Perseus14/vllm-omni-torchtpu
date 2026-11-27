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

``tpu_ring_flash_attention`` runs vLLM-Omni's ring attention
(``ring_degree > 1``) through the same kernel, rotating K/V between ranks
inside one Pallas op.
"""

import functools
import math
from contextlib import nullcontext
from functools import cache as run_once
from typing import Any, cast

import jax
import torch
from jax.sharding import PartitionSpec
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch_tpu._internal import pallas
from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend, SDPAImpl
from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import flash_attention_bshd
from vllm_omni_torchtpu.kernels.diffusion_attention.ring_attention import (
    ring_flash_attention_bhsd,
    ring_flash_attention_bshd,
)

logger = init_logger(__name__)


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
def _flash_attention_op(qk_prescaled: bool = False):
    """Builds the torch custom op wrapping the Pallas kernel (once, eagerly)."""
    op_name = (
        "pallas::diffusion_flash_attention_prescaled"
        if qk_prescaled
        else "pallas::diffusion_flash_attention"
    )

    def diffusion_flash_attention(
        q: jax.Array, k: jax.Array, v: jax.Array, scale: float
    ) -> jax.Array:
        return flash_attention_bshd(q, k, v, scale=scale, qk_prescaled=qk_prescaled)

    op = pallas.jax_op(op_name, diffusion_flash_attention)
    op.register_fake(lambda q, k, v, scale: q.new_empty((*q.shape[:3], v.shape[-1])))
    return op


@run_once
def _flash_attention_masked_op(kv_seq_len: int, qk_prescaled: bool = False):
    """Builds a Pallas flash attention op masking trailing K/V pad tokens."""
    from vllm_omni_torchtpu.ulysses_bhsd import flash_attention_bhsd_local

    def diffusion_flash_attention_masked(
        q: jax.Array, k: jax.Array, v: jax.Array, scale: float
    ) -> jax.Array:
        out = flash_attention_bhsd_local(
            q.swapaxes(1, 2),
            k.swapaxes(1, 2),
            v.swapaxes(1, 2),
            scale=scale,
            kv_seq_len=kv_seq_len,
            qk_prescaled=qk_prescaled,
        )
        return out.transpose(0, 3, 1, 2).astype(q.dtype)

    ps = "_prescaled" if qk_prescaled else ""
    op = pallas.jax_op(
        f"pallas::diffusion_flash_attention_kv{kv_seq_len}{ps}",
        diffusion_flash_attention_masked,
    )
    op.register_fake(lambda q, k, v, scale: q.new_empty((*q.shape[:3], v.shape[-1])))
    return op


class TpuFlashAttentionImpl(TpuSDPAImpl):
    """Pallas flash attention for diffusion transformers on TPU."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Build the ops outside any compiled region.
        self._op = _flash_attention_op()
        self._prescaled_op: Any | None = None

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
        qk_prescaled = bool(getattr(self, "_tpu_qk_prescaled", False))
        from vllm_omni_torchtpu.wan_lane_pad import (
            padded_self_attn_kv_seq_len,
            wan_lane_pad_enabled,
        )

        if wan_lane_pad_enabled():
            kv_len = padded_self_attn_kv_seq_len(
                query.shape[1], key.shape[1], ring_size=1
            )
            if kv_len is not None:
                return _flash_attention_masked_op(kv_len, qk_prescaled)(
                    query, key, value, self.softmax_scale
                )
        if qk_prescaled:
            if self._prescaled_op is None:
                self._prescaled_op = _flash_attention_op(True)
            op = self._prescaled_op
        else:
            op = self._op
        return op(query, key, value, self.softmax_scale)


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
def _ring_attention_op(
    outer_size: int,
    ring_size: int,
    uly_size: int,
    *,
    is_bhsd: bool = False,
    qk_prescaled: bool = False,
    q_seq_len: int | None = None,
    kv_seq_len: int | None = None,
):
    """Builds the torch custom op wrapping the Pallas ring attention kernel.

    vLLM-Omni lays out sequence-parallel ranks as (cfg, ring, ulysses), so
    ring partners are ``uly_size`` ranks apart. Ulysses has already moved
    heads before ``run_attention``; each ``uly`` shard runs its own ring over
    its slice of heads.
    """
    mesh = cast(Any, torch).tpu.pallas.get_pallas_mesh(
        axis_names=("batch", "ring", "uly"),
        mesh_shape=(outer_size, ring_size, uly_size),
    )
    spec = PartitionSpec("batch", "ring", "uly", None, None, None, None)
    ring_impl = ring_flash_attention_bhsd if is_bhsd else ring_flash_attention_bshd

    def _body(q: jax.Array, k: jax.Array, v: jax.Array, scale: float) -> jax.Array:
        from vllm_omni_torchtpu.kernels.diffusion_attention.ring_attention import (
            _accepts_kwarg,
        )

        extra: dict[str, Any] = {}
        if _accepts_kwarg(ring_impl, "qk_prescaled"):
            extra["qk_prescaled"] = bool(qk_prescaled)
        elif qk_prescaled:
            extra["qk_prescaled"] = True
        if q_seq_len is not None:
            extra["q_seq_len"] = q_seq_len
        if kv_seq_len is not None:
            extra["kv_seq_len"] = kv_seq_len
        out = ring_impl(
            q[0, 0, 0],
            k[0, 0, 0],
            v[0, 0, 0],
            ring_axis="ring",
            scale=scale,
            **extra,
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

    layout = "_bhsd" if is_bhsd else ""
    ps = "_prescaled" if qk_prescaled else ""
    seq_tag = (
        f"_q{q_seq_len or 0}_kv{kv_seq_len or 0}"
        if (q_seq_len is not None or kv_seq_len is not None)
        else ""
    )
    op_name = (
        f"pallas::diffusion_ring_attn_{outer_size}_{ring_size}_{uly_size}"
        f"{layout}{ps}{seq_tag}"
    )
    # jax_op's stub types partition specs as tuple[tuple[str, ...], ...].
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        op_name,
        _fn,
        mesh=mesh,
        input_partition_specs=(spec, spec, spec, None),
        output_partition_specs=(spec,),
    )
    if is_bhsd and q_seq_len is not None:
        op.register_fake(
            lambda q, k, v, scale: q.new_empty((*q.shape[:5], q_seq_len, v.shape[-1]))
        )
    elif not is_bhsd and q_seq_len is not None:
        op.register_fake(
            lambda q, k, v, scale: q.new_empty(
                (*q.shape[:4], q_seq_len, q.shape[5], v.shape[-1])
            )
        )
    else:
        op.register_fake(
            lambda q, k, v, scale: q.new_empty((*q.shape[:6], v.shape[-1]))
        )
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
    qk_prescaled: bool = False,
    q_seq_len: int | None = None,
    kv_seq_len: int | None = None,
) -> torch.Tensor:
    """Runs Pallas ring flash attention on TPU over (B, S, H, D) inputs."""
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
    if not qk_prescaled and q_seq_len is None and kv_seq_len is None:
        op = _ring_attention_op(outer_size, ring_size, uly_size)
    else:
        op = _ring_attention_op(
            outer_size,
            ring_size,
            uly_size,
            is_bhsd=False,
            qk_prescaled=qk_prescaled,
            q_seq_len=q_seq_len,
            kv_seq_len=kv_seq_len,
        )
    q = query.contiguous().unsqueeze(0).unsqueeze(0).unsqueeze(0)
    k = key.contiguous().unsqueeze(0).unsqueeze(0).unsqueeze(0)
    v = value.contiguous().unsqueeze(0).unsqueeze(0).unsqueeze(0)
    out = op(q, k, v, float(scale))
    out_seq = q_seq_len if q_seq_len is not None else query.shape[1]
    return out.reshape(query.shape[0], out_seq, query.shape[2], value.shape[-1])


def tpu_ring_flash_attention_bhsd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None,
    *,
    ring_size: int,
    uly_size: int = 1,
    outer_size: int | None = None,
    qk_prescaled: bool = False,
    q_seq_len: int | None = None,
    kv_seq_len: int | None = None,
) -> torch.Tensor:
    """Runs Pallas ring flash attention on TPU over head-major (B, H, S, D) inputs."""
    if query.shape[1] % key.shape[1] != 0:
        raise ValueError(
            f"num_heads ({query.shape[1]}) must be a multiple of "
            f"num_kv_heads ({key.shape[1]})"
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
    op = _ring_attention_op(
        outer_size,
        ring_size,
        uly_size,
        is_bhsd=True,
        qk_prescaled=qk_prescaled,
        q_seq_len=q_seq_len,
        kv_seq_len=kv_seq_len,
    )
    q = query.contiguous().unsqueeze(0).unsqueeze(0).unsqueeze(0)
    k = key.contiguous().unsqueeze(0).unsqueeze(0).unsqueeze(0)
    v = value.contiguous().unsqueeze(0).unsqueeze(0).unsqueeze(0)
    out = op(q, k, v, float(scale))
    out_seq = q_seq_len if q_seq_len is not None else query.shape[2]
    return out.reshape(query.shape[0], query.shape[1], out_seq, value.shape[-1])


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
    if not uses_tpu_flash_diffusion_backend(ring_runner.attn_backend_pref):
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
            attn_metadata.attn_mask is not None
            or attn_metadata.joint_query is not None
            or attn_metadata.joint_key is not None
            or attn_metadata.joint_value is not None
        ):
            return False
        extra = attn_metadata.extra
        if (
            extra.get("valid_kv_length") is not None
            or extra.get("gate_compress") is not None
            or extra.get("kv_cache_dtype") not in (None, "float")
        ):
            return False
    return int(ring_runner._sp_group.ring_world_size) >= 1


_checked_ring_layouts: set[tuple[int, int, int]] = set()


def check_ring_rank_layout(sp_group: Any, ring_size: int, uly_size: int) -> None:
    """Raises unless the ring group matches the op's (cfg, ring, uly) mesh.

    The mesh is row-major, so it pairs the right ranks only when vLLM-Omni's
    tensor and pipeline parallel sizes are 1 (it orders tp innermost).
    """
    dist = torch.distributed
    ring_group = sp_group.ring_group
    if not dist.is_initialized() or not isinstance(ring_group, dist.ProcessGroup):
        return
    key = (id(ring_group), ring_size, uly_size)
    if key in _checked_ring_layouts:
        return
    block = ring_size * uly_size
    ranks = dist.get_process_group_ranks(ring_group)
    base = ranks[0] if ranks else 0
    expected = [base + r * uly_size for r in range(ring_size)]
    if (
        dist.get_world_size() % block != 0
        or ranks != expected
        or base // block != expected[-1] // block
    ):
        raise NotImplementedError(
            f"TPU ring attention expects ring group ranks {expected} "
            f"(cfg x ring x ulysses layout), got {ranks} in world size "
            f"{dist.get_world_size()}; tensor/pipeline parallel > 1 is not "
            "supported with TPU ring attention."
        )
    _checked_ring_layouts.add(key)
