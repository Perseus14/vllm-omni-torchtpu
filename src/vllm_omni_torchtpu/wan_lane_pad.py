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
"""Lane-multiple sequence padding for the sequence-parallel split (Wan2.2).

Opt-in with ``VLLM_OMNI_TPU_WAN_LANE_PAD=1``; unset (the default) nothing is
patched. Works standalone on ``c2u4`` (``TpuFlashAttentionImpl``), on
``c2r2u2`` (ring attention, symmetric per-ring-shard padding), and with
``VLLM_OMNI_TPU_RING_ULYSSES_BHSD=1``.

For ``ring_size = R``, ``ulysses_size = U``, ``world = R * U``:
each ring shard of ``shard_real = seq_len // R`` rows is padded at its end by
``pad_per_ring = (-shard_real) % (U * 128)`` zeros, so every rank holds
``(shard_real + pad_per_ring) // U`` rows (Wan2.2 720p: ``75,600`` ->
``75,776`` on ``c2u4`` and ``37,888`` per ring shard on ``c2r2u2``, giving
``18,944 = 148 * 128`` rows on all 4 ranks). Every attention path masks K/V
beyond ``kv_seq_len = shard_real`` via ``ctx.sp_original_seq_len``, and
``proj_out`` gather drops the ``pad_per_ring`` tail from each ring shard.
"""

from __future__ import annotations

from typing import Any

import torch
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

WAN_LANE_PAD_ENV = "VLLM_OMNI_TPU_WAN_LANE_PAD"
WAN_LANE_PAD_CONTIGUOUS_ENV = "VLLM_OMNI_TPU_WAN_LANE_PAD_CONTIGUOUS"
_LANES = 128
_PATCHED = "_tpu_wan_lane_pad_patched"
_GATHER_PATCHED = "_tpu_wan_lane_pad_gather_patched"


def wan_lane_pad_enabled() -> bool:
    return bool(env_bool(WAN_LANE_PAD_ENV, False)())


def wan_lane_pad_contiguous_enabled() -> bool:
    return bool(
        env_bool(WAN_LANE_PAD_CONTIGUOUS_ENV, False)()
        or env_bool("VLLM_OMNI_TPU_WAN_HLO_GLUE", False)()
    )


def lane_pad_size(seq_len: int, world_size: int) -> int:
    """Trailing pad that makes ``seq_len`` a multiple of ``world_size * 128``."""
    return (-seq_len) % (world_size * _LANES)


def ring_lane_pad_spec(seq_len: int, ring_size: int, uly_size: int) -> tuple[int, int]:
    """Return ``(shard_real, pad_per_ring)`` for symmetric per-ring-shard padding."""
    if ring_size <= 0 or uly_size <= 0 or seq_len % ring_size != 0:
        return seq_len, 0
    shard_real = seq_len // ring_size
    return shard_real, lane_pad_size(shard_real, uly_size)


def padded_self_attn_kv_seq_len(
    q_len: int, kv_len: int, *, ring_size: int = 1
) -> int | None:
    """Real K/V length per ring shard when ``wan_lane_pad`` padded self-attention."""
    from vllm_omni.diffusion.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )

    if q_len != kv_len or ring_size <= 0 or not is_forward_context_available():
        return None
    ctx = get_forward_context()
    real = ctx.sp_original_seq_len
    pad = ctx.sp_padding_size
    if real is None or not pad or real % ring_size != 0 or pad % ring_size != 0:
        return None
    shard_real = int(real) // ring_size
    shard_pad = int(pad) // ring_size
    if kv_len != shard_real + shard_pad:
        return None
    return shard_real


def patch_wan_lane_pad() -> None:
    """Install the symmetric lane-padded split and ring-aware gather hooks."""
    if not wan_lane_pad_enabled():
        return
    from vllm_omni.diffusion.hooks import sequence_parallel as sp_hooks

    split_cls = sp_hooks.SequenceParallelSplitHook
    orig = split_cls._shard_with_auto_pad
    if not getattr(orig, _PATCHED, False):

        def _lane_padded_shard(
            self: Any, x: torch.Tensor, dim: int, shard_group: str | None
        ) -> torch.Tensor:
            from vllm_omni.diffusion.distributed.parallel_state import (
                get_ring_parallel_rank,
                get_ring_parallel_world_size,
                get_sequence_parallel_world_size,
                get_ulysses_parallel_rank,
                get_ulysses_parallel_world_size,
            )
            from vllm_omni.diffusion.forward_context import (
                get_forward_context,
                is_forward_context_available,
            )

            world_size = get_sequence_parallel_world_size()
            ring_size = get_ring_parallel_world_size()
            uly_size = get_ulysses_parallel_world_size()
            seq_len = x.size(dim)
            _, pad_per_ring = ring_lane_pad_spec(seq_len, ring_size, uly_size)
            if (
                world_size == 1
                or shard_group is not None
                or uly_size <= 0
                or seq_len % ring_size != 0
                or pad_per_ring == 0
                or not is_forward_context_available()
            ):
                return orig(self, x, dim, shard_group)
            ctx = get_forward_context()
            total_pad = pad_per_ring * ring_size
            if ctx.sp_original_seq_len is None:
                ctx.sp_padding_size = total_pad
                ctx.sp_original_seq_len = seq_len
                if ring_size > 1:
                    ctx.sp_ring_shard_padded = True
            elif ctx.sp_original_seq_len != seq_len:
                # A second, differently sized sequence in the same region: leave
                # it to upstream rather than mix two padding schemes.
                return orig(self, x, dim, shard_group)
            ring_shard = (
                x.chunk(ring_size, dim=dim)[get_ring_parallel_rank()]
                if ring_size > 1
                else x
            )
            pad_shape = list(ring_shard.shape)
            pad_shape[dim] = pad_per_ring
            padded_shard = torch.cat(
                [ring_shard, ring_shard.new_zeros(pad_shape)], dim=dim
            )
            shard = padded_shard.chunk(uly_size, dim=dim)[get_ulysses_parallel_rank()]
            return shard.contiguous() if wan_lane_pad_contiguous_enabled() else shard

        setattr(_lane_padded_shard, _PATCHED, True)
        split_cls._shard_with_auto_pad = _lane_padded_shard

    gather_cls = sp_hooks.SequenceParallelGatherHook
    orig_gather_post = gather_cls.post_forward
    if not getattr(orig_gather_post, _GATHER_PATCHED, False):

        def _ring_aware_gather_post_forward(self: Any, module: Any, output: Any) -> Any:
            from vllm_omni.diffusion.distributed.parallel_state import (
                get_ring_parallel_world_size,
            )
            from vllm_omni.diffusion.forward_context import (
                get_forward_context,
                is_forward_context_available,
            )

            ring_size = get_ring_parallel_world_size()
            if ring_size <= 1 or not is_forward_context_available():
                return orig_gather_post(self, module, output)
            ctx = get_forward_context()
            orig_seq_len = ctx.sp_original_seq_len
            pad_size = ctx.sp_padding_size
            if orig_seq_len is None or not pad_size or orig_seq_len % ring_size != 0:
                return orig_gather_post(self, module, output)
            # Temporarily clear sp_original_seq_len so orig_gather_post does not
            # narrow(0, orig_seq_len) across per-ring-shard padding boundaries.
            ctx.sp_original_seq_len = None
            try:
                res = orig_gather_post(self, module, output)
            finally:
                ctx.sp_original_seq_len = orig_seq_len
            shard_real = orig_seq_len // ring_size
            is_tensor = isinstance(res, torch.Tensor)
            items = [res] if is_tensor else list(res)
            for i, spm in enumerate(self.metadata):
                if spm is None or spm.shard_group is not None:
                    continue
                t = items[i]
                if spm.expected_dims is not None and t.dim() != spm.expected_dims:
                    continue
                dim = spm.gather_dim
                if t.size(dim) == orig_seq_len + pad_size:
                    items[i] = (
                        t.unflatten(dim, (ring_size, -1))
                        .narrow(dim + 1, 0, shard_real)
                        .flatten(dim, dim + 1)
                    )
            return items[0] if is_tensor else type(res)(items)

        setattr(_ring_aware_gather_post_forward, _GATHER_PATCHED, True)
        gather_cls.post_forward = _ring_aware_gather_post_forward

    logger.info(
        "Applied TPU patch: %s (symmetric per-ring-shard pad to world/R x %d).",
        WAN_LANE_PAD_ENV,
        _LANES,
    )
