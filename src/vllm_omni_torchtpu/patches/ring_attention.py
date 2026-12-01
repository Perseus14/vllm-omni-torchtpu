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
"""TPU runtime patches for diffusion ring attention."""

from __future__ import annotations

import functools
from typing import Any

import torch
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_DIFFUSION_INIT_DEVICE_WRAPPED = "_tpu_diffusion_init_device_wrapped"


def _patch_diffusion_worker_init_device() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once vLLM-Omni passes OmniDiffusionConfig (or parallel_config)
    # to a platform worker-init hook before set_device() in
    # DiffusionWorker.init_device().
    #
    # Problem: DiffusionWorker.init_device()
    # (vllm_omni/diffusion/worker/diffusion_worker.py) calls
    # current_omni_platform.set_device(self.device) before
    # init_diffusion_worker_vllm_config(vllm_config). OmniTpuPlatform.set_device()
    # needs self.od_config.parallel_config.ring_degree before creating the PjRt
    # client so it can keep SparseCore dense all-to-all offload off when
    # ring_degree > 1. WorkerProc._create_worker calls get_diffusion_worker_cls()
    # inside each worker process after DiffusionWorker is defined and before
    # DiffusionWorker.__init__ calls init_device().
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    from vllm_omni_torchtpu.platform import OmniTpuPlatform

    if getattr(DiffusionWorker.init_device, _DIFFUSION_INIT_DEVICE_WRAPPED, False):
        return

    orig_init_device = DiffusionWorker.init_device

    @functools.wraps(orig_init_device)
    def _tpu_init_device(self: Any) -> None:
        parallel_config = getattr(
            getattr(self, "od_config", None), "parallel_config", None
        )
        raw_ring_degree = getattr(parallel_config, "ring_degree", 1)
        OmniTpuPlatform._diffusion_ring_degree = max(1, int(raw_ring_degree or 1))
        orig_init_device(self)

    setattr(_tpu_init_device, _DIFFUSION_INIT_DEVICE_WRAPPED, True)
    DiffusionWorker.init_device = _tpu_init_device
    logger.info(
        "Applied TPU patch: record ring_degree before DiffusionWorker.init_device."
    )


_RING_ATTENTION_PATCHED = "_tpu_ring_attention_patched"


def _patch_ring_attention() -> None:
    """Route RingParallelAttention and hybrid Ring+Ulysses to TPU Pallas ring."""
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once vLLM-Omni dispatches RingParallelAttention
    # and hybrid Ring+Ulysses attention through OmniPlatform (or an out-of-tree
    # ring attention backend hook) instead of hardcoding CUDA/ROCm
    # FlashAttention, torch.distributed P2P ring sends, and separate Ulysses
    # all-to-alls.
    #
    # Problem: RingParallelAttention.run_attention
    # (vllm_omni/diffusion/attention/parallel/ring.py) only implements CUDA/ROCm
    # ring kernels and torch.distributed P2P sends/recvs (which hang on TPU),
    # and Attention._forward_impl runs Ulysses all-to-alls outside the ring
    # runner rather than fusing 2D Ring+Ulysses inside one Pallas op.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.attention.layer import Attention
    from vllm_omni.diffusion.attention.parallel.ring import RingParallelAttention

    from vllm_omni_torchtpu.attention import (
        can_fuse_tpu_ring_ulysses,
        can_run_tpu_ring_attention,
        tpu_ring_flash_attention,
    )

    if not getattr(RingParallelAttention.run_attention, _RING_ATTENTION_PATCHED, False):
        orig_run = RingParallelAttention.run_attention

        def _tpu_run_attention(
            self: Any,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_metadata: Any = None,
            softmax_scale: float | None = None,
            causal: bool = False,
        ) -> torch.Tensor:
            if not can_run_tpu_ring_attention(
                self, query, key, value, attn_metadata, causal=causal
            ):
                if int(self._sp_group.ring_world_size) > 1:
                    # The upstream fallback exchanges K/V with torch.distributed
                    # P2P sends, which are not supported on TPU, so fail loudly.
                    raise NotImplementedError(
                        "Ring attention call does not fit the TPU Pallas ring "
                        f"kernel (dtype={query.dtype}, causal={causal}, "
                        "attn_backend_pref="
                        f"{getattr(self, 'attn_backend_pref', None)}, "
                        f"metadata={type(attn_metadata).__name__}), and the "
                        "vLLM-Omni RingParallelAttention fallback (torch.distributed "
                        "P2P sends) is not supported on TPU."
                    )
                logger.warning_once(
                    "Ring attention call does not fit the TPU Pallas ring kernel "
                    "(dtype=%s, causal=%s, attn_backend_pref=%s, metadata=%s); "
                    "falling back to vLLM-Omni RingParallelAttention "
                    "(ring_world_size is 1, so no K/V exchange).",
                    str(query.dtype),
                    causal,
                    getattr(self, "attn_backend_pref", None),
                    type(attn_metadata).__name__,
                )
                return orig_run(
                    self,
                    query,
                    key,
                    value,
                    attn_metadata,
                    softmax_scale=softmax_scale,
                    causal=causal,
                )
            sp_group = self._sp_group
            return tpu_ring_flash_attention(
                query,
                key,
                value,
                softmax_scale,
                ring_size=int(sp_group.ring_world_size),
                uly_size=int(getattr(sp_group, "ulysses_world_size", 1)),
                fuse_ulysses=False,
            )

        setattr(_tpu_run_attention, _RING_ATTENTION_PATCHED, True)
        RingParallelAttention.run_attention = _tpu_run_attention

    if not getattr(Attention._forward_impl, _RING_ATTENTION_PATCHED, False):
        orig_forward_impl = Attention._forward_impl

        def _tpu_attention_forward_impl(
            self: Any,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_metadata: Any = None,
        ) -> torch.Tensor:
            # Layers without a ring runner (every non-ring pipeline) return to
            # the upstream path before any strategy or metadata work.
            if not getattr(self, "use_ring", False) or (
                getattr(self, "ring_runner", None) is None
            ):
                return orig_forward_impl(self, query, key, value, attn_metadata)
            strategy = self._get_active_parallel_strategy()
            checked_meta = self._with_kv_cache_dtype(attn_metadata)
            if can_fuse_tpu_ring_ulysses(
                self, strategy, query, key, value, checked_meta
            ):
                sp_group = self.ring_runner._sp_group
                return tpu_ring_flash_attention(
                    query,
                    key,
                    value,
                    self.softmax_scale,
                    ring_size=int(sp_group.ring_world_size),
                    uly_size=int(sp_group.ulysses_world_size),
                    fuse_ulysses=True,
                )
            # Pure ring (ulysses_world_size <= 1) has no Ulysses to fuse: the
            # ring runner below is the intended TPU kernel path, so only warn
            # when a Ulysses all-to-all really runs outside the kernel.
            sp_group = getattr(self.ring_runner, "_sp_group", None)
            if (
                getattr(strategy, "name", None) == "ulysses"
                and int(getattr(sp_group, "ulysses_world_size", 1)) > 1
            ):
                logger.warning_once(
                    "Attention call cannot fuse Ulysses into the TPU Pallas ring "
                    "kernel (strategy=%s, dtype=%s); running vLLM-Omni's Ulysses "
                    "all-to-all around the ring attention runner instead.",
                    getattr(strategy, "name", None),
                    str(query.dtype),
                )
            return orig_forward_impl(self, query, key, value, attn_metadata)

        setattr(_tpu_attention_forward_impl, _RING_ATTENTION_PATCHED, True)
        Attention._forward_impl = _tpu_attention_forward_impl
    logger.info("Applied TPU patch: Pallas 2D Ring-Ulysses diffusion attention.")
