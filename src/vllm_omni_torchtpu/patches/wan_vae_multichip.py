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
"""TPU runtime patches for multi-chip Wan VAE decode and encode."""

import inspect
from typing import Any

import torch
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)


def apply_wan_vae_multichip_patches() -> None:
    """Apply multi-chip Wan VAE runtime patches."""
    _patch_wan_vae_halo_allgather()
    _patch_distributed_vae_host_metadata_collectives()
    _patch_wan_vae_replicated_encode()


# Keyword-only parameters of vLLM-Omni wan_spatial_shard._halo_exchange_p2p.
_HALO_EXCHANGE_P2P_PARAMS = (
    "rank",
    "world_size",
    "group",
    "top_row_ref",
    "bottom_row_ref",
    "recv_top_buf",
    "recv_bottom_buf",
)


def _patch_wan_vae_halo_allgather() -> None:
    # TODO: Remove once wan_spatial_shard uses collective halo exchange on TPU.
    from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard

    if hasattr(wan_spatial_shard, "_tpu_orig_halo_exchange_p2p") and hasattr(
        wan_spatial_shard, "_tpu_orig_all_gather_along_dim"
    ):
        return

    orig_halo_exchange_p2p = getattr(wan_spatial_shard, "_halo_exchange_p2p", None)
    if orig_halo_exchange_p2p is None:
        raise RuntimeError(
            "vLLM-Omni wan_spatial_shard._halo_exchange_p2p drifted from "
            "0.34.0; update vllm_omni_torchtpu.patches.wan_vae_multichip."
            "_patch_wan_vae_halo_allgather."
        )
    params = tuple(inspect.signature(orig_halo_exchange_p2p).parameters)
    if params != _HALO_EXCHANGE_P2P_PARAMS:
        raise RuntimeError(
            "vLLM-Omni wan_spatial_shard._halo_exchange_p2p drifted from "
            f"0.34.0 (parameters {params}, expected "
            f"{_HALO_EXCHANGE_P2P_PARAMS}); update "
            "vllm_omni_torchtpu.patches.wan_vae_multichip."
            "_patch_wan_vae_halo_allgather."
        )
    orig_all_gather = getattr(wan_spatial_shard, "all_gather_along_dim", None)
    if orig_all_gather is None:
        raise RuntimeError(
            "vLLM-Omni wan_spatial_shard.all_gather_along_dim drifted from "
            "0.34.0; update vllm_omni_torchtpu.patches.wan_vae_multichip."
            "_patch_wan_vae_halo_allgather."
        )
    for attr in ("_rank_world", "_maybe_contiguous_for_shard_gather", "dist"):
        if getattr(wan_spatial_shard, attr, None) is None:
            raise RuntimeError(
                f"vLLM-Omni wan_spatial_shard.{attr} drifted from 0.34.0; "
                "update vllm_omni_torchtpu.patches.wan_vae_multichip."
                "_patch_wan_vae_halo_allgather."
            )

    def _halo_exchange_allgather(
        *,
        rank: int,
        world_size: int,
        group: Any,
        top_row_ref: torch.Tensor,
        bottom_row_ref: torch.Tensor,
        recv_top_buf: torch.Tensor,
        recv_bottom_buf: torch.Tensor,
    ) -> None:
        if world_size <= 1:
            recv_top_buf.zero_()
            recv_bottom_buf.zero_()
            return
        # Upstream narrows both edges by the same halo size from one tensor.
        if top_row_ref.shape != bottom_row_ref.shape:
            raise ValueError(
                "TPU all-gather halo exchange needs equal top and bottom "
                f"edge shapes, got {tuple(top_row_ref.shape)} and "
                f"{tuple(bottom_row_ref.shape)}."
            )
        local_edges = torch.stack([top_row_ref, bottom_row_ref])
        edges = [torch.empty_like(local_edges) for _ in range(world_size)]
        wan_spatial_shard.dist.all_gather(edges, local_edges, group=group)

        if rank > 0:
            # The previous rank's bottom edge is this rank's top halo.
            recv_top_buf.copy_(edges[rank - 1][1])
        else:
            recv_top_buf.zero_()

        if rank < world_size - 1:
            # The next rank's top edge is this rank's bottom halo.
            recv_bottom_buf.copy_(edges[rank + 1][0])
        else:
            recv_bottom_buf.zero_()

    # Copied from wan_spatial_shard.all_gather_along_dim in vllm-omni
    # 0.34.0 because synchronize_tensors(gathered, wait=False) must run
    # between dist.all_gather and the rank != dst early return before
    # non-dst ranks drop gathered.
    def _all_gather_along_dim(
        x: torch.Tensor,
        *,
        group: Any,
        dim: int,
        dst: int | None = None,
    ) -> torch.Tensor:
        rank, world_size = wan_spatial_shard._rank_world(group)
        if world_size <= 1:
            return x
        x = wan_spatial_shard._maybe_contiguous_for_shard_gather(x)
        gathered = [torch.empty_like(x) for _ in range(world_size)]
        wan_spatial_shard.dist.all_gather(gathered, x.contiguous(), group=group)
        # TODO: Remove these syncs (here, in _gather_tensors and in
        # _sync_final_result) once torch_tpu runs a deferred c10d collective
        # even when its outputs are dead on this rank, or once upstream uses
        # dist.gather/broadcast so that non-destination ranks hold no output
        # buffers. Check: drop the sync and run tests/test_wan_vae_halo.py plus
        # the 8-rank TPU VAE decode; it must not hang.
        if dst is not None and x.device.type == "tpu":
            synchronize_tensors(gathered, wait=False)
        if dst is not None and rank != dst:
            return x.new_zeros(0)
        return torch.cat(gathered, dim=dim)

    if not hasattr(wan_spatial_shard, "_tpu_orig_halo_exchange_p2p"):
        wan_spatial_shard._tpu_orig_halo_exchange_p2p = orig_halo_exchange_p2p
        wan_spatial_shard._halo_exchange_p2p = _halo_exchange_allgather
    if not hasattr(wan_spatial_shard, "_tpu_orig_all_gather_along_dim"):
        wan_spatial_shard._tpu_orig_all_gather_along_dim = orig_all_gather
        wan_spatial_shard.all_gather_along_dim = _all_gather_along_dim
    logger.info(
        "Applied TPU patch: collective all-gather halo exchange for Wan VAE "
        "spatial-shard decode."
    )


def _patch_distributed_vae_host_metadata_collectives() -> None:
    # TODO: Remove once ProcessGroupTpu lowers ReduceOp.MAX and integer metadata.
    # Copies and wraps DistributedVaeExecutor methods using _sync_errors and the
    # host _error_group from vLLM-Omni 0.34.0. gather_tensors keeps the
    # all_gather form of 0.32.0rc1; 0.34.0 switched non-HCCL backends to
    # dist.gather.
    from vllm_omni.diffusion.distributed.autoencoders import (
        distributed_vae_executor,
    )

    executor_cls = getattr(distributed_vae_executor, "DistributedVaeExecutor", None)
    if executor_cls is None:
        raise RuntimeError(
            "vLLM-Omni distributed_vae_executor.DistributedVaeExecutor drifted "
            "from 0.34.0; update vllm_omni_torchtpu.patches."
            "wan_vae_multichip._patch_distributed_vae_host_metadata_collectives."
        )
    if hasattr(executor_cls, "_tpu_orig_compute_global_padding_shape"):
        return

    orig_compute = getattr(executor_cls, "_compute_global_padding_shape", None)
    orig_gather = getattr(executor_cls, "gather_tensors", None)
    orig_sync = getattr(executor_cls, "_sync_final_result", None)
    sync_errors = getattr(executor_cls, "_sync_errors", None)
    dist = getattr(distributed_vae_executor, "dist", None)

    if orig_compute is None:
        raise RuntimeError(
            "vLLM-Omni DistributedVaeExecutor._compute_global_padding_shape "
            "drifted from 0.34.0; update vllm_omni_torchtpu.patches."
            "wan_vae_multichip._patch_distributed_vae_host_metadata_collectives."
        )
    if orig_gather is None:
        raise RuntimeError(
            "vLLM-Omni DistributedVaeExecutor.gather_tensors drifted from "
            "0.34.0; update vllm_omni_torchtpu.patches.wan_vae_multichip."
            "_patch_distributed_vae_host_metadata_collectives."
        )
    if orig_sync is None:
        raise RuntimeError(
            "vLLM-Omni DistributedVaeExecutor._sync_final_result drifted from "
            "0.34.0; update vllm_omni_torchtpu.patches.wan_vae_multichip."
            "_patch_distributed_vae_host_metadata_collectives."
        )
    if not callable(sync_errors):
        raise RuntimeError(
            "vLLM-Omni DistributedVaeExecutor._sync_errors drifted from "
            "0.34.0; update vllm_omni_torchtpu.patches.wan_vae_multichip."
            "_patch_distributed_vae_host_metadata_collectives."
        )
    if dist is None:
        raise RuntimeError(
            "vLLM-Omni distributed_vae_executor.dist drifted from 0.34.0; "
            "update vllm_omni_torchtpu.patches.wan_vae_multichip."
            "_patch_distributed_vae_host_metadata_collectives."
        )

    def _compute_global_padding_shape(
        self: Any, local_results: Any, output_ndim: int, device: Any
    ) -> list[int]:
        with self._sync_errors("shape preparation"):
            local_tile_max_dims = [0] * output_ndim
            for _, tile_tensor in local_results:
                for dim_idx, dim_size in enumerate(tile_tensor.shape):
                    local_tile_max_dims[dim_idx] = max(
                        local_tile_max_dims[dim_idx], int(dim_size)
                    )
            local_shape_stat = torch.tensor(
                [len(local_results), *local_tile_max_dims],
                dtype=torch.int64,
                device="cpu",
            )
        dist.all_reduce(local_shape_stat, op=dist.ReduceOp.MAX, group=self._error_group)
        return local_shape_stat.tolist()

    def _gather_tensors(self: Any, tensor: torch.Tensor) -> Any:
        if tensor.is_floating_point():
            with self._sync_errors("gather allocation"):
                gather_list = [torch.empty_like(tensor) for _ in range(self.world_size)]
            dist.all_gather(gather_list, tensor, group=self.group)
            # See the TODO in _all_gather_along_dim for the removal condition.
            if tensor.device.type == "tpu":
                synchronize_tensors(gather_list, wait=False)
            return gather_list if self.rank == 0 else None
        host_tensor = tensor.cpu().contiguous()
        with self._sync_errors("gather allocation"):
            gather_list = [
                torch.empty_like(host_tensor) for _ in range(self.world_size)
            ]
        dist.all_gather(gather_list, host_tensor, group=self._error_group)
        return gather_list if self.rank == 0 else None

    def _sync_final_result(
        self: Any,
        rank0_result: Any,
        output_ndim: int,
        output_device: Any,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        with self._sync_errors("output shape preparation"):
            shape_tensor = torch.zeros((output_ndim,), dtype=torch.int64)
            if self.rank == 0:
                shape_tensor.copy_(
                    torch.tensor(tuple(rank0_result.shape), dtype=torch.int64)
                )
        dist.broadcast(shape_tensor, src=0, group=self._error_group)

        with self._sync_errors("output allocation"):
            if self.rank != 0:
                sync_result = torch.empty(
                    tuple(shape_tensor.tolist()),
                    device=output_device,
                    dtype=output_dtype,
                )
            else:
                sync_result = rank0_result
        dist.broadcast(sync_result, src=0, group=self.group)
        # See the TODO in _all_gather_along_dim for the removal condition.
        if sync_result.device.type == "tpu":
            synchronize_tensors([sync_result], wait=False)
        return sync_result

    executor_cls._tpu_orig_compute_global_padding_shape = orig_compute
    executor_cls._tpu_orig_gather_tensors = orig_gather
    executor_cls._tpu_orig_sync_final_result = orig_sync
    executor_cls._compute_global_padding_shape = _compute_global_padding_shape
    executor_cls.gather_tensors = _gather_tensors
    executor_cls._sync_final_result = _sync_final_result
    logger.info(
        "Applied TPU patch: host (gloo) MAX all_reduce and integer metadata "
        "all_gather/broadcast for distributed tile-parallel VAE."
    )


_WAN_VAE_REPLICATED_ENCODE_PATCHED = "_tpu_wan_vae_replicated_encode_patched"


def _patch_wan_vae_replicated_encode() -> None:
    # TODO: Remove once the distributed Wan VAE encode hang on TPU is
    # understood and fixed (root cause is still open), and auto-enabled decode
    # tiling does not force tiled encode on TPU. There is no env switch
    # anymore; reproducing the hang requires removing the
    # `_patch_wan_vae_replicated_encode()` call.
    from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import (
        DistributedAutoencoderKLWan,
    )

    orig_encode = getattr(DistributedAutoencoderKLWan, "_encode", None)
    if orig_encode is None:
        raise RuntimeError(
            "vLLM-Omni DistributedAutoencoderKLWan._encode drifted from "
            "0.34.0; update vllm_omni_torchtpu.patches.wan_vae_multichip."
            "_patch_wan_vae_replicated_encode."
        )
    if getattr(orig_encode, _WAN_VAE_REPLICATED_ENCODE_PATCHED, False):
        return
    if not callable(
        getattr(DistributedAutoencoderKLWan, "is_distributed_enabled", None)
    ):
        raise RuntimeError(
            "vLLM-Omni DistributedAutoencoderKLWan.is_distributed_enabled "
            "drifted from 0.34.0; update vllm_omni_torchtpu.patches."
            "wan_vae_multichip._patch_wan_vae_replicated_encode."
        )

    def _encode(self: Any, x: torch.Tensor) -> Any:
        prev_use_tiling = getattr(self, "use_tiling", False)
        if self.is_distributed_enabled() and prev_use_tiling:
            self.use_tiling = False
            try:
                return orig_encode(self, x)
            finally:
                self.use_tiling = prev_use_tiling
        return orig_encode(self, x)

    setattr(_encode, _WAN_VAE_REPLICATED_ENCODE_PATCHED, True)
    DistributedAutoencoderKLWan._tpu_orig_encode = orig_encode
    DistributedAutoencoderKLWan._encode = _encode
    logger.info("Applied TPU patch: replicated untiled Wan VAE encode.")
