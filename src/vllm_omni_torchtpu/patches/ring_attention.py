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
"""TPU runtime patches for diffusion ring attention and device-ID group ordering."""

from __future__ import annotations

import functools
from typing import Any, cast

import torch
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_DIFFUSION_INIT_DEVICE_WRAPPED = "_tpu_diffusion_init_device_wrapped"


def _patch_diffusion_worker_init_device() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once vLLM-Omni passes OmniDiffusionConfig (or parallel_config)
    # to a platform worker-init hook before set_device() and
    # initialize_model_parallel() in DiffusionWorker.init_device().
    #
    # Problem: DiffusionWorker.init_device()
    # (vllm_omni/diffusion/worker/diffusion_worker.py) calls
    # current_omni_platform.set_device(self.device) before
    # init_diffusion_worker_vllm_config(vllm_config) and then calls
    # initialize_model_parallel(...) directly. OmniTpuPlatform needs
    # self.od_config.parallel_config.ring_degree before set_device() and
    # initialize_model_parallel() run so it can install device-ID group
    # ordering when ring_degree > 1. WorkerProc._create_worker calls
    # get_diffusion_worker_cls() inside each worker process after
    # DiffusionWorker is defined and before DiffusionWorker.__init__ calls
    # init_device().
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
        if OmniTpuPlatform._diffusion_ring_degree > 1:
            _patch_parallel_state_device_order()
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


_PARALLEL_DEVICE_ORDER_PATCHED = "_tpu_parallel_device_order_patched"
_CACHED_DEVICE_ID_ORDER: tuple[int, list[int], list[int]] | None = None
_ACTIVE_INIT_MP_DEVICE_ORDER: bool | None = None


def _query_local_tpu_device_id() -> int:
    """PJRT device ID of this rank's TPU (falls back to torch_tpu's private name)."""
    tpu_mod = cast(Any, torch).tpu
    attrs = getattr(tpu_mod, "get_local_device_attributes", None) or getattr(
        tpu_mod, "_get_local_device_attributes", None
    )
    if attrs is None:
        raise AttributeError(
            "torch.tpu has neither get_local_device_attributes nor "
            "_get_local_device_attributes"
        )
    return int(attrs()["id"])


def _resolve_device_ids_by_rank(world_size: int) -> tuple[list[int], list[int]] | None:
    global _CACHED_DEVICE_ID_ORDER
    if _CACHED_DEVICE_ID_ORDER is not None and _CACHED_DEVICE_ID_ORDER[0] == world_size:
        return _CACHED_DEVICE_ID_ORDER[1], _CACHED_DEVICE_ID_ORDER[2]

    if world_size <= 1 or not torch.distributed.is_initialized():
        return None

    # Every rank must reach all_gather_object, or the ranks whose query worked
    # wait on it forever, so a local failure is gathered as None and raised
    # below on every rank.
    local_val: int | None = None
    local_exc: Exception | None = None
    try:
        local_val = _query_local_tpu_device_id()
    except Exception as exc:
        local_exc = exc

    from vllm_omni.diffusion.distributed.parallel_state import get_world_group

    gathered: list[int | None] = [None] * world_size
    torch.distributed.all_gather_object(
        gathered, local_val, group=get_world_group().cpu_group
    )
    if any(x is None for x in gathered):
        raise RuntimeError(
            "torch.tpu.get_local_device_attributes() failed on one or more "
            f"ranks (gathered device IDs by rank: {gathered}). Ring attention "
            "(ring_degree > 1) lays out the parallel groups by TPU device ID "
            "and cannot run with rank-ordered groups."
        ) from local_exc
    from vllm_omni_torchtpu.attention import ranks_ordered_by_device_id

    dev_ids = [int(x) for x in gathered if x is not None]
    try:
        ranks_by_dev = ranks_ordered_by_device_id(dev_ids)
    except ValueError as exc:
        raise RuntimeError(
            f"TPU device IDs gathered by rank ({dev_ids}) are not a "
            "permutation of 0..world_size-1. Ring attention (ring_degree > 1) "
            "lays out the parallel groups by TPU device ID and cannot run "
            "with rank-ordered groups."
        ) from exc
    _CACHED_DEVICE_ID_ORDER = (world_size, dev_ids, ranks_by_dev)
    logger.info(
        "Resolved TPU device-ID rank ordering: dev_ids=%s, ranks_by_dev=%s",
        dev_ids,
        ranks_by_dev,
    )
    return dev_ids, ranks_by_dev


def _validate_ascending_c10d_groups(layout: dict[str, Any]) -> None:
    """Ensure c10d all-to-all / group-rank groups stay sorted by global rank."""
    for group_kind, key in (
        ("ulysses", "ulysses_groups"),
        ("tp", "tp_groups"),
        ("pp", "pp_groups"),
    ):
        for group in layout[key]:
            ranks = [int(r) for r in group]
            if ranks != sorted(ranks):
                raise RuntimeError(
                    f"TPU device-ID parallel group ordering produced non-ascending "
                    f"{group_kind} group {ranks} (torch.distributed.new_group "
                    f"sorts ranks); dev_ids={layout['device_ids_by_rank']}, "
                    f"ranks_by_dev={layout['ranks_by_device_id']}."
                )


def _patch_parallel_state_device_order() -> None:
    """Lay out vLLM-Omni parallel groups by PJRT device ID on TPU."""
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once vLLM-Omni supports device-topology-aware
    # parallel group assignment or torch_tpu orders single-host worker ranks by
    # ascending PJRT device ID.
    #
    # Problem: vLLM-Omni's RankGenerator and SequenceParallelGroupCoordinator
    # (vllm_omni/diffusion/distributed/) assign CFG, Ring, and Ulysses groups
    # by global PyTorch rank 0..N-1, whereas single-host TPU workers bind chips
    # whose PJRT device IDs are not ordered 0..N-1 by rank, splitting intra-chip
    # Ulysses pairs or mixing CFG lanes along a device-ordered JAX ring mesh.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.distributed import group_coordinator, parallel_state

    if not getattr(
        parallel_state.RankGenerator.get_ranks, _PARALLEL_DEVICE_ORDER_PATCHED, False
    ):
        orig_get_ranks = parallel_state.RankGenerator.get_ranks

        def _tpu_get_ranks(
            self: Any, token: str, *args: Any, **kwargs: Any
        ) -> list[list[int]]:
            groups = orig_get_ranks(self, token, *args, **kwargs)
            if _ACTIVE_INIT_MP_DEVICE_ORDER is False:
                return groups
            world_size = getattr(self, "world_size", None)
            if world_size is None:
                world_size = sum(len(g) for g in groups)
            resolved = _resolve_device_ids_by_rank(int(world_size))
            if resolved is None:
                return groups
            _, ranks_by_dev = resolved
            return [[ranks_by_dev[int(pos)] for pos in g] for g in groups]

        setattr(_tpu_get_ranks, _PARALLEL_DEVICE_ORDER_PATCHED, True)
        parallel_state.RankGenerator.get_ranks = _tpu_get_ranks

    if not getattr(
        parallel_state._initialize_model_parallel,
        _PARALLEL_DEVICE_ORDER_PATCHED,
        False,
    ):
        orig_init_mp = parallel_state._initialize_model_parallel

        def _tpu_initialize_model_parallel(
            data_parallel_size: int | None = None,
            cfg_parallel_size: int = 1,
            sequence_parallel_size: int | None = None,
            ulysses_degree: int = 1,
            ring_degree: int = 1,
            allgather_degree: int = 1,
            tensor_parallel_size: int = 1,
            pipeline_parallel_size: int = 1,
            fully_shard_degree: int = 1,
            enable_expert_parallel: bool = False,
            use_hsdp: bool = False,
            backend: str | None = None,
        ) -> None:
            global _ACTIVE_INIT_MP_DEVICE_ORDER
            use_device_order = ring_degree > 1
            if not use_device_order:
                prev_active = _ACTIVE_INIT_MP_DEVICE_ORDER
                _ACTIVE_INIT_MP_DEVICE_ORDER = False
                try:
                    orig_init_mp(
                        data_parallel_size=data_parallel_size,
                        cfg_parallel_size=cfg_parallel_size,
                        sequence_parallel_size=sequence_parallel_size,
                        ulysses_degree=ulysses_degree,
                        ring_degree=ring_degree,
                        allgather_degree=allgather_degree,
                        tensor_parallel_size=tensor_parallel_size,
                        pipeline_parallel_size=pipeline_parallel_size,
                        fully_shard_degree=fully_shard_degree,
                        enable_expert_parallel=enable_expert_parallel,
                        use_hsdp=use_hsdp,
                        backend=backend,
                    )
                finally:
                    _ACTIVE_INIT_MP_DEVICE_ORDER = prev_active
                return

            expected_sp = ring_degree * ulysses_degree * allgather_degree
            layout: dict[str, Any] | None = None
            if allgather_degree == 1 and (
                sequence_parallel_size is None or sequence_parallel_size == expected_sp
            ):
                world_size = (
                    torch.distributed.get_world_size()
                    if torch.distributed.is_initialized()
                    else 1
                )
                resolved = _resolve_device_ids_by_rank(world_size)
                if resolved is not None:
                    from vllm_omni_torchtpu.attention import (
                        compute_device_id_group_layout,
                        validate_ring_cfg_lanes,
                    )

                    dev_ids, _ = resolved
                    dp_arg = (
                        1
                        if (use_hsdp and data_parallel_size is None)
                        else data_parallel_size
                    )
                    non_dp = (
                        tensor_parallel_size
                        * expected_sp
                        * pipeline_parallel_size
                        * cfg_parallel_size
                    )
                    if (
                        non_dp > 0
                        and world_size % non_dp == 0
                        and (dp_arg is None or dp_arg * non_dp == world_size)
                    ):
                        layout = compute_device_id_group_layout(
                            dev_ids,
                            cfg_size=cfg_parallel_size,
                            ring_size=ring_degree,
                            uly_size=ulysses_degree,
                            tp_size=tensor_parallel_size,
                            pp_size=pipeline_parallel_size,
                            dp_size=dp_arg,
                        )
                        if ring_degree > 1:
                            _validate_ascending_c10d_groups(layout)
                            outer_size = max(
                                1, world_size // (ring_degree * ulysses_degree)
                            )
                            validate_ring_cfg_lanes(
                                cfg_groups=layout["cfg_groups"],
                                ring_groups=layout["ring_groups"],
                                cfg_lane_by_rank=layout["cfg_lane_by_rank"],
                                device_ids_by_rank=dev_ids,
                                mesh_device_ids=list(range(world_size)),
                                outer_size=outer_size,
                                ring_size=ring_degree,
                                uly_size=ulysses_degree,
                            )

            prev_active = _ACTIVE_INIT_MP_DEVICE_ORDER
            _ACTIVE_INIT_MP_DEVICE_ORDER = True
            try:
                orig_init_mp(
                    data_parallel_size=data_parallel_size,
                    cfg_parallel_size=cfg_parallel_size,
                    sequence_parallel_size=sequence_parallel_size,
                    ulysses_degree=ulysses_degree,
                    ring_degree=ring_degree,
                    allgather_degree=allgather_degree,
                    tensor_parallel_size=tensor_parallel_size,
                    pipeline_parallel_size=pipeline_parallel_size,
                    fully_shard_degree=fully_shard_degree,
                    enable_expert_parallel=enable_expert_parallel,
                    use_hsdp=use_hsdp,
                    backend=backend,
                )
            finally:
                _ACTIVE_INIT_MP_DEVICE_ORDER = prev_active

            if layout is not None:
                from vllm_omni_torchtpu.attention import set_ring_cfg_validation_state

                set_ring_cfg_validation_state(layout)

        setattr(_tpu_initialize_model_parallel, _PARALLEL_DEVICE_ORDER_PATCHED, True)
        parallel_state._initialize_model_parallel = _tpu_initialize_model_parallel

    if not getattr(
        parallel_state.destroy_model_parallel, _PARALLEL_DEVICE_ORDER_PATCHED, False
    ):
        orig_destroy_mp = parallel_state.destroy_model_parallel

        def _tpu_destroy_model_parallel() -> None:
            global _CACHED_DEVICE_ID_ORDER
            from vllm_omni_torchtpu.attention import clear_ring_cfg_validation_state

            _CACHED_DEVICE_ID_ORDER = None
            clear_ring_cfg_validation_state()
            orig_destroy_mp()

        setattr(_tpu_destroy_model_parallel, _PARALLEL_DEVICE_ORDER_PATCHED, True)
        parallel_state.destroy_model_parallel = _tpu_destroy_model_parallel

    # With ring_degree > 1 the cfg/dp groups can list ranks out of ascending
    # order (e.g. [6, 4]) while torch.distributed.new_group sorts them. In
    # vLLM-Omni's GroupCoordinator every src/dst argument is mapped through
    # self.ranks and all_reduce/barrier do not depend on member order, so only
    # all_gather and gather return data in sorted c10d order; both are reordered
    # below. test_group_coordinator_methods_are_audited_for_reorder fails when
    # upstream adds a method that has not been audited.
    if not getattr(
        group_coordinator.GroupCoordinator.all_gather,
        _PARALLEL_DEVICE_ORDER_PATCHED,
        False,
    ):
        orig_all_gather = group_coordinator.GroupCoordinator.all_gather

        def _tpu_all_gather(
            self: Any,
            input_: torch.Tensor,
            dim: int = 0,
            separate_tensors: bool = False,
            group: Any | None = None,
        ) -> torch.Tensor | list[torch.Tensor]:
            is_own_group = group is None or group is getattr(self, "device_group", None)
            ranks = list(getattr(self, "ranks", []))
            if is_own_group and len(ranks) > 1 and ranks != sorted(ranks):
                sorted_ranks = sorted(ranks)
                order = [sorted_ranks.index(r) for r in ranks]
                chunks = orig_all_gather(
                    self, input_, dim=dim, separate_tensors=True, group=group
                )
                reordered = [chunks[i] for i in order]
                if separate_tensors:
                    return reordered
                if dim < 0:
                    dim += input_.dim()
                return torch.cat(reordered, dim=dim)
            return orig_all_gather(
                self,
                input_,
                dim=dim,
                separate_tensors=separate_tensors,
                group=group,
            )

        setattr(_tpu_all_gather, _PARALLEL_DEVICE_ORDER_PATCHED, True)
        group_coordinator.GroupCoordinator.all_gather = _tpu_all_gather

    if not getattr(
        group_coordinator.GroupCoordinator.gather,
        _PARALLEL_DEVICE_ORDER_PATCHED,
        False,
    ):
        orig_gather = group_coordinator.GroupCoordinator.gather

        def _tpu_gather(
            self: Any,
            input_: torch.Tensor,
            dst: int = 0,
            dim: int = -1,
        ) -> torch.Tensor | None:
            ranks = list(getattr(self, "ranks", []))
            if len(ranks) > 1 and ranks != sorted(ranks):
                out = orig_gather(self, input_, dst=dst, dim=dim)
                if out is None:
                    return None
                norm_dim = dim + input_.dim() if dim < 0 else dim
                chunk_size = input_.size(norm_dim)
                if chunk_size == 0:
                    return out
                sorted_ranks = sorted(ranks)
                order = [sorted_ranks.index(r) for r in ranks]
                chunks = out.split(chunk_size, dim=norm_dim)
                return torch.cat([chunks[i] for i in order], dim=norm_dim)
            return orig_gather(self, input_, dst=dst, dim=dim)

        setattr(_tpu_gather, _PARALLEL_DEVICE_ORDER_PATCHED, True)
        group_coordinator.GroupCoordinator.gather = _tpu_gather

    if not getattr(
        group_coordinator.SequenceParallelGroupCoordinator.__init__,
        _PARALLEL_DEVICE_ORDER_PATCHED,
        False,
    ):
        orig_sp_init = group_coordinator.SequenceParallelGroupCoordinator.__init__

        def _tpu_sp_init(
            self: Any,
            group_ranks: list[list[int]],
            local_rank: int,
            torch_distributed_backend: Any,
            **kwargs: Any,
        ) -> None:
            orig_sp_init(
                self,
                group_ranks=group_ranks,
                local_rank=local_rank,
                torch_distributed_backend=torch_distributed_backend,
                **kwargs,
            )
            if _ACTIVE_INIT_MP_DEVICE_ORDER is False:
                return
            ranks = list(getattr(self, "ranks", []))
            uly_w = int(getattr(self, "ulysses_world_size", 1))
            ring_w = int(getattr(self, "ring_world_size", 1))
            ag_w = int(getattr(self, "allgather_world_size", 1))
            if ring_w <= 1:
                return
            if (
                len(ranks) > 1
                and ag_w == 1
                and uly_w * ring_w == len(ranks)
                and self.rank in ranks
            ):
                pos = ranks.index(self.rank)
                u_idx = pos % uly_w
                r_idx = pos // uly_w
                self.ulysses_ranks = ranks[r_idx * uly_w : (r_idx + 1) * uly_w]
                self.ring_ranks = ranks[u_idx::uly_w]
                self.ulysses_rank = u_idx
                self.ring_rank = r_idx

        setattr(_tpu_sp_init, _PARALLEL_DEVICE_ORDER_PATCHED, True)
        group_coordinator.SequenceParallelGroupCoordinator.__init__ = _tpu_sp_init

    logger.info("Applied TPU patch: PJRT device-ID ordering for Omni parallel groups.")
