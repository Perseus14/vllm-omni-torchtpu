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
"""TPU platform plugin for vllm-omni."""

import os
from collections.abc import Sequence
from typing import Any

import torch
from torch_tpu._internal.utils import hardware
from vllm.logger import init_logger
from vllm_omni.platforms.interface import OmniPlatform, OmniPlatformEnum
from vllm_torchtpu.env_override import set_libtpu_flag_default
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

from vllm_omni_torchtpu.patches import (
    _patch_dit_compile,
    apply_omni_tpu_patches,
    dit_compile_gate_open,
    omni_compile_mode,
    set_compile_cache_tag,
)

logger = init_logger(__name__)

_RANK_ASSIGNMENT_TAG = "tpu-rank-assignment-v1:"
_PALLAS_SOURCES_TAG = "tpu-pallas-sources-v1:"
_COMPILER_FLAGS_TAG = "tpu-compiler-v2:"


def _pallas_source_files() -> list[str]:
    """Sources of the Pallas kernels and custom ops the DiT forward calls."""
    import glob

    import vllm_torchtpu

    omni_pkg = os.path.dirname(os.path.abspath(__file__))
    core_pkg = os.path.dirname(os.path.abspath(vllm_torchtpu.__file__))
    files = glob.glob(os.path.join(omni_pkg, "kernels", "diffusion_attention", "*.py"))
    files += [
        os.path.join(omni_pkg, "rope.py"),
        os.path.join(omni_pkg, "attention.py"),
        os.path.join(
            core_pkg, "layers", "adapter", "custom_ops", "optimization_barrier_op.py"
        ),
    ]
    return sorted(set(files))


def _pallas_sources_tag() -> str:
    import hashlib

    import vllm_torchtpu

    omni_pkg = os.path.dirname(os.path.abspath(__file__))
    core_pkg = os.path.dirname(os.path.abspath(vllm_torchtpu.__file__))
    digest = hashlib.sha256()
    for path in _pallas_source_files():
        abs_path = os.path.abspath(path)
        if abs_path.startswith(core_pkg + os.sep):
            rel = os.path.relpath(abs_path, core_pkg)
        else:
            rel = os.path.relpath(abs_path, omni_pkg)
        digest.update(rel.encode() + b"\0")
        with open(path, "rb") as f:
            digest.update(f.read())
        digest.update(b"\0")
    return _PALLAS_SOURCES_TAG + digest.hexdigest()


def _rank_assignment_tag(world_size: int) -> str:
    import hashlib

    assignment: list[int] = []
    rank = os.environ.get("RANK", "")
    try:
        import torch.distributed as dist
        from torch_tpu._internal.distributed.device_mesh import get_device_assignment

        assignment = list(get_device_assignment())
        if dist.is_initialized():
            rank = str(dist.get_rank())
    except ImportError as e:  # torch_tpu without device_mesh
        logger.debug("No torch_tpu device assignment for the cache key: %s", e)
    fields = [
        str(world_size),
        rank,
        os.environ.get("LOCAL_RANK", ""),
        os.environ.get("TPU_VISIBLE_CHIPS", ""),
        os.environ.get("TPU_PROCESS_BOUNDS", ""),
        os.environ.get("TPU_CHIPS_PER_PROCESS_BOUNDS", ""),
        ",".join(str(d) for d in assignment),
    ]
    digest = hashlib.sha256("\0".join(fields).encode()).hexdigest()[:16]
    return f"{_RANK_ASSIGNMENT_TAG}{world_size}:{digest}"


def _compiler_flags_tag() -> str:
    import hashlib
    import json
    from importlib import metadata as importlib_metadata

    from vllm_torchtpu.compilation.tpu_compiler import _NATIVE_TPU_COMPILE_ENV_VARS
    from vllm_torchtpu.tpu_info import get_libtpu_cache_key

    # TODO: Call a shared toolchain-hash helper from vllm_torchtpu once core
    # exposes the toolchain half of compute_tpu_compilation_hash, so these
    # factors cannot drift from core's list.
    # The compiler builds and the native flags read when torch_tpu compiles a
    # graph (the same factors the LLM compile hash uses), plus the chip and
    # topology; persisted executables built under other values are stale.
    factors: dict[str, Any] = {
        "torch_tpu": importlib_metadata.version("torch-tpu"),
        "jax": importlib_metadata.version("jax"),
        "jaxlib": importlib_metadata.version("jaxlib"),
        "libtpu": get_libtpu_cache_key(),
        "native_env": {name: os.getenv(name) for name in _NATIVE_TPU_COMPILE_ENV_VARS},
        "tpu_device_name": hardware.get_tpu_device_name(),
        "torch_tpu_topology": os.environ.get("TORCH_TPU_TOPOLOGY", ""),
    }
    payload = json.dumps(factors, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
    return _COMPILER_FLAGS_TAG + digest


_BASE_TPU_RUNTIME_METRICS_PORT = 8431

# Multi-worker PjRt and torch.distributed bootstrap variables that must never
# leak across stage subprocess spawns.
_DISTRIBUTED_BOOTSTRAP_ENV_VARS: tuple[str, ...] = (
    "LOCAL_RANK",
    "LOCAL_WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "RANK",
    "TORCH_TPU_SLICEBUILDER_ADDRESSES",
    "TORCH_TPU_TOPOLOGY",
    "WORLD_SIZE",
)

# Complete set of TPU and distributed environment variables snapshotted before
# mutating os.environ for a stage subprocess spawn and restored afterward.
_MANAGED_SPAWN_ENV_VARS: tuple[str, ...] = (
    *_DISTRIBUTED_BOOTSTRAP_ENV_VARS,
    "ALLOW_MULTIPLE_LIBTPU_LOAD",
    "DEBUG_TPU_LOCAL_RANK_OFFSET",
    "TORCH_TPU_XPROF_SESSION_ID",
    "TPU_RUNTIME_METRICS_PORTS",
    "TPU_VISIBLE_CHIPS",
    "TPU_VISIBLE_DEVICES",
)


def _parse_single_chip_id(token: str, raw_devices: str | int) -> int:
    """Validate and parse one comma-delimited TPU chip ID token."""
    if not token:
        raise ValueError(
            f"Invalid TPU visible devices specification: {raw_devices!r}. "
            "Empty chip ID entry is not allowed."
        )
    try:
        chip_id = int(token)
    except ValueError as exc:
        raise ValueError(
            f"Invalid TPU visible devices specification: {raw_devices!r}. "
            f"Chip ID {token!r} is not an integer."
        ) from exc
    if chip_id < 0:
        raise ValueError(
            f"Invalid TPU visible devices specification: {raw_devices!r}. "
            f"Chip ID {chip_id} must be non-negative."
        )
    return chip_id


def _parse_visible_chip_ids(devices: str | int | None) -> list[int]:
    """Parse comma-separated non-negative TPU chip IDs for stage pinning.

    Args:
        devices: Comma-separated chip IDs (e.g. ``"0"`` or ``"2,3"``), a single
            non-negative integer chip ID, or ``None``/whitespace-only string.

    Returns:
        Ordered list of unique non-negative physical TPU chip IDs, or ``[]``
        when ``devices`` is ``None`` or empty.

    Raises:
        ValueError: If ``devices`` is a boolean or contains empty, non-integer,
            negative, duplicate, non-contiguous, or unaligned multi-chip IDs.
    """
    if isinstance(devices, bool):
        raise ValueError(
            f"Invalid TPU visible devices specification: {devices!r}. "
            "Expected comma-separated non-negative integer chip IDs."
        )
    if devices is None:
        return []
    raw = str(devices).strip()
    if not raw:
        return []

    chip_ids: list[int] = []
    seen: set[int] = set()
    for part in raw.split(","):
        chip_id = _parse_single_chip_id(part.strip(), devices)
        if chip_id in seen:
            raise ValueError(
                f"Invalid TPU visible devices specification: {devices!r}. "
                f"Duplicate chip ID {chip_id} is not allowed."
            )
        seen.add(chip_id)
        chip_ids.append(chip_id)
    if len(chip_ids) > 1 and not _are_chip_ids_contiguous(chip_ids):
        raise ValueError(
            f"Invalid TPU visible devices specification: {devices!r}. "
            "Multi-chip TPU stages require contiguous ascending chip IDs "
            "(e.g. '0,1' or '2,3')."
        )
    # torch_tpu picks the stage topology from the chip count alone, so only
    # slices aligned to their size are known to match the physical mesh.
    if len(chip_ids) > 1 and chip_ids[0] % len(chip_ids) != 0:
        raise ValueError(
            f"Invalid TPU visible devices specification: {devices!r}. "
            f"A {len(chip_ids)}-chip TPU stage must start at a multiple of "
            f"{len(chip_ids)} (e.g. '0,1,2,3' or '4,5,6,7')."
        )
    return chip_ids


def _format_chip_id_list(chip_ids: Sequence[int]) -> str:
    """Format physical TPU chip IDs as a canonical comma-separated string."""
    return ",".join(str(chip_id) for chip_id in chip_ids)


def _format_runtime_metrics_ports(chip_ids: Sequence[int]) -> str:
    """Assign disjoint libtpu Runtime Metric Service ports per physical chip.

    When TPU_RUNTIME_METRICS_PORTS is unset, libtpu queries GCE TPU VM metadata
    (8431,8432,...) and indexes by local slice rank, causing independent stages
    on the same host to collide on local rank 0's port 8431.

    Each chip gets port 8431 + chip_id. This assumes host-local chip IDs and
    that ports 8431-8438 are free on an 8-chip host.
    """
    return ",".join(
        str(_BASE_TPU_RUNTIME_METRICS_PORT + chip_id) for chip_id in chip_ids
    )


def _are_chip_ids_contiguous(chip_ids: Sequence[int]) -> bool:
    """Return True when chip_ids form a contiguous ascending integer slice."""
    return list(chip_ids) == list(range(chip_ids[0], chip_ids[0] + len(chip_ids)))


class OmniTpuPlatform(OmniPlatform, TpuPlatform):
    """TPU implementation of OmniPlatform.

    Inherits all TPU implementations from vLLM's TpuPlatform and implements
    Omni-specific interfaces from OmniPlatform.
    """

    _omni_enum = OmniPlatformEnum.OOT

    # Diffusion worker world size recorded by set_device (see dist_backend).
    _worker_world_size: int = 1
    # Diffusion worker ring attention degree recorded before set_device.
    _diffusion_ring_degree: int = 1
    _saved_spawn_env: dict[str, str | None] | None = None

    @property
    def dist_backend(self) -> str:
        return TpuPlatform.get_worker_distributed_backend(
            world_size=self._worker_world_size
        )

    def __init__(self) -> None:
        super().__init__()
        apply_omni_tpu_patches()

    @classmethod
    def get_diffusion_attn_backend_cls(
        cls,
        selected_backend: str | None,
        head_size: int,
        allow_trtllm_default: bool = False,
    ) -> str:
        from vllm_omni_torchtpu.attention import uses_tpu_flash_diffusion_backend
        from vllm_omni_torchtpu.patches import apply_omni_model_specific_patches

        apply_omni_model_specific_patches()
        if uses_tpu_flash_diffusion_backend(selected_backend):
            backend = "vllm_omni_torchtpu.attention.TpuFlashAttentionBackend"
        else:
            backend = "vllm_omni_torchtpu.attention.TpuSDPABackend"
        logger.info_once(
            "Using %s for diffusion attention (requested: %s).",
            backend,
            selected_backend,
        )
        return backend

    @classmethod
    def supports_torch_inductor(cls) -> bool:
        # vLLM-Omni's DiT compile gate. Open only with VLLM_OMNI_COMPILE
        # set and only for DiffusionModelRunner's generic DiT compile, which
        # patches route to the torch_tpu "tpu" backend (see
        # patches.dit_compile_gate_open for the other callers kept off).
        return dit_compile_gate_open()

    @classmethod
    def supports_diffusion_dense_flash_attention(cls) -> bool:
        return False

    @classmethod
    def get_profiler_cls(cls) -> str:
        return "vllm_omni_torchtpu.profiler.TpuOmniTorchProfilerWrapper"

    @classmethod
    def supports_float64(cls) -> bool:
        return False

    @classmethod
    def supports_cpu_offload(cls) -> bool:
        return False

    @classmethod
    def supports_talker_mtp_graph_capture(cls) -> bool:
        return False

    @classmethod
    def get_diffusion_worker_cls(cls) -> str:
        from vllm_omni_torchtpu.patches.ring_attention import (
            _patch_diffusion_worker_init_device,
        )

        worker_cls: str = super().get_diffusion_worker_cls()
        _patch_diffusion_worker_init_device()
        return worker_cls

    @classmethod
    def apply_diffusion_model_patches(
        cls, model: torch.nn.Module, od_config: Any
    ) -> None:
        # Runs once per pipeline after vLLM-Omni builds it (registry
        # initialize_model), like ROCm's AITER GroupNorm swap.
        from vllm_omni_torchtpu.patches.vae_group_norm import install_vae_group_norm

        install_vae_group_norm(model)

    @classmethod
    def set_device_control_env_var(cls, devices: str | int | None) -> None:
        """Configure TPU device-isolation env vars before spawning a stage.

        Args:
            devices: Comma-separated physical TPU chip IDs (e.g. ``"0"`` or
                ``"2,3"``), a single integer chip ID, or ``None``/``""`` to
                clear visible chips.

        Raises:
            ValueError: If ``devices`` contains invalid, duplicate,
                non-contiguous, or unaligned multi-chip IDs, or chip IDs that
                this host does not have.
        """
        # Restore first: scoped_spawn_device_env calls this from its `finally`
        # with the parent's own value, which may not pass stage validation.
        if cls._is_parent_spawn_env_restore(devices):
            cls._restore_spawn_env()
            return
        # Snapshot before parsing: the caller still makes its closing call when
        # the pin fails validation, and that call needs a snapshot to be read
        # as a restore instead of a new pin of the parent's value.
        cls._save_spawn_env_if_needed()
        chip_ids = _parse_visible_chip_ids(devices)
        cls._check_chip_ids_on_host(chip_ids, devices)

        cls._clear_distributed_bootstrap_env()
        if not chip_ids:
            cls._clear_visible_chips_env()
            return

        cls._configure_stage_runtime_env(chip_ids)
        if len(chip_ids) == 1:
            cls._pin_single_chip_env(chip_ids[0])
        else:
            cls._pin_multi_chip_env(chip_ids)

    @classmethod
    def unset_device_control_env_var(cls) -> None:
        """Restore parent TPU env vars after spawning a stage subprocess."""
        if cls._saved_spawn_env is None:
            os.environ.pop(cls.device_control_env_var, None)
            return
        cls._restore_spawn_env()

    @classmethod
    def _check_chip_ids_on_host(
        cls, chip_ids: Sequence[int], devices: str | int | None
    ) -> None:
        """Reject stage chip IDs that this host does not have.

        Stage ``devices`` index physical chips. v7x exposes two PjRt devices
        per chip, so a 4-chip host has PjRt devices 0-7 but only chips 0-3. A
        host with no TPU chips skips the check; the multi-chip bootstrap or
        the stage's device init reports that case.
        """
        num_chips = cls.device_count()
        if num_chips <= 0:
            return
        missing = [chip_id for chip_id in chip_ids if chip_id >= num_chips]
        if missing:
            raise ValueError(
                f"Invalid TPU visible devices specification: {devices!r}. "
                f"Chip IDs {missing} do not exist on this host, which has "
                f"{num_chips} TPU chips (0-{num_chips - 1}). Stage devices are "
                "physical chip IDs, not PjRt device IDs."
            )

    @classmethod
    def _is_parent_spawn_env_restore(cls, devices: str | int | None) -> bool:
        """Return True when scoped_spawn_device_env restores pre-set parent chips.

        scoped_spawn_device_env holds spawn_device_lock and follows every stage
        pin with exactly one closing call, which clears _saved_spawn_env. A
        stage pin therefore never sees a snapshot, even when the stage and the
        parent use the same chips, so a match with the saved value identifies
        the closing call.
        """
        if cls._saved_spawn_env is None or not isinstance(devices, str):
            return False
        saved_chips = cls._saved_spawn_env.get(cls.device_control_env_var)
        return saved_chips is not None and devices == saved_chips

    @classmethod
    def _save_spawn_env_if_needed(cls) -> None:
        """Snapshot parent TPU env vars once before mutating os.environ."""
        if cls._saved_spawn_env is not None:
            return
        snapshot = dict(os.environ)
        cls._saved_spawn_env = {
            key: snapshot.get(key) for key in _MANAGED_SPAWN_ENV_VARS
        }

    @classmethod
    def _restore_spawn_env(cls) -> None:
        """Restore os.environ from _saved_spawn_env and clear the snapshot."""
        saved = cls._saved_spawn_env
        cls._saved_spawn_env = None
        if saved is None:
            return
        for key, previous in saved.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous

    @staticmethod
    def _clear_distributed_bootstrap_env() -> None:
        """Clear inherited multi-worker PjRt and torch.distributed env vars."""
        for key in _DISTRIBUTED_BOOTSTRAP_ENV_VARS:
            os.environ.pop(key, None)

    @classmethod
    def _clear_visible_chips_env(cls) -> None:
        """Unset TPU chip visibility, metrics ports, and rank-binding env vars.

        libtpu and torch_tpu read an empty value the same as an unset one, so
        the vars are removed instead of set to "".
        """
        for key in (
            cls.device_control_env_var,
            "TPU_VISIBLE_DEVICES",
            "TPU_RUNTIME_METRICS_PORTS",
            "DEBUG_TPU_LOCAL_RANK_OFFSET",
        ):
            os.environ.pop(key, None)

    @classmethod
    def _configure_stage_runtime_env(cls, chip_ids: Sequence[int]) -> None:
        """Set common libtpu isolation env vars shared by 1-chip and TP stages."""
        os.environ[cls.device_control_env_var] = _format_chip_id_list(chip_ids)
        os.environ["ALLOW_MULTIPLE_LIBTPU_LOAD"] = "1"
        os.environ["TPU_RUNTIME_METRICS_PORTS"] = _format_runtime_metrics_ports(
            chip_ids
        )

    @staticmethod
    def _pin_single_chip_env(chip_id: int) -> None:
        """Pin a single-worker stage to one physical TPU chip."""
        os.environ["TPU_VISIBLE_DEVICES"] = str(chip_id)
        os.environ.pop("DEBUG_TPU_LOCAL_RANK_OFFSET", None)

    @classmethod
    def _pin_multi_chip_env(cls, chip_ids: Sequence[int]) -> None:
        """Pin a multi-worker LLM stage to a contiguous TPU chip slice.

        StageRuntime._prepare_stage_plans() builds VllmConfig for all stages
        sequentially in the parent orchestrator before spawning any stage
        EngineCoreProc, so earlier stages' bootstrap env vars in os.environ are
        overwritten by later stages. Re-running _prepare_singlehost_tpu_env at
        spawn time gives this multi-chip stage fresh MASTER_PORT,
        TORCH_TPU_SLICEBUILDER_ADDRESSES, and TORCH_TPU_TOPOLOGY without
        initializing libtpu or opening VFIO devices in the parent. On a host
        with no TPU chips this raises instead of spawning a stage with no
        bootstrap env.
        """
        # Never set TPU_VISIBLE_DEVICES to a multi-chip list: torch_tpu falls
        # back to LOCAL_RANK when TPU_VISIBLE_DEVICES is not a single integer,
        # and TPUWorker.init_device offsets LOCAL_RANK by
        # DEBUG_TPU_LOCAL_RANK_OFFSET.
        os.environ.pop("TPU_VISIBLE_DEVICES", None)
        os.environ["DEBUG_TPU_LOCAL_RANK_OFFSET"] = str(chip_ids[0])
        cls._prepare_singlehost_tpu_env(len(chip_ids))

    @classmethod
    def set_device(cls, device: torch.device | int) -> None:
        world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
        if world_size > 1:
            cls._worker_world_size = world_size
            chips = os.environ.get("TPU_VISIBLE_CHIPS")
            if chips and [int(c) for c in chips.split(",")] != list(range(world_size)):
                # Diffusion workers do not read DEBUG_TPU_LOCAL_RANK_OFFSET, so
                # fail here instead of binding chips that another stage owns.
                raise ValueError(
                    f"Diffusion stage is pinned to TPU_VISIBLE_CHIPS={chips}, but "
                    f"its {world_size} ranks bind chips 0-{world_size - 1} by "
                    "local rank. Multi-rank diffusion stages on other chips (e.g. "
                    "in multi-stage pipelines) are not supported on TPU yet."
                )
            cls._set_shared_slicebuilder_addresses(world_size)
            if cls._diffusion_ring_degree <= 1:
                cls._offload_dense_all_to_all()
            else:
                logger.info(
                    "Skipping SparseCore dense all-to-all offload default "
                    "because ring_degree=%d > 1.",
                    cls._diffusion_ring_degree,
                )
        elif not torch.distributed.is_initialized():
            # vLLM-Omni's init_distributed_environment calls set_device again
            # after init_process_group, once building the worker's VllmConfig
            # has popped WORLD_SIZE; keep the multi-rank size recorded then.
            cls._worker_world_size = 1
        cls._prepare_singlehost_tpu_env(world_size)
        torch.accelerator.set_device_index(0)
        _ = torch.empty(1, device=torch.device("tpu"))
        torch.accelerator.synchronize()
        if omni_compile_mode() != "0":
            # The diffusion worker calls set_device before load_model.
            _patch_dit_compile()
            cls.configure_diffusion_compile_cache(cls._worker_world_size)

    @classmethod
    def configure_diffusion_compile_cache(cls, world_size: int | None = None) -> None:
        """Scope the persistent torch.compile cache key of this worker.

        torch_tpu persists XLA executables in AOTAutogradCache, whose key sees
        neither the device assignment behind collectives, the opaque Pallas
        kernel sources, nor the XLA/libtpu flags: a stale hit can hang (a
        multi-rank launch loading single-rank executables) or ignore new
        flags. Only with VLLM_OMNI_COMPILE set; idempotent. When
        called from ``set_device`` before distributed init, the rank tag
        encodes ``world_size`` and ``RANK`` (if set), which still separates
        single-rank from multi-rank executables; a later call replaces each
        entry with its updated value.
        """
        if omni_compile_mode() == "0":
            return
        if world_size is None:
            world_size = cls._worker_world_size
        if world_size > 1:
            set_compile_cache_tag(
                _rank_assignment_tag(world_size), prefix=_RANK_ASSIGNMENT_TAG
            )
        set_compile_cache_tag(_pallas_sources_tag(), prefix=_PALLAS_SOURCES_TAG)
        set_compile_cache_tag(_compiler_flags_tag(), prefix=_COMPILER_FLAGS_TAG)

    @staticmethod
    def _offload_dense_all_to_all() -> None:
        """Run dense all-to-alls on SparseCore in multi-rank diffusion workers.

        Ulysses sequence parallelism moves q, k, v and the attention output
        through dense all-to-alls in every transformer block. By default XLA
        runs them on the TensorCore, which waits for them. Callers skip this
        default when ``ring_degree > 1``, where SparseCore dense all-to-all
        offload slows down Pallas ring attention steps.
        """
        # TODO: Remove once libtpu enables the SparseCore dense all-to-all offload by
        # default without regressing Pallas ring attention collectives. This sets
        # os.environ after torch_tpu is imported, but it still takes effect because
        # libtpu reads LIBTPU_INIT_ARGS when the PjRt client is created on the first
        # device allocation, the same pre-PjRt window that
        # _set_shared_slicebuilder_addresses relies on.
        set_libtpu_flag_default(
            "--xla_tpu_enable_sparse_core_collective_offload_dense_all_to_all", "true"
        )

    @staticmethod
    def _set_shared_slicebuilder_addresses(world_size: int) -> None:
        """Give every diffusion worker the same PjRt slicebuilder addresses.

        Root cause: vLLM-Omni spawns diffusion workers with no platform hook
        in the parent, so each worker reaches ``_prepare_singlehost_tpu_env``
        without TORCH_TPU_SLICEBUILDER_ADDRESSES and picks its own random
        ports. torch_tpu needs one identical list on every rank, otherwise
        the slice bootstrap never completes. The workers already share
        MASTER_PORT (DiffusionWorker exports od_config.master_port), so the
        list is derived from it, and ``_patch_diffusion_master_port_range``
        settles the full ``master_port..master_port + world_size`` block before
        workers spawn.

        An inherited list is replaced even when its size matches: in
        multi-stage pipelines it is an LLM stage's list (built in the
        orchestrator process), and sharing it hangs that stage's workers.
        """
        # TODO: Remove once vLLM-Omni calls a platform hook in the parent before
        # spawning diffusion workers, so every rank inherits one address list, or
        # torch_tpu allows more than one addressable device per process.
        base_port = int(os.environ["MASTER_PORT"])
        os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] = ",".join(
            f"localhost:{base_port + 1 + i}" for i in range(world_size)
        )

    @classmethod
    def get_torch_device(cls, _local_rank: int | None = None) -> torch.device:
        return torch.device("tpu")

    @classmethod
    def get_device_count(cls) -> int:
        return cls.device_count()

    @classmethod
    def get_device_version(cls) -> str | None:
        return None

    @classmethod
    def synchronize(cls, device: torch.device | int | None = None) -> None:
        torch.accelerator.synchronize(device)

    @classmethod
    def empty_cache(cls) -> None:
        pass

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        hbm = hardware.get_hbm_bytes_per_device()
        if hbm is not None:
            return hbm
        raise ValueError(
            "Could not determine HBM memory for attached TPU device: "
            f"{hardware.get_tpu_device_name()}"
        )

    @classmethod
    def get_free_memory(cls, device: torch.device | None = None) -> int:
        free, _ = torch.accelerator.get_memory_info(device)
        return free

    @classmethod
    def get_device_memory(
        cls,
        device: torch.device | None = None,
    ) -> tuple[int, int]:
        return torch.accelerator.get_memory_info(device)

    @classmethod
    def max_memory_reserved(cls, device: torch.device | None = None) -> int:
        return torch.accelerator.max_memory_reserved(device)

    @classmethod
    def max_memory_allocated(cls, device: torch.device | None = None) -> int:
        return torch.accelerator.max_memory_allocated(device)

    @classmethod
    def reset_peak_memory_stats(cls, device: torch.device | None = None) -> None:
        torch.accelerator.reset_peak_memory_stats(device)

    @classmethod
    def get_omni_ar_worker_cls(cls) -> str:
        return "vllm_omni_torchtpu.worker.tpu_ar_worker.TPUARWorker"

    @classmethod
    def get_omni_generation_worker_cls(cls) -> str:
        return "vllm_torchtpu.worker.tpu_worker.TPUWorker"

    @classmethod
    def get_default_stage_config_path(cls) -> str:
        return "vllm_omni/deploy"
