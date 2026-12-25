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
"""TPU runtime patches for vLLM-Omni models.

vLLM-Omni diffusion workers run in separate worker processes spawned by
vLLM-Omni's DiffusionEngine rather than through TPUWorker's worker_init /
model_load lifecycle stages, so OmniTpuPlatform applies the diffusion patches
itself: apply_omni_tpu_patches() when the platform is constructed, and
apply_omni_model_specific_patches() at attention backend selection
(get_diffusion_attn_backend_cls). Patches that must run in the engine process
before startup warmup also run from the vllm_omni.general_plugins entry point
(apply_omni_general_plugin_patches).

Larger patches live in their own submodule of this package:
- Process-wide library patches named by what they patch, applied from
  apply_omni_tpu_patches(); see safetensors_load.py.
"""

import contextvars
import dataclasses
import functools
import os
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from functools import cache as run_once
from typing import Any, cast

import torch
from vllm_torchtpu.envs import env_with_choices
from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu.patches.ltx2 import apply_ltx2_patches
from vllm_omni_torchtpu.patches.qwen2_5_vl_vision_window import (
    _patch_qwen2_5_vl_vision_window_attention,
)
from vllm_omni_torchtpu.patches.qwen_image import (
    _patch_qwen_image_cpu_timesteps,
    _patch_qwen_image_mask_once,
)
from vllm_omni_torchtpu.patches.ring_attention import _patch_ring_attention
from vllm_omni_torchtpu.patches.safetensors_load import (
    patch_safetensors_load_file_tpu_device,
)
from vllm_omni_torchtpu.patches.ulysses import (
    _patch_ulysses_inference_all_to_all_4d,
)
from vllm_omni_torchtpu.patches.wan_ffn_megakernel import patch_wan_ffn_megakernel
from vllm_omni_torchtpu.patches.wan_host_schedule import (
    ENV as _HOST_SCHEDULE_ENV,
)
from vllm_omni_torchtpu.patches.wan_host_schedule import (
    apply_wan_host_schedule_patch,
)
from vllm_omni_torchtpu.patches.wan_norm_adaln import (
    patch_wan_norm_adaln,
)
from vllm_omni_torchtpu.patches.wan_output_path import (
    apply_wan_output_path_engine_patch,
    apply_wan_output_path_patch,
)
from vllm_omni_torchtpu.patches.wan_vae_conv_pad import (
    apply_wan_vae_conv_pad_patch,
)
from vllm_omni_torchtpu.patches.wan_vae_multichip import (
    apply_wan_vae_multichip_patches,
)
from vllm_omni_torchtpu.patches.wan_vae_tile_merge import (
    apply_wan_vae_tile_merge_patches,
)
from vllm_omni_torchtpu.patches.wan_vae_whole import (
    apply_wan_vae_whole_patches,
)

logger = init_logger(__name__)

# Opt-in DiT torch.compile with the torch_tpu "tpu" dynamo backend:
# "0" (default, eager), "regional" (each repeated block) or "full" (whole DiT).
OMNI_COMPILE_ENV = "VLLM_OMNI_COMPILE"
SPMD_SAFE_CACHE_TAG = "spmd-safe-regions-v1"
# DiTs whose repeated blocks issue the same TPU ops and collectives, in the
# same order and with the same shapes, on every TP or sequence-parallel rank.
# Matched by class name; tests/test_dit_compile.py pins these names (and
# the _EXTRA_REPEATED_BLOCKS below) against the real vLLM-Omni classes.
_SPMD_SAFE_DIT_CLASSES = frozenset(
    {
        "Flux2Transformer2DModel",
        "FluxTransformer2DModel",
        "QwenImageTransformer2DModel",
        "WanTransformer3DModel",
    }
)
# Repeated block classes omitted from upstream _repeated_blocks lists.
# TODO(vllm-omni#11702): remove once the vllm-omni
# pin lists FluxSingleTransformerBlock in FluxTransformer2DModel._repeated_blocks.
_EXTRA_REPEATED_BLOCKS: dict[str, tuple[str, ...]] = {
    "FluxTransformer2DModel": ("FluxSingleTransformerBlock",),
}
# Dynamo recompile budget per compiled DiT block while VLLM_OMNI_COMPILE is
# set. Each new prompt length (text sequence length) is one more static-shape
# compile of the blocks: ~19.5 s once, versus ~0.64 s more per denoising step
# if that length runs eager, so a compile pays for itself after ~30 steps at
# that length (about one request). Dynamo's default of 8 lengths is too few for
# a server that sees varied prompts; 64 caps the worst-case compile time at
# ~21 min (64 x 19.5 s). Canonical split shards (_patch_sp_split_clone_shard)
# keep every sequence-parallel rank's compile/eager decisions identical at any
# limit, so this is a cost choice only.
_DIT_RECOMPILE_LIMIT = 64


def omni_compile_mode() -> str:
    """The VLLM_OMNI_COMPILE mode: "0", "regional" or "full"."""
    mode = env_with_choices(
        OMNI_COMPILE_ENV,
        "0",
        ["0", "regional", "full"],
        case_sensitive=False,
    )()
    return (mode or "0").lower()


def _raise_dynamo_recompile_limit() -> None:
    # Raise Dynamo's recompile budget to _DIT_RECOMPILE_LIMIT; never lowers a
    # larger limit the user set.
    import torch._dynamo.config as dynamo_config

    limit = max(dynamo_config.recompile_limit, _DIT_RECOMPILE_LIMIT)
    dynamo_config.recompile_limit = limit
    if dynamo_config.accumulated_recompile_limit < limit:
        dynamo_config.accumulated_recompile_limit = limit


def set_compile_cache_tag(tag: str, prefix: str | None = None) -> None:
    """Add ``tag`` to torch.compiler.config.cache_key_tag ('|'-joined).

    Idempotent. With ``prefix``, entries starting with it are replaced, so a
    second call with updated inputs keeps one entry per kind.
    """
    import torch.compiler.config as compiler_config

    existing = [t for t in str(compiler_config.cache_key_tag or "").split("|") if t]
    if prefix is not None:
        existing = [t for t in existing if t == tag or not t.startswith(prefix)]
    if tag not in existing:
        existing.append(tag)
    compiler_config.cache_key_tag = "|".join(existing)


# The DiffusionModelRunner whose load_model is running in this context.
_dit_compile_runner: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "vllm_omni_torchtpu_dit_compile_runner", default=None
)


def dit_compile_gate_open() -> bool:
    """Whether OmniTpuPlatform.supports_torch_inductor() reports True.

    vLLM-Omni uses supports_torch_inductor() as its DiT compile gate
    (DiffusionModelRunner.load_model), but VoxCPM2 and the Qwen3-TTS code
    predictor also read it and then torch.compile with Inductor, which TPU
    cannot run. The gate is therefore open only while a DiffusionModelRunner
    loads a pipeline that takes the generic _compile_transformer path (which
    _patch_dit_compile routes to the "tpu" backend), and only with
    VLLM_OMNI_COMPILE set.
    """
    runner = _dit_compile_runner.get()
    pipeline = getattr(runner, "pipeline", None) if runner is not None else None
    if pipeline is None:
        return False
    if omni_compile_mode() == "0":
        return False
    if hasattr(pipeline, "setup_compile"):
        # Pipeline-specific setup_compile() compiles with Inductor options.
        logger.warning_once(
            "%s is set, but %s compiles through its own setup_compile(); "
            "keeping it eager on TPU.",
            OMNI_COMPILE_ENV,
            type(pipeline).__name__,
        )
        return False
    return True


def _patch_dit_compile() -> None:
    # -------------------------------------------------------------------------
    # Opt-in (VLLM_OMNI_COMPILE=regional|full, Omni enforce_eager=False).
    #
    # DiffusionModelRunner._compile_transformer builds its torch.compile kwargs
    # locally with no backend (Inductor) and dynamic=od_config.
    # diffusion_compile_dynamic (default True). The torch_tpu dynamo backend
    # "tpu" compiles static shapes only, so on TPU the DiT is compiled with
    # backend="tpu", dynamic=False instead. load_model is wrapped to scope
    # dit_compile_gate_open() (OmniTpuPlatform.supports_torch_inductor) to the
    # DiT compile decision.
    # Upstream work on platform-selected compile backends: open vllm-omni#7580.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.worker.diffusion_model_runner import (
        DiffusionModelRunner,
    )

    if hasattr(DiffusionModelRunner, "_tpu_orig_compile_transformer"):
        return
    DiffusionModelRunner._tpu_orig_compile_transformer = (
        DiffusionModelRunner._compile_transformer
    )
    orig_load_model = DiffusionModelRunner.load_model

    @functools.wraps(orig_load_model)
    def _load_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        token = _dit_compile_runner.set(self)
        try:
            return orig_load_model(self, *args, **kwargs)
        finally:
            _dit_compile_runner.reset(token)

    def _compile_transformer(self: Any, attr_name: str) -> None:
        tpu_compile_transformer(self, attr_name)

    DiffusionModelRunner.load_model = _load_model
    DiffusionModelRunner._compile_transformer = _compile_transformer
    logger.info(
        "Applied TPU patch: DiT torch.compile with backend='tpu' (%s=%s).",
        OMNI_COMPILE_ENV,
        omni_compile_mode(),
    )


def tpu_compile_transformer(runner: Any, attr_name: str) -> None:
    """DiffusionModelRunner._compile_transformer for the torch_tpu backend."""
    from vllm_omni.diffusion.worker.diffusion_model_runner import regionally_compile

    model = getattr(runner.pipeline, attr_name, None)
    if model is None or getattr(model, "_tpu_shared_blocks_compiled", False):
        return
    mode = omni_compile_mode()
    if mode == "0":
        return
    upstream_granularity = getattr(
        runner.od_config, "diffusion_compile_granularity", mode
    )
    if upstream_granularity != mode:
        logger.info(
            "%s=%s overrides diffusion_compile_granularity=%s on TPU.",
            OMNI_COMPILE_ENV,
            mode,
            upstream_granularity,
        )
    _register_tpu_dynamo_backend()
    _build_dit_ops_eagerly()
    _raise_dynamo_recompile_limit()
    import torch.compiler.config as compiler_config

    # The torch_tpu backend compiles static shapes only (dynamic=False).
    compile_kwargs: dict[str, Any] = {"backend": "tpu", "dynamic": False}
    spmd_regions: list[tuple[torch.nn.Module, str, bool, Any]] = []
    orig_cache_key_tag = compiler_config.cache_key_tag
    had_repeated_blocks = "_repeated_blocks" in model.__dict__
    orig_repeated_blocks = model.__dict__.get("_repeated_blocks")
    try:
        if mode == "full":
            model.compile(**compile_kwargs)
            compiled_model = model
        else:
            _ensure_extra_repeated_blocks(model)
            _wrap_spmd_safe_regions(model, spmd_regions)
            compiled_model = regionally_compile(model, **compile_kwargs)
            _feed_offset0_inputs(spmd_regions)
            _patch_sp_split_clone_shard()
        setattr(runner.pipeline, attr_name, compiled_model)
    except Exception as e:
        _unwrap_regions(spmd_regions)
        if had_repeated_blocks:
            cast(Any, model)._repeated_blocks = orig_repeated_blocks
        else:
            model.__dict__.pop("_repeated_blocks", None)
        compiler_config.cache_key_tag = orig_cache_key_tag
        logger.warning(
            "TPU %s torch.compile setup for %s failed: %s. Continuing with the "
            "uncompiled model.",
            mode,
            attr_name,
            e,
        )
        return
    logger.info(
        "Model runner: %s configured for lazy %s torch.compile (backend='tpu', "
        "dynamic=False, spmd_safe regions=%d).",
        attr_name,
        mode,
        len(spmd_regions),
    )


def _register_tpu_dynamo_backend() -> None:
    try:
        # Registers the "tpu" dynamo backend (torch_tpu/_internal/compile).
        import torch_tpu._internal.compile  # noqa: F401
    except ImportError as e:
        logger.warning("Could not import torch_tpu._internal.compile: %s", e)


def _build_dit_ops_eagerly() -> None:
    # Build the Pallas custom ops the DiT patches call before the first
    # compiled forward: building one while Dynamo traces is a graph break.
    from vllm_omni_torchtpu.attention import _flash_attention_op
    from vllm_omni_torchtpu.rope import _qk_norm_rope_op

    for build in (_optimization_barrier_op, _qk_norm_rope_op, _flash_attention_op):
        try:
            build()
        except Exception as e:
            logger.warning("Could not prebuild %s: %s", build.__name__, e)


def _ensure_extra_repeated_blocks(model: torch.nn.Module) -> None:
    extras = _EXTRA_REPEATED_BLOCKS.get(type(model).__name__)
    if not extras:
        return
    current = list(getattr(model, "_repeated_blocks", None) or ())
    if not current:
        return
    missing = [name for name in extras if name not in current]
    if missing:
        cast(Any, model)._repeated_blocks = [*current, *missing]


def _region_forward_attr(block: torch.nn.Module) -> str:
    # regionally_compile compiles _omni_original_forward when a HookRegistry
    # wraps forward, else forward.
    if getattr(block, "_omni_original_forward", None) is not None:
        return "_omni_original_forward"
    return "forward"


def _wrap_spmd_safe_regions(
    model: torch.nn.Module,
    out: list[tuple[torch.nn.Module, str, bool, Any]] | None = None,
) -> list[tuple[torch.nn.Module, str, bool, Any]]:
    """Wrap each repeated block's forward in torch_tpu's spmd_safe.

    Returns (block, attribute, had instance attribute, original) entries.
    """
    wrapped = out if out is not None else []
    model_cls = type(model).__name__
    if model_cls not in _SPMD_SAFE_DIT_CLASSES:
        return wrapped
    repeated_blocks = set(getattr(model, "_repeated_blocks", None) or ())
    if not repeated_blocks:
        return wrapped
    from torch_tpu._internal.distributed.spmd_util import spmd_safe

    # The region annotation is not part of the compile cache key; keep
    # persisted executables of the two region policies apart.
    set_compile_cache_tag(SPMD_SAFE_CACHE_TAG)
    for _, block in model.named_modules():
        if type(block).__name__ not in repeated_blocks:
            continue
        attr = _region_forward_attr(block)
        had_instance_attr = attr in block.__dict__
        orig = getattr(block, attr)
        wrapped_fn = spmd_safe(orig)
        wrapped.append((block, attr, had_instance_attr, orig))
        _set_region_forward(block, attr, wrapped_fn)
    return wrapped


def _set_region_forward(block: torch.nn.Module, attr: str, fn: Any) -> None:
    old = getattr(block, attr)
    setattr(block, attr, fn)
    if attr != "_omni_original_forward":
        return
    # Hooks such as MagCache keep their own reference to the original
    # callable; regionally_compile retargets those that match it.
    registry = getattr(block, "_hook_registry", None)
    for hook in getattr(registry, "_hooks", {}).values():
        fn_ref = getattr(hook, "fn_ref", None)
        if fn_ref is not None and fn_ref.original_forward is old:
            fn_ref.original_forward = fn


def _unwrap_regions(regions: list[tuple[torch.nn.Module, str, bool, Any]]) -> None:
    for block, attr, had_instance_attr, orig in reversed(regions):
        if had_instance_attr:
            _set_region_forward(block, attr, orig)
        else:
            block.__dict__.pop(attr, None)


def _offset0(x: Any) -> Any:
    if isinstance(x, torch.Tensor) and x.storage_offset() != 0:
        return x.clone(memory_format=torch.contiguous_format)
    return x


def _offset0_inputs(fn: Any) -> Any:
    """Call ``fn`` with tensors that start at storage offset 0.

    vLLM-Omni's sequence-parallel split hook hands Wan rank-dependent
    ``Tensor.chunk`` views (storage offset ``rank * shard numel`` on ranks
    1..sp-1), and torch_tpu keys compiled executables on input storage
    offsets. Fresh copies let every rank run the same block program.
    """
    from torch.utils import _pytree

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        args, kwargs = _pytree.tree_map(_offset0, (args, kwargs))
        return fn(*args, **kwargs)

    return wrapper


def _feed_offset0_inputs(regions: list[tuple[torch.nn.Module, str, bool, Any]]) -> None:
    # Outside the compiled callable: Dynamo guards on the caller's tensors.
    for block, attr, _, _ in regions:
        _set_region_forward(block, attr, _offset0_inputs(getattr(block, attr)))


_SP_SPLIT_CLONE_PATCHED = "_tpu_sp_split_clone_shard_patched"


# TODO(vllm-omni#11701): Remove once the vllm-omni pin lets the platform ask the
# split hook for contiguous shards (OmniPlatform.supports_strided_sp_shards).
def _patch_sp_split_clone_shard() -> None:
    """Clone each sequence-parallel shard once, at the split hook.

    vLLM-Omni's split hook hands each rank a ``Tensor.chunk`` view: storage
    offset ``rank * shard numel`` on ranks 1..sp-1, and on rank 0 offset 0
    but the full tensor's batch stride. torch_tpu keys compiled executables on
    storage offsets and Dynamo guards on strides, so with views rank 0 takes
    an extra specialization per prompt length and the ranks stop making the
    same compile or eager-fallback decisions. Installed for regional DiT
    compile only: every ``SequenceParallelInput`` is split with
    ``clone_shard=True``, so the hook copies each shard (hidden states, RoPE
    tables split on output, ``modulate_index``) once per forward and every
    compiled block sees canonical tensors.
    """
    from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelInput
    from vllm_omni.diffusion.hooks.sequence_parallel import SequenceParallelSplitHook

    orig = SequenceParallelSplitHook._prepare_sp_input
    if getattr(orig, _SP_SPLIT_CLONE_PATCHED, False):
        return

    @functools.wraps(orig)
    def _prepare_sp_input(
        self: Any, x: torch.Tensor, sp_input: Any, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        if isinstance(sp_input, SequenceParallelInput) and not sp_input.clone_shard:
            sp_input = dataclasses.replace(sp_input, clone_shard=True)
        return orig(self, x, sp_input, *args, **kwargs)

    setattr(_prepare_sp_input, _SP_SPLIT_CLONE_PATCHED, True)
    cast(Any, SequenceParallelSplitHook)._prepare_sp_input = _prepare_sp_input
    logger.info(
        "Applied TPU patch: clone sequence-parallel shards at the split hook "
        "for regional DiT compile."
    )


_optimization_barrier: Any = None


def _optimization_barrier_op() -> Any:
    # Not functools.cache: Dynamo ignores that wrapper and re-traces the op
    # builder inside compiled DiT forwards (a graph break). After the first
    # eager call, Dynamo reads the built op from this global.
    global _optimization_barrier
    if _optimization_barrier is None:
        from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
            optimization_barrier_op,
        )

        _optimization_barrier = optimization_barrier_op()
    return _optimization_barrier


@run_once
def apply_omni_tpu_patches() -> None:
    """Apply TPU patches needed before any model is built or loaded."""

    # -------------------------------------------------------------------------
    # Upstream torch_tpu Root Cause Tracking:
    # 1. Lazy execution attributes failure to sync point: In PyTorch/XLA
    #    and torch_tpu, forward passes are queued lazily in the computation
    #    graph. diffusion_worker emits COMPUTE_DONE prematurely before the TPU
    #    hardware finishes execution. When the async output background loop
    #    triggers host synchronization (.cpu()), it blocks on multi-step diffusion
    #    graph execution and initial compilation.
    # 2. Recompilation storms & JIT compile latency: Initial JIT/AOT
    #    compilation and weight distribution for large diffusion models (e.g.
    #    Wan 14B) take >600s, exceeding vLLM-Omni's default 600s timeout.
    #
    # REMOVAL / FIX CONDITION:
    # This patch can be removed/reduced once:
    # 1. OmniTpuPlatform.record_device_event() implements hardware
    #    synchronization (torch.accelerator.synchronize()) to ensure execution
    #    completes before COMPUTE_DONE.
    # 2. AOT compilation caching stabilizes startup compile times.
    # -------------------------------------------------------------------------

    os.environ.setdefault("VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT", "1800.0")
    logger.info("Applied TPU patch: extended VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT to 1800s.")
    apply_wan_output_path_engine_patch()

    # Before any weight load; see safetensors_load.py.
    patch_safetensors_load_file_tpu_device()
    _patch_diffusion_master_port_range()


@run_once
def apply_omni_model_specific_patches() -> None:
    """Apply model-specific runtime patches."""
    _patch_diffusion_ipc_cpu_pack()
    _patch_qwen_image_rope_txt_freqs_clone()
    _patch_wan_pair_swap_rope()
    _patch_wan_ffn_gelu_fence()
    _patch_diffusion_worker_d2h_stream()
    _patch_diffusion_startup_warmup_sync()
    _patch_diffusion_output_wait_device_ready()
    _patch_diffusion_master_port_range()
    _patch_wan_fused_qk_norm_rope()
    _patch_wan_fresh_timestep()
    _patch_sdpa_fallback_dispatch()
    _patch_qwen_image_mask_once()
    _patch_qwen_image_cpu_timesteps()
    _patch_qwen2_5_vl_vision_window_attention()
    _patch_ltx2_vocoder_cpu_init()
    apply_ltx2_patches()
    _patch_ulysses_inference_all_to_all_4d()
    apply_wan_vae_multichip_patches()
    _patch_ring_attention()
    apply_wan_output_path_patch()
    apply_wan_vae_conv_pad_patch()
    apply_wan_host_schedule_patch()
    apply_wan_vae_tile_merge_patches()
    apply_wan_vae_whole_patches()
    # Install norm1/block-boundary forward before FFN's outer wrapper so
    # _mk_ffn_block_forward runs first and installs _norm3_forward/_ffn_forward.
    patch_wan_norm_adaln()
    patch_wan_ffn_megakernel()


def apply_omni_general_plugin_patches() -> None:
    """Apply the patches that must be in place before a diffusion engine starts.

    Run from the vllm_omni.general_plugins entry point in every vLLM-Omni
    process (see register_omni_general_plugins). Each patch is idempotent, and
    apply_omni_model_specific_patches() applies them again.
    """
    _patch_diffusion_startup_warmup_sync()
    _patch_diffusion_output_wait_device_ready()
    _patch_diffusion_master_port_range()


def apply_omni_ar_model_patches(
    architectures: Sequence[str] | None = None, *, enforce_eager: bool = False
) -> bool:
    """Apply model-specific TPU patches for autoregressive Omni stages.

    Args:
        architectures: Architecture names, or ``None`` to skip patching.
        enforce_eager: Whether to skip ``torch.compile`` inside patched modules.

    Returns:
        ``True`` if a patch was newly installed, ``False`` otherwise.
    """
    from vllm_omni_torchtpu.patches.qwen3omni_thinker import (
        maybe_patch_qwen3_omni_thinker,
    )

    return maybe_patch_qwen3_omni_thinker(architectures, enforce_eager=enforce_eager)


def precompile_omni_ar_encoders(
    model: Any,
    max_encoder_tokens: int,
    *,
    multimodal_config: Any = None,
    timed: Callable[[str], AbstractContextManager[Any]] | None = None,
) -> None:
    """Precompile reachable static multimodal encoder buckets for AR stages.

    Args:
        model: Loaded stage model (wrapped stage-0 or standalone thinker).
        max_encoder_tokens: Per-step encoder token budget for bucket sizing.
        multimodal_config: Optional ``MultiModalConfig`` (``None`` assumes enabled).
        timed: Optional timer context factory (``None`` disables timing).
    """
    from vllm_omni_torchtpu.patches.qwen3omni_thinker import (
        maybe_precompile_qwen3_omni_audio_encoder,
    )

    if (
        multimodal_config is None
        or multimodal_config.get_limit_per_prompt("audio") != 0
    ):
        maybe_precompile_qwen3_omni_audio_encoder(
            model, max_encoder_tokens, timed=timed
        )


def _patch_diffusion_ipc_cpu_pack() -> None:
    # -------------------------------------------------------------------------
    # Upstream torch_tpu Root Cause Tracking:
    # 1. Pickling a device tensor aborts process: In torch_tpu, calling
    #    pickle.dumps on a device tensor hits
    #    ABSL_CHECK(tensor.storage().allocator() == nullptr) in
    #    csrc/eager/tensor_to_buffer.cc:260-261, terminating the worker process
    #    with SIGABRT (exit code 134) with no Python traceback.
    # 2. libtpu per-process lockfile prevents cross-process init:
    #    Holding TPU tensors across process boundaries causes the CPU-only
    #    orchestrator process to trigger PJRT backend initialization during
    #    unpickling, colliding with the worker on /tmp/libtpu_lockfile.
    #
    # REMOVAL / FIX CONDITION:
    # This patch can be removed once torch_tpu supports safe inter-process tensor
    # serialization / proxy unpickling without triggering PJRT initialization
    # in host processes that do not own TPU hardware.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion import ipc

    orig_pack_tensor = ipc._pack_tensor_if_large

    def _safe_pack_tensor_if_large(val: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        return orig_pack_tensor(val.cpu(), *args, **kwargs)

    ipc._pack_tensor_if_large = _safe_pack_tensor_if_large
    logger.info("Applied TPU patch: safe CPU serialization for diffusion IPC tensors.")


def _patch_qwen_image_rope_txt_freqs_clone() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once torch_tpu supports torch.real/torch.imag
    # inside torch.inference_mode() on a complex tensor created outside it.
    #
    # Qwen-Image RoPE modules return txt_freqs as a slice of pos_freqs, which
    # is created outside inference mode. The attention blocks take
    # torch.real/torch.imag of that slice inside inference mode, which fails
    # on TPU with "RuntimeError: Cannot set version_counter for inference
    # tensor". vid_freqs comes from torch.cat inside inference mode and is not
    # affected. Cloning txt_freqs once per transformer forward gives the
    # attention blocks an inference tensor of the same values.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.models.qwen_image import qwen_image_transformer

    for rope_cls in (
        qwen_image_transformer.QwenEmbedRope,
        qwen_image_transformer.QwenEmbedLayer3DRope,
    ):
        rope_cls.forward = _clone_txt_freqs(rope_cls.forward)
    logger.info("Applied TPU patch: Qwen-Image RoPE txt_freqs clone.")


def _clone_txt_freqs(forward: Any) -> Any:
    def _forward(self: Any, *args: Any, **kwargs: Any):
        vid_freqs, txt_freqs = forward(self, *args, **kwargs)
        return vid_freqs, txt_freqs.clone()

    return _forward


def _patch_wan_pair_swap_rope() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once torch_tpu lowers size-2 minor unflatten/stack
    # without relayouts. vLLM-Omni's CustomOp.register_oot (>= 0.33) is not used
    # because its registry is keyed by exact class: RotaryEmbeddingWanS2V would
    # need its own registration, while this class patch covers it through
    # super().forward.
    #
    # RotaryEmbeddingWan.forward_native (the CustomOp path non-CUDA platforms
    # take) rotates interleaved pairs via unflatten(-1, (-1, 2)) / stack(-1).
    # torch_tpu lowers the size-2 minor dimension to sequence-minor layouts
    # plus strided relayout copies around every q/k rotation, costing ~7 ms
    # per Wan2.2-A14B layer at 480p on v7x (~9% of the layer).
    # The replacement computes the same rotation on the (..., head_dim)
    # layout with an exact signed pair-swap matmul (see omni/rope.py). It is
    # installed on the class because CustomOp binds _forward_method at init
    # and the rotary op is constructed before the attention layer that
    # triggers these patches.
    #
    # Complex sliced views crash on TPU under inference mode, which rules
    # out the complex-number RoPE form.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.layers.rope import RotaryEmbeddingWan

    from vllm_omni_torchtpu.rope import rotary_embedding_wan_forward

    RotaryEmbeddingWan.forward = rotary_embedding_wan_forward
    logger.info("Applied TPU patch: pair-swap matmul RotaryEmbeddingWan.")


def _patch_wan_ffn_gelu_fence() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once XLA stops duplicating the elementwise producer
    # into the matmul operand fusion here, or torch_tpu exposes a fusion fence.
    #
    # XLA fuses the Wan FFN up-projection's bias add and tanh-GELU into the
    # operand fusion of the down-projection matmul, so the GELU of the
    # (tokens, 13824) activation is recomputed for every output tile of the
    # down-projection instead of once. torch_tpu has no way to stop a
    # producer fusion. An XLA optimization barrier on the GELU output (an
    # identity that fusion passes cannot see through) makes XLA materialize
    # it once, in bf16, which is also the value eager PyTorch produces.
    # Measured on v7x, Wan2.2-I2V-A14B: 72.72 -> 71.39 ms per block at
    # 32,760 tokens on one core; 0.939 -> 0.927 s/step end to end at
    # 480x832x81 on 8 cores (CFG 2 x Ulysses 4).
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        ColumnParallelGELU,
    )

    orig_forward = getattr(
        ColumnParallelGELU, "_tpu_orig_forward", ColumnParallelGELU.forward
    )
    ColumnParallelGELU._tpu_orig_forward = orig_forward

    def _fenced_gelu_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
        return _optimization_barrier_op()(orig_forward(self, x))

    ColumnParallelGELU.forward = _fenced_gelu_forward
    logger.info("Applied TPU patch: fusion fence after Wan FFN GELU.")


_D2H_STREAM_PATCHED = "_tpu_d2h_stream_patched"


def _patch_diffusion_worker_d2h_stream() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once vLLM-Omni creates the D2H stream of
    # WorkerProc._async_output_loop (vllm_omni/diffusion/worker/diffusion_worker.py)
    # on the current device index instead of
    # torch.device(torch.accelerator.current_accelerator().type, self.gpu_id).
    #
    # Problem: WorkerProc._async_output_loop creates its D2H stream on device
    #   index self.gpu_id. On TPU, OmniTpuPlatform.set_device selects device
    #   index 0 in every worker process, so a worker with gpu_id >= 1 asks for
    #   a stream on a device index that its process did not select.
    # Fix: run the loop with a proxy as self whose gpu_id is the current
    #   device index; other attribute reads and writes go to the worker.
    # Effect: the output thread of a worker with gpu_id >= 1 gets its stream
    #   instead of failing at startup.
    # Scope: the proxy is live for the whole output-thread lifetime, not only
    #   while the stream is created. Only attribute reads/writes are
    #   forwarded, so identity/type checks on self inside the loop would see
    #   the proxy (the upstream loop does none).
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.worker.diffusion_worker import WorkerProc

    orig_async_output_loop = WorkerProc._async_output_loop
    if getattr(orig_async_output_loop, _D2H_STREAM_PATCHED, False):
        return

    def _tpu_async_output_loop(self: Any) -> None:
        orig_async_output_loop(_CurrentDeviceWorkerProxy(self))

    setattr(_tpu_async_output_loop, _D2H_STREAM_PATCHED, True)
    WorkerProc._async_output_loop = _tpu_async_output_loop
    logger.info("Applied TPU patch: diffusion D2H stream on the current device.")


class _CurrentDeviceWorkerProxy:
    """Forward attribute access to a worker, reporting the current device as
    ``gpu_id``."""

    def __init__(self, worker: Any) -> None:
        object.__setattr__(self, "_worker", worker)

    def __getattr__(self, name: str) -> Any:
        if name == "gpu_id":
            return torch.accelerator.current_device_index()
        return getattr(self._worker, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._worker, name, value)


_WARMUP_SYNC_PATCHED = "_tpu_warmup_sync_patched"


# TODO(vllm-omni#11771): Remove once vLLM-Omni synchronizes every worker at
# the end of its startup warmup (e.g. self.collective_rpc("synchronize_device")
# after _dummy_run in DiffusionEngine.run_startup_warmup; still missing in
# 0.34.0): https://github.com/vllm-project/vllm-omni/issues/11771
# The earlier upstream fix, vllm-omni#9462, closed unmerged.
def _patch_diffusion_startup_warmup_sync() -> None:
    """Synchronize every worker's device after vLLM-Omni's diffusion startup warmup.

    Root cause: ``DiffusionEngine._dummy_run`` (startup warmup) drops its output
    without a host sync. Under torch_tpu DEFER_AND_FUSE the warmup's tail ops
    (VAE decode) stay pending in torch_tpu's process-global deferred-op queue and
    are materialized together with the first real request, which then gets cut
    into different fused programs than later identical requests (those start
    from an empty queue because the previous output's ``.cpu()`` flushed it).
    The first request after startup therefore differs numerically from later
    same-seed requests.

    The sync goes through ``DiffusionEngine.collective_rpc``, so it reaches the
    workers of both the uniproc and the mp executor. The patch is installed
    from the vllm_omni.general_plugins entry point, which runs in the process
    that builds the engine.
    """
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine

    orig_run_startup_warmup = DiffusionEngine.run_startup_warmup
    if getattr(orig_run_startup_warmup, _WARMUP_SYNC_PATCHED, False):
        return

    def _synced_run_startup_warmup(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = orig_run_startup_warmup(self, *args, **kwargs)
        self.collective_rpc("synchronize_device")
        return result

    setattr(_synced_run_startup_warmup, _WARMUP_SYNC_PATCHED, True)
    DiffusionEngine.run_startup_warmup = _synced_run_startup_warmup
    logger.info("Applied TPU patch: device sync after diffusion startup warmup.")


_WAIT_DEVICE_READY_PATCHED = "_tpu_wait_device_ready_patched"


def _patch_diffusion_output_wait_device_ready() -> None:
    # -------------------------------------------------------------------------
    # TODO(vllm-omni#11718): Remove once vLLM-Omni skips record_stream when
    # record_device_event() returns None (the output was synchronized), or
    # torch_tpu implements aten::record_stream.
    # Upstream fix: https://github.com/vllm-project/vllm-omni/pull/11718
    #
    # Problem: Since vLLM-Omni 0.34.0, the in-process (UNI) executor calls
    #   DiffusionOutput._record_device_ready() after each execute
    #   (diffusion/executor/uniproc_executor.py), and DiffusionEngine calls
    #   _wait_device_ready() before yielding the output
    #   (diffusion/diffusion_engine.py). _wait_device_ready() calls
    #   tensor.record_stream(...) on every device tensor of the output
    #   (diffusion/data.py), which raises "operator 'aten::record_stream' is
    #   not implemented for TPU" and fails every single-device diffusion
    #   request.
    # Fix: drop TPU tensors from _ready_tensors before the original runs.
    #   OmniTpuPlatform.record_device_event() returns None, so
    #   _record_device_ready() has already synchronized the device: the output
    #   is complete and no other stream can still be using its storage.
    # Effect: UNI-executor diffusion requests (the single-chip default) return
    #   their output on TPU. Non-TPU tensors keep upstream behavior.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.data import DiffusionOutput

    orig_wait_device_ready = DiffusionOutput._wait_device_ready
    if getattr(orig_wait_device_ready, _WAIT_DEVICE_READY_PATCHED, False):
        return

    def _tpu_wait_device_ready(self: Any) -> None:
        ready = self._ready_tensors
        if any(t.device.type == "tpu" for t in ready):
            self._ready_tensors = tuple(t for t in ready if t.device.type != "tpu")
        orig_wait_device_ready(self)

    setattr(_tpu_wait_device_ready, _WAIT_DEVICE_READY_PATCHED, True)
    DiffusionOutput._wait_device_ready = _tpu_wait_device_ready
    logger.info(
        "Applied TPU patch: no record_stream on TPU tensors in "
        "DiffusionOutput._wait_device_ready."
    )


_MASTER_PORT_RANGE_PATCHED = "_tpu_master_port_range_patched"


def _diffusion_world_size(od_config: Any) -> int:
    """Resolve the diffusion worker count before __post_init__ normalizes it."""
    from collections.abc import Mapping

    from vllm_omni.diffusion.data import DiffusionParallelConfig

    if od_config.num_gpus is not None:
        return int(od_config.num_gpus)
    parallel_config = od_config.parallel_config
    if isinstance(parallel_config, DiffusionParallelConfig):
        return int(parallel_config.world_size)
    if isinstance(parallel_config, Mapping):
        return int(DiffusionParallelConfig.from_dict(dict(parallel_config)).world_size)
    return 1


def _patch_diffusion_master_port_range() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once vLLM-Omni calls a platform hook in the parent before
    # spawning diffusion workers (so OmniTpuPlatform._set_shared_slicebuilder_addresses
    # no longer derives TORCH_TPU_SLICEBUILDER_ADDRESSES from MASTER_PORT+1..N),
    # or torch_tpu allows more than one addressable device per process.
    #
    # Problem: OmniTpuPlatform._set_shared_slicebuilder_addresses(world_size)
    #   derives TORCH_TPU_SLICEBUILDER_ADDRESSES as MASTER_PORT+1..MASTER_PORT+N
    #   in each worker. OmniDiffusionConfig.settle_port only probes MASTER_PORT
    #   itself, so any occupied port in MASTER_PORT+1..MASTER_PORT+N causes
    #   PjRt slicebuilder startup to abort with "Failed to start the gRPC
    #   server."
    # Fix: For multi-rank diffusion configs (world_size > 1), require all
    #   world_size + 1 consecutive ports [port, port + world_size] to be free
    #   and within 1..65535 before settling master_port.
    # Effect: Both serving and multi-rank tests pick a master_port whose
    #   derived slicebuilder port range is free.
    # -------------------------------------------------------------------------
    import random

    from vllm_omni.diffusion import data as diffusion_data

    orig_settle_port = diffusion_data.OmniDiffusionConfig.settle_port
    if getattr(orig_settle_port, _MASTER_PORT_RANGE_PATCHED, False):
        return

    def _tpu_settle_port(
        self: Any,
        port: int,
        port_inc: int = 42,
        max_attempts: int = 100,
    ) -> int:
        world_size = _diffusion_world_size(self)
        if world_size <= 1:
            return orig_settle_port(
                self, port, port_inc=port_inc, max_attempts=max_attempts
            )

        span = world_size + 1
        step = max(port_inc, span)
        original_port = port
        for attempt in range(max_attempts):
            if (
                port > 0
                and port + world_size <= 65535
                and all(
                    diffusion_data.is_port_available(port + offset)
                    for offset in range(span)
                )
            ):
                if attempt > 0:
                    logger.info(
                        "Port range %d..%d was unavailable, using %d..%d instead.",
                        original_port,
                        original_port + world_size,
                        port,
                        port + world_size,
                    )
                return port
            if port < 60000:
                port += step
            else:
                port = 5000 + random.randint(0, 1000)

        raise RuntimeError(
            f"Failed to find {span} consecutive available ports after "
            f"{max_attempts} attempts (started from port {original_port})"
        )

    setattr(_tpu_settle_port, _MASTER_PORT_RANGE_PATCHED, True)
    diffusion_data.OmniDiffusionConfig.settle_port = _tpu_settle_port
    logger.info(
        "Applied TPU patch: settle contiguous master + slicebuilder port range "
        "in OmniDiffusionConfig.settle_port."
    )


def _patch_wan_fused_qk_norm_rope() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once XLA fuses the q/k RMSNorm and RoPE into one
    # pass at HBM bandwidth. (vLLM-Omni's CustomOp out-of-tree hook does not
    # apply: WanSelfAttention is a plain nn.Module, not a CustomOp.)
    #
    # WanSelfAttention normalizes q and k (RMSNorm over all heads) and then
    # rotates them. XLA splits this into a row-reduction fusion for the norm
    # statistics, an apply fusion and the RoPE fusion, each streaming the
    # (tokens, 5120) q and k through HBM; the row reduction also runs well
    # below HBM bandwidth. Together ~0.78 ms per block at 8190 tokens per
    # core on v7x. A Pallas kernel that reads q and k once and writes them
    # once takes 0.23 ms and is closer to an f64 reference (single rounding).
    #
    # Softmax-scale pre-fold:
    # Problem: the Splash kernel multiplies every f32 score tile by
    #   softmax_scale * log2(e), while qk_norm_rope already computes rotated q
    #   in f32 right before casting it to bf16.
    # Fix: when WanSelfAttention runs unmasked, non-causal bf16
    #   TpuFlashAttentionImpl with no attention schedule and no ring attention,
    #   wan_self_attention_fused passes softmax_scale * log2(e) as q_scale to
    #   qk_norm_rope (applied in f32 after RoPE, before the bf16 output cast)
    #   and sets Q_PRESCALED_LOG2_KEY in attn_metadata.extra for the attention
    #   call so TpuFlashAttentionImpl passes scale = 1 / LOG2_E and the kernel
    #   skips the score multiply.
    # Scope: every Wan pipeline that reaches the fused forward (T2V, I2V,
    #   TI2V, VACE) on every TPU generation. Output changes within bfloat16
    #   rounding and is not bit-identical to unscaled attention.
    # Upstream bypasses of effective_impl.forward (attention/layer.py) excluded
    #   for WanSelfAttention (role="self"): custom or subclassed attention
    #   (exact type check on TpuFlashAttentionImpl), attention schedules
    #   (_schedule_configured), ring attention (use_ring), paged KV
    #   (is_paged_kv_active()), MixFusion (MIXFUSION_PLAN_KEY in extra),
    #   explicit cross contract (self role), CUDA fp32 fallback
    #   (query.is_cuda), and SDPA fallbacks (mask, causal, non-bf16 via
    #   _sdpa_fallback_reason). Drift checks below verify
    #   Attention._schedule_configured, Attention.is_paged_kv_active, and
    #   MIXFUSION_PLAN_KEY, logging a warning and disabling only q pre-scaling
    #   on mismatch so startup for other models is unaffected.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.attention import layer as attn_layer
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanSelfAttention,
    )

    from vllm_omni_torchtpu import rope as omni_rope
    from vllm_omni_torchtpu.rope import (
        _MIXFUSION_PLAN_KEY,
        can_fuse_qk_norm_rope,
        wan_self_attention_fused,
    )

    attention_cls = attn_layer.Attention
    if (
        not hasattr(attention_cls, "_schedule_configured")
        or not hasattr(attention_cls, "is_paged_kv_active")
        or getattr(attn_layer, "MIXFUSION_PLAN_KEY", None) != _MIXFUSION_PLAN_KEY
    ):
        omni_rope._Q_PRESCALE_ENABLED = False
        logger.warning(
            "Disabling Wan q pre-scale: vLLM-Omni Attention contract drifted "
            "from 0.34.0 (_schedule_configured, is_paged_kv_active, "
            "MIXFUSION_PLAN_KEY); update "
            "vllm_omni_torchtpu.rope._q_prescale_factor."
        )
    else:
        omni_rope._Q_PRESCALE_ENABLED = True
    if hasattr(WanSelfAttention, "_tpu_orig_forward"):
        return
    WanSelfAttention._tpu_orig_forward = WanSelfAttention.forward

    def _fused_self_attention_forward(
        self: Any,
        hidden_states: torch.Tensor,
        rotary_emb: Any = None,
        attn_metadata: Any = None,
    ) -> torch.Tensor:
        if not can_fuse_qk_norm_rope(self, hidden_states, rotary_emb):
            return WanSelfAttention._tpu_orig_forward(
                self, hidden_states, rotary_emb, attn_metadata
            )
        return wan_self_attention_fused(self, hidden_states, rotary_emb, attn_metadata)

    WanSelfAttention.forward = _fused_self_attention_forward
    logger.info("Applied TPU patch: fused q/k RMSNorm + RoPE for Wan attention.")


def _patch_wan_fresh_timestep() -> None:
    # Wan: give the transformer its own copy of the timestep.
    #
    # Problem: Wan pipelines pass `t.expand(batch)`, a view into
    #   scheduler.timesteps. torch_tpu bakes a view's offset into every graph
    #   that reads it, so the transformer recompiles at every denoising step.
    # Fix: clone the timestep on entry and flush the clone right away, so only
    #   a tiny copy graph sees the view.
    # Effect (v7x, 480x832x81, 8 cores): first 12-step request 53.0 s -> 26.9 s
    #   (warm: 15.3 s); output is bit-identical.
    # Scope: WanTransformer3DModel (T2V, I2V, TI2V, both A14B experts),
    #   WanVACETransformer3DModel (overrides forward) and
    #   WanS2VTransformer3DModel (separate class). The numbers above are T2V;
    #   the VACE and S2V classes are covered but not measured on TPU.
    # TODO: remove once torch_tpu passes view offsets as runtime inputs.
    from vllm_omni.diffusion.models.wan2_2.wan2_2_s2v_transformer import (
        WanS2VTransformer3DModel,
    )
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformer3DModel,
    )
    from vllm_omni.diffusion.models.wan2_2.wan2_2_vace_transformer import (
        WanVACETransformer3DModel,
    )

    for cls in (
        WanTransformer3DModel,
        WanVACETransformer3DModel,
        WanS2VTransformer3DModel,
    ):
        _wrap_fresh_timestep(cls)
    logger.info(
        "Applied TPU patch: fresh timestep buffer for WanTransformer3DModel, "
        "WanVACETransformer3DModel and WanS2VTransformer3DModel."
    )


_FRESH_TIMESTEP_PATCHED = "_tpu_fresh_timestep_patched"


def _wrap_fresh_timestep(cls: type) -> None:
    # The flag lives on the forward function, not the class:
    # WanVACETransformer3DModel subclasses WanTransformer3DModel but has its
    # own forward, which still needs the wrapper.
    if getattr(cls.forward, _FRESH_TIMESTEP_PATCHED, False):
        return
    forward = cls.forward
    from vllm_torchtpu.envs import env_bool

    host_schedule_enabled = env_bool(_HOST_SCHEDULE_ENV, False)

    def _fresh_timestep_forward(
        self: Any, hidden_states: Any, timestep: Any, *args: Any, **kwargs: Any
    ) -> Any:
        if isinstance(timestep, torch.Tensor):
            if (
                host_schedule_enabled()
                and isinstance(hidden_states, torch.Tensor)
                and timestep.device != hidden_states.device
            ):
                timestep = timestep.to(hidden_states.device)
                return forward(self, hidden_states, timestep, *args, **kwargs)
            from vllm_torchtpu.utils import synchronize_tensors

            timestep = timestep.clone()
            synchronize_tensors(timestep, wait=False)
        return forward(self, hidden_states, timestep, *args, **kwargs)

    setattr(_fresh_timestep_forward, _FRESH_TIMESTEP_PATCHED, True)
    cls.forward = _fresh_timestep_forward


_SDPA_FALLBACK_PATCHED = "_tpu_sdpa_fallback_patched"


def _patch_sdpa_fallback_dispatch() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once the pinned torch_tpu has the fix for
    # google-pytorch/torch_tpu#5677 (see TpuSDPAImpl.forward in attention.py).
    #
    # Problem: Attention builds `sdpa_fallback` from vLLM-Omni's SDPAImpl,
    #   whatever the selected backend. Since vLLM-Omni 0.34.0,
    #   AttentionImpl.forward sends out-of-tree platforms to
    #   SDPAImpl.forward_oot, which runs SDPAImpl._forward_impl without the
    #   SDPBackend.MATH pin that torch_tpu 0.2.0 needs for query-broadcast
    #   (key-padding) masks.
    # Fix: SDPAImpl.forward_oot is replaced by TpuSDPAImpl.forward, which runs
    #   the same SDPAImpl._forward_impl with broadcast key masks under the
    #   MATH pin. Upstream's AttentionImpl.forward dispatcher stays intact.
    # Effect: masked sdpa_fallback calls stay correct on TPU. LTX-2's
    #   _LTX2ParallelAttention sends masked calls to sdpa_fallback: with
    #   sequence parallelism the audio latents are padded to a multiple of the
    #   SP size, so audio self-attention and audio-to-video cross-attention
    #   carry a key-padding mask. SANA-Video, LingBot-Video and SenseNova-U1
    #   also call sdpa_fallback.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl

    from vllm_omni_torchtpu.attention import TpuSDPAImpl

    if getattr(SDPAImpl.forward_oot, _SDPA_FALLBACK_PATCHED, False):
        return
    # The flag lands on TpuSDPAImpl.forward, the function shared by both classes.
    setattr(TpuSDPAImpl.forward, _SDPA_FALLBACK_PATCHED, True)
    SDPAImpl.forward_oot = TpuSDPAImpl.forward
    logger.info("Applied TPU patch: SDPAImpl.forward_oot routes to TpuSDPAImpl.")


_VOCODER_CPU_INIT_PATCHED = "_tpu_vocoder_cpu_init_patched"


def _patch_ltx2_vocoder_cpu_init() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once torch_tpu implements kaiser_window and sinc, or
    # vLLM-Omni builds the vocoder and runs
    # ltx2_runtime._restore_ltx_bwe_resampler_filter on CPU.
    #
    # Problem: DiffusersPipelineLoader._init_from_load_format constructs the
    #   pipeline under a `with torch.device("tpu:N"):` context. LTX-2.3 and
    #   LTX-2.5 use Diffusers LTX2VocoderWithBWE (`act_fn="snakebeta"`,
    #   `antialias=True`), whose __init__ builds AntiAliasAct1d -> UpSample1d
    #   -> kaiser_sinc_filter1d and calls torch.kaiser_window(...) on the
    #   active default device before weights are loaded, failing on TPU with
    #   `DispatchStub: missing kernel for tpu`. At decode,
    #   ltx2_runtime._restore_ltx_bwe_resampler_filter rebuilds the BWE
    #   resampler's FP32 Hann filter with torch.sinc on the filter's device,
    #   failing on TPU with `operator 'aten::sinc.out' is not implemented`.
    # Fix: Constructing the vocoder on CPU (matching text_encoder and
    #   latent_upsampler in ltx2_components.py) builds the filter buffers on
    #   the host before _place_aux_components moves the module to
    #   pipeline.device. The restore helper runs upstream's rebuild on a CPU
    #   stand-in filter and moves the result to the filter's device, so later
    #   decodes hit upstream's identity check and skip the rebuild.
    # Effect: LTX-2.3 loads and decodes on TPU.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.models.ltx2 import ltx2_components, ltx2_runtime

    _wrap_ltx2_bwe_filter_restore(ltx2_runtime)
    if getattr(ltx2_components._load_component, _VOCODER_CPU_INIT_PATCHED, False):
        return
    orig_load_component = ltx2_components._load_component

    def _cpu_vocoder_load_component(
        component_cls: Any,
        model: str,
        subfolder: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if subfolder == "vocoder":
            with torch.device("cpu"):
                return orig_load_component(
                    component_cls, model, subfolder, *args, **kwargs
                )
        return orig_load_component(component_cls, model, subfolder, *args, **kwargs)

    setattr(_cpu_vocoder_load_component, _VOCODER_CPU_INIT_PATCHED, True)
    ltx2_components._load_component = _cpu_vocoder_load_component
    logger.info("Applied TPU patch: CPU-context init for LTX-2 vocoder.")


_BWE_FILTER_CPU_RESTORE_PATCHED = "_tpu_bwe_filter_cpu_restore_patched"


def _wrap_ltx2_bwe_filter_restore(ltx2_runtime: Any) -> None:
    # _run_ltx_vocoder resolves the helper as an ltx2_runtime global at call
    # time, so replacing the module attribute covers every caller.
    restore = ltx2_runtime._restore_ltx_bwe_resampler_filter
    if getattr(restore, _BWE_FILTER_CPU_RESTORE_PATCHED, False):
        return

    def _cpu_restore_ltx_bwe_resampler_filter(vocoder: Any) -> None:
        resampler: Any = getattr(vocoder, "resampler", None)
        current: Any = getattr(resampler, "filter", None)
        previous = getattr(resampler, "_ltx_restored_filter", None)
        if (
            not isinstance(current, torch.Tensor)
            or current.device.type == "cpu"
            or current is previous
        ):
            return restore(vocoder)
        # Upstream reads only the filter's device, never its values.
        resampler.filter = torch.empty_like(current, device="cpu")
        try:
            restore(vocoder)
        finally:
            rebuilt: Any = getattr(resampler, "_ltx_restored_filter", None)
            if rebuilt is previous or resampler.filter is not rebuilt:
                resampler.filter = current
            else:
                rebuilt = rebuilt.to(current.device)
                resampler.filter = rebuilt
                resampler._ltx_restored_filter = rebuilt

    setattr(
        _cpu_restore_ltx_bwe_resampler_filter, _BWE_FILTER_CPU_RESTORE_PATCHED, True
    )
    ltx2_runtime._restore_ltx_bwe_resampler_filter = (
        _cpu_restore_ltx_bwe_resampler_filter
    )
    logger.info("Applied TPU patch: CPU rebuild of the LTX-2 BWE resampler filter.")
