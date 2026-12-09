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

from functools import cache as run_once
from typing import Any

import torch
from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu.patches.ltx2 import apply_ltx2_patches
from vllm_omni_torchtpu.patches.qwen_image import _patch_qwen_image_mask_once
from vllm_omni_torchtpu.patches.ring_attention import _patch_ring_attention
from vllm_omni_torchtpu.patches.safetensors_load import (
    patch_safetensors_load_file_tpu_device,
)
from vllm_omni_torchtpu.patches.ulysses import (
    _patch_ulysses_inference_all_to_all_4d,
)
from vllm_omni_torchtpu.patches.wan_ffn_megakernel import patch_wan_ffn_megakernel
from vllm_omni_torchtpu.patches.wan_hlo_glue import patch_wan_hlo_glue
from vllm_omni_torchtpu.patches.wan_host_schedule import (
    ENV as _HOST_SCHEDULE_ENV,
)
from vllm_omni_torchtpu.patches.wan_host_schedule import (
    apply_wan_host_schedule_patch,
)
from vllm_omni_torchtpu.patches.wan_nondit_dispatch import patch_wan_nondit_dispatch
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
from vllm_omni_torchtpu.wan_cross_kv_cache import patch_wan_cross_attn_kv_cache

logger = init_logger(__name__)


@run_once
def _optimization_barrier_op() -> Any:
    from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
        optimization_barrier_op,
    )

    return optimization_barrier_op()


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
    import os

    os.environ.setdefault("VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT", "1800.0")
    logger.info("Applied TPU patch: extended VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT to 1800s.")
    apply_wan_output_path_engine_patch()

    # Before any weight load; see safetensors_load.py.
    patch_safetensors_load_file_tpu_device()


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
    _patch_wan_fused_qk_norm_rope()
    _patch_wan_fresh_timestep()
    _patch_sdpa_fallback_dispatch()
    _patch_qwen_image_mask_once()
    _patch_ltx2_vocoder_cpu_init()
    apply_ltx2_patches()
    _patch_ulysses_inference_all_to_all_4d()
    apply_wan_vae_multichip_patches()
    _patch_ring_attention()
    apply_wan_output_path_patch()
    apply_wan_vae_conv_pad_patch()
    apply_wan_host_schedule_patch()
    apply_wan_vae_tile_merge_patches()
    from vllm_omni_torchtpu.kernels.megakernels.cross_attn_subblock import (
        patch_wan_cross_attn_subblock,
    )
    from vllm_omni_torchtpu.kernels.megakernels.oproj_xattn import (
        patch_wan_mk_oproj_xattn,
    )
    from vllm_omni_torchtpu.kernels.megakernels.qkv_rope_d2d import patch_wan_mk_qkv

    patch_wan_mk_oproj_xattn()
    patch_wan_mk_qkv()
    patch_wan_ffn_megakernel()
    patch_wan_cross_attn_kv_cache()
    _patch_wan_norm_adaln()
    patch_wan_cross_attn_subblock()
    from vllm_omni_torchtpu.ring_ulysses_bhsd import patch_wan_ring_ulysses_bhsd
    from vllm_omni_torchtpu.wan_lane_pad import patch_wan_lane_pad

    patch_wan_ring_ulysses_bhsd()
    patch_wan_lane_pad()
    patch_wan_hlo_glue()
    patch_wan_nondit_dispatch()
    apply_wan_vae_whole_patches()


def apply_omni_general_plugin_patches() -> None:
    """Apply the patches that must be in place before a diffusion engine starts.

    Run from the vllm_omni.general_plugins entry point in every vLLM-Omni
    process (see register_omni_general_plugins). Each patch is idempotent, and
    apply_omni_model_specific_patches() applies them again.
    """
    _patch_diffusion_startup_warmup_sync()
    _patch_diffusion_output_wait_device_ready()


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
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanSelfAttention,
    )

    from vllm_omni_torchtpu.rope import (
        can_fuse_qk_norm_rope,
        wan_self_attention_fused,
    )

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


_WAN_NORM_ADALN_ENV = "VLLM_OMNI_TPU_WAN_NORM_ADALN"
_WAN_NORM_ADALN_PATCHED = "_tpu_wan_norm_adaln_patched"
_WAN_NORM_ADALN_WRAPPED = "_tpu_wan_norm_adaln_wrapped"


@run_once
def _wan_norm_adaln_op(has_adaln: bool) -> Any:
    """Build the torch custom op for single-pass D-minor Pallas LayerNorm/AdaLN."""
    import jax
    from torch_tpu._internal import pallas

    from vllm_omni_torchtpu.kernels.wan_norm_adaln import wan_layer_norm_adaln

    op_name = "pallas::wan_adaln" if has_adaln else "pallas::wan_layernorm"

    def _fn(x: jax.Array, p1: jax.Array, p2: jax.Array, eps: float) -> jax.Array:
        return wan_layer_norm_adaln(x, p1, p2, eps=eps, has_adaln=has_adaln)

    op = pallas.jax_op(op_name, _fn)
    op.register_fake(lambda x, p1, p2, eps: x.new_empty(x.shape))
    return op


def _is_wan_norm_supported(x: Any) -> bool:
    return (
        not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and isinstance(x, torch.Tensor)
        and x.device.type == "tpu"
        and x.ndim == 3
        and x.shape[0] >= 1
        and x.shape[1] >= 8
        and x.shape[2] >= 128
        and x.shape[2] % 128 == 0
        and x.dtype in (torch.bfloat16, torch.float32)
    )


def _wrap_wan_norm_module(norm: Any, *, has_adaln: bool) -> None:
    if norm is None or getattr(norm.forward, _WAN_NORM_ADALN_WRAPPED, False):
        return
    if not hasattr(norm, "eps"):
        return
    if has_adaln and getattr(norm, "elementwise_affine", False):
        return
    if not has_adaln and (
        getattr(norm, "weight", None) is None or getattr(norm, "bias", None) is None
    ):
        return

    from vllm_omni_torchtpu.patches.wan_ffn_megakernel import _is_broadcast_mod

    orig_forward = norm.forward

    if has_adaln:

        def _fused_forward(
            x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
        ) -> torch.Tensor:
            if (
                _is_wan_norm_supported(x)
                and _is_broadcast_mod(scale, x.shape[0], x.shape[2])
                and _is_broadcast_mod(shift, x.shape[0], x.shape[2])
            ):
                return _wan_norm_adaln_op(True)(x, scale, shift, float(norm.eps))
            return orig_forward(x, scale, shift)

    else:

        def _fused_forward(x: torch.Tensor) -> torch.Tensor:  # type: ignore[misc]
            w = getattr(norm, "weight", None)
            b = getattr(norm, "bias", None)
            if (
                _is_wan_norm_supported(x)
                and isinstance(w, torch.Tensor)
                and isinstance(b, torch.Tensor)
                and w.device.type == "tpu"
                and b.device.type == "tpu"
                and w.shape == (x.shape[2],)
                and b.shape == (x.shape[2],)
            ):
                return _wan_norm_adaln_op(False)(x, w, b, float(norm.eps))
            return orig_forward(x)

    setattr(_fused_forward, _WAN_NORM_ADALN_WRAPPED, True)
    norm._tpu_orig_norm_adaln_forward = orig_forward
    norm.forward = _fused_forward


def _patch_wan_norm_adaln() -> None:
    """Replace ``WanTransformerBlock`` ``norm1``/``norm2`` with single-pass Pallas ops.

    Ported from upstream PR #54 by Jitendra Jalwaniya. Opt-in via
    ``VLLM_OMNI_TPU_WAN_NORM_ADALN=1`` (off by default). Leaves ``norm3``
    untouched because ``ffn_nouter_v2`` fuses ``norm3``.
    """
    from vllm_torchtpu.envs import env_bool

    if not env_bool(_WAN_NORM_ADALN_ENV, False)():
        return

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    if getattr(WanTransformerBlock.forward, _WAN_NORM_ADALN_PATCHED, False):
        return

    orig_block_forward = WanTransformerBlock.forward
    WanTransformerBlock._tpu_orig_norm_adaln_forward = orig_block_forward

    def _fused_norm_block_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        _wrap_wan_norm_module(getattr(self, "norm1", None), has_adaln=True)
        _wrap_wan_norm_module(getattr(self, "norm2", None), has_adaln=False)
        return orig_block_forward(self, *args, **kwargs)

    setattr(_fused_norm_block_forward, _WAN_NORM_ADALN_PATCHED, True)
    WanTransformerBlock.forward = _fused_norm_block_forward
    logger.info(
        "Applied TPU patch: %s (single-pass D-minor Pallas norm1/norm2).",
        _WAN_NORM_ADALN_ENV,
    )
