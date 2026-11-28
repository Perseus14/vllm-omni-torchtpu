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
(get_diffusion_attn_backend_cls).

Patches for autoregressive stages served by TPUARWorker live in one submodule
per model of this package and are applied from TPUARModelRunner.load_model()
until Omni patches are unified with patch_registry.py (tracked in #1862); see
qwen3omni_thinker.py.
"""

import importlib
import math
from functools import cache as run_once
from typing import Any

import torch
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

from vllm_omni_torchtpu.patches.ipc import (
    _patch_diffusion_ipc_cpu_pack,
    _patch_diffusion_ipc_pooled_unpack,
)
from vllm_omni_torchtpu.patches.ltx2 import (
    _SPLIT_ROPE_PATCHED as _SPLIT_ROPE_PATCHED,
)
from vllm_omni_torchtpu.patches.ltx2 import (
    _patch_ltx2_split_rope as _patch_ltx2_split_rope,
)
from vllm_omni_torchtpu.patches.ltx2 import (
    apply_ltx2_patches,
)
from vllm_omni_torchtpu.patches.ulysses import (
    _patch_ulysses_inference_all_to_all_4d,
)
from vllm_omni_torchtpu.patches.wan_unipc import (
    _patch_wan_async_step_flush,
    _patch_wan_unipc_host_scalar_math,
)

logger = init_logger(__name__)


@run_once
def _optimization_barrier_op() -> Any:
    from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
        optimization_barrier_op,
    )

    return optimization_barrier_op()


@run_once
def apply_omni_tpu_patches() -> None:
    """Extend the async output timeout for TPU compilation and execution."""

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
    _patch_diffusion_ipc_pooled_unpack()
    logger.info("Applied TPU patch: extended VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT to 1800s.")


@run_once
def apply_omni_model_specific_patches() -> None:
    """Apply model-specific runtime patches."""
    _patch_diffusion_ipc_cpu_pack()
    _patch_qwen_image_rope_txt_freqs_clone()
    _patch_wan_pair_swap_rope()
    _patch_wan_ffn_gelu_fence()
    _patch_diffusion_worker_d2h_stream()
    _patch_diffusion_startup_warmup_sync()
    _patch_wan_fused_qk_norm_rope()
    _patch_wan_fresh_timestep()
    _patch_wan_host_resident_schedule()
    _patch_wan_unipc_host_scalar_math()
    _patch_wan_async_step_flush()
    _patch_sdpa_fallback_dispatch()
    _patch_ltx2_vocoder_cpu_init()
    apply_ltx2_patches()
    _patch_ulysses_inference_all_to_all_4d()
    _patch_wan_vae_conv_out_lane_padding()
    _patch_wan_vae_halo_allgather()
    _patch_distributed_vae_host_metadata_collectives()
    _patch_wan_vae_replicated_encode()
    _patch_ring_attention()
    _patch_wan_dist_vae_conv_out_lane_padding()
    _patch_wan_vae_fast_upsample()
    _patch_wan_vae_functional_assemble()
    from vllm_omni_torchtpu.patches.wan_vae import patch_wan_vae_v2

    patch_wan_vae_v2()
    # Opt-in (VLLM_OMNI_TPU_RING_ULYSSES_BHSD / ULYSSES_BHSD / WAN_LANE_PAD);
    # all no-ops when unset. After _patch_wan_fused_qk_norm_rope.
    from vllm_omni_torchtpu.ring_ulysses_bhsd import patch_wan_ring_ulysses_bhsd
    from vllm_omni_torchtpu.ulysses_bhsd import patch_wan_ulysses_bhsd
    from vllm_omni_torchtpu.wan_lane_pad import patch_wan_lane_pad

    patch_wan_ring_ulysses_bhsd()
    patch_wan_ulysses_bhsd()
    patch_wan_lane_pad()
    # Opt-in (VLLM_OMNI_TPU_WAN_BLOCK_BOUNDARY); a no-op when unset.
    from vllm_omni_torchtpu.wan_block_boundary import patch_wan_block_boundary

    patch_wan_block_boundary()
    # Opt-in Track D megakernels: after wan_block_boundary (which replaces
    # WanTransformerBlock.forward) and before _patch_wan_fused_norm_adaln
    # (which wraps norm1/2/3 and delegates to the active block forward).
    from vllm_omni_torchtpu.kernels.megakernels.oproj_xattn import (
        patch_wan_mk_oproj_xattn,
    )

    patch_wan_mk_oproj_xattn()
    # Opt-in (VLLM_OMNI_TPU_WAN_FUSED_CROSS_ATTN); registered before KV cache
    # so cached cross-KV runs outer on cache hits while delegating query+attn.
    from vllm_omni_torchtpu.wan_fused_cross_attn import patch_wan_fused_cross_attn

    patch_wan_fused_cross_attn()
    # Opt-in (VLLM_OMNI_TPU_WAN_CACHE_CROSS_ATTN_KV); a no-op when unset.
    # Registered before _patch_wan_cross_attn_norm_opt so optional to_q
    # barriers wrap outside cached cross-attention forward (#393).
    from vllm_omni_torchtpu.wan_cross_kv_cache import patch_wan_cross_attn_kv_cache

    patch_wan_cross_attn_kv_cache()
    _patch_wan_cross_attn_norm_opt()
    _patch_wan_norm3_dminor_fence()
    try:
        from vllm_omni_torchtpu.kernels.megakernels.qkv_rope_d2d import patch_wan_mk_qkv

        patch_wan_mk_qkv()
    except Exception as exc:  # pragma: no cover - optional megakernel hook
        logger.warning("Skipping Wan MK-QKV patch due to import/init error: %s", exc)
    _patch_wan_fused_norm_adaln()
    # Track E opt-in hooks (all default OFF when env vars are unset):
    from vllm_omni_torchtpu.kernels.megakernels.block_persistent import (
        patch_wan_scan_blocks,
    )
    from vllm_omni_torchtpu.kernels.megakernels.cross_attn_subblock import (
        patch_wan_cross_attn_subblock,
    )
    from vllm_omni_torchtpu.patches.wan_batch_text_encode import (
        patch_wan_batch_text_encode,
    )
    from vllm_omni_torchtpu.patches.wan_hlo_glue import patch_wan_hlo_glue
    from vllm_omni_torchtpu.patches.wan_nondit_dispatch import (
        patch_wan_nondit_dispatch,
    )

    patch_wan_batch_text_encode()
    patch_wan_nondit_dispatch()
    patch_wan_hlo_glue()
    patch_wan_cross_attn_subblock()
    patch_wan_scan_blocks()
    # Opt-in Track B1/B2/B3 (VLLM_OMNI_TPU_WAN_MK_FFN / WAN_KN_PACK); a no-op
    # when unset. Registered outermost on WanTransformerBlock.forward so
    # KN_PACK materializes _tpu_weight_kn_2d before inner block hooks run and
    # MK_FFN's norm3 stand-in wins.
    from vllm_omni_torchtpu.wan_ffn_megakernel import patch_wan_ffn_megakernel

    patch_wan_ffn_megakernel()
    _patch_wan_dit_compiler_options()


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
    # without relayouts, or vLLM-Omni's CustomOp gains an out-of-tree dispatch
    # hook (then make this the TPU forward of RotaryEmbeddingWan).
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


_GELU_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_GELU_CUBIC_COEFF = 0.044715
_GELU_SQRT_2_OVER_PI_X_C = _GELU_SQRT_2_OVER_PI * _GELU_CUBIC_COEFF


def _wan_exact_tanh_gelu_jax(y: Any) -> Any:
    """Exact FP32 tanh-GELU lowering to ``lax.tanh(..., HIGHEST)``.

    Uses compile-time FP32 constants (avoiding torch_tpu's runtime FP64
    ``X64SplitLow`` scalar args for Python float literals) and emits a single
    ``stablehlo.tanh`` with ``AccuracyMode.HIGHEST`` instead of PyTorch's
    ``exp + divide`` lowering.
    """
    import jax.numpy as jnp
    from jax import lax

    yf = y.astype(jnp.float32)
    u = yf * (
        jnp.float32(_GELU_SQRT_2_OVER_PI)
        + jnp.float32(_GELU_SQRT_2_OVER_PI_X_C) * (yf * yf)
    )
    accuracy = getattr(getattr(lax, "AccuracyMode", None), "HIGHEST", None)
    t = lax.tanh(u, accuracy=accuracy) if accuracy is not None else lax.tanh(u)
    return (jnp.float32(0.5) * yf * (jnp.float32(1.0) + t)).astype(y.dtype)


@run_once
def _wan_exact_tanh_gelu_op() -> Any:
    """Builds the torch custom op for exact FP32 ``lax.tanh`` GELU."""
    import jax
    from torch.tpu import pallas

    def wan_exact_tanh_gelu(y: jax.Array) -> jax.Array:
        return _wan_exact_tanh_gelu_jax(y)

    op = pallas.jax_op("pallas::wan_exact_tanh_gelu", wan_exact_tanh_gelu)
    op.register_fake(lambda y: y.new_empty(y.shape))
    return op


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
    use_exact_tanh_gelu = env_bool("VLLM_OMNI_TPU_WAN_EXACT_TANH_GELU", False)()

    def _fenced_gelu_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
        if (
            use_exact_tanh_gelu
            and getattr(self, "approximate", None) == "tanh"
            and x.device.type == "tpu"
        ):
            projected = self.proj(x)
            if isinstance(projected, tuple):
                projected = projected[0]
            return _optimization_barrier_op()(_wan_exact_tanh_gelu_op()(projected))
        return _optimization_barrier_op()(orig_forward(self, x))

    ColumnParallelGELU.forward = _fenced_gelu_forward
    logger.info(
        "Applied TPU patch: fusion fence after Wan FFN GELU%s.",
        " (with exact FP32 lax.tanh GELU)" if use_exact_tanh_gelu else "",
    )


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


# TODO: Remove once vLLM-Omni synchronizes the device at the end of its
# startup warmup (e.g. self.executor.collective_rpc("synchronize_device") in
# _dummy_run).
def _patch_diffusion_startup_warmup_sync() -> None:
    """Synchronize the device after vLLM-Omni's diffusion startup warmup.

    Root cause: ``DiffusionEngine._dummy_run`` (startup warmup) drops its output
    without a host sync. Under torch_tpu DEFER_AND_FUSE the warmup's tail ops
    (VAE decode) stay pending in torch_tpu's process-global deferred-op queue and
    are materialized together with the first real request, which then gets cut
    into different fused programs than later identical requests (those start
    from an empty queue because the previous output's ``.cpu()`` flushed it).
    The first request after startup therefore differs numerically from later
    same-seed requests.

    Scope: this only takes effect when the engine runs its worker in-process
    (the uniproc executor, the single-device default). With the mp executor,
    only the worker processes install this patch, and they never call
    run_startup_warmup.
    """
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine

    orig_run_startup_warmup = DiffusionEngine.run_startup_warmup

    def _synced_run_startup_warmup(self: Any) -> None:
        orig_run_startup_warmup(self)
        # TODO: Once the vllm-omni pin is >= 0.30, sync every worker with
        # self.executor.collective_rpc("synchronize_device") and install this
        # patch at platform init, so that mp engines are covered too.
        torch.accelerator.synchronize()

    DiffusionEngine.run_startup_warmup = _synced_run_startup_warmup
    logger.info("Applied TPU patch: device sync after diffusion startup warmup.")


def _patch_wan_fused_qk_norm_rope() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once XLA fuses the q/k RMSNorm and RoPE into one
    # pass at HBM bandwidth, or vLLM-Omni's CustomOp gains an out-of-tree dispatch
    # hook for a fused q/k norm + RoPE op.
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

    def _fresh_timestep_forward(
        self: Any, hidden_states: Any, timestep: Any, *args: Any, **kwargs: Any
    ) -> Any:
        if isinstance(timestep, torch.Tensor):
            if (
                isinstance(hidden_states, torch.Tensor)
                and timestep.device.type != hidden_states.device.type
            ):
                # Host schedule (_patch_wan_host_resident_schedule): the
                # transfer itself is the fresh buffer.
                timestep = timestep.to(hidden_states.device)
            else:
                from vllm_torchtpu.utils import synchronize_tensors

                timestep = timestep.clone()
                synchronize_tensors(timestep, wait=False)
        return forward(self, hidden_states, timestep, *args, **kwargs)

    setattr(_fresh_timestep_forward, _FRESH_TIMESTEP_PATCHED, True)
    cls.forward = _fresh_timestep_forward


_HOST_SCHEDULE_PATCHED = "_tpu_host_schedule_patched"
_WAN_HOST_SCHEDULE_PIPELINE_MODULES = (
    "vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2",
    "vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_s2v",
)


def _patch_wan_host_resident_schedule() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once torch_tpu passes view offsets to graphs as
    # runtime inputs, or vLLM-Omni keeps the denoising schedule on the host.
    #
    # With the fresh timestep copy at transformer entry, the first request at a
    # new step count still recompiles per-step scalar device programs that read
    # the schedule view `t` and bake its offset: the expert-boundary compare in
    # the pipeline loop and the UniPC `index_for_timestep` lookup before every
    # update. Keeping `FlowUniPCMultistepScheduler.timesteps` on the host turns
    # both into host work and leaves no device program that depends on the step
    # index; the transformer then receives a host timestep, which the
    # fresh-timestep hook moves to the device as a plain data transfer. The
    # sigma arithmetic is unchanged (the scheduler already keeps `sigmas` on
    # the host and moves each value to the device per step), so the output is
    # bit-identical.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.models.schedulers.scheduling_flow_unipc_multistep import (
        FlowUniPCMultistepScheduler,
    )

    modules: list[Any] = [
        importlib.import_module(module_name)
        for module_name in _WAN_HOST_SCHEDULE_PIPELINE_MODULES
    ]
    if all(
        getattr(module.FlowUniPCMultistepScheduler, _HOST_SCHEDULE_PATCHED, False)
        for module in modules
    ):
        return

    class _WanHostFlowUniPCMultistepScheduler(FlowUniPCMultistepScheduler):
        def set_timesteps(
            self,
            num_inference_steps: Any = None,
            device: Any = None,
            *args: Any,
            **kwargs: Any,
        ) -> None:
            super().set_timesteps(num_inference_steps, "cpu", *args, **kwargs)

    setattr(
        _WanHostFlowUniPCMultistepScheduler,
        _HOST_SCHEDULE_PATCHED,
        True,
    )
    setattr(
        _WanHostFlowUniPCMultistepScheduler.set_timesteps,
        _HOST_SCHEDULE_PATCHED,
        True,
    )
    for module in modules:
        module.FlowUniPCMultistepScheduler = _WanHostFlowUniPCMultistepScheduler
    logger.info(
        "Applied TPU patch: host-resident FlowUniPC denoising schedule for Wan."
    )


_SDPA_FALLBACK_PATCHED = "_tpu_sdpa_fallback_patched"


def _patch_sdpa_fallback_dispatch() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once vLLM-Omni's AttentionImpl.forward dispatches
    # out-of-tree platforms instead of raising NotImplementedError.
    #
    # Problem: Attention builds `sdpa_fallback` from vLLM-Omni's SDPAImpl,
    #   whatever the selected backend. AttentionImpl.forward picks
    #   forward_cuda/_npu/... from the platform and raises NotImplementedError
    #   on TPU, so every sdpa_fallback call fails there.
    # Fix: SDPAImpl.forward is replaced by TpuSDPAImpl.forward, which runs
    #   SDPAImpl._forward_impl with broadcast key masks, as forward_cuda does.
    # Effect: sdpa_fallback calls run on TPU instead of raising
    #   NotImplementedError. LTX-2's _LTX2ParallelAttention sends masked calls
    #   to sdpa_fallback: with sequence parallelism the audio latents are
    #   padded to a multiple of the SP size, so audio self-attention and
    #   audio-to-video cross-attention carry a key-padding mask. SANA-Video,
    #   LingBot-Video and SenseNova-U1 also call sdpa_fallback.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl

    from vllm_omni_torchtpu.attention import TpuSDPAImpl

    if getattr(SDPAImpl.forward, _SDPA_FALLBACK_PATCHED, False):
        return
    # The flag lands on TpuSDPAImpl.forward, the function shared by both classes.
    setattr(TpuSDPAImpl.forward, _SDPA_FALLBACK_PATCHED, True)
    SDPAImpl.forward = TpuSDPAImpl.forward
    logger.info("Applied TPU patch: SDPAImpl.forward routes to TpuSDPAImpl.")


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


_CONV_OUT_LANE_PADDING_PATCHED = "_tpu_conv_out_lane_padding_patched"

# TPU vector lane width: the padded conv_out produces this many output channels.
_TPU_LANE_WIDTH = 128


def _patch_wan_vae_conv_out_lane_padding() -> None:
    # TODO: Remove once TPU conv3d lowers 3-channel outputs at full lane bandwidth.
    #
    # The patch overrides only WanCausalConv3d._conv_forward, which upstream
    # WanCausalConv3d.forward reaches through nn.Conv3d.forward after its
    # causal padding and cache_x handling, so those stay upstream's code.
    # 3-channel convs (the decoder conv_out) run with weight and bias
    # zero-padded to _TPU_LANE_WIDTH output channels, and the extra channels
    # are sliced off. Other convs call the original _conv_forward unchanged.
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d

    orig_conv_forward = WanCausalConv3d._conv_forward
    if getattr(orig_conv_forward, _CONV_OUT_LANE_PADDING_PATCHED, False):
        return

    def _lane_dense_conv_forward(
        self: Any,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.out_channels != 3:
            return orig_conv_forward(self, input, weight, bias)
        weight_src = (weight.data_ptr(), weight.dtype)
        if self._tpu_padded_weight_src != weight_src:
            pad_rows = _TPU_LANE_WIDTH - weight.shape[0]
            self._tpu_padded_weight = torch.cat(
                [weight, weight.new_zeros((pad_rows, *weight.shape[1:]))], dim=0
            )
            self._tpu_padded_bias = (
                None
                if bias is None
                else torch.cat([bias, bias.new_zeros(pad_rows)], dim=0)
            )
            self._tpu_padded_weight_src = weight_src
        out = orig_conv_forward(
            self, input, self._tpu_padded_weight, self._tpu_padded_bias
        )
        return out[:, : self.out_channels]

    setattr(_lane_dense_conv_forward, _CONV_OUT_LANE_PADDING_PATCHED, True)
    # Known initial value for the per-module cache key; instances shadow it.
    WanCausalConv3d._tpu_padded_weight_src = None
    WanCausalConv3d._conv_forward = _lane_dense_conv_forward
    logger.info(
        "Applied TPU patch: lane-dense output padding for the Wan VAE conv_out."
    )


def _wan_vae_multichip_patches_enabled() -> bool:
    return env_bool("VLLM_OMNI_WAN_VAE_MULTICHIP_PATCHES", True)()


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
    if not _wan_vae_multichip_patches_enabled():
        return

    try:
        from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard
    except ImportError:
        # Installs without the Wan VAE spatial-shard module: nothing to patch.
        return

    if hasattr(wan_spatial_shard, "_tpu_orig_halo_exchange_p2p"):
        return
    orig_halo_exchange_p2p = getattr(wan_spatial_shard, "_halo_exchange_p2p", None)
    if orig_halo_exchange_p2p is None:
        logger.warning(
            "Skipping TPU patch: vLLM-Omni wan_spatial_shard has no "
            "_halo_exchange_p2p; update "
            "vllm_omni_torchtpu.patches._patch_wan_vae_halo_allgather."
        )
        return
    import inspect

    params = tuple(inspect.signature(orig_halo_exchange_p2p).parameters)
    if params != _HALO_EXCHANGE_P2P_PARAMS:
        logger.warning(
            "Skipping TPU patch: vLLM-Omni wan_spatial_shard._halo_exchange_p2p "
            "has parameters %s, expected %s; update "
            "vllm_omni_torchtpu.patches._patch_wan_vae_halo_allgather.",
            params,
            _HALO_EXCHANGE_P2P_PARAMS,
        )
        return
    wan_spatial_shard._tpu_orig_halo_exchange_p2p = orig_halo_exchange_p2p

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

    wan_spatial_shard._halo_exchange_p2p = _halo_exchange_allgather
    orig_all_gather = getattr(wan_spatial_shard, "all_gather_along_dim", None)
    if orig_all_gather is not None and not hasattr(
        wan_spatial_shard, "_tpu_orig_all_gather_along_dim"
    ):
        wan_spatial_shard._tpu_orig_all_gather_along_dim = orig_all_gather

        # Copied from wan_spatial_shard.all_gather_along_dim in vllm-omni
        # 0.32.0rc1 because synchronize_tensors(gathered, wait=False) must run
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
            # Materialize each chunk before non-dst ranks drop gathered tensors.
            if dst is not None and x.device.type == "tpu":
                synchronize_tensors(gathered, wait=False)
            if dst is not None and rank != dst:
                return x.new_zeros(0)
            return torch.cat(gathered, dim=dim)

        wan_spatial_shard.all_gather_along_dim = _all_gather_along_dim
    logger.info(
        "Applied TPU patch: collective all-gather halo exchange for Wan VAE "
        "spatial-shard decode."
    )


def _patch_distributed_vae_host_metadata_collectives() -> None:
    # TODO: Remove once ProcessGroupTpu lowers ReduceOp.MAX and integer metadata.
    # Uses DistributedVaeExecutor._sync_errors and the host _error_group of
    # vLLM-Omni 0.32.0rc1; without them the upstream methods are kept.
    if not _wan_vae_multichip_patches_enabled():
        return

    from vllm_omni.diffusion.distributed.autoencoders import (
        distributed_vae_executor,
    )

    executor_cls = getattr(distributed_vae_executor, "DistributedVaeExecutor", None)
    if executor_cls is None:
        logger.warning(
            "Skipping TPU patch: vLLM-Omni distributed_vae_executor has no "
            "DistributedVaeExecutor; update vllm_omni_torchtpu.patches."
            "_patch_distributed_vae_host_metadata_collectives."
        )
        return
    if hasattr(executor_cls, "_tpu_orig_compute_global_padding_shape"):
        return
    orig_compute = getattr(executor_cls, "_compute_global_padding_shape", None)
    orig_gather = getattr(executor_cls, "gather_tensors", None)
    orig_sync = getattr(executor_cls, "_sync_final_result", None)
    if orig_compute is None or orig_gather is None:
        logger.warning(
            "Skipping TPU patch: DistributedVaeExecutor has no "
            "_compute_global_padding_shape/gather_tensors."
        )
        return
    if not callable(getattr(executor_cls, "_sync_errors", None)):
        logger.warning(
            "Skipping TPU patch: DistributedVaeExecutor has no _sync_errors."
        )
        return
    executor_cls._tpu_orig_compute_global_padding_shape = orig_compute
    executor_cls._tpu_orig_gather_tensors = orig_gather
    dist = distributed_vae_executor.dist

    def _no_host_group(self: Any) -> bool:
        if getattr(self, "_error_group", None) is not None:
            return False
        logger.warning_once(
            "DistributedVaeExecutor has no _error_group; keeping the "
            "upstream device-group metadata collectives."
        )
        return True

    def _compute_global_padding_shape(
        self: Any, local_results: Any, output_ndim: int, device: Any
    ) -> list[int]:
        if _no_host_group(self):
            return orig_compute(self, local_results, output_ndim, device)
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
        if _no_host_group(self):
            return orig_gather(self, tensor)
        if tensor.is_floating_point():
            with self._sync_errors("gather allocation"):
                gather_list = [torch.empty_like(tensor) for _ in range(self.world_size)]
            dist.all_gather(gather_list, tensor, group=self.group)
            # Materialize gathered tiles on all ranks before non-zero ranks drop them.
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

    executor_cls._compute_global_padding_shape = _compute_global_padding_shape
    executor_cls.gather_tensors = _gather_tensors
    if orig_sync is not None:
        orig_sync_fn = orig_sync

        def _sync_final_result(
            self: Any,
            rank0_result: Any,
            output_ndim: int,
            output_device: Any,
            output_dtype: torch.dtype,
        ) -> torch.Tensor:
            if _no_host_group(self):
                return orig_sync_fn(
                    self, rank0_result, output_ndim, output_device, output_dtype
                )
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
            # Materialize the broadcast result before it is consumed on every rank.
            if sync_result.device.type == "tpu":
                synchronize_tensors([sync_result], wait=False)
            return sync_result

        executor_cls._tpu_orig_sync_final_result = orig_sync_fn
        executor_cls._sync_final_result = _sync_final_result
    logger.info(
        "Applied TPU patch: host (gloo) MAX all_reduce and integer metadata "
        "all_gather/broadcast for distributed tile-parallel VAE."
    )


_WAN_VAE_REPLICATED_ENCODE_PATCHED = "_tpu_wan_vae_replicated_encode_patched"


def _patch_wan_vae_replicated_encode() -> None:
    # TODO: Remove once the distributed Wan VAE encode hang on TPU is understood
    # and fixed (cause not found yet), and auto-enabled decode tiling does not
    # force tiled encode on TPU.
    if not _wan_vae_multichip_patches_enabled():
        return
    try:
        from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import (
            DistributedAutoencoderKLWan,
        )
    except ImportError:
        return
    from diffusers.models.autoencoders import AutoencoderKLWan

    if getattr(
        DistributedAutoencoderKLWan.tiled_encode,
        _WAN_VAE_REPLICATED_ENCODE_PATCHED,
        False,
    ):
        return
    orig_encode = DistributedAutoencoderKLWan._encode
    orig_tiled_encode = DistributedAutoencoderKLWan.tiled_encode
    DistributedAutoencoderKLWan._tpu_orig_encode = orig_encode
    DistributedAutoencoderKLWan._tpu_orig_tiled_encode = orig_tiled_encode

    def _encode(self: Any, x: torch.Tensor) -> Any:
        prev_use_tiling = getattr(self, "use_tiling", False)
        if self.is_distributed_enabled() and prev_use_tiling:
            self.use_tiling = False
            try:
                return orig_encode(self, x)
            finally:
                self.use_tiling = prev_use_tiling
        return orig_encode(self, x)

    def _tiled_encode(self: Any, x: torch.Tensor) -> torch.Tensor:
        return AutoencoderKLWan.tiled_encode(self, x)

    setattr(_encode, _WAN_VAE_REPLICATED_ENCODE_PATCHED, True)
    setattr(_tiled_encode, _WAN_VAE_REPLICATED_ENCODE_PATCHED, True)
    DistributedAutoencoderKLWan._encode = _encode
    DistributedAutoencoderKLWan.tiled_encode = _tiled_encode
    logger.info("Applied TPU patch: replicated untiled Wan VAE encode.")


_DIFFUSION_INIT_DEVICE_WRAPPED = "_tpu_diffusion_init_device_wrapped"


def _patch_diffusion_worker_init_device() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once vLLM-Omni passes OmniDiffusionConfig (or parallel_config)
    # to OmniPlatform.set_device() or calls init_diffusion_worker_vllm_config()
    # before set_device() in DiffusionWorker.init_device().
    # -------------------------------------------------------------------------
    import functools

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
    """Route RingParallelAttention to the TPU Pallas ring attention kernel."""
    import functools

    from vllm_omni.diffusion.attention.parallel.ring import RingParallelAttention

    from vllm_omni_torchtpu.attention import (
        can_run_tpu_ring_attention,
        check_ring_rank_layout,
        tpu_ring_flash_attention,
        uses_tpu_flash_diffusion_backend,
    )

    if not getattr(RingParallelAttention.__init__, _RING_ATTENTION_PATCHED, False):
        orig_init = RingParallelAttention.__init__

        @functools.wraps(orig_init)
        def _tpu_ring_init(
            self: Any,
            sp_group: Any,
            attn_backend_pref: str | None = None,
            attn_backend_explicit: bool = False,
        ) -> None:
            orig_init(
                self,
                sp_group,
                attn_backend_pref=attn_backend_pref,
                attn_backend_explicit=attn_backend_explicit,
            )
            ring_size = int(self._sp_group.ring_world_size)
            if ring_size > 1:
                if not uses_tpu_flash_diffusion_backend(self.attn_backend_pref):
                    raise NotImplementedError(
                        "Ring attention layer does not fit the TPU Pallas ring "
                        f"kernel (attn_backend_pref={self.attn_backend_pref}), "
                        "and vLLM-Omni's RingParallelAttention "
                        "(torch.distributed P2P sends) is not supported on TPU."
                    )
                check_ring_rank_layout(
                    self._sp_group,
                    ring_size,
                    int(self._sp_group.ulysses_world_size),
                )

        setattr(_tpu_ring_init, _RING_ATTENTION_PATCHED, True)
        RingParallelAttention.__init__ = _tpu_ring_init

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
                details = (
                    f"dtype={query.dtype}, causal={causal}, "
                    f"attn_backend_pref={self.attn_backend_pref}, "
                    f"metadata={type(attn_metadata).__name__}"
                )
                if int(self._sp_group.ring_world_size) > 1:
                    raise NotImplementedError(
                        "Ring attention call does not fit the TPU Pallas ring "
                        f"kernel ({details}), and vLLM-Omni's RingParallelAttention "
                        "(torch.distributed P2P sends) is not supported on TPU."
                    )
                logger.warning_once(
                    "Ring attention call does not fit the TPU Pallas ring kernel "
                    "(%s); falling back to vLLM-Omni RingParallelAttention "
                    "(ring_world_size is 1, so no K/V exchange).",
                    details,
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
            ring_size = int(sp_group.ring_world_size)
            uly_size = int(sp_group.ulysses_world_size)
            check_ring_rank_layout(sp_group, ring_size, uly_size)
            kv_seq_len: int | None = None
            try:
                from vllm_omni.diffusion.forward_context import (
                    get_forward_context,
                    is_forward_context_available,
                )

                if is_forward_context_available():
                    ctx = get_forward_context()
                    orig_seq = getattr(ctx, "sp_original_seq_len", None)
                    pad_size = getattr(ctx, "sp_padding_size", 0) or 0
                    ring_shard_padded = bool(
                        getattr(ctx, "sp_ring_shard_padded", False)
                    )
                    if (
                        ring_shard_padded
                        and pad_size > 0
                        and orig_seq is not None
                        and orig_seq % ring_size == 0
                        and query.shape[1] == key.shape[1]
                    ):
                        shard_real = int(orig_seq) // ring_size
                        if 0 < shard_real < key.shape[1]:
                            kv_seq_len = shard_real
            except ImportError:
                pass
            return tpu_ring_flash_attention(
                query,
                key,
                value,
                softmax_scale,
                ring_size=ring_size,
                uly_size=uly_size,
                qk_prescaled=bool(getattr(self, "_tpu_qk_prescaled", False)),
                kv_seq_len=kv_seq_len,
            )

        setattr(_tpu_run_attention, _RING_ATTENTION_PATCHED, True)
        RingParallelAttention.run_attention = _tpu_run_attention

    logger.info("Applied TPU patch: Pallas ring diffusion attention.")


_DIST_CONV_OUT_LANE_PADDING_PATCHED = "_tpu_dist_conv_out_lane_padding_patched"


def _patch_wan_dist_vae_conv_out_lane_padding() -> None:
    """Lane-dense 128-ch conv_out padding for spatial-shard WanDistCausalConv3d.

    Opt-in via VLLM_OMNI_WAN_VAE_DIST_CONV_OUT_LANE_PAD=1 (off by default).
    Extends _patch_wan_vae_conv_out_lane_padding to wan_spatial_shard's
    WanDistCausalConv3d, which wraps WanCausalConv3d and otherwise bypasses
    128-lane output padding under spatial_shard_{height,width} decode.
    """
    if not env_bool("VLLM_OMNI_WAN_VAE_DIST_CONV_OUT_LANE_PAD", False)():
        return
    try:
        from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard
    except ImportError:
        return

    conv_cls = getattr(wan_spatial_shard, "WanDistCausalConv3d", None)
    if conv_cls is None:
        logger.warning(
            "Skipping TPU patch: wan_spatial_shard has no WanDistCausalConv3d."
        )
        return

    orig_conv_forward = conv_cls._conv_forward
    if getattr(orig_conv_forward, _DIST_CONV_OUT_LANE_PADDING_PATCHED, False):
        return

    def _lane_dense_dist_conv_forward(
        self: Any,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.out_channels != 3:
            return orig_conv_forward(self, input, weight, bias)
        weight_src = (weight.data_ptr(), weight.dtype)
        if self._tpu_padded_weight_src != weight_src:
            pad_rows = _TPU_LANE_WIDTH - weight.shape[0]
            self._tpu_padded_weight = torch.cat(
                [weight, weight.new_zeros((pad_rows, *weight.shape[1:]))], dim=0
            )
            self._tpu_padded_bias = (
                None
                if bias is None
                else torch.cat([bias, bias.new_zeros(pad_rows)], dim=0)
            )
            self._tpu_padded_weight_src = weight_src
        out = orig_conv_forward(
            self, input, self._tpu_padded_weight, self._tpu_padded_bias
        )
        return out[:, : self.out_channels]

    setattr(_lane_dense_dist_conv_forward, _DIST_CONV_OUT_LANE_PADDING_PATCHED, True)
    conv_cls._tpu_padded_weight_src = None
    conv_cls._conv_forward = _lane_dense_dist_conv_forward
    logger.info(
        "Applied TPU patch: lane-dense output padding for WanDistCausalConv3d conv_out."
    )


_WAN_VAE_FAST_UPSAMPLE_PATCHED = "_tpu_wan_vae_fast_upsample_patched"


def _parse_int_scale_2d(scale_factor: Any) -> tuple[int, int] | None:
    if isinstance(scale_factor, (int, float)):
        val = float(scale_factor)
        if val >= 1.0 and val.is_integer():
            iv = int(val)
            return (iv, iv)
        return None
    if isinstance(scale_factor, tuple) and len(scale_factor) == 2:
        a, b = scale_factor
        if (
            isinstance(a, (int, float))
            and isinstance(b, (int, float))
            and float(a) >= 1.0
            and float(b) >= 1.0
            and float(a).is_integer()
            and float(b).is_integer()
        ):
            return (int(a), int(b))
    return None


def _patch_wan_vae_fast_upsample() -> None:
    """Bit-exact BF16 broadcast+reshape for integer nearest(-exact) WanUpsample.

    Opt-in via VLLM_OMNI_WAN_VAE_FAST_UPSAMPLE=1 (off by default).
    Upstream WanUpsample casts bf16 -> fp32 -> bf16 around nearest-exact
    upsampling, which performs zero arithmetic (pure 2x2 pixel replication) and
    emits a SparseCore gather on TPU. Replacing integer 2D nearest(-exact) with
    unsqueeze/expand/reshape in x.dtype is 100% bit-identical.
    """
    if not env_bool("VLLM_OMNI_WAN_VAE_FAST_UPSAMPLE", False)():
        return
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanUpsample

    orig_forward = WanUpsample.forward
    if getattr(orig_forward, _WAN_VAE_FAST_UPSAMPLE_PATCHED, False):
        return

    def _fast_upsample_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
        if (
            self.size is None
            and self.mode in ("nearest", "nearest-exact")
            and x.ndim == 4
        ):
            scales = _parse_int_scale_2d(self.scale_factor)
            if scales is not None:
                sh, sw = scales
                n, c, h, w = x.shape
                return (
                    x.unsqueeze(-2)
                    .unsqueeze(-1)
                    .expand(n, c, h, sh, w, sw)
                    .reshape(n, c, h * sh, w * sw)
                )
        return orig_forward(self, x)

    setattr(_fast_upsample_forward, _WAN_VAE_FAST_UPSAMPLE_PATCHED, True)
    WanUpsample._tpu_orig_forward = orig_forward
    WanUpsample.forward = _fast_upsample_forward
    logger.info("Applied TPU patch: bit-exact BF16 broadcast+reshape for WanUpsample.")


_WAN_VAE_FUNCTIONAL_ASSEMBLE_PATCHED = "_tpu_wan_vae_functional_assemble_patched"


_HALO_RANK_STATE_CACHE: dict[
    tuple[int, int, torch.device, torch.dtype],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


def _get_halo_rank_state(
    rank: int,
    world_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cached materialized per-rank device scalars for identical SPMD HLO."""
    key = (rank, world_size, device, dtype)
    state = _HALO_RANK_STATE_CACHE.get(key)
    if state is None:
        prev_idx = torch.tensor([max(rank - 1, 0)], dtype=torch.int32, device=device)
        next_idx = torch.tensor(
            [min(rank + 1, world_size - 1)], dtype=torch.int32, device=device
        )
        top_mask = torch.tensor(rank > 0, dtype=torch.bool, device=device)
        bottom_mask = torch.tensor(
            rank < world_size - 1, dtype=torch.bool, device=device
        )
        zero = torch.zeros((), dtype=dtype, device=device)
        state = (prev_idx, next_idx, top_mask, bottom_mask, zero)
        if device.type == "tpu":
            # Materialize once before caching so deferred DEFER_AND_FUSE graphs
            # never reuse unmaterialized lazy scalar nodes across chunks.
            synchronize_tensors(list(state), wait=True)
        _HALO_RANK_STATE_CACHE[key] = state
    return state


def _functional_halo_cat(
    wan_spatial_shard: Any,
    x: torch.Tensor,
    *,
    group: Any,
    halo_size: int,
    dim: int,
    rank: int,
    world_size: int,
) -> torch.Tensor:
    """Purely functional, SPMD-uniform all-gather halo cat (0-ULP, zero copy_).

    All ranks gather into a single stacked tensor and select their neighbor
    halo / boundary zero through cached materialized device scalars
    (``index_select`` + ``torch.where``) so ranks 0, 1..W-2, and W-1 compile
    identical HLO graphs without cross-rank collective reordering under
    DEFER_AND_FUSE.
    """
    top_edge = wan_spatial_shard._narrow_along_dim(x, dim, 0, halo_size)
    bottom_edge = wan_spatial_shard._narrow_along_dim(
        x, dim, x.shape[dim] - halo_size, halo_size
    )
    local_edges = torch.stack([top_edge, bottom_edge]).contiguous()
    all_gather_into_tensor = getattr(
        wan_spatial_shard.dist, "all_gather_into_tensor", None
    )
    if all_gather_into_tensor is not None:
        stacked = torch.empty(
            (world_size, *local_edges.shape),
            dtype=local_edges.dtype,
            device=local_edges.device,
        )
        all_gather_into_tensor(stacked, local_edges, group=group)
    else:
        edges = [torch.empty_like(local_edges) for _ in range(world_size)]
        wan_spatial_shard.dist.all_gather(edges, local_edges, group=group)
        stacked = torch.stack(edges, dim=0)

    prev_idx, next_idx, top_mask, bottom_mask, zero = _get_halo_rank_state(
        rank, world_size, x.device, x.dtype
    )
    top_src = stacked.index_select(0, prev_idx).squeeze(0)[1]
    bottom_src = stacked.index_select(0, next_idx).squeeze(0)[0]
    top_halo = torch.where(top_mask, top_src, zero)
    bottom_halo = torch.where(bottom_mask, bottom_src, zero)
    return torch.cat([top_halo, x, bottom_halo], dim=dim)


def _patch_wan_vae_functional_assemble() -> None:
    """Functional WanDistCausalConv3d/WanDistConv2d padding + halo exchange on TPU.

    Opt-in via VLLM_OMNI_WAN_VAE_FUNCTIONAL_ASSEMBLE=1 (off by default).
    Upstream WanDistCausalConv3d._assemble_input and halo_exchange allocate a
    buffer and fill padding, cache, interior, and neighbor halos via up to 9
    in-place slice ``.zero_()`` / ``.copy_()`` calls per conv. On TPU
    DEFER_AND_FUSE those slice mutations lower to ``as_strided_inverse``
    (dynamic-update-slice), flush the graph ~645 times per 81-frame decode, and
    expose ~688 ms of SparseCore data-formatting waits. Replacing them with
    functional ``torch.cat`` + ``F.pad`` produces byte-for-byte identical
    tensors (0-ULP) with zero ``as_strided_inverse`` ops.
    """
    if not env_bool("VLLM_OMNI_WAN_VAE_FUNCTIONAL_ASSEMBLE", False)():
        return

    try:
        from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard
    except ImportError:
        return

    conv3d_cls = getattr(wan_spatial_shard, "WanDistCausalConv3d", None)
    conv2d_cls = getattr(wan_spatial_shard, "WanDistConv2d", None)
    orig_halo_exchange = getattr(wan_spatial_shard, "halo_exchange", None)
    if conv3d_cls is None or orig_halo_exchange is None:
        logger.warning(
            "Skipping TPU patch: wan_spatial_shard missing WanDistCausalConv3d or "
            "halo_exchange."
        )
        return

    if getattr(conv3d_cls._assemble_input, _WAN_VAE_FUNCTIONAL_ASSEMBLE_PATCHED, False):
        return

    import torch.nn.functional as F

    orig_conv3d_assemble = conv3d_cls._assemble_input

    def _functional_conv3d_assemble(
        self: Any, x: torch.Tensor, cache_x: torch.Tensor | None
    ) -> tuple[torch.Tensor, int]:
        pad_w0, pad_w1, pad_h0, pad_h1, pad_t0, pad_t1 = self._padding
        if cache_x is not None and pad_t0 > 0:
            if cache_x.device != x.device:
                cache_x = cache_x.to(x.device)
            cache_frames = int(cache_x.shape[2])
            pad_t0 -= cache_frames
            assert pad_t0 >= 0, "Wan temporal cache exceeds the causal padding"
            buf = torch.cat([cache_x, x], dim=2)
        else:
            assert pad_t0 >= 0, "Wan temporal cache exceeds the causal padding"
            buf = x
        if pad_w0 or pad_w1 or pad_h0 or pad_h1 or pad_t0 or pad_t1:
            buf = F.pad(buf, (pad_w0, pad_w1, pad_h0, pad_h1, pad_t0, pad_t1))

        rank, world_size = wan_spatial_shard._rank_world(self.group)
        halo = self.halo_size if world_size > 1 else 0
        dim = self.split_tensor_dim
        local_extent = int(buf.shape[dim])
        if halo > 0:
            buf = _functional_halo_cat(
                wan_spatial_shard,
                buf,
                group=self.group,
                halo_size=halo,
                dim=dim,
                rank=rank,
                world_size=world_size,
            )
        return buf, local_extent

    setattr(_functional_conv3d_assemble, _WAN_VAE_FUNCTIONAL_ASSEMBLE_PATCHED, True)
    conv3d_cls._tpu_orig_assemble_input = orig_conv3d_assemble
    conv3d_cls._assemble_input = _functional_conv3d_assemble

    def _functional_halo_exchange(
        x: torch.Tensor,
        *,
        group: Any,
        halo_size: int,
        split_dim: str = "height",
        recv_top_buf: torch.Tensor | None = None,
        recv_bottom_buf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if halo_size <= 0:
            return x, recv_top_buf, recv_bottom_buf
        rank, world_size = wan_spatial_shard._rank_world(group)
        if world_size <= 1:
            return x, recv_top_buf, recv_bottom_buf
        dim = wan_spatial_shard._spatial_dim(split_dim)
        out = _functional_halo_cat(
            wan_spatial_shard,
            x,
            group=group,
            halo_size=halo_size,
            dim=dim,
            rank=rank,
            world_size=world_size,
        )
        return out, recv_top_buf, recv_bottom_buf

    setattr(_functional_halo_exchange, _WAN_VAE_FUNCTIONAL_ASSEMBLE_PATCHED, True)
    wan_spatial_shard._tpu_orig_halo_exchange = orig_halo_exchange
    wan_spatial_shard.halo_exchange = _functional_halo_exchange

    if conv2d_cls is not None and hasattr(conv2d_cls, "_assemble_input"):
        orig_conv2d_assemble = conv2d_cls._assemble_input

        def _functional_conv2d_assemble(
            self: Any, x: torch.Tensor
        ) -> tuple[torch.Tensor, int]:
            buf = (
                F.pad(x, self._non_split_padding) if any(self._non_split_padding) else x
            )
            rank, world_size = wan_spatial_shard._rank_world(self.group)
            halo = self.halo_size if world_size > 1 else 0
            dim = self.split_tensor_dim
            local_extent = int(buf.shape[dim])
            if halo > 0:
                buf = _functional_halo_cat(
                    wan_spatial_shard,
                    buf,
                    group=self.group,
                    halo_size=halo,
                    dim=dim,
                    rank=rank,
                    world_size=world_size,
                )
            return buf, local_extent

        setattr(_functional_conv2d_assemble, _WAN_VAE_FUNCTIONAL_ASSEMBLE_PATCHED, True)
        conv2d_cls._tpu_orig_assemble_input = orig_conv2d_assemble
        conv2d_cls._assemble_input = _functional_conv2d_assemble

    logger.info(
        "Applied TPU patch: functional padding and halo exchange for Wan VAE "
        "spatial-shard decode."
    )


_WAN_CROSS_ATTN_NORM_OPT_PATCHED = "_tpu_wan_cross_attn_norm_opt_patched"
_WAN_CROSS_ATTN_TO_Q_FENCED = "_tpu_wan_cross_attn_to_q_fenced"


def _patch_wan_cross_attn_norm_opt() -> None:
    """Fix RMSNorm runtime-scalar pow(2) and isolate WanCrossAttention.to_q.

    Opt-in via VLLM_OMNI_TPU_WAN_CROSS_ATTN_NORM_OPT=1 (off by default).

    Root causes (module_1258.tt_jit_mul HLO + Stage 3b DEFER_AND_FUSE bench):
    1. ``vllm_omni.diffusion.layers.norm.RMSNorm.forward_native`` uses
       ``x.pow(2)``, which torch_tpu lowers as ``power(x, runtime_f32_param)``
       instead of ``multiply(x, x)``, emitting transcendental ``exp(p*log(|x|))``
       inside the ``attn2.to_q`` (96.8M f32 elems) and ``attn2.to_k`` (2.6M f32
       elems) matmul epilogues. Replacing ``x.pow(2)`` with exact FP32 ``x * x``
       eliminates ``power()`` everywhere (installed on ``RMSNorm.forward`` too so
       instances constructed before ``apply_omni_model_specific_patches()`` also
       use it).
    2. XLA fuses both upstream ``norm2`` LayerNorm apply (LHS operand, recomputed
       per N-tile) and downstream ``norm_q`` sum-of-squares reduction into
       ``WanCrossAttention.to_q``. Inserting XLA optimization barriers strictly
       before and after ``WanCrossAttention.to_q`` (leaving small S=512 ``to_k``
       and ``to_v`` untouched) separates ``norm2``, ``to_q``, and ``norm_q`` into
       clean fusions (1.284x on S=18900, ~-1.035 s E2E at P-state 7).
    """
    if not env_bool("VLLM_OMNI_TPU_WAN_CROSS_ATTN_NORM_OPT", False)():
        return

    from vllm_omni.diffusion.layers.norm import RMSNorm
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanCrossAttention,
    )

    if not getattr(RMSNorm.forward, _WAN_CROSS_ATTN_NORM_OPT_PATCHED, False):
        orig_rms_forward = RMSNorm.forward
        orig_rms_native = RMSNorm.forward_native
        RMSNorm._tpu_orig_forward = orig_rms_forward
        RMSNorm._tpu_orig_forward_native = orig_rms_native

        def _tpu_rmsnorm_forward_native(
            self: Any,
            x: torch.Tensor,
            residual: torch.Tensor | None = None,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            if residual is not None:
                residual = residual + x
                x = residual
            input_dtype = x.dtype
            x = x.to(torch.float32)
            variance = (x * x).mean(-1, keepdim=True)
            out = x * torch.rsqrt(variance + self.variance_epsilon)
            out = self.weight.to(torch.float32) * out
            out = out.to(input_dtype)
            return (out, residual) if residual is not None else out

        def _tpu_rmsnorm_forward(
            self: Any,
            x: torch.Tensor,
            residual: torch.Tensor | None = None,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            return _tpu_rmsnorm_forward_native(self, x, residual)

        setattr(_tpu_rmsnorm_forward_native, _WAN_CROSS_ATTN_NORM_OPT_PATCHED, True)
        setattr(_tpu_rmsnorm_forward, _WAN_CROSS_ATTN_NORM_OPT_PATCHED, True)
        RMSNorm.forward_native = _tpu_rmsnorm_forward_native
        RMSNorm.forward = _tpu_rmsnorm_forward

    use_to_q_barrier = env_bool("VLLM_OMNI_TPU_WAN_CROSS_ATTN_TO_Q_BARRIER", True)()
    if use_to_q_barrier and not getattr(
        WanCrossAttention.forward, _WAN_CROSS_ATTN_NORM_OPT_PATCHED, False
    ):
        orig_cross_forward = WanCrossAttention.forward
        WanCrossAttention._tpu_orig_forward = orig_cross_forward

        def _fenced_cross_attn_forward(
            self: Any, *args: Any, **kwargs: Any
        ) -> torch.Tensor:
            to_q = getattr(self, "to_q", None)
            if to_q is not None and not getattr(
                to_q.forward, _WAN_CROSS_ATTN_TO_Q_FENCED, False
            ):
                orig_to_q_forward = to_q.forward

                def _fenced_to_q_forward(
                    x: torch.Tensor, *q_args: Any, **q_kwargs: Any
                ) -> Any:
                    if x.device.type == "tpu":
                        barrier = _optimization_barrier_op()
                        x = barrier(x)
                        out = orig_to_q_forward(x, *q_args, **q_kwargs)
                        if isinstance(out, tuple):
                            return (barrier(out[0]), *out[1:])
                        return barrier(out)
                    return orig_to_q_forward(x, *q_args, **q_kwargs)

                setattr(_fenced_to_q_forward, _WAN_CROSS_ATTN_TO_Q_FENCED, True)
                to_q._tpu_orig_forward = orig_to_q_forward
                to_q.forward = _fenced_to_q_forward
            return orig_cross_forward(self, *args, **kwargs)

        setattr(_fenced_cross_attn_forward, _WAN_CROSS_ATTN_NORM_OPT_PATCHED, True)
        WanCrossAttention.forward = _fenced_cross_attn_forward

    logger.info(
        "Applied TPU patch: exact FP32 x*x RMSNorm%s.",
        " and WanCrossAttention.to_q fusion barriers" if use_to_q_barrier else "",
    )


_WAN_NORM3_DMINOR_FENCE_PATCHED = "_tpu_wan_norm3_dminor_fence_patched"
_WAN_NORM3_DMINOR_FENCED = "_tpu_wan_norm3_dminor_fenced"


def _wan_pin_dminor_jax(x: Any) -> Any:
    """Constrain a 3D activation tensor to D-minor ``(0, 1, 2)`` major-to-minor."""
    from jax.experimental.layout import Layout, with_layout_constraint

    return with_layout_constraint(x, Layout((0, 1, 2)))


@run_once
def _wan_pin_dminor_op() -> Any:
    """Build the torch custom op pinning 3D ``(B, S, D)`` activations D-minor."""
    import jax  # noqa: F401
    from torch.tpu import pallas

    def wan_pin_dminor(x: jax.Array) -> jax.Array:
        return _wan_pin_dminor_jax(x)

    op = pallas.jax_op("pallas::wan_pin_dminor", wan_pin_dminor)
    op.register_fake(lambda x: x.new_empty(x.shape))
    return op


def _patch_wan_norm3_dminor_fence() -> None:
    """Pin ``WanTransformerBlock.norm3`` D-minor and fence its output from FFN.

    Opt-in via ``VLLM_OMNI_TPU_WAN_NORM3_DMINOR_FENCE=1`` (off by default).

    Root cause (module_1571 / module_1546 XProf + HLO audit):
    1. Both self- and cross-attention Pallas kernels emit S-minor outputs, so
       XLA lowers ``attn1.to_out + resid`` and ``attn2.to_out + resid`` in
       ``{1,2,0}`` (S-minor). That pulls ``norm3`` into ``{0,1}``, triggering
       three serial exposed SparseCore layout transposes per block: ``SC.2``
       (``norm3`` S->D before ``ffn_up``), ``SC.1`` (``ffn_down`` D->S for
       the FFN skip add), and ``SC.cloned.1`` (block output S->D at ``ROOT``).
    2. Constraining ``norm3`` input to D-minor ``Layout((0, 1, 2))`` (HLO
       ``{2,1,0}``) keeps ``attn1/2.to_out + resid``, ``norm2``, ``norm3``,
       ``ffn``, and ``ROOT`` uniformly D-minor (0 SC calls), while fencing
       ``norm3`` output with ``_optimization_barrier_op()`` stops XLA from
       recomputing ``norm3`` inside every N-tile of ``ffn_up`` (letting
       ``ffn_down`` fuse the final residual add in its ``kOutput`` epilogue).
    """
    if not env_bool("VLLM_OMNI_TPU_WAN_NORM3_DMINOR_FENCE", False)():
        return

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    if getattr(WanTransformerBlock.forward, _WAN_NORM3_DMINOR_FENCE_PATCHED, False):
        return

    orig_block_forward = WanTransformerBlock.forward
    WanTransformerBlock._tpu_orig_norm3_dminor_forward = orig_block_forward

    def _fenced_block_forward(self: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        norm3 = getattr(self, "norm3", None)
        if norm3 is not None and not getattr(
            norm3.forward, _WAN_NORM3_DMINOR_FENCED, False
        ):
            orig_norm3_forward = norm3.forward

            def _fenced_norm3_forward(
                x: torch.Tensor, *norm_args: Any, **norm_kwargs: Any
            ) -> Any:
                if x.device.type != "tpu":
                    return orig_norm3_forward(x, *norm_args, **norm_kwargs)
                if x.ndim == 3:
                    x = _wan_pin_dminor_op()(x)
                out = orig_norm3_forward(x, *norm_args, **norm_kwargs)
                barrier = _optimization_barrier_op()
                if isinstance(out, tuple):
                    return (barrier(out[0]), *out[1:])
                return barrier(out)

            setattr(_fenced_norm3_forward, _WAN_NORM3_DMINOR_FENCED, True)
            norm3._tpu_orig_norm3_dminor_forward = orig_norm3_forward
            norm3.forward = _fenced_norm3_forward
        return orig_block_forward(self, *args, **kwargs)

    setattr(_fenced_block_forward, _WAN_NORM3_DMINOR_FENCE_PATCHED, True)
    WanTransformerBlock.forward = _fenced_block_forward
    logger.info(
        "Applied TPU patch: WanTransformerBlock.norm3 D-minor layout constraint "
        "and FFN fusion barrier."
    )


_WAN_FUSED_NORM_ADALN_PATCHED = "_tpu_wan_fused_norm_adaln_patched"
_WAN_FUSED_NORM_ADALN_WRAPPED = "_tpu_wan_fused_norm_adaln_wrapped"


@run_once
def _wan_adaln_op() -> Any:
    """Build the torch custom op for single-pass D-minor Pallas AdaLayerNorm."""
    import jax
    from torch.tpu import pallas

    from vllm_omni_torchtpu.kernels.wan_norm_adaln import wan_layer_norm_adaln

    def wan_adaln(
        x: jax.Array, scale: jax.Array, shift: jax.Array, eps: float
    ) -> jax.Array:
        return wan_layer_norm_adaln(
            x,
            scale,
            shift,
            eps=eps,
            has_adaln=True,
            has_weight=False,
            has_bias=False,
        )

    op = pallas.jax_op("pallas::wan_adaln", wan_adaln)
    op.register_fake(lambda x, scale, shift, eps: x.new_empty(x.shape))
    return op


@run_once
def _wan_layernorm_op() -> Any:
    """Build the torch custom op for single-pass D-minor Pallas LayerNorm."""
    import jax
    from torch.tpu import pallas

    from vllm_omni_torchtpu.kernels.wan_norm_adaln import wan_layer_norm_adaln

    def wan_layernorm(
        x: jax.Array, weight: jax.Array, bias: jax.Array, eps: float
    ) -> jax.Array:
        return wan_layer_norm_adaln(
            x,
            weight,
            bias,
            eps=eps,
            has_adaln=False,
            has_weight=True,
            has_bias=True,
        )

    op = pallas.jax_op("pallas::wan_layernorm", wan_layernorm)
    op.register_fake(lambda x, weight, bias, eps: x.new_empty(x.shape))
    return op


def _is_wan_norm_tensor_supported(x: Any) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and x.device.type == "tpu"
        and x.ndim == 3
        and x.shape[0] >= 1
        and x.shape[1] >= 8
        and x.shape[2] >= 128
        and x.shape[2] % 128 == 0
        and x.dtype in (torch.bfloat16, torch.float32)
    )


def _is_wan_adaln_mod_supported(t: Any, batch: int, dim: int) -> bool:
    if (
        not isinstance(t, torch.Tensor)
        or t.device.type != "tpu"
        or t.dtype not in (torch.bfloat16, torch.float32)
    ):
        return False
    if t.ndim == 1:
        return t.shape[0] == dim
    if t.ndim == 2:
        return t.shape[1] == dim and t.shape[0] == 1
    if t.ndim == 3:
        return t.shape[2] == dim and t.shape[1] == 1 and t.shape[0] in (1, batch)
    return False


def _wrap_wan_adaln_module(norm: Any, *, is_norm3: bool = False) -> None:
    if norm is None or getattr(norm.forward, _WAN_FUSED_NORM_ADALN_WRAPPED, False):
        return
    if getattr(norm, "elementwise_affine", False) or not hasattr(norm, "eps"):
        return

    orig_forward = norm.forward

    def _fused_adaln_forward(
        x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
    ) -> torch.Tensor:
        if (
            _is_wan_norm_tensor_supported(x)
            and _is_wan_adaln_mod_supported(scale, x.shape[0], x.shape[2])
            and _is_wan_adaln_mod_supported(shift, x.shape[0], x.shape[2])
        ):
            return _wan_adaln_op()(x, scale, shift, float(norm.eps))
        if (
            is_norm3
            and isinstance(x, torch.Tensor)
            and x.device.type == "tpu"
            and env_bool("VLLM_OMNI_TPU_WAN_NORM3_DMINOR_FENCE", False)()
        ):
            if x.ndim == 3:
                x = _wan_pin_dminor_op()(x)
            out = orig_forward(x, scale, shift)
            return _optimization_barrier_op()(out)
        return orig_forward(x, scale, shift)

    setattr(_fused_adaln_forward, _WAN_FUSED_NORM_ADALN_WRAPPED, True)
    if is_norm3:
        setattr(_fused_adaln_forward, _WAN_NORM3_DMINOR_FENCED, True)
    norm._tpu_orig_fused_adaln_forward = orig_forward
    norm.forward = _fused_adaln_forward


def _wrap_wan_layernorm_module(norm: Any) -> None:
    if norm is None or getattr(norm.forward, _WAN_FUSED_NORM_ADALN_WRAPPED, False):
        return
    if (
        getattr(norm, "weight", None) is None
        or getattr(norm, "bias", None) is None
        or not hasattr(norm, "eps")
    ):
        return

    orig_forward = norm.forward

    def _fused_ln_forward(x: torch.Tensor) -> torch.Tensor:
        w = getattr(norm, "weight", None)
        b = getattr(norm, "bias", None)
        if (
            _is_wan_norm_tensor_supported(x)
            and isinstance(w, torch.Tensor)
            and isinstance(b, torch.Tensor)
            and w.device.type == "tpu"
            and b.device.type == "tpu"
            and w.ndim == 1
            and b.ndim == 1
            and w.shape[0] == x.shape[2]
            and b.shape[0] == x.shape[2]
        ):
            return _wan_layernorm_op()(x, w, b, float(norm.eps))
        return orig_forward(x)

    setattr(_fused_ln_forward, _WAN_FUSED_NORM_ADALN_WRAPPED, True)
    norm._tpu_orig_fused_ln_forward = orig_forward
    norm.forward = _fused_ln_forward


def _patch_wan_fused_norm_adaln() -> None:
    """Replace ``WanTransformerBlock`` ``norm1/2/3`` with single-pass Pallas ops.

    Opt-in via ``VLLM_OMNI_TPU_WAN_FUSED_NORM_ADALN=1`` (off by default).

    Replaces XLA's two-pass HBM ``multiply_reduce_fusion`` + elementwise
    normalize/scale/shift fusions for ``norm1``, ``norm2``, and ``norm3`` with
    single-pass in-VMEM Pallas TPU kernels operating directly in D-minor
    ``Layout((0, 1, 2))`` (HLO ``{2,1,0}``), eliminating both the redundant HBM
    read passes and SparseCore D<->S transposes around ``norm1``/``norm3``.
    """
    if not env_bool("VLLM_OMNI_TPU_WAN_FUSED_NORM_ADALN", False)():
        return

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    if getattr(WanTransformerBlock.forward, _WAN_FUSED_NORM_ADALN_PATCHED, False):
        return

    orig_block_forward = WanTransformerBlock.forward
    WanTransformerBlock._tpu_orig_fused_norm_adaln_forward = orig_block_forward

    def _fused_norm_block_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        _wrap_wan_adaln_module(getattr(self, "norm1", None), is_norm3=False)
        _wrap_wan_layernorm_module(getattr(self, "norm2", None))
        _wrap_wan_adaln_module(getattr(self, "norm3", None), is_norm3=True)
        return orig_block_forward(self, *args, **kwargs)

    setattr(_fused_norm_block_forward, _WAN_FUSED_NORM_ADALN_PATCHED, True)
    WanTransformerBlock.forward = _fused_norm_block_forward
    logger.info(
        "Applied TPU patch: single-pass D-minor Pallas LayerNorm/AdaLN for "
        "WanTransformerBlock norm1/norm2/norm3."
    )


_WAN_DIT_COMPILER_OPTIONS_PATCHED = "_tpu_wan_dit_compiler_options_patched"
_VALID_XLA_OPT_LEVELS = frozenset({"O0", "O1", "O2", "O3"})


def _get_tpu_custom_compiler_options() -> Any:
    tpu_mod = getattr(torch, "tpu", None)
    compiler_mod = getattr(tpu_mod, "compiler", None)
    return getattr(compiler_mod, "custom_compiler_options", None)


def _collect_tpu_tensors(obj: Any) -> list[torch.Tensor]:
    found: list[torch.Tensor] = []
    if isinstance(obj, torch.Tensor):
        if obj.device.type == "tpu":
            found.append(obj)
        return found
    if isinstance(obj, (tuple, list)):
        for item in obj:
            found.extend(_collect_tpu_tensors(item))
        return found
    if isinstance(obj, dict):
        for item in obj.values():
            found.extend(_collect_tpu_tensors(item))
        return found
    sample = getattr(obj, "sample", None)
    if isinstance(sample, torch.Tensor) and sample.device.type == "tpu":
        found.append(sample)
    return found


def _read_wan_dit_compiler_options() -> dict[str, str]:
    import os

    options: dict[str, str] = {}
    vmem_raw = os.environ.get("VLLM_OMNI_TPU_WAN_DIT_SCOPED_VMEM_KIB", "").strip()
    if vmem_raw and vmem_raw != "0":
        try:
            vmem_kib = int(vmem_raw)
        except ValueError as exc:
            raise ValueError(
                "VLLM_OMNI_TPU_WAN_DIT_SCOPED_VMEM_KIB must be a positive integer, "
                f"got {vmem_raw!r}"
            ) from exc
        if vmem_kib <= 0:
            raise ValueError(
                f"VLLM_OMNI_TPU_WAN_DIT_SCOPED_VMEM_KIB must be > 0, got {vmem_kib}"
            )
        options["xla_tpu_scoped_vmem_limit_kib"] = str(vmem_kib)

    opt_raw = os.environ.get("VLLM_OMNI_TPU_WAN_DIT_OPT_LEVEL", "").strip().upper()
    if opt_raw:
        if opt_raw not in _VALID_XLA_OPT_LEVELS:
            raise ValueError(
                "VLLM_OMNI_TPU_WAN_DIT_OPT_LEVEL must be one of "
                f"{sorted(_VALID_XLA_OPT_LEVELS)}, got {opt_raw!r}"
            )
        options["xla_optimization_level"] = opt_raw
    return options


def _patch_wan_dit_compiler_options() -> None:
    """Scope XLA TPU compiler options exclusively to WanTransformer3DModel.

    Opt-in via ``VLLM_OMNI_TPU_WAN_DIT_SCOPED_VMEM_KIB`` (e.g. ``49152`` or
    ``65472``) and/or ``VLLM_OMNI_TPU_WAN_DIT_OPT_LEVEL`` (e.g. ``O2``); off by
    default. Applying larger scoped VMEM and O2 optimization strictly inside
    ``WanTransformer3DModel.forward`` (flushing inputs before entry and outputs
    before exit) unlocks higher MXU utilization on wide DiT GEMMs while leaving
    8-way spatially-sharded VAE decode untouched at default 32 MiB / O1.
    """
    options = _read_wan_dit_compiler_options()
    if not options:
        return

    custom_compiler_options = _get_tpu_custom_compiler_options()
    if custom_compiler_options is None:
        logger.warning(
            "Skipping TPU patch: torch.tpu.compiler.custom_compiler_options "
            "unavailable for Wan DiT compiler options %s.",
            options,
        )
        return

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformer3DModel,
    )

    if getattr(WanTransformer3DModel.forward, _WAN_DIT_COMPILER_OPTIONS_PATCHED, False):
        return

    orig_forward = WanTransformer3DModel.forward
    WanTransformer3DModel._tpu_orig_dit_compiler_opts_forward = orig_forward
    frozen_options = dict(options)

    def _dit_compiler_opts_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        in_tpu = _collect_tpu_tensors(args)
        in_tpu.extend(_collect_tpu_tensors(kwargs))
        if not in_tpu:
            return orig_forward(self, *args, **kwargs)
        # Materialize deferred pre-DiT ops before entering the DiT scope, and
        # materialize all DiT outputs before exiting so downstream scheduler /
        # 8-way VAE ops never inherit DiT scoped_vmem / O2 settings.
        synchronize_tensors(in_tpu, wait=False)
        with custom_compiler_options(frozen_options):
            out = orig_forward(self, *args, **kwargs)
            out_tpu = _collect_tpu_tensors(out)
            if out_tpu:
                synchronize_tensors(out_tpu, wait=False)
        return out

    setattr(_dit_compiler_opts_forward, _WAN_DIT_COMPILER_OPTIONS_PATCHED, True)
    WanTransformer3DModel.forward = _dit_compiler_opts_forward
    logger.info(
        "Applied TPU patch: DiT-scoped compiler options %s for WanTransformer3DModel.",
        frozen_options,
    )
