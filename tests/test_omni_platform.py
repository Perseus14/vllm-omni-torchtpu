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
import math
import os
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from diffusers.pipelines.ltx2.vocoder import UpSample1d
from vllm_omni.diffusion import data as diffusion_data
from vllm_omni.diffusion import ipc
from vllm_omni.diffusion.attention import layer as attn_layer
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl
from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.attention.parallel.ring import RingParallelAttention
from vllm_omni.diffusion.data import (
    DiffusionOutput,
    DiffusionParallelConfig,
    OmniDiffusionConfig,
)
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.layers.norm import RMSNorm
from vllm_omni.diffusion.layers.rope import RotaryEmbeddingWan
from vllm_omni.diffusion.models.ltx2 import (
    ltx2_components,
    ltx2_runtime,
    ltx2_transformer,
)
from vllm_omni.diffusion.models.qwen_image import qwen_image_transformer
from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
    ColumnParallelGELU,
    WanSelfAttention,
)
from vllm_omni.diffusion.worker import input_batch
from vllm_omni.diffusion.worker.diffusion_worker import WorkerProc
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

from tests.omni_test_utils import restore_class_attrs
from vllm_omni_torchtpu import (
    patches,
    register_omni_general_plugins,
    register_omni_tpu_platform,
)
from vllm_omni_torchtpu import rope as omni_rope
from vllm_omni_torchtpu.attention import (
    Q_PRESCALED_LOG2_KEY,
    TpuFlashAttentionBackend,
    TpuFlashAttentionImpl,
    TpuSDPABackend,
    TpuSDPAImpl,
)
from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import LOG2_E
from vllm_omni_torchtpu.patches import (
    _BWE_FILTER_CPU_RESTORE_PATCHED,
    _D2H_STREAM_PATCHED,
    _MASTER_PORT_RANGE_PATCHED,
    _SDPA_FALLBACK_PATCHED,
    _VOCODER_CPU_INIT_PATCHED,
    _WAIT_DEVICE_READY_PATCHED,
    _WARMUP_SYNC_PATCHED,
    _patch_diffusion_master_port_range,
    _patch_diffusion_output_wait_device_ready,
    _patch_diffusion_startup_warmup_sync,
    _patch_diffusion_worker_d2h_stream,
    _patch_ltx2_vocoder_cpu_init,
    _patch_sdpa_fallback_dispatch,
    _patch_wan_fused_qk_norm_rope,
    apply_omni_model_specific_patches,
    apply_omni_tpu_patches,
)
from vllm_omni_torchtpu.patches import qwen_image as qwen_image_patches
from vllm_omni_torchtpu.patches.ltx2 import (
    _SPLIT_ROPE_PATCHED,
    _patch_ltx2_split_rope,
)
from vllm_omni_torchtpu.patches.qwen_image import (
    _QWEN_ENCODER_MASK_CACHE_MAXSIZE,
    _QWEN_IMAGE_FORWARD_PARAMS,
    _QWEN_IMAGE_MASK_ONCE_PATCHED,
    _QWEN_INPUT_BATCH_REFRESH_PATCHED,
    _STEP_ENTRY_FLUSH_HOOK_REGISTERED,
    _patch_qwen_image_mask_once,
    _resolve_qwen_encoder_mask,
)
from vllm_omni_torchtpu.patches.wan_vae_multichip import (
    _patch_wan_vae_halo_allgather,
    apply_wan_vae_multichip_patches,
)
from vllm_omni_torchtpu.platform import OmniTpuPlatform
from vllm_omni_torchtpu.rope import (
    _pair_swap_matrix,
    apply_rotary_pair_swap,
    can_fuse_qk_norm_rope,
    rotary_embedding_wan_forward,
    split_rope_natural_tables,
    wan_self_attention_fused,
)

# The patches rebind these upstream functions in place, and the first
# apply_omni_model_specific_patches() call in the session installs them for
# good. Tests that reinstall a patch start from the functions captured here,
# at collection, before any test has run.
_UPSTREAM_SDPA_FORWARD = SDPAImpl.forward
_UPSTREAM_SDPA_FORWARD_OOT = SDPAImpl.forward_oot
_UPSTREAM_ROPE_FORWARD = ltx2_transformer.LTX2AudioVideoRotaryPosEmbed.forward
_UPSTREAM_APPLY_SPLIT_ROTARY_EMB = ltx2_transformer.apply_split_rotary_emb
_UPSTREAM_RESTORE_BWE_FILTER = ltx2_runtime._restore_ltx_bwe_resampler_filter
_UPSTREAM_QWEN_IMAGE_FORWARD = (
    qwen_image_transformer.QwenImageTransformer2DModel.forward
)
_UPSTREAM_INPUT_BATCH_REFRESH = input_batch.InputBatch._refresh_static_fields
_UPSTREAM_WAIT_DEVICE_READY = DiffusionOutput._wait_device_ready
_UPSTREAM_SETTLE_PORT = OmniDiffusionConfig.settle_port
_UPSTREAM_WAN_SELF_ATTN_FORWARD = WanSelfAttention.forward


def test_register_omni_tpu_platform(monkeypatch):
    monkeypatch.setattr("vllm_omni_torchtpu.get_num_chips", lambda: 0)
    assert register_omni_tpu_platform() is None

    monkeypatch.setattr("vllm_omni_torchtpu.get_num_chips", lambda: 8)
    assert register_omni_tpu_platform() == "vllm_omni_torchtpu.platform.OmniTpuPlatform"


def test_general_plugin_is_noop_without_tpu(monkeypatch):
    def _unpatched(self):
        return None

    monkeypatch.setattr(DiffusionEngine, "run_startup_warmup", _unpatched)
    monkeypatch.setattr("vllm_omni_torchtpu.get_num_chips", lambda: 0)
    register_omni_general_plugins()
    assert DiffusionEngine.run_startup_warmup is _unpatched


@pytest.mark.parametrize(
    "vllm_plugins",
    [
        None,
        "torchtpu,torchtpu_omni",
        "torchtpu,torchtpu_omni,torchtpu_layers,vllm_omni_register_models",
    ],
    ids=["unset", "minimal_allowlist", "full_allowlist"],
)
def test_general_plugin_patches_warmup_sync_cold_import(vllm_plugins):
    # A fresh process on a (simulated) TPU host in which vLLM-Omni loads its
    # general plugins, as StageDiffusionProc.run_diffusion_proc does before
    # building the engine, patches DiffusionEngine.run_startup_warmup.
    probe_path = Path(__file__).with_name("_cold_import_general_plugin_probe.py")
    env = os.environ.copy()
    if vllm_plugins is None:
        env.pop("VLLM_PLUGINS", None)
    else:
        env["VLLM_PLUGINS"] = vllm_plugins
    result = subprocess.run(
        [sys.executable, str(probe_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=True,
    )
    # load_omni_plugins_by_group logs failures without raising, so rc=0 misses them.
    for error in ("ImportError", "RecursionError", "Failed to load plugin"):
        assert error not in result.stderr, result.stderr


def test_vllm_platform_accepts_omni_knobs():
    # vLLM-Omni's stages run EngineArgs.create_engine_config, which validates
    # the environment through vLLM's current_platform: TpuPlatform here, while
    # OmniTpuPlatform is only current_omni_platform.
    from vllm.platforms import current_platform

    assert isinstance(current_platform, TpuPlatform)
    assert not isinstance(current_platform, OmniTpuPlatform)
    with patch.dict(os.environ, {"VLLM_OMNI_FOO": "1"}, clear=True):
        current_platform.validate_environ(hard_fail=True)


def test_platform_attributes():
    platform = OmniTpuPlatform()
    assert platform.device_name == "tpu"
    assert platform.device_type == "tpu"
    assert platform.dist_backend == "gloo"
    assert platform.supports_torch_inductor() is False
    assert platform.supports_diffusion_dense_flash_attention() is False
    assert (
        platform.get_diffusion_attn_backend_cls(None, 64)
        == "vllm_omni_torchtpu.attention.TpuFlashAttentionBackend"
    )
    assert (
        platform.get_diffusion_attn_backend_cls("FLASH_ATTN_3_HUB", 64)
        == "vllm_omni_torchtpu.attention.TpuFlashAttentionBackend"
    )
    for name in ("SDPA", "TPU_SDPA", "torch_sdpa"):
        assert (
            platform.get_diffusion_attn_backend_cls(name, 64)
            == "vllm_omni_torchtpu.attention.TpuSDPABackend"
        )
    with patch("torch.device") as mock_dev:
        platform.get_torch_device()
        mock_dev.assert_called_once_with("tpu")


def test_rope_pair_swap_matches_native():
    torch.manual_seed(0)
    rope = RotaryEmbeddingWan(is_neox_style=False, half_head_dim=True)
    x = torch.randn(1, 24, 3, 16)
    cos = torch.randn(1, 24, 1, 8)
    sin = torch.randn(1, 24, 1, 8)
    torch.testing.assert_close(
        apply_rotary_pair_swap(x, cos, sin), rope.forward_native(x, cos, sin)
    )
    x_bf16, cos_bf16, sin_bf16 = (
        x.bfloat16(),
        cos.bfloat16(),
        sin.bfloat16(),
    )
    torch.testing.assert_close(
        apply_rotary_pair_swap(x_bf16, cos_bf16, sin_bf16),
        rope.forward_native(x_bf16, cos_bf16, sin_bf16),
        rtol=0,
        atol=0,
    )


def test_rope_patch_installed():
    apply_omni_model_specific_patches()
    assert RotaryEmbeddingWan.forward is rotary_embedding_wan_forward
    # Interleaved half-dim calls use apply_rotary_pair_swap (bit-exact in bf16).
    rope = RotaryEmbeddingWan(is_neox_style=False, half_head_dim=True)
    x = torch.randn(1, 4, 2, 8, dtype=torch.bfloat16)
    cos = torch.randn(1, 4, 1, 4, dtype=torch.bfloat16)
    sin = torch.randn(1, 4, 1, 4, dtype=torch.bfloat16)
    torch.testing.assert_close(
        rope(x, cos, sin), rope.forward_native(x, cos, sin), rtol=0, atol=0
    )

    # Non-half-dim or Neox calls delegate to _forward_method.
    rope_fallback = RotaryEmbeddingWan(is_neox_style=False, half_head_dim=False)
    spy = MagicMock(wraps=rope_fallback.forward_native)
    rope_fallback._forward_method = spy
    out_fb = rope_fallback(x, cos, sin)
    spy.assert_called_once_with(x, cos, sin)
    torch.testing.assert_close(
        out_fb, rope_fallback.forward_native(x, cos, sin), rtol=0, atol=0
    )

    # f32 calls delegate to _forward_method (precision fallback).
    spy_f32 = MagicMock(wraps=rope.forward_native)
    rope._forward_method = spy_f32
    x_f32, cos_f32, sin_f32 = x.float(), cos.float(), sin.float()
    out_f32 = rope(x_f32, cos_f32, sin_f32)
    spy_f32.assert_called_once_with(x_f32, cos_f32, sin_f32)
    torch.testing.assert_close(
        out_f32, rope.forward_native(x_f32, cos_f32, sin_f32), rtol=0, atol=0
    )


def test_rope_patch_accepts_token_major_tables():
    # vLLM-Omni 0.32 (vllm-omni#8112): LingBot-World passes (tokens, D/2) tables.
    rope = RotaryEmbeddingWan(is_neox_style=False, half_head_dim=True)
    x = torch.randn(1, 4, 2, 8, dtype=torch.bfloat16)
    cos = torch.randn(4, 4, dtype=torch.bfloat16)
    sin = torch.randn(4, 4, dtype=torch.bfloat16)
    expected = rope.forward_native(x, cos[None, :, None], sin[None, :, None])
    torch.testing.assert_close(
        rotary_embedding_wan_forward(rope, x, cos, sin), expected, rtol=0, atol=0
    )


def test_tpu_flash_attention_backend(monkeypatch):
    assert TpuFlashAttentionBackend.get_name() == "TPU_FLASH_ATTN"
    assert TpuFlashAttentionBackend.get_impl_cls() is TpuFlashAttentionImpl

    mock_op = MagicMock(side_effect=lambda q, k, v, scale: q.clone())
    monkeypatch.setattr(
        "vllm_omni_torchtpu.attention._flash_attention_op", lambda: mock_op
    )
    mock_warn = MagicMock()
    monkeypatch.setattr("vllm_omni_torchtpu.attention.logger.warning_once", mock_warn)

    q = torch.randn(1, 16, 6, 16, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 6, 16, dtype=torch.bfloat16)
    v = torch.randn(1, 16, 6, 16, dtype=torch.bfloat16)

    impl = TpuFlashAttentionImpl(num_heads=6, head_size=16, softmax_scale=0.25)
    out = impl.forward(q, k, v)
    assert out.shape == (1, 16, 6, 16)
    mock_op.assert_called_once()
    assert mock_op.call_args.args[3] == 0.25
    mock_warn.assert_not_called()

    # Pre-scaled flag routes 1 / LOG2_E to the kernel; absent or empty extra
    # keeps softmax_scale.
    for meta, expected_scale in (
        (
            SimpleNamespace(attn_mask=None, extra={Q_PRESCALED_LOG2_KEY: True}),
            1.0 / LOG2_E,
        ),
        (SimpleNamespace(attn_mask=None, extra={}), 0.25),
        (SimpleNamespace(attn_mask=None, extra=None), 0.25),
    ):
        mock_op.reset_mock()
        impl.forward(q, k, v, attn_metadata=meta)
        mock_op.assert_called_once()
        assert mock_op.call_args.args[3] == expected_scale

    # 1. causal=True falls back to PyTorch SDPA with warning_once
    mock_op.reset_mock()
    impl_causal = TpuFlashAttentionImpl(
        num_heads=6, head_size=16, softmax_scale=0.25, causal=True
    )
    out_causal = impl_causal.forward(q, k, v)
    assert out_causal.shape == (1, 16, 6, 16)
    mock_op.assert_not_called()
    mock_warn.assert_called_once_with(
        "TpuFlashAttentionImpl falling back to PyTorch SDPA (%s).", "causal=True"
    )

    # 2. attn_mask is not None falls back
    mock_warn.reset_mock()
    meta = SimpleNamespace(attn_mask=torch.ones(1, 16, dtype=torch.bool))
    impl.forward(q, k, v, attn_metadata=meta)
    mock_op.assert_not_called()
    mock_warn.assert_called_once_with(
        "TpuFlashAttentionImpl falling back to PyTorch SDPA (%s).",
        "attn_mask is not None",
    )

    # 3. non-bfloat16 falls back
    mock_warn.reset_mock()
    impl.forward(q.float(), k.float(), v.float())
    mock_op.assert_not_called()
    mock_warn.assert_called_once_with(
        "TpuFlashAttentionImpl falling back to PyTorch SDPA (%s).",
        "query.dtype=torch.float32 (requires torch.bfloat16)",
    )

    # 4. uneven GQA raises, like vLLM-Omni's SDPA
    mock_warn.reset_mock()
    impl_uneven = TpuFlashAttentionImpl(
        num_heads=6, head_size=16, softmax_scale=0.25, num_kv_heads=4
    )
    k4 = torch.randn(1, 16, 4, 16, dtype=torch.bfloat16)
    v4 = torch.randn(1, 16, 4, 16, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=r"num_heads \(6\) must be a multiple"):
        impl_uneven.forward(q, k4, v4)
    mock_op.assert_not_called()
    mock_warn.assert_not_called()


@pytest.mark.parametrize("reason", ["causal", "attn_mask", "float32"])
def test_tpu_flash_attention_raises_when_prescaled_falls_back_to_sdpa(
    monkeypatch, reason
):
    mock_op = MagicMock(side_effect=lambda q, k, v, scale: q.clone())
    monkeypatch.setattr(
        "vllm_omni_torchtpu.attention._flash_attention_op", lambda: mock_op
    )
    dtype = torch.float32 if reason == "float32" else torch.bfloat16
    q = torch.randn(1, 16, 6, 16, dtype=dtype)
    k = torch.randn(1, 16, 6, 16, dtype=dtype)
    v = torch.randn(1, 16, 6, 16, dtype=dtype)
    impl = TpuFlashAttentionImpl(
        num_heads=6, head_size=16, softmax_scale=0.25, causal=(reason == "causal")
    )
    mask = torch.ones(1, 16, dtype=torch.bool) if reason == "attn_mask" else None
    meta = SimpleNamespace(attn_mask=mask, extra={Q_PRESCALED_LOG2_KEY: True})
    with pytest.raises(RuntimeError, match="Q_PRESCALED_LOG2_KEY"):
        impl.forward(q, k, v, attn_metadata=meta)
    mock_op.assert_not_called()


def test_wan_ffn_gelu_fence(monkeypatch):
    # The Wan FFN returns the GELU output passed through the XLA
    # optimization barrier (its result must be used, or XLA drops it).
    apply_omni_model_specific_patches()
    # Skip __init__ (ColumnParallelLinear requires an initialized TP group).
    ffn = object.__new__(ColumnParallelGELU)
    torch.nn.Module.__init__(ffn)
    ffn.proj = torch.nn.Linear(8, 16)
    ffn.approximate = "tanh"
    x = torch.randn(3, 8)
    want = torch.nn.functional.gelu(ffn.proj(x), approximate="tanh")
    fenced = []
    monkeypatch.setattr(
        patches,
        "_optimization_barrier_op",
        lambda: lambda t: fenced.append(t) or t * 2,
    )
    torch.testing.assert_close(ffn(x), want * 2, rtol=0, atol=0)
    assert len(fenced) == 1
    torch.testing.assert_close(fenced[0], want, rtol=0, atol=0)


def test_device_control_env_var():
    assert OmniTpuPlatform.device_control_env_var == "TPU_VISIBLE_CHIPS"


def test_shared_slicebuilder_addresses(monkeypatch):
    # Every worker derives the same list from the shared MASTER_PORT.
    monkeypatch.setenv("MASTER_PORT", "29500")
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "localhost:1")
    OmniTpuPlatform._set_shared_slicebuilder_addresses(2)
    assert (
        os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"]
        == "localhost:29501,localhost:29502"
    )
    # A correctly sized inherited list (e.g. another stage's) is replaced too.
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "a:1,b:2")
    OmniTpuPlatform._set_shared_slicebuilder_addresses(2)
    assert (
        os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"]
        == "localhost:29501,localhost:29502"
    )


def test_offload_dense_all_to_all(monkeypatch):
    flag = "--xla_tpu_enable_sparse_core_collective_offload_dense_all_to_all"
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--xla_foo=1")
    OmniTpuPlatform._offload_dense_all_to_all()
    OmniTpuPlatform._offload_dense_all_to_all()
    assert os.environ["LIBTPU_INIT_ARGS"] == f"--xla_foo=1 {flag}=true"
    # An explicit user setting wins.
    monkeypatch.setenv("LIBTPU_INIT_ARGS", f"{flag}=false")
    OmniTpuPlatform._offload_dense_all_to_all()
    assert os.environ["LIBTPU_INIT_ARGS"] == f"{flag}=false"
    monkeypatch.delenv("LIBTPU_INIT_ARGS")
    OmniTpuPlatform._offload_dense_all_to_all()
    assert os.environ["LIBTPU_INIT_ARGS"] == f"{flag}=true"


def test_dist_backend_after_world_size_pop(monkeypatch):
    # Building the worker's VllmConfig pops WORLD_SIZE after set_device; the
    # size set_device recorded must keep multi-rank groups on tpu_dist.
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("MASTER_PORT", "29500")
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "a:1,b:2")
    monkeypatch.setattr(OmniTpuPlatform, "_worker_world_size", 1)
    monkeypatch.setattr(
        OmniTpuPlatform,
        "_prepare_singlehost_tpu_env",
        staticmethod(lambda world_size: None),
    )
    monkeypatch.setattr(torch, "accelerator", MagicMock(), raising=False)
    with patch("torch.empty"), patch("torch.device"):
        OmniTpuPlatform.set_device(None)
    monkeypatch.delenv("WORLD_SIZE")
    assert OmniTpuPlatform().dist_backend == "tpu_dist"


def test_dist_backend_after_second_set_device(monkeypatch):
    # vLLM-Omni's init_distributed_environment calls set_device again after
    # init_process_group, once WORLD_SIZE is popped: multi-rank groups must
    # stay on tpu_dist and a single-rank worker on gloo.
    monkeypatch.setenv("MASTER_PORT", "29500")
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "a:1")
    monkeypatch.delenv("TPU_VISIBLE_CHIPS", raising=False)
    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)
    monkeypatch.setattr(OmniTpuPlatform, "_worker_world_size", 1)
    monkeypatch.setattr(
        OmniTpuPlatform,
        "_prepare_singlehost_tpu_env",
        staticmethod(lambda world_size: None),
    )
    monkeypatch.setattr(torch, "accelerator", MagicMock(), raising=False)
    for world_size, backend in (("8", "tpu_dist"), (None, "gloo")):
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
        if world_size is None:
            monkeypatch.delenv("WORLD_SIZE", raising=False)
        else:
            monkeypatch.setenv("WORLD_SIZE", world_size)
        with patch("torch.empty"), patch("torch.device"):
            OmniTpuPlatform.set_device(None)
            monkeypatch.delenv("WORLD_SIZE", raising=False)
            monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
            OmniTpuPlatform.set_device(None)
        assert OmniTpuPlatform._worker_world_size == int(world_size or 1)
        assert OmniTpuPlatform().dist_backend == backend


@pytest.mark.parametrize(
    "chips, rejects", [(None, False), ("0,1", False), ("1,2", True), ("2,3", True)]
)
def test_set_device_rejects_pinned_multi_rank_stage(monkeypatch, chips, rejects):
    # Ranks bind chips 0..N-1 by local rank, so a stage pinned to other chips
    # (e.g. a diffusion stage in a multi-stage pipeline) must not start.
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("MASTER_PORT", "29500")
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "localhost:1")
    if chips is None:
        monkeypatch.delenv("TPU_VISIBLE_CHIPS", raising=False)
    else:
        monkeypatch.setenv("TPU_VISIBLE_CHIPS", chips)
    monkeypatch.setattr(OmniTpuPlatform, "_worker_world_size", 1)
    monkeypatch.setattr(
        OmniTpuPlatform,
        "_prepare_singlehost_tpu_env",
        staticmethod(lambda world_size: None),
    )
    monkeypatch.setattr(torch, "accelerator", MagicMock(), raising=False)
    with patch("torch.empty"), patch("torch.device"):
        if rejects:
            with pytest.raises(ValueError, match="not supported on TPU yet"):
                OmniTpuPlatform.set_device(None)
        else:
            OmniTpuPlatform.set_device(None)


def test_memory_methods(monkeypatch):
    class MockAccelerator:
        @staticmethod
        def get_memory_info(device=None):
            return (16 * 1024**3, 32 * 1024**3)

        @staticmethod
        def max_memory_reserved(device=None):
            return 16 * 1024**3

        @staticmethod
        def max_memory_allocated(device=None):
            return 16 * 1024**3

    monkeypatch.setattr(torch, "accelerator", MockAccelerator(), raising=False)
    with patch(
        "torch_tpu._internal.utils.hardware.get_hbm_bytes_per_device",
        return_value=32 * 1024**3,
    ):
        assert OmniTpuPlatform.get_device_total_memory() == 32 * 1024**3
        assert OmniTpuPlatform.get_free_memory() == 16 * 1024**3
        assert OmniTpuPlatform.get_device_memory() == (16 * 1024**3, 32 * 1024**3)
        assert OmniTpuPlatform.max_memory_reserved() == 16 * 1024**3
        assert OmniTpuPlatform.max_memory_allocated() == 16 * 1024**3


def test_tpu_sdpa_attention_backend():
    assert TpuSDPABackend.get_name() == "TPU_SDPA"
    assert TpuSDPABackend.get_impl_cls() is TpuSDPAImpl
    assert TpuSDPABackend.supports_attention_mask() is True

    impl = TpuSDPAImpl(num_heads=4, head_size=16, softmax_scale=0.25)
    query = torch.randn(2, 8, 4, 16)
    key = torch.randn(2, 8, 4, 16)
    value = torch.randn(2, 8, 4, 16)

    res = impl.forward(query, key, value)
    assert res.shape == (2, 8, 4, 16)

    # GQA
    impl_gqa = TpuSDPAImpl(
        num_heads=8, head_size=16, softmax_scale=0.25, num_kv_heads=2
    )
    query_gqa = torch.randn(1, 16, 8, 16)
    key_gqa = torch.randn(1, 16, 2, 16)
    value_gqa = torch.randn(1, 16, 2, 16)
    res_gqa = impl_gqa.forward(query_gqa, key_gqa, value_gqa)
    assert res_gqa.shape == (1, 16, 8, 16)


@pytest.mark.parametrize(
    ("mask_kind", "expect_math"),
    [
        ("1d", True),
        ("2d", True),
        ("3d_11k", True),
        ("3d_h1k", True),
        ("3d_hqk", False),
        ("b11k", True),
        ("b11k_additive", True),
        ("b1qk", False),
        ("b1qk_additive", False),
    ],
)
def test_tpu_sdpa_masked_calls_use_math_backend(monkeypatch, mask_kind, expect_math):
    # torch_tpu 0.2.0's default SDPA lowering misreads a mask of size 1 along
    # the query dim (google-pytorch/torch_tpu#5677), so calls with such a
    # mask (including a 1D [K] mask, a 2D [B, K] mask, which becomes
    # [B, 1, 1, K], and 3D [1, 1, K] / [H, 1, K] masks) must run under
    # sdpa_kernel(MATH), while unmasked calls and full-query-dim masks (3D or
    # 4D) must not. b11k_additive is a float mask in the query dtype, for which
    # vLLM-Omni's SDPAImpl does not select MATH itself.
    from vllm_omni_torchtpu import attention as omni_attention

    backends = []
    real_sdpa_kernel = omni_attention.sdpa_kernel

    def recording_sdpa_kernel(backend):
        backends.append(backend)
        return real_sdpa_kernel(backend)

    monkeypatch.setattr(omni_attention, "sdpa_kernel", recording_sdpa_kernel)
    impl = TpuSDPAImpl(num_heads=4, head_size=16, softmax_scale=0.25)
    query = torch.randn(2, 8, 4, 16)
    key = torch.randn(2, 6, 4, 16)
    value = torch.randn(2, 6, 4, 16)
    keep = torch.arange(6) < 5
    keep_2d = keep[None, :].expand(2, -1)
    if mask_kind == "1d":
        mask = keep
    elif mask_kind == "2d":
        mask = keep_2d
    elif mask_kind == "3d_11k":
        mask = keep[None, None, :]
    elif mask_kind == "3d_h1k":
        mask = keep[None, None, :].expand(query.shape[2], 1, -1)
    elif mask_kind == "3d_hqk":
        mask = keep[None, None, :].expand(query.shape[2], query.shape[1], -1)
    elif mask_kind.startswith("b11k"):
        mask = keep_2d[:, None, None, :]
    else:
        mask = keep_2d[:, None, None, :].expand(-1, -1, query.shape[1], -1)
    if mask_kind.endswith("_additive"):
        mask = torch.zeros(mask.shape, dtype=query.dtype).masked_fill(~mask, -10000.0)

    impl.forward(query, key, value)
    impl.forward(query, key, value, SimpleNamespace(attn_mask=None))
    assert backends == []

    out = impl.forward(query, key, value, SimpleNamespace(attn_mask=mask))
    assert backends == ([omni_attention.SDPBackend.MATH] if expect_math else [])
    scores = torch.einsum("bqhd,bkhd->bhqk", query, key) * 0.25
    scores = scores.masked_fill(~keep[None, None, None, :], float("-inf"))
    ref = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(dim=-1), value)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "rope_cls_name",
    ["QwenEmbedRope", "QwenEmbedLayer3DRope"],
)
def test_qwen_image_rope_txt_freqs_clone(rope_cls_name):
    apply_omni_model_specific_patches()

    rope_cls = getattr(qwen_image_transformer, rope_cls_name)
    rope = rope_cls(theta=10000, axes_dim=[16, 56, 56], scale_rope=True)

    vid_freqs, txt_freqs = rope.forward([(1, 2, 2)], [3], torch.device("cpu"))

    assert not txt_freqs._is_view()
    assert (
        txt_freqs.untyped_storage().data_ptr()
        != rope.pos_freqs.untyped_storage().data_ptr()
    )
    # With scale_rope, text positions start at max(h // 2, w // 2) = 1.
    assert torch.equal(txt_freqs, rope.pos_freqs[1:4])
    assert txt_freqs.dtype == torch.complex64
    assert vid_freqs.shape == (4, 64)


def _make_dummy_qwen_image_transformer(
    *,
    sp_size: int = 1,
    mask_sp_padding: bool = True,
    zero_cond_t: bool = False,
):
    cls = qwen_image_transformer.QwenImageTransformer2DModel
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.parallel_config = SimpleNamespace(
        sequence_parallel_size=sp_size,
        mask_sp_padding=mask_sp_padding,
    )
    model.zero_cond_t = zero_cond_t
    model.reference_precision = False
    model.image_rope_prepare = lambda h, img_shapes, txt_seq_lens: (
        h + 1.0,
        torch.ones(h.shape[1], 4, device=h.device, dtype=h.dtype),
        torch.ones(1, 4, device=h.device, dtype=h.dtype),
    )
    model.txt_norm = lambda e: e
    model.txt_in = lambda e: e + 0.5
    model.modulate_index_prepare = lambda t, img_shapes: (
        (torch.cat([t, t * 0], dim=0), torch.zeros(1, 4, dtype=torch.int))
        if zero_cond_t
        else (t, None)
    )
    model.time_text_embed = lambda t, h, add_cond=None: t.unsqueeze(-1).expand(
        t.shape[0], h.shape[-1]
    )

    seen_masks: list[tuple[torch.Tensor | None, torch.Tensor | None]] = []

    class _DummyBlock(torch.nn.Module):
        def forward(
            self,
            *,
            hidden_states,
            encoder_hidden_states,
            encoder_hidden_states_mask,
            temb,
            image_rotary_emb,
            joint_attention_kwargs,
            modulate_index,
            hidden_states_mask,
        ):
            seen_masks.append((encoder_hidden_states_mask, hidden_states_mask))
            out_h = hidden_states + temb[: hidden_states.shape[0]].unsqueeze(1)
            if encoder_hidden_states_mask is not None:
                out_h = out_h + encoder_hidden_states_mask.float().mean(
                    dim=-1, keepdim=True
                ).unsqueeze(-1)
            if hidden_states_mask is not None:
                out_h = out_h * hidden_states_mask.unsqueeze(-1).to(out_h.dtype)
            return encoder_hidden_states, out_h

    model.transformer_blocks = torch.nn.ModuleList([_DummyBlock(), _DummyBlock()])
    model.norm_out = lambda h, temb: h + temb.unsqueeze(1)
    model.proj_out = lambda h: h * 2.0
    return model, seen_masks


@pytest.fixture
def qwen_mask_once(monkeypatch):
    cls = qwen_image_transformer.QwenImageTransformer2DModel
    monkeypatch.setattr(cls, "forward", _UPSTREAM_QWEN_IMAGE_FORWARD)
    monkeypatch.setattr(
        input_batch.InputBatch,
        "_refresh_static_fields",
        _UPSTREAM_INPUT_BATCH_REFRESH,
    )
    _patch_qwen_image_mask_once()
    assert getattr(cls.forward, _QWEN_IMAGE_MASK_ONCE_PATCHED, False)
    assert getattr(
        input_batch.InputBatch._refresh_static_fields,
        _QWEN_INPUT_BATCH_REFRESH_PATCHED,
        False,
    )
    return cls


@pytest.mark.parametrize("inference", [False, True], ids=["grad", "inference"])
def test_qwen_image_mask_once_caches_encoder_mask(
    monkeypatch, qwen_mask_once, inference
):
    model, seen_masks = _make_dummy_qwen_image_transformer()

    # Calling _patch_qwen_image_mask_once again is a no-op.
    patched_fn = qwen_mask_once.forward
    patched_refresh = input_batch.InputBatch._refresh_static_fields
    _patch_qwen_image_mask_once()
    assert qwen_mask_once.forward is patched_fn
    assert input_batch.InputBatch._refresh_static_fields is patched_refresh

    monkeypatch.setattr(
        qwen_image_transformer,
        "get_forward_context",
        lambda: SimpleNamespace(
            sp_original_seq_len=None,
            sp_padding_size=0,
            split_text_embed_in_sp=True,
        ),
    )

    all_calls = []
    orig_tensor_all = torch.Tensor.all

    def _spy_all(self, *args, **kwargs):
        all_calls.append(int(self.data_ptr()))
        return orig_tensor_all(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "all", _spy_all)

    with torch.inference_mode(inference):
        h = torch.randn(2, 8, 4)
        e = torch.randn(2, 6, 4)
        t = torch.tensor([500.0, 500.0])
        pos_mask = torch.ones((2, 6), dtype=torch.bool)
        neg_mask = torch.ones((2, 6), dtype=torch.bool)
        partial_mask = torch.ones((2, 6), dtype=torch.bool)
        partial_mask[1, 4:] = False

        # 1. All-True positive & negative masks across 4 steps: .all() runs
        # once per distinct mask tensor, blocks receive None.
        for _ in range(4):
            out_pos = model.forward(
                h,
                encoder_hidden_states=e,
                encoder_hidden_states_mask=pos_mask,
                timestep=t,
            ).sample
            out_neg = model.forward(
                h,
                encoder_hidden_states=e,
                encoder_hidden_states_mask=neg_mask,
                timestep=t,
            ).sample
        assert len(all_calls) == 2
        assert all(enc_m is None and sp_m is None for enc_m, sp_m in seen_masks)

        want_pos = _UPSTREAM_QWEN_IMAGE_FORWARD(
            model,
            h,
            encoder_hidden_states=e,
            encoder_hidden_states_mask=pos_mask,
            timestep=t,
        ).sample
        assert torch.equal(out_pos, want_pos)
        assert torch.equal(out_neg, want_pos)

        # 2. Partial-False mask across 4 steps: wrapper resolves it once (1
        # call) and passes partial_mask through to upstream forward (which runs
        # its own .all() once per step, 4 calls); blocks receive partial_mask.
        all_calls.clear()
        seen_masks.clear()
        for _ in range(4):
            out_partial = model.forward(
                h,
                encoder_hidden_states=e,
                encoder_hidden_states_mask=partial_mask,
                timestep=t,
            ).sample
        assert len(all_calls) == 5
        assert _resolve_qwen_encoder_mask(model, partial_mask) is partial_mask
        assert len(all_calls) == 5
        assert all(enc_m is partial_mask for enc_m, _ in seen_masks)

        want_partial = _UPSTREAM_QWEN_IMAGE_FORWARD(
            model,
            h,
            encoder_hidden_states=e,
            encoder_hidden_states_mask=partial_mask,
            timestep=t,
        ).sample
        assert torch.equal(out_partial, want_partial)

    if not inference:
        # In-place mutation of pos_mask invalidates cache: wrapper recomputes
        # once (1 call) and passes pos_mask through to upstream (3 calls).
        all_calls.clear()
        seen_masks.clear()
        pos_mask[0, -1] = False
        for _ in range(3):
            model.forward(
                h,
                encoder_hidden_states=e,
                encoder_hidden_states_mask=pos_mask,
                timestep=t,
            )
        assert len(all_calls) == 4
        assert _resolve_qwen_encoder_mask(model, pos_mask) is pos_mask
        assert len(all_calls) == 4
        assert all(enc_m is pos_mask for enc_m, _ in seen_masks)


def test_qwen_image_mask_once_inference_mode_cache_safety(monkeypatch, qwen_mask_once):
    model, seen_masks = _make_dummy_qwen_image_transformer()
    monkeypatch.setattr(
        qwen_image_transformer,
        "get_forward_context",
        lambda: SimpleNamespace(
            sp_original_seq_len=None,
            sp_padding_size=0,
            split_text_embed_in_sp=True,
        ),
    )

    all_calls = []
    orig_tensor_all = torch.Tensor.all

    def _spy_all(self, *args, **kwargs):
        all_calls.append(int(self.untyped_storage().data_ptr()))
        return orig_tensor_all(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "all", _spy_all)

    with torch.inference_mode():
        h = torch.randn(2, 8, 4)
        e = torch.randn(2, 4, 4)
        t = torch.tensor([500.0, 500.0])

        # Inference tensors raise on ._version and views have _base is None.
        base = torch.tensor(
            [[True, True, True, True, False, False]] * 2, dtype=torch.bool
        )
        assert base.is_inference()
        with pytest.raises(RuntimeError, match="version"):
            _ = base._version
        assert base[:, :4]._base is None

        # Fresh all-True views of the same layout hit without calling .all().
        for _ in range(3):
            model.forward(
                h,
                encoder_hidden_states=e,
                encoder_hidden_states_mask=base[:, :4],
                timestep=t,
            )
        assert len(all_calls) == 1
        assert all(enc_m is None for enc_m, _ in seen_masks)

        # Another slice on the same storage (different storage_offset, contains
        # False) misses the cache on view_a (+1 wrapper, +1 upstream) and hits
        # the cache on view_b (+0 wrapper, +1 upstream), forwarding each
        # caller's exact view object.
        seen_masks.clear()
        view_a = base[:, 2:6]
        view_b = base[:, 2:6]
        assert view_a is not view_b
        model.forward(
            h,
            encoder_hidden_states=e,
            encoder_hidden_states_mask=view_a,
            timestep=t,
        )
        model.forward(
            h,
            encoder_hidden_states=e,
            encoder_hidden_states_mask=view_b,
            timestep=t,
        )
        assert len(all_calls) == 4
        assert seen_masks[0][0] is view_a and seen_masks[2][0] is view_b

        # Bounded LRU eviction across > maxsize temporary inference tensors:
        # live entries hold strong tensor refs so their addresses cannot be
        # reused while cached, and cache size stays bounded.
        for i in range(_QWEN_ENCODER_MASK_CACHE_MAXSIZE + 4):
            tmp = torch.ones((2, 4), dtype=torch.bool)
            if i % 2 == 1:
                tmp[0, -1] = False
            seen_masks.clear()
            model.forward(
                h,
                encoder_hidden_states=e,
                encoder_hidden_states_mask=tmp,
                timestep=t,
            )
            want_mask = tmp if i % 2 == 1 else None
            assert all(enc_m is want_mask for enc_m, _ in seen_masks)
        assert len(model._tpu_encoder_mask_cache) == _QWEN_ENCODER_MASK_CACHE_MAXSIZE

        # Explicit storage invalidation (resize_(0)) sets data_ptr to 0, so a
        # freshly allocated mask cannot match the stale cache entry even if the
        # allocator reuses the freed address.
        resizable = torch.ones((2, 4), dtype=torch.bool)
        all_calls.clear()
        model.forward(
            h,
            encoder_hidden_states=e,
            encoder_hidden_states_mask=resizable,
            timestep=t,
        )
        assert len(all_calls) == 1
        old_ptr = resizable.untyped_storage().data_ptr()
        resizable.untyped_storage().resize_(0)
        cached_tensors = [entry[0] for entry in model._tpu_encoder_mask_cache.values()]
        assert any(t is resizable for t in cached_tensors)
        assert resizable.untyped_storage().data_ptr() == 0

        orig_storage_data_ptr = qwen_image_patches._storage_data_ptr
        fresh = torch.zeros(2, 4, dtype=torch.bool)
        monkeypatch.setattr(
            qwen_image_patches,
            "_storage_data_ptr",
            lambda tensor: old_ptr
            if tensor is fresh
            else orig_storage_data_ptr(tensor),
        )
        seen_masks.clear()
        model.forward(
            h,
            encoder_hidden_states=e,
            encoder_hidden_states_mask=fresh,
            timestep=t,
        )
        # 1 from resizable + 1 wrapper miss on fresh + 1 upstream on fresh.
        assert len(all_calls) == 3
        assert all(enc_m is fresh for enc_m, _ in seen_masks)


def test_qwen_image_mask_once_wrapper_passes_resolved_mask_upstream(monkeypatch):
    cls = qwen_image_transformer.QwenImageTransformer2DModel
    upstream_calls: list[dict[str, object]] = []
    sentinel = object()

    def _spy_upstream(
        self,
        hidden_states,
        encoder_hidden_states=None,
        encoder_hidden_states_mask=None,
        timestep=None,
        img_shapes=None,
        txt_seq_lens=None,
        guidance=None,
        attention_kwargs=None,
        additional_t_cond=None,
        return_dict=True,
    ):
        upstream_calls.append(
            {
                "self": self,
                "hidden_states": hidden_states,
                "encoder_hidden_states": encoder_hidden_states,
                "encoder_hidden_states_mask": encoder_hidden_states_mask,
                "timestep": timestep,
                "img_shapes": img_shapes,
                "txt_seq_lens": txt_seq_lens,
                "guidance": guidance,
                "attention_kwargs": attention_kwargs,
                "additional_t_cond": additional_t_cond,
                "return_dict": return_dict,
            }
        )
        return sentinel

    monkeypatch.setattr(cls, "forward", _spy_upstream)
    monkeypatch.setattr(
        input_batch.InputBatch,
        "_refresh_static_fields",
        _UPSTREAM_INPUT_BATCH_REFRESH,
    )
    _patch_qwen_image_mask_once()

    all_calls = []
    orig_tensor_all = torch.Tensor.all

    def _spy_all(self, *args, **kwargs):
        all_calls.append(int(self.data_ptr()))
        return orig_tensor_all(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "all", _spy_all)

    model, _ = _make_dummy_qwen_image_transformer()
    h = torch.randn(2, 8, 4)
    e = torch.randn(2, 6, 4)
    t = torch.tensor([500.0, 500.0])
    guidance = torch.tensor([3.5, 3.5])
    img_shapes = [(1, 2, 4)]
    txt_seq_lens = [6]
    attention_kwargs = {"scale": 1.0}
    additional_t_cond = torch.zeros(2, 4)
    all_true_mask = torch.ones((2, 6), dtype=torch.bool)
    partial_mask = torch.ones((2, 6), dtype=torch.bool)
    partial_mask[1, 4:] = False

    # 1. All-True mask is resolved once and None is passed upstream; all other
    # arguments and the return value are forwarded unchanged.
    for _ in range(3):
        out = model.forward(
            h,
            encoder_hidden_states=e,
            encoder_hidden_states_mask=all_true_mask,
            timestep=t,
            img_shapes=img_shapes,
            txt_seq_lens=txt_seq_lens,
            guidance=guidance,
            attention_kwargs=attention_kwargs,
            additional_t_cond=additional_t_cond,
            return_dict=False,
        )
        assert out is sentinel
    assert len(all_calls) == 1
    assert len(upstream_calls) == 3
    for call in upstream_calls:
        assert call["self"] is model
        assert call["hidden_states"] is h
        assert call["encoder_hidden_states"] is e
        assert call["encoder_hidden_states_mask"] is None
        assert call["timestep"] is t
        assert call["img_shapes"] is img_shapes
        assert call["txt_seq_lens"] is txt_seq_lens
        assert call["guidance"] is guidance
        assert call["attention_kwargs"] is attention_kwargs
        assert call["additional_t_cond"] is additional_t_cond
        assert call["return_dict"] is False

    # 2. Partial mask is resolved once by the wrapper and passed through
    # unchanged on every call.
    upstream_calls.clear()
    all_calls.clear()
    for _ in range(3):
        out = model.forward(
            h,
            encoder_hidden_states=e,
            encoder_hidden_states_mask=partial_mask,
            timestep=t,
        )
        assert out is sentinel
    assert len(all_calls) == 1
    assert len(upstream_calls) == 3
    assert all(
        call["encoder_hidden_states_mask"] is partial_mask for call in upstream_calls
    )

    # 3. None mask skips .all() and passes None upstream.
    upstream_calls.clear()
    all_calls.clear()
    model.forward(
        h,
        encoder_hidden_states=e,
        encoder_hidden_states_mask=None,
        timestep=t,
    )
    assert all_calls == []
    assert upstream_calls[0]["encoder_hidden_states_mask"] is None


def test_qwen_image_mask_once_block0_pre_hook_registered_once(
    monkeypatch, qwen_mask_once
):
    model, _ = _make_dummy_qwen_image_transformer()
    monkeypatch.setattr(
        qwen_image_transformer,
        "get_forward_context",
        lambda: SimpleNamespace(
            sp_original_seq_len=None,
            sp_padding_size=0,
            split_text_embed_in_sp=True,
        ),
    )

    h = torch.randn(2, 8, 4)
    e = torch.randn(2, 6, 4)
    t = torch.tensor([500.0, 500.0])

    block0, block1 = model.transformer_blocks[0], model.transformer_blocks[1]
    assert len(block0._forward_pre_hooks) == 0
    assert len(block1._forward_pre_hooks) == 0

    model.forward(h, encoder_hidden_states=e, timestep=t)
    assert len(block0._forward_pre_hooks) == 1
    assert len(block1._forward_pre_hooks) == 0
    assert getattr(block0, _STEP_ENTRY_FLUSH_HOOK_REGISTERED, False) is True

    # Running the patch a second time and invoking forward again must not stack
    # another pre-hook on block 0.
    _patch_qwen_image_mask_once()
    model.forward(h, encoder_hidden_states=e, timestep=t)
    assert len(block0._forward_pre_hooks) == 1
    assert len(block1._forward_pre_hooks) == 0

    # Even if the class forward is re-wrapped from upstream, the block-0 marker
    # prevents duplicate registration on an existing model.
    monkeypatch.setattr(qwen_mask_once, "forward", _UPSTREAM_QWEN_IMAGE_FORWARD)
    _patch_qwen_image_mask_once()
    model.forward(h, encoder_hidden_states=e, timestep=t)
    assert len(block0._forward_pre_hooks) == 1

    # Missing or empty transformer_blocks skips hook registration without error.
    qwen_image_patches._ensure_block0_step_entry_flush_hook(SimpleNamespace())
    qwen_image_patches._ensure_block0_step_entry_flush_hook(
        SimpleNamespace(transformer_blocks=None)
    )
    model_empty, _ = _make_dummy_qwen_image_transformer()
    model_empty.transformer_blocks = torch.nn.ModuleList()
    model_empty.forward(h, encoder_hidden_states=e, timestep=t)


def test_qwen_image_mask_once_block0_pre_hook_flushes_tpu_tensors(
    monkeypatch, qwen_mask_once
):
    model, _ = _make_dummy_qwen_image_transformer(
        sp_size=4, mask_sp_padding=True, zero_cond_t=True
    )
    monkeypatch.setattr(
        qwen_image_transformer,
        "get_forward_context",
        lambda: SimpleNamespace(
            sp_original_seq_len=6,
            sp_padding_size=2,
            split_text_embed_in_sp=True,
        ),
    )

    sync_calls: list[tuple[list[torch.Tensor], bool]] = []

    def _spy_sync(tensors, *, wait=True):
        sync_calls.append((list(tensors), wait))

    monkeypatch.setattr("vllm_torchtpu.utils.synchronize_tensors", _spy_sync)

    h = torch.randn(2, 8, 4)
    e = torch.randn(2, 5, 4)
    t = torch.tensor([250.0, 250.0])

    # 1. CPU tensors: pre-hook is a no-op and synchronize_tensors is not called.
    model.forward(h, encoder_hidden_states=e, timestep=t)
    assert len(model.transformer_blocks[0]._forward_pre_hooks) == 1
    assert sync_calls == []

    # 2. TPU tensors end-to-end: pre-hook on block 0 flushes all step-entry
    # tensors with wait=False exactly once per forward (not on block 1).
    block0_kwargs: list[dict[str, object]] = []
    orig_block0_forward = model.transformer_blocks[0].forward

    def _capture_block0_forward(**kwargs):
        block0_kwargs.append(kwargs)
        return orig_block0_forward(**kwargs)

    monkeypatch.setattr(model.transformer_blocks[0], "forward", _capture_block0_forward)
    monkeypatch.setattr(
        qwen_image_patches,
        "_is_tpu_tensor",
        lambda val: isinstance(val, torch.Tensor),
    )

    model.forward(h, encoder_hidden_states=e, timestep=t)
    assert len(sync_calls) == 1
    synced_tensors, wait = sync_calls[0]
    assert wait is False
    kw = block0_kwargs[0]
    vid_freqs, txt_freqs = kw["image_rotary_emb"]
    expected = [
        kw["hidden_states"],
        kw["encoder_hidden_states"],
        kw["temb"],
        vid_freqs,
        txt_freqs,
        kw["modulate_index"],
        kw["hidden_states_mask"],
    ]
    assert all(isinstance(x, torch.Tensor) for x in expected)
    assert len(synced_tensors) == len(expected)
    assert all(got is want for got, want in zip(synced_tensors, expected))

    # 3. Direct pre-hook checks: filters out CPU tensors and None, handles
    # positional hidden_states and non-tuple image_rotary_emb, and is a no-op
    # when hidden_states is not on TPU.
    sync_calls.clear()
    tpu_h = torch.randn(1, 4, 4)
    cpu_e = torch.randn(1, 3, 4)
    tpu_temb = torch.randn(1, 4)
    tpu_vid = torch.randn(4, 4)
    cpu_txt = torch.randn(3, 4)
    tpu_sp_mask = torch.ones(1, 4, dtype=torch.bool)
    tpu_ids = {id(tpu_h), id(tpu_temb), id(tpu_vid), id(tpu_sp_mask)}
    monkeypatch.setattr(
        qwen_image_patches,
        "_is_tpu_tensor",
        lambda val: isinstance(val, torch.Tensor) and id(val) in tpu_ids,
    )

    qwen_image_patches._step_entry_flush_pre_hook(
        model.transformer_blocks[0],
        (),
        {
            "hidden_states": tpu_h,
            "encoder_hidden_states": cpu_e,
            "temb": tpu_temb,
            "image_rotary_emb": (tpu_vid, cpu_txt),
            "modulate_index": None,
            "hidden_states_mask": tpu_sp_mask,
        },
    )
    assert len(sync_calls) == 1
    assert sync_calls[0][1] is False
    assert [id(x) for x in sync_calls[0][0]] == [
        id(tpu_h),
        id(tpu_temb),
        id(tpu_vid),
        id(tpu_sp_mask),
    ]

    sync_calls.clear()
    qwen_image_patches._step_entry_flush_pre_hook(
        model.transformer_blocks[0],
        (tpu_h,),
        {"image_rotary_emb": tpu_vid},
    )
    assert len(sync_calls) == 1
    assert sync_calls[0][1] is False
    assert [id(x) for x in sync_calls[0][0]] == [id(tpu_h), id(tpu_vid)]

    sync_calls.clear()
    qwen_image_patches._step_entry_flush_pre_hook(
        model.transformer_blocks[0],
        (),
        {"hidden_states": cpu_e, "temb": tpu_temb},
    )
    assert sync_calls == []


def test_qwen_image_mask_once_drift_guard(monkeypatch):
    import inspect

    cls = qwen_image_transformer.QwenImageTransformer2DModel
    warnings_logged: list[str] = []
    monkeypatch.setattr(
        "vllm_omni_torchtpu.patches.qwen_image.logger.warning",
        lambda msg, *args: warnings_logged.append(msg % args if args else msg),
    )

    # 1. Upstream forward matches expected signature.
    assert (
        tuple(inspect.signature(_UPSTREAM_QWEN_IMAGE_FORWARD).parameters)
        == _QWEN_IMAGE_FORWARD_PARAMS
    )
    monkeypatch.setattr(cls, "forward", _UPSTREAM_QWEN_IMAGE_FORWARD)
    _patch_qwen_image_mask_once()
    assert getattr(cls.forward, _QWEN_IMAGE_MASK_ONCE_PATCHED, False)
    assert warnings_logged == []

    # 2. Signature drift logs a warning and leaves upstream forward in place.
    def _drifted_sig(self, hidden_states, extra_arg=None):
        return hidden_states

    monkeypatch.setattr(cls, "forward", _drifted_sig)
    _patch_qwen_image_mask_once()
    assert cls.forward is _drifted_sig
    assert not getattr(cls.forward, _QWEN_IMAGE_MASK_ONCE_PATCHED, False)
    assert len(warnings_logged) == 1
    assert "signature drifted" in warnings_logged[0]


def test_qwen_image_mask_once_invalidates_on_input_batch_refresh(monkeypatch):
    cls = qwen_image_transformer.QwenImageTransformer2DModel
    monkeypatch.setattr(cls, "forward", _UPSTREAM_QWEN_IMAGE_FORWARD)
    monkeypatch.setattr(qwen_image_patches, "_QWEN_MASK_EPOCH", 0)
    monkeypatch.setattr(
        input_batch.InputBatch,
        "_refresh_static_fields",
        lambda self, s: self.prompt_embeds_mask[1, 4:].fill_(False),
    )
    orig_refresh = input_batch.InputBatch._refresh_static_fields
    _patch_qwen_image_mask_once()
    patched_refresh = input_batch.InputBatch._refresh_static_fields
    assert patched_refresh is not orig_refresh
    assert getattr(patched_refresh, _QWEN_INPUT_BATCH_REFRESH_PATCHED, False)
    # Applying the patch twice must not double-wrap _refresh_static_fields.
    _patch_qwen_image_mask_once()
    assert input_batch.InputBatch._refresh_static_fields is patched_refresh

    all_calls = []
    orig_tensor_all = torch.Tensor.all

    def _spy_all(self, *args, **kwargs):
        all_calls.append(int(self.untyped_storage().data_ptr()))
        return orig_tensor_all(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "all", _spy_all)

    model, _ = _make_dummy_qwen_image_transformer()
    with torch.inference_mode():
        buf = torch.ones(2, 6, dtype=torch.bool)
        assert buf.is_inference()
        # key[0] must remain the storage data pointer; epoch is appended last.
        key = qwen_image_patches._mask_cache_key(buf)
        assert key[0] == qwen_image_patches._storage_data_ptr(buf)
        assert key[-1] == qwen_image_patches._QWEN_MASK_EPOCH == 0

        # 1. First resolve runs .all() and returns None for an all-True mask.
        assert _resolve_qwen_encoder_mask(model, buf) is None
        assert len(all_calls) == 1

        # 2. Second resolve at the same epoch hits the cache (no .all() sync).
        assert _resolve_qwen_encoder_mask(model, buf) is None
        assert len(all_calls) == 1

        # 3. Patched InputBatch._refresh_static_fields bumps the epoch and
        # refills buf in place; the next resolve misses and returns buf.
        batch = SimpleNamespace(prompt_embeds_mask=buf)
        input_batch.InputBatch._refresh_static_fields(batch, [])
        assert qwen_image_patches._QWEN_MASK_EPOCH == 1
        assert not bool(orig_tensor_all(buf))
        assert _resolve_qwen_encoder_mask(model, buf) is buf
        assert len(all_calls) == 2

        # 4. Subsequent resolve at the new epoch hits the cache again.
        assert _resolve_qwen_encoder_mask(model, buf) is buf
        assert len(all_calls) == 2

        # 5. Must-fail control (documents the bug the fix prevents): running
        # the same in-place refill under inference_mode without the epoch bump
        # leaves the cache key unchanged and returns the stale None even though
        # control_buf now has False padding entries.
        control_model, _ = _make_dummy_qwen_image_transformer()
        control_buf = torch.ones(2, 6, dtype=torch.bool)
        assert _resolve_qwen_encoder_mask(control_model, control_buf) is None
        control_batch = SimpleNamespace(prompt_embeds_mask=control_buf)
        orig_refresh(control_batch, [])
        assert not bool(orig_tensor_all(control_buf))
        assert _resolve_qwen_encoder_mask(control_model, control_buf) is None


def test_qwen_image_mask_once_missing_input_batch_raises(monkeypatch):
    cls = qwen_image_transformer.QwenImageTransformer2DModel
    monkeypatch.setattr(cls, "forward", _UPSTREAM_QWEN_IMAGE_FORWARD)

    with monkeypatch.context() as mp:
        mp.delattr(input_batch.InputBatch, "_refresh_static_fields")
        with pytest.raises(RuntimeError, match="_refresh_static_fields"):
            _patch_qwen_image_mask_once()
    assert cls.forward is _UPSTREAM_QWEN_IMAGE_FORWARD

    with monkeypatch.context() as mp:
        mp.delattr(input_batch, "InputBatch")
        with pytest.raises(RuntimeError, match="InputBatch"):
            _patch_qwen_image_mask_once()
    assert cls.forward is _UPSTREAM_QWEN_IMAGE_FORWARD

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "vllm_omni.diffusion.worker.input_batch", None)
        with pytest.raises(RuntimeError, match="InputBatch"):
            _patch_qwen_image_mask_once()
    assert cls.forward is _UPSTREAM_QWEN_IMAGE_FORWARD


@pytest.mark.parametrize(
    "nbytes",
    [1, 1 << 20],
    ids=["lt_1mb", "gt_1mb"],
)
def test_safe_pack_tensor_if_large(monkeypatch, nbytes):
    apply_omni_model_specific_patches()
    # Return the tensor that would be copied to SHM, so that the test sees
    # what the original function received for tensors above the threshold.
    monkeypatch.setattr(ipc, "_tensor_to_shm", lambda val, **kwargs: val)

    cpu_tensor = torch.empty(nbytes, dtype=torch.uint8, device="cpu")
    tpu_tensor = MagicMock()
    tpu_tensor.cpu.return_value = cpu_tensor
    created = []

    res = ipc._pack_tensor_if_large(
        tpu_tensor, "stream", created, enable_registered_shm=True
    )

    tpu_tensor.cpu.assert_called_once_with()
    assert res is cpu_tensor


def test_omni_tpu_patches_configuration():
    # Call the undecorated body so the run-once cache is left alone, and
    # restore the process-global state it edits (env var).
    orig = torch.nn.functional.interpolate
    with patch.dict(os.environ):
        os.environ.pop("VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT", None)
        apply_omni_tpu_patches.__wrapped__()
        assert os.environ["VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT"] == "1800.0"
        assert torch.nn.functional.interpolate is orig


def test_startup_warmup_device_sync(monkeypatch):
    # The startup warmup must be followed by a device sync on every worker so
    # that its pending deferred TPU ops are not fused into the first request.
    calls = []

    class _FakeEngine:
        def collective_rpc(self, method, *args, **kwargs):
            calls.append(method)

    monkeypatch.setattr(
        DiffusionEngine, "run_startup_warmup", lambda self: calls.append("warmup")
    )
    monkeypatch.setattr("vllm_omni_torchtpu.get_num_chips", lambda: 8)
    register_omni_general_plugins()
    patched = DiffusionEngine.run_startup_warmup
    assert getattr(patched, _WARMUP_SYNC_PATCHED, False)
    register_omni_general_plugins()
    _patch_diffusion_startup_warmup_sync()
    assert DiffusionEngine.run_startup_warmup is patched

    DiffusionEngine.run_startup_warmup(_FakeEngine())
    assert calls == ["warmup", "synchronize_device"]


def _rms_norm(x, w, eps):
    x32 = x.float()
    out = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return (w.float() * out).to(x.dtype)


def _reference_qk_norm_rope(qkv, wq, wk, cos, sin, eps, head_dim, q_scale):
    # Semantics of the fused kernel: (T, 3C) in, repeated-pair tables.
    dim = qkv.shape[1] // 3
    swap = _pair_swap_matrix(head_dim, qkv.dtype, qkv.device)
    outs = []
    for j, w in ((0, wq), (1, wk)):
        y = _rms_norm(qkv[:, j * dim : (j + 1) * dim], w, eps)
        y = y.unflatten(1, (-1, head_dim))
        out = (
            y.float() * cos[:, None].float() + (y @ swap).float() * sin[:, None].float()
        )
        if j == 0 and q_scale != 1.0:
            out = out * q_scale
        outs.append(out.to(qkv.dtype).flatten(1))
    return tuple(outs)


def _make_wan_self_attention(
    dim=64, heads=2, head_dim=128, dtype: torch.dtype = torch.float32
) -> WanSelfAttention:
    attn = object.__new__(WanSelfAttention)
    torch.nn.Module.__init__(attn)
    attn.num_heads = attn.num_kv_heads = heads
    attn.head_dim = head_dim
    qkv = torch.nn.Linear(dim, 3 * heads * head_dim).to(dtype)
    attn.to_qkv = lambda x: (qkv(x), None)
    attn.norm_q = RMSNorm(heads * head_dim).to(dtype)
    attn.norm_k = RMSNorm(heads * head_dim).to(dtype)
    with torch.no_grad():
        attn.norm_q.weight.uniform_(0.5, 1.5)
        attn.norm_k.weight.uniform_(0.5, 1.5)
    attn.rotary_embedding = RotaryEmbeddingWan(is_neox_style=False, half_head_dim=True)
    attn.to_gate_compress = None
    attn.to_out = torch.nn.Identity()
    attn.dropout = torch.nn.Identity()
    attn.attn = lambda q, k, v, attn_metadata=None: q * 3 + k * 2 + v
    return attn


def test_wan_self_attention_fused_matches_native(monkeypatch):
    # The fused forward's glue (flattening, tables, value slice) around the
    # kernel reproduces vLLM-Omni's norm -> unflatten -> RoPE -> attention.
    apply_omni_model_specific_patches()
    torch.manual_seed(0)
    attn = _make_wan_self_attention()
    batch, seq, half = 2, 5, attn.head_dim // 2
    x = torch.randn(batch, seq, 64)
    cos, sin = torch.randn(1, seq, 1, half), torch.randn(1, seq, 1, half)
    monkeypatch.setattr(omni_rope, "_qk_norm_rope_op", lambda: _reference_qk_norm_rope)
    out = wan_self_attention_fused(attn, x, (cos, sin))
    want = WanSelfAttention._tpu_orig_forward(attn, x, (cos, sin))
    torch.testing.assert_close(out, want)


def test_wan_self_attention_fused_prescales_q_for_tpu_flash(monkeypatch):
    # When backed by unmasked, non-causal TpuFlashAttentionImpl without ring
    # attention or an attention schedule, wan_self_attention_fused passes
    # softmax_scale * log2(e) as q_scale to qk_norm_rope (leaving norm_q.weight
    # untouched), signals Q_PRESCALED_LOG2_KEY to TpuFlashAttentionImpl, and
    # cleans up the flag after the attention call.
    torch.manual_seed(0)
    attn = _make_wan_self_attention(dtype=torch.bfloat16)
    scale = 1.0 / (attn.head_dim**0.5)
    recorded: dict[str, object] = {}

    def _capture_qk(qkv, wq, wk, cos, sin, eps, head_dim, q_scale):
        recorded["wq"] = wq
        recorded["q_scale"] = q_scale
        return _reference_qk_norm_rope(qkv, wq, wk, cos, sin, eps, head_dim, q_scale)

    def _sdpa_op(q, k, v, eff_scale):
        recorded["eff_scale"] = eff_scale
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=eff_scale
        ).transpose(1, 2)

    impl = TpuFlashAttentionImpl.__new__(TpuFlashAttentionImpl)
    impl.causal = False
    impl.softmax_scale = scale
    impl._op = _sdpa_op

    class _AttnWrapper:
        attention = impl
        use_ring = False
        _schedule_configured = False

        def is_paged_kv_active(self) -> bool:
            return False

        def __call__(self, q, k, v, attn_metadata=None):
            recorded["flag_during_call"] = attn_metadata.extra.get(Q_PRESCALED_LOG2_KEY)
            return impl.forward(q, k, v, attn_metadata)

    attn.attn = _AttnWrapper()
    meta = AttentionMetadata(attn_mask=None, extra={})
    x = torch.randn(1, 4, 64, dtype=torch.bfloat16)
    cos = torch.randn(1, 4, 1, attn.head_dim // 2, dtype=torch.bfloat16)
    sin = torch.randn(1, 4, 1, attn.head_dim // 2, dtype=torch.bfloat16)
    monkeypatch.setattr(omni_rope, "_qk_norm_rope_op", lambda: _capture_qk)

    out = wan_self_attention_fused(attn, x, (cos, sin), meta)

    assert recorded["wq"] is attn.norm_q.weight
    assert recorded["q_scale"] == float(scale) * LOG2_E
    assert recorded["flag_during_call"] is True
    assert recorded["eff_scale"] == 1.0 / LOG2_E
    assert Q_PRESCALED_LOG2_KEY not in meta.extra

    # Same module with _schedule_configured=True takes the unscaled path; the
    # outputs match within bf16 rounding.
    recorded.clear()
    attn.attn._schedule_configured = True
    ref_out = wan_self_attention_fused(attn, x, (cos, sin), meta)
    assert recorded["wq"] is attn.norm_q.weight
    assert recorded["q_scale"] == 1.0
    assert recorded["flag_during_call"] is None
    assert recorded["eff_scale"] == scale
    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    "reason",
    [
        "causal",
        "use_ring",
        "schedule_configured",
        "paged_kv",
        "mixfusion_plan",
        "attn_mask",
        "metadata_none",
        "extra_none",
        "softmax_scale_none",
        "non_flash_impl",
        "flash_subclass",
        "float32_input",
        "prescale_disabled",
    ],
)
def test_wan_self_attention_fused_does_not_prescale(monkeypatch, reason):
    if reason == "prescale_disabled":
        monkeypatch.setattr(omni_rope, "_Q_PRESCALE_ENABLED", False)
    torch.manual_seed(0)
    dtype = torch.float32 if reason == "float32_input" else torch.bfloat16
    attn = _make_wan_self_attention(dtype=dtype)
    scale = 1.0 / (attn.head_dim**0.5)
    recorded: dict[str, object] = {}

    def _capture_qk(qkv, wq, wk, cos, sin, eps, head_dim, q_scale):
        recorded["wq"] = wq
        recorded["q_scale"] = q_scale
        return _reference_qk_norm_rope(qkv, wq, wk, cos, sin, eps, head_dim, q_scale)

    class _FlashSubclass(TpuFlashAttentionImpl):
        pass

    if reason == "non_flash_impl":
        impl = TpuSDPAImpl.__new__(TpuSDPAImpl)
    elif reason == "flash_subclass":
        impl = _FlashSubclass.__new__(_FlashSubclass)
    else:
        impl = TpuFlashAttentionImpl.__new__(TpuFlashAttentionImpl)
    impl.causal = reason == "causal"
    impl.softmax_scale = None if reason == "softmax_scale_none" else scale

    class _AttnWrapper:
        attention = impl
        use_ring = reason == "use_ring"
        _schedule_configured = reason == "schedule_configured"

        def is_paged_kv_active(self) -> bool:
            return reason == "paged_kv"

        def __call__(self, q, k, v, attn_metadata=None):
            extra = (
                getattr(attn_metadata, "extra", None)
                if attn_metadata is not None
                else None
            )
            recorded["flag_during_call"] = (
                extra.get(Q_PRESCALED_LOG2_KEY) if isinstance(extra, dict) else None
            )
            return q

    attn.attn = _AttnWrapper()
    if reason == "metadata_none":
        meta = None
    elif reason == "attn_mask":
        meta = AttentionMetadata(attn_mask=torch.ones(1, 4, dtype=torch.bool), extra={})
    elif reason == "extra_none":
        meta = AttentionMetadata(attn_mask=None, extra=None)
    elif reason == "mixfusion_plan":
        meta = AttentionMetadata(attn_mask=None, extra={"mixfusion_plan": object()})
    else:
        meta = AttentionMetadata(attn_mask=None, extra={})

    x = torch.randn(1, 4, 64, dtype=dtype)
    cos = torch.randn(1, 4, 1, attn.head_dim // 2, dtype=dtype)
    sin = torch.randn(1, 4, 1, attn.head_dim // 2, dtype=dtype)
    monkeypatch.setattr(omni_rope, "_qk_norm_rope_op", lambda: _capture_qk)

    wan_self_attention_fused(attn, x, (cos, sin), meta)

    assert recorded["wq"] is attn.norm_q.weight
    assert recorded["q_scale"] == 1.0
    assert recorded["flag_during_call"] is None
    if meta is not None and isinstance(meta.extra, dict):
        assert Q_PRESCALED_LOG2_KEY not in meta.extra


def test_wan_self_attention_fused_clears_flag_when_attention_raises(monkeypatch):
    torch.manual_seed(0)
    attn = _make_wan_self_attention(dtype=torch.bfloat16)
    impl = TpuFlashAttentionImpl.__new__(TpuFlashAttentionImpl)
    impl.causal = False
    impl.softmax_scale = 1.0 / (attn.head_dim**0.5)

    seen_in_attn: list[object] = []

    class _RaisingAttnWrapper:
        attention = impl
        use_ring = False
        _schedule_configured = False

        def is_paged_kv_active(self) -> bool:
            return False

        def __call__(self, q, k, v, attn_metadata=None):
            seen_in_attn.append(attn_metadata.extra.get(Q_PRESCALED_LOG2_KEY))
            raise RuntimeError("attention failed")

    attn.attn = _RaisingAttnWrapper()
    meta = AttentionMetadata(attn_mask=None, extra={})
    x = torch.randn(1, 4, 64, dtype=torch.bfloat16)
    cos = torch.randn(1, 4, 1, attn.head_dim // 2, dtype=torch.bfloat16)
    sin = torch.randn(1, 4, 1, attn.head_dim // 2, dtype=torch.bfloat16)
    monkeypatch.setattr(omni_rope, "_qk_norm_rope_op", lambda: _reference_qk_norm_rope)

    with pytest.raises(RuntimeError, match="attention failed"):
        wan_self_attention_fused(attn, x, (cos, sin), meta)
    assert seen_in_attn == [True]
    assert Q_PRESCALED_LOG2_KEY not in meta.extra

    # If the q/k op raises before the attention call, the flag is never set.
    seen_in_qk: list[bool] = []

    def _raising_qk(*args):
        seen_in_qk.append(Q_PRESCALED_LOG2_KEY in meta.extra)
        raise RuntimeError("qk op failed")

    monkeypatch.setattr(omni_rope, "_qk_norm_rope_op", lambda: _raising_qk)
    with pytest.raises(RuntimeError, match="qk op failed"):
        wan_self_attention_fused(attn, x, (cos, sin), meta)
    assert seen_in_qk == [False]
    assert Q_PRESCALED_LOG2_KEY not in meta.extra


@pytest.mark.parametrize(
    "missing",
    ["_schedule_configured", "is_paged_kv_active", "MIXFUSION_PLAN_KEY"],
)
def test_wan_fused_patch_disables_prescale_on_attention_drift(monkeypatch, missing):
    monkeypatch.setattr(omni_rope, "_Q_PRESCALE_ENABLED", True)
    mock_warn = MagicMock()
    monkeypatch.setattr("vllm_omni_torchtpu.patches.logger.warning", mock_warn)
    orig_mixfusion_key = attn_layer.MIXFUSION_PLAN_KEY
    with (
        restore_class_attrs(WanSelfAttention, ("forward", "_tpu_orig_forward")),
        restore_class_attrs(Attention, ("_schedule_configured", "is_paged_kv_active")),
        patch.object(
            attn_layer,
            "MIXFUSION_PLAN_KEY",
            "changed_key" if missing == "MIXFUSION_PLAN_KEY" else orig_mixfusion_key,
        ),
    ):
        WanSelfAttention.forward = _UPSTREAM_WAN_SELF_ATTN_FORWARD
        if hasattr(WanSelfAttention, "_tpu_orig_forward"):
            delattr(WanSelfAttention, "_tpu_orig_forward")
        if missing != "MIXFUSION_PLAN_KEY":
            delattr(Attention, missing)

        _patch_wan_fused_qk_norm_rope()

        assert omni_rope._Q_PRESCALE_ENABLED is False
        mock_warn.assert_called_once()
        assert "Disabling Wan q pre-scale" in mock_warn.call_args.args[0]
        assert WanSelfAttention.forward is not _UPSTREAM_WAN_SELF_ATTN_FORWARD
        assert WanSelfAttention._tpu_orig_forward is _UPSTREAM_WAN_SELF_ATTN_FORWARD

    # Restoring upstream attributes re-enables q pre-scale on a fresh patch call.
    with restore_class_attrs(WanSelfAttention, ("forward", "_tpu_orig_forward")):
        _patch_wan_fused_qk_norm_rope()
        assert omni_rope._Q_PRESCALE_ENABLED is True


def test_can_fuse_qk_norm_rope():
    attn = _make_wan_self_attention()
    rot = (torch.ones(1, 3, 1, 64), torch.ones(1, 3, 1, 64))
    bf16_x = torch.ones(1, 3, 64, dtype=torch.bfloat16)
    assert can_fuse_qk_norm_rope(attn, bf16_x, rot)
    assert not can_fuse_qk_norm_rope(attn, torch.ones(1, 3, 64), rot)
    assert not can_fuse_qk_norm_rope(attn, bf16_x, None)
    attn.norm_q = torch.nn.LayerNorm(8)  # e.g. DistributedRMSNorm under TP
    assert not can_fuse_qk_norm_rope(attn, bf16_x, rot)


def test_wan_self_attention_patch_falls_back_on_f32():
    apply_omni_model_specific_patches()
    attn = _make_wan_self_attention()
    x = torch.ones(1, 3, 64)
    rot = (torch.ones(1, 3, 1, 64), torch.ones(1, 3, 1, 64))
    torch.testing.assert_close(
        attn(x, rot),
        WanSelfAttention._tpu_orig_forward(attn, x, rot),
        rtol=0,
        atol=0,
    )


def test_sdpa_fallback_routes_to_tpu_sdpa(monkeypatch):
    # vLLM-Omni's AttentionImpl.forward sends out-of-tree platforms to
    # SDPAImpl.forward_oot; the patch swaps in TpuSDPAImpl's MATH-pinned body
    # there and leaves the upstream dispatcher alone.
    monkeypatch.setattr(SDPAImpl, "forward_oot", _UPSTREAM_SDPA_FORWARD_OOT)
    fallback = SDPAImpl(num_heads=2, head_size=8, softmax_scale=0.3)
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 5, 2, 8) for _ in range(3))
    assert SDPAImpl.forward_oot is not TpuSDPAImpl.forward

    _patch_sdpa_fallback_dispatch()
    assert getattr(SDPAImpl.forward_oot, _SDPA_FALLBACK_PATCHED, False)
    assert SDPAImpl.forward_oot is TpuSDPAImpl.forward
    assert SDPAImpl.forward is _UPSTREAM_SDPA_FORWARD

    keep = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    for mask in (None, keep.bool(), keep.float()):
        meta = None if mask is None else SimpleNamespace(attn_mask=mask)
        scores = torch.einsum("bqhd,bkhd->bhqk", q.double(), k.double()) * 0.3
        if mask is not None:
            scores = scores.masked_fill(~keep.bool()[:, None, None, :], -torch.inf)
        want = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v.double())
        torch.testing.assert_close(
            fallback.forward_oot(q, k, v, meta), want.float(), rtol=1e-5, atol=1e-5
        )

    # Installing again returns at the flag check, before the info log.
    infos = []
    monkeypatch.setattr("vllm_omni_torchtpu.patches.logger.info", infos.append)
    _patch_sdpa_fallback_dispatch()
    assert infos == []
    assert SDPAImpl.forward_oot is TpuSDPAImpl.forward


@pytest.fixture
def output_loop_calls(monkeypatch):
    """Replaces the upstream WorkerProc._async_output_loop with a recorder.

    The upstream loop serves its output queue until shutdown; the recorder
    keeps only what the patch changes, the gpu_id the loop reads.
    """
    calls = []

    def _async_output_loop(self):
        calls.append((self.gpu_id, self.queue))

    monkeypatch.setattr(WorkerProc, "_async_output_loop", _async_output_loop)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 1)
    return calls


def _make_worker_proc(gpu_id):
    worker = object.__new__(WorkerProc)  # skips __init__, which builds the worker
    worker.gpu_id = gpu_id
    worker.queue = "queue"
    return worker


def test_d2h_stream_uses_current_device_index(output_loop_calls):
    _patch_diffusion_worker_d2h_stream()

    worker = _make_worker_proc(gpu_id=3)
    worker._async_output_loop()

    assert output_loop_calls == [(1, "queue")]
    assert worker.gpu_id == 3


def test_d2h_stream_patch_is_idempotent(output_loop_calls):
    orig_loop = WorkerProc._async_output_loop

    _patch_diffusion_worker_d2h_stream()
    patched_loop = WorkerProc._async_output_loop
    _patch_diffusion_worker_d2h_stream()

    assert patched_loop is not orig_loop
    assert getattr(patched_loop, _D2H_STREAM_PATCHED, False)
    assert WorkerProc._async_output_loop is patched_loop


def test_ltx2_vocoder_cpu_init_patch(monkeypatch):
    calls = []

    def _load_component(
        component_cls, model, subfolder, *, local_files_only, dtype, revision
    ):
        calls.append((subfolder, local_files_only, dtype, revision))
        return torch.empty(0).device.type

    # Upstream _load_component loads weights from the checkpoint. Both module
    # attributes the patch rebinds are restored after the test.
    monkeypatch.setattr(ltx2_components, "_load_component", _load_component)
    monkeypatch.setattr(
        ltx2_runtime,
        "_restore_ltx_bwe_resampler_filter",
        _UPSTREAM_RESTORE_BWE_FILTER,
    )

    _patch_ltx2_vocoder_cpu_init()
    patched = ltx2_components._load_component
    assert patched is not _load_component
    assert getattr(patched, _VOCODER_CPU_INIT_PATCHED, False)

    load_kwargs = {"local_files_only": True, "dtype": torch.float32, "revision": None}
    with torch.device("meta"):
        assert patched(object, "m", "vocoder", **load_kwargs) == "cpu"
        assert patched(object, "m", "vae", **load_kwargs) == "meta"
    assert calls == [
        ("vocoder", True, torch.float32, None),
        ("vae", True, torch.float32, None),
    ]

    _patch_ltx2_vocoder_cpu_init()
    assert ltx2_components._load_component is patched


def _make_bwe_vocoder(device, kernel_size=None):
    # LTX2VocoderWithBWE's resampler, with its filter cast to BF16 on device
    # as at decode. kernel_size builds a Kaiser filter, which upstream's
    # restore skips.
    if kernel_size is None:
        resampler = UpSample1d(ratio=2, window_type="hann", persistent=False)
    else:
        resampler = UpSample1d(ratio=2, kernel_size=kernel_size, persistent=False)
    return SimpleNamespace(resampler=resampler.to(device, torch.bfloat16))


def test_ltx2_bwe_filter_cpu_restore_patch(monkeypatch):
    calls = []  # (filter device seen by upstream, filter after upstream)

    def _restore(vocoder):
        device = vocoder.resampler.filter.device.type
        _UPSTREAM_RESTORE_BWE_FILTER(vocoder)
        calls.append((device, vocoder.resampler.filter))

    monkeypatch.setattr(ltx2_runtime, "_restore_ltx_bwe_resampler_filter", _restore)
    monkeypatch.setattr(
        ltx2_components,
        "_load_component",
        ltx2_components._load_component,
    )

    _patch_ltx2_vocoder_cpu_init()
    patched = ltx2_runtime._restore_ltx_bwe_resampler_filter
    assert patched is not _restore
    assert getattr(patched, _BWE_FILTER_CPU_RESTORE_PATCHED, False)
    _patch_ltx2_vocoder_cpu_init()
    assert ltx2_runtime._restore_ltx_bwe_resampler_filter is patched

    # A CPU filter goes straight to upstream.
    cpu_vocoder = _make_bwe_vocoder("cpu")
    patched(cpu_vocoder)
    want = cpu_vocoder.resampler.filter
    assert calls == [("cpu", want)] and want.dtype == torch.float32

    # Off CPU ("meta" stands in for TPU), upstream rebuilds on CPU and the
    # FP32 result moves to the filter's device as the restored filter.
    vocoder = _make_bwe_vocoder("meta")
    resampler = vocoder.resampler
    patched(vocoder)
    assert calls[-1][0] == "cpu" and torch.equal(calls[-1][1], want)
    restored = resampler.filter
    assert restored.device.type == "meta" and restored.dtype == torch.float32
    assert restored.shape == want.shape
    assert resampler._buffers["filter"] is restored
    assert resampler._ltx_restored_filter is restored

    # The next decode hits upstream's identity check: nothing is rebuilt.
    patched(vocoder)
    assert calls[-1] == ("meta", restored)
    assert resampler.filter is restored
    assert resampler._ltx_restored_filter is restored

    # Upstream's early return (unexpected kernel size) leaves the filter alone.
    other = _make_bwe_vocoder("meta", kernel_size=31).resampler
    original = other.filter
    patched(SimpleNamespace(resampler=other))
    assert calls[-1][0] == "cpu"
    assert other.filter is original
    assert not hasattr(other, "_ltx_restored_filter")


@pytest.fixture
def table_syncs(monkeypatch):
    """Records the patch's synchronize_tensors calls instead of syncing."""
    syncs = []

    def record(tensors, wait):
        syncs.append(tensors)

    monkeypatch.setattr("vllm_torchtpu.utils.synchronize_tensors", record)
    return syncs


@pytest.fixture
def ltx2(monkeypatch, table_syncs):
    """The LTX-2 transformer module with _patch_ltx2_split_rope reinstalled.

    The patch wraps the upstream functions again; the attributes it rebinds
    are restored after the test.
    """
    monkeypatch.setattr(
        ltx2_transformer.LTX2AudioVideoRotaryPosEmbed, "forward", _UPSTREAM_ROPE_FORWARD
    )
    for name, value in (
        ("apply_split_rotary_emb", _UPSTREAM_APPLY_SPLIT_ROTARY_EMB),
        ("get_tensor_model_parallel_world_size", lambda: 1),
        ("get_tensor_model_parallel_rank", lambda: 0),
    ):
        monkeypatch.setattr(ltx2_transformer, name, value)
    _patch_ltx2_split_rope()
    assert getattr(
        ltx2_transformer.LTX2AudioVideoRotaryPosEmbed.forward, _SPLIT_ROPE_PATCHED
    )
    return ltx2_transformer


def _ltx2_rope(rope_type="split", heads=3, head_dim=8):
    return ltx2_transformer.LTX2AudioVideoRotaryPosEmbed(
        dim=heads * head_dim, rope_type=rope_type, num_attention_heads=heads
    )


def _ltx2_coords(batch=2, tokens=5):
    # (B, 3, T, 2) patch bounds, the input of LTX2AudioVideoRotaryPosEmbed.
    return 10 * torch.rand(batch, 3, tokens, 2)


@pytest.mark.parametrize(
    "x_dtype,table_dtype,tol",
    [
        (torch.float32, torch.float32, 1e-6),
        (torch.bfloat16, torch.bfloat16, None),
        (torch.bfloat16, None, None),  # f32 tables (no out_dtype)
    ],
)
def test_ltx2_split_rope_matches_upstream(ltx2, x_dtype, table_dtype, tol):
    # The patched rope and apply_split_rotary_emb give upstream's rotation
    # with its per-head (B, H, T, D/2) tables, in x.dtype.
    torch.manual_seed(0)
    rope = _ltx2_rope(heads=3, head_dim=8)
    coords = _ltx2_coords()
    tables = rope(coords, out_dtype=table_dtype)
    assert tables[0].shape == (2, 1, 5, 3 * 8)
    x = torch.randn(2, 5, 3 * 8, dtype=x_dtype)
    out = ltx2.apply_split_rotary_emb(x, tables, head_dim=8)

    upstream_tables = _UPSTREAM_ROPE_FORWARD(rope, coords, None, table_dtype)
    assert upstream_tables[0].shape == (2, 3, 5, 8 // 2)  # (B, H, T, D/2)
    want = _UPSTREAM_APPLY_SPLIT_ROTARY_EMB(x, upstream_tables, head_dim=8)
    assert out.dtype == x_dtype
    torch.testing.assert_close(out, want.to(x_dtype), rtol=tol, atol=tol)


def test_ltx2_split_rope_tensor_parallel_lanes(ltx2, monkeypatch):
    # _slice_rope_for_tp leaves the (B, 1, T, H * D) tables whole; rank 1 of
    # 2 rotates its two local heads with heads 2 and 3 of the tables.
    torch.manual_seed(0)
    rope = _ltx2_rope(heads=4, head_dim=8)
    coords = _ltx2_coords()
    tables = rope(coords)
    cos, sin = _UPSTREAM_ROPE_FORWARD(rope, coords)
    monkeypatch.setattr(ltx2, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(ltx2, "get_tensor_model_parallel_rank", lambda: 1)
    x = torch.randn(2, 5, 2 * 8)
    out = ltx2.apply_split_rotary_emb(x, tables, head_dim=8)
    want = _UPSTREAM_APPLY_SPLIT_ROTARY_EMB(x, (cos[:, 2:], sin[:, 2:]), head_dim=8)
    torch.testing.assert_close(out, want, rtol=1e-6, atol=1e-6)

    monkeypatch.setattr(ltx2, "get_tensor_model_parallel_world_size", lambda: 3)
    with pytest.raises(ValueError, match="tensor-parallel"):
        ltx2.apply_split_rotary_emb(x, tables, head_dim=8)


def test_ltx2_split_rope_passes_other_tables_through(ltx2):
    torch.manual_seed(0)
    coords = _ltx2_coords()
    rope = _ltx2_rope(rope_type="interleaved")
    upstream = _UPSTREAM_ROPE_FORWARD(rope, coords)
    for got, want in zip(rope(coords), upstream, strict=True):
        assert torch.equal(got, want)

    # (B, H, T, D/2) tables, also with a single head, use upstream's function.
    for heads, head_dim in ((3, 8), (1, 24)):
        rope = _ltx2_rope(heads=heads, head_dim=head_dim)
        tables = _UPSTREAM_ROPE_FORWARD(rope, coords)
        x = torch.randn(2, 5, heads * head_dim)
        torch.testing.assert_close(
            ltx2.apply_split_rotary_emb(x, tables, head_dim=head_dim),
            _UPSTREAM_APPLY_SPLIT_ROTARY_EMB(x, tables, head_dim=head_dim),
            rtol=0,
            atol=0,
        )

    # Installing again keeps the single wrapper.
    forward = ltx2.LTX2AudioVideoRotaryPosEmbed.forward
    apply_split_rotary_emb = ltx2.apply_split_rotary_emb
    _patch_ltx2_split_rope()
    assert ltx2.LTX2AudioVideoRotaryPosEmbed.forward is forward
    assert ltx2.apply_split_rotary_emb is apply_split_rotary_emb


def test_ltx2_split_rope_tables_reused(ltx2, table_syncs):
    # The original forward runs, and the tables are synced, once per coords
    # tensor, coords version, device and out_dtype.
    torch.manual_seed(0)
    rope = _ltx2_rope()
    coords = _ltx2_coords()
    cpu, bf16, f32 = torch.device("cpu"), torch.bfloat16, torch.float32
    tables = rope(coords, device=cpu, out_dtype=bf16)
    assert rope(coords, device=cpu, out_dtype=bf16) is tables
    assert len(table_syncs) == 1
    rope(coords.clone(), device=cpu, out_dtype=bf16)
    rope(coords, device=cpu, out_dtype=f32)
    stale = rope(coords, out_dtype=f32)
    assert rope(coords, out_dtype=f32) is stale
    assert len(table_syncs) == 4

    coords.add_(1.0)  # bumps the version counter
    fresh = rope(coords, out_dtype=f32)
    assert len(table_syncs) == 5
    want = split_rope_natural_tables(*_UPSTREAM_ROPE_FORWARD(rope, coords, None, f32))
    assert torch.equal(fresh[0], want[0]) and torch.equal(fresh[1], want[1])
    assert not torch.equal(fresh[0], stale[0])

    # Inference tensors have no version counter; they are keyed on identity.
    with torch.inference_mode():
        coords = _ltx2_coords()
    tables = rope(coords)
    assert rope(coords) is tables

    # Interleaved RoPE is not cached.
    rope = _ltx2_rope(rope_type="interleaved")
    assert rope(coords)[0] is not rope(coords)[0]


@pytest.mark.parametrize("inference", [False, True], ids=["grad", "inference"])
def test_ltx2_split_rope_tables_reused_for_coords_views(ltx2, table_syncs, inference):
    # Cross-attention ropes pass a fresh coords[:, 0:1, :] view every step,
    # in vLLM-Omni under torch.inference_mode(), where views have no _base.
    # Views of the same storage with the same layout and dtype hit; another
    # storage offset, shape or dtype, or another tensor with equal values,
    # rebuilds.
    torch.manual_seed(0)
    rope = _ltx2_rope()
    f32 = torch.float32

    def call(view):
        tables = rope(view, out_dtype=f32)
        want = split_rope_natural_tables(*_UPSTREAM_ROPE_FORWARD(rope, view, None, f32))
        assert torch.equal(tables[0], want[0]) and torch.equal(tables[1], want[1])
        return tables

    with torch.inference_mode(inference):
        coords = _ltx2_coords()
        assert (coords[:, 0:1, :]._base is None) == inference
        tables = call(coords[:, 0:1, :])
        assert call(coords[:, 0:1, :]) is tables
        assert len(table_syncs) == 1

        other = coords.clone()  # equal values and layout, another storage
        for view in (
            coords[:, 1:2, :],  # another storage offset
            coords[:, 0:2, :],  # another shape at the same offset
            coords[:, 0:1, :].view(torch.int32),  # another dtype, same bytes
            other[:, 0:1, :],
        ):
            call(coords[:, 0:1, :])
            syncs = len(table_syncs)
            call(view)
            assert len(table_syncs) == syncs + 1

    if not inference:
        # An in-place edit bumps the version counter that views share.
        stale = call(coords[:, 0:1, :])
        syncs = len(table_syncs)
        coords.add_(1.0)
        fresh = call(coords[:, 0:1, :])
        assert len(table_syncs) == syncs + 1
        assert not torch.equal(fresh[0], stale[0])


def test_supports_talker_mtp_graph_capture_disabled():
    assert OmniTpuPlatform.supports_talker_mtp_graph_capture() is False
    assert OmniTpuPlatform().supports_talker_mtp_graph_capture() is False


def test_set_and_unset_device_control_env_var_single_chip(monkeypatch):
    monkeypatch.setattr(OmniTpuPlatform, "_saved_spawn_env", None)
    monkeypatch.setattr(OmniTpuPlatform, "device_count", classmethod(lambda cls: 8))
    monkeypatch.delenv("TPU_VISIBLE_CHIPS", raising=False)
    monkeypatch.setenv("TPU_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("TPU_RUNTIME_METRICS_PORTS", "8431,8432")
    monkeypatch.setenv("ALLOW_MULTIPLE_LIBTPU_LOAD", "0")
    monkeypatch.setenv("DEBUG_TPU_LOCAL_RANK_OFFSET", "4")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29500")
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "localhost:29501")
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "2x1x1")
    monkeypatch.setenv("TORCH_TPU_XPROF_SESSION_ID", "session-parent")

    OmniTpuPlatform.set_device_control_env_var("2")
    assert os.environ["TPU_VISIBLE_CHIPS"] == "2"
    assert os.environ["TPU_VISIBLE_DEVICES"] == "2"
    assert os.environ["TPU_RUNTIME_METRICS_PORTS"] == "8433"
    assert os.environ["ALLOW_MULTIPLE_LIBTPU_LOAD"] == "1"
    for cleared in (
        "DEBUG_TPU_LOCAL_RANK_OFFSET",
        "WORLD_SIZE",
        "RANK",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "TORCH_TPU_SLICEBUILDER_ADDRESSES",
        "TORCH_TPU_TOPOLOGY",
    ):
        assert cleared not in os.environ

    # Integer chip IDs work identically without overwriting _saved_spawn_env.
    OmniTpuPlatform.set_device_control_env_var(3)
    assert os.environ["TPU_VISIBLE_CHIPS"] == "3"
    assert os.environ["TPU_VISIBLE_DEVICES"] == "3"
    assert os.environ["TPU_RUNTIME_METRICS_PORTS"] == "8434"

    OmniTpuPlatform.unset_device_control_env_var()
    assert "TPU_VISIBLE_CHIPS" not in os.environ
    assert os.environ["TPU_VISIBLE_DEVICES"] == "0"
    assert os.environ["TPU_RUNTIME_METRICS_PORTS"] == "8431,8432"
    assert os.environ["ALLOW_MULTIPLE_LIBTPU_LOAD"] == "0"
    assert os.environ["DEBUG_TPU_LOCAL_RANK_OFFSET"] == "4"
    assert os.environ["WORLD_SIZE"] == "2"
    assert os.environ["RANK"] == "1"
    assert os.environ["LOCAL_RANK"] == "1"
    assert os.environ["LOCAL_WORLD_SIZE"] == "2"
    assert os.environ["MASTER_ADDR"] == "127.0.0.1"
    assert os.environ["MASTER_PORT"] == "29500"
    assert os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == "localhost:29501"
    assert os.environ["TORCH_TPU_TOPOLOGY"] == "2x1x1"
    assert os.environ["TORCH_TPU_XPROF_SESSION_ID"] == "session-parent"

    # A second unset call is idempotent and preserves restored outer env vars.
    OmniTpuPlatform.unset_device_control_env_var()
    assert os.environ["TPU_VISIBLE_DEVICES"] == "0"
    assert os.environ["TPU_RUNTIME_METRICS_PORTS"] == "8431,8432"
    assert os.environ["ALLOW_MULTIPLE_LIBTPU_LOAD"] == "0"


def test_unset_device_control_env_var_restores_parent_visible_chips(monkeypatch):
    monkeypatch.setattr(OmniTpuPlatform, "_saved_spawn_env", None)
    monkeypatch.setattr(OmniTpuPlatform, "device_count", classmethod(lambda cls: 8))
    monkeypatch.setenv("TPU_VISIBLE_CHIPS", "4,5,6,7")

    OmniTpuPlatform.set_device_control_env_var("0")
    assert os.environ["TPU_VISIBLE_CHIPS"] == "0"

    OmniTpuPlatform.unset_device_control_env_var()
    assert os.environ["TPU_VISIBLE_CHIPS"] == "4,5,6,7"
    assert OmniTpuPlatform._saved_spawn_env is None


def test_set_device_control_env_var_multi_chip_and_empty(monkeypatch):
    monkeypatch.setattr(OmniTpuPlatform, "_saved_spawn_env", None)
    for key in (
        "TPU_VISIBLE_CHIPS",
        "TPU_VISIBLE_DEVICES",
        "TPU_RUNTIME_METRICS_PORTS",
        "ALLOW_MULTIPLE_LIBTPU_LOAD",
        "DEBUG_TPU_LOCAL_RANK_OFFSET",
        "WORLD_SIZE",
        "RANK",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "TORCH_TPU_SLICEBUILDER_ADDRESSES",
        "TORCH_TPU_TOPOLOGY",
        "TORCH_TPU_XPROF_SESSION_ID",
    ):
        monkeypatch.delenv(key, raising=False)

    prepared_world_sizes: list[int] = []
    monkeypatch.setattr(OmniTpuPlatform, "device_count", classmethod(lambda cls: 8))
    monkeypatch.setattr(
        OmniTpuPlatform,
        "_prepare_singlehost_tpu_env",
        classmethod(lambda cls, ws: prepared_world_sizes.append(ws)),
    )

    # Contiguous multi-chip slice uses DEBUG_TPU_LOCAL_RANK_OFFSET and never
    # sets TPU_VISIBLE_DEVICES to a comma-separated list.
    OmniTpuPlatform.set_device_control_env_var("4, 5, 6, 7")
    assert os.environ["TPU_VISIBLE_CHIPS"] == "4,5,6,7"
    assert "TPU_VISIBLE_DEVICES" not in os.environ
    assert os.environ["TPU_RUNTIME_METRICS_PORTS"] == "8435,8436,8437,8438"
    assert os.environ["ALLOW_MULTIPLE_LIBTPU_LOAD"] == "1"
    assert os.environ["DEBUG_TPU_LOCAL_RANK_OFFSET"] == "4"
    assert prepared_world_sizes == [4]

    # Empty / None clears active chips and any inherited distributed bootstrap
    # vars without running multi-host bootstrap.
    os.environ["WORLD_SIZE"] = "4"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29500"
    os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] = "localhost:29501"
    os.environ["TORCH_TPU_TOPOLOGY"] = "2x2x1"
    for empty_val in ("", "   ", None):
        OmniTpuPlatform.set_device_control_env_var(empty_val)
        assert "TPU_VISIBLE_CHIPS" not in os.environ
        assert "TPU_VISIBLE_DEVICES" not in os.environ
        assert "TPU_RUNTIME_METRICS_PORTS" not in os.environ
        assert "DEBUG_TPU_LOCAL_RANK_OFFSET" not in os.environ
        assert "WORLD_SIZE" not in os.environ
        assert "MASTER_ADDR" not in os.environ
        assert "MASTER_PORT" not in os.environ
        assert "TORCH_TPU_SLICEBUILDER_ADDRESSES" not in os.environ
        assert "TORCH_TPU_TOPOLOGY" not in os.environ
    assert prepared_world_sizes == [4]

    OmniTpuPlatform.unset_device_control_env_var()
    for key in (
        "TPU_VISIBLE_CHIPS",
        "TPU_VISIBLE_DEVICES",
        "TPU_RUNTIME_METRICS_PORTS",
        "ALLOW_MULTIPLE_LIBTPU_LOAD",
        "DEBUG_TPU_LOCAL_RANK_OFFSET",
    ):
        assert key not in os.environ


@pytest.mark.parametrize(
    "bad_devices",
    [
        "abc",
        "-1",
        "0,",
        ",1",
        "1,,2",
        "1,1",
        "0,2",
        "3,2",
        "1,2",
        "2,3,4,5",
        True,
        False,
    ],
)
def test_set_device_control_env_var_invalid_inputs_atomic(monkeypatch, bad_devices):
    monkeypatch.setattr(OmniTpuPlatform, "_saved_spawn_env", None)
    monkeypatch.setenv("TPU_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("TPU_VISIBLE_CHIPS", raising=False)

    with pytest.raises(ValueError, match="Invalid TPU visible devices specification"):
        OmniTpuPlatform.set_device_control_env_var(bad_devices)

    assert "TPU_VISIBLE_CHIPS" not in os.environ
    assert os.environ["TPU_VISIBLE_DEVICES"] == "0"

    # The snapshot stays until the caller's closing call, which clears it.
    OmniTpuPlatform.unset_device_control_env_var()
    assert OmniTpuPlatform._saved_spawn_env is None
    assert "TPU_VISIBLE_CHIPS" not in os.environ
    assert os.environ["TPU_VISIBLE_DEVICES"] == "0"


@pytest.mark.parametrize("bad_devices", ["4", 5, "4,5"])
def test_set_device_control_env_var_rejects_chips_not_on_host(monkeypatch, bad_devices):
    # A 4-chip v7x host has PjRt devices 0-7 but only chips 0-3.
    monkeypatch.setattr(OmniTpuPlatform, "_saved_spawn_env", None)
    monkeypatch.setattr(OmniTpuPlatform, "device_count", classmethod(lambda cls: 4))
    monkeypatch.setenv("TPU_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("TPU_VISIBLE_CHIPS", raising=False)

    with pytest.raises(ValueError, match="do not exist on this host"):
        OmniTpuPlatform.set_device_control_env_var(bad_devices)

    assert "TPU_VISIBLE_CHIPS" not in os.environ
    assert os.environ["TPU_VISIBLE_DEVICES"] == "0"

    OmniTpuPlatform.unset_device_control_env_var()
    assert OmniTpuPlatform._saved_spawn_env is None
    assert os.environ["TPU_VISIBLE_DEVICES"] == "0"


def test_scoped_spawn_device_env_roundtrip(monkeypatch):
    import threading

    from vllm_omni.engine import stage_engine_startup

    platform = OmniTpuPlatform()
    monkeypatch.setattr(stage_engine_startup, "current_omni_platform", platform)
    monkeypatch.setattr(OmniTpuPlatform, "_saved_spawn_env", None)
    monkeypatch.setattr(OmniTpuPlatform, "device_count", classmethod(lambda cls: 8))
    monkeypatch.delenv("TPU_VISIBLE_CHIPS", raising=False)
    monkeypatch.delenv("TPU_RUNTIME_METRICS_PORTS", raising=False)
    monkeypatch.setenv("ALLOW_MULTIPLE_LIBTPU_LOAD", "1")
    monkeypatch.setenv("TPU_VISIBLE_DEVICES", "0")

    lock = threading.Lock()
    with stage_engine_startup.scoped_spawn_device_env(
        "1", lock, stage_id=1, replica_id=0
    ):
        assert os.environ["TPU_VISIBLE_CHIPS"] == "1"
        assert os.environ["TPU_VISIBLE_DEVICES"] == "1"
        assert os.environ["TPU_RUNTIME_METRICS_PORTS"] == "8432"
        assert os.environ["ALLOW_MULTIPLE_LIBTPU_LOAD"] == "1"

    assert "TPU_VISIBLE_CHIPS" not in os.environ
    assert "TPU_RUNTIME_METRICS_PORTS" not in os.environ
    assert os.environ["TPU_VISIBLE_DEVICES"] == "0"
    assert os.environ["ALLOW_MULTIPLE_LIBTPU_LOAD"] == "1"
    assert OmniTpuPlatform._saved_spawn_env is None

    # Also check restoration when TPU_VISIBLE_CHIPS was pre-set in parent
    # (both multi-chip and same-chip cases): scoped_spawn_device_env's finally
    # calls set_device_control_env_var(previous_visible_devices), which must
    # restore the exact pre-spawn parent state without running multi-chip PjRt
    # bootstrap in the parent orchestrator or leaving _saved_spawn_env dirty.
    prepared_world_sizes: list[int] = []
    monkeypatch.setattr(
        OmniTpuPlatform,
        "_prepare_singlehost_tpu_env",
        classmethod(lambda cls, ws: prepared_world_sizes.append(ws)),
    )
    monkeypatch.setenv("TPU_VISIBLE_CHIPS", "0,1")
    with stage_engine_startup.scoped_spawn_device_env(
        "1", lock, stage_id=1, replica_id=0
    ):
        assert os.environ["TPU_VISIBLE_CHIPS"] == "1"
        assert os.environ["TPU_VISIBLE_DEVICES"] == "1"
        assert os.environ["TPU_RUNTIME_METRICS_PORTS"] == "8432"

    assert os.environ["TPU_VISIBLE_CHIPS"] == "0,1"
    assert os.environ["TPU_VISIBLE_DEVICES"] == "0"
    assert "TPU_RUNTIME_METRICS_PORTS" not in os.environ
    assert "DEBUG_TPU_LOCAL_RANK_OFFSET" not in os.environ
    assert prepared_world_sizes == []
    assert OmniTpuPlatform._saved_spawn_env is None

    # Same-chip case: parent TPU_VISIBLE_CHIPS="0" and stage_visible_devices="0".
    monkeypatch.setenv("TPU_VISIBLE_CHIPS", "0")
    with stage_engine_startup.scoped_spawn_device_env(
        "0", lock, stage_id=0, replica_id=0
    ):
        assert os.environ["TPU_VISIBLE_CHIPS"] == "0"
        assert os.environ["TPU_VISIBLE_DEVICES"] == "0"
        assert os.environ["TPU_RUNTIME_METRICS_PORTS"] == "8431"
        assert os.environ["ALLOW_MULTIPLE_LIBTPU_LOAD"] == "1"

    assert os.environ["TPU_VISIBLE_CHIPS"] == "0"
    assert os.environ["TPU_VISIBLE_DEVICES"] == "0"
    assert "TPU_RUNTIME_METRICS_PORTS" not in os.environ
    assert OmniTpuPlatform._saved_spawn_env is None


def test_scoped_spawn_device_env_restores_parent_value_that_fails_validation(
    monkeypatch,
):
    import threading

    from vllm_omni.engine import stage_engine_startup

    platform = OmniTpuPlatform()
    monkeypatch.setattr(stage_engine_startup, "current_omni_platform", platform)
    monkeypatch.setattr(OmniTpuPlatform, "_saved_spawn_env", None)
    monkeypatch.setattr(OmniTpuPlatform, "device_count", classmethod(lambda cls: 8))
    monkeypatch.delenv("TPU_RUNTIME_METRICS_PORTS", raising=False)
    monkeypatch.setenv("TPU_VISIBLE_DEVICES", "0")
    # A non-contiguous parent value is legal for the user to set, but a stage
    # spec like this is rejected by _parse_visible_chip_ids.
    monkeypatch.setenv("TPU_VISIBLE_CHIPS", "0,2")

    with stage_engine_startup.scoped_spawn_device_env(
        "1", threading.Lock(), stage_id=1, replica_id=0
    ):
        assert os.environ["TPU_VISIBLE_CHIPS"] == "1"
        assert os.environ["TPU_VISIBLE_DEVICES"] == "1"

    assert os.environ["TPU_VISIBLE_CHIPS"] == "0,2"
    assert os.environ["TPU_VISIBLE_DEVICES"] == "0"
    assert "TPU_RUNTIME_METRICS_PORTS" not in os.environ
    assert OmniTpuPlatform._saved_spawn_env is None


def test_scoped_spawn_device_env_failed_pin_keeps_parent_env(monkeypatch):
    import threading

    from vllm_omni.engine import stage_engine_startup

    platform = OmniTpuPlatform()
    monkeypatch.setattr(stage_engine_startup, "current_omni_platform", platform)
    monkeypatch.setattr(OmniTpuPlatform, "_saved_spawn_env", None)
    prepared_world_sizes: list[int] = []
    monkeypatch.setattr(
        OmniTpuPlatform,
        "_prepare_singlehost_tpu_env",
        classmethod(lambda cls, ws: prepared_world_sizes.append(ws)),
    )
    parent_env = {
        "TPU_VISIBLE_CHIPS": "0,1,2,3,4,5,6,7",
        "MASTER_PORT": "29500",
        "WORLD_SIZE": "8",
    }
    for key, value in parent_env.items():
        monkeypatch.setenv(key, value)
    for key in (
        "ALLOW_MULTIPLE_LIBTPU_LOAD",
        "DEBUG_TPU_LOCAL_RANK_OFFSET",
        "TPU_RUNTIME_METRICS_PORTS",
        "TPU_VISIBLE_DEVICES",
    ):
        monkeypatch.delenv(key, raising=False)

    # "1,2" is rejected as a stage spec. scoped_spawn_device_env's finally then
    # passes the parent's value, which is a valid stage spec, so it must be
    # read as a restore and not pinned as a stage.
    with (
        pytest.raises(ValueError, match="must start at a multiple of 2"),
        stage_engine_startup.scoped_spawn_device_env(
            "1,2", threading.Lock(), stage_id=1, replica_id=0
        ),
    ):
        pass

    for key, value in parent_env.items():
        assert os.environ[key] == value
    assert "ALLOW_MULTIPLE_LIBTPU_LOAD" not in os.environ
    assert "DEBUG_TPU_LOCAL_RANK_OFFSET" not in os.environ
    assert "TPU_RUNTIME_METRICS_PORTS" not in os.environ
    assert "TPU_VISIBLE_DEVICES" not in os.environ
    assert prepared_world_sizes == []
    assert OmniTpuPlatform._saved_spawn_env is None


def test_multi_chip_pin_runs_bootstrap_without_visible_chips(monkeypatch):
    # With no chips, the bootstrap must run (and fail loudly in
    # _get_tpu_topology) instead of spawning a stage with no MASTER_PORT.
    monkeypatch.setattr(OmniTpuPlatform, "_saved_spawn_env", None)
    monkeypatch.setattr(OmniTpuPlatform, "device_count", classmethod(lambda cls: 0))
    prepared_world_sizes: list[int] = []
    monkeypatch.setattr(
        OmniTpuPlatform,
        "_prepare_singlehost_tpu_env",
        classmethod(lambda cls, ws: prepared_world_sizes.append(ws)),
    )
    try:
        OmniTpuPlatform.set_device_control_env_var("2,3")
        assert prepared_world_sizes == [2]
    finally:
        OmniTpuPlatform.unset_device_control_env_var()


def _find_free_tpu_chips(num_chips: int, needed: int = 2) -> list[str]:
    """Return unheld TPU chip IDs, preferring non-zero chips first."""
    from tests.tpu_release import tpu_device_owners

    owners = tpu_device_owners()
    candidates = [*range(1, num_chips), 0]
    free: list[str] = []
    for chip_id in candidates:
        vfio_path = f"/dev/vfio/{chip_id}"
        accel_path = f"/dev/accel{chip_id}"
        if os.path.exists(vfio_path):
            try:
                fd = os.open(vfio_path, os.O_RDWR)
            except OSError:
                continue
            os.close(fd)
        elif accel_path in owners:
            continue
        free.append(str(chip_id))
        if len(free) == needed:
            break
    return free


def _tpu_stage_probe_worker(barrier, result_queue, stage_id: int) -> None:
    import os

    import torch
    import torch_tpu  # noqa: F401

    if barrier is not None:
        barrier.wait(timeout=60)
    x = torch.full((4,), float(stage_id + 1), device=torch.device("tpu"))
    y = (x * 2.0).cpu().tolist()
    torch.accelerator.synchronize()
    if barrier is not None:
        barrier.wait(timeout=60)
    result_queue.put(
        (
            stage_id,
            os.environ.get("TPU_VISIBLE_CHIPS"),
            os.environ.get("TPU_VISIBLE_DEVICES"),
            os.environ.get("TPU_RUNTIME_METRICS_PORTS"),
            os.environ.get("ALLOW_MULTIPLE_LIBTPU_LOAD"),
            y,
        )
    )


@pytest.mark.nightly
@pytest.mark.multichip
@pytest.mark.spawns_tpu_workers
@pytest.mark.tpu_test
def test_tpu_single_stage_subprocess_chip_pinning(monkeypatch):
    import multiprocessing as mp
    import threading

    from vllm_omni.engine import stage_engine_startup

    num_chips = OmniTpuPlatform.device_count()
    if num_chips < 1:
        pytest.fail("tpu_test lane has no TPU chip")

    free_chips = _find_free_tpu_chips(num_chips, needed=1)
    if not free_chips:
        pytest.fail(f"No free TPU chip on {num_chips}-chip tpu_test host")
    chip_0 = free_chips[0]

    platform = OmniTpuPlatform()
    monkeypatch.setattr(stage_engine_startup, "current_omni_platform", platform)
    monkeypatch.setattr(OmniTpuPlatform, "_saved_spawn_env", None)
    monkeypatch.delenv("TPU_VISIBLE_CHIPS", raising=False)

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    lock = threading.Lock()

    with stage_engine_startup.scoped_spawn_device_env(
        chip_0, lock, stage_id=0, replica_id=0
    ):
        proc = ctx.Process(target=_tpu_stage_probe_worker, args=(None, result_queue, 0))
        proc.start()

    assert "TPU_VISIBLE_CHIPS" not in os.environ
    assert OmniTpuPlatform._saved_spawn_env is None

    proc.join(timeout=120)
    assert proc.exitcode == 0, f"Stage child failed with exitcode {proc.exitcode}"

    stage_id, chips, vis_dev, metrics_ports, multi_load, vals = result_queue.get(
        timeout=10
    )
    assert (stage_id, chips, vis_dev, metrics_ports, multi_load, vals) == (
        0,
        chip_0,
        chip_0,
        str(8431 + int(chip_0)),
        "1",
        [2.0, 2.0, 2.0, 2.0],
    )


@pytest.mark.nightly
@pytest.mark.multichip
@pytest.mark.spawns_tpu_workers
@pytest.mark.tpu_test
def test_tpu_two_stage_concurrent_subprocess_chip_isolation(monkeypatch):
    import multiprocessing as mp
    import threading

    from vllm_omni.engine import stage_engine_startup

    num_chips = OmniTpuPlatform.device_count()
    if num_chips < 2:
        pytest.fail(f"multichip lane has {num_chips} TPU chip(s), needs 2")

    free_chips = _find_free_tpu_chips(num_chips, needed=2)
    if len(free_chips) < 2:
        pytest.fail(
            f"Needs 2 free TPU chips on {num_chips}-chip host, found {free_chips}"
        )
    chip_a, chip_b = free_chips[0], free_chips[1]

    platform = OmniTpuPlatform()
    monkeypatch.setattr(stage_engine_startup, "current_omni_platform", platform)
    monkeypatch.setattr(OmniTpuPlatform, "_saved_spawn_env", None)

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(2)
    result_queue = ctx.Queue()
    lock = threading.Lock()

    with stage_engine_startup.scoped_spawn_device_env(
        chip_a, lock, stage_id=0, replica_id=0
    ):
        proc_a = ctx.Process(
            target=_tpu_stage_probe_worker, args=(barrier, result_queue, 0)
        )
        proc_a.start()

    with stage_engine_startup.scoped_spawn_device_env(
        chip_b, lock, stage_id=1, replica_id=0
    ):
        proc_b = ctx.Process(
            target=_tpu_stage_probe_worker, args=(barrier, result_queue, 1)
        )
        proc_b.start()

    proc_a.join(timeout=120)
    proc_b.join(timeout=120)
    assert proc_a.exitcode == 0, f"Stage 0 child failed with exitcode {proc_a.exitcode}"
    assert proc_b.exitcode == 0, f"Stage 1 child failed with exitcode {proc_b.exitcode}"

    results = {
        stage_id: (chips, vis_dev, metrics_ports, multi_load, vals)
        for stage_id, chips, vis_dev, metrics_ports, multi_load, vals in (
            result_queue.get(timeout=10),
            result_queue.get(timeout=10),
        )
    }
    assert results[0] == (
        chip_a,
        chip_a,
        str(8431 + int(chip_a)),
        "1",
        [2.0, 2.0, 2.0, 2.0],
    )
    assert results[1] == (
        chip_b,
        chip_b,
        str(8431 + int(chip_b)),
        "1",
        [4.0, 4.0, 4.0, 4.0],
    )


def test_wan_vae_halo_allgather_patch(monkeypatch):
    from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard

    orig_fn = getattr(
        wan_spatial_shard,
        "_tpu_orig_halo_exchange_p2p",
        wan_spatial_shard._halo_exchange_p2p,
    )
    orig_ag = getattr(
        wan_spatial_shard,
        "_tpu_orig_all_gather_along_dim",
        wan_spatial_shard.all_gather_along_dim,
    )
    monkeypatch.setattr(wan_spatial_shard, "_halo_exchange_p2p", orig_fn)
    monkeypatch.setattr(wan_spatial_shard, "all_gather_along_dim", orig_ag)
    monkeypatch.delattr(wan_spatial_shard, "_tpu_orig_halo_exchange_p2p", raising=False)
    monkeypatch.delattr(
        wan_spatial_shard, "_tpu_orig_all_gather_along_dim", raising=False
    )

    # Only the patch under test; monkeypatch restores both module attributes.
    _patch_wan_vae_halo_allgather()
    assert wan_spatial_shard._tpu_orig_halo_exchange_p2p is orig_fn
    patched = wan_spatial_shard._halo_exchange_p2p
    assert patched is not orig_fn

    _patch_wan_vae_halo_allgather()
    assert wan_spatial_shard._halo_exchange_p2p is patched
    assert wan_spatial_shard._tpu_orig_halo_exchange_p2p is orig_fn


def test_wan_vae_multichip_patches_applied(monkeypatch):
    from vllm_omni.diffusion.distributed.autoencoders import (
        autoencoder_kl_wan,
        distributed_vae_executor,
        wan_spatial_shard,
    )

    executor_cls = distributed_vae_executor.DistributedVaeExecutor
    vae_cls = autoencoder_kl_wan.DistributedAutoencoderKLWan

    orig_halo = getattr(
        wan_spatial_shard,
        "_tpu_orig_halo_exchange_p2p",
        wan_spatial_shard._halo_exchange_p2p,
    )
    orig_ag = getattr(
        wan_spatial_shard,
        "_tpu_orig_all_gather_along_dim",
        wan_spatial_shard.all_gather_along_dim,
    )
    orig_compute = getattr(
        executor_cls,
        "_tpu_orig_compute_global_padding_shape",
        executor_cls._compute_global_padding_shape,
    )
    orig_gather = getattr(
        executor_cls,
        "_tpu_orig_gather_tensors",
        executor_cls.gather_tensors,
    )
    orig_sync = getattr(
        executor_cls,
        "_tpu_orig_sync_final_result",
        executor_cls._sync_final_result,
    )
    orig_encode = getattr(vae_cls, "_tpu_orig_encode", vae_cls._encode)
    orig_tiled_encode = vae_cls.tiled_encode

    def _clear_attr(target, name):
        monkeypatch.setattr(target, name, None, raising=False)
        monkeypatch.delattr(target, name)

    monkeypatch.setattr(wan_spatial_shard, "_halo_exchange_p2p", orig_halo)
    monkeypatch.setattr(wan_spatial_shard, "all_gather_along_dim", orig_ag)
    _clear_attr(wan_spatial_shard, "_tpu_orig_halo_exchange_p2p")
    _clear_attr(wan_spatial_shard, "_tpu_orig_all_gather_along_dim")

    monkeypatch.setattr(executor_cls, "_compute_global_padding_shape", orig_compute)
    monkeypatch.setattr(executor_cls, "gather_tensors", orig_gather)
    monkeypatch.setattr(executor_cls, "_sync_final_result", orig_sync)
    _clear_attr(executor_cls, "_tpu_orig_compute_global_padding_shape")
    _clear_attr(executor_cls, "_tpu_orig_gather_tensors")
    _clear_attr(executor_cls, "_tpu_orig_sync_final_result")

    monkeypatch.setattr(vae_cls, "_encode", orig_encode)
    _clear_attr(vae_cls, "_tpu_orig_encode")

    apply_wan_vae_multichip_patches()

    assert wan_spatial_shard._halo_exchange_p2p is not orig_halo
    assert wan_spatial_shard._tpu_orig_halo_exchange_p2p is orig_halo
    assert wan_spatial_shard.all_gather_along_dim is not orig_ag
    assert wan_spatial_shard._tpu_orig_all_gather_along_dim is orig_ag

    assert executor_cls._compute_global_padding_shape is not orig_compute
    assert executor_cls._tpu_orig_compute_global_padding_shape is orig_compute
    assert executor_cls.gather_tensors is not orig_gather
    assert executor_cls._tpu_orig_gather_tensors is orig_gather
    assert executor_cls._sync_final_result is not orig_sync
    assert executor_cls._tpu_orig_sync_final_result is orig_sync

    assert vae_cls._encode is not orig_encode
    assert vae_cls._tpu_orig_encode is orig_encode
    assert vae_cls.tiled_encode is orig_tiled_encode


def _non_ring_reference_bshd(q, k, v, scale):
    """Single-device f32 softmax attention over (B, S, H, D) inputs."""
    import jax
    import jax.numpy as jnp

    heads_per_kv = q.shape[2] // k.shape[2]
    k_rep = jnp.repeat(k, heads_per_kv, axis=2).astype(jnp.float32)
    v_rep = jnp.repeat(v, heads_per_kv, axis=2).astype(jnp.float32)
    scores = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32), k_rep) * scale
    probs = jax.nn.softmax(scores, axis=-1)
    return jnp.einsum("bhqk,bkhd->bqhd", probs, v_rep).astype(q.dtype)


_HOST_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"
# Tests whose cases share one CPU-only child pytest run.
_CPU_CHILD_TESTS = (
    "test_ring_flash_attention_bhsd_matches_non_ring",
    "test_ring_ulysses_2d_matches_non_ring_reference",
)
_cpu_child_run: subprocess.CompletedProcess[str] | None = None


def _cpu_devices_or_rerun(request, count):
    """Returns ``count`` JAX CPU devices, or None once the child run passed.

    XLA reads the host device count only when JAX starts, so this process
    cannot raise it after the fact. With too few CPU devices, every case of
    ``_CPU_CHILD_TESTS`` runs once in a single child pytest whose JAX uses 8
    CPU devices only; each case here then checks that its own copy passed.
    The child skips conftest.py (``--noconftest``): its autouse fixtures would
    open the TPU this process already holds. The env of this process is not
    changed.
    """
    global _cpu_child_run
    import jax

    devices = jax.devices("cpu")
    if len(devices) >= count:
        return devices[:count]
    xla_flags = os.environ.get("XLA_FLAGS", "")
    if (
        os.environ.get("JAX_PLATFORMS") == "cpu"
        and _HOST_DEVICE_COUNT_FLAG in xla_flags
    ):
        pytest.skip(f"Requires {count} CPU devices")
    if _cpu_child_run is None:
        kept = [
            t for t in xla_flags.split() if not t.startswith(_HOST_DEVICE_COUNT_FLAG)
        ]
        env = {
            **os.environ,
            "JAX_PLATFORMS": "cpu",
            "XLA_FLAGS": " ".join([*kept, f"{_HOST_DEVICE_COUNT_FLAG}=8"]),
        }
        _cpu_child_run = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--noconftest",
                "--color=no",
                "-p",
                "no:cacheprovider",
                "-q",
                "-rA",
                str(request.node.path),
                "-k",
                " or ".join(_CPU_CHILD_TESTS),
            ],
            cwd=request.config.rootpath,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    proc = _cpu_child_run
    assert proc.returncode == 0 and f"PASSED {request.node.nodeid}" in proc.stdout, (
        f"{proc.stdout}\n{proc.stderr}"
    )
    return None


def test_ring_lse_helpers_match_single_pass():
    import jax
    import jax.numpy as jnp
    import numpy as np

    from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
        RING_LSE_INIT,
        merge_partials,
        partial_to_lse,
        residual_reference_bhsd,
    )

    key = jax.random.PRNGKey(0)
    kq, kk, kv = jax.random.split(key, 3)
    b, h_q, h_kv, s_q, s_kv, d = 2, 4, 2, 32, 64, 16
    scale = 1.0 / math.sqrt(d)
    q = jax.random.normal(kq, (b, h_q, s_q, d), jnp.bfloat16)
    k = jax.random.normal(kk, (b, h_kv, s_kv, d), jnp.bfloat16)
    v = jax.random.normal(kv, (b, h_kv, s_kv, d), jnp.bfloat16)

    o_full_un, m_full, l_full = residual_reference_bhsd(q, k, v, scale=scale)
    o_full, lse_full = partial_to_lse(o_full_un, m_full, l_full)

    # Merge 4 KV chunks and compare against single-pass attention.
    o_acc = jnp.zeros_like(o_full)
    lse_acc = jnp.full_like(lse_full, RING_LSE_INIT)
    for k_chunk, v_chunk in zip(jnp.split(k, 4, axis=2), jnp.split(v, 4, axis=2)):
        o_un, m_c, l_c = residual_reference_bhsd(q, k_chunk, v_chunk, scale=scale)
        o_c, lse_c = partial_to_lse(o_un, m_c, l_c)
        o_acc, lse_acc = merge_partials(o_acc, lse_acc, o_c, lse_c)

    np.testing.assert_allclose(
        np.asarray(o_acc), np.asarray(o_full), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(lse_acc), np.asarray(lse_full), rtol=1e-5, atol=1e-5
    )

    # Merging with an empty partial (l == 0) leaves the accumulator unchanged.
    o_empty, lse_empty = partial_to_lse(
        jnp.zeros_like(o_full), jnp.zeros_like(m_full), jnp.zeros_like(l_full)
    )
    o_after, lse_after = merge_partials(o_full, lse_full, o_empty, lse_empty)
    np.testing.assert_allclose(
        np.asarray(o_after), np.asarray(o_full), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(lse_after), np.asarray(lse_full), rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize("ring_size,h_q,h_kv", [(1, 4, 4), (2, 4, 4), (4, 4, 2)])
def test_ring_flash_attention_bhsd_matches_non_ring(request, ring_size, h_q, h_kv):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, PartitionSpec

    from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
        residual_reference_bhsd,
        ring_flash_attention_bhsd,
    )

    cpu_devices = _cpu_devices_or_rerun(request, ring_size)
    if cpu_devices is None:
        return
    mesh = Mesh(np.array(cpu_devices), ("ring",))
    b, s_per_rank, d = 2, 16, 16
    s_total = s_per_rank * ring_size
    scale = 1.0 / math.sqrt(d)

    kq, kk, kv = jax.random.split(jax.random.PRNGKey(10 + ring_size), 3)
    q_full = jax.random.normal(kq, (b, s_total, h_q, d), jnp.bfloat16)
    k_full = jax.random.normal(kk, (b, s_total, h_kv, d), jnp.bfloat16)
    v_full = jax.random.normal(kv, (b, s_total, h_kv, d), jnp.bfloat16)
    want = _non_ring_reference_bshd(q_full, k_full, v_full, scale)

    q_sharded = q_full.reshape(b, ring_size, s_per_rank, h_q, d).transpose(
        1, 0, 3, 2, 4
    )
    k_sharded = k_full.reshape(b, ring_size, s_per_rank, h_kv, d).transpose(
        1, 0, 3, 2, 4
    )
    v_sharded = v_full.reshape(b, ring_size, s_per_rank, h_kv, d).transpose(
        1, 0, 3, 2, 4
    )
    spec = PartitionSpec("ring", None, None, None, None)

    def _run(q_s, k_s, v_s):
        out = ring_flash_attention_bhsd(
            q_s[0],
            k_s[0],
            v_s[0],
            ring_axis="ring",
            scale=scale,
            residual_fn=residual_reference_bhsd,
        )
        return out[None]

    got_sharded = jax.jit(
        jax.shard_map(
            _run,
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        )
    )(q_sharded, k_sharded, v_sharded)
    got = got_sharded.transpose(1, 0, 3, 2, 4).reshape(b, s_total, h_q, d)
    np.testing.assert_allclose(
        np.asarray(got, np.float32),
        np.asarray(want, np.float32),
        rtol=2e-2,
        atol=2e-2,
    )


@pytest.mark.parametrize(
    "cfg_size,ring_size,uly_size,h_q,h_kv",
    [
        (2, 2, 2, 4, 4),
        (2, 2, 2, 4, 2),
        (2, 4, 1, 4, 2),
        (1, 2, 2, 4, 4),
        (2, 2, 1, 4, 2),
    ],
)
def test_ring_ulysses_2d_matches_non_ring_reference(
    request, cfg_size, ring_size, uly_size, h_q, h_kv
):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, PartitionSpec

    from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
        residual_reference_bhsd,
        ring_ulysses_flash_attention_bshd,
    )

    n_dev = cfg_size * ring_size * uly_size
    cpu_devices = _cpu_devices_or_rerun(request, n_dev)
    if cpu_devices is None:
        return
    mesh = Mesh(
        np.array(cpu_devices).reshape(cfg_size, ring_size, uly_size),
        ("batch", "ring", "uly"),
    )
    b, s_per_sp, d = 1, 12, 16
    sp_size = ring_size * uly_size
    s_total = s_per_sp * sp_size
    scale = 1.0 / math.sqrt(d)

    kq, kk, kv = jax.random.split(jax.random.PRNGKey(42), 3)
    q_full = jax.random.normal(kq, (cfg_size, b, s_total, h_q, d), jnp.bfloat16)
    k_full = jax.random.normal(kk, (cfg_size, b, s_total, h_kv, d), jnp.bfloat16)
    v_full = jax.random.normal(kv, (cfg_size, b, s_total, h_kv, d), jnp.bfloat16)

    want_branches = [
        _non_ring_reference_bshd(q_full[c], k_full[c], v_full[c], scale)
        for c in range(cfg_size)
    ]
    want = jnp.stack(want_branches, axis=0)

    def _shard_sp(x):
        return x.reshape(
            cfg_size, b, ring_size, uly_size, s_per_sp, x.shape[3], d
        ).transpose(0, 2, 3, 1, 4, 5, 6)

    q_in = _shard_sp(q_full)
    k_in = _shard_sp(k_full)
    v_in = _shard_sp(v_full)
    spec = PartitionSpec("batch", "ring", "uly", None, None, None, None)

    def _body(q_loc, k_loc, v_loc):
        out = ring_ulysses_flash_attention_bshd(
            q_loc[0, 0, 0],
            k_loc[0, 0, 0],
            v_loc[0, 0, 0],
            ring_axis="ring",
            uly_axis="uly" if uly_size > 1 else None,
            scale=scale,
            residual_fn=residual_reference_bhsd,
        )
        return out[None, None, None]

    got_sharded = jax.jit(
        jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        )
    )(q_in, k_in, v_in)
    got = got_sharded.transpose(0, 3, 1, 2, 4, 5, 6).reshape(
        cfg_size, b, s_total, h_q, d
    )
    np.testing.assert_allclose(
        np.asarray(got, np.float32),
        np.asarray(want, np.float32),
        rtol=2e-2,
        atol=2e-2,
    )


def test_tpu_ring_ulysses_pallas_stablehlo_export():
    import jax
    import jax.export
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, PartitionSpec
    from torch_tpu._internal.pallas.pallas import _PallasDevice

    from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
        _RING_MEASURED_BLOCK_OVERRIDES,
        ring_ulysses_flash_attention_bshd,
    )

    assert _RING_MEASURED_BLOCK_OVERRIDES[(7, 37800, 37800)] == {
        "block_q": 6400,
        "block_kv": 2048,
        "block_kv_compute": 2048,
    }
    assert _RING_MEASURED_BLOCK_OVERRIDES[(7, 18900, 18900)] == {
        "block_q": 9472,
        "block_kv": 1024,
        "block_kv_compute": 1024,
    }
    assert _RING_MEASURED_BLOCK_OVERRIDES[(7, 55800, 55800)] == {
        "block_q": 6400,
        "block_kv": 2048,
        "block_kv_compute": 2048,
    }

    devs = [_PallasDevice(id=i, process_index=i, device_kind="TPU7x") for i in range(8)]
    mesh = Mesh(np.array(devs).reshape(2, 2, 2), ("batch", "ring", "uly"))
    spec = PartitionSpec("batch", "ring", "uly", None, None, None, None)
    scale = 1.0 / math.sqrt(128)

    def _body(q, k, v):
        out = ring_ulysses_flash_attention_bshd(
            q[0, 0, 0],
            k[0, 0, 0],
            v[0, 0, 0],
            ring_axis="ring",
            uly_axis="uly",
            scale=scale,
        )
        return out[None, None, None]

    fn = jax.jit(
        jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        )
    )
    shape = jax.ShapeDtypeStruct((2, 2, 2, 1, 1024, 4, 128), jnp.bfloat16)
    exported = jax.export.export(
        fn,
        platforms=["tpu"],
        disabled_checks=[jax.export.DisabledSafetyCheck.custom_call("ALL")],
    )(shape, shape, shape)
    mlir = str(exported.mlir_module())
    assert "stablehlo.collective_permute" in mlir
    assert "stablehlo.all_to_all" in mlir
    assert "stablehlo.all_gather" not in mlir
    assert "tpu_custom_call" in mlir

    from torch_tpu._internal.pallas import pallas as pallas_impl

    from vllm_omni_torchtpu.attention import _ring_ulysses_attention_op

    _ring_ulysses_attention_op.cache_clear()
    orig_tp = pallas_impl.torch_placeholder
    registered_names: list[str] = []
    with (
        patch("vllm_omni_torchtpu.attention.pallas.get_pallas_mesh", return_value=mesh),
        patch.object(pallas_impl, "_validate_pallas_mesh_world_size"),
        patch.object(
            pallas_impl.tpu_torch_pallas, "lookup_custom_kernel", return_value=False
        ),
        patch.object(
            pallas_impl.tpu_torch_pallas,
            "register_custom_kernel",
            side_effect=lambda name, *args, **kw: registered_names.append(name),
        ),
        patch.object(
            pallas_impl.tpu_torch_pallas,
            "call_custom_kernel",
            side_effect=lambda name, fp, inputs, output_shapes, **kw: output_shapes,
        ),
        patch.object(
            pallas_impl,
            "torch_placeholder",
            side_effect=lambda aval, mesh=None, partition_spec=None, device="cpu": (
                orig_tp(aval, mesh=mesh, partition_spec=partition_spec, device="cpu")
            ),
        ),
    ):
        op = _ring_ulysses_attention_op(2, 2, 2, True)
        q = torch.empty((1, 1, 1, 1, 1024, 4, 128), dtype=torch.bfloat16)
        out = op(q, q, q, scale)
        assert out.shape == q.shape
    assert registered_names == ["pallas::diffusion_ring_ulysses_attn_2_2_2"]
    _ring_ulysses_attention_op.cache_clear()


def _make_ring_attention_layer(
    ring_runner=None, strategy=None, softmax_scale=0.25, causal=False
):
    layer = object.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.use_ring = ring_runner is not None
    layer.ring_runner = ring_runner
    layer._no_parallel_strategy = object()
    layer.parallel_strategy = strategy or layer._no_parallel_strategy
    layer.softmax_scale = softmax_scale
    layer.causal = causal
    layer._explicit_cross_contract = False
    layer.attention = None
    layer._disable_kv_quant = True
    layer._kv_cache_dtype = None
    layer._kv_cache_skip_steps = None
    layer._kv_cache_skip_layers = None
    layer.paged_kv_cache_role = None
    return layer


def test_ring_attention_patch_and_dispatch(monkeypatch):
    import vllm_omni_torchtpu.patches.ring_attention as ring_patches
    from vllm_omni_torchtpu.attention import tpu_ring_flash_attention
    from vllm_omni_torchtpu.patches.ring_attention import _patch_ring_attention

    def _orig_run(
        self, query, key, value, attn_metadata=None, softmax_scale=None, causal=False
    ):
        return "native_ring"

    def _orig_forward_impl(self, query, key, value, attn_metadata=None):
        if self.use_ring and self.ring_runner is not None:
            return self.ring_runner.run_attention(
                query,
                key,
                value,
                attn_metadata,
                softmax_scale=self.softmax_scale,
                causal=self.causal,
            )
        return "native_attn"

    monkeypatch.setattr(RingParallelAttention, "run_attention", _orig_run)
    monkeypatch.setattr(Attention, "_forward_impl", _orig_forward_impl)
    _patch_ring_attention()
    calls = []

    def _fake_op(outer_size, ring_size, uly_size, fuse_ulysses):
        def _run(q, k, v, scale):
            calls.append((outer_size, ring_size, uly_size, fuse_ulysses, scale))
            return q.clone()

        return _run

    monkeypatch.setattr(
        "vllm_omni_torchtpu.attention._ring_ulysses_attention_op", _fake_op
    )

    sp_group = SimpleNamespace(ring_world_size=2, ulysses_world_size=2)
    runner = RingParallelAttention(sp_group, attn_backend_pref="TPU_FLASH_ATTN")
    strategy = SimpleNamespace(name="ulysses", _scatter_idx=2, _gather_idx=1)
    layer = _make_ring_attention_layer(
        ring_runner=runner,
        strategy=strategy,
        softmax_scale=0.125,
    )
    monkeypatch.setattr(
        layer, "_get_active_parallel_strategy", lambda: layer.parallel_strategy
    )
    monkeypatch.setattr(layer, "is_paged_kv_active", lambda: False)

    q = torch.randn(1, 16, 4, 16, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 4, 16, dtype=torch.bfloat16)
    v = torch.randn(1, 16, 4, 16, dtype=torch.bfloat16)

    # 1. Hybrid Ring+Ulysses Attention._forward_impl fuses Ulysses all-to-all.
    out = layer._forward_impl(q, k, v)
    assert out.shape == q.shape
    assert calls == [(1, 2, 2, True, 0.125)]

    # 2. Direct RingParallelAttention.run_attention runs 1D ring (fuse_ulysses=False).
    calls.clear()
    out_ring = runner.run_attention(q, k, v, softmax_scale=0.25)
    assert out_ring.shape == q.shape
    assert calls == [(1, 2, 2, False, 0.25)]

    # 3. Calls that do not fit the TPU ring kernel (causal=True, float32,
    # attn_mask, joint_query, or SDPA pref) raise at ring_world_size > 1: the
    # vLLM-Omni P2P ring fallback is not supported on TPU.
    calls.clear()
    with patch.object(ring_patches.logger, "warning_once") as mock_warn:
        with pytest.raises(NotImplementedError, match="causal=True"):
            runner.run_attention(q, k, v, causal=True)
        with pytest.raises(NotImplementedError, match="dtype=torch.float32"):
            runner.run_attention(q.float(), k.float(), v.float())
        masked_meta = SimpleNamespace(attn_mask=torch.ones(1, 16, dtype=torch.bool))
        with pytest.raises(NotImplementedError, match="metadata=SimpleNamespace"):
            runner.run_attention(q, k, v, attn_metadata=masked_meta)
        # joint_meta: the fused path logs why it cannot fuse Ulysses, then the
        # 1-D ring runner raises.
        joint_meta = SimpleNamespace(joint_query=q, extra={})
        with pytest.raises(NotImplementedError, match="not supported on TPU"):
            layer._forward_impl(q, k, v, attn_metadata=joint_meta)
        sdpa_runner = RingParallelAttention(sp_group, attn_backend_pref="TPU_SDPA")
        with pytest.raises(NotImplementedError, match="attn_backend_pref="):
            sdpa_runner.run_attention(q, k, v)
    assert calls == []
    warned = [str(c.args[0]) for c in mock_warn.call_args_list]
    assert not any("does not fit the TPU Pallas ring kernel" in w for w in warned)
    assert sum("cannot fuse Ulysses" in w for w in warned) == 1

    # 3b. With ring_world_size == 1 a call that does not fit the kernel still
    # logs once and runs upstream (no P2P ring exchange happens).
    single_runner = RingParallelAttention(
        SimpleNamespace(ring_world_size=1, ulysses_world_size=2),
        attn_backend_pref="TPU_FLASH_ATTN",
    )
    with patch.object(ring_patches.logger, "warning_once") as mock_warn:
        assert single_runner.run_attention(q, k, v, causal=True) == "native_ring"
    assert calls == []
    warned = [str(c.args[0]) for c in mock_warn.call_args_list]
    assert sum("does not fit the TPU Pallas ring kernel" in w for w in warned) == 1

    # 3c. Pure ring (ulysses_world_size == 1): the ring runner is the TPU kernel
    # path, so no "cannot fuse Ulysses" warning, whatever the strategy name.
    pure_runner = RingParallelAttention(
        SimpleNamespace(ring_world_size=2, ulysses_world_size=1),
        attn_backend_pref="TPU_FLASH_ATTN",
    )
    with patch.object(ring_patches.logger, "warning_once") as mock_warn:
        for pure_strategy in (strategy, SimpleNamespace(name="ring")):
            pure_layer = _make_ring_attention_layer(
                ring_runner=pure_runner,
                strategy=pure_strategy,
                softmax_scale=0.125,
            )
            monkeypatch.setattr(
                pure_layer,
                "_get_active_parallel_strategy",
                lambda pure_layer=pure_layer: pure_layer.parallel_strategy,
            )
            monkeypatch.setattr(pure_layer, "is_paged_kv_active", lambda: False)
            assert pure_layer._forward_impl(q, k, v).shape == q.shape
    assert calls == [(1, 2, 1, False, 0.125)] * 2
    warned = [str(c.args[0]) for c in mock_warn.call_args_list]
    assert not any("cannot fuse Ulysses" in w for w in warned)
    calls.clear()

    # 4. Non-divisible GQA heads raise ValueError in tpu_ring_flash_attention.
    with pytest.raises(ValueError, match="num_heads"):
        tpu_ring_flash_attention(
            q, torch.randn(1, 16, 3, 16, dtype=torch.bfloat16), v, 0.25, ring_size=2
        )

    # 5. Re-applying _patch_ring_attention is idempotent.
    run_fn = RingParallelAttention.run_attention
    fwd_fn = Attention._forward_impl
    _patch_ring_attention()
    assert RingParallelAttention.run_attention is run_fn
    assert Attention._forward_impl is fwd_fn


def _patch_fake_dist_groups(
    monkeypatch,
    *,
    rank: int,
    world_size: int,
    ring_ranks: list[int],
    uly_ranks: list[int],
    cfg_ranks: list[int] | None,
) -> list[str]:
    from vllm_omni.diffusion.distributed import parallel_state

    queries: list[str] = []
    sp_group = SimpleNamespace(ring_group="ring_pg", ulysses_group="uly_pg")
    cfg_group = SimpleNamespace(ranks=cfg_ranks) if cfg_ranks is not None else None

    def _get_pg_ranks(pg):
        queries.append(pg)
        if pg == "ring_pg":
            return list(ring_ranks)
        if pg == "uly_pg":
            return list(uly_ranks)
        raise AssertionError(f"unexpected process group {pg!r}")

    monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr("torch.distributed.get_rank", lambda: rank)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda: world_size)
    monkeypatch.setattr("torch.distributed.get_process_group_ranks", _get_pg_ranks)
    monkeypatch.setattr(parallel_state, "_SP", sp_group)
    monkeypatch.setattr(parallel_state, "_CFG", cfg_group)
    return queries


def test_validate_ring_mesh_groups_matching_and_cached(monkeypatch):
    from vllm_omni.diffusion.distributed import parallel_state

    from vllm_omni_torchtpu.attention import (
        _validate_ring_mesh_ranks_cached,
        validate_ring_mesh_groups,
    )

    _validate_ring_mesh_ranks_cached.cache_clear()
    try:
        # Uninitialized distributed / SP state returns early without caching.
        monkeypatch.setattr("torch.distributed.is_initialized", lambda: False)
        validate_ring_mesh_groups(2, 2, 2)
        assert _validate_ring_mesh_ranks_cached.cache_info().currsize == 0

        monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
        monkeypatch.setattr(parallel_state, "_SP", None)
        validate_ring_mesh_groups(2, 2, 2)
        assert _validate_ring_mesh_ranks_cached.cache_info().currsize == 0

        # Valid c2r2u2 layout passes on every rank.
        for r in range(8):
            _validate_ring_mesh_ranks_cached.cache_clear()
            cfg_base = 0 if r < 4 else 4
            ring_ranks = [cfg_base + (r % 2), cfg_base + (r % 2) + 2]
            uly_base = (r // 2) * 2
            uly_ranks = [uly_base, uly_base + 1]
            cfg_ranks = [r % 4, (r % 4) + 4]
            queries = _patch_fake_dist_groups(
                monkeypatch,
                rank=r,
                world_size=8,
                ring_ranks=ring_ranks,
                uly_ranks=uly_ranks,
                cfg_ranks=cfg_ranks,
            )
            validate_ring_mesh_groups(2, 2, 2)
            assert queries == ["ring_pg", "uly_pg"]

        # Repeat call with the same shape hits the cache.
        validate_ring_mesh_groups(2, 2, 2)
        assert queries == ["ring_pg", "uly_pg"]

        # Valid c2r4u1 layout passes on every rank.
        for r in range(8):
            _validate_ring_mesh_ranks_cached.cache_clear()
            cfg_base = 0 if r < 4 else 4
            _patch_fake_dist_groups(
                monkeypatch,
                rank=r,
                world_size=8,
                ring_ranks=list(range(cfg_base, cfg_base + 4)),
                uly_ranks=[r],
                cfg_ranks=[r % 4, (r % 4) + 4],
            )
            validate_ring_mesh_groups(2, 4, 1)
    finally:
        _validate_ring_mesh_ranks_cached.cache_clear()


def test_validate_ring_mesh_groups_mismatches_raise(monkeypatch):
    from vllm_omni_torchtpu.attention import (
        RingCfgLaneMismatchError,
        _ring_ulysses_attention_op,
        _validate_ring_mesh_ranks_cached,
        tpu_ring_flash_attention,
        validate_ring_mesh_groups,
    )

    _validate_ring_mesh_ranks_cached.cache_clear()
    _ring_ulysses_attention_op.cache_clear()
    try:
        # 1. Mismatched ring group (e.g. stride-1 instead of stride-2) raises.
        _patch_fake_dist_groups(
            monkeypatch,
            rank=0,
            world_size=8,
            ring_ranks=[0, 1],
            uly_ranks=[0, 1],
            cfg_ranks=[0, 4],
        )
        with pytest.raises(RingCfgLaneMismatchError, match="rank-aligned mesh"):
            validate_ring_mesh_groups(2, 2, 2)

        # 2. Mismatched Ulysses group raises.
        _patch_fake_dist_groups(
            monkeypatch,
            rank=0,
            world_size=8,
            ring_ranks=[0, 2],
            uly_ranks=[0, 2],
            cfg_ranks=[0, 4],
        )
        with pytest.raises(RingCfgLaneMismatchError, match="rank-aligned mesh"):
            validate_ring_mesh_groups(2, 2, 2)

        # 3. Ring spanning two CFG lanes raises (even when fiber matches mesh).
        _patch_fake_dist_groups(
            monkeypatch,
            rank=0,
            world_size=8,
            ring_ranks=[0, 2],
            uly_ranks=[0, 1],
            cfg_ranks=[0, 2],
        )
        with pytest.raises(RingCfgLaneMismatchError, match="CFG lane"):
            validate_ring_mesh_groups(2, 2, 2)

        # 4. Upstream ring group crossing CFG lanes directly raises.
        _patch_fake_dist_groups(
            monkeypatch,
            rank=0,
            world_size=8,
            ring_ranks=[0, 4],
            uly_ranks=[0, 1],
            cfg_ranks=[0, 4],
        )
        with pytest.raises(RingCfgLaneMismatchError, match="CFG lane"):
            validate_ring_mesh_groups(2, 2, 2)

        # 5. World size mismatch raises.
        _patch_fake_dist_groups(
            monkeypatch,
            rank=0,
            world_size=4,
            ring_ranks=[0, 2],
            uly_ranks=[0, 1],
            cfg_ranks=[0, 4],
        )
        with pytest.raises(RingCfgLaneMismatchError, match="World size"):
            validate_ring_mesh_groups(2, 2, 2)

        # 6. tpu_ring_flash_attention enforces the check before op construction.
        _patch_fake_dist_groups(
            monkeypatch,
            rank=0,
            world_size=8,
            ring_ranks=[0, 4],
            uly_ranks=[0, 1],
            cfg_ranks=[0, 4],
        )
        q = torch.randn(1, 16, 4, 16, dtype=torch.bfloat16)
        with pytest.raises(RingCfgLaneMismatchError, match="CFG lane"):
            tpu_ring_flash_attention(
                q, q, q, 0.25, ring_size=2, uly_size=2, outer_size=2, fuse_ulysses=True
            )
    finally:
        _validate_ring_mesh_ranks_cached.cache_clear()
        _ring_ulysses_attention_op.cache_clear()


@pytest.fixture
def _restore_diffusion_ring_degree_state():
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    orig_ring_degree = OmniTpuPlatform._diffusion_ring_degree
    orig_init_device = DiffusionWorker.init_device
    try:
        yield DiffusionWorker, orig_init_device
    finally:
        OmniTpuPlatform._diffusion_ring_degree = orig_ring_degree
        DiffusionWorker.init_device = orig_init_device


def _call_set_device_multi_rank(monkeypatch, world_size: int = 4) -> None:
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    monkeypatch.setenv("MASTER_PORT", "29500")
    monkeypatch.delenv("TPU_VISIBLE_CHIPS", raising=False)
    monkeypatch.setattr(OmniTpuPlatform, "_worker_world_size", 1)
    monkeypatch.setattr(
        OmniTpuPlatform,
        "_prepare_singlehost_tpu_env",
        staticmethod(lambda ws: None),
    )
    monkeypatch.setattr(torch, "accelerator", MagicMock(), raising=False)
    with patch("torch.empty"), patch("torch.device"):
        OmniTpuPlatform.set_device(None)


def test_set_device_offload_dense_all_to_all_ring_degree_one(
    monkeypatch, _restore_diffusion_ring_degree_state
):
    flag = "--xla_tpu_enable_sparse_core_collective_offload_dense_all_to_all"
    OmniTpuPlatform._diffusion_ring_degree = 1

    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--xla_foo=1")
    _call_set_device_multi_rank(monkeypatch)
    assert os.environ["LIBTPU_INIT_ARGS"] == f"--xla_foo=1 {flag}=true"

    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)
    _call_set_device_multi_rank(monkeypatch)
    assert os.environ["LIBTPU_INIT_ARGS"] == f"{flag}=true"


def test_set_device_skips_offload_dense_all_to_all_for_ring_degree_two(
    monkeypatch, _restore_diffusion_ring_degree_state
):
    flag = "--xla_tpu_enable_sparse_core_collective_offload_dense_all_to_all"
    OmniTpuPlatform._diffusion_ring_degree = 2

    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--xla_foo=1")
    with patch("vllm_omni_torchtpu.platform.logger.info") as mock_info:
        _call_set_device_multi_rank(monkeypatch)
    assert os.environ["LIBTPU_INIT_ARGS"] == "--xla_foo=1"
    assert flag not in os.environ["LIBTPU_INIT_ARGS"]
    assert any(
        "ring_degree=%d" in str(call.args[0]) and call.args[1] == 2
        for call in mock_info.call_args_list
        if len(call.args) >= 2
    )

    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)
    _call_set_device_multi_rank(monkeypatch)
    assert "LIBTPU_INIT_ARGS" not in os.environ


@pytest.mark.parametrize("explicit_val", ["true", "false"])
def test_set_device_preserves_explicit_offload_flag_for_ring_degree_two(
    monkeypatch, _restore_diffusion_ring_degree_state, explicit_val
):
    flag = "--xla_tpu_enable_sparse_core_collective_offload_dense_all_to_all"
    OmniTpuPlatform._diffusion_ring_degree = 2

    expected = f"--xla_foo=1 {flag}={explicit_val}"
    monkeypatch.setenv("LIBTPU_INIT_ARGS", expected)
    _call_set_device_multi_rank(monkeypatch)
    assert os.environ["LIBTPU_INIT_ARGS"] == expected


def test_get_diffusion_worker_cls_wraps_init_device_idempotently(
    monkeypatch, _restore_diffusion_ring_degree_state
):
    from vllm_omni.platforms.interface import OmniPlatform

    flag = "--xla_tpu_enable_sparse_core_collective_offload_dense_all_to_all"
    diffusion_worker_cls, _ = _restore_diffusion_ring_degree_state
    observed_in_orig: list[int] = []

    def _fake_orig_init_device(self):
        observed_in_orig.append(OmniTpuPlatform._diffusion_ring_degree)
        _call_set_device_multi_rank(monkeypatch)

    diffusion_worker_cls.init_device = _fake_orig_init_device

    parent_ret = OmniPlatform.get_diffusion_worker_cls()
    ret1 = OmniTpuPlatform.get_diffusion_worker_cls()
    wrapped_first = diffusion_worker_cls.init_device
    ret2 = OmniTpuPlatform.get_diffusion_worker_cls()
    wrapped_second = diffusion_worker_cls.init_device

    assert ret1 == parent_ret
    assert ret2 == parent_ret
    assert wrapped_first is not _fake_orig_init_device
    assert wrapped_second is wrapped_first

    # Records ring_degree=2 before calling original init_device once.
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--xla_foo=1")
    fake_worker_ring2 = SimpleNamespace(
        od_config=SimpleNamespace(parallel_config=SimpleNamespace(ring_degree=2))
    )
    diffusion_worker_cls.init_device(fake_worker_ring2)
    assert OmniTpuPlatform._diffusion_ring_degree == 2
    assert observed_in_orig == [2]
    assert os.environ["LIBTPU_INIT_ARGS"] == "--xla_foo=1"

    # Defensive fallbacks: None, 0, "0", missing configs -> 1.
    for fake_worker in (
        SimpleNamespace(
            od_config=SimpleNamespace(parallel_config=SimpleNamespace(ring_degree=None))
        ),
        SimpleNamespace(
            od_config=SimpleNamespace(parallel_config=SimpleNamespace(ring_degree=0))
        ),
        SimpleNamespace(
            od_config=SimpleNamespace(parallel_config=SimpleNamespace(ring_degree="0"))
        ),
        SimpleNamespace(od_config=SimpleNamespace(parallel_config=None)),
        SimpleNamespace(od_config=None),
        SimpleNamespace(),
    ):
        OmniTpuPlatform._diffusion_ring_degree = 4
        monkeypatch.setenv("LIBTPU_INIT_ARGS", "--xla_foo=1")
        diffusion_worker_cls.init_device(fake_worker)
        assert OmniTpuPlatform._diffusion_ring_degree == 1
        assert os.environ["LIBTPU_INIT_ARGS"] == f"--xla_foo=1 {flag}=true"

    assert len(observed_in_orig) == 7


def test_can_fuse_tpu_ring_ulysses_requires_strict_ulysses_mode(monkeypatch):
    from vllm_omni.diffusion.forward_context import set_forward_context

    from vllm_omni_torchtpu.attention import can_fuse_tpu_ring_ulysses
    from vllm_omni_torchtpu.patches.ring_attention import _patch_ring_attention

    monkeypatch.setattr(
        Attention, "_forward_impl", lambda self, q, k, v, attn_metadata=None: "fallback"
    )
    _patch_ring_attention()

    sp_group = SimpleNamespace(ring_world_size=2, ulysses_world_size=2)
    runner = RingParallelAttention(sp_group, attn_backend_pref="TPU_FLASH_ATTN")
    strategy = SimpleNamespace(name="ulysses", _scatter_idx=2, _gather_idx=1)
    layer = _make_ring_attention_layer(ring_runner=runner, strategy=strategy)
    monkeypatch.setattr(
        layer, "_get_active_parallel_strategy", lambda: layer.parallel_strategy
    )
    monkeypatch.setattr(layer, "is_paged_kv_active", lambda: False)

    q = torch.randn(1, 16, 4, 16, dtype=torch.bfloat16)
    assert can_fuse_tpu_ring_ulysses(layer, strategy, q, q, q, None) is True

    strict_cfg = SimpleNamespace(parallel_config=SimpleNamespace(ulysses_mode="strict"))
    with set_forward_context(vllm_config=None, omni_diffusion_config=strict_cfg):
        assert can_fuse_tpu_ring_ulysses(layer, strategy, q, q, q, None) is True

    uaa_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(ulysses_mode="advanced_uaa")
    )
    with set_forward_context(vllm_config=None, omni_diffusion_config=uaa_cfg):
        assert can_fuse_tpu_ring_ulysses(layer, strategy, q, q, q, None) is False
        assert layer._forward_impl(q, q, q) == "fallback"


def test_non_ring_attention_layer_skips_ring_dispatch_work(monkeypatch):
    """Layers without a ring runner reach upstream before any ring helper runs."""
    import vllm_omni_torchtpu.attention as omni_attention
    from vllm_omni_torchtpu.patches.ring_attention import _patch_ring_attention

    def _fail(*args, **kwargs):
        raise AssertionError("non-ring layer ran ring dispatch work")

    monkeypatch.setattr(omni_attention, "can_fuse_tpu_ring_ulysses", _fail)
    monkeypatch.setattr(omni_attention, "tpu_ring_flash_attention", _fail)
    monkeypatch.setattr(
        Attention, "_forward_impl", lambda self, q, k, v, attn_metadata=None: "fallback"
    )
    _patch_ring_attention()

    sp_group = SimpleNamespace(ring_world_size=2, ulysses_world_size=2)
    runner = RingParallelAttention(sp_group, attn_backend_pref="TPU_FLASH_ATTN")
    no_runner = _make_ring_attention_layer(ring_runner=None)
    flag_without_runner = _make_ring_attention_layer(ring_runner=None)
    flag_without_runner.use_ring = True
    runner_without_flag = _make_ring_attention_layer(ring_runner=runner)
    runner_without_flag.use_ring = False

    q = torch.randn(1, 16, 4, 16, dtype=torch.bfloat16)
    for layer in (no_runner, flag_without_runner, runner_without_flag):
        monkeypatch.setattr(layer, "_get_active_parallel_strategy", _fail)
        monkeypatch.setattr(layer, "_with_kv_cache_dtype", _fail)
        assert layer._forward_impl(q, q, q) == "fallback"


class _StreamRecordingTensor:
    """Stand-in device tensor; record_stream raises on TPU like torch_tpu."""

    def __init__(self, device_type: str) -> None:
        self.device = SimpleNamespace(type=device_type)
        self.recorded_streams: list = []

    def record_stream(self, stream) -> None:
        if self.device.type == "tpu":
            raise RuntimeError(
                "operator 'aten::record_stream' is not implemented for TPU."
            )
        self.recorded_streams.append(stream)


def test_diffusion_output_wait_device_ready_skips_tpu_record_stream(monkeypatch):
    # vLLM-Omni 0.34.0's UNI executor path calls record_stream on every device
    # tensor of the output (DiffusionOutput._wait_device_ready); torch_tpu
    # raises there. The patch drops TPU tensors and keeps other devices.
    monkeypatch.setattr(
        DiffusionOutput, "_wait_device_ready", _UPSTREAM_WAIT_DEVICE_READY
    )
    monkeypatch.setattr(
        torch.accelerator, "current_stream", lambda device=None: "consumer-stream"
    )
    tpu = _StreamRecordingTensor("tpu")
    other = _StreamRecordingTensor("cuda")
    output = DiffusionOutput(output=None)

    output._ready_tensors = (tpu, other)
    with pytest.raises(RuntimeError, match="record_stream"):
        output._wait_device_ready()

    _patch_diffusion_output_wait_device_ready()
    patched = DiffusionOutput._wait_device_ready
    assert getattr(patched, _WAIT_DEVICE_READY_PATCHED, False)
    _patch_diffusion_output_wait_device_ready()
    assert DiffusionOutput._wait_device_ready is patched

    event = MagicMock()
    output._ready_event = event
    output._ready_tensors = (tpu, other)
    output._wait_device_ready()
    event.wait.assert_called_once_with()
    assert other.recorded_streams == ["consumer-stream"]
    assert output._ready_tensors == ()
    assert output._ready_event is None


def test_general_plugin_patches_wait_device_ready(monkeypatch):
    def _unpatched_warmup(self):
        return None

    # Keep the warmup-sync and master-port patches that the general plugin also
    # installs scoped to this test.
    monkeypatch.setattr(DiffusionEngine, "run_startup_warmup", _unpatched_warmup)
    monkeypatch.setattr(
        DiffusionOutput, "_wait_device_ready", _UPSTREAM_WAIT_DEVICE_READY
    )
    monkeypatch.setattr(OmniDiffusionConfig, "settle_port", _UPSTREAM_SETTLE_PORT)
    patches.apply_omni_general_plugin_patches()
    assert getattr(
        DiffusionOutput._wait_device_ready, _WAIT_DEVICE_READY_PATCHED, False
    )
    assert getattr(OmniDiffusionConfig.settle_port, _MASTER_PORT_RANGE_PATCHED, False)


def test_tpu_reports_no_pinned_memory():
    # OmniVoice's chunked decode creates its side copy stream, and calls the
    # Tensor.record_stream that torch_tpu lacks, only when
    # is_pin_memory_available(). TPU must keep reporting False so that
    # _copy_audio_to_cpu stays on its synchronous path without a TPU patch.
    assert TpuPlatform.is_pin_memory_available() is False


def _make_od_config(
    num_gpus: int | None = None,
    parallel_config: DiffusionParallelConfig | dict | None = None,
) -> OmniDiffusionConfig:
    od_config = object.__new__(OmniDiffusionConfig)
    od_config.num_gpus = num_gpus
    od_config.parallel_config = parallel_config
    return od_config


def test_master_port_range_skips_taken_slicebuilder_port(monkeypatch):
    monkeypatch.setattr(OmniDiffusionConfig, "settle_port", _UPSTREAM_SETTLE_PORT)
    _patch_diffusion_master_port_range()
    patched = OmniDiffusionConfig.settle_port
    assert getattr(patched, _MASTER_PORT_RANGE_PATCHED, False)
    _patch_diffusion_master_port_range()
    assert OmniDiffusionConfig.settle_port is patched

    # Hold a real TCP listener on a port so real is_port_available rejects it
    # when it lands inside [base + 1, base + world_size].
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        taken_port = holder.getsockname()[1]
        base = taken_port - 2
        od_config = _make_od_config(num_gpus=4)
        settled = od_config.settle_port(base, port_inc=37)
        assert settled != base, (
            f"settle_port kept {base} despite busy slicebuilder port {taken_port}"
        )
        assert taken_port not in range(settled, settled + 5), (
            f"settled range {settled}..{settled + 4} overlaps taken port {taken_port}"
        )


@pytest.mark.parametrize(
    ("num_gpus", "parallel_config"),
    [
        (4, None),
        (None, DiffusionParallelConfig(tensor_parallel_size=4)),
        (None, {"ulysses_degree": 2, "cfg_parallel_size": 2}),
    ],
    ids=["num_gpus", "parallel_config_obj", "parallel_config_dict"],
)
def test_master_port_range_resolves_world_size_before_post_init(
    monkeypatch, num_gpus, parallel_config
):
    monkeypatch.setattr(OmniDiffusionConfig, "settle_port", _UPSTREAM_SETTLE_PORT)
    _patch_diffusion_master_port_range()
    # Port 29500 is free, but slicebuilder port 29504 (base + 4) is busy.
    monkeypatch.setattr(diffusion_data, "is_port_available", lambda p: p != 29504)
    od_config = _make_od_config(num_gpus=num_gpus, parallel_config=parallel_config)
    settled = od_config.settle_port(29500, port_inc=37)
    assert settled == 29537, f"expected advance by port_inc=37 to 29537, got {settled}"


def test_master_port_range_single_device_delegates_unchanged(monkeypatch):
    monkeypatch.setattr(OmniDiffusionConfig, "settle_port", _UPSTREAM_SETTLE_PORT)
    _patch_diffusion_master_port_range()
    probed: list[int] = []

    def _probe(port: int) -> bool:
        probed.append(port)
        return port == 29500

    monkeypatch.setattr(diffusion_data, "is_port_available", _probe)
    od_config = _make_od_config(num_gpus=1)
    assert od_config.settle_port(29500, port_inc=37) == 29500
    assert probed == [29500], f"single-device settle_port probed extra ports: {probed}"


def test_master_port_range_wraps_past_port_65535(monkeypatch):
    monkeypatch.setattr(OmniDiffusionConfig, "settle_port", _UPSTREAM_SETTLE_PORT)
    _patch_diffusion_master_port_range()
    probed: list[int] = []

    def _probe(port: int) -> bool:
        probed.append(port)
        return True

    monkeypatch.setattr(diffusion_data, "is_port_available", _probe)
    od_config = _make_od_config(num_gpus=8)
    settled = od_config.settle_port(65532, port_inc=37)
    assert 5000 <= settled <= 6000, (
        f"expected wrapped port in 5000..6000, got {settled}"
    )
    assert all(p <= 65535 for p in probed), f"probed out-of-range port: {probed}"


def test_master_port_range_raises_when_exhausted(monkeypatch):
    monkeypatch.setattr(OmniDiffusionConfig, "settle_port", _UPSTREAM_SETTLE_PORT)
    _patch_diffusion_master_port_range()
    monkeypatch.setattr(diffusion_data, "is_port_available", lambda _p: False)
    od_config = _make_od_config(num_gpus=8)
    with pytest.raises(RuntimeError, match="9 consecutive available ports"):
        od_config.settle_port(29500, port_inc=37, max_attempts=3)
