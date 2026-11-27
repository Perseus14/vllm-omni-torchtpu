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
from types import SimpleNamespace

import pytest
import torch
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline
from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
    WanCrossAttention,
    WanTimeTextImageEmbedding,
    WanTransformer3DModel,
)

from vllm_omni_torchtpu import wan_cross_kv_cache

_UPSTREAM_MODEL_FORWARD = WanTransformer3DModel.forward
_UPSTREAM_LOAD_WEIGHTS = WanTransformer3DModel.load_weights
_UPSTREAM_EMBED_FORWARD = WanTimeTextImageEmbedding.forward
_UPSTREAM_CROSS_FORWARD = WanCrossAttention.forward
_UPSTREAM_PREDICT_NOISE = Wan22Pipeline.predict_noise
_UPSTREAM_DIFFUSE = Wan22Pipeline.diffuse


def _reset_patches(monkeypatch):
    monkeypatch.setattr(WanTransformer3DModel, "forward", _UPSTREAM_MODEL_FORWARD)
    monkeypatch.setattr(WanTransformer3DModel, "load_weights", _UPSTREAM_LOAD_WEIGHTS)
    monkeypatch.setattr(WanTimeTextImageEmbedding, "forward", _UPSTREAM_EMBED_FORWARD)
    monkeypatch.setattr(WanCrossAttention, "forward", _UPSTREAM_CROSS_FORWARD)
    monkeypatch.setattr(Wan22Pipeline, "predict_noise", _UPSTREAM_PREDICT_NOISE)
    monkeypatch.setattr(Wan22Pipeline, "diffuse", _UPSTREAM_DIFFUSE)


def _setup_tiny_transformer_env(monkeypatch):
    from vllm_omni.diffusion.attention import selector as attn_selector
    from vllm_omni.diffusion.attention.backends import abstract as attn_abstract
    from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend
    from vllm_omni.diffusion.models.wan2_2 import wan2_2_transformer as wan_mod

    ctx = SimpleNamespace(
        omni_diffusion_config=SimpleNamespace(parallel_config=None),
        sp_original_seq_len=None,
        sp_padding_size=0,
    )
    monkeypatch.setattr(
        attn_selector, "_cached_get_backend_cls", lambda *a, **kw: SDPABackend
    )
    monkeypatch.setattr(
        attn_abstract,
        "current_omni_platform",
        SimpleNamespace(
            is_rocm=lambda: False,
            is_cuda=lambda: True,
            is_npu=lambda: False,
            is_xpu=lambda: False,
            is_musa=lambda: False,
        ),
    )
    monkeypatch.setattr(wan_mod, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(wan_mod, "is_pipeline_first_stage", lambda: True)
    monkeypatch.setattr(wan_mod, "is_pipeline_last_stage", lambda: True)
    monkeypatch.setattr(wan_mod, "get_pipeline_parallel_world_size", lambda: 1)
    for target in (
        "vllm.model_executor.layers.linear.get_tensor_model_parallel_world_size",
        (
            "vllm_omni.diffusion.models.wan2_2.wan2_2_transformer."
            "get_tensor_model_parallel_world_size"
        ),
        "vllm.distributed.parallel_state.get_tensor_model_parallel_world_size",
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size",
    ):
        monkeypatch.setattr(target, lambda: 1)
    for target in (
        "vllm.model_executor.layers.linear.get_tensor_model_parallel_rank",
        "vllm.distributed.parallel_state.get_tensor_model_parallel_rank",
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank",
    ):
        monkeypatch.setattr(target, lambda: 0)


def _build_tiny_wan(seed: int = 0) -> WanTransformer3DModel:
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    torch.manual_seed(seed)
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        model = WanTransformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=2,
            attention_head_dim=8,
            in_channels=4,
            out_channels=4,
            text_dim=12,
            freq_dim=8,
            ffn_dim=24,
            num_layers=2,
            cross_attn_norm=True,
            eps=1e-6,
            added_kv_proj_dim=None,
            layer_pp_world=1,
        ).to(torch.bfloat16)
    model.eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and "weight" in name:
                torch.nn.init.ones_(p)
            elif "bias" in name:
                torch.nn.init.zeros_(p)
            else:
                torch.nn.init.normal_(p, std=0.02)
    return model


def test_cross_kv_cache_default_off(monkeypatch):
    monkeypatch.delenv(wan_cross_kv_cache.WAN_CACHE_CROSS_ATTN_KV_ENV, raising=False)
    _reset_patches(monkeypatch)
    wan_cross_kv_cache.patch_wan_cross_attn_kv_cache()
    assert WanTransformer3DModel.forward is _UPSTREAM_MODEL_FORWARD
    assert WanCrossAttention.forward is _UPSTREAM_CROSS_FORWARD
    assert WanTimeTextImageEmbedding.forward is _UPSTREAM_EMBED_FORWARD
    assert Wan22Pipeline.diffuse is _UPSTREAM_DIFFUSE


def test_cross_kv_cache_bit_exact_and_reuse(monkeypatch):
    _setup_tiny_transformer_env(monkeypatch)
    _reset_patches(monkeypatch)
    model = _build_tiny_wan(seed=42)

    x0 = torch.randn(1, 4, 2, 4, 4, dtype=torch.bfloat16)
    x1 = torch.randn(1, 4, 2, 4, 4, dtype=torch.bfloat16)
    t0 = torch.tensor([900], dtype=torch.long)
    t1 = torch.tensor([850], dtype=torch.long)
    pos = torch.randn(1, 5, 12, dtype=torch.bfloat16)
    neg = torch.randn(1, 5, 12, dtype=torch.bfloat16)

    with torch.no_grad():
        ref_pos0 = model(x0, t0, pos, return_dict=False)[0]
        ref_pos1 = model(x1, t1, pos, return_dict=False)[0]
        ref_neg0 = model(x0, t0, neg, return_dict=False)[0]

    monkeypatch.setenv(wan_cross_kv_cache.WAN_CACHE_CROSS_ATTN_KV_ENV, "1")
    wan_cross_kv_cache.patch_wan_cross_attn_kv_cache()

    counts = {"text_embed": 0, "to_k": 0, "to_v": 0, "norm_k": 0}
    orig_text_embed = model.condition_embedder.text_embedder.forward
    orig_to_k = model.blocks[0].attn2.to_k.forward
    orig_to_v = model.blocks[0].attn2.to_v.forward
    orig_norm_k = model.blocks[0].attn2.norm_k.forward

    def _count(key, fn):
        def _wrapped(*args, **kwargs):
            counts[key] += 1
            return fn(*args, **kwargs)

        return _wrapped

    monkeypatch.setattr(
        model.condition_embedder.text_embedder,
        "forward",
        _count("text_embed", orig_text_embed),
    )
    monkeypatch.setattr(
        model.blocks[0].attn2.to_k, "forward", _count("to_k", orig_to_k)
    )
    monkeypatch.setattr(
        model.blocks[0].attn2.to_v, "forward", _count("to_v", orig_to_v)
    )
    monkeypatch.setattr(
        model.blocks[0].attn2.norm_k, "forward", _count("norm_k", orig_norm_k)
    )

    with torch.no_grad():
        got_pos0 = model(x0, t0, pos, return_dict=False)[0]
        got_pos1 = model(x1, t1, pos, return_dict=False)[0]
        # Alternating sequential CFG prompt should hit both cached entries.
        got_neg0 = model(x0, t0, neg, return_dict=False)[0]
        got_pos1_again = model(x1, t1, pos, return_dict=False)[0]

    assert torch.equal(got_pos0, ref_pos0)
    assert torch.equal(got_pos1, ref_pos1)
    assert torch.equal(got_neg0, ref_neg0)
    assert torch.equal(got_pos1_again, ref_pos1)
    assert counts == {"text_embed": 2, "to_k": 2, "to_v": 2, "norm_k": 2}

    # In-place mutation increments _version and triggers a fresh exact recompute.
    pos.add_(0.25)
    got_mut = model(x0, t0, pos, return_dict=False)[0]
    assert counts["to_k"] == 3
    wan_cross_kv_cache.clear_wan_cross_kv_cache(model)
    assert getattr(model, wan_cross_kv_cache._CACHE_ATTR) == {}
    _reset_patches(monkeypatch)
    with torch.no_grad():
        ref_mut = model(x0, t0, pos, return_dict=False)[0]
    assert torch.equal(got_mut, ref_mut)


def test_cross_kv_cache_pipeline_switch_and_cleanup(monkeypatch):
    _setup_tiny_transformer_env(monkeypatch)
    _reset_patches(monkeypatch)
    monkeypatch.setenv(wan_cross_kv_cache.WAN_CACHE_CROSS_ATTN_KV_ENV, "1")

    t1 = _build_tiny_wan(seed=1)
    t2 = _build_tiny_wan(seed=2)
    x = torch.randn(1, 4, 2, 4, 4, dtype=torch.bfloat16)
    ts = torch.tensor([900], dtype=torch.long)
    enc = torch.randn(1, 5, 12, dtype=torch.bfloat16)

    class _DummyPipe(Wan22Pipeline):
        def __init__(self, a, b):
            torch.nn.Module.__init__(self)
            self.transformer = a
            self.transformer_2 = b

    def _fake_diffuse(self, should_raise=False):
        self.predict_noise(
            current_model=self.transformer,
            hidden_states=x,
            timestep=ts,
            encoder_hidden_states=enc,
            return_dict=False,
        )
        assert len(getattr(self.transformer, wan_cross_kv_cache._CACHE_ATTR)) == 1
        self.predict_noise(
            current_model=self.transformer_2,
            hidden_states=x,
            timestep=ts,
            encoder_hidden_states=enc,
            return_dict=False,
        )
        # Switching to low-noise transformer_2 clears high-noise transformer's cache.
        assert len(getattr(self.transformer, wan_cross_kv_cache._CACHE_ATTR)) == 0
        assert len(getattr(self.transformer_2, wan_cross_kv_cache._CACHE_ATTR)) == 1
        if should_raise:
            raise RuntimeError("boom")
        return "ok"

    monkeypatch.setattr(Wan22Pipeline, "diffuse", _fake_diffuse)
    wan_cross_kv_cache.patch_wan_cross_attn_kv_cache()

    pipe = _DummyPipe(t1, t2)
    with torch.no_grad():
        assert pipe.diffuse(should_raise=False) == "ok"
    assert len(getattr(t1, wan_cross_kv_cache._CACHE_ATTR)) == 0
    assert len(getattr(t2, wan_cross_kv_cache._CACHE_ATTR)) == 0

    with pytest.raises(RuntimeError, match="boom"), torch.no_grad():
        pipe.diffuse(should_raise=True)
    assert len(getattr(t1, wan_cross_kv_cache._CACHE_ATTR)) == 0
    assert len(getattr(t2, wan_cross_kv_cache._CACHE_ATTR)) == 0


def test_cross_kv_cache_under_inference_mode(monkeypatch):
    _setup_tiny_transformer_env(monkeypatch)
    _reset_patches(monkeypatch)
    model = _build_tiny_wan(seed=7)

    with torch.inference_mode():
        x0 = torch.randn(1, 4, 2, 4, 4, dtype=torch.bfloat16)
        x1 = torch.randn(1, 4, 2, 4, 4, dtype=torch.bfloat16)
        t0 = torch.tensor([900], dtype=torch.long)
        t1 = torch.tensor([850], dtype=torch.long)
        pos = torch.randn(1, 5, 12, dtype=torch.bfloat16)
        assert pos.is_inference()
        ref0 = model(x0, t0, pos, return_dict=False)[0]
        ref1 = model(x1, t1, pos, return_dict=False)[0]

    monkeypatch.setenv(wan_cross_kv_cache.WAN_CACHE_CROSS_ATTN_KV_ENV, "1")
    wan_cross_kv_cache.patch_wan_cross_attn_kv_cache()

    calls = {"to_k": 0}
    orig_to_k = model.blocks[0].attn2.to_k.forward

    def _wrapped_to_k(*args, **kwargs):
        calls["to_k"] += 1
        return orig_to_k(*args, **kwargs)

    monkeypatch.setattr(model.blocks[0].attn2.to_k, "forward", _wrapped_to_k)

    with torch.inference_mode():
        got0 = model(x0, t0, pos, return_dict=False)[0]
        got1 = model(x1, t1, pos, return_dict=False)[0]

    assert torch.equal(got0, ref0)
    assert torch.equal(got1, ref1)
    assert calls["to_k"] == 1
    wan_cross_kv_cache.clear_wan_cross_kv_cache(model)
