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
"""CPU unit tests for slim bit-exact non-DiT optimizations and persistent RoPE."""

from __future__ import annotations

import importlib.util
import sys
from concurrent.futures import Future
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from transformers import masking_utils

from vllm_omni_torchtpu import rope
from vllm_omni_torchtpu.patches import wan_hlo_glue, wan_nondit_dispatch


def _install_wan_stubs(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Install minimal vllm_omni/diffusers stubs when not present locally."""
    if (
        importlib.util.find_spec("vllm_omni") is not None
        and importlib.util.find_spec("diffusers") is not None
    ):
        from diffusers.models.autoencoders import autoencoder_kl_wan as akw
        from vllm_omni.diffusion.distributed import parallel_state
        from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import (
            Wan22Pipeline,
        )
        from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_i2v import (
            Wan22I2VPipeline,
        )
        from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
            WanTransformer3DModel,
        )

        return SimpleNamespace(
            Wan22Pipeline=Wan22Pipeline,
            Wan22I2VPipeline=Wan22I2VPipeline,
            WanTransformer3DModel=WanTransformer3DModel,
            parallel_state=parallel_state,
            akw=akw,
        )

    def _randn_tensor(
        shape: tuple[int, ...],
        generator: Any = None,
        device: Any = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        if isinstance(generator, list):
            parts = [
                torch.randn((1, *shape[1:]), generator=g, device="cpu", dtype=dtype).to(
                    device=device
                )
                for g in generator
            ]
            return torch.cat(parts, dim=0)
        return torch.randn(shape, generator=generator, device="cpu", dtype=dtype).to(
            device=device
        )

    class _DiffusionRequestBatch:
        @staticmethod
        def collate_prompt_field_map(
            prompts: list[Any], defaults: dict[str, Any]
        ) -> dict[str, Any]:
            out = dict(defaults)
            for key in defaults:
                vals = [p.get(key) if isinstance(p, dict) else None for p in prompts]
                if any(v is not None for v in vals):
                    out[key] = vals
            return out

    def _resolve_wan_guidance_scales(
        sampling_params: Any, default_guidance_scale: float
    ) -> tuple[float, float]:
        gs = (
            sampling_params.guidance_scale
            if getattr(sampling_params, "guidance_scale_provided", False)
            else default_guidance_scale
        )
        g_low = gs[0] if isinstance(gs, (list, tuple)) else gs
        g_high = (
            sampling_params.guidance_scale_2
            if getattr(sampling_params, "guidance_scale_2_provided", False)
            and sampling_params.guidance_scale_2 is not None
            else (gs[1] if isinstance(gs, (list, tuple)) and len(gs) > 1 else g_low)
        )
        return float(g_low), float(g_high)

    def _effective_wan_dimensions(
        common: Any,
        vae_spatial: int,
        vae_temporal: int,
        patch_size: tuple[int, int, int],
    ) -> tuple[int, int, int]:
        del vae_spatial, vae_temporal, patch_size
        return (
            int(getattr(common, "height", 720) or 720),
            int(getattr(common, "width", 1280) or 1280),
            int(getattr(common, "num_frames", 81) or 81),
        )

    class _StubWan22Pipeline:
        @staticmethod
        def _prompt_clean(text: str) -> str:
            return " ".join(text.strip().split())

        def encode_prompt(
            self,
            prompt: str | list[str],
            negative_prompt: str | list[str] | None = None,
            do_classifier_free_guidance: bool = True,
            num_videos_per_prompt: int = 1,
            max_sequence_length: int = 512,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            device = device or self.device
            dtype = dtype or self.text_encoder.dtype
            prompt_l = [prompt] if isinstance(prompt, str) else list(prompt)
            prompt_clean = [self._prompt_clean(p) for p in prompt_l]
            bs = len(prompt_clean)
            enc = self.tokenizer(
                prompt_clean,
                padding="max_length",
                max_length=max_sequence_length,
                truncation=True,
                add_special_tokens=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            ids, mask = enc.input_ids, enc.attention_mask
            seq_lens = mask.gt(0).sum(dim=1).long()
            raw = self.text_encoder(ids.to(device), mask.to(device)).last_hidden_state
            raw = raw.to(dtype=dtype, device=device)
            pe = torch.stack(
                [
                    torch.cat([u[:v], u.new_zeros(max_sequence_length - v, u.size(1))])
                    for u, v in zip(raw, seq_lens)
                ],
                dim=0,
            )
            pe = pe.repeat(1, num_videos_per_prompt, 1).view(
                bs * num_videos_per_prompt, max_sequence_length, -1
            )
            neg_pe = None
            if do_classifier_free_guidance:
                np_val = negative_prompt or ""
                np_l = bs * [np_val] if isinstance(np_val, str) else list(np_val)
                np_clean = [self._prompt_clean(p or "") for p in np_l]
                n_enc = self.tokenizer(
                    np_clean,
                    padding="max_length",
                    max_length=max_sequence_length,
                    truncation=True,
                    add_special_tokens=True,
                    return_attention_mask=True,
                    return_tensors="pt",
                )
                n_ids, n_mask = n_enc.input_ids, n_enc.attention_mask
                n_lens = n_mask.gt(0).sum(dim=1).long()
                n_raw = self.text_encoder(
                    n_ids.to(device), n_mask.to(device)
                ).last_hidden_state
                n_raw = n_raw.to(dtype=dtype, device=device)
                neg_pe = torch.stack(
                    [
                        torch.cat(
                            [u[:v], u.new_zeros(max_sequence_length - v, u.size(1))]
                        )
                        for u, v in zip(n_raw, n_lens)
                    ],
                    dim=0,
                )
                neg_pe = neg_pe.repeat(1, num_videos_per_prompt, 1).view(
                    bs * num_videos_per_prompt, max_sequence_length, -1
                )
            return pe, neg_pe

        def prepare_latents(
            self,
            batch_size: int,
            num_channels_latents: int,
            height: int,
            width: int,
            num_frames: int,
            dtype: torch.dtype | None,
            device: torch.device | None,
            generator: Any,
            latents: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if latents is not None:
                return latents.to(device=device, dtype=dtype)
            num_latent_frames = (num_frames - 1) // self.vae_scale_factor_temporal + 1
            shape = (
                batch_size,
                num_channels_latents,
                num_latent_frames,
                int(height) // self.vae_scale_factor_spatial,
                int(width) // self.vae_scale_factor_spatial,
            )
            return _randn_tensor(shape, generator=generator, device=device, dtype=dtype)

        def diffuse(self, *args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            return None

        def forward(self, req: Any, *args: Any, **kwargs: Any) -> Any:
            del req, args, kwargs
            return None

    class _StubWan22I2VPipeline:
        @staticmethod
        def _prompt_clean(text: str) -> str:
            return " ".join(text.strip().split())

        def encode_prompt(self, prompt: str, **kwargs: Any) -> tuple[str, Any]:
            return f"i2v:{prompt}", kwargs

        def prepare_latents(
            self,
            image: torch.Tensor,
            batch_size: int,
            num_channels_latents: int,
            height: int,
            width: int,
            num_frames: int,
            dtype: torch.dtype | None,
            device: torch.device | None,
            generator: Any,
            latents: torch.Tensor | None = None,
            last_image: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            del image, last_image
            shape = (
                batch_size,
                num_channels_latents,
                num_frames,
                height // 8,
                width // 8,
            )
            lat = (
                _randn_tensor(shape, generator=generator, device=device, dtype=dtype)
                if latents is None
                else latents
            )
            cond = torch.zeros_like(lat)
            mask = torch.ones((batch_size, 1, num_frames, height // 8, width // 8))
            return lat, cond, mask

    class _StubWanTransformer3DModel(torch.nn.Module):
        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return hidden_states

        def load_weights(self, weights: Any) -> set[str]:
            del weights
            return set()

    class _StubAutoencoderKLWan(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16))

        @property
        def dtype(self) -> torch.dtype:
            return next(self.parameters()).dtype

    class _StubWanDecoder3d(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up_blocks = torch.nn.ModuleList(
                [torch.nn.Identity(), torch.nn.Identity()]
            )

        def forward(
            self,
            x: torch.Tensor,
            feat_cache: Any = None,
            feat_idx: Any = None,
            first_chunk: bool = False,
        ) -> torch.Tensor:
            del feat_cache, feat_idx, first_chunk
            for blk in self.up_blocks:
                x = blk(x)
            return x

    def _make_pkg(name: str) -> ModuleType:
        mod = ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        return mod

    ps_mod = ModuleType("vllm_omni.diffusion.distributed.parallel_state")
    ps_mod.is_cfg_group_initialized = lambda: False  # type: ignore[attr-defined]
    ps_mod.get_classifier_free_guidance_world_size = lambda: 1  # type: ignore[attr-defined]
    ps_mod.get_classifier_free_guidance_rank = lambda: 0  # type: ignore[attr-defined]
    ps_mod.get_sequence_parallel_world_size = lambda: 1  # type: ignore[attr-defined]
    ps_mod.get_ring_parallel_world_size = lambda: 1  # type: ignore[attr-defined]
    ps_mod.get_ulysses_parallel_world_size = lambda: 1  # type: ignore[attr-defined]

    fc_mod = ModuleType("vllm_omni.diffusion.forward_context")
    fc_mod.is_forward_context_available = lambda: False  # type: ignore[attr-defined]
    fc_mod.get_forward_context = lambda: SimpleNamespace()  # type: ignore[attr-defined]

    sp_mod = ModuleType("vllm_omni.diffusion.hooks.sequence_parallel")
    sp_mod.SequenceParallelSplitHook = type(  # type: ignore[attr-defined]
        "SequenceParallelSplitHook",
        (),
        {"_shard_with_auto_pad": lambda self, x, dim, shard_group: x},
    )

    p22_mod = ModuleType("vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2")
    p22_mod.Wan22Pipeline = _StubWan22Pipeline  # type: ignore[attr-defined]
    p22_mod.randn_tensor = _randn_tensor  # type: ignore[attr-defined]
    p22_mod.DiffusionRequestBatch = _DiffusionRequestBatch  # type: ignore[attr-defined]
    p22_mod.resolve_wan_guidance_scales = _resolve_wan_guidance_scales  # type: ignore[attr-defined]
    p22_mod.effective_wan_dimensions = _effective_wan_dimensions  # type: ignore[attr-defined]

    p22_i2v_mod = ModuleType("vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_i2v")
    p22_i2v_mod.Wan22I2VPipeline = _StubWan22I2VPipeline  # type: ignore[attr-defined]

    tr_mod = ModuleType("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer")
    tr_mod.WanTransformer3DModel = _StubWanTransformer3DModel  # type: ignore[attr-defined]

    akw_mod = ModuleType("diffusers.models.autoencoders.autoencoder_kl_wan")
    akw_mod.AutoencoderKLWan = _StubAutoencoderKLWan  # type: ignore[attr-defined]
    akw_mod.WanDecoder3d = _StubWanDecoder3d  # type: ignore[attr-defined]

    layers_norm_mod = ModuleType("vllm_omni.diffusion.layers.norm")
    layers_norm_mod.RMSNorm = torch.nn.RMSNorm  # type: ignore[attr-defined]

    stubs = {
        "vllm_omni": _make_pkg("vllm_omni"),
        "vllm_omni.diffusion": _make_pkg("vllm_omni.diffusion"),
        "vllm_omni.diffusion.distributed": _make_pkg("vllm_omni.diffusion.distributed"),
        "vllm_omni.diffusion.distributed.parallel_state": ps_mod,
        "vllm_omni.diffusion.forward_context": fc_mod,
        "vllm_omni.diffusion.hooks": _make_pkg("vllm_omni.diffusion.hooks"),
        "vllm_omni.diffusion.hooks.sequence_parallel": sp_mod,
        "vllm_omni.diffusion.layers": _make_pkg("vllm_omni.diffusion.layers"),
        "vllm_omni.diffusion.layers.norm": layers_norm_mod,
        "vllm_omni.diffusion.models": _make_pkg("vllm_omni.diffusion.models"),
        "vllm_omni.diffusion.models.wan2_2": _make_pkg(
            "vllm_omni.diffusion.models.wan2_2"
        ),
        "vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2": p22_mod,
        "vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_i2v": p22_i2v_mod,
        "vllm_omni.diffusion.models.wan2_2.wan2_2_transformer": tr_mod,
        "diffusers": _make_pkg("diffusers"),
        "diffusers.models": _make_pkg("diffusers.models"),
        "diffusers.models.autoencoders": _make_pkg("diffusers.models.autoencoders"),
        "diffusers.models.autoencoders.autoencoder_kl_wan": akw_mod,
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    return SimpleNamespace(
        Wan22Pipeline=_StubWan22Pipeline,
        Wan22I2VPipeline=_StubWan22I2VPipeline,
        WanTransformer3DModel=_StubWanTransformer3DModel,
        parallel_state=ps_mod,
        akw=akw_mod,
    )


def test_nondit_slim_flags_default_off_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All P1-6 flags default OFF and obey master + per-feature overrides."""
    all_envs = (
        wan_nondit_dispatch.WAN_NONDIT_SLIM_ENV,
        wan_nondit_dispatch.WAN_UMT5_NO_D2H_MASK_ENV,
        wan_nondit_dispatch.WAN_UMT5_PRETOK_OPT_ENV,
        wan_nondit_dispatch.WAN_UMT5_CFG_BRANCH_OPT_ENV,
        wan_nondit_dispatch.WAN_ASYNC_PREPARE_LATENTS_ENV,
        wan_nondit_dispatch.WAN_FLAT_LATENTS_H2D_ENV,
        wan_nondit_dispatch.WAN_VAE_DISPATCH_OPT_ENV,
        wan_hlo_glue.WAN_PERSISTENT_ROPE_CACHE_ENV,
    )
    for env in all_envs:
        monkeypatch.delenv(env, raising=False)

    assert wan_nondit_dispatch.wan_nondit_slim_enabled() is False
    assert wan_hlo_glue.wan_persistent_rope_cache_enabled() is False
    for env in all_envs[1:-1]:
        assert wan_nondit_dispatch._subflag_enabled(env) is False

    # Master flag enables everything cleanly.
    monkeypatch.setenv(wan_nondit_dispatch.WAN_NONDIT_SLIM_ENV, "1")
    assert wan_nondit_dispatch.wan_nondit_slim_enabled() is True
    assert wan_hlo_glue.wan_persistent_rope_cache_enabled() is True
    for env in all_envs[1:-1]:
        assert wan_nondit_dispatch._subflag_enabled(env) is True

    # Explicit =0 overrides master =1.
    monkeypatch.setenv(wan_nondit_dispatch.WAN_UMT5_CFG_BRANCH_OPT_ENV, "0")
    monkeypatch.setenv(wan_hlo_glue.WAN_PERSISTENT_ROPE_CACHE_ENV, "0")
    assert (
        wan_nondit_dispatch._subflag_enabled(
            wan_nondit_dispatch.WAN_UMT5_CFG_BRANCH_OPT_ENV
        )
        is False
    )
    assert wan_hlo_glue.wan_persistent_rope_cache_enabled() is False

    # Invalid boolean raises ValueError via vllm_torchtpu.envs.env_bool.
    monkeypatch.setenv(wan_nondit_dispatch.WAN_NONDIT_SLIM_ENV, "maybe")
    with pytest.raises(ValueError, match="Invalid boolean value"):
        wan_nondit_dispatch.wan_nondit_slim_enabled()


def test_umt5_no_d2h_mask_and_cfg_branch_bit_exact_and_i2v_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CFG branch-only UMT5 encode + no-D2H mask is 0-ULP exact and spares I2V."""
    stubs = _install_wan_stubs(monkeypatch)
    Wan22Pipeline = stubs.Wan22Pipeline
    Wan22I2VPipeline = stubs.Wan22I2VPipeline
    parallel_state = stubs.parallel_state

    monkeypatch.setenv(wan_nondit_dispatch.WAN_NONDIT_SLIM_ENV, "1")
    assert wan_nondit_dispatch._patch_umt5_no_d2h_mask() is True
    assert wan_nondit_dispatch._patch_umt5_pretok_opt() is True

    calls: list[str] = []
    observed_masks: list[tuple[Any, Any, bool]] = []
    orig_tensor_all = torch.Tensor.all

    def _forbid_mask_all(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if self_t.shape == (1, 6):
            raise AssertionError("_ignore_bidirectional_mask_sdpa ran D2H .all()")
        return orig_tensor_all(self_t, *args, **kwargs)

    class FakeTokenizer:
        def __call__(self, texts: list[str], **_kwargs: object) -> SimpleNamespace:
            calls.append(f"tok:{texts[0]}")
            bs = len(texts)
            ids = torch.zeros((bs, 6), dtype=torch.long)
            mask = torch.ones((bs, 6), dtype=torch.long)
            for idx, txt in enumerate(texts):
                n_tok = min(6, max(1, len(txt)))
                ids[idx, :n_tok] = torch.arange(1, n_tok + 1) + (
                    10 if "neg" in txt else 0
                )
                if "short" in txt:
                    mask[idx, 3:] = 0
            return SimpleNamespace(input_ids=ids, attention_mask=mask)

    class FakeTextEncoder:
        dtype = torch.bfloat16

        def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> SimpleNamespace:
            calls.append(f"enc:{int(ids[0, 0].item())}:{int(mask.sum().item())}")
            if wan_nondit_dispatch.wan_nondit_slim_enabled():
                with monkeypatch.context() as mp:
                    mp.setattr(torch.Tensor, "all", _forbid_mask_all)
                    ignored = masking_utils._ignore_bidirectional_mask_sdpa(mask, 6)
            else:
                ignored = masking_utils._ignore_bidirectional_mask_sdpa(mask, 6)
            observed_masks.append(
                (
                    getattr(mask, wan_nondit_dispatch._MASK_TAG_ATTR, None),
                    getattr(wan_nondit_dispatch._MASK_META_CTX, "active_mask", None),
                    ignored,
                )
            )
            out = ids.unsqueeze(-1).to(torch.bfloat16) * 0.25 + 1.0
            return SimpleNamespace(last_hidden_state=out.expand(-1, -1, 4).clone())

        def __call__(self, ids: torch.Tensor, mask: torch.Tensor) -> SimpleNamespace:
            return self.forward(ids, mask)

    pipe = Wan22Pipeline.__new__(Wan22Pipeline)
    pipe.tokenizer = FakeTokenizer()
    pipe.text_encoder = FakeTextEncoder()
    pipe.device = torch.device("cpu")
    pipe.encode_only = False
    pipe.is_dmd = False

    # Reference unpatched 2-pass output.
    monkeypatch.setenv(wan_nondit_dispatch.WAN_NONDIT_SLIM_ENV, "0")
    ref_pos, ref_neg = pipe.encode_prompt(
        "short",
        negative_prompt="negprompt",
        do_classifier_free_guidance=True,
        num_videos_per_prompt=2,
        max_sequence_length=6,
    )
    assert ref_neg is not None

    monkeypatch.setenv(wan_nondit_dispatch.WAN_NONDIT_SLIM_ENV, "1")
    monkeypatch.setattr(parallel_state, "is_cfg_group_initialized", lambda: True)
    monkeypatch.setattr(
        parallel_state, "get_classifier_free_guidance_world_size", lambda: 2
    )

    def _make_req(g1: float = 4.0, g2: float = 3.0) -> SimpleNamespace:
        return SimpleNamespace(
            prompts=[{"prompt": "short", "negative_prompt": "negprompt"}],
            sampling_params_list=[
                SimpleNamespace(
                    guidance_scale=g1,
                    guidance_scale_2=g2,
                    guidance_scale_provided=True,
                    guidance_scale_2_provided=True,
                )
            ],
        )

    assert wan_nondit_dispatch._can_split_cfg_text_encode(pipe, _make_req(4.0, 3.0))
    assert not wan_nondit_dispatch._can_split_cfg_text_encode(pipe, _make_req(4.0, 1.0))

    wan_nondit_dispatch._CFG_BRANCH_CTX.allow_branch_only = True
    try:
        calls.clear()
        observed_masks.clear()
        monkeypatch.setattr(
            parallel_state, "get_classifier_free_guidance_rank", lambda: 0
        )
        pos0, neg0 = pipe.encode_prompt(
            "short",
            negative_prompt="negprompt",
            do_classifier_free_guidance=True,
            num_videos_per_prompt=2,
            max_sequence_length=6,
        )
        assert calls == ["tok:short", "enc:1:3"]
        assert observed_masks == [(False, ((1, 6), False), False)]
        assert torch.equal(pos0.view(torch.int16), ref_pos.view(torch.int16))
        assert neg0 is pos0

        calls.clear()
        observed_masks.clear()
        monkeypatch.setattr(
            parallel_state, "get_classifier_free_guidance_rank", lambda: 1
        )
        pos1, neg1 = pipe.encode_prompt(
            "short",
            negative_prompt="negprompt",
            do_classifier_free_guidance=True,
            num_videos_per_prompt=2,
            max_sequence_length=6,
        )
        assert calls == ["tok:negprompt", "enc:11:6"]
        assert observed_masks == [(True, ((1, 6), True), True)]
        assert torch.equal(neg1.view(torch.int16), ref_neg.view(torch.int16))
        assert pos1 is neg1
    finally:
        wan_nondit_dispatch._CFG_BRANCH_CTX.allow_branch_only = False

    # Verify I2V pipeline is untouched and continues to run cleanly.
    i2v = Wan22I2VPipeline.__new__(Wan22I2VPipeline)
    assert i2v.encode_prompt("hello") == ("i2v:hello", {})


def test_async_prepare_latents_and_flat_h2d_bit_exact_and_i2v_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Async CPU randn + flat 1D H2D is 0-ULP exact and does not affect I2V."""
    stubs = _install_wan_stubs(monkeypatch)
    Wan22Pipeline = stubs.Wan22Pipeline
    Wan22I2VPipeline = stubs.Wan22I2VPipeline

    monkeypatch.setenv(wan_nondit_dispatch.WAN_NONDIT_SLIM_ENV, "1")
    assert wan_nondit_dispatch._patch_async_prepare_latents() is True

    pipe = Wan22Pipeline.__new__(Wan22Pipeline)
    pipe.vae_scale_factor_temporal = 4
    pipe.vae_scale_factor_spatial = 8

    expected_shape = (1, 16, 2, 16, 16)
    torch.manual_seed(99)
    lat_cpu = torch.randn(expected_shape, dtype=torch.float32)

    view_shapes: list[tuple[int, ...]] = []
    orig_view = torch.Tensor.view

    def spy_view(tensor_self: torch.Tensor, *shape: int) -> torch.Tensor:
        if tensor_self is lat_cpu or tuple(tensor_self.shape) == (lat_cpu.numel(),):
            view_shapes.append(tuple(shape))
        return orig_view(tensor_self, *shape)

    monkeypatch.setattr(torch.Tensor, "view", spy_view)

    fut: Future[torch.Tensor] = Future()
    fut.set_result(lat_cpu)
    wan_nondit_dispatch._ASYNC_LATENTS_CTX.state = {
        "future": fut,
        "shape": expected_shape,
        "generator": None,
    }
    try:
        out = pipe.prepare_latents(
            batch_size=1,
            num_channels_latents=16,
            height=128,
            width=128,
            num_frames=5,
            dtype=torch.float32,
            device=torch.device("cpu"),
            generator=None,
            latents=None,
        )
    finally:
        wan_nondit_dispatch._ASYNC_LATENTS_CTX.state = None

    assert tuple(out.shape) == expected_shape
    assert torch.equal(out, lat_cpu)
    assert (-1,) in view_shapes
    assert (expected_shape,) in view_shapes or expected_shape in view_shapes

    # Verify Wan22I2VPipeline.prepare_latents still returns 3-tuple cleanly.
    i2v = Wan22I2VPipeline.__new__(Wan22I2VPipeline)
    lat_i2v, cond_i2v, mask_i2v = i2v.prepare_latents(
        image=torch.zeros(1, 3, 16, 16),
        batch_size=1,
        num_channels_latents=16,
        height=16,
        width=16,
        num_frames=2,
        dtype=torch.float32,
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(0),
    )
    assert lat_i2v.shape == (1, 16, 2, 2, 2)
    assert cond_i2v.shape == lat_i2v.shape
    assert mask_i2v.shape == (1, 1, 2, 2, 2)


def test_persistent_preexpanded_rope_cache_and_fused_attn_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persistent (1, S, D) RoPE cache is 0-ULP exact and survives diffuse()."""
    stubs = _install_wan_stubs(monkeypatch)
    Wan22Pipeline = stubs.Wan22Pipeline
    WanTransformer3DModel = stubs.WanTransformer3DModel

    monkeypatch.delenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, raising=False)
    monkeypatch.setenv(wan_nondit_dispatch.WAN_NONDIT_SLIM_ENV, "1")
    wan_hlo_glue.patch_wan_hlo_glue()

    rope_calls = 0

    class _FakeRope(torch.nn.Module):
        def forward(
            self, hidden_states: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal rope_calls
            rope_calls += 1
            _, _, f, h, w = hidden_states.shape
            seq = f * (h // 2) * (w // 2)
            torch.manual_seed(11 + seq)
            cos = torch.randn((1, seq, 1, 128), dtype=torch.float32)
            sin = torch.randn((1, seq, 1, 128), dtype=torch.float32)
            return cos, sin

    class _DummyBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn1 = SimpleNamespace(
                to_gate_compress=None,
                num_heads=4,
                num_kv_heads=4,
                head_dim=128,
                norm_q=torch.nn.RMSNorm(512),
                norm_k=torch.nn.RMSNorm(512),
            )

    def _model_fwd(self_m: Any, hidden_states: torch.Tensor) -> Any:
        _, _, f, h, w = hidden_states.shape
        res = (f, h // 2, w // 2)
        if (
            self_m._cached_rope_resolution == res
            and self_m._cached_rope_emb is not None
        ):
            return self_m._cached_rope_emb
        fc, fs = self_m.rope(hidden_states)
        emb = (
            fc[..., 0::2].to(hidden_states.dtype),
            fs[..., 1::2].to(hidden_states.dtype),
        )
        self_m._cached_rope_emb = emb
        return emb

    def _pipe_diffuse(self_p: Any, x: torch.Tensor) -> Any:
        return self_p.transformer(x)

    monkeypatch.setattr(WanTransformer3DModel, "forward", _model_fwd)
    monkeypatch.setattr(Wan22Pipeline, "diffuse", _pipe_diffuse)
    wan_hlo_glue.patch_wan_hlo_glue()

    model = WanTransformer3DModel()
    model.eval()
    model.config = SimpleNamespace(patch_size=(1, 2, 2))
    model.rope = _FakeRope()
    model._cached_rope_resolution = None
    model._cached_rope_emb = None
    model.start_layer = 0
    model.blocks = torch.nn.ModuleList([_DummyBlock()])

    pipe = Wan22Pipeline.__new__(Wan22Pipeline)
    pipe.transformer = model
    pipe.transformer_2 = None

    x = torch.randn(1, 16, 3, 4, 4, dtype=torch.bfloat16)
    cos3d_a, sin3d_a = pipe.diffuse(x)
    assert rope_calls == 1
    assert cos3d_a.shape == (1, 12, 128)
    assert sin3d_a.shape == (1, 12, 128)
    assert model._cached_rope_resolution == (3, 2, 2)

    # Verify 0-ULP equivalence with rope._table_3d on 4D half-dim tables.
    fc_ref, fs_ref = _FakeRope()(x)
    cos_4d = fc_ref[..., 0::2].to(torch.bfloat16)
    sin_4d = fs_ref[..., 1::2].to(torch.bfloat16)
    assert torch.equal(
        cos3d_a.view(torch.int16),
        rope._table_3d(cos_4d, 12, 128).view(torch.int16),
    )
    assert torch.equal(
        sin3d_a.view(torch.int16),
        rope._table_3d(sin_4d, 12, 128).view(torch.int16),
    )
    # rope._table_3d accepts pre-expanded 3D tables directly as a no-op.
    assert rope._table_3d(cos3d_a, 12, 128) is cos3d_a

    # Second diffuse() reuses persistent cache (no recompute).
    calls_after_ref = rope_calls
    cos3d_b, sin3d_b = pipe.diffuse(x)
    assert rope_calls == calls_after_ref
    assert cos3d_b is cos3d_a and sin3d_b is sin3d_a

    # Resolution change invalidates and recomputes.
    x_big = torch.randn(1, 16, 4, 4, 4, dtype=torch.bfloat16)
    cos3d_big, _ = pipe.diffuse(x_big)
    assert rope_calls == calls_after_ref + 1
    assert cos3d_big.shape == (1, 16, 128)

    # Disabling persistent cache clears on diffuse() exit.
    monkeypatch.setenv(wan_hlo_glue.WAN_PERSISTENT_ROPE_CACHE_ENV, "0")
    _ = pipe.diffuse(x_big)
    assert model._cached_rope_resolution is None
    assert model._cached_rope_emb is None


def test_vae_dispatch_dtype_probe_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """AutoencoderKLWan.dtype caches first parameter and invalidates on _apply."""
    stubs = _install_wan_stubs(monkeypatch)
    monkeypatch.setenv(wan_nondit_dispatch.WAN_NONDIT_SLIM_ENV, "1")
    assert wan_nondit_dispatch._patch_vae_dispatch_opt() is True

    vae = stubs.akw.AutoencoderKLWan()
    assert vae.dtype == torch.bfloat16
    assert getattr(vae, wan_nondit_dispatch._VAE_DTYPE_PROBE_ATTR) is vae.w
    vae._apply(lambda t: t.float())
    assert getattr(vae, wan_nondit_dispatch._VAE_DTYPE_PROBE_ATTR) is None
    assert vae.dtype == torch.float32
