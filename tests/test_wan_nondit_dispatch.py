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
"""Unit tests for opt-in Wan2.2 non-DiT transition optimizations."""

from __future__ import annotations

import sys
import time
import types
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from vllm_omni_torchtpu.patches import wan_nondit_dispatch


def _install_fake_upstream(
    monkeypatch: pytest.MonkeyPatch,
    *,
    mask_calls: list[str] | None = None,
) -> dict[str, Any]:
    """Install minimal fake upstream modules for isolated CPU testing."""
    mod_transformers = types.ModuleType("transformers")
    mod_masking = types.ModuleType("transformers.masking_utils")

    def _ignore_bidirectional_mask_sdpa(
        padding_mask: Any,
        kv_length: int,
        local_attention_size: int | None = None,
    ) -> bool:
        if mask_calls is not None:
            mask_calls.append("orig_all_called")
        return bool(
            (padding_mask is None or padding_mask.all())
            and (local_attention_size is None or kv_length < local_attention_size)
        )

    mod_masking._ignore_bidirectional_mask_sdpa = _ignore_bidirectional_mask_sdpa
    mod_transformers.masking_utils = mod_masking

    mod_akw = types.ModuleType("diffusers.models.autoencoders.autoencoder_kl_wan")
    mod_diffusers = types.ModuleType("diffusers")
    mod_models = types.ModuleType("diffusers.models")
    mod_autoencoders = types.ModuleType("diffusers.models.autoencoders")

    class _FakeVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4, dtype=torch.bfloat16)
            self.dtype_scan_calls = 0

        @property
        def dtype(self) -> torch.dtype:
            self.dtype_scan_calls += 1
            return next(self.parameters()).dtype

    class _FakeDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up_blocks = nn.ModuleList(
                [nn.Identity(), nn.Identity(), nn.Identity(), nn.Identity()]
            )

        def forward(
            self,
            x: torch.Tensor,
            feat_cache: Any = None,
            feat_idx: Any = None,
            first_chunk: bool = False,
        ) -> torch.Tensor:
            del feat_cache, feat_idx, first_chunk
            for b in self.up_blocks:
                x = b(x)
            return x

    mod_akw.AutoencoderKLWan = _FakeVAE
    mod_akw.WanDecoder3d = _FakeDecoder

    mod_pipe = types.ModuleType("vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2")

    class DiffusionRequestBatch:
        @staticmethod
        def collate_prompt_field_map(
            prompts: list[Any], defaults: dict[str, Any]
        ) -> dict[str, Any]:
            del prompts
            return dict(defaults)

    def effective_wan_dimensions(
        common: Any, s: int, t: int, p: Any
    ) -> tuple[int, int, int]:
        del s, t, p
        return int(common.height), int(common.width), int(common.num_frames)

    def randn_tensor(
        shape: tuple[int, ...],
        generator: Any = None,
        device: Any = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if isinstance(generator, list) and len(generator) == 1:
            generator = generator[0]
        if isinstance(generator, list):
            parts = [
                torch.randn(
                    (1,) + tuple(shape[1:]),
                    generator=g,
                    dtype=dtype or torch.float32,
                )
                for g in generator
            ]
            out = torch.cat(parts, dim=0)
        else:
            out = torch.randn(shape, generator=generator, dtype=dtype or torch.float32)
        if device is not None:
            out = out.to(device=device)
        return out

    class _FakeMaskTensor(torch.Tensor):
        @staticmethod
        def __new__(
            cls, data: torch.Tensor, *, all_fail: bool = False
        ) -> _FakeMaskTensor:
            return torch.Tensor._make_subclass(cls, data, False)

        def __init__(self, data: torch.Tensor, *, all_fail: bool = False) -> None:
            del data
            self._all_fail = all_fail
            self._fake_dev = SimpleNamespace(type="tpu")

        @property
        def device(self) -> Any:  # type: ignore[override]
            return self._fake_dev

        def all(self, *args: Any, **kwargs: Any) -> Any:
            if self._all_fail:
                raise AssertionError("Unexpected D2H padding_mask.all() sync!")
            return super().all(*args, **kwargs)

    class _FakeTextEncoder:
        def __init__(self) -> None:
            self.seen_masks: list[Any] = []

        def forward(self, ids: Any, mask: Any, *, mask_all_fail: bool = True) -> Any:
            del ids
            self.seen_masks.append(mask)
            # Simulate transformers._preprocess_mask_arguments casting mask -> bool
            # (creating a brand-new tensor without the _tpu_mask_all_ones attr!).
            bool_mask = _FakeMaskTensor(
                mask.as_subclass(torch.Tensor).bool(), all_fail=mask_all_fail
            )
            return mod_masking._ignore_bidirectional_mask_sdpa(bool_mask, 16, None)

    class _FakeTokenizer:
        def __init__(self, all_ones: bool) -> None:
            self.all_ones = all_ones

        def __call__(self, texts: Any, **kwargs: Any) -> Any:
            del texts, kwargs
            mask = torch.ones((1, 16), dtype=torch.int64)
            if not self.all_ones:
                mask[0, -4:] = 0
            return SimpleNamespace(
                input_ids=torch.zeros((1, 16), dtype=torch.int64),
                attention_mask=mask,
            )

    class Wan22Pipeline:
        def __init__(
            self, *, text_delay_s: float = 0.0, all_ones: bool = False
        ) -> None:
            self.encode_only = False
            self.expand_timesteps = False
            self.vae_scale_factor_spatial = 8
            self.vae_scale_factor_temporal = 4
            self.transformer_config = SimpleNamespace(
                in_channels=16, patch_size=(1, 2, 2)
            )
            self.device = torch.device("cpu")
            self.tokenizer = _FakeTokenizer(all_ones=all_ones)
            self.text_encoder = _FakeTextEncoder()
            self.text_delay_s = text_delay_s
            self.last_seen_sdpa_skip: list[bool] = []

        def encode_prompt(
            self, *, mask_all_fail: bool = True
        ) -> tuple[torch.Tensor, None]:
            tok = self.tokenizer(["hello"], max_length=16)
            fake_tpu_mask = _FakeMaskTensor(tok.attention_mask, all_fail=mask_all_fail)
            skip = self.text_encoder.forward(
                tok.input_ids, fake_tpu_mask, mask_all_fail=mask_all_fail
            )
            self.last_seen_sdpa_skip.append(bool(skip))
            if self.text_delay_s > 0:
                time.sleep(self.text_delay_s)
            return torch.ones((1, 16, 8), dtype=torch.bfloat16), None

        def prepare_latents(
            self,
            batch_size: int,
            num_channels_latents: int,
            height: int,
            width: int,
            num_frames: int,
            dtype: torch.dtype | None,
            device: torch.device | None,
            generator: torch.Generator | list[torch.Generator] | None,
            latents: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if latents is not None:
                return latents.to(device=device, dtype=dtype)
            shape = (
                batch_size,
                num_channels_latents,
                (num_frames - 1) // self.vae_scale_factor_temporal + 1,
                height // self.vae_scale_factor_spatial,
                width // self.vae_scale_factor_spatial,
            )
            return randn_tensor(shape, generator=generator, device=device, dtype=dtype)

        def forward(self, req: Any) -> torch.Tensor:
            common = req.sampling_params_list[0]
            self.encode_prompt()
            return self.prepare_latents(
                batch_size=len(req.prompts) * (common.num_outputs_per_prompt or 1),
                num_channels_latents=self.transformer_config.in_channels,
                height=common.height,
                width=common.width,
                num_frames=common.num_frames,
                dtype=torch.float32,
                device=self.device,
                generator=req.collate_request_generators(
                    common.num_outputs_per_prompt or 1, None
                ),
                latents=req.collate_request_tensors("latents", None),
            )

    mod_pipe.DiffusionRequestBatch = DiffusionRequestBatch
    mod_pipe.effective_wan_dimensions = effective_wan_dimensions
    mod_pipe.randn_tensor = randn_tensor
    mod_pipe.Wan22Pipeline = Wan22Pipeline

    monkeypatch.setitem(sys.modules, "transformers", mod_transformers)
    monkeypatch.setitem(sys.modules, "transformers.masking_utils", mod_masking)
    monkeypatch.setitem(sys.modules, "diffusers", mod_diffusers)
    monkeypatch.setitem(sys.modules, "diffusers.models", mod_models)
    monkeypatch.setitem(sys.modules, "diffusers.models.autoencoders", mod_autoencoders)
    monkeypatch.setitem(
        sys.modules, "diffusers.models.autoencoders.autoencoder_kl_wan", mod_akw
    )
    monkeypatch.setitem(
        sys.modules, "vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2", mod_pipe
    )
    return {
        "masking": mod_masking,
        "akw": mod_akw,
        "pipe": mod_pipe,
        "FakeMaskTensor": _FakeMaskTensor,
    }


def test_default_off_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    for env in (
        wan_nondit_dispatch.WAN_NONDIT_OPT_ENV,
        wan_nondit_dispatch.WAN_UMT5_MASK_OPT_ENV,
        wan_nondit_dispatch.WAN_ASYNC_PREPARE_LATENTS_ENV,
        wan_nondit_dispatch.WAN_VAE_DISPATCH_OPT_ENV,
    ):
        monkeypatch.delenv(env, raising=False)
    refs = _install_fake_upstream(monkeypatch)
    orig_ignore = refs["masking"]._ignore_bidirectional_mask_sdpa
    orig_fwd = refs["pipe"].Wan22Pipeline.forward
    wan_nondit_dispatch.patch_wan_nondit_dispatch()
    assert refs["masking"]._ignore_bidirectional_mask_sdpa is orig_ignore
    assert refs["pipe"].Wan22Pipeline.forward is orig_fwd


def test_umt5_mask_no_d2h_and_async_latents_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mask_calls: list[str] = []
    refs = _install_fake_upstream(monkeypatch, mask_calls=mask_calls)
    pipe_cls = refs["pipe"].Wan22Pipeline

    # Reference baseline (unpatched) with seed=42 (fresh list per call).
    ref_gen = torch.Generator("cpu").manual_seed(42)
    req_ref = SimpleNamespace(
        prompts=["A stylish woman"],
        sampling_params_list=[
            SimpleNamespace(
                height=720, width=1280, num_frames=81, num_outputs_per_prompt=1
            )
        ],
        collate_request_generators=lambda n, d: [ref_gen],
        collate_request_tensors=lambda k, d: None,
    )
    ref_pipe = pipe_cls(text_delay_s=0.0, all_ones=False)
    ref_pipe.encode_prompt = lambda: pipe_cls.encode_prompt(
        ref_pipe, mask_all_fail=False
    )
    ref_latents = ref_pipe.forward(req_ref)

    monkeypatch.setenv(wan_nondit_dispatch.WAN_NONDIT_OPT_ENV, "1")
    wan_nondit_dispatch.patch_wan_nondit_dispatch()

    # Check _tpu_ignore_bidirectional_mask_sdpa directly for both False and True tags.
    mask_calls.clear()
    padded_t = torch.tensor([[1, 1, 0, 0]])
    setattr(padded_t, wan_nondit_dispatch._MASK_TAG_ATTR, False)
    assert refs["masking"]._ignore_bidirectional_mask_sdpa(padded_t, 16, None) is False
    full_t = torch.tensor([[1, 1, 1, 1]])
    setattr(full_t, wan_nondit_dispatch._MASK_TAG_ATTR, True)
    assert refs["masking"]._ignore_bidirectional_mask_sdpa(full_t, 16, None) is True
    assert mask_calls == []

    # Verify patched pipeline.forward async latents remain 0-ULP bit-identical!
    cand_gen = torch.Generator("cpu").manual_seed(42)
    req_cand = SimpleNamespace(
        prompts=["A stylish woman"],
        sampling_params_list=[
            SimpleNamespace(
                height=720, width=1280, num_frames=81, num_outputs_per_prompt=1
            )
        ],
        collate_request_generators=lambda n, d: [cand_gen],
        collate_request_tensors=lambda k, d: None,
    )
    cand_pipe = pipe_cls(text_delay_s=0.02, all_ones=False)
    cand_latents = cand_pipe.forward(req_cand)
    assert torch.equal(cand_latents, ref_latents)
    assert torch.equal(cand_gen.get_state(), ref_gen.get_state())


def test_vae_dtype_cache_and_apply_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refs = _install_fake_upstream(monkeypatch)
    monkeypatch.setenv(wan_nondit_dispatch.WAN_VAE_DISPATCH_OPT_ENV, "1")
    wan_nondit_dispatch.patch_wan_nondit_dispatch()

    vae = refs["akw"].AutoencoderKLWan()
    assert vae.dtype == torch.bfloat16
    assert vae.dtype == torch.bfloat16
    assert vae.dtype_scan_calls == 0

    vae.to(torch.float32)
    assert getattr(vae, wan_nondit_dispatch._VAE_DTYPE_PROBE_ATTR) is None
    assert vae.dtype == torch.float32

    dec = refs["akw"].WanDecoder3d()
    out = dec(torch.ones((1, 4, 1, 8, 8)))
    assert out.shape == (1, 4, 1, 8, 8)
    assert getattr(dec, wan_nondit_dispatch._VAE_HOOK_ATTR, False) is True
