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
"""CPU unit tests for wan_cross_kv_cache."""

from __future__ import annotations

import sys
from collections import OrderedDict
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from vllm_omni_torchtpu.patches import wan_cross_kv_cache


def test_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(wan_cross_kv_cache.WAN_CACHE_CROSS_ATTN_KV_ENV, raising=False)
    assert not wan_cross_kv_cache.wan_cross_kv_cache_enabled()


def test_cross_kv_cache_hit_invalidation_and_lru() -> None:
    calls = {"embed": 0, "k": 0, "v": 0}

    class _CountingLinear(nn.Linear):
        def __init__(self, in_f: int, out_f: int, key: str) -> None:
            super().__init__(in_f, out_f)
            self._key = key

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            calls[self._key] += 1
            return super().forward(x)

    attn2 = SimpleNamespace(
        add_k_proj=None,
        num_heads=2,
        head_dim=4,
        to_k=_CountingLinear(8, 8, "k"),
        to_v=_CountingLinear(8, 8, "v"),
        norm_k=nn.Identity(),
    )
    model = SimpleNamespace(
        condition_embedder=SimpleNamespace(
            text_embedder=_CountingLinear(6, 8, "embed")
        ),
        blocks=[SimpleNamespace(attn2=attn2)],
        start_layer=0,
        end_layer=1,
    )

    t_pos = torch.randn(1, 4, 6)
    e1 = wan_cross_kv_cache._get_or_compute_entry(model, t_pos)
    e2 = wan_cross_kv_cache._get_or_compute_entry(model, t_pos)
    assert e1 is e2
    assert calls == {"embed": 1, "k": 1, "v": 1}

    # In-place mutation bumps _version and invalidates the entry.
    t_pos.add_(1.0)
    e3 = wan_cross_kv_cache._get_or_compute_entry(model, t_pos)
    assert e3 is not e1
    assert calls == {"embed": 2, "k": 2, "v": 2}

    # LRU holds at most _MAX_CACHE_ENTRIES (2): pos + neg cached, 3rd evicts oldest.
    t_neg = torch.randn(1, 4, 6)
    t_third = torch.randn(1, 4, 6)
    wan_cross_kv_cache._get_or_compute_entry(model, t_neg)
    assert len(getattr(model, wan_cross_kv_cache._CACHE_ATTR)) == 2
    wan_cross_kv_cache._get_or_compute_entry(model, t_third)
    assert len(getattr(model, wan_cross_kv_cache._CACHE_ATTR)) == 2
    assert id(t_pos) not in getattr(model, wan_cross_kv_cache._CACHE_ATTR)

    wan_cross_kv_cache.clear_wan_cross_kv_cache(model)
    assert len(getattr(model, wan_cross_kv_cache._CACHE_ATTR)) == 0


def _build_fake_wan_modules(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Register minimal fake Wan2.2 transformer + pipeline modules in sys.modules."""
    counts: dict[str, int] = {
        "text_embedder": 0,
        "to_k": 0,
        "to_v": 0,
        "add_k_proj": 0,
    }

    class _CountingLinear(nn.Linear):
        def __init__(self, in_f: int, out_f: int, counter_key: str) -> None:
            super().__init__(in_f, out_f)
            self._counter_key = counter_key

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            counts[self._counter_key] += 1
            return super().forward(x)

    class WanTimeTextImageEmbedding(nn.Module):
        def __init__(self, text_dim: int, dim: int, image_dim: int | None = None):
            super().__init__()
            self.timesteps_proj = lambda t: t.unsqueeze(-1).repeat(1, dim)
            self.time_embedder = nn.Linear(dim, dim)
            self.act_fn = nn.SiLU()
            self.time_proj = nn.Linear(dim, dim)
            self.text_embedder = _CountingLinear(text_dim, dim, "text_embedder")
            self.image_embedder = (
                nn.Linear(image_dim, dim) if image_dim is not None else None
            )

        def forward(
            self,
            timestep: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            encoder_hidden_states_image: torch.Tensor | None = None,
            timestep_seq_len: int | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
            t = self.timesteps_proj(timestep)
            if timestep_seq_len is not None:
                t = t.unflatten(0, (-1, timestep_seq_len))
            time_embedder_dtype = next(iter(self.time_embedder.parameters())).dtype
            if t.dtype != time_embedder_dtype and time_embedder_dtype != torch.int8:
                t = t.to(time_embedder_dtype)
            temb = self.time_embedder(t).type_as(encoder_hidden_states)
            timestep_proj = self.time_proj(self.act_fn(temb))
            enc = self.text_embedder(encoder_hidden_states)
            img = (
                self.image_embedder(encoder_hidden_states_image)
                if encoder_hidden_states_image is not None
                and self.image_embedder is not None
                else None
            )
            return temb, timestep_proj, enc, img

    class WanCrossAttention(nn.Module):
        def __init__(
            self,
            dim: int = 8,
            num_heads: int = 2,
            added_kv_proj_dim: int | None = None,
            text_len: int = 4,
        ) -> None:
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            self.text_len = text_len
            self.to_q = nn.Linear(dim, dim)
            self.norm_q = nn.Identity()
            self.to_k = _CountingLinear(dim, dim, "to_k")
            self.norm_k = nn.Identity()
            self.to_v = _CountingLinear(dim, dim, "to_v")
            self.to_out = nn.Linear(dim, dim)
            self.dropout = nn.Identity()
            if added_kv_proj_dim is not None:
                self.add_k_proj: nn.Module | None = _CountingLinear(
                    added_kv_proj_dim, dim, "add_k_proj"
                )
                self.add_v_proj: nn.Module | None = nn.Linear(added_kv_proj_dim, dim)
                self.norm_added_k: nn.Module | None = nn.Identity()
            else:
                self.add_k_proj = None
                self.add_v_proj = None
                self.norm_added_k = None

        @staticmethod
        def attn(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_metadata: Any = None,
        ) -> torch.Tensor:
            del attn_metadata
            q = query.transpose(1, 2)
            k = key.transpose(1, 2)
            v = value.transpose(1, 2)
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            return out.transpose(1, 2)

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            attn_metadata: Any = None,
        ) -> torch.Tensor:
            encoder_hidden_states_img = None
            if self.add_k_proj is not None:
                img_len = encoder_hidden_states.shape[1] - self.text_len
                encoder_hidden_states_img = encoder_hidden_states[:, :img_len]
                encoder_hidden_states = encoder_hidden_states[:, img_len:]

            query = self.norm_q(self.to_q(hidden_states)).unflatten(
                2, (self.num_heads, self.head_dim)
            )
            key = self.norm_k(self.to_k(encoder_hidden_states)).unflatten(
                2, (self.num_heads, self.head_dim)
            )
            value = self.to_v(encoder_hidden_states).unflatten(
                2, (self.num_heads, self.head_dim)
            )

            hidden_states_img = None
            if encoder_hidden_states_img is not None and self.add_k_proj is not None:
                assert self.add_v_proj is not None and self.norm_added_k is not None
                key_img = self.norm_added_k(
                    self.add_k_proj(encoder_hidden_states_img)
                ).unflatten(2, (self.num_heads, self.head_dim))
                value_img = self.add_v_proj(encoder_hidden_states_img).unflatten(
                    2, (self.num_heads, self.head_dim)
                )
                hidden_states_img = (
                    self.attn(query, key_img, value_img, attn_metadata)
                    .flatten(2, 3)
                    .type_as(query)
                )

            out = self.attn(query, key, value, attn_metadata).flatten(2, 3)
            out = out.type_as(query)
            if hidden_states_img is not None:
                out = out + hidden_states_img
            return self.dropout(self.to_out(out))

    class _FakeBlock(nn.Module):
        def __init__(self, attn2: nn.Module) -> None:
            super().__init__()
            self.attn2 = attn2

    class WanTransformer3DModel(nn.Module):
        def __init__(
            self,
            text_dim: int = 6,
            dim: int = 8,
            image_dim: int | None = None,
            added_kv_proj_dim: int | None = None,
            text_len: int = 4,
        ) -> None:
            super().__init__()
            self.condition_embedder = WanTimeTextImageEmbedding(
                text_dim=text_dim, dim=dim, image_dim=image_dim
            )
            self.blocks = nn.ModuleList(
                [
                    _FakeBlock(
                        WanCrossAttention(
                            dim=dim,
                            added_kv_proj_dim=added_kv_proj_dim,
                            text_len=text_len,
                        )
                    )
                ]
            )
            self.start_layer = 0
            self.end_layer = len(self.blocks)
            self.eval()

        def forward(
            self,
            hidden_states: torch.Tensor,
            timestep: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            encoder_hidden_states_image: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> tuple[torch.Tensor]:
            del kwargs
            temb, _, enc, img = self.condition_embedder(
                timestep, encoder_hidden_states, encoder_hidden_states_image
            )
            if img is not None:
                enc = torch.concat([img, enc], dim=1)
            out = hidden_states
            for blk in self.blocks:
                out = out + blk.attn2(out, enc) + temb.unsqueeze(1) * 0.01
            return (out,)

        def load_weights(self, *args: Any, **kwargs: Any) -> set[str]:
            del args, kwargs
            return set()

    class _BaseFakePipeline:
        def __init__(
            self,
            transformer: WanTransformer3DModel,
            transformer_2: WanTransformer3DModel | None = None,
        ) -> None:
            self.transformer = transformer
            self.transformer_2 = transformer_2

        def predict_noise(
            self, current_model: Any = None, **kwargs: Any
        ) -> torch.Tensor:
            if current_model is None:
                current_model = self.transformer
            return current_model(**kwargs)[0]

        def diffuse(
            self,
            latents: torch.Tensor,
            timesteps: torch.Tensor,
            prompt_embeds: torch.Tensor,
            negative_prompt_embeds: torch.Tensor | None = None,
            image_embeds: torch.Tensor | None = None,
            boundary_timestep: float | None = None,
            raise_on_step: int | None = None,
            on_step: Any = None,
        ) -> torch.Tensor:
            x = latents
            for idx, t in enumerate(timesteps):
                current_model = self.transformer
                if (
                    boundary_timestep is not None
                    and t < boundary_timestep
                    and self.transformer_2 is not None
                ):
                    current_model = self.transformer_2
                noise_pos = self.predict_noise(
                    current_model=current_model,
                    hidden_states=x,
                    timestep=t.unsqueeze(0).expand(x.shape[0]),
                    encoder_hidden_states=prompt_embeds,
                    encoder_hidden_states_image=image_embeds,
                )
                if negative_prompt_embeds is not None:
                    noise_neg = self.predict_noise(
                        current_model=current_model,
                        hidden_states=x,
                        timestep=t.unsqueeze(0).expand(x.shape[0]),
                        encoder_hidden_states=negative_prompt_embeds,
                        encoder_hidden_states_image=image_embeds,
                    )
                    noise_pos = noise_neg + 3.5 * (noise_pos - noise_neg)
                if on_step is not None:
                    on_step(idx, current_model)
                if raise_on_step is not None and idx == raise_on_step:
                    raise RuntimeError("boom during denoise")
                x = x - 0.05 * noise_pos
            return x

    class Wan22Pipeline(_BaseFakePipeline):
        pass

    class WanT2VDMD2Pipeline(Wan22Pipeline):
        pass

    # Sibling pipeline (mirrors vllm_omni: Wan22I2VPipeline does NOT inherit
    # from Wan22Pipeline and defines its own predict_noise / diffuse).
    class Wan22I2VPipeline:
        def __init__(
            self,
            transformer: WanTransformer3DModel,
            transformer_2: WanTransformer3DModel | None = None,
        ) -> None:
            self.transformer = transformer
            self.transformer_2 = transformer_2

        def predict_noise(
            self, current_model: Any = None, **kwargs: Any
        ) -> torch.Tensor:
            if current_model is None:
                current_model = self.transformer
            return current_model(**kwargs)[0]

        def diffuse(
            self,
            latents: torch.Tensor,
            timesteps: torch.Tensor,
            prompt_embeds: torch.Tensor,
            negative_prompt_embeds: torch.Tensor | None = None,
            image_embeds: torch.Tensor | None = None,
            boundary_timestep: float | None = None,
            raise_on_step: int | None = None,
            on_step: Any = None,
        ) -> torch.Tensor:
            return _BaseFakePipeline.diffuse(
                self,  # type: ignore[arg-type]
                latents=latents,
                timesteps=timesteps,
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
                image_embeds=image_embeds,
                boundary_timestep=boundary_timestep,
                raise_on_step=raise_on_step,
                on_step=on_step,
            )

    class WanI2VDMD2Pipeline(Wan22I2VPipeline):
        pass

    class Wan22VACEPipeline(Wan22Pipeline):
        def diffuse(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            return _BaseFakePipeline.diffuse(self, *args, **kwargs)

    vllm_omni_mod = ModuleType("vllm_omni")
    diffusion_mod = ModuleType("vllm_omni.diffusion")
    models_mod = ModuleType("vllm_omni.diffusion.models")
    wan22_pkg = ModuleType("vllm_omni.diffusion.models.wan2_2")
    tr_mod = ModuleType("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer")
    p22_mod = ModuleType("vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2")
    p22_i2v_mod = ModuleType("vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_i2v")
    p22_vace_mod = ModuleType("vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_vace")

    tr_mod.WanCrossAttention = WanCrossAttention  # type: ignore[attr-defined]
    tr_mod.WanTimeTextImageEmbedding = WanTimeTextImageEmbedding  # type: ignore[attr-defined]
    tr_mod.WanTransformer3DModel = WanTransformer3DModel  # type: ignore[attr-defined]

    p22_mod.Wan22Pipeline = Wan22Pipeline  # type: ignore[attr-defined]
    p22_mod.WanT2VDMD2Pipeline = WanT2VDMD2Pipeline  # type: ignore[attr-defined]
    p22_mod.WanPipeline = Wan22Pipeline  # type: ignore[attr-defined]

    p22_i2v_mod.Wan22I2VPipeline = Wan22I2VPipeline  # type: ignore[attr-defined]
    p22_i2v_mod.WanI2VDMD2Pipeline = WanI2VDMD2Pipeline  # type: ignore[attr-defined]
    p22_i2v_mod.WanImageToVideoPipeline = Wan22I2VPipeline  # type: ignore[attr-defined]

    p22_vace_mod.Wan22VACEPipeline = Wan22VACEPipeline  # type: ignore[attr-defined]

    wan22_pkg.Wan22Pipeline = Wan22Pipeline  # type: ignore[attr-defined]
    wan22_pkg.Wan22I2VPipeline = Wan22I2VPipeline  # type: ignore[attr-defined]
    wan22_pkg.WanImageToVideoPipeline = Wan22I2VPipeline  # type: ignore[attr-defined]
    wan22_pkg.WanPipeline = Wan22Pipeline  # type: ignore[attr-defined]

    for name, mod in (
        ("vllm_omni", vllm_omni_mod),
        ("vllm_omni.diffusion", diffusion_mod),
        ("vllm_omni.diffusion.models", models_mod),
        ("vllm_omni.diffusion.models.wan2_2", wan22_pkg),
        ("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer", tr_mod),
        ("vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2", p22_mod),
        ("vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_i2v", p22_i2v_mod),
        ("vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_vace", p22_vace_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    return SimpleNamespace(
        counts=counts,
        WanTransformer3DModel=WanTransformer3DModel,
        WanCrossAttention=WanCrossAttention,
        Wan22Pipeline=Wan22Pipeline,
        WanT2VDMD2Pipeline=WanT2VDMD2Pipeline,
        Wan22I2VPipeline=Wan22I2VPipeline,
        WanI2VDMD2Pipeline=WanI2VDMD2Pipeline,
        Wan22VACEPipeline=Wan22VACEPipeline,
    )


def _cached_entries_count(model: Any) -> int:
    cache = getattr(model, wan_cross_kv_cache._CACHE_ATTR, None)
    return len(cache) if isinstance(cache, OrderedDict) else 0


def test_wan22_i2v_consecutive_requests_and_cache_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    fake = _build_fake_wan_modules(monkeypatch)
    t1 = fake.WanTransformer3DModel()
    t2 = fake.WanTransformer3DModel()
    pipe = fake.Wan22I2VPipeline(transformer=t1, transformer_2=t2)

    latents = torch.randn(1, 5, 8)
    timesteps = torch.tensor([1000.0, 950.0, 910.0, 850.0, 800.0, 750.0])
    p1 = torch.randn(1, 4, 6)
    n1 = torch.randn(1, 4, 6)
    p2 = torch.randn(1, 4, 6)
    n2 = torch.randn(1, 4, 6)

    # Uncached reference outputs for two consecutive requests with different prompts.
    with torch.no_grad():
        ref_out_1 = pipe.diffuse(
            latents.clone(),
            timesteps,
            p1,
            n1,
            boundary_timestep=900.0,
        )
        ref_out_2 = pipe.diffuse(
            latents.clone(),
            timesteps,
            p2,
            n2,
            boundary_timestep=900.0,
        )
    assert not torch.allclose(ref_out_1, ref_out_2)

    monkeypatch.setenv(wan_cross_kv_cache.WAN_CACHE_CROSS_ATTN_KV_ENV, "1")
    wan_cross_kv_cache.patch_wan_cross_attn_kv_cache()

    for k in fake.counts:
        fake.counts[k] = 0

    observed: list[tuple[int, int, int]] = []

    def _on_step(step_idx: int, current_model: Any) -> None:
        del current_model
        observed.append(
            (step_idx, _cached_entries_count(t1), _cached_entries_count(t2))
        )

    # Request 1: steps 0..2 use t1 (cache hits on steps 1..2); steps 3..5 switch to
    # t2 and immediately clear t1; diffuse() exit clears both t1 and t2.
    with torch.no_grad():
        cached_out_1 = pipe.diffuse(
            latents.clone(),
            timesteps,
            p1,
            n1,
            boundary_timestep=900.0,
            on_step=_on_step,
        )

    assert torch.equal(cached_out_1, ref_out_1)
    # 2 CFG branches * 2 experts = 4 precomputations across 6 steps (12 forwards).
    assert fake.counts["text_embedder"] == 4
    assert fake.counts["to_k"] == 4
    assert fake.counts["to_v"] == 4
    # While t1 runs: (2, 0). Once t2 starts at step 3: t1 is cleared -> (0, 2).
    assert observed == [
        (0, 2, 0),
        (1, 2, 0),
        (2, 2, 0),
        (3, 0, 2),
        (4, 0, 2),
        (5, 0, 2),
    ]
    # Zero cached tensors remain after diffuse() exits (before vae.decode / next req).
    assert _cached_entries_count(t1) == 0
    assert _cached_entries_count(t2) == 0

    # Request 2 with different prompts must not reuse stale tensors and must clear.
    for k in fake.counts:
        fake.counts[k] = 0
    with torch.no_grad():
        cached_out_2 = pipe.diffuse(
            latents.clone(),
            timesteps,
            p2,
            n2,
            boundary_timestep=900.0,
        )

    assert torch.equal(cached_out_2, ref_out_2)
    assert fake.counts["text_embedder"] == 4
    assert fake.counts["to_k"] == 4
    assert fake.counts["to_v"] == 4
    assert _cached_entries_count(t1) == 0
    assert _cached_entries_count(t2) == 0


def test_wan22_i2v_clears_cache_on_diffuse_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _build_fake_wan_modules(monkeypatch)
    t1 = fake.WanTransformer3DModel()
    t2 = fake.WanTransformer3DModel()
    pipe = fake.Wan22I2VPipeline(transformer=t1, transformer_2=t2)

    monkeypatch.setenv(wan_cross_kv_cache.WAN_CACHE_CROSS_ATTN_KV_ENV, "1")
    wan_cross_kv_cache.patch_wan_cross_attn_kv_cache()

    latents = torch.randn(1, 5, 8)
    timesteps = torch.tensor([1000.0, 950.0, 850.0])
    prompt_embeds = torch.randn(1, 4, 6)

    with pytest.raises(RuntimeError, match="boom during denoise"), torch.no_grad():
        pipe.diffuse(
            latents,
            timesteps,
            prompt_embeds,
            boundary_timestep=900.0,
            raise_on_step=2,
        )

    assert _cached_entries_count(t1) == 0
    assert _cached_entries_count(t2) == 0


def test_no_double_wrapping_on_subclasses_and_reapply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _build_fake_wan_modules(monkeypatch)
    monkeypatch.setenv(wan_cross_kv_cache.WAN_CACHE_CROSS_ATTN_KV_ENV, "1")

    wan_cross_kv_cache.patch_wan_cross_attn_kv_cache()

    p22_diffuse = fake.Wan22Pipeline.diffuse
    p22_predict = fake.Wan22Pipeline.predict_noise
    i2v_diffuse = fake.Wan22I2VPipeline.diffuse
    i2v_predict = fake.Wan22I2VPipeline.predict_noise
    vace_diffuse = fake.Wan22VACEPipeline.diffuse

    # Subclasses that do not override diffuse/predict_noise inherit the patched
    # method directly without getting re-wrapped in their own __dict__.
    assert "diffuse" not in fake.WanT2VDMD2Pipeline.__dict__
    assert "predict_noise" not in fake.WanT2VDMD2Pipeline.__dict__
    assert fake.WanT2VDMD2Pipeline.diffuse is p22_diffuse
    assert fake.WanT2VDMD2Pipeline.predict_noise is p22_predict

    assert "diffuse" not in fake.WanI2VDMD2Pipeline.__dict__
    assert "predict_noise" not in fake.WanI2VDMD2Pipeline.__dict__
    assert fake.WanI2VDMD2Pipeline.diffuse is i2v_diffuse
    assert fake.WanI2VDMD2Pipeline.predict_noise is i2v_predict

    # VACE overrides diffuse (patched once) and inherits predict_noise (shared).
    assert "diffuse" in fake.Wan22VACEPipeline.__dict__
    assert "predict_noise" not in fake.Wan22VACEPipeline.__dict__
    assert fake.Wan22VACEPipeline.predict_noise is p22_predict

    # Re-applying patch_wan_cross_attn_kv_cache() is strictly idempotent.
    wan_cross_kv_cache.patch_wan_cross_attn_kv_cache()
    assert fake.Wan22Pipeline.diffuse is p22_diffuse
    assert fake.Wan22Pipeline.predict_noise is p22_predict
    assert fake.Wan22I2VPipeline.diffuse is i2v_diffuse
    assert fake.Wan22I2VPipeline.predict_noise is i2v_predict
    assert fake.Wan22VACEPipeline.diffuse is vace_diffuse

    # Also verify a distinct WanImageToVideoPipeline class is wrapped once.
    class SeparateWanI2VPipeline(fake.Wan22Pipeline):
        def diffuse(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            return fake.Wan22Pipeline.diffuse(self, *args, **kwargs)

    monkeypatch.setattr(
        sys.modules["vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_i2v"],
        "WanImageToVideoPipeline",
        SeparateWanI2VPipeline,
    )
    wan_cross_kv_cache.patch_wan_cross_attn_kv_cache()
    sep_diffuse = SeparateWanI2VPipeline.diffuse
    assert getattr(sep_diffuse, wan_cross_kv_cache._PATCHED, False)
    assert "predict_noise" not in SeparateWanI2VPipeline.__dict__
    wan_cross_kv_cache.patch_wan_cross_attn_kv_cache()
    assert SeparateWanI2VPipeline.diffuse is sep_diffuse


def test_wan21_i2v_clip_add_k_proj_bypasses_cross_kv_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(1)
    fake = _build_fake_wan_modules(monkeypatch)
    t1 = fake.WanTransformer3DModel(
        text_dim=6, dim=8, image_dim=10, added_kv_proj_dim=8, text_len=4
    )
    pipe = fake.Wan22I2VPipeline(transformer=t1)

    latents = torch.randn(1, 5, 8)
    timesteps = torch.tensor([1000.0, 950.0, 900.0])
    prompt_embeds = torch.randn(1, 4, 6)
    image_embeds = torch.randn(1, 3, 10)

    with torch.no_grad():
        ref_out = pipe.diffuse(
            latents.clone(), timesteps, prompt_embeds, image_embeds=image_embeds
        )

    monkeypatch.setenv(wan_cross_kv_cache.WAN_CACHE_CROSS_ATTN_KV_ENV, "1")
    wan_cross_kv_cache.patch_wan_cross_attn_kv_cache()

    for k in fake.counts:
        fake.counts[k] = 0

    with torch.no_grad():
        out = pipe.diffuse(
            latents.clone(), timesteps, prompt_embeds, image_embeds=image_embeds
        )

    assert torch.equal(out, ref_out)
    assert _cached_entries_count(t1) == 0
    # Bypassed on every step: all projections run once per step (3 steps).
    assert fake.counts["text_embedder"] == 3
    assert fake.counts["to_k"] == 3
    assert fake.counts["to_v"] == 3
    assert fake.counts["add_k_proj"] == 3

    # Also verify WanCrossAttention with add_k_proj falls back safely even if a
    # cross-KV context is active and encoder_hidden_states_image=None is passed.
    for k in fake.counts:
        fake.counts[k] = 0
    with torch.no_grad():
        out_no_img = t1(latents.clone(), torch.tensor([900.0]), prompt_embeds)[0]
        wan_cross_kv_cache.clear_wan_cross_kv_cache(t1)
    assert out_no_img.shape == latents.shape
    assert fake.counts["add_k_proj"] == 1

    # Also verify encoder_hidden_states_img kwarg variant bypasses caching.
    raw_enc, raw_img = wan_cross_kv_cache._extract_transformer_inputs(
        (latents, torch.tensor([900.0]), prompt_embeds),
        {
            "encoder_hidden_states_image": None,
            "encoder_hidden_states_img": image_embeds,
        },
    )
    assert raw_enc is prompt_embeds
    assert raw_img is image_embeds


def _simple_model(calls: dict[str, int]) -> SimpleNamespace:
    class _CountingLinear(nn.Linear):
        def __init__(self, in_f: int, out_f: int, key: str) -> None:
            super().__init__(in_f, out_f)
            self._key = key

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            calls[self._key] = calls.get(self._key, 0) + 1
            return super().forward(x)

    attn2 = SimpleNamespace(
        add_k_proj=None,
        num_heads=2,
        head_dim=4,
        to_k=_CountingLinear(8, 8, "k"),
        to_v=_CountingLinear(8, 8, "v"),
        norm_k=nn.Identity(),
    )
    return SimpleNamespace(
        condition_embedder=SimpleNamespace(
            text_embedder=_CountingLinear(6, 8, "embed")
        ),
        blocks=[SimpleNamespace(attn2=attn2)],
        start_layer=0,
        end_layer=1,
    )


@torch.no_grad()
def test_dead_entry_is_purged_and_reused_id_misses() -> None:
    calls: dict[str, int] = {}
    model = _simple_model(calls)
    t_old = torch.randn(1, 4, 6)
    old_key = id(t_old)
    wan_cross_kv_cache._get_or_compute_entry(model, t_old)
    cache = getattr(model, wan_cross_kv_cache._CACHE_ATTR)
    assert old_key in cache

    # Simulate CPython handing the freed tensor's id() to a new tensor: keep the
    # stale entry under the new tensor's key but pointing at a dead weakref.
    t_new = torch.randn(1, 4, 6)
    stale = cache.pop(old_key)
    del t_old
    assert stale.ref() is None
    cache[id(t_new)] = stale

    entry = wan_cross_kv_cache._get_or_compute_entry(model, t_new)
    assert entry is not stale
    assert entry.ref() is t_new
    assert calls == {"embed": 2, "k": 2, "v": 2}
    assert list(cache) == [id(t_new)]


@torch.no_grad()
def test_fresh_tensor_every_step_bypasses_after_dead_streak() -> None:
    # CFG batching passes torch.cat([pos, neg]) every step: after two
    # consecutive dead-weakref evictions, the cache auto-bypasses for the
    # rest of the request so per-step TPU flushes stop, and clears cleanly.
    calls: dict[str, int] = {}
    model = _simple_model(calls)
    pos = torch.randn(1, 4, 6)
    neg = torch.randn(1, 4, 6)
    results = []
    for _ in range(5):
        batched = torch.cat([pos, neg])
        results.append(wan_cross_kv_cache._get_or_compute_entry(model, batched))
        del batched
    # Step 0 computes (streak=0), step 1 sees 1 dead weakref and computes
    # (streak=1), step 2 hits streak=2 -> clears cache and bypasses steps 2..4.
    assert results[0] is not None
    assert results[1] is not None
    assert results[2:] == [None, None, None]
    assert calls == {"embed": 2, "k": 2, "v": 2}
    assert len(getattr(model, wan_cross_kv_cache._CACHE_ATTR)) == 0

    # Clearing on diffuse() exit resets the bypass for the next request.
    wan_cross_kv_cache.clear_wan_cross_kv_cache(model)
    e = wan_cross_kv_cache._get_or_compute_entry(model, pos)
    assert e is not None
    assert calls == {"embed": 3, "k": 3, "v": 3}


def test_tp_sharded_model_bypasses_cross_kv_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _build_fake_wan_modules(monkeypatch)
    t_tp = fake.WanTransformer3DModel()
    t_tp.blocks[0].attn2.to_k.tp_size = 4
    assert wan_cross_kv_cache._is_tp_sharded(t_tp) is True

    class DistributedRMSNorm(nn.Identity):
        pass

    t_dist_norm = fake.WanTransformer3DModel()
    t_dist_norm.blocks[0].attn2.norm_k = DistributedRMSNorm()
    assert wan_cross_kv_cache._is_tp_sharded(t_dist_norm) is True

    monkeypatch.setenv(wan_cross_kv_cache.WAN_CACHE_CROSS_ATTN_KV_ENV, "1")
    wan_cross_kv_cache.patch_wan_cross_attn_kv_cache()
    hs = torch.randn(1, 5, 8)
    ts = torch.tensor([1000.0])
    enc = torch.randn(1, 4, 6)
    with torch.no_grad():
        t_tp(hs, ts, enc)
        t_tp(hs, ts, enc)
    # Bypassed completely: nothing cached, stock forward ran both times.
    assert _cached_entries_count(t_tp) == 0
    assert fake.counts["text_embedder"] == 2
    assert fake.counts["to_k"] == 2


def test_flag_off_leaves_classes_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _build_fake_wan_modules(monkeypatch)
    monkeypatch.delenv(wan_cross_kv_cache.WAN_CACHE_CROSS_ATTN_KV_ENV, raising=False)
    before = (
        fake.WanTransformer3DModel.forward,
        fake.WanTransformer3DModel.load_weights,
        fake.WanCrossAttention.forward,
        fake.Wan22Pipeline.diffuse,
        fake.Wan22Pipeline.predict_noise,
        fake.Wan22I2VPipeline.diffuse,
    )
    wan_cross_kv_cache.patch_wan_cross_attn_kv_cache()
    after = (
        fake.WanTransformer3DModel.forward,
        fake.WanTransformer3DModel.load_weights,
        fake.WanCrossAttention.forward,
        fake.Wan22Pipeline.diffuse,
        fake.Wan22Pipeline.predict_noise,
        fake.Wan22I2VPipeline.diffuse,
    )
    assert before == after


def test_t2v_sequential_cfg_exact_and_two_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(2)
    fake = _build_fake_wan_modules(monkeypatch)
    t1 = fake.WanTransformer3DModel()
    pipe = fake.Wan22Pipeline(transformer=t1)
    latents = torch.randn(2, 5, 8)
    timesteps = torch.tensor([1000.0, 900.0, 800.0, 700.0])
    pos = torch.randn(2, 4, 6)
    neg = torch.randn(2, 4, 6)
    with torch.no_grad():
        ref = pipe.diffuse(latents.clone(), timesteps, pos, neg)

    monkeypatch.setenv(wan_cross_kv_cache.WAN_CACHE_CROSS_ATTN_KV_ENV, "1")
    wan_cross_kv_cache.patch_wan_cross_attn_kv_cache()
    for k in fake.counts:
        fake.counts[k] = 0
    seen: list[int] = []
    with torch.no_grad():
        out = pipe.diffuse(
            latents.clone(),
            timesteps,
            pos,
            neg,
            on_step=lambda i, m: seen.append(_cached_entries_count(m)),
        )
    assert torch.equal(out, ref)
    assert seen == [2, 2, 2, 2]
    # One precompute per CFG branch across 4 steps (8 forwards).
    assert fake.counts["text_embedder"] == 2
    assert fake.counts["to_k"] == 2
    assert fake.counts["to_v"] == 2
    assert _cached_entries_count(t1) == 0


def test_subclass_and_compiling_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(3)
    fake = _build_fake_wan_modules(monkeypatch)

    class FakeVACETransformer(fake.WanTransformer3DModel):
        pass

    monkeypatch.setenv(wan_cross_kv_cache.WAN_CACHE_CROSS_ATTN_KV_ENV, "1")
    wan_cross_kv_cache.patch_wan_cross_attn_kv_cache()

    latents = torch.randn(1, 5, 8)
    t = torch.tensor([900.0])
    enc = torch.randn(1, 4, 6)

    vace = FakeVACETransformer()
    with torch.no_grad():
        vace(latents, t, enc)
    assert _cached_entries_count(vace) == 0

    base = fake.WanTransformer3DModel()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with torch.no_grad():
        base(latents, t, enc)
    assert _cached_entries_count(base) == 0


def test_upstream_signatures_match_patch_assumptions() -> None:
    """Pin the vLLM-Omni signatures the patch re-implements or indexes into."""
    pytest.importorskip("vllm_omni")
    import inspect

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanCrossAttention,
        WanTimeTextImageEmbedding,
        WanTransformer3DModel,
    )

    def _params(fn: Any) -> list[str]:
        return list(inspect.signature(fn).parameters)

    # _extract_transformer_inputs reads args[2] / args[3].
    assert _params(WanTransformer3DModel.forward)[:5] == [
        "self",
        "hidden_states",
        "timestep",
        "encoder_hidden_states",
        "encoder_hidden_states_image",
    ]
    assert _params(WanTimeTextImageEmbedding.forward) == [
        "self",
        "timestep",
        "encoder_hidden_states",
        "encoder_hidden_states_image",
        "timestep_seq_len",
    ]
    assert _params(WanCrossAttention.forward) == [
        "self",
        "hidden_states",
        "encoder_hidden_states",
        "attn_metadata",
    ]
