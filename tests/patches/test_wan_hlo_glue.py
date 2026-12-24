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
"""CPU unit tests for wan_hlo_glue.

The vllm-omni pieces the patch touches are replaced with small fakes that
mirror vllm-omni 0.34.0: ``WanTransformer3DModel.forward`` (RoPE cache that
never sets ``_cached_rope_resolution``, patch_embedding, ``_sp_shard_point``)
and ``SequenceParallelSplitHook._shard_with_auto_pad`` (no-pad path =
``x.chunk(sp_world_size, dim)[sp_rank]``). The patch is installed through
``patch_wan_hlo_glue`` and exercised end to end; references are computed from
the unpatched conv and ``torch.chunk``, independent of the module.
"""

from __future__ import annotations

import dataclasses
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from vllm_omni_torchtpu.patches import wan_hlo_glue

_HOOK_NAME = "sp_input---_sp_shard_point"
_FRAMES, _H, _W = 21, 12, 16
_TPF = (_H // 2) * (_W // 2)  # 48 tokens per frame; 1008 tokens total.


@dataclasses.dataclass
class _FakeSPInput:
    split_dim: int
    expected_dims: int | None = None
    split_output: bool = False
    auto_pad: bool = False
    shard_group: str | None = None


class _FakeRegistry:
    def __init__(self, hooks: dict[str, Any]) -> None:
        self._hooks = hooks

    def get_hook(self, name: str) -> Any:
        return self._hooks.get(name)


def _install_fakes(monkeypatch: pytest.MonkeyPatch, world: int) -> SimpleNamespace:
    state = SimpleNamespace(world=world, rank=0)

    ps = ModuleType("vllm_omni.diffusion.distributed.parallel_state")
    ps.get_sequence_parallel_world_size = lambda: state.world  # type: ignore[attr-defined]
    ps.get_sequence_parallel_rank = lambda: state.rank  # type: ignore[attr-defined]
    fc = ModuleType("vllm_omni.diffusion.forward_context")
    fc.is_forward_context_available = lambda: True  # type: ignore[attr-defined]
    plan = ModuleType("vllm_omni.diffusion.distributed.sp_plan")
    plan.SequenceParallelInput = _FakeSPInput  # type: ignore[attr-defined]

    class SequenceParallelSplitHook:
        def __init__(self, metadata: dict[int, _FakeSPInput]) -> None:
            self.metadata = metadata

        def _shard_with_auto_pad(
            self, x: torch.Tensor, dim: int, shard_group: str | None
        ) -> torch.Tensor:
            if state.world == 1:
                return x
            return x.chunk(state.world, dim=dim)[state.rank]

        def post_forward(self, module: nn.Module, output: torch.Tensor) -> Any:
            spec = self.metadata[0]
            if not spec.auto_pad:
                return output.chunk(state.world, dim=spec.split_dim)[state.rank]
            return self._shard_with_auto_pad(output, spec.split_dim, spec.shard_group)

    sp = ModuleType("vllm_omni.diffusion.hooks.sequence_parallel")
    sp.SequenceParallelSplitHook = SequenceParallelSplitHook  # type: ignore[attr-defined]
    sp._SP_INPUT_HOOK_TEMPLATE = "sp_input---{}"  # type: ignore[attr-defined]
    hooks_pkg = ModuleType("vllm_omni.diffusion.hooks")
    hooks_pkg.sequence_parallel = sp  # type: ignore[attr-defined]

    class WanTransformer3DModel(nn.Module):
        """Mirrors the parts of 0.34.0 WanTransformer3DModel.forward we patch."""

        def __init__(self, conv: nn.Module, spec: _FakeSPInput | None) -> None:
            super().__init__()
            self.config = SimpleNamespace(patch_size=(1, 2, 2))
            self.patch_embedding = conv
            self._sp_shard_point = nn.Identity()
            self._cached_rope_emb: Any = None
            self._cached_rope_resolution: Any = None
            self.rope_calls = 0
            self.skip_shard_hook = False
            if spec is not None:
                self._sp_shard_point._hook_registry = _FakeRegistry(
                    {_HOOK_NAME: SequenceParallelSplitHook({0: spec})}
                )

        def rope(self, hs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            self.rope_calls += 1
            n = hs.shape[2] * (hs.shape[3] // 2) * (hs.shape[4] // 2)
            return torch.ones(1, n, 1, 4), torch.zeros(1, n, 1, 4)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            _, _, f, h, w = hidden_states.shape
            p_t, p_h, p_w = self.config.patch_size
            res = (f // p_t, h // p_h, w // p_w)
            if (
                self._cached_rope_resolution == res
                and self._cached_rope_emb is not None
            ):
                pass
            else:
                cos, sin = self.rope(hidden_states)
                self._cached_rope_emb = (
                    cos.to(hidden_states.dtype),
                    sin.to(hidden_states.dtype),
                )
            out = self.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
            out = self._sp_shard_point(out)
            registry = getattr(self._sp_shard_point, "_hook_registry", None)
            if registry is not None and not self.skip_shard_hook:
                out = registry.get_hook(_HOOK_NAME).post_forward(
                    self._sp_shard_point, out
                )
            return out

        def load_weights(self, weights: Any) -> set[str]:
            return set()

    tr = ModuleType("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer")
    tr.WanTransformer3DModel = WanTransformer3DModel  # type: ignore[attr-defined]

    class Wan22Pipeline:
        def __init__(self, transformer: Any, transformer_2: Any = None) -> None:
            self.transformer = transformer
            self.transformer_2 = transformer_2

        def diffuse(self, x: torch.Tensor) -> torch.Tensor:
            return self.transformer(x)

    pl = ModuleType("vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2")
    pl.Wan22Pipeline = Wan22Pipeline  # type: ignore[attr-defined]

    for mod in (ps, fc, plan, sp, hooks_pkg, tr, pl):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    # CPU stands in for TPU; every other eligibility check still runs.
    orig_can_slice = wan_hlo_glue._can_slice_patch_embed_frames
    monkeypatch.setattr(
        wan_hlo_glue,
        "_can_slice_patch_embed_frames",
        lambda conv, x, require_tpu=True: orig_can_slice(conv, x, require_tpu=False),
    )
    state.Model = WanTransformer3DModel
    state.Pipeline = Wan22Pipeline
    state.SplitHook = SequenceParallelSplitHook
    return state


def _make_conv() -> nn.Conv3d:
    torch.manual_seed(0)
    return nn.Conv3d(16, 32, kernel_size=(1, 2, 2), stride=(1, 2, 2)).to(torch.bfloat16)


def _spy_frames(conv: nn.Conv3d) -> list[int]:
    seen: list[int] = []
    orig = conv.forward

    def spy(x: torch.Tensor) -> torch.Tensor:
        seen.append(x.shape[2])
        return orig(x)

    conv.forward = spy  # type: ignore[method-assign]
    return seen


_AUTO_PAD_SPEC = _FakeSPInput(
    split_dim=1, expected_dims=3, split_output=True, auto_pad=True
)


def test_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, raising=False)
    assert not wan_hlo_glue.wan_hlo_glue_enabled()
    state = _install_fakes(monkeypatch, world=4)
    forward, diffuse = state.Model.forward, state.Pipeline.diffuse
    shard = state.SplitHook._shard_with_auto_pad
    wan_hlo_glue.patch_wan_hlo_glue()
    assert state.Model.forward is forward
    assert state.Pipeline.diffuse is diffuse
    assert state.SplitHook._shard_with_auto_pad is shard


@pytest.mark.parametrize("world", [2, 4, 8])
def test_sharded_patch_embedding_end_to_end(
    monkeypatch: pytest.MonkeyPatch, world: int
) -> None:
    monkeypatch.setenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, "1")
    state = _install_fakes(monkeypatch, world=world)
    conv = _make_conv().eval()
    x = torch.randn(1, 16, _FRAMES, _H, _W, dtype=torch.bfloat16)
    with torch.no_grad():
        ref = conv(x).flatten(2).transpose(1, 2).chunk(world, dim=1)
    seen = _spy_frames(conv)
    model = state.Model(conv, _AUTO_PAD_SPEC).eval()
    wan_hlo_glue.patch_wan_hlo_glue()

    shard_len = _FRAMES * _TPF // world
    for rank in range(world):
        state.rank = rank
        seen.clear()
        with torch.no_grad():
            out = model(x)
        assert torch.equal(out, ref[rank]), rank
        # Only the frames overlapping [rank * L, (rank + 1) * L) are convolved.
        f0 = rank * shard_len // _TPF
        f1 = -(-(rank + 1) * shard_len // _TPF)
        assert seen == [f1 - f0], (rank, seen)
        assert f1 - f0 < _FRAMES
        assert wan_hlo_glue._PENDING_PATCH_EMBED.get() is None
        assert wan_hlo_glue._DEFER_MODEL.get() is None


def test_uneven_tokens_fall_back_to_full_conv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, "1")
    state = _install_fakes(monkeypatch, world=5)  # 1008 % 5 != 0
    conv = _make_conv().eval()
    seen = _spy_frames(conv)
    model = state.Model(conv, _AUTO_PAD_SPEC).eval()
    wan_hlo_glue.patch_wan_hlo_glue()
    with torch.no_grad():
        model(torch.randn(1, 16, _FRAMES, _H, _W, dtype=torch.bfloat16))
    assert seen == [_FRAMES]


@pytest.mark.parametrize(
    "spec",
    [
        dataclasses.replace(_AUTO_PAD_SPEC, auto_pad=False),
        dataclasses.replace(_AUTO_PAD_SPEC, shard_group="video"),
        dataclasses.replace(_AUTO_PAD_SPEC, split_dim=2),
        None,  # SP hooks not applied.
    ],
)
def test_declines_unless_shard_point_reaches_hook(
    monkeypatch: pytest.MonkeyPatch, spec: _FakeSPInput | None
) -> None:
    monkeypatch.setenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, "1")
    state = _install_fakes(monkeypatch, world=4)
    conv = _make_conv().eval()
    seen = _spy_frames(conv)
    model = state.Model(conv, spec).eval()
    model.skip_shard_hook = True  # Output is irrelevant; only deferral is checked.
    wan_hlo_glue.patch_wan_hlo_glue()
    with torch.no_grad():
        model(torch.randn(1, 16, _FRAMES, _H, _W, dtype=torch.bfloat16))
    assert seen == [_FRAMES]


def test_unconsumed_placeholder_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, "1")
    state = _install_fakes(monkeypatch, world=4)
    model = state.Model(_make_conv(), _AUTO_PAD_SPEC).eval()
    model.skip_shard_hook = True
    wan_hlo_glue.patch_wan_hlo_glue()
    with torch.no_grad(), pytest.raises(RuntimeError, match="never consumed"):
        model(torch.randn(1, 16, _FRAMES, _H, _W, dtype=torch.bfloat16))
    assert wan_hlo_glue._PENDING_PATCH_EMBED.get() is None
    assert wan_hlo_glue._DEFER_MODEL.get() is None


def test_rope_cache_keying_and_invalidation(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _install_fakes(monkeypatch, world=1)
    conv = _make_conv().float().eval()
    x = torch.randn(1, 16, 3, 4, 4)

    # Baseline: the 0.34.0 forward misses its cache on every call.
    base = state.Model(conv, None).eval()
    for _ in range(3):
        base(x)
    assert base.rope_calls == 3

    monkeypatch.setenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, "1")
    wan_hlo_glue.patch_wan_hlo_glue()
    model = state.Model(conv, None).eval()
    with torch.no_grad():
        for _ in range(3):
            model(x)
        assert model.rope_calls == 1
        assert model._cached_rope_resolution == (3, 2, 2)

        model(torch.randn(1, 16, 5, 4, 4))  # New resolution.
        assert model.rope_calls == 2
        model(torch.randn(1, 16, 5, 4, 4))
        assert model.rope_calls == 2

        model.patch_embedding = model.patch_embedding.to(torch.bfloat16)
        model(torch.randn(1, 16, 5, 4, 4, dtype=torch.bfloat16))  # New dtype.
        assert model.rope_calls == 3
        assert model._cached_rope_emb[0].dtype == torch.bfloat16

        model.load_weights([])
        assert model._cached_rope_resolution is None
        assert model._cached_rope_emb is None
        assert model._tpu_rope_cache_meta is None

        pipe = state.Pipeline(model, None)
        pipe.diffuse(torch.randn(1, 16, 5, 4, 4, dtype=torch.bfloat16))
        assert model.rope_calls == 4
        assert model._cached_rope_emb is None  # Cleared after the request.

        # Training mode leaves upstream behaviour untouched.
        model.train()
        model(torch.randn(1, 16, 5, 4, 4, dtype=torch.bfloat16))
        model(torch.randn(1, 16, 5, 4, 4, dtype=torch.bfloat16))
        assert model.rope_calls == 6


def test_patch_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, "1")
    state = _install_fakes(monkeypatch, world=4)
    wan_hlo_glue.patch_wan_hlo_glue()
    forward, shard = state.Model.forward, state.SplitHook._shard_with_auto_pad
    wan_hlo_glue.patch_wan_hlo_glue()
    assert state.Model.forward is forward
    assert state.SplitHook._shard_with_auto_pad is shard
