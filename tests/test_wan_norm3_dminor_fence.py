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
"""Unit tests for opt-in WanTransformerBlock.norm3 D-minor layout fence."""

from __future__ import annotations

import sys
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn as nn


class _FakeAdaLayerNorm(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(
        self,
        x: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
    ) -> torch.Tensor:
        return self.proj(x) * (1 + scale) + shift


class _FakeWanTransformerBlock(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.norm1 = _FakeAdaLayerNorm(dim)
        self.norm3 = _FakeAdaLayerNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
    ) -> torch.Tensor:
        h = self.norm1(x, scale, shift)
        return self.norm3(h, scale, shift)


def _install_fake_wan_block(monkeypatch: pytest.MonkeyPatch):
    wan_mod = types.ModuleType("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer")
    wan_mod.WanTransformerBlock = _FakeWanTransformerBlock  # type: ignore[attr-defined]
    for name, mod in [
        ("vllm_omni", types.ModuleType("vllm_omni")),
        ("vllm_omni.diffusion", types.ModuleType("vllm_omni.diffusion")),
        ("vllm_omni.diffusion.models", types.ModuleType("vllm_omni.diffusion.models")),
        (
            "vllm_omni.diffusion.models.wan2_2",
            types.ModuleType("vllm_omni.diffusion.models.wan2_2"),
        ),
        ("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer", wan_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)
    return _FakeWanTransformerBlock


@jax.jit
def _jit_pin_dminor(x: jax.Array) -> jax.Array:
    from vllm_omni_torchtpu import patches

    return patches._wan_pin_dminor_jax(x)


def test_wan_pin_dminor_jax_cpu_parity() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 8, 16, dtype=torch.bfloat16)
    x_jax = jax.device_put(
        jnp.asarray(x.float().numpy(), dtype=jnp.bfloat16),
        jax.local_devices(backend="cpu")[0],
    )
    lowered = _jit_pin_dminor.lower(x_jax).as_text()
    assert "LayoutConstraint" in lowered
    assert '"{2,1,0}"' in lowered
    out_jax = _jit_pin_dminor(x_jax)
    out = torch.from_numpy(np.asarray(out_jax, dtype=np.float32)).to(torch.bfloat16)
    assert torch.equal(out, x)


def test_wan_norm3_dminor_fence_default_off_and_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni_torchtpu import patches

    blk_cls = _install_fake_wan_block(monkeypatch)
    orig_blk_fwd = blk_cls.forward

    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_NORM3_DMINOR_FENCE", raising=False)
    patches._patch_wan_norm3_dminor_fence()
    assert blk_cls.forward is orig_blk_fwd

    torch.manual_seed(1)
    blk = blk_cls(dim=16).to(torch.bfloat16)
    x = torch.randn(1, 12, 16, dtype=torch.bfloat16)
    scale = torch.randn(1, 1, 16, dtype=torch.bfloat16)
    shift = torch.randn(1, 1, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        ref = blk(x, scale, shift)

    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_NORM3_DMINOR_FENCE", "1")
    patches._patch_wan_norm3_dminor_fence()
    patched_fwd = blk_cls.forward
    assert getattr(patched_fwd, patches._WAN_NORM3_DMINOR_FENCE_PATCHED, False)
    patches._patch_wan_norm3_dminor_fence()
    assert blk_cls.forward is patched_fwd

    with torch.no_grad():
        got = blk(x, scale, shift)

    assert torch.equal(got, ref)
    assert getattr(blk.norm3.forward, patches._WAN_NORM3_DMINOR_FENCED, False)
    assert not getattr(blk.norm1.forward, patches._WAN_NORM3_DMINOR_FENCED, False)


def test_wan_norm3_dminor_fence_routing_calls_pin_and_barrier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni_torchtpu import patches

    blk_cls = _install_fake_wan_block(monkeypatch)
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_NORM3_DMINOR_FENCE", "1")
    patches._patch_wan_norm3_dminor_fence()

    events: list[tuple[str, int]] = []

    class _FakeTpuTensor:
        def __init__(self, ndim: int) -> None:
            self.device = types.SimpleNamespace(type="tpu")
            self.ndim = ndim

    def _fake_pin_op():
        def _pin(t):
            events.append(("pin", t.ndim))
            return t

        return _pin

    def _fake_barrier_op():
        def _bar(t):
            events.append(("barrier", t.ndim))
            return t

        return _bar

    monkeypatch.setattr(patches, "_wan_pin_dminor_op", _fake_pin_op)
    monkeypatch.setattr(patches, "_optimization_barrier_op", _fake_barrier_op)

    blk = blk_cls(dim=16)
    blk.norm1.forward = lambda t, s, sh: t  # type: ignore[assignment]
    blk.norm3.forward = lambda t, s, sh: t  # type: ignore[assignment]

    blk(_FakeTpuTensor(3), None, None)
    assert events == [("pin", 3), ("barrier", 3)]

    events.clear()
    blk(_FakeTpuTensor(2), None, None)
    assert events == [("barrier", 2)]
