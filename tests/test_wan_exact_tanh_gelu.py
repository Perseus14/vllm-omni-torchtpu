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
"""Unit tests for opt-in exact FP32 lax.tanh GELU in ColumnParallelGELU."""

from __future__ import annotations

import sys
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


class _FakeColumnParallelGELU(nn.Module):
    def __init__(self, dim_in: int = 8, dim_out: int = 16, approximate: str = "tanh"):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out)
        self.approximate = approximate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj(x), approximate=self.approximate)


def _install_fake_wan_gelu(monkeypatch: pytest.MonkeyPatch):
    wan_mod = types.ModuleType("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer")
    wan_mod.ColumnParallelGELU = _FakeColumnParallelGELU  # type: ignore[attr-defined]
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
    return _FakeColumnParallelGELU


def test_wan_exact_tanh_gelu_jax_parity_and_stablehlo() -> None:
    from vllm_omni_torchtpu import patches

    torch.manual_seed(0)
    x_f32 = torch.cat(
        [
            torch.randn(16384, dtype=torch.float32) * 3.0,
            torch.linspace(-15.0, 15.0, 16384, dtype=torch.float32),
        ]
    )
    x_bf16 = x_f32.to(torch.bfloat16)

    # FP32 input parity vs PyTorch F.gelu(..., approximate="tanh")
    ref_f32 = F.gelu(x_f32, approximate="tanh").numpy()
    got_f32 = np.asarray(patches._wan_exact_tanh_gelu_jax(jnp.asarray(x_f32.numpy())))
    assert got_f32.dtype == np.float32
    assert float(np.max(np.abs(got_f32 - ref_f32))) <= 1e-6

    # BF16 input parity (FP32 internal math, BF16 output)
    ref_bf16 = F.gelu(x_bf16.float(), approximate="tanh").to(torch.bfloat16)
    jax_in_bf16 = jnp.asarray(x_bf16.float().numpy(), dtype=jnp.bfloat16)
    jax_out_bf16 = patches._wan_exact_tanh_gelu_jax(jax_in_bf16)
    assert jax_out_bf16.dtype == jnp.bfloat16
    got_bf16 = torch.from_numpy(np.asarray(jax_out_bf16, dtype=np.float32)).to(
        torch.bfloat16
    )
    diff_bf16 = (got_bf16.float() - ref_bf16.float()).abs()
    assert diff_bf16.max().item() <= 1e-5
    assert diff_bf16.mean().item() <= 1e-7
    # Non-saturated region (x >= -2.5) is >=99.9% bit-exact in BF16.
    non_sat = x_bf16 >= -2.5
    assert (got_bf16[non_sat] == ref_bf16[non_sat]).float().mean().item() >= 0.999

    # StableHLO check: emits stablehlo.tanh (not exp/divide) with f32 constants.
    lowered = jax.jit(patches._wan_exact_tanh_gelu_jax).lower(jax_in_bf16).as_text()
    assert "stablehlo.tanh" in lowered
    assert "stablehlo.exponential" not in lowered
    assert "stablehlo.divide" not in lowered
    assert "f64" not in lowered


def test_wan_ffn_gelu_fence_default_off_and_opt_in_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni_torchtpu import patches

    gelu_cls = _install_fake_wan_gelu(monkeypatch)
    fenced_calls: list[torch.Tensor] = []
    exact_op_calls: list[torch.Tensor] = []

    monkeypatch.setattr(
        patches,
        "_optimization_barrier_op",
        lambda: lambda t: fenced_calls.append(t) or t,
    )
    monkeypatch.setattr(
        patches,
        "_wan_exact_tanh_gelu_op",
        lambda: lambda y: exact_op_calls.append(y) or F.gelu(y, approximate="tanh"),
    )

    torch.manual_seed(0)
    ffn = gelu_cls(8, 16, approximate="tanh").to(torch.bfloat16)
    x = torch.randn(3, 8, dtype=torch.bfloat16)
    want = F.gelu(ffn.proj(x), approximate="tanh")

    # Default OFF: never touches _wan_exact_tanh_gelu_op.
    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_EXACT_TANH_GELU", raising=False)
    patches._patch_wan_ffn_gelu_fence()
    out_off = ffn(x)
    assert torch.equal(out_off, want)
    assert len(fenced_calls) == 1
    assert len(exact_op_calls) == 0

    # Opt-in ON: CPU tensors still take fallback (TPU-only dispatch).
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_EXACT_TANH_GELU", "1")
    patches._patch_wan_ffn_gelu_fence()
    out_cpu = ffn(x)
    assert torch.equal(out_cpu, want)
    assert len(fenced_calls) == 2
    assert len(exact_op_calls) == 0

    # Simulate TPU tensor dispatch + non-tanh approximate fallback.
    class _FakeTpuTensor:
        def __init__(self, real: torch.Tensor) -> None:
            self._real = real
            self.device = types.SimpleNamespace(type="tpu")

    orig_proj_fwd = ffn.proj.forward
    monkeypatch.setattr(
        ffn.proj, "forward", lambda t: orig_proj_fwd(getattr(t, "_real", t))
    )
    out_tpu = ffn(_FakeTpuTensor(x))  # type: ignore[arg-type]
    assert torch.equal(out_tpu, want)
    assert len(fenced_calls) == 3
    assert len(exact_op_calls) == 1

    # Non-tanh approximate falls back to orig_forward cleanly.
    ffn.approximate = "none"
    patches._patch_wan_ffn_gelu_fence()
    out_none = ffn(_FakeTpuTensor(x))  # type: ignore[arg-type]
    assert torch.equal(out_none, F.gelu(orig_proj_fwd(x), approximate="none"))
    assert len(exact_op_calls) == 1
