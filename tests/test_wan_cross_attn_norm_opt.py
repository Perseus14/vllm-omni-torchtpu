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
"""Tests for opt-in WanCrossAttention.to_q fusion barriers and RMSNorm x*x."""

from __future__ import annotations

import sys
import types

import pytest
import torch
import torch.nn as nn


class _FakeRMSNorm(nn.Module):
    """Minimal CustomOp-like RMSNorm matching vllm_omni.diffusion.layers.norm."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        self._forward_method = self.forward_native

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self._forward_method(x, residual)

    def forward_native(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is not None:
            residual = residual + x
            x = residual
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        out = x * torch.rsqrt(variance + self.variance_epsilon)
        out = self.weight.to(torch.float32) * out
        out = out.to(input_dtype)
        return (out, residual) if residual is not None else out


class _FakeWanCrossAttention(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.norm_q = _FakeRMSNorm(dim)
        self.norm_k = _FakeRMSNorm(dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = self.norm_q(self.to_q(hidden_states))
        k = self.norm_k(self.to_k(encoder_hidden_states))
        v = self.to_v(encoder_hidden_states)
        return q, k, v


def _install_fake_vllm_omni(monkeypatch: pytest.MonkeyPatch):
    norm_mod = types.ModuleType("vllm_omni.diffusion.layers.norm")
    norm_mod.RMSNorm = _FakeRMSNorm  # type: ignore[attr-defined]
    wan_mod = types.ModuleType("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer")
    wan_mod.WanCrossAttention = _FakeWanCrossAttention  # type: ignore[attr-defined]
    for name, mod in [
        ("vllm_omni", types.ModuleType("vllm_omni")),
        ("vllm_omni.diffusion", types.ModuleType("vllm_omni.diffusion")),
        ("vllm_omni.diffusion.layers", types.ModuleType("vllm_omni.diffusion.layers")),
        ("vllm_omni.diffusion.layers.norm", norm_mod),
        ("vllm_omni.diffusion.models", types.ModuleType("vllm_omni.diffusion.models")),
        (
            "vllm_omni.diffusion.models.wan2_2",
            types.ModuleType("vllm_omni.diffusion.models.wan2_2"),
        ),
        ("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer", wan_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)
    return _FakeRMSNorm, _FakeWanCrossAttention


def test_wan_cross_attn_norm_opt_default_off_and_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni_torchtpu import patches

    rms_cls, attn_cls = _install_fake_vllm_omni(monkeypatch)
    orig_rms_fwd = rms_cls.forward
    orig_attn_fwd = attn_cls.forward

    # Default OFF leaves classes untouched.
    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_CROSS_ATTN_NORM_OPT", raising=False)
    patches._patch_wan_cross_attn_norm_opt()
    assert rms_cls.forward is orig_rms_fwd
    assert attn_cls.forward is orig_attn_fwd

    # Construct instance BEFORE patching (matches block 0 CustomOp bind order).
    torch.manual_seed(0)
    attn = attn_cls(dim=16).to(torch.bfloat16)
    x = torch.randn(1, 32, 16).to(torch.bfloat16)
    enc = torch.randn(1, 8, 16).to(torch.bfloat16)
    res = torch.randn(1, 32, 16).to(torch.bfloat16)
    with torch.no_grad():
        ref_q, ref_k, ref_v = attn(x, enc)
        ref_res_out, ref_res = attn.norm_q(x, residual=res)

    # Enable switch and verify patching + idempotency.
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_CROSS_ATTN_NORM_OPT", "1")
    patches._patch_wan_cross_attn_norm_opt()
    patched_rms_fwd = rms_cls.forward
    patched_attn_fwd = attn_cls.forward
    assert getattr(patched_rms_fwd, patches._WAN_CROSS_ATTN_NORM_OPT_PATCHED, False)
    assert getattr(patched_attn_fwd, patches._WAN_CROSS_ATTN_NORM_OPT_PATCHED, False)
    patches._patch_wan_cross_attn_norm_opt()
    assert rms_cls.forward is patched_rms_fwd
    assert attn_cls.forward is patched_attn_fwd

    with torch.no_grad():
        got_q, got_k, got_v = attn(x, enc)
        got_res_out, got_res = attn.norm_q(x, residual=res)

    # Exact bit-for-bit parity on CPU (x*x == x.pow(2) in IEEE-754 f32).
    assert torch.equal(got_q, ref_q)
    assert torch.equal(got_k, ref_k)
    assert torch.equal(got_v, ref_v)
    assert torch.equal(got_res_out, ref_res_out)
    assert torch.equal(got_res, ref_res)

    # Only to_q is fenced; to_k and to_v remain completely untouched.
    assert getattr(attn.to_q.forward, patches._WAN_CROSS_ATTN_TO_Q_FENCED, False)
    assert not getattr(attn.to_k.forward, patches._WAN_CROSS_ATTN_TO_Q_FENCED, False)
    assert not getattr(attn.to_v.forward, patches._WAN_CROSS_ATTN_TO_Q_FENCED, False)


def test_wan_cross_attn_norm_opt_barrier_can_be_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni_torchtpu import patches

    rms_cls, attn_cls = _install_fake_vllm_omni(monkeypatch)
    orig_rms_fwd = getattr(rms_cls, "_tpu_orig_forward", rms_cls.forward)
    orig_rms_native = getattr(
        rms_cls, "_tpu_orig_forward_native", rms_cls.forward_native
    )
    orig_attn_fwd = getattr(attn_cls, "_tpu_orig_forward", attn_cls.forward)
    monkeypatch.setattr(rms_cls, "forward", orig_rms_fwd)
    monkeypatch.setattr(rms_cls, "forward_native", orig_rms_native)
    monkeypatch.setattr(attn_cls, "forward", orig_attn_fwd)

    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_CROSS_ATTN_NORM_OPT", "1")
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_CROSS_ATTN_TO_Q_BARRIER", "0")
    patches._patch_wan_cross_attn_norm_opt()

    assert getattr(rms_cls.forward, patches._WAN_CROSS_ATTN_NORM_OPT_PATCHED, False)
    assert attn_cls.forward is orig_attn_fwd
