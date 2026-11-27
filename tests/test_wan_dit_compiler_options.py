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
"""Unit tests for DiT-scoped XLA TPU compiler options on WanTransformer3DModel."""

from __future__ import annotations

import contextlib
import sys
import types

import pytest
import torch
import torch.nn as nn


class _FakeOutput:
    def __init__(self, sample: torch.Tensor) -> None:
        self.sample = sample


class _FakeWanTransformer3DModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[str] = []

    def forward(
        self, hidden_states: torch.Tensor, timestep: torch.Tensor
    ) -> _FakeOutput:
        self.events.append("forward")
        return _FakeOutput(hidden_states + timestep)


def _install_fake_wan(monkeypatch: pytest.MonkeyPatch):
    wan_mod = types.ModuleType("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer")
    wan_mod.WanTransformer3DModel = _FakeWanTransformer3DModel  # type: ignore[attr-defined]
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
    return _FakeWanTransformer3DModel


def test_wan_dit_compiler_options_default_off_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni_torchtpu import patches

    model_cls = _install_fake_wan(monkeypatch)
    orig_fwd = model_cls.forward

    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_DIT_SCOPED_VMEM_KIB", raising=False)
    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_DIT_OPT_LEVEL", raising=False)
    patches._patch_wan_dit_compiler_options()
    assert model_cls.forward is orig_fwd

    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_DIT_SCOPED_VMEM_KIB", "0")
    patches._patch_wan_dit_compiler_options()
    assert model_cls.forward is orig_fwd

    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_DIT_SCOPED_VMEM_KIB", "-1024")
    with pytest.raises(ValueError, match="must be > 0"):
        patches._patch_wan_dit_compiler_options()

    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_DIT_SCOPED_VMEM_KIB", raising=False)
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_DIT_OPT_LEVEL", "O9")
    with pytest.raises(ValueError, match="must be one of"):
        patches._patch_wan_dit_compiler_options()


def test_wan_dit_compiler_options_scoping_sync_order_and_idempotency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni_torchtpu import patches

    model_cls = _install_fake_wan(monkeypatch)
    orig_fwd = model_cls.forward

    events: list[tuple[str, object]] = []

    @contextlib.contextmanager
    def _fake_cco(opts: dict[str, str]):
        events.append(("enter", dict(opts)))
        try:
            yield
        finally:
            events.append(("exit", dict(opts)))

    def _fake_sync(tensors, wait=False):
        events.append(("sync", (len(tensors), wait)))

    monkeypatch.setattr(patches, "_get_tpu_custom_compiler_options", lambda: _fake_cco)
    monkeypatch.setattr(patches, "synchronize_tensors", _fake_sync)
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_DIT_SCOPED_VMEM_KIB", "65472")
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_DIT_OPT_LEVEL", "o2")

    patches._patch_wan_dit_compiler_options()
    patched_fwd = model_cls.forward
    assert patched_fwd is not orig_fwd
    assert getattr(patched_fwd, patches._WAN_DIT_COMPILER_OPTIONS_PATCHED, False)

    # Idempotent: second call is a no-op.
    patches._patch_wan_dit_compiler_options()
    assert model_cls.forward is patched_fwd

    model = model_cls()
    x = torch.randn(1, 4, dtype=torch.bfloat16)
    t = torch.tensor([1.0], dtype=torch.bfloat16)

    # On CPU tensors, bypasses compiler options & sync completely.
    out_cpu = model(x, t)
    assert torch.equal(out_cpu.sample, x + t)
    assert events == []

    # Simulate TPU tensors via _collect_tpu_tensors seam to verify exact order:
    # sync(inputs) -> enter(cco) -> forward -> sync(outputs) -> exit(cco).
    def _fake_collect(obj):
        if isinstance(obj, torch.Tensor):
            return [obj]
        if isinstance(obj, (tuple, list)):
            out = []
            for item in obj:
                out.extend(_fake_collect(item))
            return out
        if isinstance(obj, dict):
            out = []
            for item in obj.values():
                out.extend(_fake_collect(item))
            return out
        sample = getattr(obj, "sample", None)
        return [sample] if isinstance(sample, torch.Tensor) else []

    monkeypatch.setattr(patches, "_collect_tpu_tensors", _fake_collect)
    orig_model_fwd = model_cls._tpu_orig_dit_compiler_opts_forward

    def _recording_fwd(self, hidden_states, timestep):
        events.append(("forward", None))
        return orig_model_fwd(self, hidden_states, timestep)

    # Re-patch cleanly around _recording_fwd.
    monkeypatch.setattr(model_cls, "forward", _recording_fwd)
    patches._patch_wan_dit_compiler_options()

    out_tpu = model(x, t)
    assert torch.equal(out_tpu.sample, x + t)
    expected_opts = {
        "xla_tpu_scoped_vmem_limit_kib": "65472",
        "xla_optimization_level": "O2",
    }
    assert events == [
        ("sync", (2, False)),
        ("enter", expected_opts),
        ("forward", None),
        ("sync", (1, False)),
        ("exit", expected_opts),
    ]
