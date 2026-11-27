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
import torch.nn as nn
from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import WanTransformerBlock

from vllm_omni_torchtpu import wan_block_boundary

_UPSTREAM_FORWARD = WanTransformerBlock.forward


class _DummyNorm(nn.Module):
    def __init__(self, has_mod: bool):
        super().__init__()
        self.has_mod = has_mod

    def forward(self, x, scale=None, shift=None):
        if self.has_mod:
            return x * (1 + scale) + shift
        return x * 0.5


class _DummyAttn1(nn.Module):
    def forward(self, x, rotary_emb, attn_metadata):
        return x * 0.25 + rotary_emb[0]


class _DummyAttn2(nn.Module):
    def forward(self, x, enc, attn_metadata):
        return x + enc.mean(dim=1, keepdim=True)


class _DummyBlock(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.scale_shift_table = nn.Parameter(
            torch.linspace(-0.2, 0.2, 6 * dim).reshape(1, 6, dim)
        )
        self.norm1 = _DummyNorm(True)
        self.attn1 = _DummyAttn1()
        self.norm2 = _DummyNorm(False)
        self.attn2 = _DummyAttn2()
        self.norm3 = _DummyNorm(True)
        self.ffn = lambda x: x * 0.75


def test_block_boundary_default_off(monkeypatch):
    monkeypatch.delenv(wan_block_boundary.WAN_BLOCK_BOUNDARY_ENV, raising=False)
    monkeypatch.setattr(WanTransformerBlock, "forward", _UPSTREAM_FORWARD)
    wan_block_boundary.patch_wan_block_boundary()
    assert WanTransformerBlock.forward is _UPSTREAM_FORWARD


@pytest.mark.parametrize("temb_ndim", [3, 4])
def test_block_boundary_exact_parity_and_sync(monkeypatch, temb_ndim):
    monkeypatch.setenv(wan_block_boundary.WAN_BLOCK_BOUNDARY_ENV, "1")
    monkeypatch.setattr(WanTransformerBlock, "forward", _UPSTREAM_FORWARD)
    wan_block_boundary.patch_wan_block_boundary()
    patched_forward = WanTransformerBlock.forward
    assert patched_forward is not _UPSTREAM_FORWARD

    torch.manual_seed(0)
    blk = _DummyBlock(8)
    x = torch.randn(1, 4, 8, dtype=torch.bfloat16)
    enc = torch.randn(1, 3, 8, dtype=torch.bfloat16)
    temb = (
        torch.randn(1, 4, 6, 8, dtype=torch.bfloat16)
        if temb_ndim == 4
        else torch.randn(1, 6, 8, dtype=torch.bfloat16)
    )
    rope = (torch.randn(1, 4, 8, dtype=torch.bfloat16), None)

    ref = _UPSTREAM_FORWARD(blk, x, enc, temb, rope)
    got = patched_forward(blk, x, enc, temb, rope)
    assert torch.equal(ref, got)

    # Simulate TPU device output to confirm synchronize_tensors runs with wait=False.
    calls = []
    monkeypatch.setattr(
        wan_block_boundary,
        "synchronize_tensors",
        lambda tensors, wait=True: calls.append((len(tensors), wait)),
    )

    class _FakeTpuTensor:
        device = SimpleNamespace(type="tpu")

        def __add__(self, other):
            return self

        def __radd__(self, other):
            return self

        def __mul__(self, other):
            return self

        def type_as(self, other):
            return self

    class _FakeTpuBlock(_DummyBlock):
        def __init__(self, dim=8):
            super().__init__(dim)
            self.ffn = lambda t: _FakeTpuTensor()

    out = patched_forward(_FakeTpuBlock(8), x, enc, temb, rope)
    assert isinstance(out, _FakeTpuTensor)
    assert calls == [(1, False)]
