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
"""CPU parity and fallback tests for ``wan_opt.mega_ffn``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm_omni.diffusion.layers.adalayernorm import AdaLayerNorm
from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
    WanTransformerBlock,
)
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

from vllm_omni_torchtpu.wan_opt import mega_ffn


def _stock_adaln_ffn_residual_ref(
    x: torch.Tensor,
    c_scale: torch.Tensor,
    c_shift: torch.Tensor,
    c_gate: torch.Tensor,
    w1_nk: torch.Tensor,
    b1: torch.Tensor,
    w2_nk: torch.Tensor,
    b2: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference matching WanTransformerBlock norm3 + ffn + gate2 residual."""
    norm3 = AdaLayerNorm(x.shape[-1], elementwise_affine=False, eps=eps)
    normed = norm3.forward_native(x, c_scale, c_shift).type_as(x)
    up = F.linear(normed, w1_nk, b1)
    hidden = F.gelu(up, approximate="tanh")
    ff_out = F.linear(hidden, w2_nk, b2)
    return (x + ff_out * c_gate).type_as(x)


@pytest.fixture
def clean_mega_ffn(monkeypatch: pytest.MonkeyPatch):
    orig_fwd = getattr(
        WanTransformerBlock, mega_ffn._MEGA_FFN_ORIG_ATTR, WanTransformerBlock.forward
    )
    monkeypatch.setattr(WanTransformerBlock, "forward", orig_fwd)
    if hasattr(WanTransformerBlock, mega_ffn._MEGA_FFN_ORIG_ATTR):
        monkeypatch.delattr(WanTransformerBlock, mega_ffn._MEGA_FFN_ORIG_ATTR)
    mega_ffn._FALLBACK_LOGGED_REASONS.clear()
    yield
    monkeypatch.setattr(WanTransformerBlock, "forward", orig_fwd)


def test_apply_gated_and_idempotent(
    clean_mega_ffn: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    orig_fwd = WanTransformerBlock.forward
    monkeypatch.delenv(mega_ffn.ENV, raising=False)
    assert mega_ffn.apply() is False
    assert WanTransformerBlock.forward is orig_fwd

    monkeypatch.setenv(mega_ffn.ENV, "0")
    assert mega_ffn.apply() is False
    assert WanTransformerBlock.forward is orig_fwd

    monkeypatch.setenv(mega_ffn.ENV, "1")
    assert mega_ffn.apply() is True
    patched = WanTransformerBlock.forward
    assert patched is not orig_fwd
    assert getattr(patched, mega_ffn._MEGA_FFN_PATCHED, False) is True
    assert mega_ffn.apply() is False
    assert WanTransformerBlock.forward is patched


@pytest.mark.parametrize(
    "batch,seq_len,hidden_dim,ffn_dim,w1_flipped,w2_flipped",
    [
        (1, 128, 256, 256, True, True),
        (1, 200, 256, 768, False, False),
        (2, 300, 256, 1024, True, False),
        (1, 320, 512, 1024, False, True),
    ],
)
def test_mega_ffn_jax_parity_all_weight_layouts(
    batch: int,
    seq_len: int,
    hidden_dim: int,
    ffn_dim: int,
    w1_flipped: bool,
    w2_flipped: bool,
) -> None:
    torch.manual_seed(42)
    x = torch.randn(batch, seq_len, hidden_dim, dtype=torch.bfloat16) * 0.5
    c_scale = torch.randn(batch, 1, hidden_dim, dtype=torch.bfloat16) * 0.2
    c_shift = torch.randn(batch, 1, hidden_dim, dtype=torch.bfloat16) * 0.2
    c_gate = torch.randn(batch, 1, hidden_dim, dtype=torch.bfloat16) * 0.3
    w1_nk = torch.randn(ffn_dim, hidden_dim, dtype=torch.bfloat16) * (hidden_dim**-0.5)
    b1 = torch.randn(ffn_dim, dtype=torch.bfloat16) * 0.05
    w2_nk = torch.randn(hidden_dim, ffn_dim, dtype=torch.bfloat16) * (ffn_dim**-0.5)
    b2 = torch.randn(hidden_dim, dtype=torch.bfloat16) * 0.05

    ref = _stock_adaln_ffn_residual_ref(
        x, c_scale, c_shift, c_gate, w1_nk, b1, w2_nk, b2, eps=1e-6
    )

    def _to_jnp(t: torch.Tensor) -> jax.Array:
        return jnp.asarray(t.to(torch.float32).numpy(), dtype=jnp.bfloat16)

    w1_in = w1_nk.t().contiguous() if w1_flipped else w1_nk
    w2_in = w2_nk.t().contiguous() if w2_flipped else w2_nk
    out_jnp = jax.jit(
        mega_ffn.mega_ffn_jax,
        static_argnames=("eps", "w1_flipped", "w2_flipped"),
    )(
        _to_jnp(x),
        _to_jnp(c_scale),
        _to_jnp(c_shift),
        _to_jnp(c_gate),
        _to_jnp(w1_in),
        _to_jnp(b1),
        _to_jnp(w2_in),
        _to_jnp(b2),
        eps=1e-6,
        w1_flipped=w1_flipped,
        w2_flipped=w2_flipped,
    )
    out_np = np.asarray(out_jnp, dtype=np.float32)
    ref_np = ref.to(torch.float32).numpy()
    assert np.all(np.isfinite(out_np))
    rel_l2 = float(np.linalg.norm(out_np - ref_np) / np.linalg.norm(ref_np))
    assert rel_l2 <= 3e-3, f"rel_l2={rel_l2:.4e} exceeded 3e-3"


class _DummyProj(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, *, flipped: bool = False) -> None:
        super().__init__()
        self.tp_size = 1
        self.return_bias = False
        self.skip_bias_add = False
        self.quant_method = None
        w = torch.randn(out_dim, in_dim, dtype=torch.bfloat16) * (in_dim**-0.5)
        if flipped:
            w = w.t().contiguous()
            setattr(self, WEIGHT_FLIPPED_ATTR, True)
        self.weight = nn.Parameter(w)
        self.bias = nn.Parameter(torch.randn(out_dim, dtype=torch.bfloat16) * 0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_nk = (
            self.weight.t()
            if getattr(self, WEIGHT_FLIPPED_ATTR, False)
            else self.weight
        )
        return F.linear(x, w_nk, self.bias)


class _DummyGelu(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, *, flipped: bool = False) -> None:
        super().__init__()
        self.approximate = "tanh"
        self.proj = _DummyProj(in_dim, out_dim, flipped=flipped)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj(x), approximate=self.approximate)


class _DummyFeedForward(nn.Module):
    def __init__(self, in_dim: int, ffn_dim: int, *, flipped: bool = False) -> None:
        super().__init__()
        self.net_0 = _DummyGelu(in_dim, ffn_dim, flipped=flipped)
        self.net_1 = nn.Identity()
        self.net_2 = _DummyProj(ffn_dim, in_dim, flipped=flipped)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net_2(self.net_1(self.net_0(x)))


class _DummyBlock(nn.Module):
    def __init__(self, hidden_dim: int, ffn_dim: int, *, flipped: bool = False) -> None:
        super().__init__()
        self.norm1 = AdaLayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.attn1 = lambda x, rotary, meta: x * 0.1
        self.norm2 = nn.Identity()
        self.attn2 = lambda x, enc, meta: x * 0.1
        self.norm3 = AdaLayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.ffn = _DummyFeedForward(hidden_dim, ffn_dim, flipped=flipped)
        self.scale_shift_table = nn.Parameter(
            torch.randn(1, 6, hidden_dim, dtype=torch.bfloat16) * 0.1
        )


@pytest.mark.parametrize("flipped", [False, True])
def test_transformer_block_wrapper_parity_and_fallbacks(
    clean_mega_ffn: None,
    monkeypatch: pytest.MonkeyPatch,
    flipped: bool,
) -> None:
    torch.manual_seed(7)
    hidden_dim, ffn_dim = 256, 768
    block = _DummyBlock(hidden_dim, ffn_dim, flipped=flipped)
    hs = torch.randn(1, 200, hidden_dim, dtype=torch.bfloat16)
    enc = torch.randn(1, 16, hidden_dim, dtype=torch.bfloat16)
    temb = torch.randn(1, 6, hidden_dim, dtype=torch.bfloat16) * 0.2
    rotary = (torch.ones(1), torch.zeros(1))

    # Capture stock reference before patching.
    orig_fwd = WanTransformerBlock.forward
    with torch.no_grad():
        ref = orig_fwd(block, hs, enc, temb, rotary)

    op_calls: list[tuple[bool, bool]] = []

    def _cpu_op_factory(w1_flipped: bool, w2_flipped: bool):
        def _run(
            x: torch.Tensor,
            c_scale: torch.Tensor,
            c_shift: torch.Tensor,
            c_gate: torch.Tensor,
            w1: torch.Tensor,
            b1: torch.Tensor,
            w2: torch.Tensor,
            b2: torch.Tensor,
            eps: float,
        ) -> torch.Tensor:
            op_calls.append((w1_flipped, w2_flipped))
            out = mega_ffn.mega_ffn_jax(
                jnp.asarray(x.detach().to(torch.float32).numpy(), dtype=jnp.bfloat16),
                jnp.asarray(
                    c_scale.detach().to(torch.float32).numpy(), dtype=jnp.bfloat16
                ),
                jnp.asarray(
                    c_shift.detach().to(torch.float32).numpy(), dtype=jnp.bfloat16
                ),
                jnp.asarray(
                    c_gate.detach().to(torch.float32).numpy(), dtype=jnp.bfloat16
                ),
                jnp.asarray(w1.detach().to(torch.float32).numpy(), dtype=jnp.bfloat16),
                jnp.asarray(b1.detach().to(torch.float32).numpy(), dtype=jnp.bfloat16),
                jnp.asarray(w2.detach().to(torch.float32).numpy(), dtype=jnp.bfloat16),
                jnp.asarray(b2.detach().to(torch.float32).numpy(), dtype=jnp.bfloat16),
                eps=eps,
                w1_flipped=w1_flipped,
                w2_flipped=w2_flipped,
            )
            return torch.from_numpy(np.asarray(out, dtype=np.float32)).to(x.dtype)

        return _run

    monkeypatch.setenv(mega_ffn.ENV, "1")
    monkeypatch.setattr(mega_ffn, "_mega_ffn_op", _cpu_op_factory)
    assert mega_ffn.apply() is True

    with torch.no_grad():
        out = WanTransformerBlock.forward(block, hs, enc, temb, rotary)
        assert op_calls == [(flipped, flipped)]
        rel_l2 = float(
            torch.linalg.norm((out - ref).float()) / torch.linalg.norm(ref.float())
        )
        assert rel_l2 <= 3e-3, f"rel_l2={rel_l2:.4e} exceeded 3e-3"

        # Fallback cases should route to stock forward without invoking the op.
        block.float()
        out_fp32 = WanTransformerBlock.forward(
            block, hs.float(), enc.float(), temb.float(), rotary
        )
        assert out_fp32.dtype == torch.float32
        assert len(op_calls) == 1
        block.bfloat16()

        temb_4d = torch.randn(1, 200, 6, hidden_dim, dtype=torch.bfloat16)
        _ = WanTransformerBlock.forward(block, hs, enc, temb_4d, rotary)
        assert len(op_calls) == 1

        block.ffn.net_2.tp_size = 2
        _ = WanTransformerBlock.forward(block, hs, enc, temb, rotary)
        assert len(op_calls) == 1
        block.ffn.net_2.tp_size = 1

        block.ffn.net_0.proj._wan_fp8_active = True
        _ = WanTransformerBlock.forward(block, hs, enc, temb, rotary)
        assert len(op_calls) == 1
        block.ffn.net_0.proj._wan_fp8_active = False

    with torch.enable_grad():
        _ = WanTransformerBlock.forward(block, hs, enc, temb, rotary)
        assert len(op_calls) == 1
