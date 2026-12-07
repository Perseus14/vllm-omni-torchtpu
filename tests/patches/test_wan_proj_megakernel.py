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
"""CPU unit tests for Wan fused projection megakernel runtime patch."""

from __future__ import annotations

import sys
import types
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from vllm_torchtpu.layers.adapter.linear_common import (
        KEEP_VLLM_LAYOUT_ATTR,
        WEIGHT_FLIPPED_ATTR,
    )
except ImportError:
    KEEP_VLLM_LAYOUT_ATTR = "_tpu_keep_vllm_weight_layout"
    WEIGHT_FLIPPED_ATTR = "_tpu_weight_flipped"
    for _mod_name in (
        "vllm_torchtpu.layers",
        "vllm_torchtpu.layers.adapter",
        "vllm_torchtpu.layers.adapter.linear_common",
    ):
        sys.modules.setdefault(_mod_name, types.ModuleType(_mod_name))
    _lc = sys.modules["vllm_torchtpu.layers.adapter.linear_common"]
    _lc.KEEP_VLLM_LAYOUT_ATTR = KEEP_VLLM_LAYOUT_ATTR  # type: ignore[attr-defined]
    _lc.WEIGHT_FLIPPED_ATTR = WEIGHT_FLIPPED_ATTR  # type: ignore[attr-defined]

from vllm_omni_torchtpu.kernels.megakernels import proj_nouter_v2
from vllm_omni_torchtpu.patches import wan_proj_megakernel


class _FakeTpuTensor(torch.Tensor):
    """CPU tensor subclass reporting ``device.type == 'tpu'`` for hook tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor) -> _FakeTpuTensor:
        return torch.Tensor._make_subclass(cls, data, require_grad=data.requires_grad)

    @property
    def device(self) -> Any:
        return types.SimpleNamespace(type="tpu")

    @classmethod
    def __torch_function__(
        cls,
        func: Any,
        types_: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if (
            func is torch.Tensor.type_as
            and len(args) == 2
            and isinstance(args[0], _FakeTpuTensor)
            and args[0].dtype == args[1].dtype
        ):
            return args[0]

        def _unwrap(v: Any) -> Any:
            if isinstance(v, _FakeTpuTensor):
                return v.as_subclass(torch.Tensor)
            if isinstance(v, (tuple, list)):
                return type(v)(_unwrap(x) for x in v)
            return v

        def _rewrap(v: Any) -> Any:
            if isinstance(v, torch.Tensor) and not isinstance(v, _FakeTpuTensor):
                return _FakeTpuTensor(v)
            if isinstance(v, (tuple, list)):
                return type(v)(_rewrap(x) for x in v)
            return v

        u_args = tuple(_unwrap(a) for a in args)
        u_kwargs = {k: _unwrap(v) for k, v in (kwargs or {}).items()}
        return _rewrap(func(*u_args, **u_kwargs))


def _to_jax(t: torch.Tensor) -> jnp.ndarray:
    arr = t.detach().as_subclass(torch.Tensor).to(torch.float32).numpy()
    return jnp.asarray(
        arr, dtype=jnp.bfloat16 if t.dtype == torch.bfloat16 else jnp.float32
    )


def _to_fake_tpu(arr: jnp.ndarray) -> _FakeTpuTensor:
    t = torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(torch.bfloat16)
    return _FakeTpuTensor(t)


class _DummyAdaLN(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = False

    def forward(
        self, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
    ) -> torch.Tensor:
        xf = x.float()
        mean = xf.mean(dim=-1, keepdim=True)
        var = ((xf - mean) ** 2).mean(dim=-1, keepdim=True)
        xn = (xf - mean) * torch.rsqrt(var + self.eps)
        return (xn * (1.0 + scale.float()) + shift.float()).to(x.dtype)


class _DummyQkvLinear(nn.Module):
    def __init__(self, dim: int, out_dim: int, *, flipped: bool = False) -> None:
        super().__init__()
        w = torch.randn(out_dim, dim, dtype=torch.bfloat16) * 0.05
        if flipped:
            w = w.t().contiguous()
            setattr(self, WEIGHT_FLIPPED_ATTR, True)
        self.weight = nn.Parameter(_FakeTpuTensor(w), requires_grad=False)
        self.bias = nn.Parameter(
            _FakeTpuTensor(torch.randn(out_dim, dtype=torch.bfloat16) * 0.1),
            requires_grad=False,
        )
        self.tp_size = 1
        self._flipped = flipped

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        w = self.weight.t() if self._flipped else self.weight
        return F.linear(x, w, self.bias), None


class _DummyOutLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, *, flipped: bool = False) -> None:
        super().__init__()
        w = torch.randn(out_dim, in_dim, dtype=torch.bfloat16) * 0.05
        if flipped:
            w = w.t().contiguous()
            setattr(self, WEIGHT_FLIPPED_ATTR, True)
        self.weight = nn.Parameter(_FakeTpuTensor(w), requires_grad=False)
        self.bias = nn.Parameter(
            _FakeTpuTensor(torch.randn(out_dim, dtype=torch.bfloat16) * 0.1),
            requires_grad=False,
        )
        self.tp_size = 1
        self._flipped = flipped

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.t() if self._flipped else self.weight
        return F.linear(x, w, self.bias)


class _DummySelfAttn(nn.Module):
    def __init__(self, dim: int, *, flipped: bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.inner_dim = dim
        self.to_qkv = _DummyQkvLinear(dim, 3 * dim, flipped=flipped)
        self.to_out = _DummyOutLinear(dim, dim, flipped=flipped)
        self.dropout = nn.Dropout(0.0)
        self.to_gate_compress = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.to_qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        # Lightweight deterministic stand-in for attention core
        attn_out = (q * 0.1 + k * 0.1 + v * 0.8).to(x.dtype)
        return self.dropout(self.to_out(attn_out))


class _DummyCrossAttn(nn.Module):
    def __init__(self, dim: int, *, flipped: bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.inner_dim = dim
        self.to_out = _DummyOutLinear(dim, dim, flipped=flipped)
        self.dropout = nn.Dropout(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.to_out(x))


class _DummyBlock(nn.Module):
    def __init__(self, dim: int, *, flipped: bool = False) -> None:
        super().__init__()
        self.norm1 = _DummyAdaLN(dim)
        self.attn1 = _DummySelfAttn(dim, flipped=flipped)
        self.norm2 = nn.Identity()
        self.attn2 = _DummyCrossAttn(dim, flipped=flipped)

    def forward(
        self,
        hidden_states: torch.Tensor,
        scale_msa: torch.Tensor,
        shift_msa: torch.Tensor,
        gate_msa: torch.Tensor,
    ) -> torch.Tensor:
        norm_h = self.norm1(hidden_states, scale_msa, shift_msa).type_as(hidden_states)
        attn_out = self.attn1(norm_h)
        hidden_states = (hidden_states + attn_out * gate_msa).type_as(hidden_states)
        norm_h2 = self.norm2(hidden_states).type_as(hidden_states)
        attn_out2 = self.attn2(norm_h2)
        hidden_states = hidden_states + attn_out2
        return hidden_states


def test_patch_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(wan_proj_megakernel.WAN_MK_PROJ_ENV, raising=False)
    assert wan_proj_megakernel.patch_wan_proj_megakernel() is False


@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("prefetch", [True, False])
def test_install_proj_end_to_end_matches_reference(
    monkeypatch: pytest.MonkeyPatch, flipped: bool, prefetch: bool
) -> None:
    torch.manual_seed(0)
    dim, seq_len = 256, 270
    cfg = proj_nouter_v2.ProjNOuterV2Config(
        bm_qkv=256,
        bn_qkv=256,
        bk_qkv=128,
        w_buf_qkv=2,
        sub_n_qkv=256,
        ep_rows_qkv=64,
        norm_rows=16,
        one_pass_norm=True,
        bm_out=256,
        bn_out=256,
        bk_out=128,
        w_buf_out=1,
        ep_rows_out=64,
        sub_m_out=256,
        sub_n_out=256,
        prefetch_w_out=prefetch,
    )

    calls: list[str] = []

    def _fake_qkv_op(c: Any, chunk_packed: bool = True) -> Any:
        def _run(x: Any, sc: Any, sh: Any, w: Any, b: Any, eps: float) -> Any:
            calls.append("qkv")
            return _to_fake_tpu(
                proj_nouter_v2.wan_norm_proj_v2(
                    _to_jax(x),
                    _to_jax(sc),
                    _to_jax(sh),
                    _to_jax(w),
                    _to_jax(b),
                    eps=eps,
                    cfg=c,
                    interpret=True,
                )
            )

        return _run

    def _fake_out_op(c: Any, chunk_packed: bool = True) -> Any:
        def _run(a: Any, x_res: Any, gate: Any, w: Any, b: Any) -> Any:
            calls.append("attn1_out")
            return _to_fake_tpu(
                proj_nouter_v2.wan_out_proj_v2(
                    _to_jax(a),
                    _to_jax(x_res),
                    _to_jax(gate),
                    _to_jax(w),
                    _to_jax(b),
                    cfg=c,
                    interpret=True,
                )
            )

        return _run

    def _fake_out_ng_op(c: Any, chunk_packed: bool = True) -> Any:
        def _run(a: Any, x_res: Any, w: Any, b: Any) -> Any:
            calls.append("attn2_out")
            return _to_fake_tpu(
                proj_nouter_v2.wan_out_proj_nogate_v2(
                    _to_jax(a),
                    _to_jax(x_res),
                    _to_jax(w),
                    _to_jax(b),
                    cfg=c,
                    interpret=True,
                )
            )

        return _run

    monkeypatch.setattr(proj_nouter_v2, "wan_norm_proj_v2_op", _fake_qkv_op)
    monkeypatch.setattr(proj_nouter_v2, "wan_out_proj_v2_op", _fake_out_op)
    monkeypatch.setattr(proj_nouter_v2, "wan_out_proj_nogate_v2_op", _fake_out_ng_op)

    block = _DummyBlock(dim, flipped=flipped)
    x = _FakeTpuTensor(torch.randn(1, seq_len, dim, dtype=torch.bfloat16))
    scale = _FakeTpuTensor(torch.randn(1, 1, dim, dtype=torch.bfloat16) * 0.1)
    shift = _FakeTpuTensor(torch.randn(1, 1, dim, dtype=torch.bfloat16) * 0.1)
    gate = _FakeTpuTensor(torch.randn(1, 1, dim, dtype=torch.bfloat16) * 0.2)

    with torch.no_grad():
        ref = block(x, scale, shift, gate)

    wan_proj_megakernel._install_proj(
        block,
        cfg=cfg,
        replace_weights=False,
        enable_qkv=True,
        enable_attn1_out=True,
        enable_attn2_out=True,
    )

    with torch.no_grad():
        out = block(x, scale, shift, gate)

    assert calls == ["qkv", "attn1_out", "attn2_out"]
    out_f = out.as_subclass(torch.Tensor).float()
    ref_f = ref.as_subclass(torch.Tensor).float()
    rel_l2 = float(torch.linalg.norm(out_f - ref_f) / torch.linalg.norm(ref_f))
    assert rel_l2 < 3e-3


def test_install_proj_fallback_for_short_seq_and_ti2v(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(1)
    dim = 256
    cfg = proj_nouter_v2.ProjNOuterV2Config(
        bm_qkv=256,
        bn_qkv=256,
        bk_qkv=128,
        sub_n_qkv=256,
        bm_out=256,
        bn_out=256,
        bk_out=128,
        sub_m_out=256,
        sub_n_out=256,
        prefetch_w_out=False,
    )
    calls: list[str] = []

    def _boom(*args: Any, **kwargs: Any) -> Any:
        calls.append("called")
        raise AssertionError("Should have fallen back to PyTorch!")

    monkeypatch.setattr(proj_nouter_v2, "wan_norm_proj_v2_op", _boom)
    monkeypatch.setattr(proj_nouter_v2, "wan_out_proj_v2_op", _boom)
    monkeypatch.setattr(proj_nouter_v2, "wan_out_proj_nogate_v2_op", _boom)

    block = _DummyBlock(dim)
    wan_proj_megakernel._install_proj(
        block,
        cfg=cfg,
        replace_weights=False,
        enable_qkv=True,
        enable_attn1_out=True,
        enable_attn2_out=True,
    )

    # Short seq_len < 256 must fall back cleanly
    x_short = _FakeTpuTensor(torch.randn(1, 64, dim, dtype=torch.bfloat16))
    scale = _FakeTpuTensor(torch.randn(1, 1, dim, dtype=torch.bfloat16) * 0.1)
    shift = _FakeTpuTensor(torch.randn(1, 1, dim, dtype=torch.bfloat16) * 0.1)
    gate = _FakeTpuTensor(torch.randn(1, 1, dim, dtype=torch.bfloat16) * 0.2)
    with torch.no_grad():
        out = block(x_short, scale, shift, gate)
    assert out.shape == (1, 64, dim)
    assert calls == []
