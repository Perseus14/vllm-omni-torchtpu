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
"""CPU unit tests for P2-7 opt-in QKV (K, N) packing and v6 KN parity."""

from __future__ import annotations

import math
import sys
import types
from typing import Any

import jax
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
        if _mod_name not in sys.modules:
            _m = types.ModuleType(_mod_name)
            if _mod_name != "vllm_torchtpu.layers.adapter.linear_common":
                _m.__path__ = []  # type: ignore[attr-defined]
            sys.modules[_mod_name] = _m
    _lc = sys.modules["vllm_torchtpu.layers.adapter.linear_common"]
    _lc.KEEP_VLLM_LAYOUT_ATTR = KEEP_VLLM_LAYOUT_ATTR  # type: ignore[attr-defined]
    _lc.WEIGHT_FLIPPED_ATTR = WEIGHT_FLIPPED_ATTR  # type: ignore[attr-defined]

from tests.kernels.test_mk_qkv_rope_d2d import _metrics, _reference_qkv_norm_rope
from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import LOG2_E
from vllm_omni_torchtpu.kernels.megakernels import qkv_rope_d2d, wan_kn_tile_pack


class _FakeTpuTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor) -> _FakeTpuTensor:
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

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
        del types_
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


class _DummyQkvLinear(nn.Module):
    def __init__(
        self,
        dim: int,
        *,
        return_bias: bool = True,
        skip_bias_add: bool = True,
        fake_tpu: bool = True,
    ) -> None:
        super().__init__()
        self.return_bias = return_bias
        self.skip_bias_add = skip_bias_add
        w = torch.randn(3 * dim, dim, dtype=torch.bfloat16) * 0.05
        b = torch.randn(3 * dim, dtype=torch.bfloat16) * 0.05
        self.weight = nn.Parameter(
            _FakeTpuTensor(w) if fake_tpu else w, requires_grad=False
        )
        self.bias = nn.Parameter(
            _FakeTpuTensor(b) if fake_tpu else b, requires_grad=False
        )

    def forward(self, x: torch.Tensor) -> Any:
        w = self.weight.as_subclass(torch.Tensor)
        b = self.bias.as_subclass(torch.Tensor)
        x_raw = x.as_subclass(torch.Tensor) if isinstance(x, _FakeTpuTensor) else x
        lin_bias = None if self.skip_bias_add else b
        out = F.linear(x_raw, w, lin_bias)
        if self.return_bias:
            return out, (b if self.skip_bias_add else None)
        return out


def _patch_fake_tpu_sync_and_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm_torchtpu.utils as vt_utils

    monkeypatch.setattr(vt_utils, "synchronize_tensors", lambda *args, **kwargs: None)
    orig_empty = torch.empty

    def _fake_empty(*size: Any, **kwargs: Any) -> torch.Tensor:
        dev = kwargs.get("device")
        if dev is not None and not isinstance(dev, (torch.device, str, int)):
            kw = dict(kwargs)
            kw["device"] = "cpu"
            return _FakeTpuTensor(orig_empty(*size, **kw))
        return orig_empty(*size, **kwargs)

    monkeypatch.setattr(torch, "empty", _fake_empty)


def test_qkv_kn_flags_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(qkv_rope_d2d.WAN_QKV_KN_ENV, raising=False)
    monkeypatch.delenv(qkv_rope_d2d.WAN_QKV_KN_REPLACE_ENV, raising=False)
    assert qkv_rope_d2d.wan_qkv_kn_enabled() is False
    assert qkv_rope_d2d.wan_qkv_kn_replace_enabled() is True

    monkeypatch.setenv(qkv_rope_d2d.WAN_QKV_KN_ENV, "1")
    monkeypatch.setenv(qkv_rope_d2d.WAN_QKV_KN_REPLACE_ENV, "0")
    assert qkv_rope_d2d.wan_qkv_kn_enabled() is True
    assert qkv_rope_d2d.wan_qkv_kn_replace_enabled() is False


def test_qkv_v6_weights_kn_cpu_interpret_parity() -> None:
    """Verify qkv_rope_d2d_v6 produces identical outputs for weights_kn=True."""
    batch, heads, head_dim = 1, 4, 128
    dim = heads * head_dim
    seq_local, valid_len, block_rows = 512, 512, 256
    torch.manual_seed(42)
    x_t = torch.randn(batch, seq_local, dim, dtype=torch.bfloat16) * 0.5
    sc_t = torch.randn(batch, 1, dim, dtype=torch.bfloat16) * 0.2
    sh_t = torch.randn(batch, 1, dim, dtype=torch.bfloat16) * 0.3
    w_nk = torch.randn(3 * dim, dim, dtype=torch.bfloat16) * 0.05
    w_kn = w_nk.t().contiguous()
    b_t = torch.randn(3 * dim, dtype=torch.bfloat16) * 0.05
    wq_t = torch.randn(dim, dtype=torch.bfloat16) * 0.2 + 1.0
    wk_t = torch.randn(dim, dtype=torch.bfloat16) * 0.2 + 1.0
    pos = torch.arange(seq_local, dtype=torch.float32)[:, None]
    freqs = 1.0 / (
        10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    cos_h = torch.cos(pos * freqs).to(torch.bfloat16)
    sin_h = torch.sin(pos * freqs).to(torch.bfloat16)
    cos_t = cos_h.repeat_interleave(2, dim=-1)[None]
    sin_t = sin_h.repeat_interleave(2, dim=-1)[None]
    q_scale = (1.0 / math.sqrt(head_dim)) * LOG2_E

    qr, kr, vr, st_ref = _reference_qkv_norm_rope(
        x_t,
        sc_t,
        sh_t,
        w_nk,
        b_t,
        wq_t,
        wk_t,
        cos_h,
        sin_h,
        heads=heads,
        head_dim=head_dim,
        valid_local_len=valid_len,
        q_scale=q_scale,
    )

    def _to_bf16(t: torch.Tensor) -> jax.Array:
        return jnp.asarray(t.float().numpy(), dtype=jnp.bfloat16)

    common_args = (
        _to_bf16(x_t),
        _to_bf16(sc_t),
        _to_bf16(sh_t),
    )
    tail_args = (
        _to_bf16(b_t),
        _to_bf16(wq_t),
        _to_bf16(wk_t),
        _to_bf16(cos_t),
        _to_bf16(sin_t),
        jnp.array([valid_len], jnp.int32),
    )
    kw = {
        "uly_size": 1,
        "block_rows": block_rows,
        "m_sub": 256,
        "k_chunk": 256,
        "n_sub": 256,
        "use_v6": True,
        "interpret": True,
    }
    res_nk = qkv_rope_d2d.qkv_rope_d2d_jax(
        *common_args, _to_bf16(w_nk), *tail_args, weights_kn=False, **kw
    )
    res_kn = qkv_rope_d2d.qkv_rope_d2d_jax(
        *common_args, _to_bf16(w_kn), *tail_args, weights_kn=True, **kw
    )

    for idx, (name, ref, mae_lim, rel_lim) in enumerate(
        [
            ("q", qr, 5e-4, 5e-3),
            ("k", kr, 5e-4, 5e-3),
            ("v", vr, 5e-4, 5e-3),
            ("stats", st_ref, 2e-3, 1e-4),
        ]
    ):
        g_kn = np.asarray(res_kn[idx], np.float64).ravel()
        g_nk = np.asarray(res_nk[idx], np.float64).ravel()
        r_arr = ref.float().numpy().astype(np.float64).ravel()
        mae, _, cos = _metrics(g_kn, r_arr)
        rel_l2 = float(np.linalg.norm(g_kn - r_arr) / max(np.linalg.norm(r_arr), 1e-12))
        assert mae <= mae_lim, f"{name} mae={mae}"
        assert rel_l2 <= rel_lim, f"{name} rel_l2={rel_l2}"
        assert cos >= 0.99999, f"{name} cos={cos}"
        np.testing.assert_allclose(g_kn, g_nk, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("return_bias", [True, False])
@pytest.mark.parametrize("skip_bias_add", [True, False])
def test_qkv_kn_pack_under_inference_mode_and_s192_fallback(
    monkeypatch: pytest.MonkeyPatch,
    return_bias: bool,
    skip_bias_add: bool,
) -> None:
    """In-place QKV KN packing works under inference_mode and S=192 fallback."""
    torch.manual_seed(19)
    _patch_fake_tpu_sync_and_empty(monkeypatch)
    dim = 64

    with torch.inference_mode():
        to_qkv = _DummyQkvLinear(
            dim, return_bias=return_bias, skip_bias_add=skip_bias_add, fake_tpu=True
        )
        assert to_qkv.weight.is_inference()
        assert qkv_rope_d2d._resolve_to_qkv_kn(to_qkv, dim) is False

        x_192 = _FakeTpuTensor(torch.randn(1, 192, dim, dtype=torch.bfloat16))
        ref_out = to_qkv(x_192)
        ref_t = ref_out[0] if return_bias else ref_out

        w_kn, packed_ok = qkv_rope_d2d._maybe_pack_qkv_kn(
            to_qkv, to_qkv.weight, replace=True
        )
        assert packed_ok is True
        assert w_kn.shape == (dim, 3 * dim)
        assert to_qkv.weight.numel() == 0
        assert wan_kn_tile_pack.get_cached_kn_2d(to_qkv) is w_kn
        assert qkv_rope_d2d._resolve_to_qkv_kn(to_qkv, dim) is True
        resolved = qkv_rope_d2d._resolve_qkv_weight_and_kn(to_qkv, dim)
        assert resolved is not None and resolved[0] is w_kn and resolved[1] is True

        # Fallback S=192 call must use cached (K, N) weight and match exact output.
        got_out = to_qkv(x_192)
        if return_bias:
            got_t, got_bias = got_out
            assert (got_bias is not None) == skip_bias_add
        else:
            got_t = got_out
        assert torch.allclose(
            got_t.as_subclass(torch.Tensor).float(),
            ref_t.as_subclass(torch.Tensor).float(),
            atol=1e-2,
            rtol=1e-2,
        )


def test_qkv_kn_eligibility_guards() -> None:
    dim = 32
    lin_keep = _DummyQkvLinear(dim, fake_tpu=False)
    setattr(lin_keep, KEEP_VLLM_LAYOUT_ATTR, True)
    assert qkv_rope_d2d._is_qkv_kn_eligible(lin_keep) is False

    lin_flip = _DummyQkvLinear(dim, fake_tpu=False)
    setattr(lin_flip, WEIGHT_FLIPPED_ATTR, True)
    assert qkv_rope_d2d._is_qkv_kn_eligible(lin_flip) is False

    lin_tp = _DummyQkvLinear(dim, fake_tpu=False)
    lin_tp.tp_size = 2  # type: ignore[attr-defined]
    assert qkv_rope_d2d._is_qkv_kn_eligible(lin_tp) is False

    lin_q = _DummyQkvLinear(dim, fake_tpu=False)
    lin_q.quant_method = type("QuantizedFoo", (), {})()  # type: ignore[attr-defined]
    assert qkv_rope_d2d._is_qkv_kn_eligible(lin_q) is False
