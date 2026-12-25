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
"""CPU unit tests for Wan FFN weight packing and runtime megakernel patch.

Ported from upstream PR #54 (credit: Jitendra Jalwaniya).
"""

from __future__ import annotations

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
    # Stub linear_common when running CPU-only tests without a full vllm install.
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

from vllm_omni_torchtpu.kernels.megakernels import ffn_nouter_v2, wan_kn_tile_pack
from vllm_omni_torchtpu.patches import wan_ffn_megakernel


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


def _small_cfg(
    *,
    bm: int = 256,
    bk_up: int = 128,
    bk_dn: int = 128,
    bn_dn: int = 256,
    sub_m_dn: int = 256,
    sub_n_dn: int = 256,
    prefetch_w_dn: bool = False,
    gelu_impl: str = "logistic",
    one_pass_norm: bool = False,
) -> ffn_nouter_v2.FfnNOuterV2Config:
    return ffn_nouter_v2.FfnNOuterV2Config(
        bm_up=bm,
        bn_up=256,
        bk_up=bk_up,
        w_buf_up=2,
        bm_dn=bm,
        bn_dn=bn_dn,
        bk_dn=bk_dn,
        w_buf_dn=1,
        ep_rows_up=64,
        ep_rows_dn=64,
        sub_m_dn=sub_m_dn,
        sub_n_dn=sub_n_dn,
        prefetch_w_dn=prefetch_w_dn,
        lp_scheduler=False,
        gelu_impl=gelu_impl,
        sub_n_up=256,
        norm_rows=16,
        snake_up=True,
        f32_bias_up=True,
        one_pass_norm=one_pass_norm,
    )


# ---------------------------------------------------------------------------
# wan_kn_tile_pack ((N, K) and WEIGHT_FLIPPED_ATTR (K, N) layouts)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_flipped", [False, True])
def test_pack_kn_and_chunks_both_layouts(is_flipped: bool) -> None:
    rng = np.random.default_rng(0)
    n, k, chunk = 24, 16, 8
    arr_nk = rng.standard_normal((n, k)).astype(np.float32)

    t_nk = torch.from_numpy(arr_nk).to(torch.bfloat16)
    t_in = t_nk.t().contiguous() if is_flipped else t_nk
    t_kn = wan_kn_tile_pack.pack_kn(t_in, is_flipped=is_flipped)
    assert t_kn.shape == (k, n)
    assert t_kn.is_contiguous()
    assert torch.equal(t_kn, t_nk.t())

    j_nk = jnp.asarray(arr_nk, dtype=jnp.bfloat16)
    j_in = j_nk.T.copy() if is_flipped else j_nk
    j_kn = wan_kn_tile_pack.pack_kn(j_in, is_flipped=is_flipped)
    assert j_kn.shape == (k, n)
    assert bool(jnp.array_equal(j_kn, j_nk.T))

    for chunk_axis in ("n", "k"):
        t_ck = wan_kn_tile_pack.pack_kn_chunks(
            t_in, chunk, chunk_axis=chunk_axis, is_flipped=is_flipped
        )
        j_ck = wan_kn_tile_pack.pack_kn_chunks(
            j_in, chunk, chunk_axis=chunk_axis, is_flipped=is_flipped
        )
        assert t_ck.is_contiguous()
        if chunk_axis == "n":
            assert t_ck.shape == (n // chunk, k, chunk)
            rec_t = t_ck.permute(1, 0, 2).reshape(k, n)
            rec_j = jnp.transpose(j_ck, (1, 0, 2)).reshape(k, n)
        else:
            assert t_ck.shape == (k // chunk, chunk, n)
            rec_t = t_ck.reshape(k, n)
            rec_j = j_ck.reshape(k, n)
        assert torch.equal(rec_t, t_nk.t())
        assert bool(jnp.array_equal(rec_j, j_nk.T))


@pytest.mark.parametrize("is_flipped", [False, True])
def test_pack_kn_subchunks_both_layouts(is_flipped: bool) -> None:
    n, k, chunk, sub = 32, 16, 16, 8
    arr_nk = np.arange(n * k, dtype=np.float32).reshape(n, k)

    t_nk = torch.from_numpy(arr_nk).to(torch.bfloat16)
    t_in = t_nk.t().contiguous() if is_flipped else t_nk
    t_sub = wan_kn_tile_pack.pack_kn_subchunks(t_in, chunk, sub, is_flipped=is_flipped)
    assert t_sub.shape == (n // chunk, chunk // sub, k, sub)
    assert t_sub.is_contiguous()
    assert torch.equal(t_sub.permute(2, 0, 1, 3).reshape(k, n), t_nk.t())

    j_nk = jnp.asarray(arr_nk, dtype=jnp.bfloat16)
    j_in = j_nk.T.copy() if is_flipped else j_nk
    j_sub = wan_kn_tile_pack.pack_kn_subchunks(j_in, chunk, sub, is_flipped=is_flipped)
    assert j_sub.shape == (n // chunk, chunk // sub, k, sub)
    assert bool(
        jnp.array_equal(jnp.transpose(j_sub, (2, 0, 1, 3)).reshape(k, n), j_nk.T)
    )


def test_packed_weight_and_subchunks_respect_flipped_and_reject_conflict() -> None:
    n, k, chunk, sub = 32, 16, 16, 8
    w_nk = torch.randn(n, k, dtype=torch.bfloat16)

    lin_nk = torch.nn.Linear(k, n, bias=False, dtype=torch.bfloat16)
    lin_nk.weight = torch.nn.Parameter(w_nk.clone())

    lin_kn = torch.nn.Linear(k, n, bias=False, dtype=torch.bfloat16)
    lin_kn.weight = torch.nn.Parameter(w_nk.t().contiguous())
    setattr(lin_kn, WEIGHT_FLIPPED_ATTR, True)

    assert wan_kn_tile_pack.has_packed_weight(lin_nk, subchunks=False) is False
    assert wan_kn_tile_pack.has_packed_weight(lin_nk, subchunks=True) is False

    c_nk = wan_kn_tile_pack.packed_weight(lin_nk, chunk, chunk_axis="n")
    c_kn = wan_kn_tile_pack.packed_weight(lin_kn, chunk, chunk_axis="n")
    assert wan_kn_tile_pack.has_packed_weight(lin_nk, subchunks=False) is True
    assert torch.equal(c_nk, c_kn)
    assert wan_kn_tile_pack.packed_weight(lin_kn, chunk, chunk_axis="n") is c_kn

    s_nk = wan_kn_tile_pack.packed_weight_subchunks(lin_nk, chunk, sub)
    s_kn = wan_kn_tile_pack.packed_weight_subchunks(lin_kn, chunk, sub)
    assert wan_kn_tile_pack.has_packed_weight(lin_nk, subchunks=True) is True
    assert torch.equal(s_nk, s_kn)
    assert set(lin_kn.state_dict().keys()) == {"weight"}

    # Weight reload invalidates cache.
    lin_kn.weight = torch.nn.Parameter(torch.randn(k, n, dtype=torch.bfloat16))
    assert wan_kn_tile_pack.packed_weight(lin_kn, chunk, chunk_axis="n") is not c_kn

    # Contradictory WEIGHT_FLIPPED_ATTR=True and KEEP_VLLM_LAYOUT_ATTR=True rejected.
    lin_bad = torch.nn.Linear(k, n, bias=False, dtype=torch.bfloat16)
    setattr(lin_bad, WEIGHT_FLIPPED_ATTR, True)
    setattr(lin_bad, KEEP_VLLM_LAYOUT_ATTR, True)
    with pytest.raises(ValueError, match="Contradictory layout"):
        wan_kn_tile_pack.packed_weight(lin_bad, chunk, chunk_axis="n")


# ---------------------------------------------------------------------------
# patches.wan_ffn_megakernel hooks, fallbacks, and replace_weights safety
# ---------------------------------------------------------------------------


class _DummyProj(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, *, flipped: bool = False) -> None:
        super().__init__()
        self.tp_size = 1
        self.quant_method = None
        w = torch.randn(out_dim, in_dim, dtype=torch.bfloat16) * (in_dim**-0.5)
        if flipped:
            w = w.t().contiguous()
            setattr(self, WEIGHT_FLIPPED_ATTR, True)
        self._flipped = flipped
        self.weight = nn.Parameter(w)
        self.bias = nn.Parameter(torch.randn(out_dim, dtype=torch.bfloat16) * 0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_nk = self.weight.t() if self._flipped else self.weight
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


class _DummyAdaLayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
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


class _DummyWanBlock(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, *, flipped: bool = False) -> None:
        super().__init__()
        self.norm3 = _DummyAdaLayerNorm(dim, eps=1e-6)
        self.ffn = _DummyFeedForward(dim, ffn_dim, flipped=flipped)
        self.scale_shift_table = nn.Parameter(
            torch.randn(1, 6, dim, dtype=torch.bfloat16) * 0.1
        )

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        if temb.ndim == 4:
            _, _, _, c_shift, c_scale, c_gate = (
                self.scale_shift_table.unsqueeze(0) + temb
            ).chunk(6, dim=2)
            c_shift = c_shift.squeeze(2)
            c_scale = c_scale.squeeze(2)
            c_gate = c_gate.squeeze(2)
        else:
            _, _, _, c_shift, c_scale, c_gate = (self.scale_shift_table + temb).chunk(
                6, dim=1
            )
        norm_hs = self.norm3(hidden_states, c_scale, c_shift).type_as(hidden_states)
        ff_out = self.ffn(norm_hs)
        return (hidden_states + ff_out * c_gate).type_as(hidden_states)


def test_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(wan_ffn_megakernel.WAN_MK_FFN_ENV, raising=False)
    assert wan_ffn_megakernel.patch_wan_ffn_megakernel() is False


def test_nouter_cfg_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for suffix in (
        "BM_UP",
        "BN_UP",
        "BK_UP",
        "BM_DN",
        "BN_DN",
        "BK_DN",
        "SUB_M_DN",
        "SUB_N_DN",
        "PREFETCH_W_DN",
        "LP",
        "NORM_1PASS",
        "GELU",
    ):
        monkeypatch.delenv(
            f"{wan_ffn_megakernel.WAN_MK_FFN_ENV}_{suffix}", raising=False
        )

    cfg = wan_ffn_megakernel._nouter_cfg()
    assert (cfg.bm_up, cfg.bn_up, cfg.bk_up) == (512, 1536, 1024)
    assert (cfg.bm_dn, cfg.bn_dn, cfg.bk_dn) == (512, 1024, 1536)
    assert (cfg.sub_m_dn, cfg.sub_n_dn, cfg.prefetch_w_dn) == (512, 512, True)
    assert cfg.sub_n_up == 512
    assert cfg.norm_rows == 16
    assert cfg.gelu_impl == "logistic"
    assert cfg.one_pass_norm is False

    monkeypatch.setenv(f"{wan_ffn_megakernel.WAN_MK_FFN_ENV}_NORM_1PASS", "1")
    assert wan_ffn_megakernel._nouter_cfg().one_pass_norm is True

    monkeypatch.setenv(f"{wan_ffn_megakernel.WAN_MK_FFN_ENV}_GELU", "bad_gelu")
    with pytest.raises(ValueError, match="bad_gelu"):
        wan_ffn_megakernel._nouter_cfg()


def test_pending_ffn_contract() -> None:
    x = torch.ones(1, 4, 8, dtype=torch.bfloat16)
    gate = torch.full((1, 1, 8), 2.0, dtype=torch.bfloat16)
    pending = wan_ffn_megakernel._PendingFfn(lambda rx, rg: rx + rg, x)
    assert torch.equal(x + pending * gate, x + gate)

    p2 = wan_ffn_megakernel._PendingFfn(lambda rx, rg: rx + rg, x)
    _ = p2 * gate
    with pytest.raises(RuntimeError, match="gated twice"):
        _ = p2 * gate

    p3 = wan_ffn_megakernel._PendingFfn(lambda rx, rg: rx + rg, x)
    with pytest.raises(RuntimeError, match="block forward is not"):
        _ = x.clone() + p3 * gate


@pytest.mark.parametrize("flipped", [False, True])
def test_install_ffn_s600_parity_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch, flipped: bool
) -> None:
    torch.manual_seed(11)
    dim, ffn_dim = 256, 512
    cfg = _small_cfg(
        bm=512,
        bn_dn=256,
        sub_m_dn=512,
        sub_n_dn=256,
        prefetch_w_dn=True,
        one_pass_norm=True,
    )
    block = _DummyWanBlock(dim, ffn_dim, flipped=flipped)

    # Stock reference for S=600 (non-512-multiple) and S=192 (< 512).
    hs_600 = torch.randn(1, 600, dim, dtype=torch.bfloat16)
    hs_192 = torch.randn(1, 192, dim, dtype=torch.bfloat16)
    temb = torch.randn(1, 6, dim, dtype=torch.bfloat16) * 0.2
    with torch.no_grad():
        ref_600 = block(hs_600, temb)
        ref_192 = block(hs_192, temb)

    op_calls: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = []

    def _cpu_op_factory(op_cfg, chunk_packed=True):
        del chunk_packed

        def _run(x, scale, shift, gate, w_up, b_up, w_dn, b_dn, eps):
            op_calls.append((x.shape[1], tuple(w_up.shape), tuple(w_dn.shape)))

            def _to_j(t: torch.Tensor) -> jax.Array:
                return jnp.asarray(
                    t.detach().to(torch.float32).numpy(),
                    dtype=jnp.float32 if t.dtype == torch.float32 else jnp.bfloat16,
                )

            out = ffn_nouter_v2.wan_ffn_nouter_v2(
                _to_j(x),
                _to_j(scale),
                _to_j(shift),
                _to_j(gate),
                _to_j(w_up),
                _to_j(b_up),
                _to_j(w_dn),
                _to_j(b_dn),
                eps=eps,
                cfg=op_cfg,
                interpret=True,
            )
            return torch.from_numpy(np.asarray(out, dtype=np.float32)).to(x.dtype)

        return _run

    monkeypatch.setattr(ffn_nouter_v2, "wan_ffn_nouter_v2_op", _cpu_op_factory)
    wan_ffn_megakernel._install_ffn(block, cfg=cfg, replace_weights=False)

    with torch.no_grad():
        # S=600 (>= 512, non-512-multiple) triggers megakernel and matches stock parity.
        out_600 = block(_FakeTpuTensor(hs_600), _FakeTpuTensor(temb))
        assert op_calls == [(600, (2, 256, 256), (1, 1, 512, 256))]
        rel_l2 = float(
            torch.linalg.norm((out_600 - ref_600).float())
            / torch.linalg.norm(ref_600.float())
        )
        assert rel_l2 < 5e-3, f"rel_l2={rel_l2:.4e}"

        # S=192 (< 512) cleanly falls back to stock without invoking megakernel
        # because replace_weights=False preserves the original linear weights.
        out_192 = block(_FakeTpuTensor(hs_192), _FakeTpuTensor(temb))
        assert len(op_calls) == 1
        assert torch.equal(out_192, ref_192)

        # TI2V temb.ndim == 4 cleanly falls back.
        temb_4d = torch.randn(1, 600, 6, dim, dtype=torch.bfloat16) * 0.2
        _ = block(_FakeTpuTensor(hs_600), _FakeTpuTensor(temb_4d))
        assert len(op_calls) == 1

        # FP32 input falls back.
        block.float()
        _ = block(_FakeTpuTensor(hs_600.float()), _FakeTpuTensor(temb.float()))
        assert len(op_calls) == 1
        block.bfloat16()

        # tp_size != 1 falls back.
        block.ffn.net_2.tp_size = 2
        _ = block(_FakeTpuTensor(hs_600), _FakeTpuTensor(temb))
        assert len(op_calls) == 1
        block.ffn.net_2.tp_size = 1

        # Non-Unquantized quant_method falls back.
        class _FakeQuantMethod:
            pass

        block.ffn.net_2.quant_method = _FakeQuantMethod()
        _ = block(_FakeTpuTensor(hs_600), _FakeTpuTensor(temb))
        assert len(op_calls) == 1
        block.ffn.net_2.quant_method = None

        # Non-BF16 bias falls back cleanly to stock F.linear (never invokes op).
        orig_dn_bias = block.ffn.net_2.bias
        block.ffn.net_2.bias = nn.Parameter(orig_dn_bias.detach().float())
        with pytest.raises(RuntimeError, match="same dtype"):
            _ = block(_FakeTpuTensor(hs_600), _FakeTpuTensor(temb))
        assert len(op_calls) == 1
        block.ffn.net_2.bias = orig_dn_bias

    # Autograd falls back.
    with torch.enable_grad():
        _ = block(_FakeTpuTensor(hs_600), _FakeTpuTensor(temb))
        assert len(op_calls) == 1


def test_fallback_after_released_weights_raises_clear_error() -> None:
    """When replace_weights=True freed linear weights, fallback raises clearly."""
    dim, ffn_dim = 256, 512
    cfg = _small_cfg(bm=512, bn_dn=256, sub_m_dn=512, sub_n_dn=256, prefetch_w_dn=True)
    block = _DummyWanBlock(dim, ffn_dim)
    wan_ffn_megakernel._install_ffn(block, cfg=cfg, replace_weights=True)

    hs_192 = torch.randn(1, 192, dim, dtype=torch.bfloat16)
    temb = torch.randn(1, 6, dim, dtype=torch.bfloat16) * 0.2
    # Before any large request releases weights, fallback still succeeds.
    with torch.no_grad():
        out_pre = block(_FakeTpuTensor(hs_192), _FakeTpuTensor(temb))
    assert out_pre.shape == (1, 192, dim)

    # Simulate weight release sentinel from _maybe_sync_and_release(replace=True).
    block.ffn.net_0.proj._parameters["weight"] = nn.Parameter(
        torch.empty(0, dtype=torch.bfloat16), requires_grad=False
    )
    with (
        torch.no_grad(),
        pytest.raises(RuntimeError, match=r"REPLACE_WEIGHTS.*trigger:.*seq_len >= 512"),
    ):
        _ = block(_FakeTpuTensor(hs_192), _FakeTpuTensor(temb))


def test_has_valid_bias_dtype_and_device_guards() -> None:
    bf16_mod = types.SimpleNamespace(bias=torch.zeros(8, dtype=torch.bfloat16))
    fp32_mod = types.SimpleNamespace(bias=torch.zeros(8, dtype=torch.float32))
    assert wan_ffn_megakernel._has_valid_bias(bf16_mod, torch.device("cpu")) is True
    assert wan_ffn_megakernel._has_valid_bias(fp32_mod, torch.device("cpu")) is False
    assert wan_ffn_megakernel._has_valid_bias(bf16_mod, torch.device("meta")) is False


def test_packed_weight_and_subchunks_repack_on_inplace_mutation() -> None:
    """In-place mutation (e.g. LoRA merge or load_state_dict) must invalidate cache."""
    n, k, chunk, sub = 32, 16, 16, 8
    lin = torch.nn.Linear(k, n, bias=False, dtype=torch.bfloat16)
    lin.weight = torch.nn.Parameter(torch.randn(n, k, dtype=torch.bfloat16))

    c1 = wan_kn_tile_pack.packed_weight(lin, chunk, chunk_axis="n", replace=False)
    s1 = wan_kn_tile_pack.packed_weight_subchunks(lin, chunk, sub, replace=False)

    with torch.no_grad():
        lin.weight.add_(0.25)

    c2 = wan_kn_tile_pack.packed_weight(lin, chunk, chunk_axis="n", replace=False)
    s2 = wan_kn_tile_pack.packed_weight_subchunks(lin, chunk, sub, replace=False)

    assert c2 is not c1
    assert s2 is not s1
    assert torch.equal(
        c2, wan_kn_tile_pack.pack_kn_chunks(lin.weight, chunk, chunk_axis="n")
    )
    assert torch.equal(s2, wan_kn_tile_pack.pack_kn_subchunks(lin.weight, chunk, sub))
    # Subsequent call without mutation hits cache.
    assert wan_kn_tile_pack.packed_weight(lin, chunk, chunk_axis="n") is c2
    assert wan_kn_tile_pack.packed_weight_subchunks(lin, chunk, sub) is s2


def test_swapped_ffn_submodules_fall_back_to_stock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replacing net_0.proj or net_2 (e.g. LoRA wrapper) must route to stock FFN."""
    dim, ffn_dim = 256, 512
    cfg = _small_cfg(bm=512, bn_dn=256, sub_m_dn=512, sub_n_dn=256, prefetch_w_dn=True)
    block = _DummyWanBlock(dim, ffn_dim)
    hs = torch.randn(1, 512, dim, dtype=torch.bfloat16) * 0.5
    temb = torch.randn(1, 6, dim, dtype=torch.bfloat16) * 0.2

    op_calls = 0

    def _fake_op_factory(op_cfg, chunk_packed=True):
        del op_cfg, chunk_packed

        def _run(x, scale, shift, gate, w_up, b_up, w_dn, b_dn, eps):
            nonlocal op_calls
            op_calls += 1
            return x.clone()

        return _run

    monkeypatch.setattr(ffn_nouter_v2, "wan_ffn_nouter_v2_op", _fake_op_factory)
    wan_ffn_megakernel._install_ffn(block, cfg=cfg, replace_weights=False)

    with torch.no_grad():
        _ = block(_FakeTpuTensor(hs), _FakeTpuTensor(temb))
        assert op_calls == 1

        # Wrap net_2 (simulating BaseLayerWithLoRA replacement).
        orig_net2 = block.ffn.net_2
        lora_calls = 0

        class _LoraWrap(nn.Module):
            def __init__(self, inner: nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                nonlocal lora_calls
                lora_calls += 1
                return self.inner(x) + 0.5

        block.ffn.net_2 = _LoraWrap(orig_net2)
        _, _, _, c_shift, c_scale, c_gate = (block.scale_shift_table + temb).chunk(
            6, dim=1
        )
        out_lora = block(_FakeTpuTensor(hs), _FakeTpuTensor(temb))
        assert op_calls == 1
        assert lora_calls == 1
        expected = (
            hs
            + (
                orig_net2(
                    block.ffn.net_1(
                        block.ffn.net_0(_DummyAdaLayerNorm(dim)(hs, c_scale, c_shift))
                    )
                )
                + 0.5
            )
            * c_gate
        )
        assert torch.allclose(out_lora.float(), expected.float(), atol=1e-3, rtol=1e-3)

        # Restore net_2, wrap net_0.proj, and verify it also falls back.
        block.ffn.net_2 = orig_net2
        block.ffn.net_0.proj = _LoraWrap(block.ffn.net_0.proj)
        _ = block(_FakeTpuTensor(hs), _FakeTpuTensor(temb))
        assert op_calls == 1
        assert lora_calls == 2


def test_patch_skips_when_vmem_exceeds_detected_chip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dataclasses

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    from vllm_omni_torchtpu.kernels.diffusion_attention import block_sizes

    monkeypatch.setenv(wan_ffn_megakernel.WAN_MK_FFN_ENV, "1")
    small = dataclasses.replace(
        block_sizes.V7_SPEC, name="v5e", vmem_bytes=16 * 1024 * 1024
    )
    monkeypatch.setattr(block_sizes, "detect_spec", lambda: small)
    warnings: list[str] = []
    monkeypatch.setattr(
        wan_ffn_megakernel.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args),
    )

    orig_fwd = WanTransformerBlock.forward
    assert wan_ffn_megakernel.patch_wan_ffn_megakernel() is False
    assert WanTransformerBlock.forward is orig_fwd
    assert len(warnings) == 1
    assert "59 MiB VMEM" in warnings[0] and "v5e VMEM (16 MiB)" in warnings[0]


def test_unexpected_gate_shape_falls_back_when_weights_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dim, ffn_dim = 256, 512
    cfg = _small_cfg(bm=512, bn_dn=256, sub_m_dn=512, sub_n_dn=256, prefetch_w_dn=True)
    block = _DummyWanBlock(dim, ffn_dim)
    monkeypatch.setattr(
        ffn_nouter_v2,
        "wan_ffn_nouter_v2_op",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("op must not run")),
    )
    wan_ffn_megakernel._install_ffn(block, cfg=cfg, replace_weights=False)

    hs = _FakeTpuTensor(torch.randn(1, 512, dim, dtype=torch.bfloat16))
    scale = _FakeTpuTensor(torch.randn(1, 1, dim, dtype=torch.bfloat16))
    shift = _FakeTpuTensor(torch.randn(1, 1, dim, dtype=torch.bfloat16))
    bad_gate = _FakeTpuTensor(torch.randn(1, 512, dim, dtype=torch.bfloat16))
    with torch.no_grad():
        norm_hs = block.norm3(hs, scale, shift)
        out = hs + block.ffn(norm_hs) * bad_gate
    assert out.shape == (1, 512, dim)


def test_real_wan_transformer_block_drift_guard_and_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Instantiate real WanTransformerBlock, apply patch, and verify parity."""
    from vllm.config import DeviceConfig, VllmConfig
    from vllm.platforms import current_platform
    from vllm.utils.network_utils import get_open_port
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.distributed import parallel_state as ps
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        ColumnParallelGELU,
        WanTransformerBlock,
    )

    class _ZeroAttn(nn.Module):
        def forward(self, hidden_states: torch.Tensor, *args: Any) -> torch.Tensor:
            del args
            return torch.zeros_like(hidden_states)

    plat = ps.current_omni_platform
    monkeypatch.setattr(plat, "get_device_count", lambda: 1)
    monkeypatch.setattr(plat, "get_torch_device", lambda *a, **kw: torch.device("cpu"))
    monkeypatch.setattr(plat, "set_device", lambda *a, **kw: None)
    monkeypatch.setattr(
        plat,
        "get_diffusion_attn_backend_cls",
        lambda *a, **kw: "vllm_omni_torchtpu.attention.TpuSDPABackend",
    )
    monkeypatch.setattr(current_platform, "is_out_of_tree", lambda: False)

    # Isolate WanTransformerBlock.forward patching across the test, and undo
    # _patch_wan_ffn_gelu_fence so the CPU reference pass does not invoke the
    # TPU-only optimization_barrier custom op installed by tests/conftest.py.
    monkeypatch.setattr(
        ColumnParallelGELU,
        "forward",
        getattr(ColumnParallelGELU, "_tpu_orig_forward", ColumnParallelGELU.forward),
    )
    orig_cls_fwd = getattr(
        WanTransformerBlock,
        wan_ffn_megakernel._ORIG_ATTR,
        WanTransformerBlock.forward,
    )
    monkeypatch.setattr(WanTransformerBlock, "forward", orig_cls_fwd)
    if hasattr(WanTransformerBlock, wan_ffn_megakernel._ORIG_ATTR):
        monkeypatch.delattr(WanTransformerBlock, wan_ffn_megakernel._ORIG_ATTR)

    dim, ffn_dim, num_heads = 256, 512, 4
    cfg = _small_cfg(bm=512, bn_dn=256, sub_m_dn=512, sub_n_dn=256, prefetch_w_dn=True)
    monkeypatch.setenv(wan_ffn_megakernel.WAN_MK_FFN_ENV, "1")
    monkeypatch.setattr(wan_ffn_megakernel, "_nouter_cfg", lambda: cfg)

    op_calls: list[int] = []

    def _cpu_op_factory(op_cfg, chunk_packed=True):
        del chunk_packed

        def _run(x, scale, shift, gate, w_up, b_up, w_dn, b_dn, eps):
            op_calls.append(int(x.shape[1]))

            def _to_j(t: torch.Tensor) -> jax.Array:
                return jnp.asarray(
                    t.detach().to(torch.float32).numpy(),
                    dtype=jnp.float32 if t.dtype == torch.float32 else jnp.bfloat16,
                )

            out = ffn_nouter_v2.wan_ffn_nouter_v2(
                _to_j(x),
                _to_j(scale),
                _to_j(shift),
                _to_j(gate),
                _to_j(w_up),
                _to_j(b_up),
                _to_j(w_dn),
                _to_j(b_dn),
                eps=eps,
                cfg=op_cfg,
                interpret=True,
            )
            return torch.from_numpy(np.asarray(out, dtype=np.float32)).to(x.dtype)

        return _run

    monkeypatch.setattr(ffn_nouter_v2, "wan_ffn_nouter_v2_op", _cpu_op_factory)

    owns_dist = not torch.distributed.is_initialized()
    if owns_dist:
        ps.init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{get_open_port()}",
            backend="gloo",
        )
    owns_mp = not ps.model_parallel_is_initialized()
    if owns_mp:
        ps.initialize_model_parallel(tensor_parallel_size=1, pipeline_parallel_size=1)
    try:
        vcfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
        with set_forward_context(
            vllm_config=vcfg, omni_diffusion_config=OmniDiffusionConfig()
        ):
            torch.manual_seed(7)
            block = (
                WanTransformerBlock(dim=dim, ffn_dim=ffn_dim, num_heads=num_heads)
                .to(torch.bfloat16)
                .eval()
            )
            block.attn1 = _ZeroAttn()
            block.attn2 = _ZeroAttn()
            with torch.no_grad():
                for p in block.parameters():
                    if p.ndim >= 2:
                        p.normal_(0.0, 0.05)
                    else:
                        p.normal_(0.0, 0.02)

            hs = torch.randn(1, 512, dim, dtype=torch.bfloat16) * 0.5
            enc = torch.randn(1, 4, dim, dtype=torch.bfloat16) * 0.5
            temb = torch.randn(1, 6, dim, dtype=torch.bfloat16) * 0.2
            rope = (
                torch.ones(1, 512, 1, dim // num_heads // 2),
                torch.zeros(1, 512, 1, dim // num_heads // 2),
            )

            with torch.no_grad():
                ref = block(hs, enc, temb, rope)

            assert wan_ffn_megakernel.patch_wan_ffn_megakernel() is True
            with torch.no_grad():
                got = block(
                    _FakeTpuTensor(hs),
                    _FakeTpuTensor(enc),
                    _FakeTpuTensor(temb),
                    rope,
                )
            assert op_calls == [512]
            rel_l2 = float(
                torch.linalg.norm((got - ref).float()) / torch.linalg.norm(ref.float())
            )
            assert rel_l2 < 5e-3, f"rel_l2={rel_l2:.4e}"
    finally:
        if owns_mp:
            ps.destroy_model_parallel()
        if owns_dist:
            ps.destroy_distributed_environment()


def test_install_ffn_raises_on_structure_drift() -> None:
    """Missing attributes or unsupported FFN structure raise loudly."""
    from types import SimpleNamespace

    cfg = _small_cfg(bm=512, bn_dn=256, sub_m_dn=512, sub_n_dn=256, prefetch_w_dn=True)

    with pytest.raises(AttributeError):
        wan_ffn_megakernel._install_ffn(
            SimpleNamespace(), cfg=cfg, replace_weights=False
        )

    block_bad_norm = _DummyWanBlock(256, 512)
    block_bad_norm.norm3.elementwise_affine = True
    with pytest.raises(ValueError, match="unsupported WanTransformerBlock"):
        wan_ffn_megakernel._install_ffn(block_bad_norm, cfg=cfg, replace_weights=False)

    block_bad_act = _DummyWanBlock(256, 512)
    block_bad_act.ffn.net_0.approximate = "none"
    with pytest.raises(ValueError, match="unsupported WanTransformerBlock"):
        wan_ffn_megakernel._install_ffn(block_bad_act, cfg=cfg, replace_weights=False)
