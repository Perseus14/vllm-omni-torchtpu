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
"""CPU & TPU unit tests for opt-in ``(K, N)`` packing of ``attn1.to_out``."""

from __future__ import annotations

import math
import os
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
from jax import lax
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    NamedSharding,
    PartitionSpec,
    use_abstract_mesh,
)

try:
    from vllm_torchtpu.layers.adapter.linear_common import (
        KEEP_VLLM_LAYOUT_ATTR,
        WEIGHT_FLIPPED_ATTR,
    )
except ImportError:
    KEEP_VLLM_LAYOUT_ATTR = "_tpu_keep_vllm_weight_layout"
    WEIGHT_FLIPPED_ATTR = "_tpu_weight_flipped"
    for _mod_name in (
        "vllm_torchtpu",
        "vllm_torchtpu.layers",
        "vllm_torchtpu.layers.adapter",
        "vllm_torchtpu.layers.adapter.linear_common",
    ):
        sys.modules.setdefault(_mod_name, types.ModuleType(_mod_name))
    _lc = sys.modules["vllm_torchtpu.layers.adapter.linear_common"]
    _lc.KEEP_VLLM_LAYOUT_ATTR = KEEP_VLLM_LAYOUT_ATTR  # type: ignore[attr-defined]
    _lc.WEIGHT_FLIPPED_ATTR = WEIGHT_FLIPPED_ATTR  # type: ignore[attr-defined]

from vllm_omni_torchtpu.kernels.megakernels import oproj_xattn as ox
from vllm_omni_torchtpu.kernels.megakernels import wan_kn_tile_pack


def _on_tpu() -> bool:
    try:
        return any(getattr(d, "platform", "") == "tpu" for d in jax.devices())
    except RuntimeError:
        return False


@pytest.fixture(autouse=True)
def _isolate_omni_tpu_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith(("VLLM_OMNI_TPU_", "VLLM_OMNI_WAN_")):
            monkeypatch.delenv(key, raising=False)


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


def _patch_fake_tpu_sync_and_empty(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Allow ``_maybe_sync_and_release(replace=True)`` to run on CPU fakes."""
    sync_calls: list[int] = []
    utils_mod = sys.modules.get("vllm_torchtpu.utils")
    if utils_mod is None:
        utils_mod = types.ModuleType("vllm_torchtpu.utils")
        monkeypatch.setitem(sys.modules, "vllm_torchtpu.utils", utils_mod)
    monkeypatch.setattr(
        utils_mod,
        "synchronize_tensors",
        lambda tensors, wait=True: sync_calls.append(len(tensors)),
        raising=False,
    )
    orig_empty = torch.empty

    def _empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        dev = kwargs.get("device")
        if dev is not None and not isinstance(dev, (torch.device, str, int)):
            kwargs["device"] = "cpu"
            return _FakeTpuTensor(orig_empty(*args, **kwargs))
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _empty)
    return sync_calls


class _DummyLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        has_bias: bool = True,
        flipped: bool = False,
        return_bias: bool = False,
        skip_bias_add: bool = False,
        fake_tpu: bool = False,
    ) -> None:
        super().__init__()
        self.tp_size = 1
        self.quant_method = None
        self.return_bias = return_bias
        self.skip_bias_add = skip_bias_add
        self._flipped = flipped
        w = torch.randn(out_features, in_features, dtype=torch.bfloat16) * 0.05
        if flipped:
            w = w.t().contiguous()
            setattr(self, WEIGHT_FLIPPED_ATTR, True)
        if fake_tpu:
            w = _FakeTpuTensor(w)
        self.weight = nn.Parameter(w, requires_grad=False)
        if has_bias:
            b = torch.randn(out_features, dtype=torch.bfloat16) * 0.02
            if fake_tpu:
                b = _FakeTpuTensor(b)
            self.bias = nn.Parameter(b, requires_grad=False)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> Any:
        w_nk = self.weight.t() if self._flipped else self.weight
        lin_bias = None if self.skip_bias_add else self.bias
        out = F.linear(x, w_nk, lin_bias)
        if self.return_bias:
            return out, (self.bias if self.skip_bias_add else None)
        return out


def test_oproj_kn_flag_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ox.WAN_OPROJ_KN_ENV, raising=False)
    assert ox.wan_oproj_kn_enabled() is False

    monkeypatch.setenv(ox.WAN_OPROJ_KN_ENV, "0")
    assert ox.wan_oproj_kn_enabled() is False

    monkeypatch.setenv(ox.WAN_OPROJ_KN_ENV, "1")
    assert ox.wan_oproj_kn_enabled() is True


@pytest.mark.parametrize("is_flipped", [False, True])
def test_packed_kn_2d_both_layouts_and_cache_invalidation(is_flipped: bool) -> None:
    torch.manual_seed(7)
    n, k = 32, 16
    w_nk = torch.randn(n, k, dtype=torch.bfloat16)

    lin = nn.Linear(k, n, bias=False, dtype=torch.bfloat16)
    lin.weight = nn.Parameter(
        w_nk.t().contiguous() if is_flipped else w_nk.clone(), requires_grad=False
    )
    if is_flipped:
        setattr(lin, WEIGHT_FLIPPED_ATTR, True)

    assert wan_kn_tile_pack.has_packed_weight(lin, flat_2d=True) is False
    assert wan_kn_tile_pack.get_cached_kn_2d(lin) is None

    w_kn = wan_kn_tile_pack.packed_kn_2d(lin, replace=False)
    assert w_kn.shape == (k, n)
    assert w_kn.is_contiguous()
    assert torch.equal(w_kn, w_nk.t())
    assert wan_kn_tile_pack.has_packed_weight(lin, flat_2d=True) is True
    assert wan_kn_tile_pack.get_cached_kn_2d(lin) is w_kn
    assert wan_kn_tile_pack.packed_kn_2d(lin, replace=False) is w_kn
    # Tuple layout keeps packed tensor at index 1 and avoids polluting state_dict.
    cached = getattr(lin, wan_kn_tile_pack._PACKED_2D_ATTR)
    assert cached[1] is w_kn
    assert set(lin.state_dict().keys()) == {"weight"}

    # In-place mutation invalidates cache.
    with torch.no_grad():
        lin.weight.add_(0.25)
    assert wan_kn_tile_pack.get_cached_kn_2d(lin) is None
    w_kn_mut = wan_kn_tile_pack.packed_kn_2d(lin, replace=False)
    assert w_kn_mut is not w_kn

    # Swapping parameter (load_state_dict / reload) invalidates cache.
    lin.weight = nn.Parameter(torch.randn_like(lin.weight), requires_grad=False)
    assert wan_kn_tile_pack.get_cached_kn_2d(lin) is None
    w_kn_new = wan_kn_tile_pack.packed_kn_2d(lin, replace=False)
    assert w_kn_new is not w_kn_mut

    # Contradictory WEIGHT_FLIPPED_ATTR and KEEP_VLLM_LAYOUT_ATTR rejected.
    lin_bad = nn.Linear(k, n, bias=False, dtype=torch.bfloat16)
    setattr(lin_bad, WEIGHT_FLIPPED_ATTR, True)
    setattr(lin_bad, KEEP_VLLM_LAYOUT_ATTR, True)
    with pytest.raises(ValueError, match="Contradictory layout"):
        wan_kn_tile_pack.packed_kn_2d(lin_bad)


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("return_bias,skip_bias_add", [(False, False), (True, True)])
def test_oproj_kn_wrapper_fallback_numerical_equivalence(
    monkeypatch: pytest.MonkeyPatch,
    replace: bool,
    return_bias: bool,
    skip_bias_add: bool,
) -> None:
    torch.manual_seed(11)
    sync_calls = _patch_fake_tpu_sync_and_empty(monkeypatch)
    dim = 64
    lin = _DummyLinear(
        dim,
        dim,
        has_bias=True,
        return_bias=return_bias,
        skip_bias_add=skip_bias_add,
        fake_tpu=True,
    )
    w_nk_ref = lin.weight.as_subclass(torch.Tensor).clone()

    x_192 = _FakeTpuTensor(torch.randn(1, 192, dim, dtype=torch.bfloat16))
    x_512 = _FakeTpuTensor(torch.randn(1, 512, dim, dtype=torch.bfloat16))
    with torch.no_grad():
        ref_192 = lin(x_192)
        ref_512 = lin(x_512)

    res_pre = ox._get_linear_weight_and_bias(lin)
    assert res_pre is not None and res_pre[2] is False

    w_kn, packed_ok = ox._maybe_pack_oproj_kn(lin, lin.weight, replace=replace)
    assert packed_ok is True
    assert torch.equal(w_kn.as_subclass(torch.Tensor), w_nk_ref.t())
    assert sync_calls == [1]

    if replace:
        assert lin.weight.numel() == 0
    else:
        assert lin.weight.numel() == dim * dim

    # _get_linear_weight_and_bias continues returning (w_kn, bias, True) after replace.
    res_post = ox._get_linear_weight_and_bias(lin)
    assert res_post is not None
    assert res_post[0] is w_kn
    assert res_post[1] is lin.bias
    assert res_post[2] is True

    # Fallback calls to lin(x) remain numerically identical to stock (N, K) F.linear.
    with torch.no_grad():
        got_192 = lin(x_192)
        got_512 = lin(x_512)
    if return_bias:
        assert torch.allclose(
            got_192[0].as_subclass(torch.Tensor).float(),
            ref_192[0].as_subclass(torch.Tensor).float(),
            atol=1e-2,
            rtol=1e-2,
        )
        assert got_192[1] is ref_192[1]
        assert torch.allclose(
            got_512[0].as_subclass(torch.Tensor).float(),
            ref_512[0].as_subclass(torch.Tensor).float(),
            atol=1e-2,
            rtol=1e-2,
        )
        assert got_512[1] is ref_512[1]
    else:
        assert torch.allclose(
            got_192.as_subclass(torch.Tensor).float(),
            ref_192.as_subclass(torch.Tensor).float(),
            atol=1e-2,
            rtol=1e-2,
        )
        assert torch.allclose(
            got_512.as_subclass(torch.Tensor).float(),
            ref_512.as_subclass(torch.Tensor).float(),
            atol=1e-2,
            rtol=1e-2,
        )

    # Weight reload invalidates cache; wrapper falls back cleanly and repacks on demand.
    new_w = _FakeTpuTensor(torch.randn(dim, dim, dtype=torch.bfloat16) * 0.05)
    lin.weight = nn.Parameter(new_w, requires_grad=False)
    assert wan_kn_tile_pack.get_cached_kn_2d(lin) is None
    with torch.no_grad():
        got_reloaded = lin(x_192)
        expected_reloaded = F.linear(
            x_192.as_subclass(torch.Tensor),
            new_w.as_subclass(torch.Tensor),
            None if skip_bias_add else lin.bias.as_subclass(torch.Tensor),
        )
        got_t = got_reloaded[0] if return_bias else got_reloaded
        assert torch.equal(got_t.as_subclass(torch.Tensor), expected_reloaded)


def test_oproj_kn_eligibility_guards() -> None:
    dim = 32
    lin_keep = _DummyLinear(dim, dim, fake_tpu=True)
    setattr(lin_keep, KEEP_VLLM_LAYOUT_ATTR, True)
    assert ox._is_oproj_kn_eligible(lin_keep) is False

    lin_flipped = _DummyLinear(dim, dim, flipped=True, fake_tpu=True)
    assert ox._is_oproj_kn_eligible(lin_flipped) is False

    lin_tp = _DummyLinear(dim, dim, fake_tpu=True)
    lin_tp.tp_size = 2
    assert ox._is_oproj_kn_eligible(lin_tp) is False

    lin_quant = _DummyLinear(dim, dim, fake_tpu=True)
    lin_quant.quant_method = types.SimpleNamespace()
    assert ox._is_oproj_kn_eligible(lin_quant) is False


def test_oproj_reva2a_kn_vs_nk_lowering_and_math_equivalence() -> None:
    """Verify TPU lowering for both ``weights_kn`` layouts and exact math parity."""
    dim, seq_len = 5120, 1024
    k_u = dim // 2
    abstract_mesh = AbstractMesh(
        (2,), ("uly",), abstract_device=AbstractDevice("TPU v5e", 1, "tpu")
    )
    spec_ring = PartitionSpec("uly", None, None, None)
    spec_rep = PartitionSpec()

    def _trace(weights_kn: bool) -> Any:
        def _run(out_ring, w_o, b_o, x_res, gate):
            return jax.shard_map(
                lambda o_s, w_s, b_s, x_s, g_s: ox.oproj_reva2a_bhsd(
                    o_s[0],
                    w_s,
                    b_s,
                    x_s,
                    g_s,
                    weights_kn=weights_kn,
                    uly_axis="uly",
                    interpret=False,
                )[None],
                mesh=abstract_mesh,
                in_specs=(spec_ring, spec_rep, spec_rep, spec_rep, spec_rep),
                out_specs=spec_rep,
                check_vma=False,
            )(out_ring, w_o, b_o, x_res, gate)

        jitted = jax.jit(_run)
        args = (
            jax.ShapeDtypeStruct(
                (2, 2, k_u, seq_len),
                jnp.bfloat16,
                sharding=NamedSharding(abstract_mesh, spec_ring),
            ),
            jax.ShapeDtypeStruct(
                (dim, dim),
                jnp.bfloat16,
                sharding=NamedSharding(abstract_mesh, spec_rep),
            ),
            jax.ShapeDtypeStruct(
                (dim,),
                jnp.bfloat16,
                sharding=NamedSharding(abstract_mesh, spec_rep),
            ),
            jax.ShapeDtypeStruct(
                (seq_len, dim),
                jnp.bfloat16,
                sharding=NamedSharding(abstract_mesh, spec_rep),
            ),
            jax.ShapeDtypeStruct(
                (1, dim),
                jnp.bfloat16,
                sharding=NamedSharding(abstract_mesh, spec_rep),
            ),
        )
        with use_abstract_mesh(abstract_mesh):
            return jitted.trace(*args).lower(lowering_platforms=("tpu",))

    lowered_nk = _trace(False)
    lowered_kn = _trace(True)
    assert "tpu_custom_call" in lowered_nk.as_text()
    assert "tpu_custom_call" in lowered_kn.as_text()

    # Exact dot_general contraction parity between _TN_DIM_NUMBERS (K, N) and
    # _KN_T_DIM_NUMBERS (N, K) over tiled K_u splits and BF16 epilogue.
    rng = np.random.default_rng(123)
    d_small, bm_small = 256, 64
    ku_small = d_small // 2
    bk_step = 64
    own = jnp.asarray(
        (rng.standard_normal((ku_small, bm_small)) * 0.2).astype(np.float32)
    ).astype(jnp.bfloat16)
    peer = jnp.asarray(
        (rng.standard_normal((ku_small, bm_small)) * 0.2).astype(np.float32)
    ).astype(jnp.bfloat16)
    w_nk = jnp.asarray(
        (rng.standard_normal((d_small, d_small)) * 0.05).astype(np.float32)
    ).astype(jnp.bfloat16)
    w_kn = w_nk.T
    b_o = jnp.asarray(
        (rng.standard_normal((1, d_small)) * 0.02).astype(np.float32)
    ).astype(jnp.bfloat16)
    gate = jnp.asarray(
        (rng.standard_normal((1, d_small)) * 0.3).astype(np.float32)
    ).astype(jnp.bfloat16)
    x_res = jnp.asarray(
        (rng.standard_normal((bm_small, d_small)) * 0.4).astype(np.float32)
    ).astype(jnp.bfloat16)

    def _compute(weights_kn: bool, w: jax.Array) -> jax.Array:
        acc = jnp.zeros((bm_small, d_small), dtype=jnp.float32)
        for ki in range(ku_small // bk_step):
            k_sl = slice(ki * bk_step, (ki + 1) * bk_step)
            k_own = slice(ki * bk_step, (ki + 1) * bk_step)
            k_peer = slice(ku_small + ki * bk_step, ku_small + (ki + 1) * bk_step)
            if weights_kn:
                acc = acc + lax.dot_general(
                    own[k_sl, :],
                    w[k_own, :],
                    ox._TN_DIM_NUMBERS,
                    preferred_element_type=jnp.float32,
                )
                acc = acc + lax.dot_general(
                    peer[k_sl, :],
                    w[k_peer, :],
                    ox._TN_DIM_NUMBERS,
                    preferred_element_type=jnp.float32,
                )
            else:
                acc = acc + lax.dot_general(
                    own[k_sl, :],
                    w[:, k_own],
                    ox._KN_T_DIM_NUMBERS,
                    preferred_element_type=jnp.float32,
                )
                acc = acc + lax.dot_general(
                    peer[k_sl, :],
                    w[:, k_peer],
                    ox._KN_T_DIM_NUMBERS,
                    preferred_element_type=jnp.float32,
                )
        o_bf16 = acc.astype(jnp.bfloat16) + b_o
        return x_res + o_bf16 * gate

    out_nk = _compute(False, w_nk)
    out_kn = _compute(True, w_kn)
    assert bool(jnp.array_equal(out_nk, out_kn))


@pytest.mark.skipif(not _on_tpu(), reason="pltpu.emit_pipeline requires TPU")
def test_oproj_reva2a_tpu_kn_vs_nk_parity() -> None:
    devs = jax.devices()
    if len(devs) < 2:
        pytest.skip("Need at least 2 TPU devices for uly=2")
    mesh = jax.sharding.Mesh(np.array(devs[:2]), ("uly",))
    spec_ring = PartitionSpec("uly", None, None, None)
    spec_rep = PartitionSpec()
    dim, seq_len = 5120, 1024
    k_u = dim // 2
    rng = np.random.default_rng(7)
    out_ring = jnp.asarray(
        (rng.standard_normal((2, 2, k_u, seq_len)) * 0.2).astype(np.float32)
    ).astype(jnp.bfloat16)
    w_nk = jnp.asarray(
        (rng.standard_normal((dim, dim)) * 0.02).astype(np.float32)
    ).astype(jnp.bfloat16)
    w_kn = w_nk.T
    b_o = jnp.asarray((rng.standard_normal((dim,)) * 0.02).astype(np.float32)).astype(
        jnp.bfloat16
    )
    x_res = jnp.asarray(
        (rng.standard_normal((seq_len, dim)) * 0.4).astype(np.float32)
    ).astype(jnp.bfloat16)
    gate = jnp.asarray((rng.standard_normal((1, dim)) * 0.3).astype(np.float32)).astype(
        jnp.bfloat16
    )

    def _run(weights_kn: bool, w: jax.Array) -> jax.Array:
        return jax.shard_map(
            lambda o_s: ox.oproj_reva2a_bhsd(
                o_s[0],
                w,
                b_o,
                x_res,
                gate,
                weights_kn=weights_kn,
                uly_axis="uly",
            )[None],
            mesh=mesh,
            in_specs=(spec_ring,),
            out_specs=spec_rep,
            check_vma=False,
        )(out_ring)

    y_nk = _run(False, w_nk)
    y_kn = _run(True, w_kn)
    diff = np.max(np.abs(np.asarray(y_nk, np.float32) - np.asarray(y_kn, np.float32)))
    assert float(diff) == 0.0


@pytest.mark.parametrize("oproj_kn_env", ["0", "1"])
def test_patch_wan_mk_oproj_xattn_o1_kn_gating_and_dummy_fallback(
    monkeypatch: pytest.MonkeyPatch, oproj_kn_env: str
) -> None:
    torch.manual_seed(23)
    _patch_fake_tpu_sync_and_empty(monkeypatch)
    dim, head_dim, num_heads = 5120, 128, 40

    # Stub vllm_omni and helper modules so the block-forward hook runs on CPU.
    class _FakeAttnMeta:
        def __init__(
            self,
            attn_mask: Any = None,
            extra: Any = None,
            video_layout: Any = None,
        ) -> None:
            self.attn_mask = attn_mask
            self.extra = extra or {}
            self.video_layout = video_layout

    class _FakeBlock:
        def __init__(self) -> None:
            sst = torch.zeros(1, 6, dim, dtype=torch.bfloat16)
            sst[:, 2, :] = 1.0  # gate_msa = 1.0
            self.scale_shift_table = nn.Parameter(
                _FakeTpuTensor(sst),
                requires_grad=False,
            )
            self.norm1 = lambda x, s, sh: x
            self.norm2 = lambda x: x
            self.norm3 = lambda x, s, sh: x
            self.ffn = lambda x: torch.zeros_like(x)
            self.attn2 = lambda x, enc, meta: torch.zeros_like(x)

            to_out = _DummyLinear(dim, dim, has_bias=True, fake_tpu=True)
            self._w_o1_nk_ref = to_out.weight.as_subclass(torch.Tensor).clone()
            self.attn1 = types.SimpleNamespace(
                to_out=to_out,
                dropout=lambda x: x,
                num_heads=num_heads,
                head_dim=head_dim,
                norm_q=types.SimpleNamespace(
                    variance_epsilon=1e-6,
                    weight=_FakeTpuTensor(torch.ones(dim, dtype=torch.bfloat16)),
                ),
                norm_k=types.SimpleNamespace(
                    variance_epsilon=1e-6,
                    weight=_FakeTpuTensor(torch.ones(dim, dtype=torch.bfloat16)),
                ),
                attn=types.SimpleNamespace(causal=False),
            )
            self.attn1.dropout.p = 0.0

            def _attn1_forward(
                x: torch.Tensor, rotary_emb: Any, attn_metadata: Any
            ) -> torch.Tensor:
                del rotary_emb, attn_metadata
                return self.attn1.dropout(self.attn1.to_out(x))

            self.attn1 = types.SimpleNamespace(
                **self.attn1.__dict__,
                __call__=_attn1_forward,
            )

            class _CallableAttn(types.SimpleNamespace):
                def __call__(self, *args: Any, **kwargs: Any) -> Any:
                    return _attn1_forward(*args, **kwargs)

            self.attn1 = _CallableAttn(**self.attn1.__dict__)

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            temb: torch.Tensor,
            rotary_emb: tuple[torch.Tensor, torch.Tensor],
            hidden_states_mask: torch.Tensor | None = None,
            vsa_dit_seq_shape: tuple[int, int, int] | None = None,
            preserve_vsa_all_blocks: bool = False,
        ) -> torch.Tensor:
            del (
                encoder_hidden_states,
                temb,
                rotary_emb,
                hidden_states_mask,
                vsa_dit_seq_shape,
                preserve_vsa_all_blocks,
            )
            return hidden_states + self.attn1(hidden_states, None, None)

    abs_mod = types.ModuleType("vllm_omni.diffusion.attention.backends.abstract")
    abs_mod.AttentionMetadata = _FakeAttnMeta  # type: ignore[attr-defined]
    abs_mod.VideoTokenLayout = lambda **kw: kw  # type: ignore[attr-defined]
    wan_mod = types.ModuleType("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer")
    wan_mod.WanTransformerBlock = _FakeBlock  # type: ignore[attr-defined]
    for m_name, mod in (
        ("vllm_omni", types.ModuleType("vllm_omni")),
        ("vllm_omni.diffusion", types.ModuleType("vllm_omni.diffusion")),
        (
            "vllm_omni.diffusion.attention",
            types.ModuleType("vllm_omni.diffusion.attention"),
        ),
        (
            "vllm_omni.diffusion.attention.backends",
            types.ModuleType("vllm_omni.diffusion.attention.backends"),
        ),
        ("vllm_omni.diffusion.attention.backends.abstract", abs_mod),
        ("vllm_omni.diffusion.models", types.ModuleType("vllm_omni.diffusion.models")),
        (
            "vllm_omni.diffusion.models.wan2_2",
            types.ModuleType("vllm_omni.diffusion.models.wan2_2"),
        ),
        ("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer", wan_mod),
    ):
        monkeypatch.setitem(sys.modules, m_name, mod)

    import vllm_omni_torchtpu

    ru_mod = types.ModuleType("vllm_omni_torchtpu.ring_ulysses_bhsd")
    ru_mod.ring_ulysses_layout = lambda attn, hs, meta: (2, 2, 2)  # type: ignore[attr-defined]
    ru_mod._ring_padded_kv_seq_len = lambda s, ring_size, uly_size: s * uly_size  # type: ignore[attr-defined]
    ru_mod.can_use_ring_ulysses_bhsd = lambda attn, hs, meta: True  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm_omni_torchtpu.ring_ulysses_bhsd", ru_mod)
    monkeypatch.setattr(vllm_omni_torchtpu, "ring_ulysses_bhsd", ru_mod, raising=False)

    rope_mod = types.ModuleType("vllm_omni_torchtpu.rope")
    rope_mod.can_fuse_qk_norm_rope = lambda attn, hs, rot: True  # type: ignore[attr-defined]
    rope_mod._table_3d = lambda t, s, d: t  # type: ignore[attr-defined]
    rope_mod._wan_prescale_qk_enabled = lambda: False  # type: ignore[attr-defined]
    rope_mod._resolve_softmax_scale = lambda attn: 1.0  # type: ignore[attr-defined]
    rope_mod._get_valid_local_len_tensor = (  # type: ignore[attr-defined]
        lambda attn, s, dev: _FakeTpuTensor(torch.tensor([s], dtype=torch.int32))
    )
    rope_mod._qkv_norm_rope_bhsd_stats_op = (  # type: ignore[attr-defined]
        lambda *a, **kw: lambda qkv, *rest: (
            _FakeTpuTensor(
                torch.zeros(1, num_heads, 1024, head_dim, dtype=torch.bfloat16)
            ),
            _FakeTpuTensor(
                torch.zeros(1, num_heads, 1024, head_dim, dtype=torch.bfloat16)
            ),
            _FakeTpuTensor(
                torch.zeros(1, num_heads, 1024, head_dim, dtype=torch.bfloat16)
            ),
            _FakeTpuTensor(
                torch.zeros(1, num_heads, 2 * head_dim, dtype=torch.float32)
            ),
        )
    )
    rope_mod._wan_qkv_stats_block_rows = lambda: 512  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm_omni_torchtpu.rope", rope_mod)
    monkeypatch.setattr(vllm_omni_torchtpu, "rope", rope_mod, raising=False)

    import vllm_omni_torchtpu.kernels.diffusion_attention as da_pkg

    kern_mod = types.ModuleType("vllm_omni_torchtpu.kernels.diffusion_attention.kernel")
    kern_mod._uly_split_plan = lambda *a: (1, 1)  # type: ignore[attr-defined]
    kern_mod.LOG2_E = math.log2(math.e)  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm_omni_torchtpu.kernels.diffusion_attention.kernel", kern_mod
    )
    monkeypatch.setattr(da_pkg, "kernel", kern_mod, raising=False)

    block = _FakeBlock()
    block.attn1.to_qkv = lambda x: (x, None)

    recorded_calls: list[tuple[bool, torch.Tensor]] = []

    def _fake_reva2a_op(
        outer: int,
        ring_size: int,
        uly_size: int,
        heads: int,
        head_dim_arg: int,
        prescale: bool,
        kv_seq_len: int | None,
        has_precomputed_stats: bool,
        fuse_final_norm: bool,
        weights_kn: bool = True,
    ) -> Any:
        del (
            outer,
            ring_size,
            uly_size,
            heads,
            head_dim_arg,
            prescale,
            kv_seq_len,
            has_precomputed_stats,
            fuse_final_norm,
        )

        def _call(q, k, v, stats, w_o1, b_o1, x_res, gate, scale):
            del q, k, v, stats, b_o1, gate, scale
            recorded_calls.append((weights_kn, w_o1.as_subclass(torch.Tensor).clone()))
            return x_res

        return _call

    monkeypatch.setattr(ox, "_oproj_xattn_ring_attn_reva2a_op", _fake_reva2a_op)
    monkeypatch.setenv(ox.WAN_MK_OPROJ_REVA2A_ENV, "1")
    monkeypatch.setenv(ox.WAN_OPROJ_KN_ENV, oproj_kn_env)
    for env_name in (
        ox.WAN_MK_OPROJ_XATTN_ENV,
        ox.WAN_MK_XATTN_CHAIN_ENV,
        ox.WAN_MK_TO_OUT_RES2_ENV,
        ox.WAN_OPROJ_KN_REPLACE_ENV,
        "VLLM_OMNI_TPU_WAN_MK_QKV",
        "VLLM_OMNI_TPU_WAN_MK_FFN",
        "VLLM_OMNI_TPU_WAN_MK_CROSS_ATTN",
        "VLLM_OMNI_TPU_WAN_MK_CROSS_ATTN_PACK_KN",
        "VLLM_OMNI_TPU_RING_ULYSSES_BHSD",
        "VLLM_OMNI_TPU_ATTN_V4",
    ):
        monkeypatch.delenv(env_name, raising=False)

    hs_192 = _FakeTpuTensor(torch.randn(1, 192, dim, dtype=torch.bfloat16) * 0.2)
    hs_1024 = _FakeTpuTensor(torch.randn(1, 1024, dim, dtype=torch.bfloat16) * 0.2)
    enc = _FakeTpuTensor(torch.zeros(1, 4, dim, dtype=torch.bfloat16))
    temb = _FakeTpuTensor(torch.zeros(1, 6, dim, dtype=torch.bfloat16))
    rot_192 = (
        _FakeTpuTensor(torch.ones(1, 192, 1, head_dim)),
        _FakeTpuTensor(torch.zeros(1, 192, 1, head_dim)),
    )
    rot_1024 = (
        _FakeTpuTensor(torch.ones(1, 1024, 1, head_dim)),
        _FakeTpuTensor(torch.zeros(1, 1024, 1, head_dim)),
    )

    with torch.no_grad():
        ref_dummy_192 = hs_192.as_subclass(torch.Tensor) + F.linear(
            hs_192.as_subclass(torch.Tensor),
            block._w_o1_nk_ref,
            block.attn1.to_out.bias.as_subclass(torch.Tensor),
        )

    ox.patch_wan_mk_oproj_xattn()
    with torch.no_grad():
        # 1. Startup dummy run (S=192): does NOT pack to_out and matches unpatched.
        out_pre_192 = block.forward(hs_192, enc, temb, rot_192)
        assert recorded_calls == []
        assert not wan_kn_tile_pack.has_packed_weight(block.attn1.to_out, flat_2d=True)
        assert torch.allclose(
            out_pre_192.as_subclass(torch.Tensor).float(),
            ref_dummy_192.float(),
            atol=1e-2,
            rtol=1e-2,
        )

        # 2. Real 720p-scale call (S>=1024): dispatches with expected o1_kn.
        _ = block.forward(hs_1024, enc, temb, rot_1024)
        assert len(recorded_calls) == 1
        got_kn, got_w = recorded_calls[0]
        want_kn = oproj_kn_env == "1"
        assert got_kn is want_kn
        expected_w = block._w_o1_nk_ref.t() if want_kn else block._w_o1_nk_ref
        assert torch.equal(got_w, expected_w)
        if want_kn:
            assert block.attn1.to_out.weight.numel() == 0

        # 3. Post-pack fallback at S=192 still produces identical output!
        out_post_192 = block.forward(hs_192, enc, temb, rot_192)
        assert len(recorded_calls) == 1
        assert torch.allclose(
            out_post_192.as_subclass(torch.Tensor).float(),
            ref_dummy_192.float(),
            atol=1e-2,
            rtol=1e-2,
        )


def test_packed_kn_2d_and_oproj_kn_under_inference_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Packing and cache hits work cleanly on inference tensors."""
    torch.manual_seed(37)
    _patch_fake_tpu_sync_and_empty(monkeypatch)
    dim = 64

    with torch.inference_mode():
        w_nk = torch.randn(dim, dim, dtype=torch.bfloat16) * 0.05
        lin_cpu = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
        lin_cpu.weight = nn.Parameter(w_nk.clone(), requires_grad=False)
        assert lin_cpu.weight.is_inference()

        w_kn = wan_kn_tile_pack.packed_kn_2d(lin_cpu, replace=False)
        assert torch.equal(w_kn, w_nk.t())
        assert wan_kn_tile_pack.get_cached_kn_2d(lin_cpu) is w_kn
        assert wan_kn_tile_pack.packed_kn_2d(lin_cpu, replace=False) is w_kn

        w_chunk = wan_kn_tile_pack.packed_weight(
            lin_cpu, 16, chunk_axis="n", replace=False
        )
        assert (
            wan_kn_tile_pack.packed_weight(lin_cpu, 16, chunk_axis="n", replace=False)
            is w_chunk
        )
        w_sub = wan_kn_tile_pack.packed_weight_subchunks(lin_cpu, 16, 8, replace=False)
        assert (
            wan_kn_tile_pack.packed_weight_subchunks(lin_cpu, 16, 8, replace=False)
            is w_sub
        )

        # Now verify oproj_xattn replace=True + cache hit + fallback parity.
        lin_tpu = _DummyLinear(dim, dim, has_bias=True, fake_tpu=True)
        assert lin_tpu.weight.is_inference()
        x = _FakeTpuTensor(torch.randn(1, 192, dim, dtype=torch.bfloat16))
        ref = lin_tpu(x)

        packed_tpu, packed_ok = ox._maybe_pack_oproj_kn(
            lin_tpu, lin_tpu.weight, replace=True
        )
        assert packed_ok is True
        assert lin_tpu.weight.numel() == 0
        assert wan_kn_tile_pack.get_cached_kn_2d(lin_tpu) is packed_tpu

        got_cached = ox._get_linear_weight_and_bias(lin_tpu)
        assert got_cached is not None and got_cached[0] is packed_tpu

        got_fallback = lin_tpu(x)
        assert torch.allclose(
            got_fallback.as_subclass(torch.Tensor).float(),
            ref.as_subclass(torch.Tensor).float(),
            atol=1e-2,
            rtol=1e-2,
        )


def test_oproj_tuning_flags_defaults_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ox.WAN_OPROJ_LP_LLO_ENV, raising=False)
    monkeypatch.delenv(ox.WAN_OPROJ_BK_STEP_ENV, raising=False)
    monkeypatch.delenv(ox.WAN_OPROJ_ASYNC_W1_ENV, raising=False)
    monkeypatch.delenv(ox.WAN_OPROJ_DONATE_OUT_ENV, raising=False)

    assert ox.wan_oproj_lp_llo_enabled() is True
    assert ox.wan_oproj_bk_step() is None
    assert ox.wan_oproj_async_w1_enabled() is False
    assert ox.wan_oproj_donate_out_enabled() is False

    monkeypatch.setenv(ox.WAN_OPROJ_LP_LLO_ENV, "0")
    monkeypatch.setenv(ox.WAN_OPROJ_BK_STEP_ENV, "2560")
    monkeypatch.setenv(ox.WAN_OPROJ_ASYNC_W1_ENV, "1")
    monkeypatch.setenv(ox.WAN_OPROJ_DONATE_OUT_ENV, "1")

    assert ox.wan_oproj_lp_llo_enabled() is False
    assert ox.wan_oproj_bk_step() == 2560
    assert ox.wan_oproj_async_w1_enabled() is True
    assert ox.wan_oproj_donate_out_enabled() is True

    monkeypatch.setenv(ox.WAN_OPROJ_BK_STEP_ENV, "0")
    assert ox.wan_oproj_bk_step() is None

    for bad in ("abc", "-128", "100"):
        monkeypatch.setenv(ox.WAN_OPROJ_BK_STEP_ENV, bad)
        with pytest.raises(ValueError, match=ox.WAN_OPROJ_BK_STEP_ENV):
            ox.wan_oproj_bk_step()


def test_oproj_reva2a_lp_llo_async_w1_donate_compiler_params_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``lp_llo``, ``async_w1``, and ``donate_out`` Pallas wiring."""
    captured: list[dict[str, Any]] = []

    def _fake_pallas_call(kernel_fn: Any, **kwargs: Any) -> Any:
        captured.append({"kernel_fn": kernel_fn, **kwargs})
        return lambda *a: (
            jnp.zeros((1024, 5120), dtype=jnp.bfloat16),
            jnp.zeros((2560, 1024), dtype=jnp.bfloat16),
        )

    monkeypatch.setattr(ox.pl, "pallas_call", _fake_pallas_call)
    out_ring = jnp.zeros((2, 2560, 1024), dtype=jnp.bfloat16)
    w_o = jnp.zeros((5120, 5120), dtype=jnp.bfloat16)
    b_o = jnp.zeros((5120,), dtype=jnp.bfloat16)
    x_res = jnp.zeros((1024, 5120), dtype=jnp.bfloat16)
    gate = jnp.zeros((1, 5120), dtype=jnp.bfloat16)

    # Default config: LP LLO enabled, no input_output_aliases, 4 scratch sems.
    ox.oproj_reva2a_bhsd(out_ring, w_o, b_o, x_res, gate, interpret=False)
    c0 = captured[-1]
    assert dict(c0["compiler_params"].flags) == {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True}
    assert "input_output_aliases" not in c0
    assert len(c0["grid_spec"].scratch_shapes) == 4

    # Tuned config: LP LLO disabled, async_w1 adds (10,) DMA sem, donate aliases {3: 0}.
    ox.oproj_reva2a_bhsd(
        out_ring,
        w_o,
        b_o,
        x_res,
        gate,
        lp_llo=False,
        bk_step=2560,
        async_w1=True,
        donate_out=True,
        interpret=False,
    )
    c1 = captured[-1]
    assert not c1["compiler_params"].flags
    assert c1["input_output_aliases"] == {3: 0}
    assert len(c1["grid_spec"].scratch_shapes) == 5
    assert c1["grid_spec"].scratch_shapes[-1].shape == (10,)
    assert c1["kernel_fn"].keywords["bk_step"] == 2560
    assert c1["kernel_fn"].keywords["async_w1"] is True


@pytest.mark.parametrize("weights_kn", [True, False])
def test_oproj_reva2a_bk2560_and_async_w1_tpu_lowering_and_math_equivalence(
    weights_kn: bool,
) -> None:
    """Verify TPU lowering with tuned flags and ``bk_step=2560`` math parity."""
    dim, seq_len = 5120, 1024
    k_u = dim // 2
    abstract_mesh = AbstractMesh(
        (2,), ("uly",), abstract_device=AbstractDevice("TPU v5e", 1, "tpu")
    )
    spec_ring = PartitionSpec("uly", None, None, None)
    spec_rep = PartitionSpec()

    def _run(out_ring, w_o, b_o, x_res, gate):
        return jax.shard_map(
            lambda o_s, w_s, b_s, x_s, g_s: ox.oproj_reva2a_bhsd(
                o_s[0],
                w_s,
                b_s,
                x_s,
                g_s,
                weights_kn=weights_kn,
                uly_axis="uly",
                lp_llo=False,
                bk_step=2560,
                async_w1=True,
                donate_out=True,
                interpret=False,
            )[None],
            mesh=abstract_mesh,
            in_specs=(spec_ring, spec_rep, spec_rep, spec_rep, spec_rep),
            out_specs=spec_rep,
            check_vma=False,
        )(out_ring, w_o, b_o, x_res, gate)

    jitted = jax.jit(_run)
    args = (
        jax.ShapeDtypeStruct(
            (2, 2, k_u, seq_len),
            jnp.bfloat16,
            sharding=NamedSharding(abstract_mesh, spec_ring),
        ),
        jax.ShapeDtypeStruct(
            (dim, dim),
            jnp.bfloat16,
            sharding=NamedSharding(abstract_mesh, spec_rep),
        ),
        jax.ShapeDtypeStruct(
            (dim,),
            jnp.bfloat16,
            sharding=NamedSharding(abstract_mesh, spec_rep),
        ),
        jax.ShapeDtypeStruct(
            (seq_len, dim),
            jnp.bfloat16,
            sharding=NamedSharding(abstract_mesh, spec_rep),
        ),
        jax.ShapeDtypeStruct(
            (1, dim),
            jnp.bfloat16,
            sharding=NamedSharding(abstract_mesh, spec_rep),
        ),
    )
    with use_abstract_mesh(abstract_mesh):
        lowered = jitted.trace(*args).lower(lowering_platforms=("tpu",))
    hlo_text = lowered.as_text()
    assert "tpu_custom_call" in hlo_text

    # Verify bk_step=2560 matches bk_step=1280 for real k_u=2560 dimensions.
    rng = np.random.default_rng(77)
    m_small, n_small = 16, 64
    own = jnp.asarray(
        (rng.standard_normal((k_u, m_small)) * 0.1).astype(np.float32)
    ).astype(jnp.bfloat16)
    peer = jnp.asarray(
        (rng.standard_normal((k_u, m_small)) * 0.1).astype(np.float32)
    ).astype(jnp.bfloat16)
    w_nk = jnp.asarray(
        (rng.standard_normal((n_small, dim)) * 0.04).astype(np.float32)
    ).astype(jnp.bfloat16)
    w_in = w_nk.T if weights_kn else w_nk

    def _accum(bk_step: int) -> np.ndarray:
        acc = jnp.zeros((m_small, n_small), dtype=jnp.float32)
        for ki in range(k_u // bk_step):
            k_sl = slice(ki * bk_step, (ki + 1) * bk_step)
            k_peer = slice(k_u + ki * bk_step, k_u + (ki + 1) * bk_step)
            if weights_kn:
                acc = acc + lax.dot_general(
                    own[k_sl, :],
                    w_in[k_sl, :],
                    ox._TN_DIM_NUMBERS,
                    preferred_element_type=jnp.float32,
                )
                acc = acc + lax.dot_general(
                    peer[k_sl, :],
                    w_in[k_peer, :],
                    ox._TN_DIM_NUMBERS,
                    preferred_element_type=jnp.float32,
                )
            else:
                acc = acc + lax.dot_general(
                    own[k_sl, :],
                    w_in[:, k_sl],
                    ox._KN_T_DIM_NUMBERS,
                    preferred_element_type=jnp.float32,
                )
                acc = acc + lax.dot_general(
                    peer[k_sl, :],
                    w_in[:, k_peer],
                    ox._KN_T_DIM_NUMBERS,
                    preferred_element_type=jnp.float32,
                )
        return np.asarray(acc, dtype=np.float32)

    out_1280 = _accum(1280)
    out_2560 = _accum(2560)
    assert float(np.max(np.abs(out_2560 - out_1280))) < 2e-5


def test_oproj_donate_out_jax_op_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``donate_out=True`` passes ``donate_argnums`` and unique ``op_name``."""
    pallas_calls: list[dict[str, Any]] = []

    def _fake_jax_op(name: str, fn: Any, **kwargs: Any) -> Any:
        del fn
        pallas_calls.append({"name": name, **kwargs})
        dummy = types.SimpleNamespace(register_fake=lambda f: f)
        return dummy

    torch_tpu_pkg = sys.modules.setdefault("torch_tpu", types.ModuleType("torch_tpu"))
    internal_pkg = sys.modules.setdefault(
        "torch_tpu._internal", types.ModuleType("torch_tpu._internal")
    )
    pallas_mod = types.ModuleType("torch_tpu._internal.pallas")
    pallas_mod.jax_op = _fake_jax_op  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch_tpu._internal.pallas", pallas_mod)
    monkeypatch.setattr(internal_pkg, "pallas", pallas_mod, raising=False)
    monkeypatch.setattr(torch_tpu_pkg, "_internal", internal_pkg, raising=False)

    fake_torch_tpu_tpu = types.SimpleNamespace(
        pallas=types.SimpleNamespace(get_pallas_mesh=lambda **kw: kw)
    )
    monkeypatch.setattr(torch, "tpu", fake_torch_tpu_tpu, raising=False)

    qkv_mod = types.ModuleType("vllm_omni_torchtpu.kernels.megakernels.qkv_rope_d2d")
    qkv_mod.qkv_rope_d2d_jax = lambda *a, **kw: None  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules,
        "vllm_omni_torchtpu.kernels.megakernels.qkv_rope_d2d",
        qkv_mod,
    )

    for fn in (
        ox._oproj_reva2a_op,
        ox._oproj_xattn_ring_attn_reva2a_op,
        ox._mk_qkv_attn_reva2a_op,
    ):
        fn.cache_clear()

    try:
        ox._oproj_reva2a_op(2, 2, 2, True, donate_out=True)
        assert pallas_calls[-1]["donate_argnums"] == (3,)
        assert pallas_calls[-1]["name"].endswith("_do1")

        ox._oproj_xattn_ring_attn_reva2a_op(
            2, 2, 2, 40, 128, True, 37800, True, True, donate_out=True
        )
        assert pallas_calls[-1]["donate_argnums"] == (6,)
        assert pallas_calls[-1]["name"].endswith("_do1")

        ox._oproj_xattn_ring_attn_reva2a_op(
            2, 2, 2, 40, 128, True, 37800, False, True, donate_out=True
        )
        assert pallas_calls[-1]["donate_argnums"] == (5,)
        assert pallas_calls[-1]["name"].endswith("_do1")

        ox._mk_qkv_attn_reva2a_op(
            2,
            2,
            2,
            40,
            128,
            True,
            37800,
            True,
            256,
            128,
            128,
            128,
            "kn",
            False,
            True,
            lp_llo=False,
            bk_step=2560,
            async_w1=True,
            donate_out=True,
        )
        cd_call = pallas_calls[-1]
        assert cd_call["donate_argnums"] == (0,)
        assert (
            cd_call["input_partition_specs"][0] == cd_call["output_partition_specs"][0]
        )
        assert cd_call["name"].endswith("_lp0_bk2560_aw1_do1")
    finally:
        for fn in (
            ox._oproj_reva2a_op,
            ox._oproj_xattn_ring_attn_reva2a_op,
            ox._mk_qkv_attn_reva2a_op,
        ):
            fn.cache_clear()
