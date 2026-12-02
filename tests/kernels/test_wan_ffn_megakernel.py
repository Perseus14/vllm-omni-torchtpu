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
"""CPU unit tests for the ported ``mouter_up`` Wan FFN megakernel."""

from __future__ import annotations

import logging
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


def _ensure_vllm_torchtpu_stubs() -> None:
    """Install minimal ``vllm_torchtpu`` stubs when running outside the image."""
    try:
        import vllm_torchtpu  # noqa: F401
    except ImportError:
        pass
    else:
        return

    vt = types.ModuleType("vllm_torchtpu")
    envs = types.ModuleType("vllm_torchtpu.envs")

    def _env_bool(name: str, default: bool = False):
        def _get() -> bool:
            raw = os.environ.get(name)
            if raw is None:
                return default
            return raw.strip().lower() in ("1", "true", "yes", "on")

        return _get

    envs.env_bool = _env_bool  # type: ignore[attr-defined]
    log_mod = types.ModuleType("vllm_torchtpu.logger")
    log_mod.init_logger = logging.getLogger  # type: ignore[attr-defined]
    sys.modules["vllm_torchtpu"] = vt
    sys.modules["vllm_torchtpu.envs"] = envs
    sys.modules["vllm_torchtpu.logger"] = log_mod


_ensure_vllm_torchtpu_stubs()

from vllm_omni_torchtpu import wan_ffn_megakernel, wan_opt  # noqa: E402
from vllm_omni_torchtpu.kernels.megakernels import (  # noqa: E402
    ffn_nouter_v2,
    wan_kn_tile_pack,
)


class _FakeTpuTensor(torch.Tensor):
    """CPU-backed ``torch.Tensor`` subclass reporting ``device.type == 'tpu'``."""

    @staticmethod
    def __new__(cls, data: torch.Tensor) -> _FakeTpuTensor:
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def device(self) -> Any:  # type: ignore[override]
        return types.SimpleNamespace(type="tpu")

    @classmethod
    def __torch_function__(cls, func, types_, args=(), kwargs=None):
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
            return v

        def _rewrap(v: Any) -> Any:
            if isinstance(v, torch.Tensor) and not isinstance(v, _FakeTpuTensor):
                return _FakeTpuTensor(v)
            if isinstance(v, tuple):
                return tuple(_rewrap(x) for x in v)
            if isinstance(v, list):
                return [_rewrap(x) for x in v]
            return v

        u_args = tuple(_unwrap(a) for a in args)
        u_kwargs = {k: _unwrap(v) for k, v in (kwargs or {}).items()}
        return _rewrap(func(*u_args, **u_kwargs))


def _bf16_jax(
    rng: np.random.Generator, shape: tuple[int, ...], scale: float = 1.0
) -> jax.Array:
    return jnp.asarray(
        rng.standard_normal(shape, dtype=np.float32) * scale, dtype=jnp.bfloat16
    )


def _tiled_dot_f32(a: jax.Array, w_kn: jax.Array, bk: int) -> jax.Array:
    """Match kernel's exact K-tiled FP32 accumulation order."""
    n_k = a.shape[-1] // bk
    acc = lax.dot_general(
        a[:, :, 0:bk],
        w_kn[0:bk, :],
        (((2,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    for ki in range(1, n_k):
        sl = slice(ki * bk, (ki + 1) * bk)
        acc = acc + lax.dot_general(
            a[:, :, sl],
            w_kn[sl, :],
            (((2,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    return acc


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
    setattr(lin_kn, wan_kn_tile_pack._FALLBACK_WEIGHT_FLIPPED_ATTR, True)
    try:
        from vllm_torchtpu.layers.adapter.linear_common import (
            KEEP_VLLM_LAYOUT_ATTR,
            WEIGHT_FLIPPED_ATTR,
        )

        setattr(lin_kn, WEIGHT_FLIPPED_ATTR, True)
    except ImportError:
        KEEP_VLLM_LAYOUT_ATTR = wan_kn_tile_pack._FALLBACK_KEEP_VLLM_LAYOUT_ATTR
        WEIGHT_FLIPPED_ATTR = wan_kn_tile_pack._FALLBACK_WEIGHT_FLIPPED_ATTR

    c_nk = wan_kn_tile_pack.packed_weight(lin_nk, chunk, chunk_axis="n")
    c_kn = wan_kn_tile_pack.packed_weight(lin_kn, chunk, chunk_axis="n")
    assert torch.equal(c_nk, c_kn)
    assert wan_kn_tile_pack.packed_weight(lin_kn, chunk, chunk_axis="n") is c_kn

    s_nk = wan_kn_tile_pack.packed_weight_subchunks(lin_nk, chunk, sub)
    s_kn = wan_kn_tile_pack.packed_weight_subchunks(lin_kn, chunk, sub)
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
# ffn_nouter_v2 (mouter_up + rolling W_dn + non-512-multiple padding)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("impl", ["tanh", "logistic", "exp2"])
def test_exact_gelu_f32_edge_cases(impl: str) -> None:
    xs = jnp.asarray(
        [
            -1e4,
            -1e3,
            -100.0,
            -10.0,
            -3.0,
            -1.0,
            -0.1,
            0.0,
            0.1,
            1.0,
            3.0,
            10.0,
            100.0,
            1e4,
        ],
        dtype=jnp.float32,
    )
    y = ffn_nouter_v2.exact_gelu_f32(xs, impl)
    assert bool(jnp.all(jnp.isfinite(y)))
    ref = ffn_nouter_v2.exact_gelu_f32(xs, "tanh")
    np.testing.assert_allclose(np.asarray(y), np.asarray(ref), rtol=1e-6, atol=1e-6)
    assert float(y[0]) == 0.0
    assert float(y[-1]) == 1e4


@pytest.mark.parametrize("n_m", [1, 3])
@pytest.mark.parametrize("gate_dtype", [jnp.bfloat16, jnp.float32])
def test_wan_ffn_dn_v2_peeled_prefetch_bit_exact(n_m: int, gate_dtype: Any) -> None:
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
    from jax.experimental.pallas import tpu as pltpu

    rng = np.random.default_rng(100 + n_m)
    bm_dn, bn_dn, sub_n = 256, 512, 256
    seq_len, dim, ffn_dim = n_m * bm_dn, 1024, 256
    cfg = _small_cfg(
        bm=bm_dn, bn_dn=bn_dn, sub_m_dn=256, sub_n_dn=sub_n, prefetch_w_dn=True
    )
    g = _bf16_jax(rng, (1, seq_len, ffn_dim), scale=1.5)
    x_res = _bf16_jax(rng, (1, seq_len, dim), scale=3.0)
    w_nk = _bf16_jax(rng, (dim, ffn_dim), scale=1.0 / np.sqrt(ffn_dim))
    b_dn = _bf16_jax(rng, (dim,), scale=0.3)
    gate = jnp.asarray(
        rng.standard_normal((1, 1, dim), dtype=np.float32) * 0.7, dtype=gate_dtype
    )
    w_kn = wan_kn_tile_pack.pack_kn(w_nk)
    w_sub = wan_kn_tile_pack.pack_kn_subchunks(w_nk, bn_dn, sub_n)
    interp = pltpu.InterpretParams(detect_races=True)

    pltpu.reset_tpu_interpret_mode_state()
    out = ffn_nouter_v2.wan_ffn_dn_v2(
        g, x_res, gate, w_sub, b_dn, cfg=cfg, interpret=interp
    )
    assert not (ipc.races is not None and ipc.races.races_found)
    if gate_dtype == jnp.bfloat16:
        acc_f32 = _tiled_dot_f32(g, w_kn, cfg.bk_dn)
        lin_bf16 = acc_f32.astype(jnp.bfloat16) + b_dn[None, None, :]
        ref = x_res + lin_bf16 * gate
    else:

        @jax.jit
        def _jit_ref(a, x, gt, w, b):
            acc = _tiled_dot_f32(a, w, cfg.bk_dn)
            lin = acc.astype(jnp.bfloat16) + b[None, None, :]
            return (x.astype(jnp.float32) + lin.astype(jnp.float32) * gt).astype(
                jnp.bfloat16
            )

        ref = _jit_ref(g, x_res, gate, w_kn, b_dn)
    assert out.dtype == jnp.bfloat16
    assert bool(jnp.array_equal(out, ref))


@pytest.mark.parametrize("one_pass_norm", [False, True])
def test_wan_ffn_up_v2_mouter_fused_norm_exact(one_pass_norm: bool) -> None:
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
    from jax.experimental.pallas import tpu as pltpu

    rng = np.random.default_rng(77 + int(one_pass_norm))
    seq_len, dim, ffn_dim = 768, 256, 512
    cfg = _small_cfg(bm=256, one_pass_norm=one_pass_norm)
    x = _bf16_jax(rng, (1, seq_len, dim), scale=1.5)
    scale = _bf16_jax(rng, (1, 1, dim), scale=0.2)
    shift = _bf16_jax(rng, (1, 1, dim), scale=0.2)
    wu_nk = _bf16_jax(rng, (ffn_dim, dim), scale=1.0 / np.sqrt(dim))
    bu = _bf16_jax(rng, (ffn_dim,), scale=0.1)
    wu_ck = wan_kn_tile_pack.pack_kn_chunks(wu_nk, cfg.bn_up, chunk_axis="n")
    wu_kn = wan_kn_tile_pack.pack_kn(wu_nk)

    pltpu.reset_tpu_interpret_mode_state()
    out = ffn_nouter_v2.wan_ffn_up_v2(
        x,
        scale,
        shift,
        wu_ck,
        bu,
        eps=1e-6,
        cfg=cfg,
        interpret=pltpu.InterpretParams(detect_races=True),
    )
    assert not (ipc.races is not None and ipc.races.races_found)

    @jax.jit
    def _jit_ref(xi, sc, sh, w, b):
        xf = xi.astype(jnp.float32)
        mean = jnp.sum(xf, axis=-1, keepdims=True) * jnp.float32(1.0 / dim)
        diff = xf - mean
        var = jnp.sum(diff * diff, axis=-1, keepdims=True) * jnp.float32(1.0 / dim)
        xn = (
            diff
            * lax.rsqrt(var + jnp.float32(1e-6))
            * (jnp.float32(1.0) + sc.astype(jnp.float32))
            + sh.astype(jnp.float32)
        ).astype(jnp.bfloat16)
        acc = _tiled_dot_f32(xn, w, cfg.bk_up)
        h = acc + b.astype(jnp.float32)
        return ffn_nouter_v2.exact_gelu_f32(h, "logistic").astype(jnp.bfloat16)

    ref = _jit_ref(x, scale, shift, wu_kn, bu)
    out_f = np.asarray(out, dtype=np.float64)
    ref_f = np.asarray(ref, dtype=np.float64)
    assert float(np.abs(out_f - ref_f).mean()) < 1e-6
    cos = float(
        np.dot(out_f.ravel(), ref_f.ravel())
        / (np.linalg.norm(out_f) * np.linalg.norm(ref_f))
    )
    assert cos > 0.99999999


@pytest.mark.parametrize("one_pass_norm", [False, True])
def test_wan_ffn_nouter_v2_non_512_multiple_seq_len_exact(one_pass_norm: bool) -> None:
    """Verify S=600 (bm=512) matches padded rows 0..599 bit-for-bit."""
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
    from jax.experimental.pallas import tpu as pltpu

    rng = np.random.default_rng(19 + int(one_pass_norm))
    seq_len, padded_len, dim, ffn_dim = 600, 1024, 512, 512
    cfg = _small_cfg(
        bm=512,
        bn_dn=512,
        sub_m_dn=512,
        sub_n_dn=256,
        prefetch_w_dn=True,
        one_pass_norm=one_pass_norm,
    )

    x_s = _bf16_jax(rng, (1, seq_len, dim), scale=1.5)
    # Append non-zero arbitrary tail rows to prove rows 0..S-1 are 100% isolated.
    x_tail = _bf16_jax(rng, (1, padded_len - seq_len, dim), scale=5.0)
    x_full = jnp.concatenate([x_s, x_tail], axis=1)

    scale = _bf16_jax(rng, (1, 1, dim), scale=0.2)
    shift = _bf16_jax(rng, (1, 1, dim), scale=0.2)
    gate = _bf16_jax(rng, (1, 1, dim), scale=0.5)
    wu_nk = _bf16_jax(rng, (ffn_dim, dim), scale=1.0 / np.sqrt(dim))
    bu = _bf16_jax(rng, (ffn_dim,), scale=0.1)
    wd_nk = _bf16_jax(rng, (dim, ffn_dim), scale=1.0 / np.sqrt(ffn_dim))
    bd = _bf16_jax(rng, (dim,), scale=0.1)

    wu_ck = wan_kn_tile_pack.pack_kn_chunks(wu_nk, cfg.bn_up, chunk_axis="n")
    wd_sub = wan_kn_tile_pack.pack_kn_subchunks(wd_nk, cfg.bn_dn, cfg.sub_n_dn)
    interp = pltpu.InterpretParams(detect_races=True)

    pltpu.reset_tpu_interpret_mode_state()
    out_s = ffn_nouter_v2.wan_ffn_nouter_v2(
        x_s,
        scale,
        shift,
        gate,
        wu_ck,
        bu,
        wd_sub,
        bd,
        eps=1e-6,
        cfg=cfg,
        interpret=interp,
    )
    assert not (ipc.races is not None and ipc.races.races_found)
    out_full = ffn_nouter_v2.wan_ffn_nouter_v2(
        x_full,
        scale,
        shift,
        gate,
        wu_ck,
        bu,
        wd_sub,
        bd,
        eps=1e-6,
        cfg=cfg,
        interpret=True,
    )
    assert out_s.shape == (1, seq_len, dim)
    assert out_s.dtype == jnp.bfloat16
    assert bool(jnp.all(jnp.isfinite(out_s)))
    # Strictly token-wise: rows 0..599 must be bit-identical regardless of tail rows!
    assert bool(jnp.array_equal(out_s, out_full[:, :seq_len, :]))

    # Check FP32 reference parity on S=600.
    xf = x_s.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    xn = (xf - mean) * lax.rsqrt(var + jnp.float32(1e-6))
    xn = xn * (jnp.float32(1.0) + scale.astype(jnp.float32)) + shift.astype(jnp.float32)
    h = jnp.einsum(
        "bsk,nk->bsn", xn, wu_nk.astype(jnp.float32), precision=lax.Precision.HIGHEST
    ) + bu.astype(jnp.float32)
    gf = ffn_nouter_v2.exact_gelu_f32(h, "tanh")
    o = jnp.einsum(
        "bsk,nk->bsn", gf, wd_nk.astype(jnp.float32), precision=lax.Precision.HIGHEST
    ) + bd.astype(jnp.float32)
    ref = xf + o * gate.astype(jnp.float32)
    out_np = np.asarray(out_s, dtype=np.float32)
    ref_np = np.asarray(ref, dtype=np.float32)
    cos = float(
        np.dot(out_np.ravel(), ref_np.ravel())
        / (np.linalg.norm(out_np) * np.linalg.norm(ref_np))
    )
    assert cos > 0.99995


# ---------------------------------------------------------------------------
# wan_ffn_megakernel hooks, fallbacks, and wan_opt integration
# ---------------------------------------------------------------------------


class _DummyProj(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, *, flipped: bool = False) -> None:
        super().__init__()
        self.tp_size = 1
        self.quant_method = None
        w = torch.randn(out_dim, in_dim, dtype=torch.bfloat16) * (in_dim**-0.5)
        if flipped:
            w = w.t().contiguous()
            setattr(self, wan_kn_tile_pack._FALLBACK_WEIGHT_FLIPPED_ATTR, True)
            try:
                from vllm_torchtpu.layers.adapter.linear_common import (
                    WEIGHT_FLIPPED_ATTR,
                )

                setattr(self, WEIGHT_FLIPPED_ATTR, True)
            except ImportError:
                pass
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


def test_default_off_and_mega_ffn_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(wan_ffn_megakernel.WAN_MK_FFN_ENV, raising=False)
    monkeypatch.delenv(wan_ffn_megakernel.WAN_MEGA_FFN_ENV, raising=False)
    assert wan_ffn_megakernel.patch_wan_ffn_megakernel() is False

    monkeypatch.setenv(wan_ffn_megakernel.WAN_MK_FFN_ENV, "1")
    monkeypatch.setenv(wan_ffn_megakernel.WAN_MEGA_FFN_ENV, "1")
    assert wan_ffn_megakernel.patch_wan_ffn_megakernel() is False

    mk_entry = next(e for e in wan_opt._WORKER_PATCHES if e[0] == "mk_ffn")
    assert mk_entry[1]() is False
    monkeypatch.delenv(wan_ffn_megakernel.WAN_MEGA_FFN_ENV)
    assert mk_entry[1]() is True
    monkeypatch.delenv(wan_ffn_megakernel.WAN_MK_FFN_ENV)
    assert mk_entry[1]() is False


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

        # S=192 (< 512) cleanly falls back to stock without invoking megakernel.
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

        # FP8-quantized layer falls back.
        block.ffn.net_0.proj._wan_fp8_active = True
        _ = block(_FakeTpuTensor(hs_600), _FakeTpuTensor(temb))
        assert len(op_calls) == 1
        block.ffn.net_0.proj._wan_fp8_active = False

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


def test_has_valid_bias_dtype_and_device_guards() -> None:
    bf16_mod = types.SimpleNamespace(bias=torch.zeros(8, dtype=torch.bfloat16))
    fp32_mod = types.SimpleNamespace(bias=torch.zeros(8, dtype=torch.float32))
    assert wan_ffn_megakernel._has_valid_bias(bf16_mod, torch.device("cpu")) is True
    assert wan_ffn_megakernel._has_valid_bias(fp32_mod, torch.device("cpu")) is False
    assert wan_ffn_megakernel._has_valid_bias(bf16_mod, torch.device("meta")) is False


def test_wan_ffn_nouter_v2_op_fake_tensor_trace() -> None:
    pytest.importorskip("torch_tpu._internal.pallas")
    from torch._subclasses.fake_tensor import FakeTensorMode

    cfg = ffn_nouter_v2.FfnNOuterV2Config(one_pass_norm=True)
    op = ffn_nouter_v2.wan_ffn_nouter_v2_op(cfg, chunk_packed=True)
    with FakeTensorMode():
        x = torch.empty((1, 18900, 5120), dtype=torch.bfloat16)
        mod = torch.empty((1, 1, 5120), dtype=torch.bfloat16)
        w_up = torch.empty((9, 5120, 1536), dtype=torch.bfloat16)
        b_up = torch.empty((13824,), dtype=torch.bfloat16)
        w_dn = torch.empty((5, 2, 13824, 512), dtype=torch.bfloat16)
        b_dn = torch.empty((5120,), dtype=torch.bfloat16)
        out = op(x, mod, mod, mod, w_up, b_up, w_dn, b_dn, 1e-6)
    assert out.shape == (1, 18900, 5120)
    assert out.dtype == torch.bfloat16
