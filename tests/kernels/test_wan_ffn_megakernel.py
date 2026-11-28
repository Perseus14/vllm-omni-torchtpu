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
"""CPU unit tests for Track B (wan_kn_tile_pack, ffn_nouter_v2, wan_ffn_megakernel)."""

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
from jax import lax


def _ensure_vllm_torchtpu_stubs() -> None:
    """Installs minimal ``vllm_torchtpu`` stubs when running on CPU without it."""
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
    tpu_info = types.ModuleType("vllm_torchtpu.tpu_info")
    tpu_info.get_num_chips = lambda: 0  # type: ignore[attr-defined]
    sys.modules["vllm_torchtpu"] = vt
    sys.modules["vllm_torchtpu.envs"] = envs
    sys.modules["vllm_torchtpu.logger"] = log_mod
    sys.modules["vllm_torchtpu.tpu_info"] = tpu_info


_ensure_vllm_torchtpu_stubs()

from vllm_omni_torchtpu import wan_ffn_megakernel  # noqa: E402
from vllm_omni_torchtpu.kernels.megakernels import (  # noqa: E402
    ffn_nouter_v2,
    wan_kn_tile_pack,
)


def _import_wan_ffn_megakernel() -> Any:
    return wan_ffn_megakernel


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
        def _unwrap(v: Any) -> Any:
            if isinstance(v, _FakeTpuTensor):
                return v.as_subclass(torch.Tensor)
            return v

        u_args = tuple(_unwrap(a) for a in args)
        u_kwargs = {k: _unwrap(v) for k, v in (kwargs or {}).items()}
        return func(*u_args, **u_kwargs)


def _bf16_jax(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 1.0):
    return jnp.asarray(
        rng.standard_normal(shape, dtype=np.float32) * scale, dtype=jnp.bfloat16
    )


# ---------------------------------------------------------------------------
# wan_kn_tile_pack
# ---------------------------------------------------------------------------


def test_pack_kn_torch_and_jax():
    rng = np.random.default_rng(0)
    arr = rng.standard_normal((16, 8)).astype(np.float32)

    t_nk = torch.from_numpy(arr).to(torch.bfloat16)
    t_kn = wan_kn_tile_pack.pack_kn(t_nk)
    assert t_kn.shape == (8, 16)
    assert t_kn.is_contiguous()
    assert torch.equal(t_kn, t_nk.t())

    j_nk = jnp.asarray(arr, dtype=jnp.bfloat16)
    j_kn = wan_kn_tile_pack.pack_kn(j_nk)
    assert j_kn.shape == (8, 16)
    assert bool(jnp.array_equal(j_kn, j_nk.T))

    with pytest.raises(ValueError, match="2D"):
        wan_kn_tile_pack.pack_kn(torch.zeros(2, 4, 8))


@pytest.mark.parametrize("chunk_axis", ["n", "k"])
def test_pack_kn_chunks_torch_and_jax(chunk_axis: str):
    n, k, chunk = 24, 16, 8
    arr = np.arange(n * k, dtype=np.float32).reshape(n, k)

    t_nk = torch.from_numpy(arr).to(torch.bfloat16)
    t_ck = wan_kn_tile_pack.pack_kn_chunks(t_nk, chunk, chunk_axis=chunk_axis)
    assert t_ck.is_contiguous()

    j_nk = jnp.asarray(arr, dtype=jnp.bfloat16)
    j_ck = wan_kn_tile_pack.pack_kn_chunks(j_nk, chunk, chunk_axis=chunk_axis)

    if chunk_axis == "n":
        assert t_ck.shape == (n // chunk, k, chunk)
        reconstructed_t = t_ck.permute(1, 0, 2).reshape(k, n)
        reconstructed_j = jnp.transpose(j_ck, (1, 0, 2)).reshape(k, n)
    else:
        assert t_ck.shape == (k // chunk, chunk, n)
        reconstructed_t = t_ck.reshape(k, n)
        reconstructed_j = j_ck.reshape(k, n)

    assert torch.equal(reconstructed_t, t_nk.t())
    assert bool(jnp.array_equal(reconstructed_j, j_nk.T))


def test_pack_kn_chunks_validation():
    w = torch.zeros(12, 8, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="must divide N"):
        wan_kn_tile_pack.pack_kn_chunks(w, 5, chunk_axis="n")
    with pytest.raises(ValueError, match="must divide K"):
        wan_kn_tile_pack.pack_kn_chunks(w, 5, chunk_axis="k")
    with pytest.raises(ValueError, match="chunk_axis"):
        wan_kn_tile_pack.pack_kn_chunks(w, 4, chunk_axis="x")
    with pytest.raises(ValueError, match="2D"):
        wan_kn_tile_pack.pack_kn_chunks(torch.zeros(2, 4, 8), 4, chunk_axis="n")


def test_packed_kn_2d_and_packed_weight_cache_and_reload():
    lin = torch.nn.Linear(8, 16, bias=False, dtype=torch.bfloat16)
    p1 = wan_kn_tile_pack.packed_kn_2d(lin)
    p2 = wan_kn_tile_pack.packed_kn_2d(lin)
    assert p1 is p2
    assert torch.equal(p1, lin.weight.detach().t())

    # Reloading expert weight invalidates cache.
    new_w = torch.nn.Parameter(torch.randn(16, 8, dtype=torch.bfloat16))
    lin.weight = new_w
    p3 = wan_kn_tile_pack.packed_kn_2d(lin)
    assert p3 is not p1
    assert torch.equal(p3, new_w.detach().t())

    # Chunk-packed cache keys on both weight identity and (chunk, chunk_axis).
    c1 = wan_kn_tile_pack.packed_weight(lin, 8, chunk_axis="n")
    c2 = wan_kn_tile_pack.packed_weight(lin, 8, chunk_axis="n")
    c3 = wan_kn_tile_pack.packed_weight(lin, 4, chunk_axis="n")
    assert c1 is c2
    assert c3.shape == (4, 8, 4)
    # Not registered as a module buffer (must not pollute state_dict).
    assert set(lin.state_dict().keys()) == {"weight"}


def test_pack_kn_subchunks_and_cache():
    n, k, chunk, sub = 32, 16, 16, 8
    arr = np.arange(n * k, dtype=np.float32).reshape(n, k)

    t_nk = torch.from_numpy(arr).to(torch.bfloat16)
    t_sub = wan_kn_tile_pack.pack_kn_subchunks(t_nk, chunk, sub)
    assert t_sub.shape == (n // chunk, chunk // sub, k, sub)
    assert t_sub.is_contiguous()
    reconstructed_t = t_sub.permute(2, 0, 1, 3).reshape(k, n)
    assert torch.equal(reconstructed_t, t_nk.t())

    j_nk = jnp.asarray(arr, dtype=jnp.bfloat16)
    j_sub = wan_kn_tile_pack.pack_kn_subchunks(j_nk, chunk, sub)
    assert j_sub.shape == (n // chunk, chunk // sub, k, sub)
    reconstructed_j = jnp.transpose(j_sub, (2, 0, 1, 3)).reshape(k, n)
    assert bool(jnp.array_equal(reconstructed_j, j_nk.T))

    with pytest.raises(ValueError, match="2D"):
        wan_kn_tile_pack.pack_kn_subchunks(torch.zeros(2, 4, 8), 4, 2)
    with pytest.raises(ValueError, match="must divide N"):
        wan_kn_tile_pack.pack_kn_subchunks(t_nk, 12, 4)
    with pytest.raises(ValueError, match="must divide chunk"):
        wan_kn_tile_pack.pack_kn_subchunks(t_nk, 16, 6)

    lin = torch.nn.Linear(k, n, bias=False, dtype=torch.bfloat16)
    s1 = wan_kn_tile_pack.packed_weight_subchunks(lin, 16, 8)
    s2 = wan_kn_tile_pack.packed_weight_subchunks(lin, 16, 8)
    s3 = wan_kn_tile_pack.packed_weight_subchunks(lin, 16, 4)
    assert s1 is s2
    assert s3.shape == (2, 4, k, 4)
    lin.weight = torch.nn.Parameter(torch.randn(n, k, dtype=torch.bfloat16))
    s4 = wan_kn_tile_pack.packed_weight_subchunks(lin, 16, 8)
    assert s4 is not s1
    assert set(lin.state_dict().keys()) == {"weight"}


# ---------------------------------------------------------------------------
# ffn_nouter_v2 (CPU interpret=True)
# ---------------------------------------------------------------------------


def _small_cfg(
    *,
    bk_up: int = 128,
    bk_dn: int = 128,
    gelu_impl: str = "tanh",
    hybrid_xla_up: bool = False,
) -> ffn_nouter_v2.FfnNOuterV2Config:
    return ffn_nouter_v2.FfnNOuterV2Config(
        bm_up=256,
        bn_up=256,
        bk_up=bk_up,
        w_buf_up=2,
        bm_dn=256,
        bn_dn=256,
        bk_dn=bk_dn,
        w_buf_dn=1,
        ep_rows_up=32,
        ep_rows_dn=64,
        gelu_impl=gelu_impl,
        hybrid_xla_up=hybrid_xla_up,
    )


def _tiled_dot_f32(a: jax.Array, w_kn: jax.Array, bk: int) -> jax.Array:
    """Matches kernel's exact K-tiled FP32 accumulation order."""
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


@pytest.mark.parametrize("chunk_packed", [False, True])
@pytest.mark.parametrize("batch", [1, 2])
def test_wan_ffn_dn_v2_bf16_and_f32_gate_bit_exact(chunk_packed: bool, batch: int):
    rng = np.random.default_rng(42)
    seq_len, dim, ffn_dim = 256, 256, 256
    cfg = _small_cfg(bk_dn=128)

    g = _bf16_jax(rng, (batch, seq_len, ffn_dim), scale=1.5)
    x_res = _bf16_jax(rng, (batch, seq_len, dim), scale=3.0)
    w_nk = _bf16_jax(rng, (dim, ffn_dim), scale=1.0 / np.sqrt(ffn_dim))
    b_dn = _bf16_jax(rng, (dim,), scale=0.3)
    w_kn = wan_kn_tile_pack.pack_kn(w_nk)
    w_in = (
        wan_kn_tile_pack.pack_kn_chunks(w_nk, cfg.bn_dn, chunk_axis="n")
        if chunk_packed
        else w_kn
    )

    acc_f32 = _tiled_dot_f32(g, w_kn, cfg.bk_dn)
    lin_bf16 = acc_f32.astype(jnp.bfloat16) + b_dn[None, None, :]

    # Case 1: BF16 gate (exact TorchTPU module_1517 graph: bf16 mul -> bf16 add).
    gate_bf16 = _bf16_jax(rng, (batch, 1, dim), scale=0.7)
    ref_bf16 = x_res + lin_bf16 * gate_bf16
    ref_wrong_f32 = (
        x_res.astype(jnp.float32)
        + lin_bf16.astype(jnp.float32) * gate_bf16.astype(jnp.float32)
    ).astype(jnp.bfloat16)
    # Sanity check: this input distinguishes BF16 gate rounding from FP32 rounding!
    assert not bool(jnp.array_equal(ref_bf16, ref_wrong_f32))

    out_bf16 = ffn_nouter_v2.wan_ffn_dn_v2(
        g, x_res, gate_bf16, w_in, b_dn, cfg=cfg, interpret=True
    )
    assert out_bf16.dtype == jnp.bfloat16
    assert bool(jnp.array_equal(out_bf16, ref_bf16))

    # Case 2: FP32 gate (matches PyTorch FP32 promotion: f32 mul -> f32 add -> bf16).
    # Compare against a single jitted reference so both experience the exact same
    # XLA:CPU BFloat16Normalization pass on convert_f32(add_bf16(acc_bf16, b_bf16));
    # also check b=0 eagerly and verify exact kernel jaxpr dtypes in the test below.
    gate_f32 = jnp.asarray(
        rng.standard_normal((batch, 1, dim), dtype=np.float32) * 0.7,
        dtype=jnp.float32,
    )

    @jax.jit
    def _jit_ref_f32(a, x, gt, w, b):
        acc = _tiled_dot_f32(a, w, cfg.bk_dn)
        lin = acc.astype(jnp.bfloat16) + b[None, None, :]
        return (x.astype(jnp.float32) + lin.astype(jnp.float32) * gt).astype(
            jnp.bfloat16
        )

    out_f32 = ffn_nouter_v2.wan_ffn_dn_v2(
        g, x_res, gate_f32, w_in, b_dn, cfg=cfg, interpret=True
    )
    assert out_f32.dtype == jnp.bfloat16
    assert bool(jnp.array_equal(out_f32, _jit_ref_f32(g, x_res, gate_f32, w_kn, b_dn)))

    # With g=0 (full FP32 gate precision check against eager reference).
    out_g0 = ffn_nouter_v2.wan_ffn_dn_v2(
        jnp.zeros_like(g), x_res, gate_f32, w_in, b_dn, cfg=cfg, interpret=True
    )
    ref_g0 = (
        x_res.astype(jnp.float32) + b_dn[None, None, :].astype(jnp.float32) * gate_f32
    ).astype(jnp.bfloat16)
    assert bool(jnp.array_equal(out_g0, ref_g0))


def test_wan_ffn_dn_v2_jaxpr_epilogue_dtypes():
    """Verify Pallas body IR emits bf16 vs f32 mul/add per gate dtype."""
    cfg = _small_cfg(bk_dn=128)
    g = jnp.zeros((1, 256, 256), dtype=jnp.bfloat16)
    x = jnp.zeros((1, 256, 256), dtype=jnp.bfloat16)
    w = jnp.zeros((256, 256), dtype=jnp.bfloat16)
    b = jnp.zeros((256,), dtype=jnp.bfloat16)

    def _body_dtypes(gate_dtype: Any) -> tuple[list[Any], list[Any]]:
        gate = jnp.zeros((1, 1, 256), dtype=gate_dtype)
        jp = jax.make_jaxpr(
            lambda a, xr, gt, wt, bs: ffn_nouter_v2.wan_ffn_dn_v2(
                a, xr, gt, wt, bs, cfg=cfg, interpret=True
            )
        )(g, x, gate, w, b)
        jit_jp = jp.jaxpr.eqns[0].params["jaxpr"].jaxpr
        pallas_eqn = next(e for e in jit_jp.eqns if e.primitive.name == "pallas_call")
        eqns = pallas_eqn.params["jaxpr"].eqns
        muls = [e.outvars[0].aval.dtype for e in eqns if e.primitive.name == "mul"]
        adds = [e.outvars[0].aval.dtype for e in eqns if e.primitive.name == "add"]
        return muls, adds

    bf16_dt = jnp.dtype(jnp.bfloat16)
    f32_dt = jnp.dtype(jnp.float32)

    muls_bf16, adds_bf16 = _body_dtypes(jnp.bfloat16)
    assert muls_bf16 == [bf16_dt] * 4
    # 1 FP32 K-loop accumulate + 4 x (BF16 bias add, BF16 residual add).
    assert adds_bf16 == [f32_dt] + [bf16_dt, bf16_dt] * 4

    muls_f32, adds_f32 = _body_dtypes(jnp.float32)
    assert muls_f32 == [f32_dt] * 4
    # 1 FP32 K-loop accumulate + 4 x (BF16 bias add, FP32 residual add).
    assert adds_f32 == [f32_dt] + [bf16_dt, f32_dt] * 4


@pytest.mark.parametrize("hybrid_xla_up", [False, True])
def test_wan_ffn_nouter_v2_end_to_end_interpret(hybrid_xla_up: bool):
    rng = np.random.default_rng(7)
    seq_len, dim, ffn_dim = 256, 256, 256
    cfg = _small_cfg(bk_up=128, bk_dn=128, hybrid_xla_up=hybrid_xla_up)

    x = _bf16_jax(rng, (1, seq_len, dim), scale=1.5)
    scale = _bf16_jax(rng, (1, 1, dim), scale=0.2)
    shift = _bf16_jax(rng, (1, 1, dim), scale=0.2)
    gate = _bf16_jax(rng, (1, 1, dim), scale=0.5)
    wu_nk = _bf16_jax(rng, (ffn_dim, dim), scale=1.0 / np.sqrt(dim))
    bu = _bf16_jax(rng, (ffn_dim,), scale=0.1)
    wd_nk = _bf16_jax(rng, (dim, ffn_dim), scale=1.0 / np.sqrt(ffn_dim))
    bd = _bf16_jax(rng, (dim,), scale=0.1)

    wu_in = (
        wan_kn_tile_pack.pack_kn(wu_nk)
        if hybrid_xla_up
        else wan_kn_tile_pack.pack_kn_chunks(wu_nk, cfg.bn_up, chunk_axis="n")
    )
    wd_in = wan_kn_tile_pack.pack_kn_chunks(wd_nk, cfg.bn_dn, chunk_axis="n")

    out = ffn_nouter_v2.wan_ffn_nouter_v2(
        x, scale, shift, gate, wu_in, bu, wd_in, bd, eps=1e-6, cfg=cfg, interpret=True
    )
    assert out.shape == (1, seq_len, dim)
    assert out.dtype == jnp.bfloat16
    assert bool(jnp.all(jnp.isfinite(out)))

    # Pure FP32 reference check.
    xf = x.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    xn = (xf - mean) * lax.rsqrt(var + jnp.float32(1e-6))
    xn = xn * (jnp.float32(1.0) + scale.astype(jnp.float32)) + shift.astype(jnp.float32)
    h = jnp.einsum(
        "bsk,nk->bsn",
        xn,
        wu_nk.astype(jnp.float32),
        precision=lax.Precision.HIGHEST,
    ) + bu.astype(jnp.float32)
    gf = ffn_nouter_v2.exact_gelu_f32(h, "tanh")
    o = jnp.einsum(
        "bsk,nk->bsn",
        gf,
        wd_nk.astype(jnp.float32),
        precision=lax.Precision.HIGHEST,
    ) + bd.astype(jnp.float32)
    ref = xf + o * gate.astype(jnp.float32)
    diff = np.abs(np.asarray(out.astype(jnp.float32)) - np.asarray(ref))
    cos = float(
        np.dot(np.asarray(out, dtype=np.float32).ravel(), np.asarray(ref).ravel())
        / (
            np.linalg.norm(np.asarray(out, dtype=np.float32))
            * np.linalg.norm(np.asarray(ref))
        )
    )
    assert float(diff.mean()) < 1e-2
    assert cos > 0.99995


@pytest.mark.parametrize("impl", ["tanh", "logistic", "exp2"])
def test_exact_gelu_f32_edge_cases(impl: str):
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


def test_check_cfg_rejects_bad_values():
    with pytest.raises(ValueError, match="bm_dn"):
        ffn_nouter_v2._check_cfg(
            256,
            256,
            256,
            ffn_nouter_v2.FfnNOuterV2Config(
                bm_up=256, bn_up=256, bk_up=128, bm_dn=512, bn_dn=256, bk_dn=128
            ),
        )
    with pytest.raises(ValueError, match="gelu_impl"):
        ffn_nouter_v2._check_cfg(256, 256, 256, _small_cfg(gelu_impl="approx"))
    with pytest.raises(ValueError, match="sub_m_dn"):
        ffn_nouter_v2._check_cfg(
            256,
            256,
            256,
            ffn_nouter_v2.FfnNOuterV2Config(
                bm_dn=256,
                bn_dn=256,
                bk_dn=128,
                sub_m_dn=512,
                hybrid_xla_up=True,
            ),
        )
    with pytest.raises(ValueError, match="sub_n_dn"):
        ffn_nouter_v2._check_cfg(
            256,
            256,
            256,
            ffn_nouter_v2.FfnNOuterV2Config(
                bm_dn=256,
                bn_dn=256,
                bk_dn=128,
                sub_n_dn=128,
                hybrid_xla_up=True,
            ),
        )
    # hybrid_xla_up=True must skip up-kernel divisibility checks (e.g. dummy S=256).
    ffn_nouter_v2._check_cfg(
        256,
        256,
        256,
        ffn_nouter_v2.FfnNOuterV2Config(
            bm_up=512,
            bn_up=1536,
            bk_up=1024,
            bm_dn=256,
            bn_dn=256,
            bk_dn=128,
            hybrid_xla_up=True,
        ),
    )


@pytest.mark.parametrize("n_m", [1, 3])
@pytest.mark.parametrize("gate_dtype", [jnp.bfloat16, jnp.float32])
def test_wan_ffn_dn_v2_peeled_prefetch_bit_exact(n_m: int, gate_dtype: Any):
    from jax.experimental.pallas import tpu as pltpu

    rng = np.random.default_rng(100 + n_m)
    bm_dn, bn_dn, sub_n = 256, 512, 256
    seq_len, dim, ffn_dim = n_m * bm_dn, 1024, 256
    cfg = ffn_nouter_v2.FfnNOuterV2Config(
        bm_dn=bm_dn,
        bn_dn=bn_dn,
        bk_dn=128,
        sub_m_dn=256,
        sub_n_dn=sub_n,
        prefetch_w_dn=True,
        ep_rows_dn=64,
        lp_scheduler=False,
        hybrid_xla_up=True,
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

    out = ffn_nouter_v2.wan_ffn_dn_v2(
        g, x_res, gate, w_sub, b_dn, cfg=cfg, interpret=interp
    )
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


def test_wan_ffn_dn_v2_prefetch_rejects_bad_weight_shape():
    cfg = ffn_nouter_v2.FfnNOuterV2Config(
        bm_dn=256,
        bn_dn=512,
        bk_dn=128,
        sub_m_dn=256,
        sub_n_dn=256,
        prefetch_w_dn=True,
        hybrid_xla_up=True,
    )
    g = jnp.zeros((1, 256, 256), dtype=jnp.bfloat16)
    x = jnp.zeros((1, 256, 512), dtype=jnp.bfloat16)
    gate = jnp.zeros((1, 1, 512), dtype=jnp.bfloat16)
    b = jnp.zeros((512,), dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="4D"):
        ffn_nouter_v2.wan_ffn_dn_v2(
            g,
            x,
            gate,
            jnp.zeros((1, 256, 512), dtype=jnp.bfloat16),
            b,
            cfg=cfg,
            interpret=True,
        )
    with pytest.raises(ValueError, match="expected weight shape"):
        ffn_nouter_v2.wan_ffn_dn_v2(
            g,
            x,
            gate,
            jnp.zeros((1, 1, 256, 512), dtype=jnp.bfloat16),
            b,
            cfg=cfg,
            interpret=True,
        )


def test_wan_ffn_dn_v2_sub512_tiling_bit_exact():
    rng = np.random.default_rng(17)
    seq_len, dim, ffn_dim = 512, 512, 256
    cfg = ffn_nouter_v2.FfnNOuterV2Config(
        bm_dn=512,
        bn_dn=512,
        bk_dn=128,
        sub_m_dn=512,
        sub_n_dn=512,
        prefetch_w_dn=False,
        lp_scheduler=False,
        hybrid_xla_up=True,
    )
    g = _bf16_jax(rng, (1, seq_len, ffn_dim), scale=1.2)
    x_res = _bf16_jax(rng, (1, seq_len, dim), scale=2.0)
    w_nk = _bf16_jax(rng, (dim, ffn_dim), scale=1.0 / np.sqrt(ffn_dim))
    b_dn = _bf16_jax(rng, (dim,), scale=0.2)
    gate = _bf16_jax(rng, (1, 1, dim), scale=0.6)
    w_kn = wan_kn_tile_pack.pack_kn(w_nk)
    w_ck = wan_kn_tile_pack.pack_kn_chunks(w_nk, cfg.bn_dn, chunk_axis="n")
    out = ffn_nouter_v2.wan_ffn_dn_v2(
        g, x_res, gate, w_ck, b_dn, cfg=cfg, interpret=True
    )
    lin = _tiled_dot_f32(g, w_kn, cfg.bk_dn).astype(jnp.bfloat16) + b_dn[None, None, :]
    assert bool(jnp.array_equal(out, x_res + lin * gate))


def test_nouter_cfg_smart_defaults(monkeypatch: pytest.MonkeyPatch):
    mod = _import_wan_ffn_megakernel()
    for suffix in ("BM_DN", "BN_DN", "SUB_M_DN", "SUB_N_DN", "PREFETCH_W_DN", "LP"):
        monkeypatch.delenv(f"VLLM_OMNI_TPU_WAN_MK_FFN_{suffix}", raising=False)

    cfg = mod._nouter_cfg(hybrid_xla_up=True)
    assert (cfg.bm_dn, cfg.bn_dn, cfg.sub_m_dn, cfg.sub_n_dn) == (512, 1024, 512, 512)
    assert cfg.prefetch_w_dn is True
    assert cfg.lp_scheduler is False

    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_MK_FFN_PREFETCH_W_DN", "0")
    cfg_nopf = mod._nouter_cfg(hybrid_xla_up=True)
    assert (cfg_nopf.sub_m_dn, cfg_nopf.sub_n_dn) == (512, 512)
    assert cfg_nopf.prefetch_w_dn is False
    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_MK_FFN_PREFETCH_W_DN")

    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_MK_FFN_SUB_N_DN", "256")
    cfg_s256 = mod._nouter_cfg(hybrid_xla_up=True)
    assert cfg_s256.prefetch_w_dn is False
    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_MK_FFN_SUB_N_DN")

    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_MK_FFN_BM_DN", "256")
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_MK_FFN_BN_DN", "1280")
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_MK_FFN_LP", "1")
    cfg_256 = mod._nouter_cfg(hybrid_xla_up=True)
    assert (cfg_256.sub_m_dn, cfg_256.sub_n_dn) == (256, 256)
    assert cfg_256.prefetch_w_dn is False
    assert cfg_256.lp_scheduler is True

    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_MK_FFN_BM_DN")
    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_MK_FFN_BN_DN")
    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_MK_FFN_LP")
    cfg_mo = mod._nouter_cfg(hybrid_xla_up=False, fuse_norm=True)
    assert cfg_mo.fuse_norm is True
    assert cfg_mo.hybrid_xla_up is False
    assert cfg_mo.sub_n_up == 512
    assert cfg_mo.norm_rows == 16
    assert cfg_mo.ep_rows_up == 64
    assert cfg_mo.gelu_impl == "logistic"
    assert cfg_mo.f32_bias_up is True
    assert cfg_mo.snake_up is True
    assert cfg_mo.one_pass_norm is False
    assert cfg_mo.prefetch_w_dn is True
    assert cfg_mo.lp_scheduler is False


@pytest.mark.parametrize("one_pass_norm", [False, True])
@pytest.mark.parametrize("snake_up", [False, True])
@pytest.mark.parametrize("f32_bias_up", [False, True])
def test_wan_ffn_up_v2_mouter_fused_norm_exact(
    one_pass_norm: bool, snake_up: bool, f32_bias_up: bool
):
    from jax.experimental.pallas import tpu as pltpu

    rng = np.random.default_rng(77 + int(snake_up) + 2 * int(f32_bias_up))
    seq_len, dim, ffn_dim = 768, 256, 512  # n_m=3, n_c=2 (tests even & odd snake)
    cfg = ffn_nouter_v2.FfnNOuterV2Config(
        bm_up=256,
        bn_up=256,
        bk_up=128,
        bm_dn=256,
        bn_dn=256,
        bk_dn=128,
        ep_rows_up=64,
        gelu_impl="logistic",
        fuse_norm=True,
        sub_n_up=256,
        norm_rows=16,
        snake_up=snake_up,
        f32_bias_up=f32_bias_up,
        one_pass_norm=one_pass_norm,
        lp_scheduler=False,
        hybrid_xla_up=False,
    )
    x = _bf16_jax(rng, (1, seq_len, dim), scale=1.5)
    scale = _bf16_jax(rng, (1, 1, dim), scale=0.2)
    shift = _bf16_jax(rng, (1, 1, dim), scale=0.2)
    wu_nk = _bf16_jax(rng, (ffn_dim, dim), scale=1.0 / np.sqrt(dim))
    bu = _bf16_jax(rng, (ffn_dim,), scale=0.1)
    wu_ck = wan_kn_tile_pack.pack_kn_chunks(wu_nk, cfg.bn_up, chunk_axis="n")
    wu_kn = wan_kn_tile_pack.pack_kn(wu_nk)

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
    assert out.shape == (1, seq_len, ffn_dim)
    assert out.dtype == jnp.bfloat16
    assert bool(jnp.all(jnp.isfinite(out)))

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
        h = (
            acc + b.astype(jnp.float32)
            if f32_bias_up
            else (acc.astype(jnp.bfloat16) + b).astype(jnp.float32)
        )
        return ffn_nouter_v2.exact_gelu_f32(h, "logistic").astype(jnp.bfloat16)

    ref = _jit_ref(x, scale, shift, wu_kn, bu)
    # 8-row vs full-S CPU sum reduction can flip ~5-130 / 393k BF16 rounding ties.
    out_f = np.asarray(out, dtype=np.float64)
    ref_f = np.asarray(ref, dtype=np.float64)
    assert float(np.abs(out_f - ref_f).mean()) < 1e-6
    cos = float(
        np.dot(out_f.ravel(), ref_f.ravel())
        / (np.linalg.norm(out_f) * np.linalg.norm(ref_f))
    )
    assert cos > 0.99999999

    if snake_up:
        cfg_nosnake = ffn_nouter_v2.FfnNOuterV2Config(
            **{**cfg.__dict__, "snake_up": False}
        )
        out_ns = ffn_nouter_v2.wan_ffn_up_v2(
            x, scale, shift, wu_ck, bu, eps=1e-6, cfg=cfg_nosnake, interpret=True
        )
        assert bool(jnp.array_equal(out, out_ns))


def test_check_cfg_fuse_norm_validation():
    with pytest.raises(ValueError, match="norm_rows"):
        ffn_nouter_v2._check_cfg(
            256,
            256,
            256,
            ffn_nouter_v2.FfnNOuterV2Config(
                bm_up=256,
                bn_up=256,
                bk_up=128,
                bm_dn=256,
                bn_dn=256,
                bk_dn=128,
                fuse_norm=True,
                norm_rows=12,
            ),
        )
    with pytest.raises(ValueError, match="sub_n_up"):
        ffn_nouter_v2._check_cfg(
            256,
            256,
            256,
            ffn_nouter_v2.FfnNOuterV2Config(
                bm_up=256,
                bn_up=256,
                bk_up=128,
                bm_dn=256,
                bn_dn=256,
                bk_dn=128,
                fuse_norm=True,
                sub_n_up=512,
            ),
        )


# ---------------------------------------------------------------------------
# wan_ffn_megakernel hooks
# ---------------------------------------------------------------------------


def test_resolve_to_out_linear():
    mod = _import_wan_ffn_megakernel()
    lin = torch.nn.Linear(8, 8, dtype=torch.bfloat16)
    assert mod._resolve_to_out_linear(lin) is lin
    assert mod._resolve_to_out_linear(torch.nn.ModuleList([lin])) is lin
    assert mod._resolve_to_out_linear(torch.nn.ModuleList()) is None
    assert mod._resolve_to_out_linear([lin]) is lin
    assert mod._resolve_to_out_linear((lin,)) is lin
    assert mod._resolve_to_out_linear([]) is None
    assert mod._resolve_to_out_linear(None) is None


def test_resolve_kn_targets_and_auto_exclusions(monkeypatch: pytest.MonkeyPatch):
    mod = _import_wan_ffn_megakernel()
    for k in (
        "VLLM_OMNI_TPU_WAN_MK_FFN",
        "VLLM_OMNI_TPU_WAN_MK_QKV",
        "VLLM_OMNI_TPU_WAN_MK_OPROJ_XATTN",
        "VLLM_OMNI_TPU_WAN_MK_OPROJ_REVA2A",
        "VLLM_OMNI_TPU_WAN_MK_XATTN_CHAIN",
        "VLLM_OMNI_TPU_WAN_MK_TO_OUT_RES2",
    ):
        monkeypatch.delenv(k, raising=False)

    all_str = "qkv,ffn_up,ffn_dn,to_out1,cross_q,to_out2"
    assert mod._resolve_kn_targets(all_str) == {
        "qkv",
        "ffn_up",
        "ffn_dn",
        "to_out1",
        "cross_q",
        "to_out2",
    }

    with pytest.raises(ValueError, match="crossq"):
        mod._resolve_kn_targets("ffn_up,crossq")

    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_MK_QKV", "1")
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_MK_OPROJ_XATTN", "1")
    # MK_OPROJ_XATTN alone keeps cross_q & to_out2 enabled (Track D calls attn2).
    assert mod._resolve_kn_targets(all_str) == {
        "ffn_up",
        "ffn_dn",
        "cross_q",
        "to_out2",
    }

    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_MK_FFN", "1")
    assert mod._resolve_kn_targets(all_str) == {"cross_q", "to_out2"}

    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_MK_TO_OUT_RES2", "1")
    assert mod._resolve_kn_targets(all_str) == {"cross_q"}

    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_MK_TO_OUT_RES2")
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_MK_XATTN_CHAIN", "1")
    assert mod._resolve_kn_targets(all_str) == set()

    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_MK_OPROJ_XATTN")
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_MK_OPROJ_REVA2A", "1")
    assert "to_out1" not in mod._resolve_kn_targets("to_out1")


def test_wrap_kn_linear_tpu_orig_forward_both_orders_and_double_wrap(
    monkeypatch: pytest.MonkeyPatch,
):
    mod = _import_wan_ffn_megakernel()
    calls: list[str] = []

    def _fake_op(*, has_bias: bool):
        def _run(x, w_kn, b=None):
            calls.append(f"jax_op:{has_bias}")
            out = torch.matmul(x, w_kn)
            return out + b if b is not None else out

        return _run

    monkeypatch.setattr(mod, "_wan_kn_linear_op", _fake_op)

    # Order B: fence installed _tpu_orig_forward BEFORE _wrap_kn_linear.
    to_q = torch.nn.Linear(16, 16, bias=True, dtype=torch.bfloat16)
    orig = to_q.forward
    to_q._tpu_orig_forward = orig  # type: ignore[attr-defined]
    to_q.forward = lambda x: orig(x)  # type: ignore[method-assign]

    assert mod._wrap_kn_linear(to_q, replace_weights=False, method="jax_op") is True
    x_cpu = torch.randn(1, 128, 16, dtype=torch.bfloat16)
    expected = orig(x_cpu)
    out = to_q._tpu_orig_forward(_FakeTpuTensor(x_cpu))  # type: ignore[attr-defined]
    assert calls == ["jax_op:True"]
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)

    # Order A: _wrap_kn_linear first, then fence copies _tpu_orig_forward.
    to_q2 = torch.nn.Linear(16, 16, bias=True, dtype=torch.bfloat16)
    assert mod._wrap_kn_linear(to_q2, replace_weights=False, method="jax_op") is True
    saved_kn = to_q2.forward
    to_q2._tpu_orig_forward = saved_kn  # type: ignore[attr-defined]
    to_q2.forward = lambda x: saved_kn(x)  # type: ignore[method-assign]
    # Re-wrapping after fence must be a no-op (double-wrap guard).
    assert mod._wrap_kn_linear(to_q2, replace_weights=False, method="jax_op") is False
    out2 = to_q2._tpu_orig_forward(_FakeTpuTensor(x_cpu))  # type: ignore[attr-defined]
    assert len(calls) == 2
    assert out2.shape == (1, 128, 16)


def test_wrap_kn_linear_alignment_guard_and_released_weight_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    mod = _import_wan_ffn_megakernel()
    op_calls = 0

    def _fake_op(*, has_bias: bool):
        def _run(x, w_kn, b=None):
            nonlocal op_calls
            op_calls += 1
            out = torch.matmul(x, w_kn)
            return out + b if b is not None else out

        return _run

    monkeypatch.setattr(mod, "_wan_kn_linear_op", _fake_op)

    lin = torch.nn.Linear(16, 16, bias=True, dtype=torch.bfloat16)
    orig_w = lin.weight.detach().clone()
    orig_b = lin.bias.detach().clone()
    assert mod._wrap_kn_linear(lin, replace_weights=False, method="jax_op") is True

    # Unaligned S=18900 (18900 % 128 == 84) must fall back BEFORE packing.
    x_unaligned = torch.randn(1, 130, 16, dtype=torch.bfloat16)
    out_u = lin(_FakeTpuTensor(x_unaligned))
    assert op_calls == 0
    assert not hasattr(lin, wan_kn_tile_pack._PACKED_2D_ATTR)
    torch.testing.assert_close(
        out_u, torch.nn.functional.linear(x_unaligned, orig_w, orig_b)
    )

    # Aligned S=128 triggers KN path.
    x_aligned = torch.randn(1, 128, 16, dtype=torch.bfloat16)
    _ = lin(_FakeTpuTensor(x_aligned))
    assert op_calls == 1

    # Simulate replace=True having released lin.weight to an empty sentinel.
    cached_key, cached_w_kn = getattr(lin, wan_kn_tile_pack._PACKED_2D_ATTR)
    sentinel = torch.nn.Parameter(
        torch.empty(0, dtype=torch.bfloat16), requires_grad=False
    )
    lin._parameters["weight"] = sentinel
    object.__setattr__(lin, wan_kn_tile_pack._PACKED_2D_ATTR, (sentinel, cached_w_kn))

    # Subsequent unaligned call still succeeds using cached w_kn.t().
    out_mixed = lin(_FakeTpuTensor(x_unaligned))
    assert op_calls == 1
    assert torch.equal(
        out_mixed, torch.nn.functional.linear(x_unaligned, orig_w, orig_b)
    )


@pytest.mark.parametrize("method", ["jax_op", "matmul"])
@pytest.mark.parametrize("return_bias", [False, True])
@pytest.mark.parametrize("skip_bias_add", [False, True])
def test_wrap_kn_linear_methods_and_bias_contracts(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    return_bias: bool,
    skip_bias_add: bool,
):
    mod = _import_wan_ffn_megakernel()

    def _fake_op(*, has_bias: bool):
        def _run(x, w_kn, b=None):
            out = torch.matmul(x, w_kn)
            return out + b if has_bias else out

        return _run

    monkeypatch.setattr(mod, "_wan_kn_linear_op", _fake_op)

    lin = torch.nn.Linear(16, 16, bias=True, dtype=torch.bfloat16)
    lin.return_bias = return_bias  # type: ignore[attr-defined]
    lin.skip_bias_add = skip_bias_add  # type: ignore[attr-defined]
    assert mod._wrap_kn_linear(lin, replace_weights=False, method=method) is True

    x = torch.randn(1, 128, 16, dtype=torch.bfloat16)
    res = lin(_FakeTpuTensor(x))
    ref_no_b = torch.matmul(x, lin.weight.detach().t())
    ref = ref_no_b if skip_bias_add else ref_no_b + lin.bias.detach()

    if return_bias:
        out, out_bias = res
        assert torch.equal(out, ref)
        if skip_bias_add:
            assert out_bias is lin.bias
        else:
            assert out_bias is None
    else:
        assert torch.equal(res, ref)


def test_wrap_kn_linear_skips_unsupported_modules():
    mod = _import_wan_ffn_megakernel()
    assert mod._wrap_kn_linear(None, replace_weights=False) is False

    fp32_lin = torch.nn.Linear(8, 8, dtype=torch.float32)
    assert mod._wrap_kn_linear(fp32_lin, replace_weights=False) is False

    tp_lin = torch.nn.Linear(8, 8, dtype=torch.bfloat16)
    tp_lin.tp_size = 2  # type: ignore[attr-defined]
    assert mod._wrap_kn_linear(tp_lin, replace_weights=False) is False

    q_lin = torch.nn.Linear(8, 8, dtype=torch.bfloat16)

    class _FakeFp8QuantMethod:
        pass

    q_lin.quant_method = _FakeFp8QuantMethod()  # type: ignore[attr-defined]
    assert mod._wrap_kn_linear(q_lin, replace_weights=False) is False


def test_install_kn_targets_direct_and_modulelist_to_out():
    mod = _import_wan_ffn_megakernel()

    def _mk_lin():
        return torch.nn.Linear(8, 8, dtype=torch.bfloat16)

    block = types.SimpleNamespace(
        attn1=types.SimpleNamespace(to_qkv=_mk_lin(), to_out=_mk_lin()),
        attn2=types.SimpleNamespace(
            to_q=_mk_lin(), to_out=torch.nn.ModuleList([_mk_lin()])
        ),
        ffn=types.SimpleNamespace(
            net_0=types.SimpleNamespace(proj=_mk_lin()), net_2=_mk_lin()
        ),
    )
    wrapped = mod._install_kn_targets(
        block,
        {"qkv", "ffn_up", "ffn_dn", "to_out1", "cross_q", "to_out2"},
        replace_weights=False,
        method="jax_op",
    )
    assert wrapped == ["qkv", "ffn_up", "ffn_dn", "to_out1", "cross_q", "to_out2"]
    assert getattr(block, mod._KN_INSTALLED) is True


def test_pending_ffn_contract():
    mod = _import_wan_ffn_megakernel()
    x = torch.ones(1, 4, 8, dtype=torch.bfloat16)
    gate = torch.full((1, 1, 8), 2.0, dtype=torch.bfloat16)
    pending = mod._PendingFfn(lambda rx, rg: rx + rg, x)
    out = x + pending * gate
    assert torch.equal(out, x + gate)

    p2 = mod._PendingFfn(lambda rx, rg: rx + rg, x)
    _ = p2 * gate
    with pytest.raises(RuntimeError, match="gated twice"):
        _ = p2 * gate

    p3 = mod._PendingFfn(lambda rx, rg: rx + rg, x)
    with pytest.raises(RuntimeError, match="block forward is not"):
        _ = x.clone() + p3 * gate


def test_default_off_patches_are_noop(monkeypatch: pytest.MonkeyPatch):
    mod = _import_wan_ffn_megakernel()
    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_KN_PACK", raising=False)
    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_MK_FFN", raising=False)
    # Neither should attempt to import vllm_omni when disabled.
    mod.patch_wan_kn_linear_pack()
    mod.patch_wan_ffn_megakernel()


def test_patch_wan_kn_linear_pack_rejects_bad_method(monkeypatch: pytest.MonkeyPatch):
    mod = _import_wan_ffn_megakernel()
    fake_pkg = types.ModuleType("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer")

    class _FakeBlock:
        def forward(self, x):
            return x

    fake_pkg.WanTransformerBlock = _FakeBlock  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm_omni.diffusion.models.wan2_2.wan2_2_transformer", fake_pkg
    )
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_KN_PACK", "1")
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_KN_PACK_TARGETS", "ffn_up")
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_KN_PACK_METHOD", "invalid")
    with pytest.raises(ValueError, match="METHOD"):
        mod.patch_wan_kn_linear_pack()
