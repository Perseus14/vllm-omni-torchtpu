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
"""Standalone CPU-interpret unit tests for ``proj_nouter_v2`` Pallas kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from vllm_omni_torchtpu.kernels.megakernels import proj_nouter_v2


def _bf16_jax(
    rng: np.random.Generator, shape: tuple[int, ...], scale: float = 1.0
) -> jax.Array:
    return jnp.asarray(
        rng.standard_normal(shape, dtype=np.float32) * scale, dtype=jnp.bfloat16
    )


def _pack_kn_chunks(w_nk: jax.Array, chunk: int) -> jax.Array:
    n, k = w_nk.shape
    return jnp.transpose(w_nk.reshape(n // chunk, chunk, k), (0, 2, 1))


def _pack_kn_subchunks(w_nk: jax.Array, chunk: int, sub: int) -> jax.Array:
    n, k = w_nk.shape
    return jnp.transpose(w_nk.reshape(n // chunk, chunk // sub, sub, k), (0, 1, 3, 2))


def _small_cfg(
    *,
    bm: int = 256,
    bn_qkv: int = 256,
    bk_qkv: int = 128,
    bn_out: int = 256,
    bk_out: int = 128,
    sub_m_out: int = 256,
    sub_n_out: int = 256,
    prefetch_w_out: bool = False,
    one_pass_norm: bool = True,
    f32_bias_qkv: bool = False,
    snake_qkv: bool = True,
) -> proj_nouter_v2.ProjNOuterV2Config:
    return proj_nouter_v2.ProjNOuterV2Config(
        bm_qkv=bm,
        bn_qkv=bn_qkv,
        bk_qkv=bk_qkv,
        w_buf_qkv=2,
        sub_n_qkv=256,
        ep_rows_qkv=64,
        norm_rows=16,
        snake_qkv=snake_qkv,
        f32_bias_qkv=f32_bias_qkv,
        one_pass_norm=one_pass_norm,
        bm_out=bm,
        bn_out=bn_out,
        bk_out=bk_out,
        w_buf_out=1,
        ep_rows_out=64,
        sub_m_out=sub_m_out,
        sub_n_out=sub_n_out,
        prefetch_w_out=prefetch_w_out,
        lp_scheduler=False,
    )


def _ref_norm_proj(
    x: jax.Array,
    scale: jax.Array,
    shift: jax.Array,
    w_nk: jax.Array,
    b: jax.Array,
    *,
    eps: float = 1e-6,
) -> jax.Array:
    xf = x.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    xn = (xf - mean) * lax.rsqrt(var + jnp.float32(eps))
    sc = scale.astype(jnp.float32).reshape(scale.shape[0], 1, -1)
    sh = shift.astype(jnp.float32).reshape(shift.shape[0], 1, -1)
    xn = (xn * (jnp.float32(1.0) + sc) + sh).astype(jnp.bfloat16)
    acc = lax.dot_general(
        xn,
        w_nk.T,
        (((2,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    return acc.astype(jnp.bfloat16) + b.astype(jnp.bfloat16)


def _rel_l2(a: jax.Array, b: jax.Array) -> float:
    af = np.asarray(a, dtype=np.float32)
    bf = np.asarray(b, dtype=np.float32)
    return float(np.linalg.norm(af - bf) / (np.linalg.norm(bf) + 1e-12))


@pytest.mark.parametrize("seq_len", [256, 270, 512])
@pytest.mark.parametrize("one_pass_norm", [True, False])
@pytest.mark.parametrize("chunk_packed", [True, False])
def test_wan_norm_proj_v2_parity(
    seq_len: int, one_pass_norm: bool, chunk_packed: bool
) -> None:
    rng = np.random.default_rng(123)
    batch, dim, out_dim = 1, 256, 768
    cfg = _small_cfg(bm=256, bn_qkv=256, bk_qkv=128, one_pass_norm=one_pass_norm)

    x = _bf16_jax(rng, (batch, seq_len, dim))
    scale = _bf16_jax(rng, (batch, 1, dim), scale=0.1)
    shift = _bf16_jax(rng, (batch, 1, dim), scale=0.1)
    w_nk = _bf16_jax(rng, (out_dim, dim), scale=0.05)
    b = _bf16_jax(rng, (out_dim,), scale=0.1)

    w_in = _pack_kn_chunks(w_nk, cfg.bn_qkv) if chunk_packed else w_nk.T
    out = proj_nouter_v2.wan_norm_proj_v2(
        x, scale, shift, w_in, b, eps=1e-6, cfg=cfg, interpret=True
    )
    ref = _ref_norm_proj(x, scale, shift, w_nk, b, eps=1e-6)

    assert out.shape == (batch, seq_len, out_dim)
    assert out.dtype == jnp.bfloat16
    assert _rel_l2(out, ref) < 1e-3


def test_wan_norm_proj_v2_batch2_f32_bias() -> None:
    rng = np.random.default_rng(7)
    batch, seq_len, dim, out_dim = 2, 260, 256, 512
    cfg = _small_cfg(bm=256, bn_qkv=256, bk_qkv=128, f32_bias_qkv=True)

    x = _bf16_jax(rng, (batch, seq_len, dim))
    scale = _bf16_jax(rng, (batch, 1, dim), scale=0.1)
    shift = _bf16_jax(rng, (batch, 1, dim), scale=0.1)
    w_nk = _bf16_jax(rng, (out_dim, dim), scale=0.05)
    b = _bf16_jax(rng, (out_dim,), scale=0.1)

    w_in = _pack_kn_chunks(w_nk, cfg.bn_qkv)
    out = proj_nouter_v2.wan_norm_proj_v2(
        x, scale, shift, w_in, b, eps=1e-6, cfg=cfg, interpret=True
    )
    ref = _ref_norm_proj(x, scale, shift, w_nk, b, eps=1e-6)
    assert out.shape == (batch, seq_len, out_dim)
    assert _rel_l2(out, ref) < 3e-3


@pytest.mark.parametrize("seq_len", [256, 270, 512])
@pytest.mark.parametrize("prefetch", [True, False])
@pytest.mark.parametrize("gate_dtype", [jnp.bfloat16, jnp.float32])
def test_wan_out_proj_v2_gated_parity(
    seq_len: int, prefetch: bool, gate_dtype: jnp.dtype
) -> None:
    rng = np.random.default_rng(42)
    batch, dim = 1, 512
    cfg = _small_cfg(
        bm=256,
        bn_out=256,
        bk_out=128,
        sub_m_out=256,
        sub_n_out=256,
        prefetch_w_out=prefetch,
    )

    a = _bf16_jax(rng, (batch, seq_len, dim))
    x_res = _bf16_jax(rng, (batch, seq_len, dim))
    gate = jnp.asarray(
        rng.standard_normal((batch, 1, dim), dtype=np.float32) * 0.2, dtype=gate_dtype
    )
    w_nk = _bf16_jax(rng, (dim, dim), scale=0.05)
    b = _bf16_jax(rng, (dim,), scale=0.1)

    w_in = (
        _pack_kn_subchunks(w_nk, cfg.bn_out, cfg.sub_n_out)
        if prefetch
        else _pack_kn_chunks(w_nk, cfg.bn_out)
    )
    out = proj_nouter_v2.wan_out_proj_v2(
        a, x_res, gate, w_in, b, cfg=cfg, interpret=True
    )

    acc = lax.dot_general(
        a, w_nk.T, (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    lin = acc.astype(jnp.bfloat16) + b
    if gate_dtype == jnp.bfloat16:
        ref = x_res + lin * gate
    else:
        ref = (x_res.astype(jnp.float32) + lin.astype(jnp.float32) * gate).astype(
            jnp.bfloat16
        )

    assert out.shape == (batch, seq_len, dim)
    assert out.dtype == jnp.bfloat16
    assert _rel_l2(out, ref) < 2e-3


@pytest.mark.parametrize("seq_len", [256, 270, 512])
@pytest.mark.parametrize("prefetch", [True, False])
def test_wan_out_proj_nogate_v2_parity(seq_len: int, prefetch: bool) -> None:
    rng = np.random.default_rng(99)
    batch, dim = 2, 512
    cfg = _small_cfg(
        bm=256,
        bn_out=256,
        bk_out=128,
        sub_m_out=256,
        sub_n_out=256,
        prefetch_w_out=prefetch,
    )

    a = _bf16_jax(rng, (batch, seq_len, dim))
    x_res = _bf16_jax(rng, (batch, seq_len, dim))
    w_nk = _bf16_jax(rng, (dim, dim), scale=0.05)
    b = _bf16_jax(rng, (dim,), scale=0.1)

    w_in = (
        _pack_kn_subchunks(w_nk, cfg.bn_out, cfg.sub_n_out)
        if prefetch
        else _pack_kn_chunks(w_nk, cfg.bn_out)
    )
    out = proj_nouter_v2.wan_out_proj_nogate_v2(
        a, x_res, w_in, b, cfg=cfg, interpret=True
    )

    acc = lax.dot_general(
        a, w_nk.T, (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    ref = x_res + (acc.astype(jnp.bfloat16) + b)

    assert out.shape == (batch, seq_len, dim)
    assert out.dtype == jnp.bfloat16
    assert _rel_l2(out, ref) < 2e-3


def test_wan_out_proj_v2_rejects_non_4d_when_prefetch() -> None:
    rng = np.random.default_rng(1)
    cfg = _small_cfg(prefetch_w_out=True)
    a = _bf16_jax(rng, (1, 256, 256))
    x_res = _bf16_jax(rng, (1, 256, 256))
    gate = _bf16_jax(rng, (1, 1, 256))
    w_3d = _bf16_jax(rng, (1, 256, 256))
    b = _bf16_jax(rng, (256,))
    with pytest.raises(ValueError, match="requires 4D"):
        proj_nouter_v2.wan_out_proj_v2(a, x_res, gate, w_3d, b, cfg=cfg, interpret=True)
