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
"""Standalone CPU-interpret unit tests for ``ffn_nouter_v2`` Pallas kernels.

Ported from upstream PR #54 (credit: Jitendra Jalwaniya).
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax import lax

from vllm_omni_torchtpu.kernels.megakernels import ffn_nouter_v2


def _bf16_jax(
    rng: np.random.Generator, shape: tuple[int, ...], scale: float = 1.0
) -> jax.Array:
    return jnp.asarray(
        rng.standard_normal(shape, dtype=np.float32) * scale, dtype=jnp.bfloat16
    )


def _pack_kn_chunks(w_nk: jax.Array, chunk: int) -> jax.Array:
    """Pack ``(N, K)`` into contiguous ``(N // chunk, K, chunk)``."""
    n, k = w_nk.shape
    return jnp.transpose(w_nk.reshape(n // chunk, chunk, k), (0, 2, 1))


def _pack_kn_subchunks(w_nk: jax.Array, chunk: int, sub: int) -> jax.Array:
    """Pack ``(N, K)`` into contiguous ``(N // chunk, chunk // sub, K, sub)``."""
    n, k = w_nk.shape
    return jnp.transpose(w_nk.reshape(n // chunk, chunk // sub, sub, k), (0, 1, 3, 2))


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
    ref = jax.nn.gelu(xs, approximate=True)
    np.testing.assert_allclose(np.asarray(y), np.asarray(ref), rtol=1e-6, atol=1e-6)
    assert abs(float(y[0])) < 1e-30
    assert float(y[-1]) == 1e4


@pytest.mark.parametrize(
    ("prefetch_w_dn", "w_rank"),
    [(False, 2), (False, 3), (True, 4)],
)
@pytest.mark.parametrize("n_m", [1, 3])
@pytest.mark.parametrize("gate_dtype", [jnp.bfloat16, jnp.float32])
def test_wan_ffn_dn_v2_bit_exact(
    prefetch_w_dn: bool, w_rank: int, n_m: int, gate_dtype: Any
) -> None:
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
    from jax.experimental.pallas import tpu as pltpu

    rng = np.random.default_rng(100 + n_m + 10 * w_rank)
    bm_dn, bn_dn, sub_n = 256, 512, 256
    seq_len, dim, ffn_dim = n_m * bm_dn, 1024, 256
    cfg = _small_cfg(
        bm=bm_dn,
        bn_dn=bn_dn,
        sub_m_dn=256,
        sub_n_dn=sub_n,
        prefetch_w_dn=prefetch_w_dn,
    )
    g = _bf16_jax(rng, (1, seq_len, ffn_dim), scale=1.5)
    x_res = _bf16_jax(rng, (1, seq_len, dim), scale=3.0)
    w_nk = _bf16_jax(rng, (dim, ffn_dim), scale=1.0 / np.sqrt(ffn_dim))
    b_dn = _bf16_jax(rng, (dim,), scale=0.3)
    gate = jnp.asarray(
        rng.standard_normal((1, 1, dim), dtype=np.float32) * 0.7, dtype=gate_dtype
    )
    w_kn = w_nk.T
    if w_rank == 2:
        w_in = w_kn
    elif w_rank == 3:
        w_in = _pack_kn_chunks(w_nk, bn_dn)
    else:
        w_in = _pack_kn_subchunks(w_nk, bn_dn, sub_n)
    interp = pltpu.InterpretParams(detect_races=True)

    pltpu.reset_tpu_interpret_mode_state()
    out = ffn_nouter_v2.wan_ffn_dn_v2(
        g, x_res, gate, w_in, b_dn, cfg=cfg, interpret=interp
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
    if gate_dtype == jnp.bfloat16 or jax.default_backend() == "cpu":
        assert bool(jnp.array_equal(out, ref))
    else:
        # On TPU, XLA fuses `bf16(acc) + b` and FMA differently between the
        # race-checked interpret kernel (host callbacks around ref reads) and
        # `@jax.jit _jit_ref` (1-ULP BF16 rounding difference on `lin * gate`).
        out_f = np.asarray(out, dtype=np.float64)
        ref_f = np.asarray(ref, dtype=np.float64)
        rel_l2 = float(np.linalg.norm(out_f - ref_f) / np.linalg.norm(ref_f))
        cos = float(
            np.dot(out_f.ravel(), ref_f.ravel())
            / (np.linalg.norm(out_f) * np.linalg.norm(ref_f))
        )
        assert float(np.abs(out_f - ref_f).mean()) < 5e-3
        assert rel_l2 < 3e-3
        assert cos > 0.99999


@pytest.mark.parametrize("w_rank", [2, 3])
@pytest.mark.parametrize("one_pass_norm", [False, True])
def test_wan_ffn_up_v2_mouter_fused_norm_exact(
    w_rank: int, one_pass_norm: bool
) -> None:
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
    from jax.experimental.pallas import tpu as pltpu

    rng = np.random.default_rng(77 + int(one_pass_norm) + 10 * w_rank)
    seq_len, dim, ffn_dim = 768, 256, 512
    cfg = _small_cfg(bm=256, one_pass_norm=one_pass_norm)
    x = _bf16_jax(rng, (1, seq_len, dim), scale=1.5)
    scale = _bf16_jax(rng, (1, 1, dim), scale=0.2)
    shift = _bf16_jax(rng, (1, 1, dim), scale=0.2)
    wu_nk = _bf16_jax(rng, (ffn_dim, dim), scale=1.0 / np.sqrt(dim))
    bu = _bf16_jax(rng, (ffn_dim,), scale=0.1)
    wu_kn = wu_nk.T
    wu_in = wu_kn if w_rank == 2 else _pack_kn_chunks(wu_nk, cfg.bn_up)

    pltpu.reset_tpu_interpret_mode_state()
    out = ffn_nouter_v2.wan_ffn_up_v2(
        x,
        scale,
        shift,
        wu_in,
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

    wu_ck = _pack_kn_chunks(wu_nk, cfg.bn_up)
    wd_sub = _pack_kn_subchunks(wd_nk, cfg.bn_dn, cfg.sub_n_dn)
    interp = pltpu.InterpretParams(detect_races=True)

    # Use the same interpret mode (`interpret=True`) for both `out_s` and
    # `out_full` so XLA TPU lowers both to identical fusion graphs (comparing
    # `detect_races=True` against `interpret=True` differs by 1 BF16 ULP on
    # TPU due to host-callback fusion barriers).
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
        interpret=True,
    )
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
    # Strictly token-wise: rows 0..599 must be bit-identical regardless of tail rows.
    assert bool(jnp.array_equal(out_s, out_full[:, :seq_len, :]))

    # Separately run the padded path under `detect_races=True` to verify zero races.
    pltpu.reset_tpu_interpret_mode_state()
    out_s_race = ffn_nouter_v2.wan_ffn_nouter_v2(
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
    if jax.default_backend() == "cpu":
        assert bool(jnp.array_equal(out_s_race, out_s))
    else:
        r_f = np.asarray(out_s_race, dtype=np.float64)
        s_f = np.asarray(out_s, dtype=np.float64)
        cos_race = float(
            np.dot(r_f.ravel(), s_f.ravel())
            / (np.linalg.norm(r_f) * np.linalg.norm(s_f))
        )
        assert cos_race > 0.99999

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


@pytest.mark.parametrize("one_pass_norm", [False, True])
def test_wan_ffn_up_v2_offset_mean_cancellation(one_pass_norm: bool) -> None:
    """Verify two-pass norm stays accurate at |mean| >> std; bound one-pass drift."""
    from jax.experimental.pallas import tpu as pltpu

    rng = np.random.default_rng(177 + int(one_pass_norm))
    seq_len, dim, ffn_dim = 512, 256, 512
    cfg = _small_cfg(bm=256, one_pass_norm=one_pass_norm)
    x = jnp.asarray(
        8.0 + rng.standard_normal((1, seq_len, dim), dtype=np.float32) * 0.5,
        dtype=jnp.bfloat16,
    )
    scale = _bf16_jax(rng, (1, 1, dim), scale=0.2)
    shift = _bf16_jax(rng, (1, 1, dim), scale=0.2)
    wu_nk = _bf16_jax(rng, (ffn_dim, dim), scale=1.0 / np.sqrt(dim))
    bu = _bf16_jax(rng, (ffn_dim,), scale=0.1)
    wu_ck = _pack_kn_chunks(wu_nk, cfg.bn_up)

    pltpu.reset_tpu_interpret_mode_state()
    out = ffn_nouter_v2.wan_ffn_up_v2(
        x, scale, shift, wu_ck, bu, eps=1e-6, cfg=cfg, interpret=True
    )
    xf = x.astype(jnp.float32)
    mean = jnp.sum(xf, axis=-1, keepdims=True) * jnp.float32(1.0 / dim)
    diff = xf - mean
    var = jnp.sum(diff * diff, axis=-1, keepdims=True) * jnp.float32(1.0 / dim)
    xn = (
        diff
        * lax.rsqrt(var + jnp.float32(1e-6))
        * (jnp.float32(1.0) + scale.astype(jnp.float32))
        + shift.astype(jnp.float32)
    ).astype(jnp.bfloat16)
    acc = _tiled_dot_f32(xn, wu_nk.T, cfg.bk_up)
    ref = ffn_nouter_v2.exact_gelu_f32(acc + bu.astype(jnp.float32), "logistic").astype(
        jnp.bfloat16
    )

    out_f = np.asarray(out, dtype=np.float64)
    ref_f = np.asarray(ref, dtype=np.float64)
    rel_l2 = float(np.linalg.norm(out_f - ref_f) / np.linalg.norm(ref_f))
    if not one_pass_norm:
        assert rel_l2 < 1e-4
    else:
        # E[x^2] - mean^2 cancels at mean=8, std=0.5 (~6e-4 vs ~1.6e-5 at mean=0).
        assert 1e-4 < rel_l2 < 2e-3


def test_cparams_rejects_small_vmem_chip(monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses

    from vllm_omni_torchtpu.kernels.diffusion_attention import block_sizes

    small = dataclasses.replace(
        block_sizes.V7_SPEC, name="v5e", vmem_bytes=16 * 1024 * 1024
    )
    monkeypatch.setattr(ffn_nouter_v2, "detect_spec", lambda: small)
    with pytest.raises(ValueError, match="59 MiB VMEM.*v5e.*16 MiB"):
        ffn_nouter_v2._cparams(ffn_nouter_v2.DEFAULT_NOUTER_V2_CONFIG, interpret=False)


def test_wan_ffn_nouter_v2_batch2_vmap_matches_batch1() -> None:
    from jax.experimental.pallas import tpu as pltpu

    rng = np.random.default_rng(311)
    seq_len, dim, ffn_dim = 512, 256, 256
    cfg = _small_cfg(bm=256, bn_dn=256, sub_m_dn=256, sub_n_dn=256, prefetch_w_dn=True)
    x = _bf16_jax(rng, (2, seq_len, dim), scale=1.5)
    scale = _bf16_jax(rng, (2, 1, dim), scale=0.2)
    shift = _bf16_jax(rng, (2, 1, dim), scale=0.2)
    gate = _bf16_jax(rng, (2, 1, dim), scale=0.5)
    wu_nk = _bf16_jax(rng, (ffn_dim, dim), scale=1.0 / np.sqrt(dim))
    bu = _bf16_jax(rng, (ffn_dim,), scale=0.1)
    wd_nk = _bf16_jax(rng, (dim, ffn_dim), scale=1.0 / np.sqrt(ffn_dim))
    bd = _bf16_jax(rng, (dim,), scale=0.1)
    wu_ck = _pack_kn_chunks(wu_nk, cfg.bn_up)
    wd_sub = _pack_kn_subchunks(wd_nk, cfg.bn_dn, cfg.sub_n_dn)

    pltpu.reset_tpu_interpret_mode_state()
    out_b2 = ffn_nouter_v2.wan_ffn_nouter_v2(
        x, scale, shift, gate, wu_ck, bu, wd_sub, bd, eps=1e-6, cfg=cfg, interpret=True
    )
    out_0 = ffn_nouter_v2.wan_ffn_nouter_v2(
        x[0:1],
        scale[0:1],
        shift[0:1],
        gate[0:1],
        wu_ck,
        bu,
        wd_sub,
        bd,
        eps=1e-6,
        cfg=cfg,
        interpret=True,
    )
    out_1 = ffn_nouter_v2.wan_ffn_nouter_v2(
        x[1:2],
        scale[1:2],
        shift[1:2],
        gate[1:2],
        wu_ck,
        bu,
        wd_sub,
        bd,
        eps=1e-6,
        cfg=cfg,
        interpret=True,
    )
    assert bool(jnp.array_equal(out_b2[0:1], out_0))
    assert bool(jnp.array_equal(out_b2[1:2], out_1))


def test_wan_ffn_nouter_v2_op_distinct_names_for_all_cfg_fields() -> None:
    import dataclasses

    pytest.importorskip("torch_tpu._internal.pallas")
    base = ffn_nouter_v2.DEFAULT_NOUTER_V2_CONFIG
    op_base = ffn_nouter_v2.wan_ffn_nouter_v2_op(base)
    for field, val in (
        ("ep_rows_up", 128),
        ("ep_rows_dn", 128),
        ("vmem_limit_bytes", 48 * 1024 * 1024),
    ):
        other = dataclasses.replace(base, **{field: val})
        op_other = ffn_nouter_v2.wan_ffn_nouter_v2_op(other)
        assert op_other._qualname != op_base._qualname


@pytest.mark.parametrize(
    ("bad_shape", "match"),
    [
        ((512, 256), r"expected 2D w_up shape \(256, 512\)"),
        ((2, 512, 256), r"expected 3D w_up shape \(2, 256, 256\)"),
        ((2, 1, 256, 256), r"expected 2D \(256, 512\) or 3D \(2, 256, 256\) w_up"),
    ],
)
def test_wan_ffn_up_v2_rejects_bad_weight_shape(
    bad_shape: tuple[int, ...], match: str
) -> None:
    seq_len, dim, ffn_dim = 256, 256, 512
    cfg = _small_cfg(bm=256)
    x = jnp.zeros((1, seq_len, dim), dtype=jnp.bfloat16)
    mod = jnp.zeros((1, 1, dim), dtype=jnp.bfloat16)
    bu = jnp.zeros((ffn_dim,), dtype=jnp.bfloat16)
    w_bad = jnp.zeros(bad_shape, dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match=match):
        ffn_nouter_v2.wan_ffn_up_v2(
            x, mod, mod, w_bad, bu, eps=1e-6, cfg=cfg, interpret=True
        )


@pytest.mark.parametrize(
    ("prefetch_w_dn", "bad_shape", "match"),
    [
        (False, (512, 256), r"expected 2D w_dn shape \(256, 512\)"),
        (False, (2, 512, 256), r"expected 3D w_dn shape \(2, 256, 256\)"),
        (
            False,
            (2, 1, 256, 256),
            r"prefetch_w_dn=False requires 2D \(256, 512\) or 3D \(2, 256, 256\) w_dn",
        ),
        (True, (256, 512), r"prefetch_w_dn=True requires 4D"),
        (True, (2, 2, 256, 256), r"prefetch_w_dn=True expected weight shape"),
    ],
)
def test_wan_ffn_dn_v2_rejects_bad_weight_shape(
    prefetch_w_dn: bool, bad_shape: tuple[int, ...], match: str
) -> None:
    seq_len, dim, ffn_dim = 256, 512, 256
    cfg = _small_cfg(
        bm=256,
        bn_dn=256,
        sub_m_dn=256,
        sub_n_dn=256,
        prefetch_w_dn=prefetch_w_dn,
    )
    g = jnp.zeros((1, seq_len, ffn_dim), dtype=jnp.bfloat16)
    x_res = jnp.zeros((1, seq_len, dim), dtype=jnp.bfloat16)
    gate = jnp.zeros((1, 1, dim), dtype=jnp.bfloat16)
    b_dn = jnp.zeros((dim,), dtype=jnp.bfloat16)
    w_bad = jnp.zeros(bad_shape, dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match=match):
        ffn_nouter_v2.wan_ffn_dn_v2(
            g, x_res, gate, w_bad, b_dn, cfg=cfg, interpret=True
        )
