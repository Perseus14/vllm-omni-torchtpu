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
"""CPU parity, 2D Ring/Ulysses boundary, and TPU StableHLO tests for Track C."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from jax.sharding import Mesh, PartitionSpec

from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import LOG2_E
from vllm_omni_torchtpu.kernels.megakernels.qkv_rope_d2d import (
    qkv_rope_d2d_jax,
)
from vllm_omni_torchtpu.ring_ulysses_bhsd import (
    RING_FIXED_M_ENV,
    RING_ULYSSES_NATIVE_SPLIT_ENV,
    _ring_ulysses_attention_body,
)


def _reference_qkv_norm_rope(
    x_t: torch.Tensor,
    sc_t: torch.Tensor,
    sh_t: torch.Tensor,
    w_t: torch.Tensor,
    b_t: torch.Tensor,
    wq_t: torch.Tensor,
    wk_t: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    *,
    heads: int,
    head_dim: int,
    valid_local_len: int,
    q_scale: float,
    eps_norm1: float = 1e-6,
    eps_qk: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seq_local, dim = x_t.shape
    ln = F.layer_norm(x_t.float(), (dim,), None, None, eps_norm1).to(torch.bfloat16)
    x_norm = ln * (1.0 + sc_t.float()).to(torch.bfloat16) + sh_t
    # Match TorchTPU F.linear lowering: BF16 matmul output + BF16 bias add.
    qkv = F.linear(x_norm, w_t, None) + b_t
    q, k, v = qkv.split(dim, dim=-1)

    def _rms(z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        z32 = z.float()
        return (
            z32 * torch.rsqrt((z32 * z32).mean(-1, keepdim=True) + eps_qk) * w.float()
        ).to(torch.bfloat16)

    qn = _rms(q, wq_t).view(batch, seq_local, heads, head_dim).transpose(1, 2)
    kn = _rms(k, wk_t).view(batch, seq_local, heads, head_dim).transpose(1, 2)
    vr = v.view(batch, seq_local, heads, head_dim).transpose(1, 2)

    def _rope(z: torch.Tensor, sc: float) -> torch.Tensor:
        z32 = z.float()
        z0, z1 = z32[..., 0::2], z32[..., 1::2]
        ch32, sh32 = cos_h.float()[None, None], sin_h.float()[None, None]
        o0 = z0 * ch32 - z1 * sh32
        o1 = z0 * sh32 + z1 * ch32
        return (torch.stack((o0, o1), dim=-1).reshape_as(z32) * sc).to(torch.bfloat16)

    qr = _rope(qn, q_scale)
    kr = _rope(kn, 1.0)
    stats = torch.zeros(batch, heads, 2 * head_dim, dtype=torch.float32)
    if valid_local_len > 0:
        stats[..., :head_dim] = kr[:, :, :valid_local_len].float().sum(dim=2)
        stats[..., head_dim] = (
            (qr[:, :, :valid_local_len].float() ** 2).sum(dim=-1).max(dim=-1).values
        )
        stats[..., head_dim + 1] = (
            (kr[:, :, :valid_local_len].float() ** 2).sum(dim=-1).max(dim=-1).values
        )
        stats[..., head_dim + 2] = (
            vr[:, :, :valid_local_len].float().abs().amax(dim=(-1, -2))
        )
    return qr, kr, vr, stats


def _metrics(got: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    g = got.astype(np.float64).ravel()
    r = ref.astype(np.float64).ravel()
    mae = float(np.mean(np.abs(g - r)))
    max_abs = float(np.max(np.abs(g - r)))
    denom = float(np.linalg.norm(g) * np.linalg.norm(r))
    cos = float(np.dot(g, r) / denom) if denom > 0.0 else 1.0
    return mae, max_abs, cos


@pytest.mark.parametrize("version", ["v4", "v6"])
@pytest.mark.parametrize(
    ("seq_local", "valid_len", "block_rows"),
    [
        (512, 512, 256),
        (768, 600, 512),
    ],
)
def test_qkv_rope_d2d_cpu_interpret_parity(
    seq_local: int, valid_len: int, block_rows: int, version: str
) -> None:
    batch, heads, head_dim = 1, 4, 128
    dim = heads * head_dim
    torch.manual_seed(17 + seq_local)
    x_t = torch.randn(batch, seq_local, dim, dtype=torch.bfloat16) * 0.5
    sc_t = torch.randn(batch, 1, dim, dtype=torch.bfloat16) * 0.2
    sh_t = torch.randn(batch, 1, dim, dtype=torch.bfloat16) * 0.3
    w_t = torch.randn(3 * dim, dim, dtype=torch.bfloat16) * 0.05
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
        w_t,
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

    qg, kg, vg, stg = qkv_rope_d2d_jax(
        _to_bf16(x_t),
        _to_bf16(sc_t),
        _to_bf16(sh_t),
        _to_bf16(w_t),
        _to_bf16(b_t),
        _to_bf16(wq_t),
        _to_bf16(wk_t),
        _to_bf16(cos_t),
        _to_bf16(sin_t),
        jnp.array([valid_len], jnp.int32),
        uly_size=1,
        block_rows=block_rows,
        m_sub=256,
        k_chunk=256,
        n_sub=256,
        use_v4=version == "v4",
        use_v5=version == "v5",
        use_v6=version == "v6",
        interpret=True,
    )

    for name, got, ref, mae_lim, rel_lim, cos_min in [
        ("q", qg, qr, 5e-4, 5e-3, 0.99999),
        ("k", kg, kr, 5e-4, 5e-3, 0.99999),
        ("v", vg, vr, 5e-4, 5e-3, 0.99999),
        ("stats", stg, st_ref, 2e-3, 1e-4, 0.99999),
    ]:
        g_arr = np.asarray(got, np.float64).ravel()
        r_arr = ref.float().numpy().astype(np.float64).ravel()
        mae, _, cos = _metrics(g_arr, r_arr)
        rel_l2 = float(
            np.linalg.norm(g_arr - r_arr) / max(np.linalg.norm(r_arr), 1e-12)
        )
        assert mae <= mae_lim, f"{name} mae={mae}"
        assert rel_l2 <= rel_lim, f"{name} rel_l2={rel_l2}"
        assert cos >= cos_min, f"{name} cos={cos}"


def test_ring_ulysses_already_exchanged_boundary_parity(monkeypatch) -> None:
    """Skipping forward all_to_all when pre-exchanged matches baseline."""
    devs = jax.devices()
    if len(devs) < 8:
        pytest.skip(f"Need 8 JAX devices, found {len(devs)}")

    monkeypatch.setenv(RING_ULYSSES_NATIVE_SPLIT_ENV, "1")
    monkeypatch.setenv(RING_FIXED_M_ENV, "1")
    mesh = Mesh(np.array(devs[:8]).reshape(2, 2, 2), ("batch", "ring", "uly"))

    try:
        from tests.test_ring_ulysses_bhsd import _cpu_residual_fn
    except ImportError:
        pytest.skip("tests.test_ring_ulysses_bhsd not present in this branch")

    rng = np.random.default_rng(123)
    outer, ring, uly = 2, 2, 2
    s_local, heads, head_dim = 16, 8, 32
    s_total = ring * uly * s_local
    scale = 1.0 / math.sqrt(head_dim)

    q_full = rng.normal(0.0, 0.5, (outer, s_total, heads, head_dim)).astype(np.float32)
    k_full = rng.normal(0.0, 0.5, (outer, s_total, heads, head_dim)).astype(np.float32)
    v_full = rng.normal(0.0, 0.5, (outer, s_total, heads, head_dim)).astype(np.float32)
    q_sh = q_full.reshape(outer, ring, uly, s_local, heads, head_dim).transpose(
        0, 1, 2, 4, 3, 5
    )
    k_sh = k_full.reshape(outer, ring, uly, s_local, heads, head_dim).transpose(
        0, 1, 2, 4, 3, 5
    )
    v_sh = v_full.reshape(outer, ring, uly, s_local, heads, head_dim).transpose(
        0, 1, 2, 4, 3, 5
    )

    # Local masked stats pre-exchange (all tokens valid).
    stats_sh = np.zeros((outer, ring, uly, heads, 2 * head_dim), dtype=np.float32)
    stats_sh[..., :head_dim] = k_sh.sum(axis=-2)
    stats_sh[..., head_dim] = (q_sh**2).sum(axis=-1).max(axis=-1)
    stats_sh[..., head_dim + 1] = (k_sh**2).sum(axis=-1).max(axis=-1)
    stats_sh[..., head_dim + 2] = np.abs(v_sh).max(axis=(-1, -2))

    spec_qkv = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_st = PartitionSpec("batch", "ring", "uly", None, None)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(spec_qkv, spec_qkv, spec_qkv, spec_st),
        out_specs=spec_st,
        check_vma=False,
    )
    def _run_pair(q_s, k_s, v_s, st_s):
        q0, k0, v0, st0 = q_s[0, 0, 0], k_s[0, 0, 0], v_s[0, 0, 0], st_s[0, 0, 0]
        base = _ring_ulysses_attention_body(
            q0,
            k0,
            v0,
            heads=heads,
            head_dim=head_dim,
            scale=scale,
            qk_head_major=True,
            v_head_major=True,
            qk_prescaled=False,
            use_fixed_m=True,
            precomputed_stats=st0,
            native_uly_split=True,
            uly_split_residual_fn=_cpu_residual_fn,
            qkv_already_uly_exchanged=False,
        )
        # Emulate in-kernel Ulysses D2D all-to-all output.
        q_u = jax.lax.all_to_all(q0, "uly", split_axis=0, concat_axis=0, tiled=True)
        k_u = jax.lax.all_to_all(k0, "uly", split_axis=0, concat_axis=0, tiled=True)
        v_u = jax.lax.all_to_all(v0, "uly", split_axis=0, concat_axis=0, tiled=True)
        st_u = jax.lax.all_to_all(
            st0.reshape(uly, heads // uly, 2 * head_dim),
            "uly",
            split_axis=0,
            concat_axis=0,
            tiled=False,
        ).reshape(heads, 2 * head_dim)
        cand = _ring_ulysses_attention_body(
            q_u,
            k_u,
            v_u,
            heads=heads,
            head_dim=head_dim,
            scale=scale,
            qk_head_major=True,
            v_head_major=True,
            qk_prescaled=False,
            use_fixed_m=True,
            precomputed_stats=st_u,
            native_uly_split=True,
            uly_split_residual_fn=_cpu_residual_fn,
            qkv_already_uly_exchanged=True,
        )
        return (base - cand)[None, None, None]

    diff = np.asarray(
        jax.jit(_run_pair)(
            jnp.asarray(q_sh),
            jnp.asarray(k_sh),
            jnp.asarray(v_sh),
            jnp.asarray(stats_sh),
        ),
        dtype=np.float32,
    )
    np.testing.assert_allclose(diff, 0.0, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("version", ["v4", "v6"])
def test_qkv_rope_d2d_tpu_stablehlo_export(version: str) -> None:
    """Export production 18944x5120 shape for TPU."""
    devs = jax.devices()
    if len(devs) < 8:
        pytest.skip(f"Need 8 JAX devices, found {len(devs)}")
    mesh = Mesh(np.array(devs[:8]).reshape(2, 2, 2), ("batch", "ring", "uly"))
    use_v4 = version == "v4"
    use_v5 = version == "v5"
    use_v6 = version == "v6"

    fn_tpu = jax.shard_map(
        lambda x, sc, sh, w, b, wq, wk, c, s, vl: qkv_rope_d2d_jax(
            x,
            sc,
            sh,
            w,
            b,
            wq,
            wk,
            c,
            s,
            vl,
            uly_size=2,
            block_rows=512 if version == "v3" else 256,
            m_sub=256,
            k_chunk=1024,
            n_sub=512,
            use_v4=use_v4,
            use_v5=use_v5,
            use_v6=use_v6,
        ),
        mesh=mesh,
        in_specs=(PartitionSpec(),) * 10,
        out_specs=(PartitionSpec(),) * 4,
        check_vma=False,
    )
    try:
        exp = jax.export.export(jax.jit(fn_tpu), platforms=("tpu",))(
            jax.ShapeDtypeStruct((1, 18944, 5120), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 1, 5120), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 1, 5120), jnp.bfloat16),
            jax.ShapeDtypeStruct((15360, 5120), jnp.bfloat16),
            jax.ShapeDtypeStruct((15360,), jnp.bfloat16),
            jax.ShapeDtypeStruct((5120,), jnp.bfloat16),
            jax.ShapeDtypeStruct((5120,), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 18944, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 18944, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((1,), jnp.int32),
        )
    except ValueError as exc:
        if "Unsupported TPU device kind: cpu" in str(exc):
            pytest.skip(f"JAX version requires TPU backend or AbstractMesh: {exc}")
        raise
    mlir = str(exp.mlir_module())
    assert "stablehlo.custom_call @tpu_custom_call" in mlir or "tpu_custom_call" in mlir
    assert "stablehlo.partition_id" not in mlir
    assert "stablehlo.all_to_all" not in mlir
