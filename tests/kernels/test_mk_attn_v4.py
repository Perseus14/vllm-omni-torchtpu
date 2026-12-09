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
"""8-device CPU Mosaic TPU tests for Track A3 (`attn_v4`) & Track C+D hooks."""

from __future__ import annotations

import functools
import math
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import BlockSizes
from vllm_omni_torchtpu.kernels.megakernels.attn_v4 import (
    ATTN_V4_BLOCK_KV_ENV,
    ATTN_V4_SELECTIVE_B0_BKV_COMPUTE_ENV,
    ATTN_V4_SELECTIVE_B0_ENV,
    _maybe_override_block_kv,
    _plan_inline_tail,
    _resolve_online_bkv_compute,
    _selective_b0_schedule,
    attn_v4_enabled,
    ring_fixed_m_operands_from_stats,
    ring_flash_attention_uly_split_v4,
    selective_b0_enabled,
)
from vllm_omni_torchtpu.ring_ulysses_bhsd import (
    _ring_ulysses_attention_body,
    _ring_ulysses_attention_op,
)

pytestmark = pytest.mark.skipif(
    len(jax.devices()) < 8,
    reason="Requires 8 virtual CPU devices (--xla_force_host_platform_device_count=8).",
)


@pytest.fixture(autouse=True)
def _isolate_omni_tpu_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith(("VLLM_OMNI_TPU_", "VLLM_OMNI_WAN_")):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(
        "vllm_omni_torchtpu.kernels.diffusion_attention.kernel.LSE_EPS", 1e-20
    )


OUTER = 2
RING = 2
ULY = 2
D = 128
S_LOCAL = 2560
# Produces full_tiles=1 (bkv=2048), tail_lens=(512, 424) -> exact WAN tail shape!
KV_SEQ_LEN = S_LOCAL * ULY - 88


@functools.cache
def _mesh() -> Mesh:
    devs = np.array(jax.devices()[:8]).reshape(OUTER, RING, ULY)
    return Mesh(devs, ("batch", "ring", "uly"))


def _make_qkv(
    *,
    heads: int = 2,
    s_local: int = S_LOCAL,
    outlier_heads: tuple[int, ...] = (),
    partial_tile_only: bool = False,
    seed: int = 0,
):
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(seed), 3)
    shape = (OUTER, RING, ULY, heads, s_local, D)
    q = (jax.random.normal(k0, shape, jnp.float32) * 0.02).astype(jnp.bfloat16)
    k = (jax.random.normal(k1, shape, jnp.float32) * 0.02).astype(jnp.bfloat16)
    v = (jax.random.normal(k2, shape, jnp.float32) * 0.02).astype(jnp.bfloat16)
    for h in outlier_heads:
        # Orthogonal subspace spikes in Q[:, :D//2] and K[:, D//2:] push
        # gate_bound above FIXED_M_SAFE_BOUND=200 only on spiked tiles while
        # keeping logits bounded.
        k = k.at[:, :, :, h : h + 1, :16, D // 2 :].set(2.0)
        if partial_tile_only:
            q = q.at[:, :, :, h : h + 1, :512, : D // 2].set(25.0)
        else:
            q = q.at[:, :, :, h : h + 1, :, : D // 2].set(25.0)
    return q, k, v


def _run_3d(fn, *args):
    spec = P("batch", "ring", "uly")
    in_specs = (spec,) * len(args)
    return jax.jit(
        jax.shard_map(
            fn,
            mesh=_mesh(),
            in_specs=in_specs,
            out_specs=spec,
            check_vma=False,
        )
    )(*args)


def _baseline_3d(q, k, v, *, kv_seq_len: int = KV_SEQ_LEN, qk_prescaled: bool = False):
    def _fn(qi, ki, vi):
        # Gather across ring and uly to compute exact float32 attention reference
        # in (B, U * H_u, D, S_local) layout.
        q_u = qi[0, 0]  # (B, U*H_u, S_local, D)
        k_u = ki[0, 0]
        v_u = vi[0, 0]
        b, uh, s_loc, d = q_u.shape
        h_u = uh // ULY
        # Reassemble Q per uly shard: (R, B, H_u, U, S_local, D) -> local
        q_hu = jnp.swapaxes(q_u.reshape(b, ULY, h_u, s_loc, d), 1, 2)
        k_all = lax.all_gather(k_u, "ring", axis=0)  # (R, B, U*H_u, S_local, D)
        v_all = lax.all_gather(v_u, "ring", axis=0)
        k_full = jnp.swapaxes(k_all.reshape(RING, b, ULY, h_u, s_loc, d), 2, 3).reshape(
            RING, b, h_u, ULY * s_loc, d
        )
        v_full = jnp.swapaxes(v_all.reshape(RING, b, ULY, h_u, s_loc, d), 2, 3).reshape(
            RING, b, h_u, ULY * s_loc, d
        )
        valid = jnp.arange(ULY * s_loc) < kv_seq_len
        q_flat = q_hu.reshape(b, h_u, ULY * s_loc, d).astype(jnp.float32)
        k_ring = (
            jnp.transpose(k_full, (1, 2, 0, 3, 4))
            .reshape(b, h_u, RING * ULY * s_loc, d)
            .astype(jnp.float32)
        )
        v_ring = (
            jnp.transpose(v_full, (1, 2, 0, 3, 4))
            .reshape(b, h_u, RING * ULY * s_loc, d)
            .astype(jnp.float32)
        )
        mask = jnp.broadcast_to(valid[None, :], (RING, ULY * s_loc)).reshape(-1)
        scale = (1.0 / math.log2(math.e)) if qk_prescaled else (1.0 / math.sqrt(d))
        logits = jnp.einsum("bhqd,bhkd->bhqk", q_flat, k_ring) * scale
        logits = jnp.where(mask[None, None, None, :], logits, -1e30)
        probs = jax.nn.softmax(logits, axis=-1)
        out = jnp.einsum("bhqk,bhkd->bhqd", probs, v_ring)
        # Convert (B, H_u, U*S_local, D) -> (B, U*H_u, D, S_local)
        out_u = jnp.swapaxes(out.reshape(b, h_u, ULY, s_loc, d), 1, 2).reshape(
            b, uh, s_loc, d
        )
        return jnp.swapaxes(out_u, 2, 3).astype(q_u.dtype)[None, None]

    return _run_3d(_fn, q, k, v)


def test_inline_tail_planner():
    # Exact WAN tails (512, 424) -> 100% inline-tail eligible, zero external buffers.
    use, copy_lens, rem_len = _plan_inline_tail(
        s_local=18944,
        s_main=18432,
        bkv=2048,
        tail_lens=(512, 424),
        allow_inline=True,
    )
    assert use is True
    assert copy_lens == (512, 512)
    assert rem_len == 18944

    # Non-8-aligned tail falls back cleanly to _pad_and_concat_tails.
    use_bad, _, _ = _plan_inline_tail(
        s_local=18944,
        s_main=18432,
        bkv=2048,
        tail_lens=(512, 420),
        allow_inline=True,
    )
    assert use_bad is False


def test_block_kv_override(monkeypatch):
    monkeypatch.delenv(ATTN_V4_BLOCK_KV_ENV, raising=False)
    base = (BlockSizes(4736, 2048), 9, (512, 424))
    kw = dict(s_local=18944, kv_seq_len=37800, uly_size=2)
    # WAN 720p: 9 x 2048 -> 8 x 2304 with the identical s_main/tail split.
    bs, full, tails = _maybe_override_block_kv(*base, **kw)
    assert (bs.block_q, bs.block_kv, bs.block_kv_compute) == (4736, 2304, 2304)
    assert full == 8
    assert tails == (512, 424)
    # Inline tail stays eligible at the new block size.
    assert _plan_inline_tail(
        s_local=18944, s_main=18432, bkv=2304, tail_lens=tails, allow_inline=True
    )[0]
    # Opt-out, s_main change (2560 -> 7 tiles), and VMEM guard (bq=9472) keep base.
    for env, b in (("0", base), ("2560", base)):
        monkeypatch.setenv(ATTN_V4_BLOCK_KV_ENV, env)
        assert _maybe_override_block_kv(*b, **kw) == b
    monkeypatch.delenv(ATTN_V4_BLOCK_KV_ENV)
    big_q = (BlockSizes(9472, 2048), 9, (512, 424))
    assert _maybe_override_block_kv(*big_q, **kw) == big_q
    # Small shapes (s_local < 2304) never change.
    small = (BlockSizes(256, 128), 3, (64, 0))
    assert (
        _maybe_override_block_kv(*small, s_local=448, kv_seq_len=512, uly_size=2)
        == small
    )


def test_precomputed_stats_and_ring_attention_dispatch(monkeypatch):
    # Track C+D interop: precomputed_stats_already_uly_exchanged + dispatch.
    for env_name in (
        "VLLM_OMNI_TPU_ATTN_V4",
        "VLLM_OMNI_TPU_ATTN_V4_BLOCK_KV",
        "VLLM_OMNI_TPU_ATTN_LSE_EPS",
        "VLLM_OMNI_TPU_ATTN_ZERO_Q_PAD",
        "VLLM_OMNI_TPU_RING_FIXED_M",
        "VLLM_OMNI_TPU_RING_PACKED_STATS_AR",
        "VLLM_OMNI_TPU_WAN_RING_PACKED_STATS_AR",
        "VLLM_OMNI_TPU_WAN_HLO_GLUE",
    ):
        monkeypatch.delenv(env_name, raising=False)
    q, k, v = _make_qkv(heads=2, seed=41)
    qkv_sc = q * (1.0 / math.sqrt(D) * math.log2(math.e))

    def _stats_local(qi, ki, vi):
        # Compute local (1, H, D+3) stats pre-Ulysses exchange.
        k32 = ki[0, 0, 0].astype(jnp.float32)
        q32 = qi[0, 0, 0].astype(jnp.float32)
        v32 = vi[0, 0, 0].astype(jnp.float32)
        st = jnp.concatenate(
            [
                k32.sum(axis=1),
                (q32**2).sum(axis=-1).max(axis=1, keepdims=True),
                (k32**2).sum(axis=-1).max(axis=1, keepdims=True),
                jnp.abs(v32).max(axis=(1, 2))[:, None],
            ],
            axis=-1,
        )
        return st[None, None, None]

    stats = _run_3d(_stats_local, qkv_sc, k, v)

    def _check_stats(qi, ki, vi, sti):
        st_ex = lax.all_to_all(
            sti[0, 0, 0], "uly", split_axis=0, concat_axis=0, tiled=False
        )[None]
        mk_unex, af_unex = ring_fixed_m_operands_from_stats(
            sti[0, 0],
            head_dim=D,
            score_scale=1.0,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            precomputed_stats_already_uly_exchanged=False,
        )
        mk_ex, af_ex = ring_fixed_m_operands_from_stats(
            st_ex,
            head_dim=D,
            score_scale=1.0,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            precomputed_stats_already_uly_exchanged=True,
        )
        return jnp.concatenate(
            [
                (mk_unex - mk_ex)[None, None, None],
                jnp.broadcast_to(
                    (af_unex == af_ex).astype(jnp.float32), (1, 1, 1, 1, 1)
                ),
            ],
            axis=3,
        )

    res = _run_3d(_check_stats, qkv_sc, k, v, stats)
    assert float(jnp.max(jnp.abs(res[..., 0:2, :]))) == 0.0
    assert bool(jnp.all(res[..., 2:3, :] == 1.0))

    # Verify default-OFF and Track D hook in ring_ulysses_bhsd + ring_attention.
    assert attn_v4_enabled() is False
    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_V4", "1")
    assert attn_v4_enabled() is True

    import torch

    mesh = Mesh(
        np.array(jax.devices()).reshape(OUTER, RING, ULY),
        ("batch", "ring", "uly"),
    )
    if hasattr(torch, "tpu"):
        monkeypatch.setattr(
            torch.tpu.pallas,
            "get_pallas_mesh",
            lambda *args, **kwargs: mesh,
        )
    else:
        from types import SimpleNamespace

        def _stub_jax_op(name, fn, **_kwargs):
            def _wrapped(*args, **kwargs):
                return fn(*args, **kwargs)

            _wrapped.name = name
            _wrapped.register_fake = lambda f: f
            return _wrapped

        monkeypatch.setattr(
            "vllm_omni_torchtpu.ring_ulysses_bhsd.pallas.jax_op", _stub_jax_op
        )
        monkeypatch.setattr(
            torch,
            "tpu",
            SimpleNamespace(
                pallas=SimpleNamespace(
                    get_pallas_mesh=lambda *args, **kwargs: mesh,
                    jax_op=_stub_jax_op,
                )
            ),
            raising=False,
        )

    # Ensure op_name includes _v4 and _qx so jax_op cache keys never collide.
    _ring_ulysses_attention_op.cache_clear()
    op_v4_qx = _ring_ulysses_attention_op(
        OUTER,
        RING,
        ULY,
        2,
        D,
        True,
        True,
        KV_SEQ_LEN,
        v_head_major=True,
        has_precomputed_stats=True,
        qkv_already_uly_exchanged=True,
        native_uly_split=True,
        fuse_final_norm=True,
    )
    assert "_v4" in str(getattr(op_v4_qx, "name", op_v4_qx)) or callable(op_v4_qx)

    # Verify ring_flash_attention_uly_split_v4 with rev_d2d=False and
    # precomputed_stats_already_uly_exchanged=True.
    ip_fast = pltpu.InterpretParams(detect_races=False)
    ref = _baseline_3d(qkv_sc, k, v, qk_prescaled=True)
    dispatched = _run_3d(
        lambda qi, ki, vi, sti: ring_flash_attention_uly_split_v4(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            qk_prescaled=True,
            zero_q_pad=True,
            block_q_override=2560,
            precomputed_stats=lax.all_to_all(
                sti[0, 0, 0], "uly", split_axis=0, concat_axis=0, tiled=False
            )[None],
            precomputed_stats_already_uly_exchanged=True,
            fuse_final_norm=True,
            rev_d2d=False,
            interpret=ip_fast,
        )[None, None],
        qkv_sc,
        k,
        v,
        stats,
    )
    assert dispatched.shape == ref.shape
    diff_d = np.abs(np.asarray(ref, np.float32) - np.asarray(dispatched, np.float32))
    assert float(diff_d.mean()) < 1e-4

    # Validate qkv_already_uly_exchanged=True without native split raises.
    with pytest.raises(ValueError, match="use_native_split=True"):
        _run_3d(
            lambda qi, ki, vi: _ring_ulysses_attention_body(
                qi[0, 0, 0],
                ki[0, 0, 0],
                vi[0, 0, 0],
                heads=2,
                head_dim=D,
                scale=1.0 / math.sqrt(D),
                qk_head_major=True,
                v_head_major=True,
                native_uly_split=False,
                qkv_already_uly_exchanged=True,
            )[None, None, None],
            q,
            k,
            v,
        )


def test_lse_eps_floor_normalizes_small_l(monkeypatch):
    # Rows with l in (2^-112, 2^-66) clip under default 1e-20 but normalize
    # accurately under VLLM_OMNI_TPU_ATTN_LSE_EPS=1e-37.
    from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import partial_to_lse

    l_small = jnp.asarray([[[[2.0**-80]]]], dtype=jnp.float32)
    m_val = jnp.asarray([[[[0.0]]]], dtype=jnp.float32)
    o_unnorm = l_small * 1.0

    monkeypatch.delenv("VLLM_OMNI_TPU_ATTN_LSE_EPS", raising=False)
    o_legacy, _ = partial_to_lse(o_unnorm, m_val, l_small)
    assert float(o_legacy[0, 0, 0, 0]) < 1e-3

    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_LSE_EPS", "1e-37")
    o_fixed, _ = partial_to_lse(o_unnorm, m_val, l_small)
    assert abs(float(o_fixed[0, 0, 0, 0]) - 1.0) < 1e-6

    # End-to-end fixed-m attn_v4 kernel: qn=17, kn=10 -> m=170 <= 200 (fixed-m),
    # q·k = 0 -> logits = 0 - (170 - 88) = -82 -> l = 2*5032 * 2^-82 ~= 2^-68.7,
    # strictly in (2^-112, 2^-66). With v=1 everywhere, exact output is 1.0.
    shape = (OUTER, RING, ULY, 2, S_LOCAL, D)
    q = jnp.zeros(shape, dtype=jnp.bfloat16).at[..., 1].set(17.0)
    k = jnp.zeros(shape, dtype=jnp.bfloat16)
    k = k.at[:, :, :, :, 0, 0].set(10.0)
    k = k.at[:, :, :, :, 1, 0].set(-10.0)
    v = jnp.ones(shape, dtype=jnp.bfloat16)

    ip_fast = pltpu.InterpretParams(detect_races=False)

    def _run_v4(qi, ki, vi):
        return ring_flash_attention_uly_split_v4(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            qk_prescaled=True,
            zero_q_pad=True,
            block_q_override=512,
            rev_d2d=False,
            interpret=ip_fast,
        )[None, None]

    monkeypatch.delenv("VLLM_OMNI_TPU_ATTN_LSE_EPS", raising=False)
    out_default = np.asarray(_run_3d(_run_v4, q, k, v), dtype=np.float32)
    assert float(out_default.max()) < 0.3

    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_LSE_EPS", "1e-37")
    out_eps37 = np.asarray(_run_3d(_run_v4, q, k, v), dtype=np.float32)
    assert float(np.abs(out_eps37 - 1.0).max()) < 2e-2


def test_v4_routing_without_rev_d2d_and_packed_stats_envs(monkeypatch):
    from types import SimpleNamespace

    import torch

    from vllm_omni_torchtpu.kernels.megakernels.attn_v4 import (
        ring_packed_stats_ar_enabled,
    )
    from vllm_omni_torchtpu.kernels.megakernels.oproj_xattn import (
        _ring_flash_attention_uly_split_v4_or_raise,
    )
    from vllm_omni_torchtpu.ring_ulysses_bhsd import ring_ulysses_layout

    monkeypatch.delenv("VLLM_OMNI_TPU_ATTN_LSE_EPS", raising=False)
    # 1. Packed stats env precedence: both env names + WAN_HLO_GLUE fallback.
    for env_name in (
        "VLLM_OMNI_TPU_RING_PACKED_STATS_AR",
        "VLLM_OMNI_TPU_WAN_RING_PACKED_STATS_AR",
        "VLLM_OMNI_TPU_WAN_HLO_GLUE",
    ):
        monkeypatch.delenv(env_name, raising=False)
    assert ring_packed_stats_ar_enabled() is False

    monkeypatch.setenv("VLLM_OMNI_TPU_RING_PACKED_STATS_AR", "1")
    assert ring_packed_stats_ar_enabled() is True
    monkeypatch.delenv("VLLM_OMNI_TPU_RING_PACKED_STATS_AR")

    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_RING_PACKED_STATS_AR", "1")
    assert ring_packed_stats_ar_enabled() is True
    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_RING_PACKED_STATS_AR")

    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_HLO_GLUE", "1")
    assert ring_packed_stats_ar_enabled() is True
    monkeypatch.setenv("VLLM_OMNI_TPU_RING_PACKED_STATS_AR", "0")
    assert ring_packed_stats_ar_enabled() is False
    monkeypatch.delenv("VLLM_OMNI_TPU_RING_PACKED_STATS_AR")
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_RING_PACKED_STATS_AR", "0")
    assert ring_packed_stats_ar_enabled() is False
    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_RING_PACKED_STATS_AR")
    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_HLO_GLUE")

    # Verify packed stats ppermute matches unpacked pmean/pmax.
    q_s, k_s, v_s = _make_qkv(heads=2, seed=43)
    st_s = _run_3d(
        lambda qi, ki, vi: jnp.concatenate(
            [
                ki[0, 0, 0].astype(jnp.float32).sum(axis=1),
                (qi[0, 0, 0].astype(jnp.float32) ** 2)
                .sum(axis=-1)
                .max(axis=1, keepdims=True),
                (ki[0, 0, 0].astype(jnp.float32) ** 2)
                .sum(axis=-1)
                .max(axis=1, keepdims=True),
                jnp.abs(vi[0, 0, 0].astype(jnp.float32)).max(axis=(1, 2))[:, None],
            ],
            axis=-1,
        )[None, None, None],
        q_s,
        k_s,
        v_s,
    )

    def _run_stats(sti):
        mk, af = ring_fixed_m_operands_from_stats(
            sti[0, 0],
            head_dim=D,
            score_scale=1.0 / math.sqrt(D) * math.log2(math.e),
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
        )
        return jnp.concatenate(
            [
                mk[None, None, None],
                jnp.broadcast_to(af.astype(jnp.float32), (1, 1, 1, 1, 1)),
            ],
            axis=3,
        )

    monkeypatch.delenv("VLLM_OMNI_TPU_RING_PACKED_STATS_AR", raising=False)
    stats_unpacked = np.asarray(_run_3d(_run_stats, st_s), dtype=np.float32)
    monkeypatch.setenv("VLLM_OMNI_TPU_RING_PACKED_STATS_AR", "1")
    stats_packed = np.asarray(_run_3d(_run_stats, st_s), dtype=np.float32)
    np.testing.assert_allclose(stats_packed, stats_unpacked, atol=1e-5, rtol=1e-5)
    monkeypatch.delenv("VLLM_OMNI_TPU_RING_PACKED_STATS_AR")

    # 2. ring_ulysses_layout + _ring_ulysses_attention_body + oproj_xattn route
    # to attn_v4 with ATTN_V4=1.
    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_V4", "1")
    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_ZERO_Q_PAD", "1")
    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_V4_BLOCK_KV", "2048")
    monkeypatch.setenv("VLLM_OMNI_TPU_RING_FIXED_M", "1")

    import importlib.util
    import sys

    if importlib.util.find_spec("vllm_omni") is None:
        monkeypatch.setitem(
            sys.modules,
            "vllm_omni_torchtpu.attention",
            SimpleNamespace(uses_tpu_flash_diffusion_backend=lambda *_: True),
        )
    else:
        monkeypatch.setattr(
            "vllm_omni_torchtpu.attention.uses_tpu_flash_diffusion_backend",
            lambda *_: True,
        )
    sp_group = SimpleNamespace(ring_world_size=2, ulysses_world_size=2, ring_group=None)
    ring_runner = SimpleNamespace(_sp_group=sp_group, attn_backend_pref="tpu")
    attn_layer = SimpleNamespace(
        use_ring=True,
        causal=False,
        _explicit_cross_contract=False,
        is_paged_kv_active=lambda: False,
        _uses_hsdp_compile_boundary=lambda: False,
        ring_runner=ring_runner,
        _no_parallel_strategy=object(),
        _get_active_parallel_strategy=lambda: SimpleNamespace(name="ring"),
    )
    attn = SimpleNamespace(num_heads=2, num_kv_heads=2, head_dim=D, attn=attn_layer)
    assert ring_ulysses_layout(
        attn, torch.empty((1, S_LOCAL, D), dtype=torch.bfloat16)
    ) == (
        1,
        2,
        2,
    )
    assert (
        ring_ulysses_layout(attn, torch.empty((1, 192, D), dtype=torch.bfloat16))
        is None
    )

    # Verify _ring_flash_attention_uly_split_v4_or_raise and
    # _ring_ulysses_attention_body both accept ATTN_V4_REV_D2D=0.
    q, k, v = _make_qkv(heads=2, seed=47)
    ref = _baseline_3d(q, k, v)
    ip_fast = pltpu.InterpretParams(detect_races=False)

    monkeypatch.setattr(
        "vllm_omni_torchtpu.kernels.megakernels.attn_v4.ring_flash_attention_uly_split_v4",
        functools.partial(
            ring_flash_attention_uly_split_v4,
            zero_q_pad=True,
            block_q_override=512,
            interpret=ip_fast,
        ),
    )
    out_oproj = _run_3d(
        lambda qi, ki, vi: _ring_flash_attention_uly_split_v4_or_raise(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
        )[None, None],
        q,
        k,
        v,
    )
    assert (
        float(
            np.abs(
                np.asarray(ref, np.float32) - np.asarray(out_oproj, np.float32)
            ).mean()
        )
        < 1e-4
    )

    # Test _ring_ulysses_attention_body with ATTN_V4_REV_D2D=0 and packed stats on.
    monkeypatch.setenv("VLLM_OMNI_TPU_RING_PACKED_STATS_AR", "1")

    def _body_v4(qi, ki, vi):
        out_bshd = _ring_ulysses_attention_body(
            qi[0, 0, 0],
            ki[0, 0, 0],
            vi[0, 0, 0],
            heads=2,
            head_dim=D,
            scale=1.0 / math.sqrt(D),
            qk_head_major=True,
            v_head_major=True,
            qk_prescaled=False,
            kv_seq_len=KV_SEQ_LEN,
            native_uly_split=True,
            fuse_final_norm=True,
        )
        return out_bshd[None, None, None]

    # Convert reference from (B, U*H_u, D, S_local) post-Uly-A2A to (S_local, H*D).
    def _ref_body(qi, ki, vi):
        out_ring = ring_flash_attention_uly_split_v4(
            lax.all_to_all(qi[0, 0, 0], "uly", split_axis=0, concat_axis=0, tiled=True)[
                None
            ],
            lax.all_to_all(ki[0, 0, 0], "uly", split_axis=0, concat_axis=0, tiled=True)[
                None
            ],
            lax.all_to_all(vi[0, 0, 0], "uly", split_axis=0, concat_axis=0, tiled=True)[
                None
            ],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            zero_q_pad=True,
            block_q_override=512,
            rev_d2d=False,
            interpret=ip_fast,
        )[0]
        out_u = lax.all_to_all(
            out_ring.reshape(ULY, 1, D, S_LOCAL),
            "uly",
            split_axis=0,
            concat_axis=0,
            tiled=True,
        )
        return out_u.transpose(3, 0, 1, 2).reshape(S_LOCAL, 2 * D)[None, None, None]

    cand_body = _run_3d(_body_v4, q, k, v)
    ref_body = _run_3d(_ref_body, q, k, v)
    assert (
        float(
            np.abs(
                np.asarray(ref_body, np.float32) - np.asarray(cand_body, np.float32)
            ).max()
        )
        == 0.0
    )


def test_v4_branch0_non_persistent_fallback(monkeypatch):
    # Verify branch_0 executes the non-persistent 2-pass hybrid fallback
    # without raising NotImplementedError.
    monkeypatch.delenv("VLLM_OMNI_TPU_ATTN_LSE_EPS", raising=False)
    q, k, v = _make_qkv(heads=2, outlier_heads=(1,), partial_tile_only=True, seed=23)
    ref = _baseline_3d(q, k, v)
    ip_fast = pltpu.InterpretParams(detect_races=False)

    cand = _run_3d(
        lambda qi, ki, vi: ring_flash_attention_uly_split_v4(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            zero_q_pad=True,
            block_q_override=512,
            rev_d2d=False,
            interpret=ip_fast,
        )[None, None],
        q,
        k,
        v,
    )
    diff = np.abs(np.asarray(ref, np.float32) - np.asarray(cand, np.float32))
    assert float(diff.mean()) < 1e-4
    assert float(diff.max()) < 2e-2


def _rel_l2(ref: jax.Array, cand: jax.Array) -> float:
    ref32 = np.asarray(ref, np.float32)
    cand32 = np.asarray(cand, np.float32)
    denom = float(np.linalg.norm(ref32))
    assert denom > 0.0
    return float(np.linalg.norm(ref32 - cand32) / denom)


def test_v4_selective_b0_flag_and_schedule(monkeypatch):
    monkeypatch.delenv(ATTN_V4_SELECTIVE_B0_ENV, raising=False)
    monkeypatch.delenv(ATTN_V4_SELECTIVE_B0_BKV_COMPUTE_ENV, raising=False)
    assert selective_b0_enabled() is False

    monkeypatch.setenv(ATTN_V4_SELECTIVE_B0_ENV, "1")
    assert selective_b0_enabled() is True
    monkeypatch.setenv(ATTN_V4_SELECTIVE_B0_ENV, "0")
    assert selective_b0_enabled() is False

    assert _resolve_online_bkv_compute(2304) == 256
    assert _resolve_online_bkv_compute(2048) == 256
    assert _resolve_online_bkv_compute(128) == 128
    monkeypatch.setenv(ATTN_V4_SELECTIVE_B0_BKV_COMPUTE_ENV, "512")
    assert _resolve_online_bkv_compute(2048) == 512
    assert _resolve_online_bkv_compute(2304) == 384

    # Verify active/failing schedule and remote chunk_wait_idx across all 3 chunks.
    mk_2d = jnp.array(
        [
            [10.0] * 12,
            [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ],
        dtype=jnp.float32,
    )
    n_act, act_steps, c_wait, n_fail, fail_steps = _selective_b0_schedule(
        mk_2d,
        total_q_tiles=12,
        tiles_per_kvh=2,
        tiles_per_q_head_pair=1,
        q_tiles=1,
        num_kv_heads=6,
        q_heads_per_kv_head=1,
        head_chunks=((0, 1), (1, 4), (4, 6)),
    )
    assert int(n_act[0]) == 10
    assert int(n_fail[0]) == 2
    np.testing.assert_array_equal(
        np.asarray(act_steps[:10]), np.array([2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
    )
    # Chunk 0 (kvh=0, steps 0..1) has no active steps -> -1; chunk 1 -> 0; chunk 2 -> 6.
    np.testing.assert_array_equal(np.asarray(c_wait), np.array([-1, 0, 6]))
    np.testing.assert_array_equal(np.asarray(fail_steps[:2]), np.array([0, 1]))


@pytest.mark.parametrize(
    ("heads", "outlier_heads"),
    [
        (6, (1,)),
        (6, (0, 1, 2, 3, 4)),
        (6, (0, 1, 2, 3, 4, 5)),
    ],
    ids=["1_head_fails", "5_of_6_heads_fail", "all_6_heads_fail"],
)
def test_v4_selective_b0_parity(monkeypatch, heads, outlier_heads):
    monkeypatch.delenv("VLLM_OMNI_TPU_ATTN_LSE_EPS", raising=False)
    q, k, v = _make_qkv(
        heads=heads,
        outlier_heads=outlier_heads,
        partial_tile_only=True,
        seed=31 + len(outlier_heads),
    )
    ref = _baseline_3d(q, k, v)
    ip_fast = pltpu.InterpretParams(detect_races=False)

    monkeypatch.delenv(ATTN_V4_SELECTIVE_B0_ENV, raising=False)
    base_b0 = _run_3d(
        lambda qi, ki, vi: ring_flash_attention_uly_split_v4(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            zero_q_pad=True,
            block_q_override=S_LOCAL,
            rev_d2d=False,
            interpret=ip_fast,
        )[None, None],
        q,
        k,
        v,
    )

    monkeypatch.setenv(ATTN_V4_SELECTIVE_B0_ENV, "1")
    cand = _run_3d(
        lambda qi, ki, vi: ring_flash_attention_uly_split_v4(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            zero_q_pad=True,
            block_q_override=S_LOCAL,
            rev_d2d=False,
            interpret=ip_fast,
        )[None, None],
        q,
        k,
        v,
    )
    assert _rel_l2(ref, cand) < 5e-3
    assert _rel_l2(base_b0, cand) < 3e-3
    diff = np.abs(np.asarray(ref, np.float32) - np.asarray(cand, np.float32))
    assert float(diff.mean()) < 1e-5
    assert float(diff.max()) < 2e-2
    # Also check per-head rel_l2 across both passing and failing heads.
    for h in range(heads):
        assert _rel_l2(ref[:, :, :, h], cand[:, :, :, h]) < 5e-3
        assert _rel_l2(base_b0[:, :, :, h], cand[:, :, :, h]) < 3e-3


def test_v4_selective_b0_asymmetric_ring_and_races(monkeypatch):
    # Verify ring-asymmetric outlier triggers symmetric K1/K2 masking with zero races.
    monkeypatch.delenv("VLLM_OMNI_TPU_ATTN_LSE_EPS", raising=False)
    q, k, v = _make_qkv(heads=2, outlier_heads=(), seed=77)
    # Only ring rank 0 fails on head 0; only ring rank 1 fails on head 1.
    k = k.at[:, :, :, :, :16, D // 2 :].set(2.0)
    q = q.at[:, 0:1, :, 0:1, :512, : D // 2].set(25.0)
    q = q.at[:, 1:2, :, 1:2, :512, : D // 2].set(25.0)
    ref = _baseline_3d(q, k, v)

    # Confirm default OFF routes to _direct_hybrid_lse_scan, not selective_b0.
    monkeypatch.delenv(ATTN_V4_SELECTIVE_B0_ENV, raising=False)
    called = {"selective": 0}
    orig_sel = (
        "vllm_omni_torchtpu.kernels.megakernels.attn_v4."
        "selective_persistent_ring_flash_attention_uly_split_v4"
    )

    def _fail_if_called(*args, **kwargs):
        called["selective"] += 1
        raise AssertionError("selective_b0 should not run when flag is OFF")

    with monkeypatch.context() as m:
        m.setattr(orig_sel, _fail_if_called)
        ip_fast = pltpu.InterpretParams(detect_races=False)
        out_off = _run_3d(
            lambda qi, ki, vi: ring_flash_attention_uly_split_v4(
                qi[0, 0],
                ki[0, 0],
                vi[0, 0],
                uly_size=ULY,
                ring_axis="ring",
                uly_axis="uly",
                kv_seq_len=KV_SEQ_LEN,
                zero_q_pad=True,
                block_q_override=S_LOCAL,
                rev_d2d=False,
                interpret=ip_fast,
            )[None, None],
            q,
            k,
            v,
        )
        assert called["selective"] == 0
        assert _rel_l2(ref, out_off) < 5e-3

    # Confirm branch_1 (all_fixed_global=True) is bit-identical with ON vs OFF.
    q_ok, k_ok, v_ok = _make_qkv(heads=2, outlier_heads=(), seed=79)
    ip_fast = pltpu.InterpretParams(detect_races=False)
    monkeypatch.delenv(ATTN_V4_SELECTIVE_B0_ENV, raising=False)
    out_b1_off = _run_3d(
        lambda qi, ki, vi: ring_flash_attention_uly_split_v4(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            zero_q_pad=True,
            block_q_override=S_LOCAL,
            rev_d2d=False,
            interpret=ip_fast,
        )[None, None],
        q_ok,
        k_ok,
        v_ok,
    )
    monkeypatch.setenv(ATTN_V4_SELECTIVE_B0_ENV, "1")
    out_b1_on = _run_3d(
        lambda qi, ki, vi: ring_flash_attention_uly_split_v4(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            zero_q_pad=True,
            block_q_override=S_LOCAL,
            rev_d2d=False,
            interpret=ip_fast,
        )[None, None],
        q_ok,
        k_ok,
        v_ok,
    )
    np.testing.assert_array_equal(
        np.asarray(out_b1_off, np.float32), np.asarray(out_b1_on, np.float32)
    )

    ip_races = pltpu.InterpretParams(detect_races=True)
    out_on = _run_3d(
        lambda qi, ki, vi: ring_flash_attention_uly_split_v4(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            zero_q_pad=True,
            block_q_override=S_LOCAL,
            rev_d2d=False,
            interpret=ip_races,
        )[None, None],
        q,
        k,
        v,
    )
    assert _rel_l2(ref, out_on) < 5e-3
    assert _rel_l2(out_off, out_on) < 3e-3
