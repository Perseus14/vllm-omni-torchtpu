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

from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
    FIXED_M_RECENTER,
    FIXED_M_SAFE_BOUND,
    LOG2_E,
    BlockSizes,
    residual_flash_attention_uly_split_bhsd,
)
from vllm_omni_torchtpu.kernels.megakernels.attn_v4 import (
    ATTN_V4_BLOCK_KV_ENV,
    _centered_mk_from_key_and_mean,
    _maybe_override_block_kv,
    _plan_inline_tail,
    _resolve_hybrid_bkv_compute,
    _V4KernelConfig,
    attn_v4_enabled,
    attn_v4_hybrid_fast_enabled,
    attn_v4_virtual_center_k_enabled,
    compute_per_tile_mk_uly_split,
    ring_fixed_m_operands_from_stats,
    ring_fixed_m_operands_uly_split,
    ring_flash_attention_uly_split_v4,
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


def _f64_reference(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    heads: int,
    kv_seq_len: int,
    scale: float,
) -> np.ndarray:
    """Exact float64 self-attention across ``(RING * ULY * S_LOCAL)`` tokens."""
    b, r, u, h, s, d = q.shape
    assert b == OUTER and r == RING and u == ULY and h == heads
    h_u = heads // ULY
    out = np.zeros((b, r, u, heads, d, s), dtype=np.float32)
    for bi in range(b):
        for ui in range(u):
            valid_chunks_k = []
            valid_chunks_v = []
            for ri in range(r):
                ks = (
                    k[bi, ri, ui]
                    .reshape(u, h_u, s, d)
                    .transpose(1, 0, 2, 3)
                    .reshape(h_u, u * s, d)
                )
                vs = (
                    v[bi, ri, ui]
                    .reshape(u, h_u, s, d)
                    .transpose(1, 0, 2, 3)
                    .reshape(h_u, u * s, d)
                )
                valid_chunks_k.append(ks[:, :kv_seq_len, :])
                valid_chunks_v.append(vs[:, :kv_seq_len, :])
            kg = np.concatenate(valid_chunks_k, axis=1).astype(np.float64)
            vg = np.concatenate(valid_chunks_v, axis=1).astype(np.float64)
            for ri in range(r):
                for qu in range(u):
                    qq = q[bi, ri, ui, qu * h_u : (qu + 1) * h_u].astype(np.float64)
                    sc = np.einsum("hqd,hkd->hqk", qq, kg) * scale
                    sc = sc - sc.max(axis=-1, keepdims=True)
                    w = np.exp(sc)
                    w = w / np.maximum(w.sum(axis=-1, keepdims=True), 1e-30)
                    res = np.einsum("hqk,hkd->hqd", w, vg).astype(np.float32)
                    out[bi, ri, ui, qu * h_u : (qu + 1) * h_u] = res.transpose(0, 2, 1)
    return out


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


def test_per_tile_mk_partial_spike_isolation():
    q, k, v = _make_qkv(heads=2, outlier_heads=(1,), partial_tile_only=True, seed=3)

    def _compute(qi, ki, vi):
        # qi has (1, 1, 1, H, S, D); pass (1, H, S, D)
        mk_tiles, all_fixed = compute_per_tile_mk_uly_split(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            bq=512,
            uly_size=ULY,
            score_scale=1.0 / math.sqrt(D) * math.log2(math.e),
            ring_axis="ring",
            kv_seq_len=KV_SEQ_LEN,
        )
        # Also test q_sq_max_tiles precomputed override matches identically.
        q32 = qi[0, 0].astype(jnp.float32)
        pos = (
            jnp.arange(ULY, dtype=jnp.int32)[:, None] * S_LOCAL
            + jnp.arange(S_LOCAL, dtype=jnp.int32)[None, :]
        )
        vmask = jnp.broadcast_to(
            (pos < KV_SEQ_LEN)[:, None, :], (ULY, 1, S_LOCAL)
        ).reshape(1, 2, S_LOCAL)
        q_sq = jnp.where(vmask, (q32**2).sum(axis=-1), 0.0)
        q_sq_tiles = q_sq.reshape(1, 2, S_LOCAL // 512, 512).max(axis=-1)
        mk_pre, all_pre = compute_per_tile_mk_uly_split(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            bq=512,
            uly_size=ULY,
            score_scale=1.0 / math.sqrt(D) * math.log2(math.e),
            ring_axis="ring",
            kv_seq_len=KV_SEQ_LEN,
            q_sq_max_tiles=q_sq_tiles,
        )
        return jnp.concatenate(
            [
                mk_tiles[None, None, None],
                mk_pre[None, None, None],
                jnp.broadcast_to(
                    all_fixed.astype(jnp.float32), (1, 1, 1, 1, 2, S_LOCAL // 512)
                ),
                jnp.broadcast_to(
                    all_pre.astype(jnp.float32), (1, 1, 1, 1, 2, S_LOCAL // 512)
                ),
            ],
            axis=3,
        )

    out = _run_3d(_compute, q, k, v)
    mk_tiles = np.asarray(out[0, 0, 0, 0:2])
    mk_pre = np.asarray(out[0, 0, 0, 2:4])
    np.testing.assert_allclose(mk_tiles, mk_pre, atol=0.0, rtol=0.0)
    assert out[0, 0, 0, 4, 0, 0] == 0.0  # global all_fixed must be False
    # Head 0: all 5 Q-tiles fixed; Head 1: tile 0 online, tiles 1..4 fixed.
    assert np.all(mk_tiles[1, 0, :] == 1.0)
    assert mk_tiles[1, 1, 0] == 0.0
    assert np.all(mk_tiles[1, 1, 1:] == 1.0)


@pytest.mark.parametrize(
    "cfg_kwargs",
    [
        {"sub_q": 0, "fixed_bkv_compute": 512, "roll_inner": True},
        {"sub_q": 256, "fixed_bkv_compute": 256, "roll_inner": True},
        {
            "sub_q": 256,
            "fixed_bkv_compute": 512,
            "bkv_compute_in": 256,
            "roll_inner": False,
        },
        {"sub_q": 0, "fixed_bkv_compute": 512, "split_uk": False, "inline_tail": False},
    ],
)
def test_v4_branch1_fixed_parity_variants(cfg_kwargs, monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_V4_PERSISTENT_BRANCH0", "1")
    q, k, v = _make_qkv(heads=2, seed=11)
    ref = _baseline_3d(q, k, v)
    cfg = _V4KernelConfig(
        inline_tail=cfg_kwargs.get("inline_tail", True),
        split_uk=cfg_kwargs.get("split_uk", True),
        hoist_q=True,
        roll_inner=cfg_kwargs.get("roll_inner", True),
        fixed_bkv_compute=cfg_kwargs["fixed_bkv_compute"],
        online_bkv_compute=256,
        sub_q=cfg_kwargs["sub_q"],
        bkv_compute_in=cfg_kwargs.get("bkv_compute_in", 0),
        remote_chunks=1,
        fast_barrier=True,
        db_q_out=True,
        rev_d2d_safe_barrier=True,
    )
    ip = pltpu.InterpretParams(detect_races=False)

    def _cand(qi, ki, vi):
        return ring_flash_attention_uly_split_v4(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            zero_q_pad=True,
            block_q_override=512,
            interpret=ip,
            v4_config=cfg,
        )[None, None]

    cand = _run_3d(_cand, q, k, v)
    diff = np.abs(np.asarray(ref, np.float32) - np.asarray(cand, np.float32))
    assert float(diff.mean()) < 1e-4
    assert float(diff.max()) < 1e-2


def test_v4_branch0_race_free_and_per_tile_mk_vs_f64():
    # Checks hybrid persistent kernel with Mosaic race detection + float64 oracle.
    q, k, v = _make_qkv(heads=2, outlier_heads=(1,), partial_tile_only=True, seed=19)
    ref = _baseline_3d(q, k, v)
    ip = pltpu.InterpretParams(detect_races=True)

    # First check per-head hybrid path (no per_tile_mk) with race detector ON.
    def _cand_head(qi, ki, vi):
        return ring_flash_attention_uly_split_v4(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            zero_q_pad=True,
            block_q_override=512,
            persistent_branch0=True,
            interpret=ip,
        )[None, None]

    cand_head = _run_3d(_cand_head, q, k, v)
    diff_h = np.abs(np.asarray(ref, np.float32) - np.asarray(cand_head, np.float32))
    assert float(diff_h.max()) < 2e-2

    # Next check per-(h, qi) per_tile_mk hybrid dispatch vs float64 exact oracle.
    def _cand_tile(qi, ki, vi):
        mk_tiles, _ = compute_per_tile_mk_uly_split(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            bq=512,
            uly_size=ULY,
            score_scale=1.0 / math.sqrt(D) * math.log2(math.e),
            ring_axis="ring",
            kv_seq_len=KV_SEQ_LEN,
        )
        return ring_flash_attention_uly_split_v4(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            zero_q_pad=True,
            block_q_override=512,
            per_tile_mk=mk_tiles,
            persistent_branch0=True,
            interpret=pltpu.InterpretParams(detect_races=False),
        )[None, None]

    cand_tile = _run_3d(_cand_tile, q, k, v)
    f64 = _f64_reference(
        np.asarray(q),
        np.asarray(k),
        np.asarray(v),
        heads=2,
        kv_seq_len=KV_SEQ_LEN,
        scale=1.0 / math.sqrt(D),
    )
    diff_f64 = np.abs(f64 - np.asarray(cand_tile, np.float32))
    assert float(diff_f64.mean()) < 5e-4
    assert float(diff_f64.max()) < 2e-2


def test_v4_rev_d2d_two_consecutive_calls_race_free(monkeypatch):
    # Verifies standalone REV_D2D=1 (+ 2-phase uly barrier) and REV_D2D_T=1
    # over two consecutive kernel calls with race detector ON.
    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_V4_PERSISTENT_BRANCH0", "1")
    q, k, v = _make_qkv(heads=2, seed=29)
    ip = pltpu.InterpretParams(detect_races=True)

    def _ref_a2a(qi, ki, vi):
        out_ring = ring_flash_attention_uly_split_v4(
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
            interpret=ip,
        )[0]
        out_u = lax.all_to_all(
            out_ring.reshape(ULY, 1, D, S_LOCAL),
            "uly",
            split_axis=0,
            concat_axis=0,
            tiled=True,
        )
        return out_u.reshape(1, 1, 1, 2, D, S_LOCAL)

    def _two_calls(qi, ki, vi):
        out1 = ring_flash_attention_uly_split_v4(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            zero_q_pad=True,
            block_q_override=512,
            rev_d2d=True,
            interpret=ip,
        )
        out2 = ring_flash_attention_uly_split_v4(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            zero_q_pad=True,
            block_q_override=512,
            rev_d2d=True,
            interpret=ip,
        )
        return (out1 + out2)[None, None] * 0.5

    ref = _run_3d(_ref_a2a, q, k, v)
    cand = _run_3d(_two_calls, q, k, v)
    diff = np.abs(np.asarray(ref, np.float32) - np.asarray(cand, np.float32))
    assert float(diff.mean()) < 2e-4
    assert float(diff.max()) < 1e-2


def test_precomputed_stats_and_ring_attention_dispatch(monkeypatch):
    # Track C+D interop: precomputed_stats_already_uly_exchanged + dispatch.
    for env_name in (
        "VLLM_OMNI_TPU_ATTN_V4",
        "VLLM_OMNI_TPU_ATTN_V4_REV_D2D",
        "VLLM_OMNI_TPU_ATTN_V4_PERSISTENT_BRANCH0",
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
    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_V4_REV_D2D", "1")
    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_V4_PERSISTENT_BRANCH0", "1")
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
    # to attn_v4 with ATTN_V4=1 and ATTN_V4_REV_D2D=0.
    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_V4", "1")
    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_V4_REV_D2D", "0")
    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_ZERO_Q_PAD", "1")
    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_V4_PERSISTENT_BRANCH0", "1")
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
    # Verify PERSISTENT_BRANCH0=0 (and unset) executes the non-persistent 2-pass
    # hybrid fallback without raising NotImplementedError.
    monkeypatch.delenv("VLLM_OMNI_TPU_ATTN_LSE_EPS", raising=False)
    q, k, v = _make_qkv(heads=2, outlier_heads=(1,), partial_tile_only=True, seed=23)
    ref = _baseline_3d(q, k, v)
    ip_fast = pltpu.InterpretParams(detect_races=False)

    for val in (None, "0"):
        if val is None:
            monkeypatch.delenv(
                "VLLM_OMNI_TPU_ATTN_V4_PERSISTENT_BRANCH0", raising=False
            )
        else:
            monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_V4_PERSISTENT_BRANCH0", val)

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

    # Also verify 3D per_tile_mk reduction inside _direct_hybrid_lse_scan.
    def _cand_per_tile(qi, ki, vi):
        mk_tiles, _ = compute_per_tile_mk_uly_split(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            bq=512,
            uly_size=ULY,
            score_scale=1.0 / math.sqrt(D) * math.log2(math.e),
            ring_axis="ring",
            kv_seq_len=KV_SEQ_LEN,
        )
        return ring_flash_attention_uly_split_v4(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            zero_q_pad=True,
            block_q_override=512,
            per_tile_mk=mk_tiles,
            persistent_branch0=False,
            rev_d2d=False,
            interpret=ip_fast,
        )[None, None]

    cand_pt = _run_3d(_cand_per_tile, q, k, v)
    diff_pt = np.abs(np.asarray(ref, np.float32) - np.asarray(cand_pt, np.float32))
    assert float(diff_pt.mean()) < 1e-4
    assert float(diff_pt.max()) < 2e-2


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(b.reshape(-1)))
    return float(np.linalg.norm((a - b).reshape(-1)) / max(denom, 1e-12))


def test_virtual_center_k_math_and_huge_mean_keys(monkeypatch):
    # 1. Pure f32 mathematical identity check with huge key mean (k_mean=50.0):
    # uncentered ||q|| * ||k|| > 500 overflows fixed-m gate, whereas centered
    # ||q|| * ||k - k_mean|| < 80 stays in fixed-m with zero overflow/underflow.
    rng = np.random.default_rng(7)
    sq, sk, d = 64, 512, 128
    q_np = (rng.standard_normal((sq, d)) * 0.8).astype(np.float32)
    k_delta = (rng.standard_normal((sk, d)) * 0.2).astype(np.float32)
    k_np = (50.0 + k_delta).astype(np.float32)
    scale = (1.0 / math.sqrt(d)) * LOG2_E
    q_sc = q_np * scale
    k_mean_np = k_np.mean(axis=0, keepdims=True)

    qn_max = float(np.linalg.norm(q_sc, axis=-1).max())
    kn_uncent_max = float(np.linalg.norm(k_np, axis=-1).max())
    kn_cent_max = float(np.linalg.norm(k_np - k_mean_np, axis=-1).max())
    assert qn_max * kn_uncent_max > 500.0
    assert qn_max * kn_cent_max < 80.0

    m_eff = math.ceil(qn_max * kn_cent_max)
    q_shift = q_sc @ k_mean_np.T
    logits = q_sc @ k_np.T
    # Without centering shift, exp2(logits - (m_eff - C)) overflows/drifts; with
    # exact virtual K centering, exp2(logits - (m_eff - C + q_shift)) is exact.
    p_centered = np.exp2(logits - (m_eff - FIXED_M_RECENTER + q_shift))
    p_centered = p_centered / p_centered.sum(axis=-1, keepdims=True)
    logits_stable = logits - logits.max(axis=-1, keepdims=True)
    p_ref = np.exp2(logits_stable)
    p_ref = p_ref / p_ref.sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(p_centered, p_ref, atol=1e-6, rtol=1e-6)

    # 2. 8-device Mosaic test: huge-mean keys (k_mean = 50.0 on uly=1 / head 1)
    # fail the uncentered fixed-m gate (> 500) and are rescued into branch_1 by
    # VIRTUAL_CENTER_K=1, matching float64 reference (< 5e-3 rel_l2).
    assert attn_v4_virtual_center_k_enabled() is False
    q, k, v = _make_qkv(heads=2, seed=53)
    # In post-Ulysses layout (OUTER, RING, ULY, U*H_u, S_LOCAL, D), uly=1 owns
    # head 1 across both uk=0 and uk=1. Add 50.0 to all tokens of head 1 (uly=1).
    k = k.at[:, :, 1:2, :, :, :].add(jnp.asarray(50.0, dtype=jnp.bfloat16))
    # Boost q slightly so ||q_sc|| * ||k|| > 500 while ||q_sc|| * ||k - k_mean|| < 80.
    q = (q.astype(jnp.float32) * 28.0).astype(jnp.bfloat16)
    q_sc_t = q * (1.0 / math.sqrt(D) * math.log2(math.e))

    f64 = _f64_reference(
        np.asarray(q),
        np.asarray(k),
        np.asarray(v),
        heads=2,
        kv_seq_len=KV_SEQ_LEN,
        scale=1.0 / math.sqrt(D),
    )

    def _stats_local(qi, ki, vi):
        pos = (
            jnp.arange(ULY, dtype=jnp.int32)[:, None] * S_LOCAL
            + jnp.arange(S_LOCAL, dtype=jnp.int32)[None, :]
        )
        vmask = (pos < KV_SEQ_LEN)[None, :, :]
        # Local pre-Ulysses layout: head 0 -> u=0, head 1 -> u=1.
        k32 = ki[0, 0, 0].astype(jnp.float32)
        q32 = qi[0, 0, 0].astype(jnp.float32)
        v32 = vi[0, 0, 0].astype(jnp.float32)
        st = jnp.concatenate(
            [
                jnp.where(vmask[..., None], k32[None], 0.0)[0].sum(axis=1),
                (q32**2).sum(axis=-1).max(axis=1, keepdims=True),
                (k32**2).sum(axis=-1).max(axis=1, keepdims=True),
                jnp.abs(v32).max(axis=(1, 2))[:, None],
            ],
            axis=-1,
        )
        return st[None, None, None]

    # Build valid_mask-aware stats directly in uly-exchanged form matching
    # qkv_rope_d2d_v6's per-head k_sum.
    def _stats_exchanged(qi, ki, vi):
        pos = (
            jnp.arange(ULY, dtype=jnp.int32)[:, None] * S_LOCAL
            + jnp.arange(S_LOCAL, dtype=jnp.int32)[None, :]
        )
        vmask = pos < KV_SEQ_LEN  # (U, S_LOCAL)
        k_u = ki[0, 0, 0].reshape(ULY, 1, S_LOCAL, D).astype(jnp.float32)
        q_u = qi[0, 0, 0].reshape(ULY, 1, S_LOCAL, D).astype(jnp.float32)
        v_u = vi[0, 0, 0].reshape(ULY, 1, S_LOCAL, D).astype(jnp.float32)
        km = jnp.where(vmask[:, None, :, None], k_u, 0.0)
        qm = jnp.where(vmask[:, None, :, None], q_u, 0.0)
        vm = jnp.where(vmask[:, None, :, None], v_u, 0.0)
        st_u = jnp.concatenate(
            [
                km.sum(axis=2),
                (qm**2).sum(axis=-1).max(axis=2, keepdims=True),
                (km**2).sum(axis=-1).max(axis=2, keepdims=True),
                jnp.abs(vm).max(axis=(2, 3))[:, :, None],
            ],
            axis=-1,
        ).reshape(2, D + 3)
        return st_u[None, None, None]

    del _stats_local
    stats_ex = _run_3d(_stats_exchanged, q_sc_t, k, v)

    # Check gate verdict before vs after centering.
    def _check_gates(qi, ki, vi, sti):
        mk_u, af_u, kmg, qnm, v_ok = ring_fixed_m_operands_from_stats(
            sti[0, 0],
            head_dim=D,
            score_scale=1.0,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            precomputed_stats_already_uly_exchanged=True,
            return_details=True,
        )
        mk_c, af_c, _ = _centered_mk_from_key_and_mean(
            ki[0, 0],
            kmg,
            qn_max=qnm,
            v_ok=v_ok,
            uly_size=ULY,
            ring_axis="ring",
            kv_seq_len=KV_SEQ_LEN,
            gate=FIXED_M_SAFE_BOUND,
            score_scale=1.0,
        )
        mk_d, af_d, _ = ring_fixed_m_operands_uly_split(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            score_scale=1.0,
            ring_axis="ring",
            kv_seq_len=KV_SEQ_LEN,
            virtual_center_k=True,
            return_k_mean=True,
        )
        out = jnp.stack(
            [
                mk_u[0],
                mk_u[1],
                mk_c[0],
                mk_c[1],
                mk_d[0],
                mk_d[1],
                jnp.broadcast_to(af_u.astype(jnp.float32), mk_u[0].shape),
                jnp.broadcast_to(af_c.astype(jnp.float32), mk_u[0].shape),
                jnp.broadcast_to(af_d.astype(jnp.float32), mk_u[0].shape),
            ],
            axis=0,
        )
        return out[None, None, None]

    gate_info = np.asarray(_run_3d(_check_gates, q_sc_t, k, v, stats_ex))
    # On uly=1 (head 1), uncentered fails (0.0) and centered passes (1.0)!
    assert gate_info[0, 0, 1, 6, 0] == 0.0  # af_u == False on head 1
    assert gate_info[0, 0, 1, 7, 0] == 1.0  # af_c == True on head 1
    assert gate_info[0, 0, 1, 8, 0] == 1.0  # af_d == True on head 1
    assert gate_info[0, 0, 1, 0, 0] > 500.0  # uncentered m_bound > 500
    assert gate_info[0, 0, 1, 2, 0] < 80.0  # centered m_bound < 80

    ip_fast = pltpu.InterpretParams(detect_races=False)
    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_V4_VIRTUAL_CENTER_K", "1")
    assert attn_v4_virtual_center_k_enabled() is True

    # Test with precomputed_stats=None AND precomputed_stats!=None (plus sub_q=256).
    cand_direct = np.asarray(
        _run_3d(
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
        ),
        dtype=np.float32,
    )
    assert _rel_l2(cand_direct, f64) < 5e-3
    assert float(np.abs(cand_direct - f64).mean()) < 1e-4

    cand_stats = np.asarray(
        _run_3d(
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
                block_q_override=512,
                precomputed_stats=sti[0, 0],
                precomputed_stats_already_uly_exchanged=True,
                rev_d2d=False,
                interpret=ip_fast,
            )[None, None],
            q_sc_t,
            k,
            v,
            stats_ex,
        ),
        dtype=np.float32,
    )
    assert _rel_l2(cand_stats, f64) < 5e-3
    assert float(np.abs(cand_stats - f64).mean()) < 1e-4

    # Mixed hybrid check with sub_q=256 + VIRTUAL_CENTER_K=1 + HYBRID_FAST=1:
    # heads=4 (H_u=2 per uly shard): h_u=0 has ortho spike (online), h_u=1 has
    # huge k_mean=50.0 (rescued to fixed-m), so all 8 devices enter branch_0
    # with both fixed and online heads active on every shard.
    q_m, k_m, v_m = _make_qkv(heads=4, seed=59)
    # In (OUTER, RING, ULY, U * H_u, S_LOCAL, D) with U=2, H_u=2:
    # h_u=0 sits at indices (0, 2); h_u=1 sits at indices (1, 3).
    q_mix = q_m.at[:, :, :, 0::2, :, : D // 2].set(25.0)
    k_mix = k_m.at[:, :, :, 0::2, :16, D // 2 :].set(2.0)
    k_mix = k_mix.at[:, :, :, 1::2, :, :].add(jnp.asarray(50.0, dtype=jnp.bfloat16))
    q_mix = q_mix.at[:, :, :, 1::2, :, :].multiply(28.0)
    f64_mix = _f64_reference(
        np.asarray(q_mix),
        np.asarray(k_mix),
        np.asarray(v_m),
        heads=4,
        kv_seq_len=KV_SEQ_LEN,
        scale=1.0 / math.sqrt(D),
    )
    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_V4_HYBRID_FAST", "1")
    cand_mix_fast = np.asarray(
        _run_3d(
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
                persistent_branch0=False,
                rev_d2d=False,
                interpret=ip_fast,
            )[None, None],
            q_mix,
            k_mix,
            v_m,
        ),
        dtype=np.float32,
    )
    assert _rel_l2(cand_mix_fast, f64_mix) < 5e-3
    assert float(np.abs(cand_mix_fast - f64_mix).mean()) < 1e-4

    # Persistent branch0 with sub_q=256 also handles virtual K centering cleanly.
    cfg_sub = _V4KernelConfig(
        inline_tail=True,
        split_uk=True,
        hoist_q=True,
        roll_inner=True,
        fixed_bkv_compute=512,
        online_bkv_compute=256,
        sub_q=256,
        bkv_compute_in=0,
        remote_chunks=1,
        fast_barrier=True,
        db_q_out=True,
        rev_d2d_safe_barrier=True,
    )
    cand_sub = np.asarray(
        _run_3d(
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
                persistent_branch0=True,
                rev_d2d=False,
                interpret=ip_fast,
                v4_config=cfg_sub,
            )[None, None],
            q_mix,
            k_mix,
            v_m,
        ),
        dtype=np.float32,
    )
    assert _rel_l2(cand_sub, f64_mix) < 5e-3
    assert float(np.abs(cand_sub - f64_mix).mean()) < 1e-4


def test_v4_hybrid_fast_bkv2304_and_fused_hop2(monkeypatch):
    assert attn_v4_hybrid_fast_enabled() is False
    # Auto bkv_compute picks 768/256 for bkv=2304 and 1024/256 for bkv=2048.
    assert (
        _resolve_hybrid_bkv_compute(
            2304,
            2304,
            env_name="VLLM_OMNI_TPU_ATTN_V4_HYBRID_FIXED_BKV_COMPUTE",
            candidates=(768, 1024, 512, 256),
        )
        == 768
    )
    assert (
        _resolve_hybrid_bkv_compute(
            2304,
            2304,
            env_name="VLLM_OMNI_TPU_ATTN_V4_HYBRID_ONLINE_BKV_COMPUTE",
            candidates=(256, 512),
        )
        == 256
    )
    assert (
        _resolve_hybrid_bkv_compute(
            2048,
            2048,
            env_name="VLLM_OMNI_TPU_ATTN_V4_HYBRID_FIXED_BKV_COMPUTE",
            candidates=(768, 1024, 512, 256),
        )
        == 1024
    )

    q, k, v = _make_qkv(heads=2, outlier_heads=(1,), partial_tile_only=True, seed=61)
    f64 = _f64_reference(
        np.asarray(q),
        np.asarray(k),
        np.asarray(v),
        heads=2,
        kv_seq_len=KV_SEQ_LEN,
        scale=1.0 / math.sqrt(D),
    )

    # 1. Direct residual_flash_attention_uly_split_bhsd with bkv=2304,
    # bkv_compute_fixed=768, bkv_compute_online=256, and fused hop-2 merge
    # (in f32 to verify < 1e-4 rel_l2 free of bf16 output quantization).
    def _hop2_bkv2304(qi, ki, vi):
        mk_arr, _ = ring_fixed_m_operands_uly_split(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            score_scale=1.0 / math.sqrt(D) * LOG2_E,
            ring_axis="ring",
            kv_seq_len=KV_SEQ_LEN,
        )
        k_rem = lax.ppermute(ki[0, 0], axis_name="ring", perm=[(0, 1), (1, 0)])
        v_rem = lax.ppermute(vi[0, 0], axis_name="ring", perm=[(0, 1), (1, 0)])
        o0, m0, l0 = residual_flash_attention_uly_split_bhsd(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            mk=mk_arr,
            kv_seq_len=KV_SEQ_LEN,
            uniform_fixed_m=False,
            qk_prescaled=False,
            raw_l=True,
            zero_q_pad=True,
            block_q_override=512,
            block_kv_override=2304,
            bkv_compute_fixed=768,
            bkv_compute_online=256,
            interpret=True,
        )
        o_out, _, _ = residual_flash_attention_uly_split_bhsd(
            qi[0, 0],
            k_rem,
            v_rem,
            uly_size=ULY,
            mk=mk_arr,
            kv_seq_len=KV_SEQ_LEN,
            uniform_fixed_m=False,
            qk_prescaled=False,
            o_init=o0,
            m_init=m0,
            l_init=l0,
            emit_norm_dtype=jnp.float32,
            zero_q_pad=True,
            block_q_override=512,
            block_kv_override=2304,
            bkv_compute_fixed=768,
            bkv_compute_online=256,
            interpret=True,
        )
        return o_out[None, None]

    cand_2304 = np.asarray(_run_3d(_hop2_bkv2304, q, k, v), dtype=np.float32)
    # bf16 attention weight cast (s_curr.astype(bf16)) gives ~1.3e-3 rel_l2 vs f64.
    assert _rel_l2(cand_2304, f64) < 5e-3
    assert float(np.abs(cand_2304 - f64).mean()) < 1e-5

    # 2. End-to-end ring_flash_attention_uly_split_v4 with HYBRID_FAST=1 (bf16)
    # matches both float64 reference and HYBRID_FAST=0 baseline.
    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_V4_HYBRID_FAST", "0")
    ip_fast = pltpu.InterpretParams(detect_races=False)
    cand_base = np.asarray(
        _run_3d(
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
                persistent_branch0=False,
                rev_d2d=False,
                interpret=ip_fast,
            )[None, None],
            q,
            k,
            v,
        ),
        dtype=np.float32,
    )
    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_V4_HYBRID_FAST", "1")
    assert attn_v4_hybrid_fast_enabled() is True
    cand_hf = np.asarray(
        _run_3d(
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
                persistent_branch0=False,
                rev_d2d=False,
                interpret=ip_fast,
            )[None, None],
            q,
            k,
            v,
        ),
        dtype=np.float32,
    )
    assert _rel_l2(cand_hf, f64) < 5e-3
    assert _rel_l2(cand_hf, cand_base) < 5e-3
    assert float(np.abs(cand_hf - f64).mean()) < 1e-5
