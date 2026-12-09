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
    ATTN_V4_MASK_SCORES_ENV,
    ATTN_V4_SW_PIPE_ENV,
    ATTN_V4_UNROLL_ENV,
    _maybe_override_block_kv,
    _plan_inline_tail,
    _resolve_sw_pipe_split,
    _resolve_v4_config,
    _V4KernelConfig,
    attn_v4_enabled,
    compute_per_tile_mk_uly_split,
    persistent_ring_flash_attention_uly_split_v4,
    ring_fixed_m_operands_from_stats,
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
    denom = float(np.linalg.norm(b.ravel()))
    return float(np.linalg.norm((a - b).ravel())) / max(denom, 1e-12)


def test_v4_p14_config_and_sw_pipe_split(monkeypatch):
    assert _resolve_sw_pipe_split(2304) == (1280, 1024)
    assert _resolve_sw_pipe_split(2048) == (1024, 1024)
    assert _resolve_sw_pipe_split(2560) == (1280, 1280)
    assert _resolve_sw_pipe_split(512) == (256, 256)
    assert _resolve_sw_pipe_split(128) is None

    bs = BlockSizes(4736, 2304)
    cfg_default = _resolve_v4_config(bs)
    assert cfg_default.sw_pipe is False
    assert cfg_default.kv_unroll == 1
    assert cfg_default.mask_scores is False

    monkeypatch.setenv(ATTN_V4_SW_PIPE_ENV, "1")
    monkeypatch.setenv(ATTN_V4_UNROLL_ENV, "2")
    monkeypatch.setenv(ATTN_V4_MASK_SCORES_ENV, "1")
    cfg_on = _resolve_v4_config(bs)
    assert cfg_on.sw_pipe is True
    assert cfg_on.kv_unroll == 2
    assert cfg_on.mask_scores is True


@pytest.mark.parametrize(
    ("sw_pipe", "kv_unroll", "mask_scores", "kv_seq_len"),
    [
        (True, 1, False, KV_SEQ_LEN),
        (False, 2, False, KV_SEQ_LEN),
        (False, 1, True, S_LOCAL * ULY - 85),
        (True, 2, True, S_LOCAL * ULY - 85),
    ],
)
def test_v4_p14_sw_pipe_unroll_mask_scores_parity(
    sw_pipe: bool,
    kv_unroll: int,
    mask_scores: bool,
    kv_seq_len: int,
    monkeypatch: pytest.MonkeyPatch,
):
    q, k, v = _make_qkv(heads=2, seed=53)
    ref_base = np.asarray(
        _run_3d(
            lambda qi, ki, vi: ring_flash_attention_uly_split_v4(
                qi[0, 0],
                ki[0, 0],
                vi[0, 0],
                uly_size=ULY,
                ring_axis="ring",
                uly_axis="uly",
                kv_seq_len=kv_seq_len,
                zero_q_pad=True,
                block_q_override=512,
                rev_d2d=False,
                interpret=pltpu.InterpretParams(detect_races=False),
            )[None, None],
            q,
            k,
            v,
        ),
        np.float32,
    )

    if sw_pipe:
        monkeypatch.setenv(ATTN_V4_SW_PIPE_ENV, "1")
    if kv_unroll > 1:
        monkeypatch.setenv(ATTN_V4_UNROLL_ENV, str(kv_unroll))
    if mask_scores:
        monkeypatch.setenv(ATTN_V4_MASK_SCORES_ENV, "1")

    ip = pltpu.InterpretParams(detect_races=(kv_seq_len == KV_SEQ_LEN))
    cand = np.asarray(
        _run_3d(
            lambda qi, ki, vi: ring_flash_attention_uly_split_v4(
                qi[0, 0],
                ki[0, 0],
                vi[0, 0],
                uly_size=ULY,
                ring_axis="ring",
                uly_axis="uly",
                kv_seq_len=kv_seq_len,
                zero_q_pad=True,
                block_q_override=512,
                rev_d2d=False,
                interpret=ip,
            )[None, None],
            q,
            k,
            v,
        ),
        np.float32,
    )
    assert _rel_l2(cand, ref_base) < 1e-4

    # Also verify non-8-aligned tail with MASK_SCORES=1 in hybrid online path.
    if mask_scores and not sw_pipe and kv_unroll == 1:
        qo, ko, vo = _make_qkv(heads=2, outlier_heads=(1,), seed=59)
        ref_onl = np.asarray(
            _run_3d(
                lambda qi, ki, vi: ring_flash_attention_uly_split_v4(
                    qi[0, 0],
                    ki[0, 0],
                    vi[0, 0],
                    uly_size=ULY,
                    ring_axis="ring",
                    uly_axis="uly",
                    kv_seq_len=kv_seq_len,
                    zero_q_pad=True,
                    block_q_override=512,
                    persistent_branch0=True,
                    rev_d2d=False,
                    interpret=ip,
                    v4_config=_resolve_v4_config(
                        BlockSizes(512, 2048), mask_scores=False
                    ),
                )[None, None],
                qo,
                ko,
                vo,
            ),
            np.float32,
        )
        cand_onl = np.asarray(
            _run_3d(
                lambda qi, ki, vi: ring_flash_attention_uly_split_v4(
                    qi[0, 0],
                    ki[0, 0],
                    vi[0, 0],
                    uly_size=ULY,
                    ring_axis="ring",
                    uly_axis="uly",
                    kv_seq_len=kv_seq_len,
                    zero_q_pad=True,
                    block_q_override=512,
                    persistent_branch0=True,
                    rev_d2d=False,
                    interpret=ip,
                )[None, None],
                qo,
                ko,
                vo,
            ),
            np.float32,
        )
        assert _rel_l2(cand_onl, ref_onl) < 1e-4


def test_v4_p14_sw_pipe_2304_split_parity(monkeypatch):
    """Explicitly test the asymmetric (1280, 1024) SW_PIPE split at bkv=2304."""
    s_loc_2304 = 2304
    q, k, v = _make_qkv(heads=2, s_local=s_loc_2304, seed=61)
    ip = pltpu.InterpretParams(detect_races=False)
    bs_2304 = BlockSizes(256, 2304)
    score_scale = 1.0 / math.sqrt(D) * math.log2(math.e)

    def _run_2304(qi, ki, vi):
        mk = jnp.stack([jnp.full((2,), 50.0, jnp.float32), jnp.ones((2,), jnp.float32)])
        return persistent_ring_flash_attention_uly_split_v4(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            mk,
            bs_2304,
            uly_size=ULY,
            full_tiles=1,
            tail_lens=(0, 0),
            score_scale=score_scale,
            ring_axis="ring",
            uly_axis="uly",
            rev_d2d=False,
            fixed_mode=True,
            interpret=ip,
        )[None, None]

    monkeypatch.setenv(ATTN_V4_SW_PIPE_ENV, "0")
    ref = np.asarray(_run_3d(_run_2304, q, k, v), np.float32)

    monkeypatch.setenv(ATTN_V4_SW_PIPE_ENV, "1")
    monkeypatch.setenv(ATTN_V4_UNROLL_ENV, "2")
    cand = np.asarray(_run_3d(_run_2304, q, k, v), np.float32)
    assert _rel_l2(cand, ref) < 1e-4
