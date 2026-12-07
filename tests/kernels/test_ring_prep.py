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
"""Unit and Pallas interpret-mode parity tests for fused Wan ring prep."""

from __future__ import annotations

import functools
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from vllm_omni_torchtpu.kernels.diffusion_attention import qk_norm_rope, ring_prep
from vllm_omni_torchtpu.patches import ring_attention as ring_patch


def test_patch_gated_idempotent_and_cpu_fallback(monkeypatch) -> None:
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanSelfAttention,
    )

    called: list[tuple[object, object, object]] = []

    def _sentinel_forward(self, hidden_states, rotary_emb=None, attn_metadata=None):
        called.append((hidden_states, rotary_emb, attn_metadata))
        return hidden_states

    monkeypatch.setattr(WanSelfAttention, "forward", _sentinel_forward)
    if hasattr(WanSelfAttention, ring_patch._RING_PREP_ORIG_ATTR):
        monkeypatch.delattr(WanSelfAttention, ring_patch._RING_PREP_ORIG_ATTR)

    monkeypatch.delenv(ring_patch._RING_PREP_ENV, raising=False)
    assert ring_patch._patch_wan_ring_prep() is False
    assert WanSelfAttention.forward is _sentinel_forward

    monkeypatch.setenv(ring_patch._RING_PREP_ENV, "0")
    assert ring_patch._patch_wan_ring_prep() is False
    assert WanSelfAttention.forward is _sentinel_forward

    monkeypatch.setenv(ring_patch._RING_PREP_ENV, "1")
    assert ring_patch._patch_wan_ring_prep() is True
    patched_fn = WanSelfAttention.forward
    assert patched_fn is not _sentinel_forward
    assert getattr(patched_fn, ring_patch._RING_PREP_PATCHED, False) is True
    assert (
        getattr(WanSelfAttention, ring_patch._RING_PREP_ORIG_ATTR) is _sentinel_forward
    )

    # Idempotent on repeated calls.
    assert ring_patch._patch_wan_ring_prep() is False
    assert WanSelfAttention.forward is patched_fn

    # CPU tensor must fall back cleanly to the wrapped forward.
    dummy_self = object()
    x = torch.zeros(1, 16, 128, dtype=torch.bfloat16)
    out = patched_fn(dummy_self, x, None, None)
    assert out is x
    assert len(called) == 1


@pytest.mark.parametrize(
    "batch,seq_len,cos_shape,sin_shape,expected",
    [
        (1, 18900, (18900, 64), (18900, 64), True),
        (1, 18900, (1, 18900, 1, 64), (1, 18900, 1, 64), True),
        (2, 18900, (1, 18900, 1, 64), (1, 18900, 1, 64), True),
        (2, 18900, (2, 18900, 1, 64), (2, 18900, 1, 64), True),
        # Malformed 4D axis 2 != 1 (must decline rather than crash in reshape).
        (1, 18900, (1, 18900, 2, 64), (1, 18900, 2, 64), False),
        # Mismatched seq_len on 2D and 4D.
        (1, 18900, (18901, 64), (18901, 64), False),
        (1, 18900, (1, 18901, 1, 64), (1, 18901, 1, 64), False),
        # Mismatched batch dimension when B=1.
        (1, 18900, (2, 18900, 1, 64), (2, 18900, 1, 64), False),
        # Mismatched cos vs sin shapes.
        (1, 18900, (18900, 64), (1, 18900, 1, 64), False),
        # Wrong last dimension.
        (1, 18900, (18900, 32), (18900, 32), False),
        # Unsupported 3D rotary table.
        (1, 18900, (1, 18900, 64), (1, 18900, 64), False),
    ],
)
def test_can_fuse_ring_prep_cos_sin_shape_validation(
    monkeypatch,
    batch: int,
    seq_len: int,
    cos_shape: tuple[int, ...],
    sin_shape: tuple[int, ...],
    expected: bool,
) -> None:
    from types import SimpleNamespace

    from vllm_omni_torchtpu import attention, rope

    monkeypatch.setattr(rope, "can_fuse_qk_norm_rope", lambda *a, **kw: True)
    monkeypatch.setattr(attention, "_ici_ring_kernel_hw_supported", lambda: True)
    monkeypatch.setattr(
        attention, "uses_tpu_flash_diffusion_backend", lambda pref: True
    )
    monkeypatch.setattr(attention, "_ring_metadata_supported", lambda meta: True)

    tpu_dev = SimpleNamespace(type="tpu")

    def _fake_tensor(shape: tuple[int, ...]) -> object:
        return SimpleNamespace(device=tpu_dev, ndim=len(shape), shape=shape)

    no_par = object()
    sp_group = SimpleNamespace(ring_world_size=4, ulysses_world_size=1)
    ring_runner = SimpleNamespace(attn_backend_pref="tpu_flash", _sp_group=sp_group)
    attn_layer = SimpleNamespace(
        use_ring=True,
        ring_runner=ring_runner,
        causal=False,
        _explicit_cross_contract=False,
        is_paged_kv_active=lambda: False,
        _get_active_parallel_strategy=lambda: SimpleNamespace(name="ring"),
        _no_parallel_strategy=no_par,
        _with_kv_cache_dtype=lambda meta: meta,
    )
    attn = SimpleNamespace(head_dim=128, attn=attn_layer)

    hidden = _fake_tensor((batch, seq_len, 5120))
    cos = _fake_tensor(cos_shape)
    sin = _fake_tensor(sin_shape)
    with torch.no_grad():
        assert ring_patch.can_fuse_ring_prep(attn, hidden, (cos, sin), None) is expected


def test_pallas_jax_op_annotations_resolve(monkeypatch) -> None:
    import jax
    from jax.sharding import Mesh
    from torch_tpu._internal import pallas

    from vllm_omni_torchtpu import attention

    mesh = Mesh(
        np.array(jax.devices("cpu")[:1]).reshape(1, 1, 1), ("batch", "ring", "uly")
    )
    monkeypatch.setattr(
        pallas,
        "get_pallas_mesh",
        lambda axis_names, mesh_shape: mesh,
    )
    ring_patch._pallas_ring_prep_attention_op.cache_clear()
    op = ring_patch._pallas_ring_prep_attention_op(
        1, 1, 1, 128**-0.5, 1e-6, 1e-6, True, attention._ring_opt_config()
    )
    assert op is not None
    ring_patch._pallas_ring_prep_attention_op.cache_clear()


def _stock_prep_reference(
    qkv: object,
    wq: object,
    wk: object,
    cos_half: object,
    sin_half: object,
    *,
    eps_q: float,
    eps_k: float,
    head_dim: int,
    s_pad_q: int,
    s_pad_kv: int,
    score_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reference matching stock qk_norm_rope + ring_attention_sharded prep."""
    import jax.numpy as jnp

    from vllm_omni_torchtpu.kernels.diffusion_attention.ring_kernel import (
        max_row_norm_per_head,
    )

    qkv_np = np.asarray(qkv, dtype=np.float32)
    wq_np = np.asarray(wq, dtype=np.float32)
    wk_np = np.asarray(wk, dtype=np.float32)
    c_np = np.asarray(cos_half, dtype=np.float32)
    s_np = np.asarray(sin_half, dtype=np.float32)

    batch, seq_len, three_dim = qkv_np.shape
    dim = three_dim // 3
    num_heads = dim // head_dim

    def _norm_rope(x_np: np.ndarray, w_np: np.ndarray, eps: float) -> np.ndarray:
        inv_rms = 1.0 / np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True) + eps)
        y = np.asarray(
            jnp.asarray(x_np * inv_rms * w_np[None, None, :], jnp.bfloat16),
            dtype=np.float32,
        )
        y_h = y.reshape(batch, seq_len, num_heads, head_dim // 2, 2)
        c = c_np[:, :, None, :]
        s = s_np[:, :, None, :]
        rot = np.stack(
            (y_h[..., 0] * c - y_h[..., 1] * s, y_h[..., 0] * s + y_h[..., 1] * c),
            axis=-1,
        )
        return rot.reshape(batch, seq_len, num_heads, head_dim)

    q_rot_f32 = _norm_rope(qkv_np[:, :, :dim], wq_np, eps_q)
    k_rot_f32 = _norm_rope(qkv_np[:, :, dim : 2 * dim], wk_np, eps_k)
    q_rot_j = jnp.asarray(q_rot_f32, jnp.bfloat16)
    k_rot_j = jnp.asarray(k_rot_f32, jnp.bfloat16)
    k_rot = np.asarray(k_rot_j, dtype=np.float32)
    v_raw = np.asarray(
        jnp.asarray(
            qkv_np[:, :, 2 * dim :].reshape(batch, seq_len, num_heads, head_dim),
            jnp.bfloat16,
        ),
        dtype=np.float32,
    )

    eff_score_scale = float(jnp.asarray(score_scale, jnp.bfloat16))
    qn_max = (
        np.asarray(max_row_norm_per_head(q_rot_j, seq_axis=1), dtype=np.float32)
        * eff_score_scale
    )
    kn_max = np.asarray(max_row_norm_per_head(k_rot_j, seq_axis=1), dtype=np.float32)
    q_scaled = np.asarray(
        (q_rot_j * score_scale).astype(jnp.bfloat16), dtype=np.float32
    )

    def _to_head_major_pad(arr: np.ndarray, pad_len: int) -> np.ndarray:
        hm = np.swapaxes(arr, 1, 2)
        if pad_len > seq_len:
            hm = np.pad(hm, ((0, 0), (0, 0), (0, pad_len - seq_len), (0, 0)))
        return hm

    s_out = max(s_pad_q, s_pad_kv)
    return (
        _to_head_major_pad(q_scaled, s_out),
        _to_head_major_pad(k_rot, s_out),
        _to_head_major_pad(v_raw, s_out),
        qn_max,
        kn_max,
    )


@pytest.mark.parametrize(
    "batch,seq_len,heads,s_pad_q,s_pad_kv,block_rows,cos_batch",
    [
        # Unaligned seq_len + pure padding blocks + batch>1 + broadcast cos
        (2, 310, 4, 512, 768, 256, 1),
        # block_rows=128 + s_pad_q > s_pad_kv
        (1, 310, 6, 384, 256, 128, 1),
        # Exact aligned 40-head Wan2.2 head count
        (1, 256, 40, 256, 256, 256, 1),
    ],
)
def test_qk_norm_rope_ring_prep_interpret_parity(
    batch: int,
    seq_len: int,
    heads: int,
    s_pad_q: int,
    s_pad_kv: int,
    block_rows: int,
    cos_batch: int,
) -> None:
    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
    from jax.experimental.pallas import tpu as pltpu

    head_dim = 128
    dim = heads * head_dim
    eps_q, eps_k = 1e-6, 1e-5
    score_scale = (head_dim**-0.5) * 1.44269504

    kx, kw, kp = jax.random.split(jax.random.PRNGKey(42), 3)
    qkv = (3.0 * jax.random.normal(kx, (batch, seq_len, 3 * dim))).astype(jnp.bfloat16)
    wq = (1.0 + 0.1 * jax.random.normal(kw, (dim,))).astype(jnp.bfloat16)
    wk = (1.0 + 0.1 * jax.random.normal(kp, (dim,))).astype(jnp.bfloat16)
    pos = jax.random.randint(kp, (cos_batch, seq_len, 1), 0, 64).astype(jnp.float32)
    freqs = 1.0 / 10000 ** (jnp.arange(0, head_dim, 2) / head_dim)
    cos_half = jnp.cos(pos * freqs).astype(jnp.bfloat16)
    sin_half = jnp.sin(pos * freqs).astype(jnp.bfloat16)

    pltpu.reset_tpu_interpret_mode_state()
    q_out, k_out, v_out, qn_max, kn_max = ring_prep.qk_norm_rope_ring_prep(
        qkv,
        wq,
        wk,
        jnp.repeat(cos_half, 2, axis=-1),
        jnp.repeat(sin_half, 2, axis=-1),
        eps_q=eps_q,
        eps_k=eps_k,
        head_dim=head_dim,
        s_pad_q=s_pad_q,
        s_pad_kv=s_pad_kv,
        score_scale=score_scale,
        block_rows=block_rows,
        interpret=pltpu.InterpretParams(detect_races=True),
    )
    assert not (ipc.races is not None and ipc.races.races_found)

    ref_q, ref_k, ref_v, ref_qn, ref_kn = _stock_prep_reference(
        qkv,
        wq,
        wk,
        cos_half,
        sin_half,
        eps_q=eps_q,
        eps_k=eps_k,
        head_dim=head_dim,
        s_pad_q=s_pad_q,
        s_pad_kv=s_pad_kv,
        score_scale=score_scale,
    )

    for name, got_jax, want in (
        ("q", q_out, ref_q),
        ("k", k_out, ref_k),
        ("v", v_out, ref_v),
    ):
        got = np.asarray(got_jax, dtype=np.float32)
        assert got.shape == want.shape
        assert np.all(np.isfinite(got))
        rel_l2 = float(np.linalg.norm(got - want) / np.linalg.norm(want))
        assert rel_l2 <= 2e-3, f"{name} rel_l2={rel_l2}"
        if got.shape[2] > seq_len:
            np.testing.assert_array_equal(got[:, :, seq_len:, :], 0.0)

    np.testing.assert_allclose(
        np.asarray(qn_max, dtype=np.float32), ref_qn, rtol=1e-3, atol=1e-3
    )
    np.testing.assert_allclose(
        np.asarray(kn_max, dtype=np.float32), ref_kn, rtol=1e-3, atol=1e-3
    )


def test_ring_prep_attention_sharded_interpret_matches_stock_ring() -> None:
    import jax

    cpu_devices = jax.devices("cpu")
    if len(cpu_devices) < 4:
        xla_flags = " ".join(
            tok
            for tok in os.environ.get("XLA_FLAGS", "").split()
            if not tok.startswith("--xla_force_host_platform_device_count=")
        )
        env = {
            **os.environ,
            "JAX_PLATFORMS": "cpu",
            "XLA_FLAGS": (
                f"{xla_flags} --xla_force_host_platform_device_count=8".strip()
            ),
        }
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--noconftest",
                (
                    f"{os.path.abspath(__file__)}"
                    "::test_ring_prep_attention_sharded_interpret_matches_stock_ring"
                ),
                "-q",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
        return

    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from vllm_omni_torchtpu.kernels.diffusion_attention import ring_kernel

    rng = np.random.default_rng(7)
    ring_size = 4
    shard_len = 310
    batch = 2
    heads = 4
    head_dim = 128
    dim = heads * head_dim
    eps = 1e-6
    scale = head_dim**-0.5

    qkv_np = rng.standard_normal((batch, ring_size, shard_len, 3 * dim)).astype(
        np.float32
    )
    wq_np = (1.0 + 0.1 * rng.standard_normal((dim,))).astype(np.float32)
    wk_np = (1.0 + 0.1 * rng.standard_normal((dim,))).astype(np.float32)
    pos = rng.integers(0, 64, size=(1, ring_size, shard_len, 1)).astype(np.float32)
    freqs = 1.0 / 10000 ** (np.arange(0, head_dim, 2) / head_dim)
    cos_half = jnp.asarray(np.cos(pos * freqs), dtype=jnp.bfloat16)
    sin_half = jnp.asarray(np.sin(pos * freqs), dtype=jnp.bfloat16)

    axis_names = ("batch", "ring", "uly")
    mesh = Mesh(
        np.asarray(cpu_devices[:ring_size]).reshape(1, ring_size, 1), axis_names
    )
    sharded_spec = PartitionSpec(*axis_names)
    replicated_spec = PartitionSpec()
    sharded = NamedSharding(mesh, sharded_spec)
    replicated = NamedSharding(mesh, replicated_spec)

    qkv_bf16 = jnp.asarray(qkv_np, dtype=jnp.bfloat16)
    wq_bf16 = jnp.asarray(wq_np, dtype=jnp.bfloat16)
    wk_bf16 = jnp.asarray(wk_np, dtype=jnp.bfloat16)

    qkv_in = jax.device_put(jnp.swapaxes(qkv_bf16, 0, 1)[None, :, None], sharded)
    cos_in = jax.device_put(jnp.swapaxes(cos_half, 0, 1)[None, :, None], sharded)
    sin_in = jax.device_put(jnp.swapaxes(sin_half, 0, 1)[None, :, None], sharded)
    wq_in = jax.device_put(wq_bf16, replicated)
    wk_in = jax.device_put(wk_bf16, replicated)

    c_2 = jnp.repeat(
        jnp.broadcast_to(cos_half, (batch, ring_size, shard_len, head_dim // 2)),
        2,
        axis=-1,
    )
    s_2 = jnp.repeat(
        jnp.broadcast_to(sin_half, (batch, ring_size, shard_len, head_dim // 2)),
        2,
        axis=-1,
    )
    p_mat = jnp.asarray(qk_norm_rope._pair_swap(head_dim), jnp.bfloat16)

    def _nr(x, w, eps_val):
        x_heads = x.reshape(batch, ring_size, shard_len, heads, head_dim)
        sum_sq = jnp.sum(
            jnp.sum(jnp.square(x_heads.astype(jnp.float32)), axis=-1, keepdims=True),
            axis=-2,
            keepdims=True,
        )
        inv_rms = jax.lax.rsqrt(sum_sq * (1.0 / dim) + eps_val)
        w_h = w.reshape(1, 1, 1, heads, head_dim).astype(jnp.float32)
        y = (x_heads.astype(jnp.float32) * inv_rms * w_h).astype(jnp.bfloat16)
        swapped = jnp.dot(y, p_mat, preferred_element_type=jnp.float32)
        return (
            y.astype(jnp.float32) * c_2[:, :, :, None, :]
            + swapped * s_2[:, :, :, None, :]
        ).astype(jnp.bfloat16)

    q_stock_in = jax.device_put(
        jnp.swapaxes(_nr(qkv_bf16[..., :dim], wq_bf16, eps), 0, 1)[None, :, None],
        sharded,
    )
    k_stock_in = jax.device_put(
        jnp.swapaxes(_nr(qkv_bf16[..., dim : 2 * dim], wk_bf16, eps), 0, 1)[
            None, :, None
        ],
        sharded,
    )
    v_stock_in = jax.device_put(
        jnp.swapaxes(
            qkv_bf16[..., 2 * dim :].reshape(
                batch, ring_size, shard_len, heads, head_dim
            ),
            0,
            1,
        )[None, :, None],
        sharded,
    )

    for pinned in (
        {"block_q": 256, "block_kv": 128, "block_kv_compute": 128, "block_q_sub": 256},
        {"block_q": 384, "block_kv": 256, "block_kv_compute": 256, "block_q_sub": 128},
    ):
        for use_fixed_m in (True, False):
            stock_attn_fn = jax.jit(
                jax.shard_map(
                    functools.partial(
                        ring_kernel.ring_attention_sharded,
                        ring_axis="ring",
                        axis_names=axis_names,
                        scale=scale,
                        use_fixed_m=use_fixed_m,
                        uniform_fixed_m=use_fixed_m,
                        use_dynamic_c=True,
                        pinned=pinned,
                        interpret=pltpu.InterpretParams(detect_races=False),
                    ),
                    mesh=mesh,
                    in_specs=(sharded_spec, sharded_spec, sharded_spec),
                    out_specs=sharded_spec,
                    check_vma=False,
                )
            )
            ref_out = np.asarray(
                stock_attn_fn(q_stock_in, k_stock_in, v_stock_in), dtype=np.float32
            )

            pltpu.reset_tpu_interpret_mode_state()
            fused_fn = jax.jit(
                jax.shard_map(
                    functools.partial(
                        ring_prep.ring_prep_attention_sharded,
                        ring_axis="ring",
                        axis_names=axis_names,
                        scale=scale,
                        eps_q=eps,
                        eps_k=eps,
                        head_dim=head_dim,
                        use_fixed_m=use_fixed_m,
                        uniform_fixed_m=use_fixed_m,
                        use_dynamic_c=True,
                        pinned=pinned,
                        block_rows=128,
                        interpret=pltpu.InterpretParams(detect_races=True),
                    ),
                    mesh=mesh,
                    in_specs=(
                        sharded_spec,
                        replicated_spec,
                        replicated_spec,
                        sharded_spec,
                        sharded_spec,
                    ),
                    out_specs=sharded_spec,
                    check_vma=False,
                )
            )
            got_out = np.asarray(
                fused_fn(qkv_in, wq_in, wk_in, cos_in, sin_in), dtype=np.float32
            )
            assert not (ipc.races is not None and ipc.races.races_found), (
                f"Interpret race (pinned={pinned}, use_fixed_m={use_fixed_m})"
            )
            assert got_out.shape == ref_out.shape
            assert np.all(np.isfinite(got_out))
            rel_l2 = float(np.linalg.norm(got_out - ref_out) / np.linalg.norm(ref_out))
            assert rel_l2 <= 7e-3, (
                f"rel_l2={rel_l2} > 7e-3 (pinned={pinned}, use_fixed_m={use_fixed_m})"
            )


@pytest.mark.parametrize(
    "batch,seq_len,heads,s_pad_q,s_pad_kv,block_rows,q_block_size",
    [
        # block_rows=256 with q_block_size=128 exercises 128-row sub-chunking
        # (matching Wan 2.2's block_rows=256 with q_sub=3200 % 256 == 128).
        (2, 310, 4, 384, 512, 256, 128),
        # block_rows=128 with unaligned tail + s_pad_q > s_pad_kv.
        (1, 310, 6, 384, 256, 128, 128),
        # block_rows=256 with q_block_size=256 + pure pad blocks.
        (2, 310, 4, 512, 768, 256, 256),
    ],
)
def test_qk_norm_rope_ring_prep_per_q_block_interpret_parity(
    batch: int,
    seq_len: int,
    heads: int,
    s_pad_q: int,
    s_pad_kv: int,
    block_rows: int,
    q_block_size: int,
) -> None:
    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
    from jax.experimental.pallas import tpu as pltpu

    from vllm_omni_torchtpu.kernels.diffusion_attention import ring_kernel

    head_dim = 128
    dim = heads * head_dim
    eps_q, eps_k = 1e-6, 1e-5
    score_scale = (head_dim**-0.5) * ring_kernel.LOG2_E

    kx, kw, kp = jax.random.split(jax.random.PRNGKey(123), 3)
    qkv = (3.0 * jax.random.normal(kx, (batch, seq_len, 3 * dim))).astype(jnp.bfloat16)
    # Plant a distinct V peak in the real rows to verify v_max_sq tracking.
    qkv = qkv.at[0, seq_len - 1, 2 * dim + 3].set(jnp.bfloat16(17.5))
    wq = (1.0 + 0.1 * jax.random.normal(kw, (dim,))).astype(jnp.bfloat16)
    wk = (1.0 + 0.1 * jax.random.normal(kp, (dim,))).astype(jnp.bfloat16)
    pos = jax.random.randint(kp, (1, seq_len, 1), 0, 64).astype(jnp.float32)
    freqs = 1.0 / 10000 ** (jnp.arange(0, head_dim, 2) / head_dim)
    cos_half = jnp.cos(pos * freqs).astype(jnp.bfloat16)
    sin_half = jnp.sin(pos * freqs).astype(jnp.bfloat16)

    pltpu.reset_tpu_interpret_mode_state()
    q_out, k_out, v_out, qn_max_sq, kn_max_sq, v_max_sq = (
        ring_prep.qk_norm_rope_ring_prep(
            qkv,
            wq,
            wk,
            jnp.repeat(cos_half, 2, axis=-1),
            jnp.repeat(sin_half, 2, axis=-1),
            eps_q=eps_q,
            eps_k=eps_k,
            head_dim=head_dim,
            s_pad_q=s_pad_q,
            s_pad_kv=s_pad_kv,
            score_scale=score_scale,
            block_rows=block_rows,
            per_q_block=True,
            q_block_size=q_block_size,
            interpret=pltpu.InterpretParams(detect_races=True),
        )
    )
    assert not (ipc.races is not None and ipc.races.races_found)

    num_q_blocks = s_pad_q // q_block_size
    assert qn_max_sq.shape == (heads, num_q_blocks)
    assert kn_max_sq.shape == (heads,)
    assert v_max_sq.shape == ()

    # Exact parity against reference computed directly on q_out / k_out / v_out.
    ref_qn_sq = np.asarray(
        ring_kernel.max_row_norm_sq_per_q_block(q_out[:, :, :s_pad_q, :], q_block_size),
        dtype=np.float32,
    )
    ref_kn_sq = np.asarray(
        ring_kernel.max_row_norm_sq_per_head(k_out[:, :, :seq_len, :], seq_axis=2),
        dtype=np.float32,
    )
    ref_v_max_sq = float(
        jnp.max(jnp.square(v_out[:, :, :seq_len, :].astype(jnp.float32)))
    )
    np.testing.assert_allclose(
        np.asarray(qn_max_sq, dtype=np.float32), ref_qn_sq, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(kn_max_sq, dtype=np.float32), ref_kn_sq, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(float(v_max_sq), ref_v_max_sq, rtol=1e-5, atol=1e-5)


def test_ring_prep_attention_sharded_per_q_block_interpret_parity() -> None:
    import jax

    cpu_devices = jax.devices("cpu")
    if len(cpu_devices) < 4:
        xla_flags = " ".join(
            tok
            for tok in os.environ.get("XLA_FLAGS", "").split()
            if not tok.startswith("--xla_force_host_platform_device_count=")
        )
        env = {
            **os.environ,
            "JAX_PLATFORMS": "cpu",
            "XLA_FLAGS": (
                f"{xla_flags} --xla_force_host_platform_device_count=8".strip()
            ),
        }
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--noconftest",
                (
                    f"{os.path.abspath(__file__)}"
                    "::test_ring_prep_attention_sharded_per_q_block_interpret_parity"
                ),
                "-q",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
        return

    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from vllm_omni_torchtpu.kernels.diffusion_attention import ring_kernel

    rng = np.random.default_rng(29)
    ring_size = 4
    shard_len = 310
    batch = 1
    heads = 4
    head_dim = 128
    dim = heads * head_dim
    eps = 1e-6
    scale = head_dim**-0.5

    wq_np = (1.0 + 0.1 * rng.standard_normal((dim,))).astype(np.float32)
    wk_np = (1.0 + 0.1 * rng.standard_normal((dim,))).astype(np.float32)
    pos = rng.integers(0, 64, size=(1, ring_size, shard_len, 1)).astype(np.float32)
    freqs = 1.0 / 10000 ** (np.arange(0, head_dim, 2) / head_dim)
    cos_half = jnp.asarray(np.cos(pos * freqs), dtype=jnp.bfloat16)
    sin_half = jnp.asarray(np.sin(pos * freqs), dtype=jnp.bfloat16)

    axis_names = ("batch", "ring", "uly")
    mesh = Mesh(
        np.asarray(cpu_devices[:ring_size]).reshape(1, ring_size, 1), axis_names
    )
    sharded_spec = PartitionSpec(*axis_names)
    replicated_spec = PartitionSpec()
    sharded = NamedSharding(mesh, sharded_spec)
    replicated = NamedSharding(mesh, replicated_spec)

    wq_bf16 = jnp.asarray(wq_np, dtype=jnp.bfloat16)
    wk_bf16 = jnp.asarray(wk_np, dtype=jnp.bfloat16)
    cos_in = jax.device_put(jnp.swapaxes(cos_half, 0, 1)[None, :, None], sharded)
    sin_in = jax.device_put(jnp.swapaxes(sin_half, 0, 1)[None, :, None], sharded)
    wq_in = jax.device_put(wq_bf16, replicated)
    wk_in = jax.device_put(wk_bf16, replicated)

    c_2 = jnp.repeat(cos_half, 2, axis=-1)
    s_2 = jnp.repeat(sin_half, 2, axis=-1)
    p_mat = jnp.asarray(qk_norm_rope._pair_swap(head_dim), jnp.bfloat16)

    def _nr(x, w, eps_val):
        x_heads = x.reshape(batch, ring_size, shard_len, heads, head_dim)
        sum_sq = jnp.sum(
            jnp.sum(jnp.square(x_heads.astype(jnp.float32)), axis=-1, keepdims=True),
            axis=-2,
            keepdims=True,
        )
        inv_rms = jax.lax.rsqrt(sum_sq * (1.0 / dim) + eps_val)
        w_h = w.reshape(1, 1, 1, heads, head_dim).astype(jnp.float32)
        y = (x_heads.astype(jnp.float32) * inv_rms * w_h).astype(jnp.bfloat16)
        swapped = jnp.dot(y, p_mat, preferred_element_type=jnp.float32)
        return (
            y.astype(jnp.float32) * c_2[:, :, :, None, :]
            + swapped * s_2[:, :, :, None, :]
        ).astype(jnp.bfloat16)

    pinned = {
        "block_q": 384,
        "block_kv": 256,
        "block_kv_compute": 256,
        "block_q_sub": 128,
    }

    for case_name in ("uniform_all_fixed", "v_ok_false"):
        qkv_np = rng.standard_normal((batch, ring_size, shard_len, 3 * dim)).astype(
            np.float32
        )
        if case_name == "v_ok_false":
            qkv_np[0, 3, 10, 2 * dim + 7] = 300.0
        qkv_bf16 = jnp.asarray(qkv_np, dtype=jnp.bfloat16)
        qkv_in = jax.device_put(jnp.swapaxes(qkv_bf16, 0, 1)[None, :, None], sharded)

        q_stock_in = jax.device_put(
            jnp.swapaxes(_nr(qkv_bf16[..., :dim], wq_bf16, eps), 0, 1)[None, :, None],
            sharded,
        )
        k_stock_in = jax.device_put(
            jnp.swapaxes(_nr(qkv_bf16[..., dim : 2 * dim], wk_bf16, eps), 0, 1)[
                None, :, None
            ],
            sharded,
        )
        v_stock_in = jax.device_put(
            jnp.swapaxes(
                qkv_bf16[..., 2 * dim :].reshape(
                    batch, ring_size, shard_len, heads, head_dim
                ),
                0,
                1,
            )[None, :, None],
            sharded,
        )

        stock_fn = jax.jit(
            jax.shard_map(
                functools.partial(
                    ring_kernel.ring_attention_sharded,
                    ring_axis="ring",
                    axis_names=axis_names,
                    scale=scale,
                    use_fixed_m=True,
                    uniform_fixed_m=True,
                    per_q_block=True,
                    pinned=pinned,
                    interpret=pltpu.InterpretParams(detect_races=False),
                ),
                mesh=mesh,
                in_specs=(sharded_spec, sharded_spec, sharded_spec),
                out_specs=sharded_spec,
                check_vma=False,
            )
        )
        ref_out = np.asarray(
            stock_fn(q_stock_in, k_stock_in, v_stock_in), dtype=np.float32
        )

        pltpu.reset_tpu_interpret_mode_state()
        fused_fn = jax.jit(
            jax.shard_map(
                functools.partial(
                    ring_prep.ring_prep_attention_sharded,
                    ring_axis="ring",
                    axis_names=axis_names,
                    scale=scale,
                    eps_q=eps,
                    eps_k=eps,
                    head_dim=head_dim,
                    use_fixed_m=True,
                    uniform_fixed_m=True,
                    per_q_block=True,
                    pinned=pinned,
                    block_rows=256,
                    interpret=pltpu.InterpretParams(detect_races=True),
                ),
                mesh=mesh,
                in_specs=(
                    sharded_spec,
                    replicated_spec,
                    replicated_spec,
                    sharded_spec,
                    sharded_spec,
                ),
                out_specs=sharded_spec,
                check_vma=False,
            )
        )
        got_out = np.asarray(
            fused_fn(qkv_in, wq_in, wk_in, cos_in, sin_in), dtype=np.float32
        )
        assert not (ipc.races is not None and ipc.races.races_found), (
            f"Interpret race ({case_name})"
        )
        assert got_out.shape == ref_out.shape
        assert np.all(np.isfinite(got_out))
        rel_l2 = float(np.linalg.norm(got_out - ref_out) / np.linalg.norm(ref_out))
        assert rel_l2 <= 7e-3, f"{case_name}: rel_l2={rel_l2} > 7e-3"


def test_interpret_ring_prep_unpadded_kv_parity() -> None:
    """CPU interpret parity for ring_prep_attention_sharded with unpadded_kv=True."""
    if os.environ.get("_VLLM_OMNI_RING_PREP_SUBPROCESS") != "1":
        env = os.environ.copy()
        env["_VLLM_OMNI_RING_PREP_SUBPROCESS"] = "1"
        env["JAX_PLATFORMS"] = "cpu"
        env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                f"{__file__}::test_interpret_ring_prep_unpadded_kv_parity",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return

    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    rng = np.random.default_rng(77)
    batch, ring_size, shard_len, heads, head_dim = 1, 4, 390, 2, 128
    dim = heads * head_dim
    eps = 1e-6
    scale = head_dim**-0.5

    qkv_bf16 = jnp.asarray(
        rng.standard_normal((batch, ring_size, shard_len, 3 * dim)), dtype=jnp.bfloat16
    )
    wq_bf16 = jnp.asarray(rng.standard_normal((dim,)) * 0.5 + 1.0, dtype=jnp.bfloat16)
    wk_bf16 = jnp.asarray(rng.standard_normal((dim,)) * 0.5 + 1.0, dtype=jnp.bfloat16)
    angles = rng.uniform(-np.pi, np.pi, size=(batch, ring_size, shard_len, 64))
    cos_bf16 = jnp.asarray(np.cos(angles), dtype=jnp.bfloat16)
    sin_bf16 = jnp.asarray(np.sin(angles), dtype=jnp.bfloat16)

    axis_names = ("batch", "ring", "uly")
    mesh = Mesh(
        np.asarray(jax.devices()[:ring_size]).reshape(1, ring_size, 1), axis_names
    )
    sharded_spec = PartitionSpec(*axis_names)
    replicated_spec = PartitionSpec(None)
    sharded = NamedSharding(mesh, sharded_spec)
    replicated = NamedSharding(mesh, replicated_spec)

    qkv_in = jax.device_put(jnp.swapaxes(qkv_bf16, 0, 1)[None, :, None], sharded)
    wq_in = jax.device_put(wq_bf16, replicated)
    wk_in = jax.device_put(wk_bf16, replicated)
    cos_in = jax.device_put(jnp.swapaxes(cos_bf16, 0, 1)[None, :, None], sharded)
    sin_in = jax.device_put(jnp.swapaxes(sin_bf16, 0, 1)[None, :, None], sharded)

    # shard_len=390, block_q=512, block_kv=384:
    # unpadded_kv=False -> s_pad_kv=768 (full 2*384)
    # unpadded_kv=True  -> s_pad_kv=512 (tail_dma=128 < 384, s_out=512 < 768)
    pinned = {
        "block_q": 512,
        "block_kv": 384,
        "block_kv_compute": 384,
        "block_q_sub": 128,
    }

    outs: dict[bool, np.ndarray] = {}
    for unpadded_kv in (False, True):
        pltpu.reset_tpu_interpret_mode_state()
        fused_fn = jax.jit(
            jax.shard_map(
                functools.partial(
                    ring_prep.ring_prep_attention_sharded,
                    ring_axis="ring",
                    axis_names=axis_names,
                    scale=scale,
                    eps_q=eps,
                    eps_k=eps,
                    head_dim=head_dim,
                    use_fixed_m=True,
                    uniform_fixed_m=True,
                    use_dynamic_c=True,
                    unpadded_kv=unpadded_kv,
                    pinned=pinned,
                    interpret=pltpu.InterpretParams(detect_races=True),
                ),
                mesh=mesh,
                in_specs=(
                    sharded_spec,
                    replicated_spec,
                    replicated_spec,
                    sharded_spec,
                    sharded_spec,
                ),
                out_specs=sharded_spec,
                check_vma=False,
            )
        )
        got = np.asarray(
            fused_fn(qkv_in, wq_in, wk_in, cos_in, sin_in), dtype=np.float32
        )
        assert not (ipc.races is not None and ipc.races.races_found), (
            f"Interpret race (unpadded_kv={unpadded_kv})"
        )
        assert np.all(np.isfinite(got))
        outs[unpadded_kv] = got

    assert np.array_equal(outs[True], outs[False]), (
        f"Expected bit-identical ring_prep output for unpadded_kv=True vs False "
        f"(max_abs={np.max(np.abs(outs[True] - outs[False]))})"
    )
