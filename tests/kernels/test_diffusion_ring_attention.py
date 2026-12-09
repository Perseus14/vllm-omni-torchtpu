# Copyright 2026 The SGLang Authors.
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
#
# Adapted from sglang-torchtpu test/registered/tpu/unit/test_diffusion_ring_attention.py
# (Apache-2.0).
"""Unit, interpret-mode, and on-device tests for TPU Pallas diffusion ring attention."""

import functools
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from vllm_omni_torchtpu.kernels.diffusion_attention import ring_kernel


def _fp32_attention_reference(
    q_bf16: object, k_bf16: object, v_bf16: object, scale: float
) -> np.ndarray:
    qf = np.asarray(q_bf16, dtype=np.float32).transpose(0, 2, 1, 3)
    rep = qf.shape[1] // np.asarray(k_bf16).shape[2]
    kf = np.repeat(np.asarray(k_bf16, dtype=np.float32), rep, axis=2).transpose(
        0, 2, 1, 3
    )
    vf = np.repeat(np.asarray(v_bf16, dtype=np.float32), rep, axis=2).transpose(
        0, 2, 1, 3
    )
    scores = np.matmul(qf, np.swapaxes(kf, -1, -2)) * scale
    scores -= scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=-1, keepdims=True)
    return np.matmul(probs, vf).transpose(0, 2, 1, 3)


def test_tuned_wan22_blocks_match_table() -> None:
    blocks = ring_kernel.Blocks.for_shard(18900, 4, use_fixed_m=True)
    assert (
        blocks.block_q,
        blocks.block_kv,
        blocks.block_kv_compute,
        blocks.block_q_sub,
    ) == (19200, 3328, 3328, 3200)

    online = ring_kernel.Blocks.for_shard(18900, 4, use_fixed_m=False)
    assert (
        online.block_q,
        online.block_kv,
        online.block_kv_compute,
        online.block_q_sub,
    ) == (19200, 2816, 2816, 3840)


def test_untuned_wan22_sweep_shapes_fit_vmem() -> None:
    # All [480p, 720p] x [1..15]s shards at ring=2,4,8 fit 64 MiB VMEM.
    frame_counts = sorted(
        {16 * sec + 1 for sec in range(1, 16)} | {17, 41, 81, 121, 161, 201, 241}
    )
    for ring_size in (2, 4, 8):
        for tokens_per_latent_frame in (390 * 4, 900 * 4):
            for frames in frame_counts:
                latent_frames = (frames - 1) // 4 + 1
                shard_len = (latent_frames * tokens_per_latent_frame) // ring_size
                for use_fixed_m in (True, False):
                    blocks = ring_kernel.Blocks.for_shard(
                        shard_len, ring_size, use_fixed_m=use_fixed_m
                    )
                    q_sub = blocks.block_q_sub or ring_kernel.auto_block_q_sub(
                        blocks.block_q
                    )
                    assert blocks.block_q % q_sub == 0
                    assert q_sub % 128 == 0
                    assert blocks.block_kv % blocks.block_kv_compute == 0
                    ubq, ubkv, ubkvc, uqs = ring_kernel.select_untuned_blocks(
                        shard_len, use_fixed_m=use_fixed_m
                    )
                    if shard_len > 34_000:
                        assert ubq < shard_len
                    single_buf = ring_kernel.is_single_buffered_q(ubq, shard_len)
                    est = ring_kernel.estimate_vmem_bytes(
                        ubq,
                        uqs,
                        ubkv,
                        ubkvc,
                        single_buffered_q=single_buf,
                    )
                    assert est <= ring_kernel.VMEM_LIMIT_BYTES


def test_single_buffered_q_and_head_dim_scaling() -> None:
    assert not ring_kernel.is_single_buffered_q(4608, 4500)
    assert ring_kernel.is_single_buffered_q(5120, 5070)
    assert not ring_kernel.is_single_buffered_q(23040, 45900)
    v64 = ring_kernel.estimate_vmem_bytes(8192, 2048, 2560, head_dim=64)
    v128 = ring_kernel.estimate_vmem_bytes(8192, 2048, 2560, head_dim=128)
    assert v64 < v128
    b64 = ring_kernel.Blocks.for_shard(5070, 4, head_dim=64, use_fixed_m=True)
    assert b64.block_q % (b64.block_q_sub or 128) == 0


def test_constant_row0_and_gate_eligibility() -> None:
    import jax.numpy as jnp

    qn = jnp.array([5.0, 12.0, 10.65], dtype=jnp.float32)
    kn = jnp.array([10.0, 10.0, 10.0], dtype=jnp.float32)
    mk = np.asarray(ring_kernel.ring_fixed_m_operands(qn, kn))
    assert mk.shape == (2, 3)
    np.testing.assert_allclose(mk[0], [106.0, 106.0, 106.0])
    np.testing.assert_allclose(mk[1], [1.0, 0.0, 1.0])


def test_ring4_interpret_multiblock_matches_fp32_reference() -> None:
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
                    "::test_ring4_interpret_multiblock_matches_fp32_reference"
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

    # ring_size=4 separates upstream from downstream; shard_len=310 with
    # bq=256, q_sub=256, bkv=128 exercises 3 KV blocks (_run_full + per-block
    # _reload_own + ragged KV tail), 2 Q passes, n_q == 1 hybrid last body,
    # batch=2, and GQA 4:2 with mixed fixed-m / online heads.
    rng = np.random.default_rng(0)
    ring_size = 4
    shard_len = 310
    batch = 2
    seq_len = ring_size * shard_len
    head_dim = 128
    scale = head_dim**-0.5
    pinned = {
        "block_q": 256,
        "block_kv": 128,
        "block_kv_compute": 128,
        "block_q_sub": 256,
    }

    q_np = rng.standard_normal((batch, seq_len, 4, head_dim), dtype=np.float32)
    q_np[:, :, 3, :] *= 8.0
    k_np = rng.standard_normal((batch, seq_len, 2, head_dim), dtype=np.float32)
    v_np = rng.standard_normal((batch, seq_len, 2, head_dim), dtype=np.float32)

    q_bf16 = jnp.asarray(q_np, dtype=jnp.bfloat16)
    k_bf16 = jnp.asarray(k_np, dtype=jnp.bfloat16)
    v_bf16 = jnp.asarray(v_np, dtype=jnp.bfloat16)
    ref = _fp32_attention_reference(q_bf16, k_bf16, v_bf16, scale)

    axis_names = ("batch", "ring", "uly")
    mesh = Mesh(
        np.asarray(cpu_devices[:ring_size]).reshape(1, ring_size, 1), axis_names
    )
    spec = PartitionSpec(*axis_names)
    sharding = NamedSharding(mesh, spec)

    def _put(x: object, heads: int) -> object:
        reshaped = jnp.swapaxes(
            jnp.asarray(x).reshape(batch, ring_size, shard_len, heads, head_dim), 0, 1
        )
        return jax.device_put(reshaped[None, :, None, :, :, :, :], sharding)

    q_in, k_in, v_in = _put(q_bf16, 4), _put(k_bf16, 2), _put(v_bf16, 2)

    for use_fixed_m in (True, False):
        pltpu.reset_tpu_interpret_mode_state()
        fn = jax.jit(
            jax.shard_map(
                functools.partial(
                    ring_kernel.ring_attention_sharded,
                    ring_axis="ring",
                    axis_names=axis_names,
                    scale=scale,
                    use_fixed_m=use_fixed_m,
                    pinned=pinned,
                    interpret=pltpu.InterpretParams(detect_races=True),
                ),
                mesh=mesh,
                in_specs=(spec, spec, spec),
                out_specs=spec,
                check_vma=False,
            )
        )
        out_sharded = np.asarray(fn(q_in, k_in, v_in), dtype=np.float32)[0, :, 0]
        out = np.swapaxes(out_sharded, 0, 1).reshape(batch, seq_len, 4, head_dim)
        assert not (ipc.races is not None and ipc.races.races_found), (
            f"Interpret detected DMA/semaphore race (use_fixed_m={use_fixed_m})"
        )
        assert np.all(np.isfinite(out))
        rel_l2 = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
        assert rel_l2 < 7e-3


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "ring_size,shard_len,block_kv",
    [
        (2, 390, None),
        # Ring 4 needs 4 TPU devices: the multichip lane runs these rows.
        pytest.param(4, 390, None, marks=pytest.mark.multichip),
        pytest.param(4, 4290, None, marks=pytest.mark.multichip),
        # block_kv=1024 splits each hop into 5 KV blocks with a ragged tail, so
        # the multi-block DMA pipeline (_reload_own, credit semaphores) runs.
        pytest.param(4, 4290, 1024, marks=pytest.mark.multichip),
        # Tuned Wan 2.2 shard: several KV blocks per hop, ragged tail.
        pytest.param(4, 18900, None, marks=pytest.mark.multichip),
    ],
)
def test_sharded_ring_on_device_matches_fp32_reference(
    ring_size: int, shard_len: int, block_kv: int | None
) -> None:
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    if jax.default_backend() != "tpu" or len(jax.devices()) < ring_size:
        pytest.skip(f"Requires TPU with >= {ring_size} TensorCores")

    rng = np.random.default_rng(0)
    seq_len = ring_size * shard_len
    head_dim = 128
    scale = head_dim**-0.5

    q_np = rng.standard_normal((1, seq_len, 4, head_dim), dtype=np.float32)
    # Head 3 exceeds FIXED_M_RING_SAFE_BOUND to exercise hybrid fallback.
    q_np[:, :, 3, :] *= 8.0
    k_np = rng.standard_normal((1, seq_len, 2, head_dim), dtype=np.float32)
    v_np = rng.standard_normal((1, seq_len, 2, head_dim), dtype=np.float32)

    q_bf16 = jnp.asarray(q_np, dtype=jnp.bfloat16)
    k_bf16 = jnp.asarray(k_np, dtype=jnp.bfloat16)
    v_bf16 = jnp.asarray(v_np, dtype=jnp.bfloat16)
    # A full fp32 (seq x seq) score matrix does not fit host memory at 75600
    # rows, so long cases check a fixed sample of query rows.
    rows = (
        np.arange(seq_len)
        if seq_len <= 20_000
        else np.sort(rng.choice(seq_len, size=2048, replace=False))
    )
    ref = _fp32_attention_reference(q_bf16[:, rows], k_bf16, v_bf16, scale)
    pinned = None if block_kv is None else {"block_kv": block_kv}

    axis_names = ("batch", "ring", "uly")
    mesh = Mesh(
        np.asarray(jax.devices()[:ring_size]).reshape(1, ring_size, 1), axis_names
    )
    spec = PartitionSpec(*axis_names)
    sharding = NamedSharding(mesh, spec)

    q_in = jax.device_put(
        q_bf16.reshape(1, ring_size, shard_len, 4, head_dim)[:, :, None, None, :, :, :],
        sharding,
    )
    k_in = jax.device_put(
        k_bf16.reshape(1, ring_size, shard_len, 2, head_dim)[:, :, None, None, :, :, :],
        sharding,
    )
    v_in = jax.device_put(
        v_bf16.reshape(1, ring_size, shard_len, 2, head_dim)[:, :, None, None, :, :, :],
        sharding,
    )

    for use_fixed_m in (True, False):
        fn = jax.jit(
            jax.shard_map(
                functools.partial(
                    ring_kernel.ring_attention_sharded,
                    ring_axis="ring",
                    axis_names=axis_names,
                    scale=scale,
                    use_fixed_m=use_fixed_m,
                    pinned=pinned,
                ),
                mesh=mesh,
                in_specs=(spec, spec, spec),
                out_specs=spec,
                check_vma=False,
            )
        )
        if pinned is not None or shard_len == 18900:
            blocks = ring_kernel.Blocks.for_shard(
                shard_len, ring_size, pinned, use_fixed_m=use_fixed_m
            )
            assert blocks.block_kv < shard_len
        out = np.asarray(fn(q_in, k_in, v_in), dtype=np.float32)[0, :, 0, 0].reshape(
            1, seq_len, 4, head_dim
        )[:, rows]
        assert np.all(np.isfinite(out))
        rel_l2 = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
        assert rel_l2 < 7e-3


@pytest.mark.parametrize("kv_seq_len", [256, 32760, 65536, 75600, 262144, 1_048_576])
def test_dynamic_fixed_m_constants_range(kv_seq_len: int) -> None:
    recenter, safe_bound = ring_kernel.get_fixed_m_constants(kv_seq_len)
    assert recenter > 0.0
    assert safe_bound > 0.0
    assert recenter - 2.0 * safe_bound >= -125.0
    assert math.log2(kv_seq_len) + 8.0 + recenter <= 127.0


def test_dynamic_fixed_m_constants_and_operands() -> None:
    import jax.numpy as jnp

    recenter, safe_bound = ring_kernel.get_fixed_m_constants(75600)
    assert recenter == 102.0
    assert safe_bound == 113.0

    with pytest.raises(ValueError, match="positive"):
        ring_kernel.get_fixed_m_constants(0)
    with pytest.raises(ValueError, match="positive"):
        ring_kernel.get_fixed_m_constants(75600, v_max_bound=0.0)
    with pytest.raises(ValueError, match="No positive fixed-m headroom"):
        ring_kernel.get_fixed_m_constants(1 << 120)
    with pytest.raises(ValueError, match="No positive fixed-m headroom"):
        ring_kernel.get_fixed_m_constants(75600, v_max_bound=2.0**120)

    qn = jnp.array([5.0, 11.2, 11.4], dtype=jnp.float32)
    kn = jnp.array([10.0, 10.0, 10.0], dtype=jnp.float32)
    mk_dyn = np.asarray(
        ring_kernel.ring_fixed_m_operands(
            qn, kn, safe_bound=safe_bound, recenter=recenter
        )
    )
    np.testing.assert_allclose(mk_dyn[0], [113.0, 113.0, 113.0])
    np.testing.assert_allclose(mk_dyn[1], [1.0, 1.0, 0.0])

    mk_default = np.asarray(ring_kernel.ring_fixed_m_operands(qn, kn))
    np.testing.assert_allclose(mk_default[0], [106.0, 106.0, 106.0])
    np.testing.assert_allclose(mk_default[1], [1.0, 0.0, 0.0])


def test_ring4_interpret_uniform_fixed_m_and_dynamic_c() -> None:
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
                    "::test_ring4_interpret_uniform_fixed_m_and_dynamic_c"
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

    rng = np.random.default_rng(7)
    ring_size = 4
    shard_len = 310
    batch = 2
    seq_len = ring_size * shard_len
    head_dim = 128
    scale = head_dim**-0.5

    axis_names = ("batch", "ring", "uly")
    mesh = Mesh(
        np.asarray(cpu_devices[:ring_size]).reshape(1, ring_size, 1), axis_names
    )
    spec = PartitionSpec(*axis_names)
    sharding = NamedSharding(mesh, spec)

    def _put(x: object, heads: int) -> object:
        reshaped = jnp.swapaxes(
            jnp.asarray(x).reshape(batch, ring_size, shard_len, heads, head_dim), 0, 1
        )
        return jax.device_put(reshaped[None, :, None, :, :, :, :], sharding)

    pinned = {
        "block_q": 256,
        "block_kv": 128,
        "block_kv_compute": 128,
        "block_q_sub": 256,
    }
    # Case 1: all heads satisfy dynamic fixed-m -> uniform fast path.
    # Case 2: head 3 scaled 20x -> falls back to hybrid via lax.cond.
    for case_name, q_mult in [
        ("uniform_dynamic_c", 1.0),
        ("lax_cond_hybrid_fallback", 20.0),
    ]:
        q_np = rng.standard_normal((batch, seq_len, 4, head_dim), dtype=np.float32)
        if q_mult != 1.0:
            q_np[:, :, 3, :] *= q_mult
        k_np = rng.standard_normal((batch, seq_len, 2, head_dim), dtype=np.float32)
        v_np = rng.standard_normal((batch, seq_len, 2, head_dim), dtype=np.float32)

        q_bf16 = jnp.asarray(q_np, dtype=jnp.bfloat16)
        k_bf16 = jnp.asarray(k_np, dtype=jnp.bfloat16)
        v_bf16 = jnp.asarray(v_np, dtype=jnp.bfloat16)

        # Verify Case 1 exercises the uniform all-fixed-m path and Case 2
        # exercises the mixed-head lax.cond hybrid fallback path.
        recenter, safe_bound = ring_kernel.get_fixed_m_constants(seq_len)
        q_scaled = (q_bf16 * (scale * ring_kernel.LOG2_E)).astype(q_bf16.dtype)
        qn_max = ring_kernel.max_row_norm_per_head(q_scaled, seq_axis=1)
        kn_max = jnp.repeat(
            ring_kernel.max_row_norm_per_head(k_bf16, seq_axis=1), 2, axis=0
        )
        mk_case = np.asarray(
            ring_kernel.ring_fixed_m_operands(
                qn_max, kn_max, safe_bound=safe_bound, recenter=recenter
            )
        )
        if q_mult == 1.0:
            assert np.all(mk_case[1] > 0.5), (
                f"Expected all-fixed mk[1], got {mk_case[1]}"
            )
        else:
            assert np.any(mk_case[1] > 0.5) and np.any(mk_case[1] < 0.5), (
                f"Expected mixed mk[1] for lax.cond fallback, got {mk_case[1]}"
            )

        ref = _fp32_attention_reference(q_bf16, k_bf16, v_bf16, scale)
        q_in, k_in, v_in = _put(q_bf16, 4), _put(k_bf16, 2), _put(v_bf16, 2)

        pltpu.reset_tpu_interpret_mode_state()
        base_fn = jax.jit(
            jax.shard_map(
                functools.partial(
                    ring_kernel.ring_attention_sharded,
                    ring_axis="ring",
                    axis_names=axis_names,
                    scale=scale,
                    use_fixed_m=True,
                    pinned=pinned,
                    interpret=pltpu.InterpretParams(detect_races=True),
                ),
                mesh=mesh,
                in_specs=(spec, spec, spec),
                out_specs=spec,
                check_vma=False,
            )
        )
        base_sharded = np.asarray(base_fn(q_in, k_in, v_in), dtype=np.float32)[0, :, 0]
        base_out = np.swapaxes(base_sharded, 0, 1).reshape(batch, seq_len, 4, head_dim)

        pltpu.reset_tpu_interpret_mode_state()
        fn = jax.jit(
            jax.shard_map(
                functools.partial(
                    ring_kernel.ring_attention_sharded,
                    ring_axis="ring",
                    axis_names=axis_names,
                    scale=scale,
                    use_fixed_m=True,
                    uniform_fixed_m=True,
                    use_dynamic_c=True,
                    pinned=pinned,
                    interpret=pltpu.InterpretParams(detect_races=True),
                ),
                mesh=mesh,
                in_specs=(spec, spec, spec),
                out_specs=spec,
                check_vma=False,
            )
        )
        out_sharded = np.asarray(fn(q_in, k_in, v_in), dtype=np.float32)[0, :, 0]
        out = np.swapaxes(out_sharded, 0, 1).reshape(batch, seq_len, 4, head_dim)
        assert not (ipc.races is not None and ipc.races.races_found), (
            f"Interpret detected DMA/semaphore race ({case_name})"
        )
        assert np.all(np.isfinite(out)), f"Non-finite output ({case_name})"
        rel_l2_fp32 = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
        base_rel_l2_fp32 = float(np.linalg.norm(base_out - ref) / np.linalg.norm(ref))
        fp32_tol = 7e-3 if q_mult == 1.0 else max(7e-3, base_rel_l2_fp32 + 1e-3)
        assert rel_l2_fp32 <= fp32_tol, (
            f"{case_name}: rel_l2_fp32={rel_l2_fp32:.6f} > {fp32_tol:.6f} "
            f"(base={base_rel_l2_fp32:.6f})"
        )
        rel_l2_base = float(np.linalg.norm(out - base_out) / np.linalg.norm(base_out))
        assert rel_l2_base <= 2e-3, f"{case_name}: rel_l2_base={rel_l2_base:.6f} > 2e-3"


def test_ring_opt_config_and_metadata_helper() -> None:
    code = """
import os
from types import SimpleNamespace
from unittest.mock import patch
from vllm_omni_torchtpu import attention as omni_attn

assert omni_attn._ring_opt_config() == omni_attn._RingOptConfig()
assert omni_attn._ring_opt_suffix(omni_attn._RingOptConfig()) == ""

with patch.dict(
    os.environ,
    {"VLLM_OMNI_RING_UNIFORM": "1", "VLLM_OMNI_RING_DYNAMIC_C": "1"},
):
    cfg = omni_attn._ring_opt_config()
    assert cfg.uniform_fixed_m is True
    assert cfg.use_dynamic_c is True
    assert cfg.per_q_block is False
    assert omni_attn._ring_opt_suffix(cfg) == "_u1_dc1"

with patch.dict(
    os.environ,
    {
        "VLLM_OMNI_RING_UNIFORM": "1",
        "VLLM_OMNI_RING_DYNAMIC_C": "1",
        "VLLM_OMNI_RING_PER_Q_BLOCK": "1",
    },
):
    cfg = omni_attn._ring_opt_config()
    assert cfg.per_q_block is True
    assert omni_attn._ring_opt_suffix(cfg) == "_u1_dc1_pqb1"

with patch.dict(os.environ, {"VLLM_OMNI_RING_PER_Q_BLOCK": "0"}):
    assert omni_attn._ring_opt_config() == omni_attn._RingOptConfig()
    assert omni_attn._ring_opt_suffix(omni_attn._ring_opt_config()) == ""

assert omni_attn._ring_metadata_supported(None) is True
assert omni_attn._ring_metadata_supported(SimpleNamespace(extra={})) is True
assert omni_attn._ring_metadata_supported(SimpleNamespace(attn_mask=object())) is False
assert (
    omni_attn._ring_metadata_supported(
        SimpleNamespace(extra={"kv_cache_dtype": "fp8"})
    )
    is False
)
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"


def test_per_q_block_operands_gate_m_b_v_ok_and_gqa() -> None:
    import jax.numpy as jnp

    recenter, safe_bound = ring_kernel.get_fixed_m_constants(75600)
    assert (recenter, safe_bound) == (102.0, 113.0)

    assert ring_kernel.fixed_m_dtype_is_safe(jnp.bfloat16, recenter) is True
    assert ring_kernel.fixed_m_dtype_is_safe(jnp.float32, recenter) is True
    assert ring_kernel.fixed_m_dtype_is_safe(jnp.float16, recenter) is False

    # GQA 4:2 with 3 Q-blocks per head.
    # Head 0: all eligible (exact boundary on block 2: 113^2 / 10^2 = 127.69).
    # Head 1: single outlier on block 1 (114^2 / 10^2 = 129.96 > 127.69).
    # Head 2: inf / nan on blocks 0, 1 -> rejected, m_B must stay finite.
    # Head 3: all eligible with small norms.
    mk_h_sq = jnp.array([100.0, 100.0], dtype=jnp.float32)
    qn_max_sq = jnp.array(
        [
            [25.0, 100.0, 127.69],
            [25.0, 129.96, 16.0],
            [np.inf, np.nan, 4.0],
            [0.0, 1.0, 9.0],
        ],
        dtype=jnp.float32,
    )
    mk = np.asarray(
        ring_kernel.ring_fixed_m_operands_per_q_block(
            qn_max_sq, mk_h_sq, safe_bound=safe_bound, recenter=recenter, v_ok=True
        )
    )
    assert mk.shape == (2, 4, 3)
    assert np.all(np.isfinite(mk))
    expected_gate = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(mk[1], expected_gate)
    # Precomputed m_B = ceil(sqrt(bound_sq)) - recenter on eligible blocks.
    np.testing.assert_allclose(mk[0, 0], [50.0 - 102.0, 100.0 - 102.0, 113.0 - 102.0])
    np.testing.assert_allclose(mk[0, 1, [0, 2]], [50.0 - 102.0, 40.0 - 102.0])
    np.testing.assert_allclose(mk[0, 2, 2], 20.0 - 102.0)
    np.testing.assert_allclose(mk[0, 3], [0.0 - 102.0, 10.0 - 102.0, 30.0 - 102.0])

    # v_ok=False forces every block onto online softmax with finite m_B.
    mk_vfail = np.asarray(
        ring_kernel.ring_fixed_m_operands_per_q_block(
            qn_max_sq, mk_h_sq, safe_bound=safe_bound, recenter=recenter, v_ok=False
        )
    )
    assert np.all(np.isfinite(mk_vfail))
    np.testing.assert_array_equal(mk_vfail[1], np.zeros((4, 3), dtype=np.float32))

    with pytest.raises(ValueError, match="2D"):
        ring_kernel.ring_fixed_m_operands_per_q_block(
            jnp.ones((4,), dtype=jnp.float32),
            mk_h_sq,
            safe_bound=safe_bound,
            recenter=recenter,
        )
    with pytest.raises(ValueError, match="divisible"):
        ring_kernel.ring_fixed_m_operands_per_q_block(
            qn_max_sq,
            jnp.ones((3,), dtype=jnp.float32),
            safe_bound=safe_bound,
            recenter=recenter,
        )


def test_ring4_interpret_per_q_block_mixed_uniform_and_v_ok() -> None:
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
                    "::test_ring4_interpret_per_q_block_mixed_uniform_and_v_ok"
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

    rng = np.random.default_rng(19)
    ring_size = 4
    shard_len = 310
    batch = 2
    seq_len = ring_size * shard_len
    head_dim = 128
    scale = head_dim**-0.5

    axis_names = ("batch", "ring", "uly")
    mesh = Mesh(
        np.asarray(cpu_devices[:ring_size]).reshape(1, ring_size, 1), axis_names
    )
    spec = PartitionSpec(*axis_names)
    sharding = NamedSharding(mesh, spec)

    def _put(x: object, heads: int) -> object:
        reshaped = jnp.swapaxes(
            jnp.asarray(x).reshape(batch, ring_size, shard_len, heads, head_dim), 0, 1
        )
        return jax.device_put(reshaped[None, :, None, :, :, :, :], sharding)

    # Test both n_q > 1 (block_q=384, q_sub=128 -> 3 Q-blocks in 1 Q-pass)
    # and n_q == 1 (block_q=256, q_sub=256 -> 2 Q-blocks across 2 Q-passes).
    configs = [
        {"block_q": 384, "block_kv": 256, "block_kv_compute": 256, "block_q_sub": 128},
        {"block_q": 256, "block_kv": 128, "block_kv_compute": 128, "block_q_sub": 256},
    ]

    for pinned in configs:
        q_sub = pinned["block_q_sub"]
        s_pad_q = pinned["block_q"] * (
            (shard_len + pinned["block_q"] - 1) // pinned["block_q"]
        )
        recenter, safe_bound = ring_kernel.get_fixed_m_constants(seq_len)

        for case_name in ("uniform_all_fixed", "single_outlier_q_block", "v_ok_false"):
            q_np = rng.standard_normal((batch, seq_len, 4, head_dim), dtype=np.float32)
            k_np = rng.standard_normal((batch, seq_len, 2, head_dim), dtype=np.float32)
            v_np = rng.standard_normal((batch, seq_len, 2, head_dim), dtype=np.float32)
            if case_name == "single_outlier_q_block":
                # Amplify ONLY Q-block 0 of head 3 on shard 0 so other Q-blocks
                # of head 3 (and all other heads/shards) stay on fixed-m.
                q_np[0, :q_sub, 3, :] *= 20.0
            elif case_name == "v_ok_false":
                # Violate |V| <= 256 on shard 2 only -> must fail closed across
                # all ring ranks to online softmax without overflowing.
                v_np[0, 2 * shard_len + 5, 1, 0] = 300.0

            q_bf16 = jnp.asarray(q_np, dtype=jnp.bfloat16)
            k_bf16 = jnp.asarray(k_np, dtype=jnp.bfloat16)
            v_bf16 = jnp.asarray(v_np, dtype=jnp.bfloat16)

            # Verify expected per-(head, Q-block) gate on shard 0.
            q0_scaled = (q_bf16[:, :shard_len] * (scale * ring_kernel.LOG2_E)).astype(
                jnp.bfloat16
            )
            q0_b = ring_kernel._pad_seq(
                jnp.swapaxes(q0_scaled, 1, 2), pinned["block_q"], axis=2
            )
            assert q0_b.shape[2] == s_pad_q
            qn0_sq = ring_kernel.max_row_norm_sq_per_q_block(q0_b, q_sub)
            kn_sq = ring_kernel.max_row_norm_sq_per_head(k_bf16, seq_axis=1)
            v_ok = bool(
                float(jnp.max(jnp.square(v_bf16.astype(jnp.float32))))
                <= ring_kernel.DEFAULT_MAX_V_BOUND**2
            )
            mk0 = np.asarray(
                ring_kernel.ring_fixed_m_operands_per_q_block(
                    qn0_sq, kn_sq, safe_bound=safe_bound, recenter=recenter, v_ok=v_ok
                )
            )
            if case_name == "uniform_all_fixed":
                assert v_ok is True
                assert np.all(mk0[1] > 0.5)
            elif case_name == "single_outlier_q_block":
                assert v_ok is True
                assert mk0[1, 3, 0] < 0.5
                assert np.all(mk0[1, 3, 1:] > 0.5)
                assert np.all(mk0[1, :3, :] > 0.5)
            else:
                assert v_ok is False
                assert np.all(mk0[1] < 0.5)

            ref = _fp32_attention_reference(q_bf16, k_bf16, v_bf16, scale)
            q_in, k_in, v_in = _put(q_bf16, 4), _put(k_bf16, 2), _put(v_bf16, 2)

            pltpu.reset_tpu_interpret_mode_state()
            fn = jax.jit(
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
                        interpret=pltpu.InterpretParams(detect_races=True),
                    ),
                    mesh=mesh,
                    in_specs=(spec, spec, spec),
                    out_specs=spec,
                    check_vma=False,
                )
            )
            out_sharded = np.asarray(fn(q_in, k_in, v_in), dtype=np.float32)[0, :, 0]
            out = np.swapaxes(out_sharded, 0, 1).reshape(batch, seq_len, 4, head_dim)
            assert not (ipc.races is not None and ipc.races.races_found), (
                f"Interpret race (case={case_name}, pinned={pinned})"
            )
            assert np.all(np.isfinite(out)), (
                f"Non-finite output (case={case_name}, pinned={pinned})"
            )
            rel_l2 = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
            assert rel_l2 < 1e-2, (
                f"case={case_name}, pinned={pinned}: rel_l2={rel_l2:.6f}"
            )


def test_inline_tail_blocks_skip_barrier_and_lse_eps(monkeypatch) -> None:
    for env_name in (
        "VLLM_OMNI_RING_INLINE_TAIL",
        "VLLM_OMNI_RING_INLINE_TAIL_BKV",
        "VLLM_OMNI_RING_SKIP_BARRIER",
        "VLLM_OMNI_TPU_ATTN_LSE_EPS",
    ):
        monkeypatch.delenv(env_name, raising=False)

    assert ring_kernel._inline_tail_enabled() is False
    assert ring_kernel._skip_barrier_enabled() is False
    assert ring_kernel._lse_eps() == 1e-20
    default_b = ring_kernel.Blocks.for_shard(18900, 4, use_fixed_m=True)
    assert (
        default_b.block_q,
        default_b.block_kv,
        default_b.block_kv_compute,
        default_b.block_q_sub,
    ) == (19200, 3328, 3328, 3200)

    monkeypatch.setenv("VLLM_OMNI_RING_INLINE_TAIL", "1")
    monkeypatch.setenv("VLLM_OMNI_RING_SKIP_BARRIER", "1")
    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_LSE_EPS", "1e-37")
    assert ring_kernel._inline_tail_enabled() is True
    assert ring_kernel._skip_barrier_enabled() is True
    assert ring_kernel._lse_eps() == 1e-37

    for use_fixed_m in (True, False):
        b = ring_kernel.Blocks.for_shard(18900, 4, use_fixed_m=use_fixed_m)
        assert b == ring_kernel.Blocks(18944, 2304, 2304, 2304, 4736)
        assert b.kv_pad_len(18900) == 18944
        assert (
            ring_kernel.estimate_vmem_bytes(
                b.block_q,
                b.block_q_sub or 128,
                b.block_kv,
                b.block_kv_compute,
                single_buffered_q=True,
            )
            <= ring_kernel._V7X_VMEM_CAP_BYTES
        )

    monkeypatch.setenv("VLLM_OMNI_RING_INLINE_TAIL_BKV", "3072")
    b3072 = ring_kernel.Blocks.for_shard(18900, 4, use_fixed_m=True)
    assert b3072 == ring_kernel.Blocks(18944, 3072, 1536, 1536, 4736)
    assert b3072.kv_pad_len(18900) == 18944
    assert (
        ring_kernel.estimate_vmem_bytes(
            b3072.block_q,
            b3072.block_q_sub or 128,
            b3072.block_kv,
            b3072.block_kv_compute,
            single_buffered_q=True,
        )
        <= ring_kernel._V7X_VMEM_CAP_BYTES
    )

    pinned_256 = ring_kernel.Blocks.for_shard(
        600, 4, pinned={"block_q": 256, "block_kv": 256, "block_q_sub": 256}
    )
    assert pinned_256.kv_pad_len(600) == 640
    assert pinned_256.kv_pad_len(500) == 512
    assert pinned_256.kv_pad_len(512) == 512


def test_lse_eps_sub_1e20_interpret(monkeypatch) -> None:
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    cpu_dev = jax.devices("cpu")[0]
    mesh = Mesh(np.array([cpu_dev]).reshape(1, 1, 1), ("batch", "ring", "uly"))
    spec = PartitionSpec("batch", "ring", "uly")

    q = jnp.ones((1, 128, 1, 128), dtype=jnp.bfloat16) * 0.0
    k = jnp.ones((1, 128, 1, 128), dtype=jnp.bfloat16) * 0.0
    v = jnp.ones((1, 128, 1, 128), dtype=jnp.bfloat16)
    # m_eff = 100.0 - 0.0 = 100.0 => l = 128 * 2^-100 (~1e-28, between 1e-37 and 1e-20).
    mk = jnp.array([[100.0], [1.0]], dtype=jnp.float32)

    def _run_with_eps(eps: str | None) -> np.ndarray:
        if eps is None:
            monkeypatch.delenv("VLLM_OMNI_TPU_ATTN_LSE_EPS", raising=False)
        else:
            monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_LSE_EPS", eps)
        pltpu.reset_tpu_interpret_mode_state()
        fn = jax.jit(
            jax.shard_map(
                lambda q_s, k_s, v_s: ring_kernel.ring_attention_forward(
                    jnp.swapaxes(q_s[0, 0, 0], 1, 2),
                    jnp.swapaxes(k_s[0, 0, 0], 1, 2),
                    jnp.swapaxes(v_s[0, 0, 0], 1, 2),
                    block_q=128,
                    block_kv=128,
                    block_kv_compute=128,
                    block_kv_compute_in=128,
                    q_sub_block=128,
                    q_seq_len=128,
                    kv_seq_len=128,
                    ring_axis="ring",
                    ring_size=1,
                    axis_names=("batch", "ring", "uly"),
                    use_fixed_m=True,
                    uniform_fixed_m=True,
                    mk=mk,
                    fixed_m_recenter=0.0,
                    interpret=pltpu.InterpretParams(detect_races=False),
                )[None, None, None],
                mesh=mesh,
                in_specs=(spec, spec, spec),
                out_specs=spec,
                check_vma=False,
            )
        )
        sh = NamedSharding(mesh, spec)
        out = fn(
            jax.device_put(q[None, None, None], sh),
            jax.device_put(k[None, None, None], sh),
            jax.device_put(v[None, None, None], sh),
        )
        return np.asarray(out, dtype=np.float32)

    default_out = _run_with_eps(None)
    assert float(np.max(np.abs(default_out))) < 1e-6
    exact_out = _run_with_eps("1e-37")
    np.testing.assert_allclose(exact_out, 1.0, rtol=1e-2, atol=1e-2)


def test_ring4_interpret_inline_tail_parity(monkeypatch) -> None:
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
                    "::test_ring4_interpret_inline_tail_parity"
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

    rng = np.random.default_rng(31)
    ring_size = 4
    shard_len = 600
    batch = 1
    seq_len = ring_size * shard_len
    head_dim = 128
    scale = head_dim**-0.5

    axis_names = ("batch", "ring", "uly")
    mesh = Mesh(
        np.asarray(cpu_devices[:ring_size]).reshape(1, ring_size, 1), axis_names
    )
    spec = PartitionSpec(*axis_names)
    sharding = NamedSharding(mesh, spec)

    def _put(x: object, heads: int) -> object:
        reshaped = jnp.swapaxes(
            jnp.asarray(x, jnp.bfloat16).reshape(
                batch, ring_size, shard_len, heads, head_dim
            ),
            0,
            1,
        )
        return jax.device_put(reshaped[None, :, None, :, :, :, :], sharding)

    # block_kv=256 with shard_len=600 yields 2 full blocks (512) + 128-row inline
    # tail (88 valid rows + 40 masked rows) and multi-chunk Q (3 x 128 = 384).
    pinned = {
        "block_q": 384,
        "block_kv": 256,
        "block_kv_compute": 256,
        "block_q_sub": 128,
    }
    k_np = rng.standard_normal((batch, seq_len, 2, head_dim), dtype=np.float32)
    v_np = rng.standard_normal((batch, seq_len, 2, head_dim), dtype=np.float32)
    k_in, v_in = _put(k_np, 2), _put(v_np, 2)

    for mode, q_mult, uniform in [
        ("uniform", 1.0, True),
        ("hybrid", 8.0, False),
    ]:
        q_np = rng.standard_normal((batch, seq_len, 4, head_dim), dtype=np.float32)
        if q_mult != 1.0:
            q_np[:, :, 3, :] *= q_mult
        q_in = _put(q_np, 4)

        monkeypatch.setenv("VLLM_OMNI_RING_INLINE_TAIL", "0")
        monkeypatch.setenv("VLLM_OMNI_RING_SKIP_BARRIER", "0")
        monkeypatch.delenv("VLLM_OMNI_TPU_ATTN_LSE_EPS", raising=False)
        pltpu.reset_tpu_interpret_mode_state()
        base_fn = jax.jit(
            jax.shard_map(
                functools.partial(
                    ring_kernel.ring_attention_sharded,
                    ring_axis="ring",
                    axis_names=axis_names,
                    scale=scale,
                    use_fixed_m=True,
                    uniform_fixed_m=uniform,
                    pinned=pinned,
                    interpret=pltpu.InterpretParams(detect_races=False),
                ),
                mesh=mesh,
                in_specs=(spec, spec, spec),
                out_specs=spec,
                check_vma=False,
            )
        )
        base_out = np.asarray(base_fn(q_in, k_in, v_in), dtype=np.float32)

        monkeypatch.setenv("VLLM_OMNI_RING_INLINE_TAIL", "1")
        monkeypatch.setenv("VLLM_OMNI_RING_SKIP_BARRIER", "1")
        monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_LSE_EPS", "1e-37")
        pltpu.reset_tpu_interpret_mode_state()
        tail_fn = jax.jit(
            jax.shard_map(
                functools.partial(
                    ring_kernel.ring_attention_sharded,
                    ring_axis="ring",
                    axis_names=axis_names,
                    scale=scale,
                    use_fixed_m=True,
                    uniform_fixed_m=uniform,
                    pinned=pinned,
                    interpret=pltpu.InterpretParams(detect_races=True),
                ),
                mesh=mesh,
                in_specs=(spec, spec, spec),
                out_specs=spec,
                check_vma=False,
            )
        )
        tail_out = np.asarray(tail_fn(q_in, k_in, v_in), dtype=np.float32)
        assert not (ipc.races is not None and ipc.races.races_found), (
            f"Interpret detected DMA/semaphore race ({mode})"
        )
        assert np.all(np.isfinite(tail_out))
        rel_l2 = float(np.linalg.norm(tail_out - base_out) / np.linalg.norm(base_out))
        assert rel_l2 < 1e-4, f"{mode}: rel_l2={rel_l2:.3e} >= 1e-4"
