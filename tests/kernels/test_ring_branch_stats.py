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
"""CPU tests for the opt-in ring attention branch counter."""

from __future__ import annotations

import functools
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from vllm_omni_torchtpu import attention, ring_branch_stats
from vllm_omni_torchtpu.patches import ring_attention as ring_patch

_AXES = ("batch", "ring", "uly")
_RING = 4
_SHARD = 310
_HEADS = 4
_HEAD_DIM = 128
_PINNED = {
    "block_q": 256,
    "block_kv": 128,
    "block_kv_compute": 128,
    "block_q_sub": 128,
}


def _rerun_with_cpu_devices(test_name: str) -> bool:
    """Reruns ``test_name`` in a subprocess with 8 CPU devices if needed."""
    import jax

    if len(jax.devices("cpu")) >= _RING:
        return False
    xla_flags = " ".join(
        tok
        for tok in os.environ.get("XLA_FLAGS", "").split()
        if not tok.startswith("--xla_force_host_platform_device_count=")
    )
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": f"{xla_flags} --xla_force_host_platform_device_count=8".strip(),
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--noconftest",
            "-p",
            "no:cacheprovider",
            f"{os.path.abspath(__file__)}::{test_name}",
            "-q",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    return True


def _qkv_inputs(outlier_heads: tuple[int, ...], *, hot_k: bool = True):
    """Random BSHD ring shards; ``outlier_heads`` get Q/K norms over the bound."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    rng = np.random.default_rng(11)
    shape = (1, _RING, 1, 1, _SHARD, _HEADS, _HEAD_DIM)
    q = rng.standard_normal(shape).astype(np.float32)
    k = rng.standard_normal(shape).astype(np.float32)
    v = rng.standard_normal(shape).astype(np.float32)
    for head in outlier_heads:
        # One hot Q row on ring rank 2 and one hot K row on ring rank 1: the
        # bound must use ring-global norms for every rank to see the outlier.
        q[0, 2, 0, 0, 5, head, :] *= 40.0
        if hot_k:
            k[0, 1, 0, 0, 9, head, :] *= 40.0
    mesh = Mesh(np.asarray(jax.devices("cpu")[:_RING]).reshape(1, _RING, 1), _AXES)
    sharding = NamedSharding(mesh, PartitionSpec(*_AXES))
    arrays = tuple(
        jax.device_put(jnp.asarray(x, dtype=jnp.bfloat16), sharding) for x in (q, k, v)
    )
    return mesh, arrays


def _ring_fn(mesh, *, return_stats: bool, per_q_block: bool = False):
    import jax
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import PartitionSpec

    from vllm_omni_torchtpu.kernels.diffusion_attention import ring_kernel

    spec = PartitionSpec(*_AXES)
    kwargs = {
        "ring_axis": "ring",
        "axis_names": _AXES,
        "scale": _HEAD_DIM**-0.5,
        "use_fixed_m": True,
        "uniform_fixed_m": True,
        "use_dynamic_c": True,
        "per_q_block": per_q_block,
        "pinned": _PINNED,
        "interpret": pltpu.InterpretParams(detect_races=False),
    }
    if return_stats:
        kwargs["return_stats"] = True
    return jax.shard_map(
        functools.partial(ring_kernel.ring_attention_sharded, **kwargs),
        mesh=mesh,
        in_specs=(spec, spec, spec),
        out_specs=(spec, spec) if return_stats else spec,
        check_vma=False,
    )


def _bits(x) -> np.ndarray:
    return np.asarray(x).view(np.uint16)


@pytest.mark.parametrize(
    "outlier_heads,per_q_block",
    [((), False), ((2,), False), ((0, 3), False), ((2,), True)],
)
def test_stats_match_known_outlier_heads_and_output_is_bit_identical(
    request, outlier_heads: tuple[int, ...], per_q_block: bool
) -> None:
    # request.node.name carries the parametrization, so the subprocess runs
    # only this case.
    if _rerun_with_cpu_devices(request.node.name):
        return
    import jax
    from jax.experimental.pallas import tpu as pltpu

    from vllm_omni_torchtpu.kernels.diffusion_attention import ring_kernel

    # Per-Q-block: only Q is hot, so exactly one (head, Q-block) entry fails.
    mesh, (q, k, v) = _qkv_inputs(outlier_heads, hot_k=not per_q_block)

    pltpu.reset_tpu_interpret_mode_state()
    plain = jax.jit(_ring_fn(mesh, return_stats=False, per_q_block=per_q_block))(
        q, k, v
    )
    pltpu.reset_tpu_interpret_mode_state()
    out, stats = jax.jit(_ring_fn(mesh, return_stats=True, per_q_block=per_q_block))(
        q, k, v
    )

    # Stats ON does not change one bit of the attention output.
    assert out.shape == plain.shape
    assert np.array_equal(_bits(out), _bits(plain))

    stats_np = np.asarray(stats)
    assert stats_np.shape == (1, _RING, 1, len(ring_kernel.RING_BRANCH_STATS_FIELDS))
    assert stats_np.dtype == np.int32
    rows = stats_np.reshape(_RING, -1)
    for rank, (uniform, fail_heads, num_heads, fail_entries, num_entries) in enumerate(
        rows.tolist()
    ):
        # Predicate and failing-head count are ring-global: same on every rank.
        assert uniform == (0 if outlier_heads else 1), rank
        assert fail_heads == len(outlier_heads), rank
        assert num_heads == _HEADS, rank
        if not per_q_block:
            assert fail_entries == fail_heads, rank
            assert num_entries == _HEADS, rank
    if per_q_block:
        # (head, Q-block) entries are rank-local: only the Q block holding the
        # hot Q row (ring rank 2, row 5 -> Q-block 0) fails.
        num_q_blocks = rows[0, 4] // _HEADS
        assert num_q_blocks == 4  # 310 rows padded to 512 = 4 x block_q_sub
        assert rows[:, 4].tolist() == [_HEADS * num_q_blocks] * _RING
        assert rows[:, 3].tolist() == [0, 0, 1, 0]


def test_flag_off_traces_the_same_graph_as_before() -> None:
    if _rerun_with_cpu_devices("test_flag_off_traces_the_same_graph_as_before"):
        return
    import jax

    mesh, (q, k, v) = _qkv_inputs((2,))

    def _hlo(fn) -> str:
        return jax.jit(fn).lower(q, k, v).as_text()

    off = _hlo(_ring_fn(mesh, return_stats=False))
    # Deterministic lowering, so text equality is a meaningful check ...
    assert off == _hlo(_ring_fn(mesh, return_stats=False))
    # ... and the stats variant is a different program with a second result.
    on = _hlo(_ring_fn(mesh, return_stats=True))
    assert on != off
    assert "tensor<1x4x1x5xi32>" not in off
    assert "tensor<1x4x1x5xi32>" in on


def test_ring_branch_stats_vector() -> None:
    import jax.numpy as jnp

    from vllm_omni_torchtpu.kernels.diffusion_attention import ring_kernel

    mk = jnp.asarray([[3.0, 3.0, 3.0, 3.0], [1.0, 0.0, 1.0, 0.0]], jnp.float32)
    pred = jnp.all(mk[1] > 0.5)
    got = np.asarray(ring_kernel.ring_branch_stats(mk, pred, lead=3))
    assert got.shape == (1, 1, 1, 5)
    assert got.reshape(-1).tolist() == [0, 2, 4, 2, 4]

    ok = jnp.ones((2, 4), jnp.float32)
    got = np.asarray(ring_kernel.ring_branch_stats(ok, jnp.all(ok[1] > 0.5)))
    assert got.tolist() == [1, 0, 4, 0, 4]

    # per-Q-block: mk[1] is (heads, q_blocks); head_ok carries the ring-global
    # head verdict the predicate is built from.
    mk3 = jnp.zeros((2, 3, 4), jnp.float32).at[1].set(1.0).at[1, 1, 2].set(0.0)
    head_ok = jnp.asarray([True, False, False])
    got = np.asarray(
        ring_kernel.ring_branch_stats(mk3, jnp.asarray(False), head_ok=head_ok)
    )
    assert got.tolist() == [0, 2, 3, 1, 12]
    got = np.asarray(ring_kernel.ring_branch_stats(mk3, jnp.asarray(False)))
    assert got.tolist() == [0, 1, 3, 1, 12]

    # No fixed-m (no mk) and no traced cond.
    assert np.asarray(ring_kernel.ring_branch_stats(None, None)).tolist() == [0] * 5


def test_env_flag_default_off_keeps_op_names(monkeypatch) -> None:
    monkeypatch.delenv(ring_branch_stats.ENV, raising=False)
    assert ring_branch_stats.enabled() is False
    cfg = attention._ring_opt_config()
    assert cfg.branch_stats is False
    assert attention._ring_opt_suffix(attention._RingOptConfig()) == ""
    assert (
        attention._ring_opt_suffix(
            attention._RingOptConfig(uniform_fixed_m=True, use_dynamic_c=True)
        )
        == "_u1_dc1"
    )
    assert ring_branch_stats.apply_ring_branch_stats_patch() is False

    monkeypatch.setenv(ring_branch_stats.ENV, "1")
    assert attention._ring_opt_config().branch_stats is True
    assert (
        attention._ring_opt_suffix(
            attention._RingOptConfig(
                uniform_fixed_m=True, use_dynamic_c=True, branch_stats=True
            )
        )
        == "_u1_dc1_bs1"
    )


@pytest.mark.parametrize("branch_stats", [False, True])
def test_ops_build_with_and_without_stats(monkeypatch, branch_stats: bool) -> None:
    import jax
    from jax.sharding import Mesh
    from torch_tpu._internal import pallas

    mesh = Mesh(np.array(jax.devices("cpu")[:1]).reshape(1, 1, 1), _AXES)
    monkeypatch.setattr(pallas, "get_pallas_mesh", lambda axis_names, mesh_shape: mesh)
    cfg = attention._RingOptConfig(
        uniform_fixed_m=True, use_dynamic_c=True, branch_stats=branch_stats
    )
    num_returns = 2 if branch_stats else 1

    ring_patch._pallas_ring_prep_attention_op.cache_clear()
    prep_op = ring_patch._pallas_ring_prep_attention_op(
        1, 1, 1, 128**-0.5, 1e-6, 1e-6, True, cfg
    )
    assert len(prep_op._opoverload._schema.returns) == num_returns
    ring_patch._pallas_ring_prep_attention_op.cache_clear()

    attention._build_pallas_ring_attention_op.cache_clear()
    ring_op = attention._build_pallas_ring_attention_op(
        1, 1, 1, False, 128**-0.5, True, cfg
    )
    assert len(ring_op._opoverload._schema.returns) == num_returns
    attention._build_pallas_ring_attention_op.cache_clear()


def _row(uniform: int, fail_heads: int, fail_entries: int | None = None) -> list[int]:
    entries = fail_heads if fail_entries is None else fail_entries
    return [uniform, fail_heads, 40, entries, 40]


def test_recorder_attributes_and_reads_once(monkeypatch, tmp_path) -> None:
    ring_branch_stats.reset()
    monkeypatch.setenv(ring_branch_stats.DIR_ENV, str(tmp_path))
    monkeypatch.setenv("VLLM_OMNI_RING_UNIFORM", "1")
    monkeypatch.setenv("VLLM_OMNI_RING_PER_Q_BLOCK", "0")
    reads: list[int] = []
    orig_read = ring_branch_stats._read

    def _counting_read(tensors, acc=None):
        reads.append(len(tensors) + (0 if acc is None else int(acc.shape[0])))
        return orig_read(tensors, acc=acc)

    monkeypatch.setattr(ring_branch_stats, "_read", _counting_read)

    # A call before any request is counted, not kept.
    ring_branch_stats.record(torch.tensor(_row(1, 0), dtype=torch.int32))

    ring_branch_stats.begin_request()
    plan = [
        (0, "high", [_row(1, 0), _row(0, 3), _row(0, 1)]),
        (1, "high", [_row(1, 0), _row(1, 0), _row(0, 1)]),
        (2, "low", [_row(1, 0), _row(1, 0), _row(1, 0)]),
    ]
    for step, expert, rows in plan:
        ring_branch_stats.set_step(step)
        ring_branch_stats.begin_forward(expert, "positive", 3)
        for row in rows:
            ring_branch_stats.record(
                torch.tensor(row, dtype=torch.int32).reshape(1, 1, 1, 5)
            )
        ring_branch_stats.end_forward()
        assert reads == []  # nothing is read inside the denoising loop
    text = ring_branch_stats.end_request()
    assert reads == [9]

    assert text is not None and text.startswith(ring_branch_stats.LOG_PREFIX)
    assert " " not in text
    line = json.loads(text[len(ring_branch_stats.LOG_PREFIX) :])
    assert line["req_seq"] == 1
    assert line["calls"] == 9 and line["uniform"] == 6 and line["fallback"] == 3
    assert line["by_expert"] == {
        "high": {"calls": 6, "fallback": 3, "fail_heads": 5, "fail_entries": 5},
        "low": {"calls": 3, "fallback": 0, "fail_heads": 0, "fail_entries": 0},
    }
    assert line["by_block"] == {
        "calls": [3, 3, 3],
        "fallback": [0, 1, 2],
        "fail_heads": [0, 3, 2],
    }
    assert line["fail_heads_hist"] == {"0": 6, "1": 2, "3": 1}
    assert [s["step"] for s in line["per_step"]] == [0, 1, 2]
    assert line["per_step"][0] == {
        "step": 0,
        "expert": "high",
        "cfg": "positive",
        "calls": 3,
        "fallback": 2,
        "u": "100",
        "fh": [0, 3, 1],
    }
    assert line["attribution"] == "ok"
    assert line["calls_outside_request"] == 0
    assert line["num_heads"] == [40]

    # A forward that saw a different number of calls than blocks is flagged.
    ring_branch_stats.begin_request()
    ring_branch_stats.set_step(0)
    ring_branch_stats.begin_forward("high", None, 2)
    ring_branch_stats.record(torch.tensor(_row(1, 0), dtype=torch.int32))
    line = json.loads(ring_branch_stats.end_request()[len("RING_BRANCH_STATS_JSON=") :])
    assert line["req_seq"] == 2 and line["attribution"] == "incomplete"
    (sink,) = tmp_path.iterdir()
    assert [json.loads(x)["req_seq"] for x in sink.read_text().splitlines()] == [1, 2]
    ring_branch_stats.reset()


def test_pipeline_patch_wraps_wan_and_flushes_per_diffuse(monkeypatch) -> None:
    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline

    ring_branch_stats.reset()
    events: list[str] = []

    class _Model:
        blocks = (object(), object())

    def _diffuse(self, steps):
        for i in range(steps):
            self.record_denoise_step(i, None)
            self.predict_noise(current_model=self.transformer_2 if i else None)
        return "latents"

    def _record_denoise_step(self, step_idx, *args, **kwargs):
        events.append(f"step{step_idx}")

    def _predict_noise(self, current_model=None, **kwargs):
        for _ in range(2):
            ring_branch_stats.record(torch.tensor(_row(0, 1), dtype=torch.int32))
        return "noise"

    monkeypatch.setattr(Wan22Pipeline, "diffuse", _diffuse)
    monkeypatch.setattr(Wan22Pipeline, "record_denoise_step", _record_denoise_step)
    monkeypatch.setattr(Wan22Pipeline, "predict_noise", _predict_noise)

    monkeypatch.delenv(ring_branch_stats.ENV, raising=False)
    assert ring_branch_stats.apply_ring_branch_stats_patch() is False
    assert Wan22Pipeline.diffuse is _diffuse

    monkeypatch.setenv(ring_branch_stats.ENV, "1")
    assert ring_branch_stats.apply_ring_branch_stats_patch() is True
    assert ring_branch_stats.apply_ring_branch_stats_patch() is False  # idempotent

    emitted: list[str] = []
    orig_end = ring_branch_stats.end_request

    def _end():
        text = orig_end()
        emitted.append(text)
        return text

    monkeypatch.setattr(ring_branch_stats, "end_request", _end)

    pipe = Wan22Pipeline.__new__(Wan22Pipeline)
    object.__setattr__(pipe, "transformer", _Model())
    object.__setattr__(pipe, "transformer_2", _Model())
    pipe.transformer.cfg_branch = "negative"
    assert Wan22Pipeline.diffuse(pipe, 2) == "latents"
    assert events == ["step0", "step1"]
    assert len(emitted) == 1
    line = json.loads(emitted[0][len(ring_branch_stats.LOG_PREFIX) :])
    assert line["calls"] == 4 and line["fallback"] == 4
    assert [(s["step"], s["expert"], s["cfg"]) for s in line["per_step"]] == [
        (0, "high", "negative"),
        (1, "low", "negative"),
    ]
    assert line["attribution"] == "ok"
    ring_branch_stats.reset()
