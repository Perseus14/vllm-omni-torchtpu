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
"""CPU Pallas interpret tests for single-pass D-minor wan_norm_adaln kernel."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_omni_torchtpu.kernels import wan_norm_adaln as wan_norm_adaln_kernel
from vllm_omni_torchtpu.kernels.wan_norm_adaln import (
    DEFAULT_NORM_VMEM_LIMIT_BYTES,
    DEFAULT_SCOPED_VMEM_BUDGET_BYTES,
    _choose_tiling,
    _resolve_vmem_limit_bytes,
    wan_layer_norm_adaln,
)


def _ref_layernorm_adaln(
    x: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    *,
    eps: float,
    has_adaln: bool,
    bf16: bool,
) -> np.ndarray:
    x32 = x.astype(np.float32)
    mean = x32.mean(axis=-1, keepdims=True)
    var = np.maximum(((x32 - mean) ** 2).mean(axis=-1, keepdims=True), 0.0)
    ln = (x32 - mean) / np.sqrt(var + eps)
    p1_b = p1.reshape(1, 1, -1) if p1.ndim == 1 else p1
    p2_b = p2.reshape(1, 1, -1) if p2.ndim == 1 else p2
    if p1_b.ndim == 2:
        p1_b = p1_b[:, None, :]
    if p2_b.ndim == 2:
        p2_b = p2_b[:, None, :]
    if has_adaln:
        if bf16:
            ln16 = jnp.asarray(ln, dtype=jnp.bfloat16)
            s16 = jnp.asarray(1.0 + p1_b.astype(np.float32), dtype=jnp.bfloat16)
            sh16 = jnp.asarray(p2_b, dtype=jnp.bfloat16)
            return np.asarray((ln16 * s16 + sh16).astype(jnp.float32))
        return ln * (1.0 + p1_b.astype(np.float32)) + p2_b.astype(np.float32)
    out = ln * p1_b.astype(np.float32) + p2_b.astype(np.float32)
    if bf16:
        return np.asarray(jnp.asarray(out, dtype=jnp.bfloat16), dtype=np.float32)
    return out


@pytest.mark.parametrize("has_adaln", [True, False])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize("seq_len", [16, 70])
def test_wan_layer_norm_adaln_interpret_detect_races(
    has_adaln: bool, dtype: jnp.dtype, seq_len: int
) -> None:
    rng = np.random.default_rng(42)
    batch, dim, eps = 2, 256, 1e-6
    x_np = rng.standard_normal((batch, seq_len, dim), dtype=np.float32)
    p_shape = (batch, 1, dim) if has_adaln else (dim,)
    p1_np = rng.standard_normal(p_shape, dtype=np.float32) * 0.2
    p2_np = rng.standard_normal(p_shape, dtype=np.float32) * 0.2

    x = jnp.asarray(x_np, dtype=dtype)
    p1 = jnp.asarray(p1_np, dtype=dtype)
    p2 = jnp.asarray(p2_np, dtype=dtype)

    out = wan_layer_norm_adaln(
        x,
        p1,
        p2,
        eps=eps,
        has_adaln=has_adaln,
        block_rows=64,
        sub_rows=16,
        chunk_c=128,
        interpret=pltpu.InterpretParams(detect_races=True),
    )
    ref = _ref_layernorm_adaln(
        np.asarray(x, dtype=np.float32),
        np.asarray(p1, dtype=np.float32),
        np.asarray(p2, dtype=np.float32),
        eps=eps,
        has_adaln=has_adaln,
        bf16=(dtype == jnp.bfloat16),
    )
    out_np = np.asarray(out, dtype=np.float32)
    assert out.dtype == dtype
    assert out.shape == (batch, seq_len, dim)
    atol = 2e-2 if dtype == jnp.bfloat16 else 1e-4
    np.testing.assert_allclose(out_np, ref, rtol=1e-2, atol=atol)


def test_wan_layer_norm_adaln_validation_and_tiling() -> None:
    x = jnp.zeros((1, 16, 100), dtype=jnp.bfloat16)
    p = jnp.zeros((100,), dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="D % 128 == 0"):
        wan_layer_norm_adaln(x, p, p, eps=1e-6, has_adaln=False, interpret=True)

    blk, sub, chunk = _choose_tiling(
        seq_len=18900,
        dim=5120,
        itemsize=2,
        block_rows=1024,
        sub_rows=64,
        chunk_c=256,
        vmem_limit_bytes=64 * 1024 * 1024,
    )
    assert blk == 1024
    assert sub == 64
    assert chunk == 256


def _f64_layernorm(x: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    mean = x64.mean(axis=-1, keepdims=True)
    var = x64.var(axis=-1, keepdims=True)
    return (x64 - mean) / np.sqrt(var + eps)


@pytest.mark.parametrize(("dim", "chunk_c"), [(256, 128), (512, 256)])
def test_wan_layer_norm_large_offset_matches_two_pass(dim: int, chunk_c: int) -> None:
    # |mean| / std ~ 6000: an unshifted FP32 E[x^2] - E[x]^2 loses every bit.
    rng = np.random.default_rng(0)
    x_np = (rng.standard_normal((1, 16, dim)) * 0.05 + 300.0).astype(np.float32)
    ones = jnp.ones((dim,), jnp.float32)
    zeros = jnp.zeros((dim,), jnp.float32)
    out = wan_layer_norm_adaln(
        jnp.asarray(x_np),
        ones,
        zeros,
        eps=1e-6,
        has_adaln=False,
        chunk_c=chunk_c,
        interpret=True,
    )
    np.testing.assert_allclose(
        np.asarray(out), _f64_layernorm(x_np, 1e-6), rtol=0, atol=5e-3
    )


@pytest.mark.parametrize("seq_len", [8, 13, 63, 65])
@pytest.mark.parametrize("p_shape", ["d", "1d", "bd", "b1d", "11d"])
def test_wan_adaln_ragged_seq_and_param_layouts(seq_len: int, p_shape: str) -> None:
    rng = np.random.default_rng(seq_len)
    batch, dim, eps = 2, 256, 1e-6
    shape = {
        "d": (dim,),
        "1d": (1, dim),
        "bd": (batch, dim),
        "b1d": (batch, 1, dim),
        "11d": (1, 1, dim),
    }[p_shape]
    x_np = rng.standard_normal((batch, seq_len, dim)).astype(np.float32)
    scale = (rng.standard_normal(shape) * 0.2).astype(np.float32)
    shift = (rng.standard_normal(shape) * 0.2).astype(np.float32)
    out = wan_layer_norm_adaln(
        jnp.asarray(x_np),
        jnp.asarray(scale),
        jnp.asarray(shift),
        eps=eps,
        has_adaln=True,
        block_rows=32,
        sub_rows=16,
        interpret=pltpu.InterpretParams(detect_races=True),
    )
    bshape = (1, 1, dim) if len(shape) == 1 else (shape[0], 1, dim)
    ref = _f64_layernorm(x_np, eps) * (1.0 + scale.reshape(bshape)) + shift.reshape(
        bshape
    )
    np.testing.assert_allclose(np.asarray(out), ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "bad_shape", [(3, 256), (2, 128), (2, 8, 256), (3, 1, 256), (2, 1, 1, 256)]
)
def test_wan_layer_norm_adaln_rejects_bad_param_shapes(
    bad_shape: tuple[int, ...],
) -> None:
    x = jnp.zeros((2, 16, 256), jnp.float32)
    good = jnp.zeros((256,), jnp.float32)
    bad = jnp.zeros(bad_shape, jnp.float32)
    with pytest.raises(ValueError, match="Expected parameter shape"):
        wan_layer_norm_adaln(x, bad, good, eps=1e-6, has_adaln=True, interpret=True)
    with pytest.raises(ValueError, match="Expected parameter shape"):
        wan_layer_norm_adaln(x, good, bad, eps=1e-6, has_adaln=True, interpret=True)


def test_choose_tiling_conservative_and_fp32_clamp() -> None:
    # Default scoped budget (non-validated TPU kinds): 1024 x 5120 BF16
    # windows (40 MiB for 4 buffers) must shrink below 16 MiB.
    blk, sub, chunk = _choose_tiling(
        seq_len=18900,
        dim=5120,
        itemsize=2,
        block_rows=1024,
        sub_rows=64,
        chunk_c=256,
        vmem_limit_bytes=DEFAULT_SCOPED_VMEM_BUDGET_BYTES,
    )
    assert 4 * blk * 5120 * 2 <= DEFAULT_SCOPED_VMEM_BUDGET_BYTES
    assert blk % sub == 0 and blk % 8 == 0 and chunk == 256
    # FP32 at the validated 64 MiB limit also clamps.
    blk, sub, _ = _choose_tiling(
        seq_len=18900,
        dim=5120,
        itemsize=4,
        block_rows=1024,
        sub_rows=64,
        chunk_c=256,
        vmem_limit_bytes=DEFAULT_NORM_VMEM_LIMIT_BYTES,
    )
    assert 4 * blk * 5120 * 4 <= DEFAULT_NORM_VMEM_LIMIT_BYTES
    assert blk % sub == 0


@pytest.mark.parametrize(
    ("kinds", "expected"),
    [
        (["TPU7x", "TPU7x"], DEFAULT_NORM_VMEM_LIMIT_BYTES),
        (["TPU v6 lite"], DEFAULT_NORM_VMEM_LIMIT_BYTES),
        (["TPU v5 lite"], None),
        (["TPU v5p", "TPU7x"], None),
        ([], None),
    ],
)
def test_resolve_vmem_limit_bytes_gating(
    monkeypatch: pytest.MonkeyPatch, kinds: list[str], expected: int | None
) -> None:
    devices = [SimpleNamespace(platform="tpu", device_kind=k) for k in kinds]
    devices.append(SimpleNamespace(platform="cpu", device_kind="cpu"))
    monkeypatch.setattr(wan_norm_adaln_kernel.jax, "devices", lambda: devices)
    assert _resolve_vmem_limit_bytes(None, False) == expected
    assert _resolve_vmem_limit_bytes(None, True) is None
    assert _resolve_vmem_limit_bytes(123, False) == 123


def test_jax_op_entry_points_have_resolvable_type_hints() -> None:
    """torch_tpu ``pallas.jax_op`` resolves type hints at op-build time."""
    import typing

    hints = typing.get_type_hints(wan_norm_adaln_kernel.wan_adaln_jax_op_fn)
    assert hints["x"] is jax.Array
    assert hints["return"] is jax.Array
    assert hints["eps"] is float
