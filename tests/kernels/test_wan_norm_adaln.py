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

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_omni_torchtpu.kernels.wan_norm_adaln import (
    _choose_tiling,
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
