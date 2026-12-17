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
"""CPU interpret-mode tests for the diffusion flash-attention Pallas kernel."""

import math

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from tests.kernels.test_diffusion_flash_attention import _check, _inputs, _reference
from vllm_omni_torchtpu.kernels.diffusion_attention.block_sizes import detect_spec
from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
    flash_attention_bshd,
    residual_flash_attention_bhsd,
    residual_reference_bhsd,
)


@pytest.fixture
def pallas_calls(monkeypatch):
    """Record pl.pallas_call kwargs and run the real kernel in interpret mode."""
    calls: list[dict] = []
    real_pallas_call = pl.pallas_call

    def _wrapper(*args, **kwargs):
        calls.append(dict(kwargs))
        call_kwargs = {k: v for k, v in kwargs.items() if k != "compiler_params"}
        return real_pallas_call(*args, interpret=True, **call_kwargs)

    monkeypatch.setattr(pl, "pallas_call", _wrapper)
    return calls


def test_normalized_kernel_declares_hsd_output_and_vmem_scratch(pallas_calls):
    q, k, v = _inputs(1, 300, 200, 2, 2, 128)
    scale = 1.0 / math.sqrt(128)
    out = flash_attention_bshd(q, k, v, scale=scale, use_fixed_m=False)
    assert out.shape == (1, 300, 2, 128)

    assert len(pallas_calls) == 1
    call = pallas_calls[0]
    out_shapes = [s.shape for s in call["out_shape"]]
    assert out_shapes == [(2, 300, 128)]
    grid_spec = call["grid_spec"]
    bq = grid_spec.out_specs[0].block_shape[1]
    assert [s.block_shape for s in grid_spec.out_specs] == [(None, bq, 128)]
    # >= 2 query blocks, so scratch must be re-initialised per query block.
    assert grid_spec.grid[1] >= 2
    assert list(grid_spec.scratch_shapes) == [
        pltpu.VMEM((8, bq), jnp.float32),
        pltpu.VMEM((8, bq), jnp.float32),
        pltpu.VMEM((128, bq), jnp.float32),
    ]
    params = call["compiler_params"]
    assert params.dimension_semantics == ("parallel", "parallel", "arbitrary")
    assert params.vmem_limit_bytes == detect_spec().vmem_bytes


@pytest.mark.parametrize(
    "batch,q_len,kv_len,heads,kv_heads,head_dim,fixed_m",
    [
        # Column-heads path with a partial query block.
        (1, 300, 200, 2, 2, 128, False),
        # Multi-block fixed-m with GQA and batch > 1.
        (2, 264, 2100, 4, 2, 128, True),
        # Multi-block online softmax.
        (1, 264, 2100, 2, 2, 128, False),
        # Head dim not aligned to the TPU lane width.
        (1, 96, 64, 2, 1, 64, False),
    ],
)
def test_normalized_kernel_matches_reference(
    pallas_calls, batch, q_len, kv_len, heads, kv_heads, head_dim, fixed_m
):
    q, k, v = _inputs(batch, q_len, kv_len, heads, kv_heads, head_dim)
    scale = 1.0 / math.sqrt(head_dim)
    out = flash_attention_bshd(q, k, v, scale=scale, use_fixed_m=fixed_m)
    assert out.dtype == jnp.bfloat16
    assert len(pallas_calls) == 1
    _check(out, _reference(q, k, v, scale))


def test_residual_kernel_keeps_hds_outputs(pallas_calls):
    q, k, v = (jnp.swapaxes(x, 1, 2) for x in _inputs(1, 300, 500, 2, 2, 128, seed=3))
    scale = 1.0 / math.sqrt(128)
    o_un, m, l_sum = residual_flash_attention_bhsd(q, k, v, scale=scale)

    assert len(pallas_calls) == 1
    call = pallas_calls[0]
    assert [s.shape for s in call["out_shape"]] == [
        (2, 128, 300),
        (2, 8, 300),
        (2, 8, 300),
    ]
    grid_spec = call["grid_spec"]
    bq = grid_spec.out_specs[0].block_shape[2]
    assert [s.block_shape for s in grid_spec.out_specs] == [
        (None, 128, bq),
        (None, 8, bq),
        (None, 8, bq),
    ]
    # >= 2 query blocks, so scratch must be re-initialised per query block.
    assert grid_spec.grid[1] >= 2
    assert list(grid_spec.scratch_shapes) == [
        pltpu.VMEM((8, bq), jnp.float32),
        pltpu.VMEM((8, bq), jnp.float32),
        pltpu.VMEM((128, bq), jnp.float32),
    ]

    ref_o_un, ref_m, ref_l_sum = residual_reference_bhsd(q, k, v, scale=scale)
    assert o_un.dtype == m.dtype == l_sum.dtype == jnp.float32
    assert o_un.shape == ref_o_un.shape == (1, 2, 300, 128)
    assert m.shape == ref_m.shape == (1, 2, 300, 1)
    assert l_sum.shape == ref_l_sum.shape == (1, 2, 300, 1)
    np.testing.assert_allclose(np.asarray(m), np.asarray(ref_m), rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(
        np.asarray(l_sum), np.asarray(ref_l_sum), rtol=5e-3, atol=1e-3
    )
    _check(o_un, ref_o_un)
    _check(o_un / l_sum, ref_o_un / ref_l_sum)
