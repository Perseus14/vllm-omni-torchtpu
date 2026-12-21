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
"""CPU trace tests for the diffusion flash-attention Pallas kernel."""

import math

import jax
import jax.numpy as jnp
import pytest

from vllm_omni_torchtpu.kernels.diffusion_attention import block_sizes as bs
from vllm_omni_torchtpu.kernels.diffusion_attention import kernel as kernel_mod


def _count_muls(jaxpr, *, inside_pallas: bool = False) -> tuple[int, int]:
    """Return ``(outer_muls, inner_pallas_muls)`` recursively across nested jaxprs."""
    outer = 0
    inner = 0
    for eqn in jaxpr.eqns:
        is_pallas = eqn.primitive.name == "pallas_call"
        if eqn.primitive.name == "mul":
            if inside_pallas:
                inner += 1
            else:
                outer += 1
        for param in eqn.params.values():
            items = param if isinstance(param, (list, tuple)) else (param,)
            for sub in items:
                sub_jaxpr = getattr(sub, "jaxpr", sub)
                if hasattr(sub_jaxpr, "eqns"):
                    sub_outer, sub_inner = _count_muls(
                        sub_jaxpr, inside_pallas=inside_pallas or is_pallas
                    )
                    outer += sub_outer
                    inner += sub_inner
    return outer, inner


@pytest.mark.parametrize("fixed_m", [True, False])
def test_unit_score_scale_drops_score_multiplies(fixed_m):
    """scale=1/LOG2_E yields score_scale == 1.0 and drops score multiplies."""
    log2_e = kernel_mod.LOG2_E
    assert (1.0 / log2_e) * log2_e == 1.0

    # One full KV block plus a 252-token partial tail on any TPU generation:
    # exercises fixed-m outer q scaling, main body (fixed + online), and the
    # last-block online scan + partial tail body inside pallas_call.
    kv_len = bs.detect_spec().safe_kv_block + 252
    q = jnp.zeros((1, 600, 2, 128), jnp.bfloat16)
    kv = jnp.zeros((1, kv_len, 2, 128), jnp.bfloat16)

    def _trace_muls(scale: float) -> tuple[int, int]:
        closed = jax.make_jaxpr(
            lambda q_, k_, v_: kernel_mod.flash_attention_bshd(
                q_, k_, v_, scale=scale, use_fixed_m=fixed_m
            )
        )(q, kv, kv)
        return _count_muls(closed.jaxpr)

    outer_unit, inner_unit = _trace_muls(1.0 / log2_e)
    outer_plain, inner_plain = _trace_muls(1.0 / math.sqrt(128))
    # Outer: q * score_scale before fixed_m_operands (1 when fixed_m else 0).
    # Inner pallas_call: body_fixed (if fixed_m), body_online/body, last_body
    # 0-trip scan, and last_compute_body partial tail (4 when fixed_m else 3).
    assert outer_plain - outer_unit == (1 if fixed_m else 0), (
        outer_plain,
        outer_unit,
    )
    assert inner_plain - inner_unit == (4 if fixed_m else 3), (
        inner_plain,
        inner_unit,
    )
    assert kernel_mod._unit_score_scale(1.0) is True
    assert kernel_mod._unit_score_scale((1.0 / math.sqrt(128)) * log2_e) is False
    assert kernel_mod._unit_score_scale(1.0 + 1e-7) is False
