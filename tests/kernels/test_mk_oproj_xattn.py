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
"""CPU & TPU unit tests for Track D (MK-OPROJ-REVA2A and composition guards)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_omni_torchtpu.kernels.megakernels import oproj_xattn as ox


def _on_tpu() -> bool:
    try:
        return any(getattr(d, "platform", "") == "tpu" for d in jax.devices())
    except RuntimeError:
        return False


def test_env_flag_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ox.WAN_MK_OPROJ_XATTN_ENV, raising=False)
    monkeypatch.delenv(ox.WAN_MK_TO_OUT_RES2_ENV, raising=False)
    monkeypatch.delenv(ox.WAN_MK_OPROJ_REVA2A_ENV, raising=False)
    assert not ox.wan_mk_oproj_xattn_enabled()
    assert not ox.wan_mk_to_out_res2_enabled()
    assert not ox.wan_mk_oproj_reva2a_enabled()

    monkeypatch.setenv(ox.WAN_MK_OPROJ_XATTN_ENV, "1")
    assert ox.wan_mk_oproj_xattn_enabled()
    assert not ox.wan_mk_to_out_res2_enabled()

    monkeypatch.setenv(ox.WAN_MK_TO_OUT_RES2_ENV, "1")
    assert ox.wan_mk_to_out_res2_enabled()


def test_get_linear_weight_and_bias_cpu_returns_none() -> None:
    lin_cpu = torch.nn.Linear(5120, 5120, bias=True, dtype=torch.bfloat16)
    assert ox._get_linear_weight_and_bias(lin_cpu) is None


@pytest.mark.skipif(not _on_tpu(), reason="requires TPU device")
def test_get_linear_weight_and_bias_tpu_kn_and_nk() -> None:
    import torch_tpu  # noqa: F401

    dev = torch.device("tpu")
    lin_nk = torch.nn.Linear(5120, 5120, bias=True, dtype=torch.bfloat16, device=dev)
    res_nk = ox._get_linear_weight_and_bias(lin_nk)
    assert res_nk is not None
    w, b, is_kn = res_nk
    assert tuple(w.shape) == (5120, 5120)
    assert tuple(b.shape) == (5120,)
    assert is_kn is False

    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

    lin_kn = torch.nn.Linear(5120, 5120, bias=True, dtype=torch.bfloat16, device=dev)
    setattr(lin_kn, WEIGHT_FLIPPED_ATTR, True)
    res_kn = ox._get_linear_weight_and_bias(lin_kn)
    assert res_kn is not None
    assert res_kn[2] is True


@pytest.mark.skipif(not _on_tpu(), reason="pltpu.emit_pipeline requires TPU")
@pytest.mark.parametrize("weights_kn", [True, False])
def test_to_out_res2_tpu_parity(weights_kn: bool) -> None:
    rng = np.random.default_rng(42 + int(weights_kn))
    seq_len, dim = 256, 512
    attn_out = jnp.asarray(
        (rng.standard_normal((1, seq_len, dim)) * 0.2).astype(np.float32)
    ).astype(jnp.bfloat16)
    w = jnp.asarray(
        (rng.standard_normal((dim, dim)) * (dim ** -0.5)).astype(np.float32)
    ).astype(jnp.bfloat16)
    b = jnp.asarray((rng.standard_normal((dim,)) * 0.02).astype(np.float32)).astype(
        jnp.bfloat16
    )
    x_res = jnp.asarray(
        (rng.standard_normal((1, seq_len, dim)) * 0.5).astype(np.float32)
    ).astype(jnp.bfloat16)

    out = ox.to_out_res2_bshd(
        attn_out,
        w,
        b,
        x_res,
        bm=128,
        weights_kn=weights_kn,
        interpret=False,
    )
    w_kn = w if weights_kn else w.T
    ref = (
        x_res.astype(jnp.float32)
        + attn_out.astype(jnp.float32) @ w_kn.astype(jnp.float32)
        + b.astype(jnp.float32)
    ).astype(jnp.bfloat16)
    diff = np.abs(np.asarray(out, dtype=np.float32) - np.asarray(ref, dtype=np.float32))
    assert float(diff.mean()) < 5e-4
    assert float(diff.max()) < 5e-3


@pytest.mark.skipif(not _on_tpu(), reason="requires TPU runtime")
def test_oproj_reva2a_requires_uly2() -> None:
    out_ring = jnp.zeros((1, 2560, 1024), dtype=jnp.bfloat16)
    w_o = jnp.zeros((5120, 5120), dtype=jnp.bfloat16)
    b_o = jnp.zeros((5120,), dtype=jnp.bfloat16)
    x_res = jnp.zeros((1024, 5120), dtype=jnp.bfloat16)
    gate = jnp.ones((1, 5120), dtype=jnp.float32)
    with pytest.raises(ValueError, match="uly=2"):
        ox.oproj_reva2a_bhsd(out_ring, w_o, b_o, x_res, gate)
