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
"""CPU unit and Pallas interpret-mode tests for ``wan_opt.xattn_dedup``."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_omni_torchtpu import wan_opt
from vllm_omni_torchtpu.wan_opt import xattn_dedup


@pytest.fixture
def clean_xattn_dedup(monkeypatch: pytest.MonkeyPatch):
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanCrossAttention,
        WanTransformer3DModel,
    )

    orig_model = getattr(
        WanTransformer3DModel,
        xattn_dedup._XATTN_DEDUP_MODEL_ORIG,
        WanTransformer3DModel.forward,
    )
    orig_attn = getattr(
        WanCrossAttention,
        xattn_dedup._XATTN_DEDUP_ATTN_ORIG,
        WanCrossAttention.forward,
    )
    monkeypatch.setattr(WanTransformer3DModel, "forward", orig_model)
    monkeypatch.setattr(WanCrossAttention, "forward", orig_attn)
    for cls, attr in (
        (WanTransformer3DModel, xattn_dedup._XATTN_DEDUP_MODEL_ORIG),
        (WanCrossAttention, xattn_dedup._XATTN_DEDUP_ATTN_ORIG),
    ):
        if hasattr(cls, attr):
            monkeypatch.delattr(cls, attr)
    xattn_dedup._ENC_CACHE.clear()
    yield
    monkeypatch.setattr(WanTransformer3DModel, "forward", orig_model)
    monkeypatch.setattr(WanCrossAttention, "forward", orig_attn)
    xattn_dedup._ENC_CACHE.clear()


def test_registry_and_apply_gated_idempotent(
    clean_xattn_dedup: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_xattn_dedup
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanCrossAttention,
        WanTransformer3DModel,
    )

    patch_names = [name for name, _, _ in wan_opt._WORKER_PATCHES]
    assert "xattn_dedup" in patch_names

    model_calls: list[object] = []
    attn_calls: list[object] = []

    def _sentinel_model(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        encoder_hidden_states_image=None,
        intermediate_tensors=None,
        return_dict=True,
        attention_kwargs=None,
    ):
        del self, timestep, encoder_hidden_states_image
        del intermediate_tensors, return_dict, attention_kwargs
        model_calls.append(encoder_hidden_states)
        return hidden_states

    def _sentinel_attn(self, hidden_states, encoder_hidden_states, attn_metadata=None):
        del self, encoder_hidden_states, attn_metadata
        attn_calls.append(hidden_states)
        return hidden_states

    monkeypatch.setattr(WanTransformer3DModel, "forward", _sentinel_model)
    monkeypatch.setattr(WanCrossAttention, "forward", _sentinel_attn)

    monkeypatch.delenv(xattn_dedup.ENV, raising=False)
    assert xattn_dedup.apply() is False
    assert WanTransformer3DModel.forward is _sentinel_model
    assert WanCrossAttention.forward is _sentinel_attn

    monkeypatch.setenv(xattn_dedup.ENV, "0")
    assert xattn_dedup.apply() is False

    monkeypatch.setenv(xattn_dedup.ENV, "1")
    assert xattn_dedup.apply() is True
    patched_model = WanTransformer3DModel.forward
    patched_attn = WanCrossAttention.forward
    assert getattr(patched_model, xattn_dedup._XATTN_DEDUP_MODEL_PATCHED, False)
    assert getattr(patched_attn, xattn_dedup._XATTN_DEDUP_ATTN_PATCHED, False)
    assert xattn_dedup.apply() is False

    hs = torch.zeros(1, 16, 128, dtype=torch.bfloat16)
    enc = torch.zeros(1, 512, 64, dtype=torch.bfloat16)
    ts = torch.zeros(1, dtype=torch.long)
    assert patched_model(SimpleNamespace(blocks=()), hs, ts, enc) is hs
    assert patched_attn(SimpleNamespace(), hs, enc, None) is hs
    assert len(model_calls) == 1
    assert len(attn_calls) == 1


def test_detect_pad_bucket_and_bias_math() -> None:
    enc_zero = torch.zeros(1, 512, 32, dtype=torch.bfloat16)
    assert xattn_dedup.detect_trailing_pad_real_len(enc_zero) == 0
    assert xattn_dedup.select_bucket_len(0, 512) == 128

    bias0 = xattn_dedup.build_dedup_kv_bias(0, 512, 128, device=torch.device("cpu"))
    assert bias0.shape == (1, 128, 128)
    assert bias0.dtype == torch.float32
    assert float(bias0[0, 0, 0]) == pytest.approx(math.log2(512.0))
    assert float(bias0[0, 1, 0]) == pytest.approx(xattn_dedup._MASK_VALUE)

    enc_45 = torch.zeros(1, 512, 32, dtype=torch.bfloat16)
    enc_45[:, :45, :] = 1.0
    assert xattn_dedup.detect_trailing_pad_real_len(enc_45) == 45
    assert xattn_dedup.select_bucket_len(45, 512) == 128

    bias45 = xattn_dedup.build_dedup_kv_bias(45, 512, 128, device=torch.device("cpu"))
    assert torch.all(bias45[0, :45, :] == 0.0)
    assert float(bias45[0, 45, 0]) == pytest.approx(math.log2(467.0))
    assert torch.all(bias45[0, 46:, :] == xattn_dedup._MASK_VALUE)

    assert xattn_dedup.select_bucket_len(127, 512) == 128
    assert xattn_dedup.select_bucket_len(128, 512) == 256
    assert xattn_dedup.select_bucket_len(255, 512) == 256
    assert xattn_dedup.select_bucket_len(256, 512) is None
    assert xattn_dedup.select_bucket_len(300, 512) is None
    assert xattn_dedup.select_bucket_len(512, 512) is None


def test_long_prompt_300_tokens_falls_back_to_stock(
    clean_xattn_dedup: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_xattn_dedup
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanCrossAttention,
        WanTransformer3DModel,
    )

    seen_model_enc: list[torch.Tensor] = []
    seen_attn_bias: list[torch.Tensor | None] = []

    def _stock_model(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        encoder_hidden_states_image=None,
        intermediate_tensors=None,
        return_dict=True,
        attention_kwargs=None,
    ):
        del timestep, encoder_hidden_states_image
        del intermediate_tensors, return_dict, attention_kwargs
        seen_model_enc.append(encoder_hidden_states)
        for blk in self.blocks:
            _ = WanCrossAttention.forward(
                blk.attn2, hidden_states, encoder_hidden_states
            )
        return hidden_states

    def _stock_attn(self, hidden_states, encoder_hidden_states, attn_metadata=None):
        del self, encoder_hidden_states, attn_metadata
        seen_attn_bias.append(xattn_dedup._ACTIVE_KV_BIAS.get())
        return hidden_states

    monkeypatch.setattr(WanTransformer3DModel, "forward", _stock_model)
    monkeypatch.setattr(WanCrossAttention, "forward", _stock_attn)
    monkeypatch.setenv(xattn_dedup.ENV, "1")
    assert xattn_dedup.apply() is True

    # Bypass CPU device guard only to exercise the 300-token bucket fallback path.
    monkeypatch.setattr(xattn_dedup, "_is_model_dedup_eligible", lambda *a: True)

    enc_300 = torch.zeros(1, 512, 32, dtype=torch.bfloat16)
    enc_300[:, :300, :] = 1.5
    hs = torch.zeros(1, 16, 4, 8, 8, dtype=torch.bfloat16)
    ts = torch.zeros(1, dtype=torch.long)
    blk = SimpleNamespace(attn2=SimpleNamespace())
    model = SimpleNamespace(blocks=[blk])

    _ = WanTransformer3DModel.forward(model, hs, ts, enc_300)
    assert len(seen_model_enc) == 1
    assert seen_model_enc[0] is enc_300
    assert seen_model_enc[0].shape == (1, 512, 32)
    assert seen_attn_bias == [None]


def test_enc_cache_hit_and_version_invalidation(
    clean_xattn_dedup: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_xattn_dedup
    calls = 0
    orig_detect = xattn_dedup.detect_trailing_pad_real_len

    def _counting_detect(t: torch.Tensor) -> int:
        nonlocal calls
        calls += 1
        return orig_detect(t)

    monkeypatch.setattr(xattn_dedup, "detect_trailing_pad_real_len", _counting_detect)

    enc = torch.zeros(1, 512, 16, dtype=torch.bfloat16)
    enc[:, :30, :] = 2.0
    first = xattn_dedup._get_cached_dedup(enc)
    assert first is not None
    assert first[0].shape == (1, 128, 16)
    assert first[1].shape == (1, 128, 128)
    for _ in range(4):
        again = xattn_dedup._get_cached_dedup(enc)
        assert again is first
    assert calls == 1

    # In-place mutation bumps _version and invalidates the cached result.
    enc[:, 30:140, :].fill_(3.0)
    updated = xattn_dedup._get_cached_dedup(enc)
    assert updated is not None
    assert updated[0].shape == (1, 256, 16)
    assert calls == 2


def test_eligibility_guards_and_op_registration() -> None:
    hs = torch.zeros(1, 16, 128, dtype=torch.bfloat16)
    enc = torch.zeros(1, 128, 128, dtype=torch.bfloat16)
    attn_ok = SimpleNamespace(
        add_k_proj=None,
        head_dim=128,
        num_heads=4,
        attn=SimpleNamespace(use_ring=False, causal=False),
    )
    # CPU device must reject.
    assert xattn_dedup._is_cross_attn_eligible(attn_ok, hs, enc, None) is False

    # TPU-like checks: verify model/attn guards via grad and structural fields.
    tpu_dev = SimpleNamespace(type="tpu")
    hs_5d_tpu = SimpleNamespace(
        device=tpu_dev, dtype=torch.bfloat16, ndim=5, shape=(1, 16, 21, 90, 160)
    )
    hs_3d_tpu = SimpleNamespace(
        device=tpu_dev, dtype=torch.bfloat16, ndim=3, shape=(1, 16, 128)
    )
    enc_512_tpu = SimpleNamespace(
        device=tpu_dev, dtype=torch.bfloat16, ndim=3, shape=(1, 512, 4096)
    )
    model_ok = SimpleNamespace(blocks=[SimpleNamespace(attn2=attn_ok)])
    with torch.no_grad():
        assert (
            xattn_dedup._is_model_dedup_eligible(model_ok, hs_5d_tpu, enc_512_tpu, None)
            is True
        )
        assert (
            xattn_dedup._is_model_dedup_eligible(model_ok, hs_3d_tpu, enc_512_tpu, None)
            is False
        )

    with torch.enable_grad():
        assert xattn_dedup._is_cross_attn_eligible(attn_ok, hs, enc, None) is False
        assert (
            xattn_dedup._is_model_dedup_eligible(model_ok, hs_5d_tpu, enc_512_tpu, None)
            is False
        )

    op = xattn_dedup._pallas_dedup_xattn_op(128**-0.5, 128, 256)
    assert op is not None
    xattn_dedup._pallas_dedup_xattn_op.cache_clear()


@pytest.mark.parametrize(
    "l_real,bucket,bq",
    [
        (0, 128, 256),
        (45, 128, 256),
        (45, 128, 512),  # sq=300 < bq=512 exercises padded 128-lane eff_bq=384.
        (150, 256, 256),
    ],
)
def test_dedup_cross_attention_interpret_parity(
    l_real: int, bucket: int, bq: int
) -> None:
    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
    from jax.experimental.pallas import tpu as pltpu

    rng = np.random.default_rng(100 + l_real)
    batch, sq, skv_full, heads, head_dim = 1, 300, 512, 4, 128
    pad_count = skv_full - l_real
    scale = head_dim**-0.5

    q_np = rng.standard_normal((batch, sq, heads, head_dim)) * 0.5
    k_pad = rng.standard_normal((batch, 1, heads, head_dim)) * 0.5
    v_pad = rng.standard_normal((batch, 1, heads, head_dim)) * 0.5
    if l_real > 0:
        k_real = rng.standard_normal((batch, l_real, heads, head_dim)) * 0.5
        v_real = rng.standard_normal((batch, l_real, heads, head_dim)) * 0.5
        k_full_np = np.concatenate(
            [k_real, np.repeat(k_pad, pad_count, axis=1)], axis=1
        )
        v_full_np = np.concatenate(
            [v_real, np.repeat(v_pad, pad_count, axis=1)], axis=1
        )
    else:
        k_full_np = np.repeat(k_pad, pad_count, axis=1)
        v_full_np = np.repeat(v_pad, pad_count, axis=1)

    q_j = jnp.asarray(q_np, jnp.bfloat16)
    k_full_j = jnp.asarray(k_full_np, jnp.bfloat16)
    v_full_j = jnp.asarray(v_full_np, jnp.bfloat16)

    logits = (
        jnp.einsum(
            "bqhd,bkhd->bhqk", q_j.astype(jnp.float32), k_full_j.astype(jnp.float32)
        )
        * scale
    )
    probs = jax.nn.softmax(logits, axis=-1)
    ref = np.asarray(
        jnp.einsum("bhqk,bkhd->bqhd", probs, v_full_j.astype(jnp.float32))
        .astype(jnp.bfloat16)
        .reshape(batch, sq, heads * head_dim),
        dtype=np.float32,
    )

    keep = l_real + 1
    k_dedup = jnp.concatenate(
        [
            k_full_j[:, :keep],
            jnp.zeros((batch, bucket - keep, heads, head_dim), jnp.bfloat16),
        ],
        axis=1,
    ).reshape(batch, bucket, heads * head_dim)
    v_dedup = jnp.concatenate(
        [
            v_full_j[:, :keep],
            jnp.zeros((batch, bucket - keep, heads, head_dim), jnp.bfloat16),
        ],
        axis=1,
    ).reshape(batch, bucket, heads * head_dim)

    bias_t = xattn_dedup.build_dedup_kv_bias(
        l_real, skv_full, bucket, device=torch.device("cpu")
    )
    bias_j = jnp.asarray(bias_t.numpy(), jnp.float32)

    pltpu.reset_tpu_interpret_mode_state()
    got_j = xattn_dedup.dedup_cross_attention_bshd(
        q_j.reshape(batch, sq, heads * head_dim),
        k_dedup,
        v_dedup,
        bias_j,
        scale=scale,
        head_dim=head_dim,
        bq=bq,
        interpret=pltpu.InterpretParams(detect_races=True),
    )
    assert not (ipc.races is not None and ipc.races.races_found)
    got = np.asarray(got_j, dtype=np.float32)
    assert got.shape == ref.shape
    assert np.all(np.isfinite(got))
    rel_l2 = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
    assert rel_l2 < 1e-3, f"rel_l2={rel_l2:.4e}"
