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
"""Zero-TPU unit tests for Track E persistent block scan, compile, and non-DiT cleanups."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import LOG2_E
from vllm_omni_torchtpu.kernels.megakernels.block_persistent import (
    WanBlockConfig,
    WanBlockPhaseCallbacks,
    _linear_3d_jax,
    precompute_stacked_cross_kv,
    run_persistent_linear_layers_jax,
    run_wan_block_scan_jax,
    stack_wan_blocks,
    wan_scan_blocks_enabled,
    wan_scan_dot_f32_enabled,
)
from vllm_omni_torchtpu.patches.wan_batch_text_encode import (
    wan_batch_text_encode_enabled,
)
from vllm_omni_torchtpu.patches.wan_vae import (
    _SubPixelDistUpsampleConv2d,
    _subpixel_pack_mode,
)
from vllm_omni_torchtpu.wan_compile import get_wan_compile_mode


def _torch_to_jax_bf16(t: torch.Tensor) -> jax.Array:
    return jnp.asarray(t.detach().float().numpy(), dtype=jnp.bfloat16)


def _torch_to_jax_f32(t: torch.Tensor) -> jax.Array:
    return jnp.asarray(t.detach().float().numpy(), dtype=jnp.float32)


def _exact_tanh_gelu_torch(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    c = math.sqrt(2.0 / math.pi)
    u = xf * (c + c * 0.044715 * xf * xf)
    return (0.5 * xf * (1.0 + torch.tanh(u))).to(x.dtype)


def _apply_interleaved_rope_torch(
    x_bhsd: torch.Tensor, cos_3d: torch.Tensor, sin_3d: torch.Tensor
) -> torch.Tensor:
    # x_bhsd: (B, H, S, D) bf16; cos_3d/sin_3d: (1, S, D) fp32 repeated pairs
    xf = x_bhsd.float()
    c = cos_3d[:, None, :, :]
    s = sin_3d[:, None, :, :]
    x_even = xf[..., 0::2]
    x_odd = xf[..., 1::2]
    c_half = c[..., 0::2]
    s_half = s[..., 0::2]
    out_even = x_even * c_half - x_odd * s_half
    out_odd = x_odd * c_half + x_even * s_half
    out = torch.stack([out_even, out_odd], dim=-1).flatten(-2)
    return out.to(x_bhsd.dtype)


def _rms_norm_torch(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * w.float()).to(x.dtype)


def _ada_layer_norm_torch(
    x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float
) -> torch.Tensor:
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
    y = ((xf - mean) * torch.rsqrt(var + eps)).to(x.dtype)
    one_plus_s = (1.0 + scale.float()).to(x.dtype)
    return (y * one_plus_s + shift.to(x.dtype)).to(x.dtype)


class _FakeLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_f, in_f, dtype=torch.bfloat16) * 0.05)
        self.bias = nn.Parameter(torch.randn(out_f, dtype=torch.bfloat16) * 0.02)
        self.tp_size = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class _FakeRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16) + 0.05 * torch.randn(dim, dtype=torch.bfloat16))
        self.variance_epsilon = eps


class _FakeWanBlock(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, num_heads: int, eps: float = 1e-6) -> None:
        super().__init__()
        head_dim = dim // num_heads
        scale = 1.0 / math.sqrt(head_dim)
        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim, dtype=torch.bfloat16) * 0.05)
        self.norm1 = SimpleNamespace(eps=eps)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=True, dtype=torch.bfloat16)
        nn.init.normal_(self.norm2.weight, mean=1.0, std=0.05)
        nn.init.normal_(self.norm2.bias, mean=0.0, std=0.02)
        self.norm3 = SimpleNamespace(eps=eps)

        self.attn1 = SimpleNamespace(
            dim=dim,
            num_heads=num_heads,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            to_gate_compress=None,
            to_qkv=_FakeLinear(dim, 3 * dim),
            norm_q=_FakeRMSNorm(dim, eps=eps),
            norm_k=_FakeRMSNorm(dim, eps=eps),
            to_out=_FakeLinear(dim, dim),
            attn=SimpleNamespace(attention=SimpleNamespace(softmax_scale=scale), softmax_scale=scale),
        )
        self.attn2 = SimpleNamespace(
            dim=dim,
            num_heads=num_heads,
            head_dim=head_dim,
            add_k_proj=None,
            to_q=_FakeLinear(dim, dim),
            to_k=_FakeLinear(dim, dim),
            to_v=_FakeLinear(dim, dim),
            norm_q=_FakeRMSNorm(dim, eps=eps),
            norm_k=_FakeRMSNorm(dim, eps=eps),
            to_out=_FakeLinear(dim, dim),
            attn=SimpleNamespace(softmax_scale=scale),
        )
        self.ffn = SimpleNamespace(
            net_0=SimpleNamespace(proj=_FakeLinear(dim, ffn_dim)),
            net_2=_FakeLinear(ffn_dim, dim),
        )

    def forward_ref(
        self,
        hs: torch.Tensor,
        enc: torch.Tensor,
        temb: torch.Tensor,
        cos_3d: torch.Tensor,
        sin_3d: torch.Tensor,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
            self.scale_shift_table + temb
        ).chunk(6, dim=1)
        bsz, seq_len, dim = hs.shape
        nh = self.attn1.num_heads
        hd = self.attn1.head_dim
        scale = 1.0 / math.sqrt(hd)

        n1 = _ada_layer_norm_torch(hs, scale_msa, shift_msa, self.norm1.eps)
        qkv = self.attn1.to_qkv(n1)
        q_raw, k_raw, v_raw = qkv.split(dim, dim=-1)
        q_n = _rms_norm_torch(q_raw, self.attn1.norm_q.weight, self.attn1.norm_q.variance_epsilon)
        k_n = _rms_norm_torch(k_raw, self.attn1.norm_k.weight, self.attn1.norm_k.variance_epsilon)
        q_bhsd = _apply_interleaved_rope_torch(q_n.view(bsz, seq_len, nh, hd).transpose(1, 2), cos_3d, sin_3d)
        k_bhsd = _apply_interleaved_rope_torch(k_n.view(bsz, seq_len, nh, hd).transpose(1, 2), cos_3d, sin_3d)
        v_bhsd = v_raw.view(bsz, seq_len, nh, hd).transpose(1, 2)
        logits = torch.matmul(q_bhsd.float() * scale, k_bhsd.float().transpose(-1, -2))
        attn1_out = torch.matmul(torch.softmax(logits, dim=-1), v_bhsd.float()).to(hs.dtype)
        attn1_out = attn1_out.transpose(1, 2).reshape(bsz, seq_len, dim)
        hs = (hs + self.attn1.to_out(attn1_out) * gate_msa).to(hs.dtype)

        n2 = self.norm2(hs).to(hs.dtype)
        qx = _rms_norm_torch(self.attn2.to_q(n2), self.attn2.norm_q.weight, self.attn2.norm_q.variance_epsilon)
        kx = _rms_norm_torch(self.attn2.to_k(enc), self.attn2.norm_k.weight, self.attn2.norm_k.variance_epsilon)
        vx = self.attn2.to_v(enc)
        qx4 = qx.view(bsz, seq_len, nh, hd).transpose(1, 2).float() * scale
        kx4 = kx.view(bsz, enc.shape[1], nh, hd).transpose(1, 2).float()
        vx4 = vx.view(bsz, enc.shape[1], nh, hd).transpose(1, 2).float()
        xlogits = torch.matmul(qx4, kx4.transpose(-1, -2))
        xout = torch.matmul(torch.softmax(xlogits, dim=-1), vx4).to(hs.dtype)
        xout = xout.transpose(1, 2).reshape(bsz, seq_len, dim)
        hs = hs + self.attn2.to_out(xout)

        n3 = _ada_layer_norm_torch(hs, c_scale_msa, c_shift_msa, self.norm3.eps)
        ff_h = _exact_tanh_gelu_torch(self.ffn.net_0.proj(n3))
        ff_out = self.ffn.net_2(ff_h)
        return (hs + ff_out * c_gate_msa).to(hs.dtype)


def _assert_class_b(ref: np.ndarray, cand: np.ndarray, *, mae_lim: float = 5e-4, cos_lim: float = 0.99999) -> None:
    diff = np.abs(ref - cand)
    mae = float(np.mean(diff))
    num = float(np.dot(ref.ravel(), cand.ravel()))
    den = float(np.linalg.norm(ref) * np.linalg.norm(cand))
    cos = num / max(den, 1e-12)
    assert mae <= mae_lim, f"MAE {mae:.6e} > {mae_lim}"
    assert cos >= cos_lim, f"Cosine {cos:.9f} < {cos_lim}"


def test_track_e_flags_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "VLLM_OMNI_TPU_WAN_SCAN_BLOCKS",
        "VLLM_OMNI_TPU_WAN_SCAN_DOT_F32",
        "VLLM_OMNI_TPU_WAN_COMPILE_MODE",
        "VLLM_OMNI_TPU_WAN_SHARED_BLOCK_COMPILE",
        "VLLM_OMNI_TPU_WAN_BATCH_TEXT_ENCODE",
        "VLLM_OMNI_WAN_VAE_SUBPIXEL_PACK",
    ):
        monkeypatch.delenv(var, raising=False)
    assert not wan_scan_blocks_enabled()
    assert not wan_scan_dot_f32_enabled()
    assert get_wan_compile_mode() == "off"
    assert not wan_batch_text_encode_enabled()
    assert _subpixel_pack_mode() == "off"

    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_SCAN_DOT_F32", "1")
    assert wan_scan_dot_f32_enabled()
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_SCAN_DOT_F32", "0")
    assert not wan_scan_dot_f32_enabled()

    rng = np.random.default_rng(11)
    x = jnp.asarray(rng.standard_normal((1, 8, 32)) * 0.2, dtype=jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((16, 32)) * 0.1, dtype=jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((16,)) * 0.05, dtype=jnp.bfloat16)
    y_bf16 = _linear_3d_jax(x, w, b, kn_weights=False, accum_f32=False)
    y_f32 = _linear_3d_jax(x, w, b, kn_weights=False, accum_f32=True)
    assert y_bf16.dtype == jnp.bfloat16
    assert y_f32.dtype == jnp.bfloat16
    assert np.max(np.abs(np.asarray(y_bf16, dtype=np.float32) - np.asarray(y_f32, dtype=np.float32))) < 2e-2


@pytest.mark.parametrize("kn_weights", [False, True])
def test_wan_block_scan_cpu_parity(kn_weights: bool) -> None:
    torch.manual_seed(0)
    num_layers, bsz, seq_len, kv_len, num_heads, head_dim, ffn_dim = 3, 1, 128, 16, 2, 128, 512
    dim = num_heads * head_dim
    blocks = nn.ModuleList([_FakeWanBlock(dim, ffn_dim, num_heads) for _ in range(num_layers)])
    fake_model = SimpleNamespace(blocks=blocks, start_layer=0, end_layer=num_layers)

    hs = torch.randn(bsz, seq_len, dim, dtype=torch.bfloat16) * 0.5
    enc = torch.randn(bsz, kv_len, dim, dtype=torch.bfloat16) * 0.5
    temb = torch.randn(bsz, 6, dim, dtype=torch.bfloat16) * 0.25
    angles = torch.randn(1, seq_len, head_dim // 2, dtype=torch.float32) * 0.3
    cos_3d = angles.cos().repeat_interleave(2, dim=-1)
    sin_3d = angles.sin().repeat_interleave(2, dim=-1)

    with torch.no_grad():
        ref = hs.clone()
        for blk in blocks:
            ref = blk.forward_ref(ref, enc, temb, cos_3d, sin_3d)

    stacked = stack_wan_blocks(fake_model, kn_weights=kn_weights, release_source=False)
    k_hm, v_hm = precompute_stacked_cross_kv(stacked, enc)
    cfg = WanBlockConfig(
        num_layers=num_layers,
        dim=dim,
        ffn_dim=ffn_dim,
        num_heads=num_heads,
        head_dim=head_dim,
        norm1_eps=1e-6,
        norm2_eps=1e-6,
        norm3_eps=1e-6,
        attn1_eps=1e-6,
        attn2_eps=1e-6,
        attn1_softmax_scale=1.0 / math.sqrt(head_dim),
        attn2_softmax_scale=1.0 / math.sqrt(head_dim),
        has_norm2=True,
        kn_weights=kn_weights,
        ring_size=1,
        uly_size=1,
        outer_size=1,
        qkv_block_rows=128,
        interpret=True,
    )
    jax_weights = tuple(
        _torch_to_jax_bf16(t) for t in stacked.weight_tuple()
    )
    cand = run_wan_block_scan_jax(
        _torch_to_jax_bf16(hs),
        _torch_to_jax_bf16(temb),
        _torch_to_jax_f32(cos_3d),
        _torch_to_jax_f32(sin_3d),
        jnp.asarray([seq_len], dtype=jnp.int32),
        _torch_to_jax_bf16(k_hm),
        _torch_to_jax_bf16(v_hm),
        stacked_weights=jax_weights,
        cfg=cfg,
    )
    _assert_class_b(ref.float().numpy(), np.asarray(cand, dtype=np.float32), mae_lim=2e-3, cos_lim=0.9999)


def test_wan_block_phase_callback_hook_invoked() -> None:
    torch.manual_seed(7)
    num_layers, bsz, seq_len, kv_len, num_heads, head_dim, ffn_dim = 2, 1, 128, 16, 2, 128, 512
    dim = num_heads * head_dim
    blocks = nn.ModuleList([_FakeWanBlock(dim, ffn_dim, num_heads) for _ in range(num_layers)])
    fake_model = SimpleNamespace(blocks=blocks, start_layer=0, end_layer=num_layers)
    stacked = stack_wan_blocks(fake_model, kn_weights=False, release_source=True)
    assert blocks[0].attn1.to_qkv.weight is None

    enc = torch.randn(bsz, kv_len, dim, dtype=torch.bfloat16) * 0.2
    k_hm, v_hm = precompute_stacked_cross_kv(stacked, enc)
    hs = torch.randn(bsz, seq_len, dim, dtype=torch.bfloat16) * 0.2
    temb = torch.randn(bsz, 6, dim, dtype=torch.bfloat16) * 0.1
    cos_3d = torch.ones(1, seq_len, head_dim, dtype=torch.float32)
    sin_3d = torch.zeros(1, seq_len, head_dim, dtype=torch.float32)

    seen_calls = []

    def _custom_ffn(layer_idx, hidden_states, c_scale, c_shift, c_gate, lw, cfg):
        seen_calls.append(layer_idx)
        return hidden_states

    cfg = WanBlockConfig(
        num_layers=num_layers,
        dim=dim,
        ffn_dim=ffn_dim,
        num_heads=num_heads,
        head_dim=head_dim,
        norm1_eps=1e-6,
        norm2_eps=1e-6,
        norm3_eps=1e-6,
        attn1_eps=1e-6,
        attn2_eps=1e-6,
        attn1_softmax_scale=1.0 / math.sqrt(head_dim),
        attn2_softmax_scale=1.0 / math.sqrt(head_dim),
        qkv_block_rows=128,
        interpret=True,
    )
    out = run_wan_block_scan_jax(
        _torch_to_jax_bf16(hs),
        _torch_to_jax_bf16(temb),
        _torch_to_jax_f32(cos_3d),
        _torch_to_jax_f32(sin_3d),
        jnp.asarray([seq_len], dtype=jnp.int32),
        _torch_to_jax_bf16(k_hm),
        _torch_to_jax_bf16(v_hm),
        stacked_weights=tuple(_torch_to_jax_bf16(t) for t in stacked.weight_tuple()),
        cfg=cfg,
        callbacks=WanBlockPhaseCallbacks(ffn_fn=_custom_ffn),
    )
    assert len(seen_calls) == 1
    assert out.shape == (bsz, seq_len, dim)


def test_phase_e2_persistent_linear_layers_cpu_interpret() -> None:
    rng = np.random.default_rng(123)
    num_layers, m, k, n = 2, 512, 512, 512
    x = jnp.asarray(rng.standard_normal((m, k)) * 0.1, dtype=jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((num_layers, k, n)) * 0.05, dtype=jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((num_layers, n)) * 0.02, dtype=jnp.bfloat16)

    cand = run_persistent_linear_layers_jax(
        x, w, b, block_m=512, block_n=512, interpret=True
    )
    ref = jnp.einsum("mk,lkn->lmn", x.astype(jnp.float32), w.astype(jnp.float32)) + b[:, None, :].astype(jnp.float32)
    ref_bf16 = ref.astype(jnp.bfloat16)
    _assert_class_b(
        np.asarray(ref_bf16, dtype=np.float32),
        np.asarray(cand, dtype=np.float32),
        mae_lim=1e-4,
        cos_lim=0.99999,
    )


def test_vae_subpixel_pack_modes_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    class _DistConvStub(nn.Module):
        def __init__(self, c_in: int, c_out: int, *, bias: bool) -> None:
            super().__init__()
            self.group = None
            self.split_dim = "width"
            self.split_tensor_dim = 3
            self.out_channels = c_out
            self.in_channels = c_in
            self.weight = nn.Parameter(torch.randn(c_out, c_in, 3, 3, dtype=torch.bfloat16) * 0.1)
            self.bias = nn.Parameter(torch.randn(c_out, dtype=torch.bfloat16) * 0.05) if bias else None

    from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard

    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda _g: (0, 1))
    monkeypatch.setattr(wan_spatial_shard, "_zero_invalid_extent", lambda t, split_dim: t)

    for use_bias in (True, False):
        torch.manual_seed(42)
        conv = _DistConvStub(16, 24, bias=use_bias)
        x = torch.randn(1, 16, 12, 16, dtype=torch.bfloat16)

        monkeypatch.setenv("VLLM_OMNI_WAN_VAE_SUBPIXEL_PACK", "0")
        m_off = _SubPixelDistUpsampleConv2d(conv)
        y_off = m_off(x)

        monkeypatch.setenv("VLLM_OMNI_WAN_VAE_SUBPIXEL_PACK", "shuffle")
        m_shuf = _SubPixelDistUpsampleConv2d(conv)
        y_shuf = m_shuf(x)
        assert torch.equal(y_off, y_shuf), "pixel_shuffle pack must be 0-ULP bit-identical"

        monkeypatch.setenv("VLLM_OMNI_WAN_VAE_SUBPIXEL_PACK", "conv3x3")
        m_c3 = _SubPixelDistUpsampleConv2d(conv)
        y_c3 = m_c3(x)
        diff = (y_off.float() - y_c3.float()).abs().max().item()
        assert diff <= 2e-2, f"conv3x3 subpixel diff too high: {diff}"
        _assert_class_b(y_off.float().numpy(), y_c3.float().numpy(), mae_lim=1e-3, cos_lim=0.99999)


def test_wan_batch_text_encode_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline
    from vllm_omni_torchtpu.patches.wan_batch_text_encode import (
        patch_wan_batch_text_encode,
    )

    class _DummyTokenizer:
        def __call__(self, texts, max_length=16, **_kw):
            ids = []
            masks = []
            for idx, txt in enumerate(texts):
                toks = [10 + (ord(c) % 30) for c in txt[: max_length - 1]] or [1]
                n_tok = min(max_length, len(toks))
                row = toks[:n_tok] + [0] * (max_length - n_tok)
                m = [1] * n_tok + [0] * (max_length - n_tok)
                ids.append(row)
                masks.append(m)
            return SimpleNamespace(
                input_ids=torch.tensor(ids, dtype=torch.long),
                attention_mask=torch.tensor(masks, dtype=torch.long),
            )

    class _DummyEncoder(nn.Module):
        def __init__(self, vocab: int = 64, dim: int = 32) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.proj = nn.Linear(dim, dim)
            self.dtype = torch.float32

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
            h = self.emb(input_ids)
            q = self.proj(h)
            logits = torch.matmul(q, h.transpose(-1, -2)) / math.sqrt(h.shape[-1])
            mask = (attention_mask[:, None, :] == 0).to(logits.dtype) * -1e9
            attn = torch.softmax(logits + mask, dim=-1)
            return SimpleNamespace(last_hidden_state=torch.matmul(attn, h))

    class _DummyPipe:
        device = torch.device("cpu")
        tokenizer = _DummyTokenizer()
        text_encoder = _DummyEncoder()
        _prompt_clean = staticmethod(Wan22Pipeline._prompt_clean)

    pipe = _DummyPipe()
    orig_encode = Wan22Pipeline.encode_prompt
    pos_ref, neg_ref = orig_encode(
        pipe, "hello world", negative_prompt="bad noise", max_sequence_length=16
    )

    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_BATCH_TEXT_ENCODE", "1")
    patch_wan_batch_text_encode()
    try:
        pos_cand, neg_cand = Wan22Pipeline.encode_prompt(
            pipe, "hello world", negative_prompt="bad noise", max_sequence_length=16
        )
        assert torch.allclose(pos_ref, pos_cand, atol=1e-5, rtol=1e-5)
        assert torch.allclose(neg_ref, neg_cand, atol=1e-5, rtol=1e-5)
    finally:
        orig_saved = getattr(Wan22Pipeline, "_tpu_orig_encode_prompt", None)
        if orig_saved is not None:
            Wan22Pipeline.encode_prompt = orig_saved  # type: ignore[method-assign]
