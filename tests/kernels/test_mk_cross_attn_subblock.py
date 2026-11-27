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
"""CPU parity and PyTorch hook tests for Track E2 cross-attention sub-block."""

from __future__ import annotations

import math
import sys
import types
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
from vllm_omni_torchtpu.kernels.megakernels import cross_attn_subblock


def _ref_cross_attn_subblock(
    x: torch.Tensor,
    ln2_w: torch.Tensor,
    ln2_b: torch.Tensor,
    w_q_nk: torch.Tensor,
    b_q: torch.Tensor | None,
    k_hm: torch.Tensor,
    v_hm: torch.Tensor,
    norm_q_w: torch.Tensor,
    w_o2_nk: torch.Tensor,
    b_o2: torch.Tensor | None,
    *,
    ln_eps: float = 1e-6,
    q_eps: float = 1e-6,
    scale: float,
) -> np.ndarray:
    """Exact PyTorch FP32/BF16 reference for the cross-attention subblock."""
    xf = x.float()
    normed = F.layer_norm(
        xf, (xf.shape[-1],), weight=ln2_w.float(), bias=ln2_b.float(), eps=ln_eps
    ).to(torch.bfloat16)

    q_raw = F.linear(normed, w_q_nk, b_q)
    qf = q_raw.float()
    inv_rms = torch.rsqrt((qf * qf).mean(dim=-1, keepdim=True) + q_eps)
    q_norm = (qf * inv_rms * norm_q_w.float()).to(torch.bfloat16)

    b, sq, inner = q_norm.shape
    _, nh, skv, hd = k_hm.shape
    assert inner == nh * hd
    q_4d = q_norm.view(b, sq, nh, hd).permute(0, 2, 1, 3).float()
    scores = torch.matmul(q_4d, k_hm.float().transpose(-2, -1)) * scale
    probs = torch.softmax(scores, dim=-1)
    ctx = torch.matmul(probs, v_hm.float()).to(torch.bfloat16)
    ctx_flat = ctx.permute(0, 2, 1, 3).reshape(b, sq, inner)

    o2 = F.linear(ctx_flat, w_o2_nk, b_o2)
    out = (x + o2).to(torch.bfloat16)
    return out.float().numpy()


@pytest.mark.parametrize("q_kn", [False, True])
@pytest.mark.parametrize("o2_kn", [False, True])
@pytest.mark.parametrize("ln2_mode", ["jax", "jax_fenced", "pallas"])
@pytest.mark.parametrize("kv_head_major", [True, False])
@pytest.mark.parametrize("has_bias", [True, False])
def test_cross_attn_subblock_bshd_parity(
    q_kn: bool,
    o2_kn: bool,
    ln2_mode: str,
    kv_head_major: bool,
    has_bias: bool,
) -> None:
    torch.manual_seed(7)
    batch, sq, skv, nh, hd = 1, 256, 32, 4, 128
    dim = nh * hd
    scale = 1.0 / math.sqrt(hd)

    x = (torch.randn(batch, sq, dim) * 0.5).to(torch.bfloat16)
    ln2_w = (torch.ones(dim) + torch.randn(dim) * 0.1).to(torch.bfloat16)
    ln2_b = (torch.randn(dim) * 0.05).to(torch.bfloat16)
    w_q_nk = (torch.randn(dim, dim) * (1.0 / math.sqrt(dim))).to(torch.bfloat16)
    w_o2_nk = (torch.randn(dim, dim) * (1.0 / math.sqrt(dim))).to(torch.bfloat16)
    b_q = (torch.randn(dim) * 0.05).to(torch.bfloat16) if has_bias else None
    b_o2 = (torch.randn(dim) * 0.05).to(torch.bfloat16) if has_bias else None
    k_hm = (torch.randn(batch, nh, skv, hd) * 0.5).to(torch.bfloat16)
    v_hm = (torch.randn(batch, nh, skv, hd) * 0.5).to(torch.bfloat16)
    norm_q_w = (torch.ones(dim) + torch.randn(dim) * 0.1).to(torch.bfloat16)

    ref = _ref_cross_attn_subblock(
        x,
        ln2_w,
        ln2_b,
        w_q_nk,
        b_q,
        k_hm,
        v_hm,
        norm_q_w,
        w_o2_nk,
        b_o2,
        scale=scale,
    )

    def _to_jnp(t: torch.Tensor) -> jax.Array:
        return jnp.asarray(t.float().numpy()).astype(jnp.bfloat16)

    w_q_in = w_q_nk.t().contiguous() if q_kn else w_q_nk
    w_o2_in = w_o2_nk.t().contiguous() if o2_kn else w_o2_nk
    k_in = k_hm if kv_head_major else k_hm.permute(0, 2, 1, 3).contiguous()
    v_in = v_hm if kv_head_major else v_hm.permute(0, 2, 1, 3).contiguous()
    gamma_scale = jnp.asarray(norm_q_w.float().numpy(), dtype=jnp.float32) * (
        scale * LOG2_E
    )

    cand = cross_attn_subblock.cross_attn_subblock_bshd(
        _to_jnp(x),
        _to_jnp(ln2_w),
        _to_jnp(ln2_b),
        _to_jnp(w_q_in),
        _to_jnp(b_q) if b_q is not None else None,
        _to_jnp(k_in),
        _to_jnp(v_in),
        gamma_scale,
        _to_jnp(w_o2_in),
        _to_jnp(b_o2) if b_o2 is not None else None,
        q_kn=q_kn,
        o2_kn=o2_kn,
        kv_head_major=kv_head_major,
        ln2_mode=ln2_mode,
        interpret=True,
    )
    cand_np = np.asarray(cand, dtype=np.float32)
    diff = np.abs(cand_np - ref)
    assert float(diff.max()) < 2.5e-2
    assert float(diff.mean()) < 1.5e-3
    cos = float(
        np.dot(cand_np.ravel(), ref.ravel())
        / (np.linalg.norm(cand_np.ravel()) * np.linalg.norm(ref.ravel()))
    )
    assert cos > 0.99995


class _FakeTpuTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor) -> _FakeTpuTensor:
        return torch.Tensor._make_subclass(cls, data, False)

    @property
    def device(self) -> Any:  # type: ignore[override]
        return SimpleNamespace(type="tpu")

    def to(self, *args: Any, **kwargs: Any) -> Any:
        out = super().as_subclass(torch.Tensor).to(*args, **kwargs)
        if kwargs.get("device") is not None or (
            args and isinstance(args[0], torch.device)
        ):
            return out
        return _FakeTpuTensor(out)

    def unflatten(self, dim: int, sizes: tuple[int, int]) -> _FakeTpuTensor:
        return _FakeTpuTensor(super().as_subclass(torch.Tensor).unflatten(dim, sizes))


def _tpu(t: torch.Tensor) -> _FakeTpuTensor:
    return _FakeTpuTensor(t)


def test_hook_dispatch_kn_pack_and_kv_cache_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(11)
    batch, sq, skv, nh, hd = 1, 256, 32, 4, 128
    dim = nh * hd
    scale = 1.0 / math.sqrt(hd)

    # Stub fake vllm_omni WanTransformerBlock and torch.tpu.pallas.jax_op
    class _Norm2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(_tpu(torch.ones(dim, dtype=torch.bfloat16)))
            self.bias = nn.Parameter(_tpu(torch.zeros(dim, dtype=torch.bfloat16)))
            self.eps = 1e-6
            self.elementwise_affine = True
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return F.layer_norm(
                x.as_subclass(torch.Tensor).float(),
                (dim,),
                self.weight.as_subclass(torch.Tensor).float(),
                self.bias.as_subclass(torch.Tensor).float(),
                self.eps,
            ).to(torch.bfloat16)

    class _Linear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            w = (torch.randn(dim, dim) * 0.05).to(torch.bfloat16)
            b = (torch.randn(dim) * 0.01).to(torch.bfloat16)
            self.weight = nn.Parameter(_tpu(w))
            self.bias = nn.Parameter(_tpu(b))
            self.return_bias = False
            self.tp_size = 1
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return _tpu(
                F.linear(
                    x.as_subclass(torch.Tensor),
                    self.weight.as_subclass(torch.Tensor),
                    self.bias.as_subclass(torch.Tensor),
                )
            )

    class _CrossAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_heads = nh
            self.head_dim = hd
            self.add_k_proj = None
            self.to_q = _Linear()
            self.to_k = _Linear()
            self.to_v = _Linear()
            self.to_out = _Linear()
            self.norm_q = SimpleNamespace(
                weight=_tpu(torch.ones(dim, dtype=torch.bfloat16)),
                variance_epsilon=1e-6,
            )
            self.norm_k = lambda k: k
            self.dropout = SimpleNamespace(p=0.0)
            self.attn = SimpleNamespace(
                causal=False,
                use_ring=False,
                _has_custom_attention=False,
                _cross_head_limitation=None,
                _cross_mask_limitation=None,
                backend_pref=None,
                softmax_scale=scale,
                attention=None,
                is_paged_kv_active=lambda: False,
                _kv_cache_dtype="float",
            )
            self.fallback_calls = 0

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            attn_metadata: Any = None,
        ) -> torch.Tensor:
            del attn_metadata
            self.fallback_calls += 1
            q = self.to_q(hidden_states)
            q = q.as_subclass(torch.Tensor).float()
            inv = torch.rsqrt((q * q).mean(-1, keepdim=True) + 1e-6)
            qn = (q * inv * self.norm_q.weight.as_subclass(torch.Tensor).float()).to(
                torch.bfloat16
            )
            k = self.to_k(encoder_hidden_states).as_subclass(torch.Tensor)
            v = self.to_v(encoder_hidden_states).as_subclass(torch.Tensor)
            qh = qn.view(1, hidden_states.shape[1], nh, hd).permute(0, 2, 1, 3).float()
            kh = (
                k.view(1, encoder_hidden_states.shape[1], nh, hd)
                .permute(0, 2, 1, 3)
                .float()
            )
            vh = (
                v.view(1, encoder_hidden_states.shape[1], nh, hd)
                .permute(0, 2, 1, 3)
                .float()
            )
            p = torch.softmax(torch.matmul(qh, kh.transpose(-2, -1)) * scale, dim=-1)
            o = (
                torch.matmul(p, vh)
                .to(torch.bfloat16)
                .permute(0, 2, 1, 3)
                .reshape(1, hidden_states.shape[1], dim)
            )
            return self.to_out(_tpu(o))

    class WanTransformerBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm2 = _Norm2()
            self.attn2 = _CrossAttn()

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            attn_metadata: Any = None,
        ) -> torch.Tensor:
            norm_hidden_states = self.norm2(hidden_states).type_as(hidden_states)
            hidden_states = hidden_states + self.attn2(
                norm_hidden_states, encoder_hidden_states, attn_metadata
            )
            return hidden_states

    # Wire fake WanTransformerBlock + jax_op CPU executor.
    mod_tf = types.ModuleType("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer")
    mod_tf.WanTransformerBlock = WanTransformerBlock
    monkeypatch.setitem(
        sys.modules, "vllm_omni.diffusion.models.wan2_2.wan2_2_transformer", mod_tf
    )

    jax_op_calls: list[str] = []

    def _cpu_jax_op(name: str, fn: Any) -> Any:
        def _runner(*args: Any) -> torch.Tensor:
            jax_op_calls.append(name)
            j_args = [
                jnp.asarray(
                    a.as_subclass(torch.Tensor).detach().float().numpy()
                ).astype(jnp.bfloat16 if a.dtype == torch.bfloat16 else jnp.float32)
                for a in args
            ]
            # Run with interpret=True by monkeypatching fused_cross_attn_q_norm default
            out_j = fn(*j_args)
            return _tpu(
                torch.from_numpy(np.asarray(out_j, dtype=np.float32)).to(torch.bfloat16)
            )

        _runner.register_fake = lambda f: f
        return _runner

    fake_pallas = SimpleNamespace(jax_op=_cpu_jax_op)
    monkeypatch.setattr(cross_attn_subblock, "_get_torch_pallas", lambda: fake_pallas)
    monkeypatch.setattr(
        cross_attn_subblock, "_uses_tpu_flash_backend", lambda pref: True
    )
    orig_fc = cross_attn_subblock.fused_cross_attn_q_norm
    monkeypatch.setattr(
        cross_attn_subblock,
        "fused_cross_attn_q_norm",
        lambda *a, **kw: orig_fc(*a, **{**kw, "interpret": True}),
    )
    cross_attn_subblock._cross_attn_subblock_op.cache_clear()

    # Check Track B2/B3 pre-packed (K, N) attribute recognition and fallback.
    blk = WanTransformerBlock()
    x = _tpu((torch.randn(batch, sq, dim) * 0.3).to(torch.bfloat16))
    enc = _tpu((torch.randn(batch, skv, dim) * 0.3).to(torch.bfloat16))

    # Populate _tpu_weight_kn_2d on to_q (simulating Track B3 KN_PACK)
    w_q_kn = _tpu(blk.attn2.to_q.weight.as_subclass(torch.Tensor).t().contiguous())
    blk.attn2.to_q._tpu_weight_kn_2d = (blk.attn2.to_q.weight, w_q_kn)

    # Reference unpatched output
    ref_out = blk(x, enc).as_subclass(torch.Tensor).float().numpy()

    # Patch via env flag + test cache hit & uncached call
    monkeypatch.setenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_ENV, "1")
    cross_attn_subblock.patch_wan_cross_attn_subblock()

    blk.norm2.calls = 0
    blk.attn2.fallback_calls = 0
    cand_out = blk(x, enc).as_subclass(torch.Tensor).float().numpy()
    assert len(jax_op_calls) == 1
    assert blk.norm2.calls == 0
    assert blk.attn2.fallback_calls == 0
    assert np.abs(cand_out - ref_out).max() < 2.5e-2

    # Unsupported non-aligned sequence triggers clean fallback to orig norm2 + attn2
    x_bad = _tpu((torch.randn(batch, 130, dim) * 0.3).to(torch.bfloat16))
    _ = blk(x_bad, enc)
    assert blk.norm2.calls == 1
    assert blk.attn2.fallback_calls == 1


def test_composition_kv_cache_and_track_d_coexistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify composition with ``wan_cross_kv_cache`` and Track D block hooks."""
    torch.manual_seed(17)
    batch, sq, skv, nh, hd = 1, 256, 32, 4, 128
    dim = nh * hd
    scale = 1.0 / math.sqrt(hd)

    from vllm_omni_torchtpu import wan_cross_kv_cache

    class _Norm2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(_tpu(torch.ones(dim, dtype=torch.bfloat16)))
            self.bias = nn.Parameter(_tpu(torch.zeros(dim, dtype=torch.bfloat16)))
            self.eps = 1e-6
            self.elementwise_affine = True
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return x

    class _Linear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(
                _tpu((torch.randn(dim, dim) * 0.05).to(torch.bfloat16))
            )
            self.bias = nn.Parameter(_tpu(torch.zeros(dim, dtype=torch.bfloat16)))
            self.return_bias = False
            self.tp_size = 1

    class _CrossAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_heads = nh
            self.head_dim = hd
            self.add_k_proj = None
            self.to_q = _Linear()
            self.to_k = _Linear()
            self.to_v = _Linear()
            self.to_out = _Linear()
            self.norm_q = SimpleNamespace(
                weight=_tpu(torch.ones(dim, dtype=torch.bfloat16)),
                variance_epsilon=1e-6,
            )
            self.dropout = SimpleNamespace(p=0.0)
            self.attn = SimpleNamespace(
                causal=False,
                use_ring=False,
                _has_custom_attention=False,
                _cross_head_limitation=None,
                _cross_mask_limitation=None,
                backend_pref=None,
                softmax_scale=scale,
                attention=None,
                is_paged_kv_active=lambda: False,
                _kv_cache_dtype="float",
            )
            self.calls = 0

        def forward(
            self, h: torch.Tensor, enc: torch.Tensor, meta: Any = None
        ) -> torch.Tensor:
            del enc, meta
            self.calls += 1
            return h

    # Track-D REVA2A forward: `(hidden_states + self.attn2(...)).type_as(...)`
    class WanTransformerBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm2 = _Norm2()
            self.attn2 = _CrossAttn()

        def forward(
            self, hidden_states: torch.Tensor, enc: torch.Tensor
        ) -> torch.Tensor:
            norm_hidden_states = self.norm2(hidden_states).type_as(hidden_states)
            hidden_states = (
                hidden_states + self.attn2(norm_hidden_states, enc, None)
            ).type_as(hidden_states)
            return hidden_states

    mod_tf = types.ModuleType("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer")
    mod_tf.WanTransformerBlock = WanTransformerBlock
    monkeypatch.setitem(
        sys.modules, "vllm_omni.diffusion.models.wan2_2.wan2_2_transformer", mod_tf
    )

    seen_hm: list[bool] = []

    def _cpu_jax_op(name: str, fn: Any) -> Any:
        def _runner(*args: Any) -> torch.Tensor:
            seen_hm.append("_1_" in name or "hm" in name or True)
            j_args = [
                jnp.asarray(
                    a.as_subclass(torch.Tensor).detach().float().numpy()
                ).astype(jnp.bfloat16 if a.dtype == torch.bfloat16 else jnp.float32)
                for a in args
            ]
            out_j = fn(*j_args)
            return _tpu(
                torch.from_numpy(np.asarray(out_j, dtype=np.float32)).to(torch.bfloat16)
            )

        _runner.register_fake = lambda f: f
        return _runner

    monkeypatch.setattr(
        cross_attn_subblock,
        "_get_torch_pallas",
        lambda: SimpleNamespace(jax_op=_cpu_jax_op),
    )
    monkeypatch.setattr(
        cross_attn_subblock, "_uses_tpu_flash_backend", lambda pref: True
    )
    orig_fc = cross_attn_subblock.fused_cross_attn_q_norm
    monkeypatch.setattr(
        cross_attn_subblock,
        "fused_cross_attn_q_norm",
        lambda *a, **kw: orig_fc(*a, **{**kw, "interpret": True}),
    )
    cross_attn_subblock._cross_attn_subblock_op.cache_clear()

    # Coexistence: if Track D xattn chain is enabled, patch is a no-op.
    monkeypatch.setenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_ENV, "1")
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_MK_XATTN_CHAIN", "1")
    orig_tf_fwd = WanTransformerBlock.forward
    cross_attn_subblock.patch_wan_cross_attn_subblock()
    assert WanTransformerBlock.forward is orig_tf_fwd

    # Now enable standalone / stacked with REVA2A (XATTN_CHAIN=0) + active KV cache.
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_MK_XATTN_CHAIN", "0")
    cross_attn_subblock.patch_wan_cross_attn_subblock()
    blk = WanTransformerBlock()
    x = _tpu((torch.randn(batch, sq, dim) * 0.25).to(torch.bfloat16))
    emb_text = _tpu((torch.randn(batch, skv, dim) * 0.25).to(torch.bfloat16))
    k_hm = _tpu((torch.randn(batch, nh, skv, hd) * 0.25).to(torch.bfloat16))
    v_hm = _tpu((torch.randn(batch, nh, skv, hd) * 0.25).to(torch.bfloat16))
    ctx = wan_cross_kv_cache._ActiveCrossKVContext(
        text_embedder_id=1,
        raw_text=emb_text,
        embedded_text=emb_text,
        kv_by_attn={},
        kv_hm_by_attn={id(blk.attn2): (k_hm, v_hm)},
    )
    with wan_cross_kv_cache._activate_cross_kv(ctx):
        out = blk(x, emb_text)
    assert out.shape == x.shape
    assert blk.norm2.calls == 0
    assert blk.attn2.calls == 0
    assert len(seen_hm) == 1
