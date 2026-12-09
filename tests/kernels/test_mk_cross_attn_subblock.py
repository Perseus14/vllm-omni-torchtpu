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
import os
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


@pytest.fixture(autouse=True)
def _isolate_omni_tpu_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith(("VLLM_OMNI_TPU_", "VLLM_OMNI_WAN_")):
            monkeypatch.delenv(key, raising=False)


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


def _patch_fake_tpu_sync_and_empty(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Allow ``_maybe_sync_and_release(replace=True)`` to run on CPU fakes."""
    sync_calls: list[int] = []
    utils_mod = sys.modules.get("vllm_torchtpu.utils")
    if utils_mod is None:
        utils_mod = types.ModuleType("vllm_torchtpu.utils")
        monkeypatch.setitem(sys.modules, "vllm_torchtpu.utils", utils_mod)
    monkeypatch.setattr(
        utils_mod,
        "synchronize_tensors",
        lambda tensors, wait=True: sync_calls.append(len(tensors)),
        raising=False,
    )
    orig_empty = torch.empty

    def _empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        dev = kwargs.get("device")
        if dev is not None and not isinstance(dev, (torch.device, str, int)):
            kwargs["device"] = "cpu"
            return _FakeTpuTensor(orig_empty(*args, **kwargs))
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _empty)
    return sync_calls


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
    monkeypatch.delenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_PACK_KN_ENV, raising=False)
    monkeypatch.delenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_REPLACE_ENV, raising=False)
    monkeypatch.delenv(
        cross_attn_subblock.WAN_MK_CROSS_ATTN_LN2_MODE_ENV, raising=False
    )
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
    monkeypatch.delenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_PACK_KN_ENV, raising=False)
    monkeypatch.delenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_REPLACE_ENV, raising=False)
    monkeypatch.delenv(
        cross_attn_subblock.WAN_MK_CROSS_ATTN_LN2_MODE_ENV, raising=False
    )
    cross_attn_subblock.patch_wan_cross_attn_subblock()
    blk = WanTransformerBlock()
    x = _tpu((torch.randn(batch, sq, dim) * 0.25).to(torch.bfloat16))
    emb_text = _tpu((torch.randn(batch, skv, dim) * 0.25).to(torch.bfloat16))
    k_seq = _tpu((torch.randn(batch, skv, nh, hd) * 0.25).to(torch.bfloat16))
    v_seq = _tpu((torch.randn(batch, skv, nh, hd) * 0.25).to(torch.bfloat16))
    ctx = wan_cross_kv_cache._ActiveCrossKVContext(
        text_embedder_id=1,
        raw_text=emb_text,
        embedded_text=emb_text,
        kv_by_attn={id(blk.attn2): (k_seq, v_seq)},
    )
    with wan_cross_kv_cache._activate_cross_kv(ctx):
        out = blk(x, emb_text)
    assert out.shape == x.shape
    assert blk.norm2.calls == 0
    assert blk.attn2.calls == 0
    assert len(seen_hm) == 1

    # Also verify optional kv_hm_by_attn path if a context supplies head-major KV.
    k_hm = _tpu((torch.randn(batch, nh, skv, hd) * 0.25).to(torch.bfloat16))
    v_hm = _tpu((torch.randn(batch, nh, skv, hd) * 0.25).to(torch.bfloat16))
    ctx_hm = SimpleNamespace(
        text_embedder_id=1,
        raw_text=emb_text,
        embedded_text=emb_text,
        kv_by_attn={},
        kv_hm_by_attn={id(blk.attn2): (k_hm, v_hm)},
    )
    with wan_cross_kv_cache._activate_cross_kv(ctx_hm):  # type: ignore[arg-type]
        out_hm = blk(x, emb_text)
    assert out_hm.shape == x.shape
    assert len(seen_hm) == 2


def test_flag_gating_defaults_off_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All new cross-attn flags default OFF and validate LN2 mode."""
    for env in (
        cross_attn_subblock.WAN_MK_CROSS_ATTN_ENV,
        cross_attn_subblock.WAN_MK_CROSS_ATTN_PACK_KN_ENV,
        cross_attn_subblock.WAN_MK_CROSS_ATTN_REPLACE_ENV,
        cross_attn_subblock.WAN_MK_CROSS_ATTN_LN2_MODE_ENV,
    ):
        monkeypatch.delenv(env, raising=False)

    assert cross_attn_subblock.wan_mk_cross_attn_enabled() is False
    assert cross_attn_subblock._pack_kn_requested() is False
    assert cross_attn_subblock._replace_weights_requested() is True
    assert cross_attn_subblock._resolve_ln2_mode() == "pallas"

    # Patch is a strict no-op when VLLM_OMNI_TPU_WAN_MK_CROSS_ATTN is unset.
    class WanTransformerBlock:
        def forward(self) -> None:
            pass

    mod_tf = types.ModuleType("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer")
    mod_tf.WanTransformerBlock = WanTransformerBlock  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm_omni.diffusion.models.wan2_2.wan2_2_transformer", mod_tf
    )
    orig = WanTransformerBlock.forward
    cross_attn_subblock.patch_wan_cross_attn_subblock()
    assert WanTransformerBlock.forward is orig

    monkeypatch.setenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_ENV, "1")
    monkeypatch.setenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_PACK_KN_ENV, "1")
    monkeypatch.setenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_LN2_MODE_ENV, "JAX")
    assert cross_attn_subblock.wan_mk_cross_attn_enabled() is True
    assert cross_attn_subblock._pack_kn_requested() is True
    assert cross_attn_subblock._resolve_ln2_mode() == "jax"

    monkeypatch.setenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_LN2_MODE_ENV, "invalid")
    with pytest.raises(ValueError, match="Unsupported"):
        cross_attn_subblock._resolve_ln2_mode()


def test_pending_cross_attn_contract() -> None:
    """``_PendingCrossAttn`` resolves only ``x + pending`` for the exact ``x``."""
    x = torch.ones(1, 4, 8, dtype=torch.bfloat16)
    seen: list[torch.Tensor] = []

    def _run(lhs: torch.Tensor) -> torch.Tensor:
        seen.append(lhs)
        return lhs + 2.0

    pending = cross_attn_subblock._PendingCrossAttn(_run, x)
    out = x + pending
    assert seen == [x]
    assert torch.equal(out, x + 2.0)

    bad = cross_attn_subblock._PendingCrossAttn(_run, x)
    with pytest.raises(RuntimeError, match=cross_attn_subblock.WAN_MK_CROSS_ATTN_ENV):
        _ = x.clone() + bad


def test_pad_q_len_and_non_128_c2r4_parity() -> None:
    """Small ``S=130``/``S=192`` fall back; large non-128 ``S>=512`` pads cleanly."""
    assert cross_attn_subblock._pad_q_len(64) is None
    assert cross_attn_subblock._pad_q_len(130) is None
    assert cross_attn_subblock._pad_q_len(192) is None
    assert cross_attn_subblock._pad_q_len(256) == 256
    assert cross_attn_subblock._pad_q_len(600) == 640
    assert cross_attn_subblock._pad_q_len(18900) == 18944
    assert cross_attn_subblock._pad_q_len(18944) == 18944

    torch.manual_seed(23)
    batch, sq, skv, nh, hd = 1, 600, 32, 4, 128
    dim = nh * hd
    scale = 1.0 / math.sqrt(hd)

    x = (torch.randn(batch, sq, dim) * 0.4).to(torch.bfloat16)
    ln2_w = (torch.ones(dim) + torch.randn(dim) * 0.1).to(torch.bfloat16)
    ln2_b = (torch.randn(dim) * 0.05).to(torch.bfloat16)
    w_q_nk = (torch.randn(dim, dim) * (1.0 / math.sqrt(dim))).to(torch.bfloat16)
    w_o2_nk = (torch.randn(dim, dim) * (1.0 / math.sqrt(dim))).to(torch.bfloat16)
    b_q = (torch.randn(dim) * 0.05).to(torch.bfloat16)
    b_o2 = (torch.randn(dim) * 0.05).to(torch.bfloat16)
    k_hm = (torch.randn(batch, nh, skv, hd) * 0.4).to(torch.bfloat16)
    v_hm = (torch.randn(batch, nh, skv, hd) * 0.4).to(torch.bfloat16)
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

    cand = cross_attn_subblock.cross_attn_subblock_bshd(
        _to_jnp(x),
        _to_jnp(ln2_w),
        _to_jnp(ln2_b),
        _to_jnp(w_q_nk),
        _to_jnp(b_q),
        _to_jnp(k_hm),
        _to_jnp(v_hm),
        jnp.asarray(norm_q_w.float().numpy(), dtype=jnp.float32) * (scale * LOG2_E),
        _to_jnp(w_o2_nk),
        _to_jnp(b_o2),
        q_kn=False,
        o2_kn=False,
        kv_head_major=True,
        ln2_mode="pallas",
        interpret=True,
    )
    cand_np = np.asarray(cand, dtype=np.float32)
    assert cand_np.shape == ref.shape
    diff = np.abs(cand_np - ref)
    assert float(diff.max()) < 2.5e-2
    assert float(diff.mean()) < 1.5e-3


def test_norm_adaln_foreign_flag_and_lazy_pack_kn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_FOREIGN_NORM2_FLAGS`` blocks norm_adaln overwrite; ``packed_kn_2d`` packs."""
    from vllm_omni_torchtpu import patches
    from vllm_omni_torchtpu.kernels.megakernels import wan_kn_tile_pack

    assert patches._WAN_NORM_ADALN_WRAPPED in cross_attn_subblock._FOREIGN_NORM2_FLAGS

    class _Norm2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(_tpu(torch.ones(128, dtype=torch.bfloat16)))
            self.bias = nn.Parameter(_tpu(torch.zeros(128, dtype=torch.bfloat16)))
            self.eps = 1e-6

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm2 = _Norm2()
            self.attn2 = nn.Identity()

    blk = _Block()
    cross_attn_subblock._install_subblock(blk)
    installed_fwd = blk.norm2.forward
    patches._wrap_wan_norm_module(blk.norm2, has_adaln=False)
    assert blk.norm2.forward is installed_fwd

    # packed_kn_2d handles both NK and flipped KN; REPLACE_WEIGHTS=0 keeps .weight.
    w_nk = torch.randn(64, 32, dtype=torch.bfloat16)
    lin = nn.Linear(32, 64, bias=True, dtype=torch.bfloat16)
    lin.weight = nn.Parameter(_tpu(w_nk.clone()))
    lin.bias = nn.Parameter(_tpu(torch.zeros(64, dtype=torch.bfloat16)))
    lin.tp_size = 1  # type: ignore[attr-defined]
    lin.return_bias = False  # type: ignore[attr-defined]

    monkeypatch.setenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_PACK_KN_ENV, "1")
    monkeypatch.setenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_REPLACE_ENV, "0")
    resolved = cross_attn_subblock._resolve_linear_kn_and_bias(
        lin, expected_in=32, expected_out=64
    )
    assert resolved is not None
    w_kn, _, is_kn = resolved
    assert is_kn is True
    assert w_kn.shape == (32, 64)
    assert torch.equal(w_kn.as_subclass(torch.Tensor), w_nk.t())
    assert lin.weight.numel() == 64 * 32
    assert wan_kn_tile_pack.packed_kn_2d(lin) is w_kn

    # In-place mutation invalidates cache and repacks.
    with torch.no_grad():
        lin.weight.add_(1.0)
    w_kn2 = wan_kn_tile_pack.packed_kn_2d(lin)
    assert w_kn2 is not w_kn

    # Default REPLACE_WEIGHTS=1 wraps linear.forward and releases original HBM weight.
    monkeypatch.delenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_REPLACE_ENV, raising=False)
    sync_calls = _patch_fake_tpu_sync_and_empty(monkeypatch)
    lin_rep = nn.Linear(32, 64, bias=True, dtype=torch.bfloat16)
    lin_rep.weight = nn.Parameter(_tpu(w_nk.clone()))
    lin_rep.bias = nn.Parameter(_tpu(torch.zeros(64, dtype=torch.bfloat16)))
    lin_rep.tp_size = 1  # type: ignore[attr-defined]
    lin_rep.return_bias = False  # type: ignore[attr-defined]
    res_rep = cross_attn_subblock._resolve_linear_kn_and_bias(
        lin_rep, expected_in=32, expected_out=64
    )
    assert res_rep is not None and res_rep[2] is True
    assert sync_calls == [1]
    assert lin_rep.weight.numel() == 0
    assert getattr(lin_rep.forward, cross_attn_subblock._KN_WRAP_FLAG, False) is True


@pytest.mark.parametrize(
    "track_d_env",
    [
        None,
        "VLLM_OMNI_TPU_WAN_MK_OPROJ_REVA2A",
        "VLLM_OMNI_TPU_WAN_MK_OPROJ_XATTN",
    ],
)
def test_oproj_xattn_track_d_and_standalone_c2r4_wiring(
    monkeypatch: pytest.MonkeyPatch,
    track_d_env: str | None,
) -> None:
    """``VLLM_OMNI_TPU_WAN_MK_CROSS_ATTN=1`` activates on both c2r4 and Track D."""
    from vllm_omni_torchtpu.kernels.megakernels import oproj_xattn

    torch.manual_seed(31)
    batch, sq, skv, nh, hd = 1, 256, 32, 4, 128
    dim = nh * hd
    scale = 1.0 / math.sqrt(hd)

    class _Norm1(nn.Module):
        def forward(
            self, x: torch.Tensor, s: torch.Tensor, sh: torch.Tensor
        ) -> torch.Tensor:
            del s, sh
            return x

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

    class _Norm3(nn.Module):
        def forward(
            self, x: torch.Tensor, s: torch.Tensor, sh: torch.Tensor
        ) -> torch.Tensor:
            del s, sh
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

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return _tpu(torch.zeros_like(x.as_subclass(torch.Tensor)))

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
            self.calls = 0

        def forward(
            self, h: torch.Tensor, enc: torch.Tensor, meta: Any = None
        ) -> torch.Tensor:
            del enc, meta
            self.calls += 1
            return h

    class WanTransformerBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale_shift_table = nn.Parameter(
                _tpu(torch.zeros(1, 6, dim, dtype=torch.bfloat16))
            )
            self.norm1 = _Norm1()
            self.attn1 = lambda h, r, m: h
            self.norm2 = _Norm2()
            self.attn2 = _CrossAttn()
            self.norm3 = _Norm3()
            self.ffn = lambda h: _tpu(torch.zeros_like(h.as_subclass(torch.Tensor)))

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            temb: torch.Tensor,
            rotary_emb: tuple[torch.Tensor, torch.Tensor],
        ) -> torch.Tensor:
            del temb, rotary_emb
            norm_hs = self.norm2(hidden_states).type_as(hidden_states)
            hidden_states = (
                hidden_states + self.attn2(norm_hs, encoder_hidden_states, None)
            ).type_as(hidden_states)
            return hidden_states

    mod_tf = types.ModuleType("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer")
    mod_tf.WanTransformerBlock = WanTransformerBlock  # type: ignore[attr-defined]
    mod_abs = types.ModuleType("vllm_omni.diffusion.attention.backends.abstract")
    mod_abs.AttentionMetadata = lambda **kw: SimpleNamespace(**kw)  # type: ignore[attr-defined]
    mod_abs.VideoTokenLayout = lambda **kw: SimpleNamespace(**kw)  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm_omni.diffusion.models.wan2_2.wan2_2_transformer", mod_tf
    )
    monkeypatch.setitem(
        sys.modules, "vllm_omni.diffusion.attention.backends.abstract", mod_abs
    )
    monkeypatch.setattr(
        "vllm_torchtpu.utils.synchronize_tensors", lambda *a, **kw: None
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

    for env in (
        oproj_xattn.WAN_MK_XATTN_CHAIN_ENV,
        oproj_xattn.WAN_MK_TO_OUT_RES2_ENV,
        oproj_xattn.WAN_MK_OPROJ_REVA2A_ENV,
        oproj_xattn.WAN_MK_OPROJ_XATTN_ENV,
        oproj_xattn.WAN_OPROJ_KN_ENV,
        oproj_xattn.WAN_OPROJ_KN_REPLACE_ENV,
        cross_attn_subblock.WAN_MK_CROSS_ATTN_PACK_KN_ENV,
        cross_attn_subblock.WAN_MK_CROSS_ATTN_REPLACE_ENV,
        "VLLM_OMNI_TPU_WAN_MK_FFN",
        "VLLM_OMNI_TPU_WAN_MK_QKV",
        "VLLM_OMNI_TPU_RING_ULYSSES_BHSD",
        "VLLM_OMNI_TPU_ATTN_V4",
    ):
        monkeypatch.delenv(env, raising=False)
    if track_d_env is not None:
        monkeypatch.setenv(track_d_env, "1")
    monkeypatch.setenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_ENV, "1")
    monkeypatch.setenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_LN2_MODE_ENV, "jax")

    oproj_xattn.patch_wan_mk_oproj_xattn()
    cross_attn_subblock.patch_wan_cross_attn_subblock()

    blk = WanTransformerBlock()
    x = _tpu((torch.randn(batch, sq, dim) * 0.25).to(torch.bfloat16))
    enc = _tpu((torch.randn(batch, skv, dim) * 0.25).to(torch.bfloat16))
    temb = _tpu(torch.zeros(1, 6, dim, dtype=torch.bfloat16))
    rot = (_tpu(torch.zeros(1, sq, 64)), _tpu(torch.zeros(1, sq, 64)))
    out = blk(x, enc, temb, rot)

    assert out.shape == x.shape
    assert blk.norm2.calls == 0
    assert blk.attn2.calls == 0
    assert len(jax_op_calls) == 1


def test_cross_attn_subblock_pack_kn_replace_and_inference_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``PACK_KN=1`` under ``inference_mode()`` replaces weights & keeps parity."""
    from vllm_omni_torchtpu.kernels.megakernels import wan_kn_tile_pack

    torch.manual_seed(41)
    sync_calls = _patch_fake_tpu_sync_and_empty(monkeypatch)
    monkeypatch.setenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_PACK_KN_ENV, "1")
    monkeypatch.delenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_REPLACE_ENV, raising=False)

    dim = 64

    class _Linear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            w = (torch.randn(dim, dim) * 0.05).to(torch.bfloat16)
            b = (torch.randn(dim) * 0.01).to(torch.bfloat16)
            self.weight = nn.Parameter(_tpu(w), requires_grad=False)
            self.bias = nn.Parameter(_tpu(b), requires_grad=False)
            self.return_bias = False
            self.skip_bias_add = False
            self.tp_size = 1

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return _tpu(
                F.linear(
                    x.as_subclass(torch.Tensor),
                    self.weight.as_subclass(torch.Tensor),
                    self.bias.as_subclass(torch.Tensor),
                )
            )

    with torch.inference_mode():
        lin = _Linear()
        assert lin.weight.is_inference()
        x = _tpu(torch.randn(1, 192, dim, dtype=torch.bfloat16))
        ref = lin(x)

        res1 = cross_attn_subblock._resolve_linear_kn_and_bias(
            lin, expected_in=dim, expected_out=dim
        )
        assert res1 is not None
        w_kn, bias, is_kn = res1
        assert is_kn is True
        assert w_kn.shape == (dim, dim)
        assert bias is lin.bias
        assert sync_calls == [1]
        assert lin.weight.numel() == 0
        assert getattr(lin.forward, cross_attn_subblock._KN_WRAP_FLAG, False) is True
        assert wan_kn_tile_pack.get_cached_kn_2d(lin) is w_kn

        # Second resolve hits cache without error under inference_mode.
        res2 = cross_attn_subblock._resolve_linear_kn_and_bias(
            lin, expected_in=dim, expected_out=dim
        )
        assert res2 is not None and res2[0] is w_kn

        # Fallback call (e.g. S=192 dummy run after replace=True) stays bit-exact.
        got = lin(x)
        assert torch.allclose(
            got.as_subclass(torch.Tensor).float(),
            ref.as_subclass(torch.Tensor).float(),
            atol=1e-2,
            rtol=1e-2,
        )


def test_cross_attn_single_mod_flag_default_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(cross_attn_subblock.WAN_CROSS_ATTN_SINGLE_MOD_ENV, raising=False)
    assert cross_attn_subblock.wan_cross_attn_single_mod_enabled() is False

    monkeypatch.setenv(cross_attn_subblock.WAN_CROSS_ATTN_SINGLE_MOD_ENV, "1")
    assert cross_attn_subblock.wan_cross_attn_single_mod_enabled() is True


def test_cross_attn_single_mod_releases_refs_and_fuses_gamma(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``SINGLE_MOD=1`` drops intermediate refs before sync & fuses gamma."""
    import gc
    import weakref

    from vllm_omni_torchtpu.kernels.megakernels import oproj_xattn

    torch.manual_seed(53)
    batch, sq, skv, nh, hd = 1, 256, 32, 4, 128
    dim = nh * hd
    scale = 1.0 / math.sqrt(hd)

    # 1. Numerical parity when gamma_mult is applied inside cross_attn_subblock_bshd.
    x_j = jnp.asarray((torch.randn(batch, sq, dim) * 0.25).float().numpy()).astype(
        jnp.bfloat16
    )
    ln2_w_j = jnp.ones((dim,), dtype=jnp.bfloat16)
    ln2_b_j = jnp.zeros((dim,), dtype=jnp.bfloat16)
    w_q_j = jnp.asarray((torch.randn(dim, dim) * 0.05).float().numpy()).astype(
        jnp.bfloat16
    )
    w_o2_j = jnp.asarray((torch.randn(dim, dim) * 0.05).float().numpy()).astype(
        jnp.bfloat16
    )
    k_j = jnp.asarray((torch.randn(batch, nh, skv, hd) * 0.25).float().numpy()).astype(
        jnp.bfloat16
    )
    v_j = jnp.asarray((torch.randn(batch, nh, skv, hd) * 0.25).float().numpy()).astype(
        jnp.bfloat16
    )
    nq_w_j = jnp.asarray(
        (torch.ones(dim) + torch.randn(dim) * 0.1).float().numpy()
    ).astype(jnp.bfloat16)
    g_mult = scale * LOG2_E

    out_eager = cross_attn_subblock.cross_attn_subblock_bshd(
        x_j,
        ln2_w_j,
        ln2_b_j,
        w_q_j,
        None,
        k_j,
        v_j,
        nq_w_j.astype(jnp.float32) * jnp.float32(g_mult),
        w_o2_j,
        None,
        kv_head_major=True,
        ln2_mode="jax",
        interpret=True,
    )
    out_fused = cross_attn_subblock.cross_attn_subblock_bshd(
        x_j,
        ln2_w_j,
        ln2_b_j,
        w_q_j,
        None,
        k_j,
        v_j,
        nq_w_j,
        w_o2_j,
        None,
        kv_head_major=True,
        ln2_mode="jax",
        gamma_mult=g_mult,
        interpret=True,
    )
    assert np.array_equal(
        np.asarray(out_eager, dtype=np.float32),
        np.asarray(out_fused, dtype=np.float32),
    )

    # 2. _PendingCrossAttn releases both raw_x and closure result when release=True.
    raw = _tpu(torch.zeros(1, 8, dim, dtype=torch.bfloat16))
    res = _tpu(torch.ones(1, 8, dim, dtype=torch.bfloat16))
    raw_ref = weakref.ref(raw)
    res_ref = weakref.ref(res)
    pending = cross_attn_subblock._PendingCrossAttn(
        lambda _lhs, r=res: r, raw, release=True
    )
    out_add = raw + pending
    assert out_add is res
    assert pending._x is None and pending._run is None
    del raw, res, out_add
    gc.collect()
    assert raw_ref() is None and res_ref() is None

    # 3. Full block forward under SINGLE_MOD=1 drops SelfAttn & CrossAttn refs before
    # synchronize_tensors([hidden_states]) runs, and passes raw bf16 norm_q.weight.
    sync_snapshots: list[tuple[bool, bool]] = []
    intermediate_refs: list[weakref.ref[Any]] = []

    class _Norm1(nn.Module):
        def forward(self, x: torch.Tensor, scale_msa: Any, shift_msa: Any) -> Any:
            del scale_msa, shift_msa
            return x

    class _Norm2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(_tpu(torch.ones(dim, dtype=torch.bfloat16)))
            self.bias = nn.Parameter(_tpu(torch.zeros(dim, dtype=torch.bfloat16)))
            self.eps = 1e-6
            self.elementwise_affine = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            intermediate_refs.append(weakref.ref(x))
            return x

    class _Norm3(nn.Module):
        def forward(self, x: torch.Tensor, scale_msa: Any, shift_msa: Any) -> Any:
            del scale_msa, shift_msa
            return x

    class _Attn1(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.to_out = [SimpleNamespace(weight=None, bias=None, tp_size=1)]
            self.dropout = SimpleNamespace(p=0.0)

        def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            del args, kwargs
            return _tpu(torch.ones_like(x.as_subclass(torch.Tensor)))

    class _Linear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(
                _tpu((torch.randn(dim, dim) * 0.05).to(torch.bfloat16))
            )
            self.bias = None
            self.return_bias = False
            self.tp_size = 1

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _Attn2(nn.Module):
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

        def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            raise AssertionError("Should be handled by cross_attn_subblock")

    class _Ffn(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return _tpu(torch.zeros_like(x.as_subclass(torch.Tensor)))

    class WanTransformerBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale_shift_table = nn.Parameter(
                _tpu(torch.zeros(1, 6, dim, dtype=torch.bfloat16))
            )
            self.norm1 = _Norm1()
            self.attn1 = _Attn1()
            self.norm2 = _Norm2()
            self.attn2 = _Attn2()
            self.norm3 = _Norm3()
            self.ffn = _Ffn()

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            temb: torch.Tensor,
            rotary_emb: Any,
            hidden_states_mask: Any = None,
            vsa_dit_seq_shape: Any = None,
            preserve_vsa_all_blocks: bool = False,
        ) -> torch.Tensor:
            del (
                encoder_hidden_states,
                temb,
                rotary_emb,
                hidden_states_mask,
                vsa_dit_seq_shape,
                preserve_vsa_all_blocks,
            )
            return hidden_states

    utils_mod = sys.modules.get("vllm_torchtpu.utils")
    if utils_mod is None:
        utils_mod = types.ModuleType("vllm_torchtpu.utils")
        monkeypatch.setitem(sys.modules, "vllm_torchtpu.utils", utils_mod)

    def _spy_sync(tensors: list[Any], wait: bool = True) -> None:
        del tensors, wait
        gc.collect()
        sync_snapshots.append(tuple(r() is not None for r in intermediate_refs))  # type: ignore[arg-type]

    monkeypatch.setattr(utils_mod, "synchronize_tensors", _spy_sync, raising=False)

    abs_mod = types.ModuleType("vllm_omni.diffusion.attention.backends.abstract")
    abs_mod.AttentionMetadata = lambda **kw: SimpleNamespace(**kw)  # type: ignore[attr-defined]
    abs_mod.VideoTokenLayout = lambda **kw: SimpleNamespace(**kw)  # type: ignore[attr-defined]
    wan_mod = types.ModuleType("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer")
    wan_mod.WanTransformerBlock = WanTransformerBlock  # type: ignore[attr-defined]
    for m_name, mod in (
        ("vllm_omni", types.ModuleType("vllm_omni")),
        ("vllm_omni.diffusion", types.ModuleType("vllm_omni.diffusion")),
        (
            "vllm_omni.diffusion.attention",
            types.ModuleType("vllm_omni.diffusion.attention"),
        ),
        (
            "vllm_omni.diffusion.attention.backends",
            types.ModuleType("vllm_omni.diffusion.attention.backends"),
        ),
        ("vllm_omni.diffusion.attention.backends.abstract", abs_mod),
        ("vllm_omni.diffusion.models", types.ModuleType("vllm_omni.diffusion.models")),
        (
            "vllm_omni.diffusion.models.wan2_2",
            types.ModuleType("vllm_omni.diffusion.models.wan2_2"),
        ),
        ("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer", wan_mod),
    ):
        monkeypatch.setitem(sys.modules, m_name, mod)

    seen_gamma_args: list[tuple[str, torch.dtype]] = []

    def _spy_jax_op(name: str, fn: Any) -> Any:
        del fn

        def _runner(*args: Any) -> Any:
            seen_gamma_args.append((name, args[-2].dtype))
            intermediate_refs.append(weakref.ref(args[0]))
            res_t = _tpu(torch.ones(batch, sq, dim, dtype=torch.bfloat16))
            intermediate_refs.append(weakref.ref(res_t))
            return res_t

        _runner.register_fake = lambda f: f
        return _runner

    monkeypatch.setattr(
        cross_attn_subblock,
        "_get_torch_pallas",
        lambda: SimpleNamespace(jax_op=_spy_jax_op),
    )
    monkeypatch.setattr(
        cross_attn_subblock, "_uses_tpu_flash_backend", lambda pref: True
    )
    cross_attn_subblock._cross_attn_subblock_op.cache_clear()

    monkeypatch.setenv(oproj_xattn.WAN_MK_OPROJ_REVA2A_ENV, "1")
    monkeypatch.setenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_ENV, "1")
    monkeypatch.setenv(cross_attn_subblock.WAN_MK_CROSS_ATTN_LN2_MODE_ENV, "jax")
    monkeypatch.setenv(cross_attn_subblock.WAN_CROSS_ATTN_SINGLE_MOD_ENV, "1")

    oproj_xattn.patch_wan_mk_oproj_xattn()
    cross_attn_subblock.patch_wan_cross_attn_subblock()

    blk = WanTransformerBlock()
    x = _tpu(torch.zeros(batch, sq, dim, dtype=torch.bfloat16))
    enc = _tpu(torch.zeros(batch, skv, dim, dtype=torch.bfloat16))
    temb = _tpu(torch.zeros(1, 6, dim, dtype=torch.bfloat16))
    rot = (_tpu(torch.zeros(1, sq, 64)), _tpu(torch.zeros(1, sq, 64)))
    out = blk(x, enc, temb, rot)
    assert out.shape == x.shape
    assert len(seen_gamma_args) == 1
    assert "_gm" in seen_gamma_args[0][0]
    assert seen_gamma_args[0][1] == torch.bfloat16
    assert sync_snapshots == [(False, False)]
    cross_attn_subblock._cross_attn_subblock_op.cache_clear()
