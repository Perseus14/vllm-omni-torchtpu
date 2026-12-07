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
"""CPU unit tests for 128-lane sequence padding on Wan Ring attention."""

from __future__ import annotations

import math
import sys
import types
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_omni_torchtpu.patches import wan_seq_pad


class _FakeTpuTensor(torch.Tensor):
    """CPU tensor subclass reporting ``device.type == 'tpu'`` for hook tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor) -> _FakeTpuTensor:
        return torch.Tensor._make_subclass(cls, data, require_grad=data.requires_grad)

    @property
    def device(self) -> Any:
        return types.SimpleNamespace(type="tpu")

    @classmethod
    def __torch_function__(
        cls,
        func: Any,
        types_: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        def _unwrap(v: Any) -> Any:
            if isinstance(v, _FakeTpuTensor):
                return v.as_subclass(torch.Tensor)
            if isinstance(v, (tuple, list)):
                return type(v)(_unwrap(x) for x in v)
            return v

        def _rewrap(v: Any) -> Any:
            if isinstance(v, torch.Tensor) and not isinstance(v, _FakeTpuTensor):
                return _FakeTpuTensor(v)
            if isinstance(v, (tuple, list)):
                return type(v)(_rewrap(x) for x in v)
            return v

        u_args = tuple(_unwrap(a) for a in args)
        u_kwargs = {k: _unwrap(v) for k, v in (kwargs or {}).items()}
        return _rewrap(func(*u_args, **u_kwargs))


def _make_mock_block(
    dim: int,
    *,
    ring_size: int = 4,
    uly_size: int = 1,
    seen_shapes: list[tuple[int, int, int | None]] | None = None,
    raise_on_forward: bool = False,
) -> nn.Module:
    class _MockBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_q = nn.Parameter(torch.randn(dim, dim, dtype=torch.bfloat16) * 0.05)
            self.w_k = nn.Parameter(torch.randn(dim, dim, dtype=torch.bfloat16) * 0.05)
            self.w_v = nn.Parameter(torch.randn(dim, dim, dtype=torch.bfloat16) * 0.05)
            self.w_ffn = nn.Parameter(
                torch.randn(dim, dim, dtype=torch.bfloat16) * 0.05
            )
            sp_group = types.SimpleNamespace(
                ring_world_size=ring_size,
                ulysses_world_size=uly_size,
            )
            ring_runner = types.SimpleNamespace(
                _sp_group=sp_group,
                attn_backend_pref="tpu_flash_attn",
            )
            no_parallel = object()
            attn_layer = types.SimpleNamespace(
                use_ring=ring_size > 1,
                ring_runner=ring_runner,
                causal=False,
                _explicit_cross_contract=False,
                is_paged_kv_active=lambda: False,
                _get_active_parallel_strategy=lambda: types.SimpleNamespace(
                    name="ring"
                ),
                _no_parallel_strategy=no_parallel,
            )
            self.attn1 = types.SimpleNamespace(head_dim=128, attn=attn_layer)

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            temb: torch.Tensor,
            rotary_emb: tuple[torch.Tensor, torch.Tensor],
            hidden_states_mask: torch.Tensor | None = None,
            vsa_dit_seq_shape: Any = None,
            preserve_vsa_all_blocks: bool = False,
        ) -> torch.Tensor:
            del encoder_hidden_states, hidden_states_mask, vsa_dit_seq_shape
            del preserve_vsa_all_blocks
            if raise_on_forward:
                raise RuntimeError("boom")
            real_seq = wan_seq_pad.get_active_wan_real_seq_len()
            if seen_shapes is not None:
                seen_shapes.append(
                    (
                        int(hidden_states.shape[1]),
                        int(rotary_emb[0].shape[1]),
                        real_seq,
                    )
                )
            x = hidden_states.as_subclass(torch.Tensor)
            t = temb.as_subclass(torch.Tensor)
            cos = rotary_emb[0].as_subclass(torch.Tensor)
            # Token-wise AdaLN-like modulation + masked self-attention + FFN.
            x_norm = F.layer_norm(x.float(), (dim,), eps=1e-6).to(torch.bfloat16)
            x_mod = x_norm * (1.0 + t[:, :1, :]) + t[:, 1:2, :]
            q = (x_mod @ self.w_q).float()
            k = (x_mod @ self.w_k).float()
            v = (x_mod @ self.w_v).float()
            # Apply rotary-like elementwise modulation using cos.
            q = q * (1.0 + cos[:, :, 0, :1].float())
            k = k * (1.0 + cos[:, :, 0, :1].float())
            kv_len = real_seq if real_seq is not None else x.shape[1]
            scores = torch.matmul(q, k[:, :kv_len, :].transpose(-1, -2)) / math.sqrt(
                dim
            )
            probs = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, v[:, :kv_len, :]).to(torch.bfloat16)
            h = x + attn_out
            h = h + (h @ self.w_ffn)
            return _FakeTpuTensor(h)

    return _MockBlock()


class _MockWanTransformer(nn.Module):
    def __init__(self, blocks: list[nn.Module]) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.start_layer = 0
        self.end_layer = len(blocks)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        hidden_states_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for block in self.blocks[self.start_layer : self.end_layer]:
            hidden_states = block(
                hidden_states,
                encoder_hidden_states,
                temb,
                rotary_emb,
                hidden_states_mask,
                None,
                False,
            )
        return hidden_states


def _patch_mock_wan_module(monkeypatch: pytest.MonkeyPatch, cls: type) -> None:
    mod_name = "vllm_omni.diffusion.models.wan2_2.wan2_2_transformer"
    parts = mod_name.split(".")
    for idx in range(1, len(parts) + 1):
        sub = ".".join(parts[:idx])
        if sub not in sys.modules:
            monkeypatch.setitem(sys.modules, sub, types.ModuleType(sub))
    monkeypatch.setattr(
        sys.modules[mod_name], "WanTransformer3DModel", cls, raising=False
    )


def test_patch_gated_and_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    class _DummyModel(_MockWanTransformer):
        pass

    _patch_mock_wan_module(monkeypatch, _DummyModel)
    orig = _DummyModel.forward

    monkeypatch.delenv(wan_seq_pad.WAN_SEQ_PAD_ENV, raising=False)
    assert wan_seq_pad.apply_wan_seq_pad_patch() is False
    assert _DummyModel.forward is orig

    monkeypatch.setenv(wan_seq_pad.WAN_SEQ_PAD_ENV, "0")
    assert wan_seq_pad.apply_wan_seq_pad_patch() is False
    assert _DummyModel.forward is orig

    monkeypatch.setenv(wan_seq_pad.WAN_SEQ_PAD_ENV, "1")
    assert wan_seq_pad.apply_wan_seq_pad_patch() is True
    patched = _DummyModel.forward
    assert patched is not orig
    assert getattr(patched, wan_seq_pad._PATCHED, False) is True

    # Idempotent.
    assert wan_seq_pad.apply_wan_seq_pad_patch() is False
    assert _DummyModel.forward is patched


def test_seq_pad_exact_parity_and_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni_torchtpu import attention

    monkeypatch.setattr(attention, "_ici_ring_kernel_hw_supported", lambda: True)
    monkeypatch.setattr(
        attention, "uses_tpu_flash_diffusion_backend", lambda pref: True
    )
    # Allow testing with a small sequence > 256 without allocating 4096+ tokens.
    monkeypatch.setattr(attention, "_SHORT_SHARD_2D_RING_MAX", 128)

    torch.manual_seed(0)
    dim = 128
    real_seq = 300  # 300 % 128 == 44 -> pads to 384
    padded_seq = 384

    seen: list[tuple[int, int, int | None]] = []
    blocks = [_make_mock_block(dim, ring_size=4, seen_shapes=seen) for _ in range(3)]
    model = _MockWanTransformer(blocks)

    x = _FakeTpuTensor(torch.randn(1, real_seq, dim, dtype=torch.bfloat16))
    enc = _FakeTpuTensor(torch.randn(1, 16, dim, dtype=torch.bfloat16))
    temb = _FakeTpuTensor(torch.randn(1, 6, dim, dtype=torch.bfloat16))
    cos = _FakeTpuTensor(torch.randn(1, real_seq, 1, 64, dtype=torch.bfloat16))
    sin = _FakeTpuTensor(torch.randn(1, real_seq, 1, 64, dtype=torch.bfloat16))

    with torch.no_grad():
        ref_out = model(x, enc, temb, (cos, sin))
    assert seen == [(real_seq, real_seq, None)] * 3
    seen.clear()

    # Now enable patch on a subclass so we don't pollute other tests.
    class _PatchedModel(_MockWanTransformer):
        pass

    _patch_mock_wan_module(monkeypatch, _PatchedModel)
    monkeypatch.setenv(wan_seq_pad.WAN_SEQ_PAD_ENV, "1")
    assert wan_seq_pad.apply_wan_seq_pad_patch() is True

    patched_model = _PatchedModel(blocks)
    with torch.no_grad():
        pad_out = patched_model(x, enc, temb, (cos, sin))

    assert tuple(pad_out.shape) == (1, real_seq, dim)
    assert seen == [(padded_seq, padded_seq, real_seq)] * 3
    assert wan_seq_pad.get_active_wan_real_seq_len() is None
    assert torch.equal(
        pad_out.as_subclass(torch.Tensor),
        ref_out.as_subclass(torch.Tensor),
    )

    # Verify exception cleans up contextvar.
    boom_blocks = [
        _make_mock_block(dim, ring_size=4),
        _make_mock_block(dim, ring_size=4, raise_on_forward=True),
    ]
    boom_model = _PatchedModel(boom_blocks)
    with pytest.raises(RuntimeError, match="boom"), torch.no_grad():
        boom_model(x, enc, temb, (cos, sin))
    assert wan_seq_pad.get_active_wan_real_seq_len() is None


def test_ring_prep_valid_seq_len_bit_exact_interpret() -> None:
    """Pallas interpret-mode check: padded qkv + valid_seq_len == unpadded qkv."""
    pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from vllm_omni_torchtpu.kernels.diffusion_attention import ring_prep

    rng = np.random.default_rng(7)
    batch = 1
    real_seq = 300
    padded_seq = 384
    num_heads = 2
    head_dim = 128
    dim = num_heads * head_dim

    qkv_real = jnp.asarray(
        rng.standard_normal((batch, real_seq, 3 * dim)), dtype=jnp.bfloat16
    )
    # Fill pad rows with large garbage values to prove they are masked out!
    qkv_pad = jnp.concatenate(
        [
            qkv_real,
            jnp.full((batch, padded_seq - real_seq, 3 * dim), 50.0, dtype=jnp.bfloat16),
        ],
        axis=1,
    )
    wq = jnp.asarray(rng.uniform(0.5, 1.5, (dim,)), dtype=jnp.bfloat16)
    wk = jnp.asarray(rng.uniform(0.5, 1.5, (dim,)), dtype=jnp.bfloat16)
    cos_real = jnp.asarray(
        rng.uniform(-1.0, 1.0, (1, real_seq, head_dim)), jnp.bfloat16
    )
    sin_real = jnp.asarray(
        rng.uniform(-1.0, 1.0, (1, real_seq, head_dim)), jnp.bfloat16
    )
    cos_pad = jnp.pad(cos_real, ((0, 0), (0, padded_seq - real_seq), (0, 0)))
    sin_pad = jnp.pad(sin_real, ((0, 0), (0, padded_seq - real_seq), (0, 0)))

    for per_q_block in (False, True):
        ref = ring_prep.qk_norm_rope_ring_prep(
            qkv_real,
            wq,
            wk,
            cos_real,
            sin_real,
            eps_q=1e-6,
            eps_k=1e-6,
            head_dim=head_dim,
            s_pad_q=512,
            s_pad_kv=512,
            score_scale=0.125,
            per_q_block=per_q_block,
            q_block_size=256 if per_q_block else None,
            interpret=True,
        )
        got = ring_prep.qk_norm_rope_ring_prep(
            qkv_pad,
            wq,
            wk,
            cos_pad,
            sin_pad,
            eps_q=1e-6,
            eps_k=1e-6,
            head_dim=head_dim,
            s_pad_q=512,
            s_pad_kv=512,
            score_scale=0.125,
            valid_seq_len=real_seq,
            per_q_block=per_q_block,
            q_block_size=256 if per_q_block else None,
            interpret=True,
        )
        assert len(ref) == len(got)
        for idx, (r_arr, g_arr) in enumerate(zip(ref, got)):
            np.testing.assert_array_equal(
                np.asarray(g_arr, dtype=np.float32),
                np.asarray(r_arr, dtype=np.float32),
                err_msg=f"Mismatch at output {idx} (per_q_block={per_q_block})",
            )
