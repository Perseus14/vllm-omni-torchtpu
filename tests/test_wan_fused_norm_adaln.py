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
"""Unit tests for opt-in single-pass D-minor Pallas LayerNorm + AdaLN."""

from __future__ import annotations

import sys
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_omni_torchtpu.kernels.wan_norm_adaln import wan_layer_norm_adaln


def _cpu_arr(t: torch.Tensor) -> jax.Array:
    dev = jax.local_devices(backend="cpu")[0]
    if t.dtype == torch.bfloat16:
        arr = jnp.asarray(t.float().numpy(), dtype=jnp.bfloat16)
    else:
        arr = jnp.asarray(t.numpy(), dtype=jnp.float32)
    return jax.device_put(arr, dev)


def _to_torch(arr: jax.Array, dtype: torch.dtype) -> torch.Tensor:
    out = torch.from_numpy(np.array(arr, dtype=np.float32, copy=True))
    return out.to(dtype)


@pytest.mark.parametrize(
    ("batch", "seq_len", "dim", "mod_shape"),
    [
        (1, 512, 256, (1, 1, 256)),
        (1, 100, 512, (512,)),
        (2, 64, 512, (2, 1, 512)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_wan_adaln_kernel_cpu_interpret_parity(
    batch: int,
    seq_len: int,
    dim: int,
    mod_shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(0)
    x = torch.randn(batch, seq_len, dim, dtype=dtype) * 2.0 + 0.5
    scale = torch.randn(*mod_shape, dtype=dtype) * 0.25
    shift = torch.randn(*mod_shape, dtype=dtype) * 0.5
    eps = 1e-6

    ln = F.layer_norm(x.float(), (dim,), None, None, eps).to(dtype)
    ref = ln * (1 + scale) + shift

    out = _to_torch(
        wan_layer_norm_adaln(
            _cpu_arr(x),
            _cpu_arr(scale),
            _cpu_arr(shift),
            eps=eps,
            has_adaln=True,
            has_weight=False,
            has_bias=False,
            block_rows=64,
            sub_rows=16,
            chunk_c=128,
            interpret=True,
        ),
        dtype,
    )
    if dtype == torch.bfloat16:
        torch.testing.assert_close(out, ref, atol=3e-2, rtol=2e-2)
    else:
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("batch", "seq_len", "dim"),
    [(1, 512, 512), (1, 100, 256)],
)
def test_wan_layernorm_kernel_cpu_interpret_parity(
    batch: int, seq_len: int, dim: int
) -> None:
    torch.manual_seed(1)
    x = torch.randn(batch, seq_len, dim, dtype=torch.bfloat16) * 2.0
    weight = torch.randn(dim, dtype=torch.float32) * 0.5 + 1.0
    bias = torch.randn(dim, dtype=torch.float32) * 0.2
    eps = 1e-6

    ref = F.layer_norm(x.float(), (dim,), weight.float(), bias.float(), eps).to(
        torch.bfloat16
    )
    out = _to_torch(
        wan_layer_norm_adaln(
            _cpu_arr(x),
            _cpu_arr(weight),
            _cpu_arr(bias),
            eps=eps,
            has_adaln=False,
            has_weight=True,
            has_bias=True,
            block_rows=64,
            sub_rows=16,
            chunk_c=128,
            interpret=True,
        ),
        torch.bfloat16,
    )
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=2e-2)


def test_wan_adaln_lowering_layout_constraint_and_no_partition_id() -> None:
    x_spec = jax.ShapeDtypeStruct((1, 512, 512), jnp.bfloat16)
    s_spec = jax.ShapeDtypeStruct((1, 1, 512), jnp.bfloat16)
    sh_spec = jax.ShapeDtypeStruct((1, 1, 512), jnp.bfloat16)

    exported = jax.export.export(
        jax.jit(
            lambda a, b, c: wan_layer_norm_adaln(
                a,
                b,
                c,
                eps=1e-6,
                has_adaln=True,
                has_weight=False,
                has_bias=False,
                interpret=False,
            )
        ),
        platforms=["tpu"],
        disabled_checks=[jax.export.DisabledSafetyCheck.custom_call("ALL")],
    )(x_spec, s_spec, sh_spec)
    mlir = str(exported.mlir_module())
    assert "LayoutConstraint" in mlir
    assert "[2, 1, 0]" in mlir
    assert "tpu_custom_call" in mlir
    assert "stablehlo.partition_id" not in mlir


class _FakeAdaLayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.elementwise_affine = False

    def forward(
        self, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
    ) -> torch.Tensor:
        return (
            F.layer_norm(x.float(), (x.shape[-1],), None, None, self.eps).to(x.dtype)
            * (1 + scale)
            + shift
        )


class _FakeLayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            x.float(), (x.shape[-1],), self.weight.float(), self.bias.float(), self.eps
        ).to(x.dtype)


class _FakeWanTransformerBlock(nn.Module):
    def __init__(self, dim: int, cross_attn_norm: bool = True) -> None:
        super().__init__()
        self.norm1 = _FakeAdaLayerNorm(dim)
        self.norm2 = _FakeLayerNorm(dim) if cross_attn_norm else nn.Identity()
        self.norm3 = _FakeAdaLayerNorm(dim)

    def forward(
        self, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
    ) -> torch.Tensor:
        h = self.norm1(x, scale, shift)
        h = self.norm2(h)
        return self.norm3(h, scale, shift)


def _install_fake_wan_block(monkeypatch: pytest.MonkeyPatch):
    wan_mod = types.ModuleType("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer")
    wan_mod.WanTransformerBlock = _FakeWanTransformerBlock  # type: ignore[attr-defined]
    for name, mod in [
        ("vllm_omni", types.ModuleType("vllm_omni")),
        ("vllm_omni.diffusion", types.ModuleType("vllm_omni.diffusion")),
        ("vllm_omni.diffusion.models", types.ModuleType("vllm_omni.diffusion.models")),
        (
            "vllm_omni.diffusion.models.wan2_2",
            types.ModuleType("vllm_omni.diffusion.models.wan2_2"),
        ),
        ("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer", wan_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)
    return _FakeWanTransformerBlock


def test_patch_wan_fused_norm_adaln_default_off_opt_in_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni_torchtpu import patches

    blk_cls = _install_fake_wan_block(monkeypatch)
    orig_blk_fwd = blk_cls.forward

    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_FUSED_NORM_ADALN", raising=False)
    patches._patch_wan_fused_norm_adaln()
    assert blk_cls.forward is orig_blk_fwd

    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_FUSED_NORM_ADALN", "1")
    patches._patch_wan_fused_norm_adaln()
    patched_fwd = blk_cls.forward
    assert patched_fwd is not orig_blk_fwd
    # Idempotent re-application.
    patches._patch_wan_fused_norm_adaln()
    assert blk_cls.forward is patched_fwd

    # CPU tensors must fall back to native forward without touching identity norm2.
    blk_id = blk_cls(dim=128, cross_attn_norm=False).to(torch.bfloat16)
    x = torch.randn(1, 16, 128, dtype=torch.bfloat16)
    s = torch.randn(1, 1, 128, dtype=torch.bfloat16)
    sh = torch.randn(1, 1, 128, dtype=torch.bfloat16)
    with torch.no_grad():
        y = blk_id(x, s, sh)
    assert y.shape == x.shape
    assert isinstance(blk_id.norm2, nn.Identity)


def test_patch_wan_fused_norm_adaln_routes_tpu_shapes_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni_torchtpu import patches

    blk_cls = _install_fake_wan_block(monkeypatch)
    monkeypatch.setenv("VLLM_OMNI_TPU_WAN_FUSED_NORM_ADALN", "1")
    patches._patch_wan_fused_norm_adaln()

    calls: list[tuple[str, tuple[int, ...], float]] = []
    monkeypatch.setattr(
        patches,
        "_wan_adaln_op",
        lambda: lambda x, s, sh, eps: calls.append(("adaln", tuple(x.shape), eps)) or x,
    )
    monkeypatch.setattr(
        patches,
        "_wan_layernorm_op",
        lambda: lambda x, w, b, eps: calls.append(("ln", tuple(x.shape), eps)) or x,
    )

    class _FakeTpuTensor(torch.Tensor):
        @property
        def device(self):  # type: ignore[override]
            return types.SimpleNamespace(type="tpu")

    def _as_tpu(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeTpuTensor)

    blk = blk_cls(dim=256, cross_attn_norm=True)
    blk.norm2.weight = nn.Parameter(_as_tpu(blk.norm2.weight.data))
    blk.norm2.bias = nn.Parameter(_as_tpu(blk.norm2.bias.data))

    # Supported 3D D % 128 == 0, S >= 8 shape routes norm1/norm2/norm3 to Pallas.
    x_ok = _as_tpu(torch.randn(1, 16, 256, dtype=torch.bfloat16))
    s_ok = _as_tpu(torch.randn(1, 1, 256, dtype=torch.bfloat16))
    sh_ok = _as_tpu(torch.randn(1, 1, 256, dtype=torch.bfloat16))
    blk(x_ok, s_ok, sh_ok)
    assert calls == [
        ("adaln", (1, 16, 256), 1e-6),
        ("ln", (1, 16, 256), 1e-6),
        ("adaln", (1, 16, 256), 1e-6),
    ]

    # TI2V-style per-token (B, S, D) falls back for AdaLN while norm2 still routes.
    calls.clear()
    s_ti2v = _as_tpu(torch.randn(1, 16, 256, dtype=torch.bfloat16))
    sh_ti2v = _as_tpu(torch.randn(1, 16, 256, dtype=torch.bfloat16))
    blk2 = blk_cls(dim=256, cross_attn_norm=True)
    blk2.norm2.weight = nn.Parameter(_as_tpu(blk2.norm2.weight.data))
    blk2.norm2.bias = nn.Parameter(_as_tpu(blk2.norm2.bias.data))
    fallbacks: list[str] = []
    monkeypatch.setattr(
        blk2.norm1, "forward", lambda x, s, sh: fallbacks.append("norm1") or x
    )
    monkeypatch.setattr(
        blk2.norm3, "forward", lambda x, s, sh: fallbacks.append("norm3") or x
    )
    blk2(x_ok, s_ti2v, sh_ti2v)
    assert calls == [("ln", (1, 16, 256), 1e-6)]
    assert fallbacks == ["norm1", "norm3"]

    # S < 8 falls back cleanly without hitting Pallas.
    calls.clear()
    fallbacks.clear()
    x_short = _as_tpu(torch.randn(1, 4, 256, dtype=torch.bfloat16))
    monkeypatch.setattr(blk2.norm2, "forward", lambda x: fallbacks.append("norm2") or x)
    blk2(x_short, s_ok, sh_ok)
    assert calls == []
    assert fallbacks == ["norm1", "norm2", "norm3"]
