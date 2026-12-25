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
"""CPU unit tests for the WanTransformerBlock Pallas LayerNorm/AdaLN patch."""

from __future__ import annotations

import ast
import inspect
import sys
import textwrap
import types
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from vllm_omni_torchtpu.patches import wan_ffn_megakernel, wan_norm_adaln


def test_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(wan_norm_adaln.WAN_NORM_ADALN_ENV, raising=False)
    assert not wan_norm_adaln.wan_norm_adaln_enabled()
    assert wan_norm_adaln.patch_wan_norm_adaln() is False


def test_wrap_wan_norm1_raises_on_structure_drift() -> None:
    with pytest.raises(AttributeError):
        wan_norm_adaln._wrap_wan_norm1(SimpleNamespace(forward=lambda: None))

    with pytest.raises(ValueError, match="elementwise_affine=False"):
        wan_norm_adaln._wrap_wan_norm1(nn.LayerNorm(128, elementwise_affine=True))


def test_wrap_wan_norm1_falls_back_on_cpu_and_is_idempotent() -> None:
    norm1 = _FakeAdaLayerNorm()
    x = torch.randn(1, 16, 128)
    scale, shift = torch.randn(1, 1, 128), torch.randn(1, 1, 128)
    ref = norm1(x, scale, shift)

    wan_norm_adaln._wrap_wan_norm1(norm1)
    wrapped_fwd = norm1.forward
    wan_norm_adaln._wrap_wan_norm1(norm1)  # no-op
    assert norm1.forward is wrapped_fwd
    assert torch.equal(norm1(x, scale, shift), ref)


_EPS = 1e-6


def _ref_adaln(
    x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
) -> torch.Tensor:
    # vLLM-Omni AdaLayerNorm.forward_native: LayerNorm.forward_native (FP32
    # layer_norm cast back to x.dtype), then (1 + scale) and shift in torch
    # dtype promotion.
    ln = F.layer_norm(x.float(), (x.shape[-1],), eps=_EPS).to(x.dtype)
    return ln * (1 + scale) + shift


def _ref_affine(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x.float(), (x.shape[-1],), w.float(), b.float(), _EPS).to(
        x.dtype
    )


class _FakeAdaLayerNorm(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.eps = _EPS
        self.elementwise_affine = False

    def forward(
        self, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
    ) -> torch.Tensor:
        return _ref_adaln(x, scale, shift)


class _FakeAffineLayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return _ref_affine(x, self.weight, self.bias)


def _to_jax(t: torch.Tensor) -> Any:
    import jax.numpy as jnp

    jdt = jnp.bfloat16 if t.dtype == torch.bfloat16 else jnp.float32
    return jnp.asarray(t.detach().float().numpy(), dtype=jdt)


def _to_torch(a: Any, dtype: torch.dtype) -> torch.Tensor:
    return torch.from_numpy(np.array(a, dtype=np.float32)).to(dtype)


@pytest.fixture
def fake_tpu(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Pretend tensors are on TPU; run the jax_ops' kernels in interpret mode."""
    from vllm_omni_torchtpu.kernels import wan_norm_adaln as kernel

    calls: list[str] = []

    def adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float):
        calls.append("adaln")
        out = kernel.wan_layer_norm_adaln(
            _to_jax(x),
            _to_jax(scale),
            _to_jax(shift),
            eps=eps,
            has_adaln=True,
            interpret=True,
        )
        return _to_torch(out, x.dtype)

    monkeypatch.setattr(wan_norm_adaln, "_on_tpu", lambda t: True)
    monkeypatch.setattr(wan_norm_adaln, "_wan_adaln_op", lambda: adaln)
    monkeypatch.setattr(
        wan_norm_adaln,
        "synchronize_tensors",
        lambda tensors, wait: calls.append(f"sync(wait={wait})"),
    )
    return calls


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("mod_shape", [(2, 1, 256), (1, 256), (256,)])
def test_wrapped_norm1_matches_stock_adaln(
    fake_tpu: list[str], dtype: torch.dtype, mod_shape: tuple[int, ...]
) -> None:
    torch.manual_seed(0)
    norm1 = _FakeAdaLayerNorm()
    x = torch.randn(2, 40, 256).to(dtype)
    # Distinct scale/shift magnitudes so swapped arguments would fail.
    scale = (torch.randn(mod_shape) * 0.5).to(dtype)
    shift = (torch.randn(mod_shape) * 2.0 + 1.0).to(dtype)
    with torch.no_grad():
        ref = norm1(x, scale, shift)
        wan_norm_adaln._wrap_wan_norm1(norm1)
        got = norm1(x, scale, shift)
    assert fake_tpu == ["adaln"]
    assert got.dtype == dtype
    # BF16: one-ulp rounding flips in the BF16 LN output are allowed.
    atol = 6e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(got.float(), ref.float(), rtol=0, atol=atol)


def _affine_norm2(dtype: torch.dtype) -> nn.LayerNorm:
    norm2 = _FakeAffineLayerNorm(256, eps=_EPS).to(dtype)
    with torch.no_grad():
        norm2.weight.copy_(torch.randn(256) * 0.5 + 1.0)
        norm2.bias.copy_(torch.randn(256))
    return norm2


@pytest.mark.parametrize(
    ("x_shape", "x_dtype", "mod_shape", "mod_dtype", "grad"),
    [
        ((2, 40, 256), torch.bfloat16, (2, 1, 256), torch.float32, False),  # dtype
        ((2, 40, 256), torch.bfloat16, (2, 40, 256), torch.bfloat16, False),  # ti2v
        # (B, D) with B > 1 broadcasts over S in torch (per-token when S == B),
        # not per-sample, so it must take the stock path.
        ((8, 8, 256), torch.bfloat16, (8, 256), torch.bfloat16, False),
        ((2, 4, 256), torch.bfloat16, (2, 1, 256), torch.bfloat16, False),  # S < 8
        ((2, 40, 200), torch.bfloat16, (2, 1, 200), torch.bfloat16, False),  # D
        ((2, 40, 256), torch.float16, (2, 1, 256), torch.float16, False),  # fp16
        ((2, 40, 256), torch.bfloat16, (2, 1, 256), torch.bfloat16, True),  # grad
    ],
)
def test_wrapped_norm1_falls_back(
    fake_tpu: list[str],
    x_shape: tuple[int, ...],
    x_dtype: torch.dtype,
    mod_shape: tuple[int, ...],
    mod_dtype: torch.dtype,
    grad: bool,
) -> None:
    norm1 = _FakeAdaLayerNorm()
    x = torch.randn(x_shape).to(x_dtype)
    scale = torch.randn(mod_shape).to(mod_dtype)
    shift = torch.randn(mod_shape).to(mod_dtype)
    wan_norm_adaln._wrap_wan_norm1(norm1)
    with torch.set_grad_enabled(grad):
        got = norm1(x, scale, shift)
        ref = _ref_adaln(x, scale, shift)
    assert fake_tpu == []
    assert torch.equal(got, ref)


class _Meta(SimpleNamespace):
    pass


def _stock_block_forward(
    self: Any,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    rotary_emb: Any,
    hidden_states_mask: torch.Tensor | None = None,
    vsa_dit_seq_shape: tuple[int, int, int] | None = None,
    preserve_vsa_all_blocks: bool = False,
) -> torch.Tensor:
    """vLLM-Omni 0.34.0 WanTransformerBlock.forward, 3D temb path."""
    shift, scale, gate, c_shift, c_scale, c_gate = (
        self.scale_shift_table + temb
    ).chunk(6, dim=1)
    norm = self.norm1(hidden_states, scale, shift).type_as(hidden_states)
    extra: dict[str, Any] = {}
    layout = None
    if vsa_dit_seq_shape is not None:
        extra["vsa_dit_seq_shape"] = vsa_dit_seq_shape
        grid = tuple(int(d) for d in vsa_dit_seq_shape)
        layout = _Meta(prefix_len=0, latent_grid=grid, used_len=int(np.prod(grid)))
    if preserve_vsa_all_blocks:
        extra["preserve_vsa_all_blocks"] = True
    meta = _Meta(attn_mask=hidden_states_mask, extra=extra, video_layout=layout)
    attn_output = self.attn1(norm, rotary_emb, meta)
    hidden_states = (hidden_states + attn_output * gate).type_as(hidden_states)
    norm = self.norm2(hidden_states).type_as(hidden_states)
    hidden_states = hidden_states + self.attn2(norm, encoder_hidden_states, None)
    norm = self.norm3(hidden_states, c_scale, c_shift).type_as(hidden_states)
    return (hidden_states + self.ffn(norm) * c_gate).type_as(hidden_states)


class _FakeAttn(nn.Module):
    def __init__(self, seen: list[Any] | None = None) -> None:
        super().__init__()
        self.proj = nn.Linear(256, 256)
        self.seen = seen

    def forward(self, x: torch.Tensor, ctx: Any, meta: Any) -> torch.Tensor:
        if self.seen is not None:
            self.seen.append(meta)
        out = self.proj(x)
        return out + ctx.mean() if isinstance(ctx, torch.Tensor) else out


def _install_fake_block_module(monkeypatch: pytest.MonkeyPatch) -> type:
    class WanTransformerBlock(nn.Module):
        def __init__(self, cross_attn_norm: bool, seen: list[Any]) -> None:
            super().__init__()
            self.norm1 = _FakeAdaLayerNorm()
            self.attn1 = _FakeAttn(seen)
            self.norm2 = (
                _affine_norm2(torch.float32) if cross_attn_norm else nn.Identity()
            )
            self.attn2 = _FakeAttn()
            self.norm3 = _FakeAdaLayerNorm()
            self.ffn = nn.Linear(256, 256)
            self.scale_shift_table = nn.Parameter(torch.randn(1, 6, 256) * 0.1)

        forward = _stock_block_forward

    mod = types.ModuleType("vllm_omni.diffusion.models.wan2_2.wan2_2_transformer")
    mod.WanTransformerBlock = WanTransformerBlock  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    abstract = types.ModuleType("vllm_omni.diffusion.attention.backends.abstract")
    abstract.AttentionMetadata = _Meta  # type: ignore[attr-defined]
    abstract.VideoTokenLayout = _Meta  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, abstract.__name__, abstract)
    return WanTransformerBlock


@pytest.mark.parametrize("cross_attn_norm", [True, False])
@pytest.mark.parametrize("vsa", [None, (2, 3, 4)])
def test_patched_block_matches_stock_forward(
    monkeypatch: pytest.MonkeyPatch,
    fake_tpu: list[str],
    cross_attn_norm: bool,
    vsa: tuple[int, int, int] | None,
) -> None:
    monkeypatch.setenv(wan_norm_adaln.WAN_NORM_ADALN_ENV, "1")
    block_cls = _install_fake_block_module(monkeypatch)
    torch.manual_seed(2)
    seen: list[Any] = []
    block = block_cls(cross_attn_norm, seen)
    x = torch.randn(1, 24, 256)
    ctx = torch.randn(1, 8, 256)
    temb = torch.randn(1, 6, 256)
    args = (x, ctx, temb, None, None, vsa, vsa is not None)
    with torch.no_grad():
        ref = block(*args)
        assert wan_norm_adaln.patch_wan_norm_adaln() is True
        assert wan_norm_adaln.patch_wan_norm_adaln() is False
        got = block(*args)
    assert fake_tpu == ["sync(wait=False)", "adaln", "sync(wait=False)"]
    assert getattr(block.norm1.forward, wan_norm_adaln._WRAPPED, False)
    assert not getattr(block.norm3.forward, wan_norm_adaln._WRAPPED, False)
    assert seen[0] == seen[1]  # same attention metadata as stock
    torch.testing.assert_close(got, ref, rtol=0, atol=1e-4)


def test_patched_block_4d_temb_runs_stock_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(wan_norm_adaln.WAN_NORM_ADALN_ENV, "1")
    block_cls = _install_fake_block_module(monkeypatch)
    sentinel = torch.zeros(1)
    block_cls._tpu_orig_norm_adaln_forward = lambda self, *a: sentinel
    monkeypatch.setattr(block_cls, "forward", wan_norm_adaln._fused_norm_block_forward)
    block = block_cls(True, [])
    temb = torch.randn(1, 24, 6, 256)
    assert block(torch.randn(1, 24, 256), None, temb, None) is sentinel


class _FakeTpuTensor(torch.Tensor):
    """CPU tensor subclass reporting ``device.type == 'tpu'`` for FFN hook tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor) -> _FakeTpuTensor:
        return torch.Tensor._make_subclass(cls, data, require_grad=data.requires_grad)

    @property
    def device(self) -> Any:
        return SimpleNamespace(type="tpu")

    @classmethod
    def __torch_function__(
        cls,
        func: Any,
        types_: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if (
            func is torch.Tensor.type_as
            and len(args) == 2
            and isinstance(args[0], _FakeTpuTensor)
            and args[0].dtype == args[1].dtype
        ):
            return args[0]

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


class _FakeGelu(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.approximate = "tanh"
        self.proj = nn.Linear(in_dim, out_dim, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj(x), approximate=self.approximate)


class _FakeFeedForward(nn.Module):
    def __init__(self, in_dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.net_0 = _FakeGelu(in_dim, ffn_dim)
        self.net_1 = nn.Identity()
        self.net_2 = nn.Linear(ffn_dim, in_dim, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net_2(self.net_1(self.net_0(x)))


def _model_patch_order() -> list[str]:
    from vllm_omni_torchtpu import patches

    src = textwrap.dedent(inspect.getsource(patches.apply_omni_model_specific_patches))
    fn_def = ast.parse(src).body[0]
    assert isinstance(fn_def, ast.FunctionDef)
    return [
        stmt.value.func.id
        for stmt in fn_def.body
        if isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Name)
    ]


def test_norm_adaln_and_ffn_megakernel_composition(
    monkeypatch: pytest.MonkeyPatch,
    fake_tpu: list[str],
) -> None:
    """``patch_wan_norm_adaln`` runs before ``patch_wan_ffn_megakernel``."""
    from vllm_omni_torchtpu.kernels.diffusion_attention import block_sizes
    from vllm_omni_torchtpu.kernels.megakernels import ffn_nouter_v2

    order = _model_patch_order()
    assert order.index("patch_wan_norm_adaln") < order.index("patch_wan_ffn_megakernel")

    monkeypatch.setenv(wan_norm_adaln.WAN_NORM_ADALN_ENV, "1")
    monkeypatch.setenv(wan_ffn_megakernel.WAN_MK_FFN_ENV, "1")

    cfg = ffn_nouter_v2.FfnNOuterV2Config(
        bm_up=512,
        bn_up=256,
        bk_up=128,
        w_buf_up=2,
        bm_dn=512,
        bn_dn=256,
        bk_dn=128,
        w_buf_dn=1,
        ep_rows_up=64,
        ep_rows_dn=64,
        sub_m_dn=512,
        sub_n_dn=256,
        prefetch_w_dn=False,
        vmem_limit_bytes=59 * 1024 * 1024,
        lp_scheduler=False,
        gelu_impl="logistic",
        sub_n_up=256,
        norm_rows=16,
        snake_up=True,
        f32_bias_up=True,
        one_pass_norm=False,
    )
    monkeypatch.setattr(wan_ffn_megakernel, "_nouter_cfg", lambda: cfg)
    monkeypatch.setattr(
        block_sizes,
        "detect_spec",
        lambda: SimpleNamespace(name="v7x", vmem_bytes=64 * 1024 * 1024),
    )

    def _cpu_ffn_op_factory(op_cfg: Any, chunk_packed: bool = True) -> Any:
        del chunk_packed

        def _run(x, scale, shift, gate, w_up, b_up, w_dn, b_dn, eps):
            fake_tpu.append("ffn")
            out = ffn_nouter_v2.wan_ffn_nouter_v2(
                _to_jax(x),
                _to_jax(scale),
                _to_jax(shift),
                _to_jax(gate),
                _to_jax(w_up),
                _to_jax(b_up),
                _to_jax(w_dn),
                _to_jax(b_dn),
                eps=eps,
                cfg=op_cfg,
                interpret=True,
            )
            return _to_torch(out, x.dtype)

        return _run

    monkeypatch.setattr(ffn_nouter_v2, "wan_ffn_nouter_v2_op", _cpu_ffn_op_factory)

    block_cls = _install_fake_block_module(monkeypatch)
    torch.manual_seed(4)
    block = block_cls(False, [])
    block.attn1 = block.attn1.to(torch.bfloat16)
    block.attn2 = block.attn2.to(torch.bfloat16)
    block.ffn = _FakeFeedForward(256, 512)
    block.scale_shift_table = nn.Parameter(
        torch.randn(1, 6, 256, dtype=torch.bfloat16) * 0.1
    )
    with torch.no_grad():
        for p in block.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.05)

    x = torch.randn(1, 512, 256, dtype=torch.bfloat16) * 0.5
    ctx = torch.randn(1, 8, 256, dtype=torch.bfloat16) * 0.5
    temb = torch.randn(1, 6, 256, dtype=torch.bfloat16) * 0.2
    with torch.no_grad():
        ref = block(x, ctx, temb, None)

        patch_fns = {
            "patch_wan_norm_adaln": wan_norm_adaln.patch_wan_norm_adaln,
            "patch_wan_ffn_megakernel": wan_ffn_megakernel.patch_wan_ffn_megakernel,
        }
        for name in order:
            if name in patch_fns:
                assert patch_fns[name]() is True
        # Double-calling after wrapping must be an idempotent no-op.
        assert wan_norm_adaln.patch_wan_norm_adaln() is False
        assert wan_ffn_megakernel.patch_wan_ffn_megakernel() is False

        got = block(_FakeTpuTensor(x), _FakeTpuTensor(ctx), _FakeTpuTensor(temb), None)

    assert getattr(block, wan_ffn_megakernel._INSTALLED, False) is True
    assert block.ffn.forward.__name__ == "_ffn_forward"
    assert fake_tpu == ["sync(wait=False)", "adaln", "ffn", "sync(wait=False)"]
    rel_l2 = float(
        torch.linalg.norm((got - ref).float()) / torch.linalg.norm(ref.float())
    )
    assert rel_l2 < 5e-3, f"rel_l2={rel_l2:.4e}"

    # Verify 4D temb still delegates cleanly without recursion.
    called_4d: list[bool] = []
    block_cls._tpu_orig_norm_adaln_forward = lambda *a: (
        called_4d.append(True) or torch.zeros(1)
    )
    temb_4d = torch.randn(1, 512, 6, 256, dtype=torch.bfloat16)
    block(_FakeTpuTensor(x), _FakeTpuTensor(ctx), _FakeTpuTensor(temb_4d), None)
    assert called_4d == [True]


def test_vllm_omni_norm_signatures_match_wrapper() -> None:
    """Pin the upstream norm call signatures the wrappers assume."""
    adaln_mod = pytest.importorskip("vllm_omni.diffusion.layers.adalayernorm")
    norm_mod = pytest.importorskip("vllm_omni.diffusion.layers.norm")
    params = list(inspect.signature(adaln_mod.AdaLayerNorm.forward_native).parameters)
    assert params == ["self", "x", "scale", "shift"]
    params = list(inspect.signature(norm_mod.LayerNorm.forward_native).parameters)
    assert params == ["self", "x"]
    assert issubclass(norm_mod.LayerNorm, nn.LayerNorm)
