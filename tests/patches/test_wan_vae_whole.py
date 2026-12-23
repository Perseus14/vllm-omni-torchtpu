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
"""Standalone CPU unit tests for whole-VAE Pallas kernel and runtime patch.

Ported from upstream PR #54 (credit: Jitendra Jalwaniya).
"""

from __future__ import annotations

import math
import sys
import types
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

from vllm_omni_torchtpu.kernels.megakernels import (  # noqa: E402
    wan_vae_whole as wvk,
)
from vllm_omni_torchtpu.patches import wan_vae_whole as wvp  # noqa: E402


def _get_or_stub_omni_vae_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Any, Any]:
    """Return ``(DistributedAutoencoderKLWan, wan_spatial_shard)``, stubbing."""
    try:
        from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard
        from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import (
            DistributedAutoencoderKLWan,
        )

        return DistributedAutoencoderKLWan, wan_spatial_shard
    except ImportError:
        pass

    class _StubDistributedAutoencoderKLWan:
        def tiled_decode(self: Any, z: torch.Tensor, return_dict: bool = True) -> Any:
            del z, return_dict
            return "stub_orig_tiled"

    def _stub_spatial_shard_decode(
        vae: Any,
        z: torch.Tensor,
        *,
        group: Any,
        return_dict: bool = True,
        split_dim: str = "height",
        on_chunk: Any = None,
    ) -> Any:
        del vae, z, group, return_dict, split_dim, on_chunk
        return "stub_orig_spatial"

    for name in (
        "vllm_omni",
        "vllm_omni.diffusion",
        "vllm_omni.diffusion.distributed",
        "vllm_omni.diffusion.distributed.autoencoders",
    ):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))

    spatial_mod = types.ModuleType(
        "vllm_omni.diffusion.distributed.autoencoders.wan_spatial_shard"
    )
    spatial_mod.spatial_shard_decode = _stub_spatial_shard_decode  # type: ignore[attr-defined]
    autoenc_mod = types.ModuleType(
        "vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan"
    )
    autoenc_mod.DistributedAutoencoderKLWan = _StubDistributedAutoencoderKLWan  # type: ignore[attr-defined]
    parent = sys.modules["vllm_omni.diffusion.distributed.autoencoders"]
    monkeypatch.setattr(parent, "wan_spatial_shard", spatial_mod, raising=False)
    monkeypatch.setitem(
        sys.modules,
        "vllm_omni.diffusion.distributed.autoencoders.wan_spatial_shard",
        spatial_mod,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan",
        autoenc_mod,
    )

    # Also stub diffusers.models.autoencoders.vae.DecoderOutput if absent.
    try:
        from diffusers.models.autoencoders.vae import DecoderOutput  # noqa: F401
    except ImportError:
        for name in (
            "diffusers",
            "diffusers.models",
            "diffusers.models.autoencoders",
            "diffusers.models.autoencoders.vae",
        ):
            if name not in sys.modules:
                monkeypatch.setitem(sys.modules, name, types.ModuleType(name))

        class _StubDecoderOutput:
            def __init__(self, sample: torch.Tensor) -> None:
                self.sample = sample

        sys.modules[
            "diffusers.models.autoencoders.vae"
        ].DecoderOutput = _StubDecoderOutput  # type: ignore[attr-defined]

    return _StubDistributedAutoencoderKLWan, spatial_mod


@pytest.fixture
def clean_vae_whole(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Any, Any]:
    autoenc_cls, spatial_mod = _get_or_stub_omni_vae_modules(monkeypatch)
    orig_tiled = getattr(
        autoenc_cls, wvp._ORIG_TILED_DECODE_ATTR, autoenc_cls.tiled_decode
    )
    orig_spatial = getattr(
        spatial_mod, wvp._ORIG_SPATIAL_DECODE_ATTR, spatial_mod.spatial_shard_decode
    )
    monkeypatch.setattr(autoenc_cls, "tiled_decode", orig_tiled)
    monkeypatch.setattr(spatial_mod, "spatial_shard_decode", orig_spatial)
    if hasattr(autoenc_cls, wvp._ORIG_TILED_DECODE_ATTR):
        monkeypatch.delattr(autoenc_cls, wvp._ORIG_TILED_DECODE_ATTR)
    if hasattr(spatial_mod, wvp._ORIG_SPATIAL_DECODE_ATTR):
        monkeypatch.delattr(spatial_mod, wvp._ORIG_SPATIAL_DECODE_ATTR)
    return autoenc_cls, spatial_mod, orig_tiled, orig_spatial


def test_pack_and_unpack_nk_bit_exact() -> None:
    torch.manual_seed(0)
    for ci, co in [(192, 384), (384, 384), (192, 192), (96, 96)]:
        w = torch.randn(co, ci, 3, 3, 3, dtype=torch.bfloat16)
        nk = wvk.pack_conv3d_oidhw_to_nk(w)
        assert tuple(nk.shape) == (3 * co, 9 * ci)
        w_dhwio = jnp.asarray(
            w.permute(2, 3, 4, 1, 0).to(torch.float32).numpy(), jnp.bfloat16
        )
        nk_j = jnp.asarray(nk.to(torch.float32).numpy(), jnp.bfloat16)
        w_f0, w_wl, w_wr = wvk.unpack_nk_slices_jax(nk_j, ci, co)
        assert bool(jnp.array_equal(w_f0, w_dhwio[2]))
        assert bool(jnp.array_equal(w_wl, w_dhwio[:, :, 0, :, :]))
        assert bool(jnp.array_equal(w_wr, w_dhwio[:, :, 2, :, :]))


def test_fold_subpixel_2x3_matches_nearest_conv2d() -> None:
    rng = np.random.default_rng(1)
    ci, co, h, w = 8, 6, 5, 7
    w_oihw = rng.standard_normal((co, ci, 3, 3)).astype(np.float32) * 0.2
    x = rng.standard_normal((1, h + 2, w + 2, ci)).astype(np.float32) * 0.5

    # Exact reference: nearest-exact 2x then valid 3x3 conv (taking inner 1-px halo).
    xu = np.repeat(np.repeat(x, 2, axis=1), 2, axis=2)[:, 1:-1, 1:-1, :]
    ref = np.asarray(
        lax.conv_general_dilated(
            jnp.asarray(xu),
            jnp.asarray(w_oihw.transpose(2, 3, 1, 0)),
            (1, 1),
            "VALID",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
            precision=lax.Precision.HIGHEST,
        )
    )[0]  # (2*h, 2*w, co)

    folded = wvk.fold_subpixel_2x3_oihw(w_oihw)
    wt = folded["wt"]  # (2*co, 6*ci)
    wb = folded["wb"]

    # Build top (dh in 0,1) and bot (dh in 1,2) 2x3 im2col patches of shape (6*ci, h*w)
    x0 = x[0]
    r0 = [x0[0:h, dw : dw + w].reshape(h * w, ci).T for dw in range(3)]
    r1 = [x0[1 : h + 1, dw : dw + w].reshape(h * w, ci).T for dw in range(3)]
    r2 = [x0[2 : h + 2, dw : dw + w].reshape(h * w, ci).T for dw in range(3)]
    yt = wt @ np.concatenate(r0 + r1, axis=0)
    yb = wb @ np.concatenate(r1 + r2, axis=0)
    y00 = yt[:co].T.reshape(h, w, co)
    y01 = yt[co:].T.reshape(h, w, co)
    y10 = yb[:co].T.reshape(h, w, co)
    y11 = yb[co:].T.reshape(h, w, co)
    got = np.empty_like(ref)
    got[0::2, 0::2] = y00
    got[0::2, 1::2] = y01
    got[1::2, 0::2] = y10
    got[1::2, 1::2] = y11
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-5)

    # Check border tap weights produce exact left (w=0) and right (w=W-1) correction.
    wl = x0[:, 0, :]  # (h+2, ci)
    wr = x0[:, -1, :]
    x_zero = x0.copy()
    x_zero[:, 0, :] = 0.0
    x_zero[:, -1, :] = 0.0
    r0z = [x_zero[0:h, dw : dw + w].reshape(h * w, ci).T for dw in range(3)]
    r1z = [x_zero[1 : h + 1, dw : dw + w].reshape(h * w, ci).T for dw in range(3)]
    r2z = [x_zero[2 : h + 2, dw : dw + w].reshape(h * w, ci).T for dw in range(3)]
    ytz = wt @ np.concatenate(r0z + r1z, axis=0)
    ybz = wb @ np.concatenate(r1z + r2z, axis=0)
    c00 = wl[:-2] @ folded["w00_l"][0] + wl[1:-1] @ folded["w00_l"][1]
    c01 = wr[:-2] @ folded["w01_r"][0] + wr[1:-1] @ folded["w01_r"][1]
    c10 = wl[1:-1] @ folded["w10_l"][0] + wl[2:] @ folded["w10_l"][1]
    c11 = wr[1:-1] @ folded["w11_r"][0] + wr[2:] @ folded["w11_r"][1]
    np.testing.assert_allclose(
        ytz[:co].T.reshape(h, w, co)[:, 0] + c00, y00[:, 0], atol=1e-5
    )
    np.testing.assert_allclose(
        ytz[co:].T.reshape(h, w, co)[:, -1] + c01, y01[:, -1], atol=1e-5
    )
    np.testing.assert_allclose(
        ybz[:co].T.reshape(h, w, co)[:, 0] + c10, y10[:, 0], atol=1e-5
    )
    np.testing.assert_allclose(
        ybz[co:].T.reshape(h, w, co)[:, -1] + c11, y11[:, -1], atol=1e-5
    )

    # Casting the FP32-summed folded taps back to BF16 (as _pack_vae_weights
    # does for up_blocks.2) introduces up to ~2^-9 per-weight rounding relative
    # to stock nearest-exact 2x + BF16 conv2d; verify the BF16-rounded folded
    # weights still closely match the BF16 reference.
    w_bf16 = np.asarray(jnp.asarray(w_oihw, jnp.bfloat16), np.float32)
    x_bf16 = np.asarray(jnp.asarray(x, jnp.bfloat16), np.float32)
    xu_bf16 = np.repeat(np.repeat(x_bf16, 2, axis=1), 2, axis=2)[:, 1:-1, 1:-1, :]
    ref_bf16 = np.asarray(
        lax.conv_general_dilated(
            jnp.asarray(xu_bf16, jnp.bfloat16),
            jnp.asarray(w_bf16.transpose(2, 3, 1, 0), jnp.bfloat16),
            (1, 1),
            "VALID",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
            preferred_element_type=jnp.float32,
        )
    )[0]
    folded_bf16 = wvk.fold_subpixel_2x3_oihw(w_bf16)
    wt_bf16 = np.asarray(jnp.asarray(folded_bf16["wt"], jnp.bfloat16), np.float32)
    wb_bf16 = np.asarray(jnp.asarray(folded_bf16["wb"], jnp.bfloat16), np.float32)
    x0_bf16 = x_bf16[0]
    r0_b = [x0_bf16[0:h, dw : dw + w].reshape(h * w, ci).T for dw in range(3)]
    r1_b = [x0_bf16[1 : h + 1, dw : dw + w].reshape(h * w, ci).T for dw in range(3)]
    r2_b = [x0_bf16[2 : h + 2, dw : dw + w].reshape(h * w, ci).T for dw in range(3)]
    yt_b = wt_bf16 @ np.concatenate(r0_b + r1_b, axis=0)
    yb_b = wb_bf16 @ np.concatenate(r1_b + r2_b, axis=0)
    got_bf16 = np.empty_like(ref_bf16)
    got_bf16[0::2, 0::2] = yt_b[:co].T.reshape(h, w, co)
    got_bf16[0::2, 1::2] = yt_b[co:].T.reshape(h, w, co)
    got_bf16[1::2, 0::2] = yb_b[:co].T.reshape(h, w, co)
    got_bf16[1::2, 1::2] = yb_b[co:].T.reshape(h, w, co)
    np.testing.assert_allclose(got_bf16, ref_bf16, rtol=1e-2, atol=5e-3)


def test_border_conv2d_exact_matches_lax_conv() -> None:
    rng = np.random.default_rng(2)
    s = jnp.asarray(rng.standard_normal((10, 14, 12)) * 0.5, jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((3, 3, 12, 16)) * 0.2, jnp.bfloat16)
    ref = lax.conv_general_dilated(
        s[None],
        w,
        (1, 1),
        "VALID",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        preferred_element_type=jnp.float32,
    )[0]
    got = wvk._border_conv2d_exact_jax(s, w)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=0.0, atol=2e-6)


def test_fast_time_conv_matches_causal_conv3d() -> None:
    rng = np.random.default_rng(3)
    x = jnp.asarray(rng.standard_normal((1, 6, 4, 5, 16)) * 0.5, jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((3, 1, 1, 16, 32)) * 0.2, jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((32,)) * 0.1, jnp.bfloat16)
    buf = jnp.pad(x, ((0, 0), (2, 0), (0, 0), (0, 0), (0, 0)))
    y = (
        lax.conv_general_dilated(
            buf,
            w,
            (1, 1, 1),
            "VALID",
            dimension_numbers=("NDHWC", "DHWIO", "NDHWC"),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        + b
    )
    ref = (
        y.reshape(1, 6, 4, 5, 2, 16)
        .transpose(0, 1, 4, 2, 3, 5)
        .reshape(1, 12, 4, 5, 16)
    )
    got = wvk.fast_time_conv_jax(x, w, b)
    d = np.abs(np.asarray(got, np.float32) - np.asarray(ref, np.float32))
    assert d.mean() < 1e-4


def test_f0_2d_shortcut_is_bit_identical_to_causal_conv3d() -> None:
    rng = np.random.default_rng(4)
    x0 = jnp.asarray(rng.standard_normal((1, 1, 8, 9, 12)) * 0.5, jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((3, 3, 3, 12, 16)) * 0.2, jnp.bfloat16)
    ref = lax.conv_general_dilated(
        jnp.pad(x0, ((0, 0), (2, 0), (0, 0), (0, 0), (0, 0))),
        w,
        (1, 1, 1),
        "VALID",
        dimension_numbers=("NDHWC", "DHWIO", "NDHWC"),
        preferred_element_type=jnp.float32,
    )
    got = lax.conv_general_dilated(
        x0[0],
        w[2],
        (1, 1),
        "VALID",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        preferred_element_type=jnp.float32,
    )[None]
    if jax.default_backend() == "cpu":
        assert bool(jnp.array_equal(got, ref))
    else:
        # On TPU, 3D (NDHWC) and 2D (NHWC) MXU conv lowerings can accumulate
        # FP32 reductions in different orders (~1 FP32 ULP, ~1e-7).
        np.testing.assert_allclose(
            np.asarray(got), np.asarray(ref), rtol=1e-6, atol=1e-6
        )


def test_extract_conv_wb_unwraps_wrapper_and_slices_lane_pad() -> None:
    raw = nn.Conv3d(96, 128, kernel_size=3)
    wrapped = SimpleNamespace(conv=SimpleNamespace(conv=raw))
    wb = wvk._extract_conv_wb(
        wrapped, expected_shape=(3, 96, 3, 3, 3), allow_out_slice=True
    )
    assert wb is not None
    w, b = wb
    assert tuple(w.shape) == (3, 96, 3, 3, 3)
    assert tuple(b.shape) == (3,)
    assert torch.equal(w, raw.weight.detach()[:3].to(torch.bfloat16))
    # Without allow_out_slice, shape mismatch cleanly returns None.
    assert (
        wvk._extract_conv_wb(
            wrapped, expected_shape=(3, 96, 3, 3, 3), allow_out_slice=False
        )
        is None
    )


def test_extract_rms_gamma_guards() -> None:
    for ok_bias in (None, 0.0, 0):
        good = SimpleNamespace(
            gamma=torch.ones(96, 1, 1, 1), bias=ok_bias, scale=math.sqrt(96)
        )
        g = wvk._extract_rms_gamma_f32s(good, 96)
        assert g is not None and tuple(g.shape) == (96,) and g.dtype == torch.float32
        assert np.isclose(float(g[0]), math.sqrt(96), atol=1e-4)
    # Rejects tensor bias, bool/nonzero scalar bias, or mismatched scale.
    with_bias = SimpleNamespace(
        gamma=torch.ones(96), bias=torch.zeros(96), scale=math.sqrt(96)
    )
    assert wvk._extract_rms_gamma_f32s(with_bias, 96) is None
    for bad_bias in (0.5, False, True):
        bad = SimpleNamespace(gamma=torch.ones(96), bias=bad_bias, scale=math.sqrt(96))
        assert wvk._extract_rms_gamma_f32s(bad, 96) is None
    bad_scale = SimpleNamespace(gamma=torch.ones(96), bias=0.0, scale=1.0)
    assert wvk._extract_rms_gamma_f32s(bad_scale, 96) is None


def test_env_validation_and_default_off(
    clean_vae_whole: tuple[Any, Any, Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    autoenc_cls, spatial_mod, orig_tiled, orig_spatial = clean_vae_whole

    monkeypatch.delenv(wvp.WAN_VAE_JAX_WHOLE_ENV, raising=False)
    monkeypatch.delenv(wvp.WAN_VAE_JAX_WHOLE_OPT_ENV, raising=False)
    monkeypatch.delenv(wvp.WAN_VAE_JAX_WHOLE_VMEM_KIB_ENV, raising=False)
    assert wvp._read_opt_level() == "O1"
    assert wvp._read_vmem_kib() == 60416
    assert wvp.apply_wan_vae_whole_patches() is False
    assert autoenc_cls.tiled_decode is orig_tiled
    assert spatial_mod.spatial_shard_decode is orig_spatial

    monkeypatch.setenv(wvp.WAN_VAE_JAX_WHOLE_ENV, "0")
    assert wvp.apply_wan_vae_whole_patches() is False
    assert autoenc_cls.tiled_decode is orig_tiled
    assert spatial_mod.spatial_shard_decode is orig_spatial

    monkeypatch.setenv(wvp.WAN_VAE_JAX_WHOLE_OPT_ENV, "o2")
    assert wvp._read_opt_level() == "O2"

    monkeypatch.setenv(wvp.WAN_VAE_JAX_WHOLE_OPT_ENV, "O9")
    with pytest.raises(ValueError):
        wvp._read_opt_level()
    monkeypatch.setenv(wvp.WAN_VAE_JAX_WHOLE_VMEM_KIB_ENV, "1024")
    with pytest.raises(ValueError):
        wvp._read_vmem_kib()

    monkeypatch.delenv(wvp.WAN_VAE_JAX_WHOLE_OPT_ENV)
    monkeypatch.delenv(wvp.WAN_VAE_JAX_WHOLE_VMEM_KIB_ENV)
    monkeypatch.setenv(wvp.WAN_VAE_JAX_WHOLE_ENV, "1")
    assert wvp.apply_wan_vae_whole_patches() is True
    patched_tiled = autoenc_cls.tiled_decode
    patched_spatial = spatial_mod.spatial_shard_decode
    assert patched_tiled is not orig_tiled
    assert patched_spatial is not orig_spatial
    assert getattr(patched_tiled, wvp._PATCHED_ATTR, False) is True
    assert getattr(patched_spatial, wvp._PATCHED_ATTR, False) is True
    # Idempotent: second call returns False without re-wrapping.
    assert wvp.apply_wan_vae_whole_patches() is False
    assert autoenc_cls.tiled_decode is patched_tiled
    assert spatial_mod.spatial_shard_decode is patched_spatial


def test_can_use_fast_path_rejects_cpu_and_callback() -> None:
    vae = SimpleNamespace(config=SimpleNamespace(patch_size=None))
    z = torch.zeros(1, 16, 21, 90, 160, dtype=torch.bfloat16)
    assert wvp._can_use_whole_vae_fast_path(vae, z, None, None) == (False, -1)
    assert wvp._can_use_whole_vae_fast_path(vae, z, None, lambda x: x) == (False, -1)


def test_weight_keys_unique_and_complete() -> None:
    keys = wvk._WEIGHT_KEYS
    assert len(keys) == len(set(keys))
    assert len(keys) == 115
    flat_grouped = [k for grp in wvk._WEIGHT_GROUPS for k in grp]
    assert len(flat_grouped) == len(keys)
    assert set(flat_grouped) == set(keys)
    # PyTorch operator dispatcher enforces <= 64 schema arguments
    # (z_loc + rank_sh + stacked weights = 55 <= 64).
    assert 2 + len(wvk._WEIGHT_GROUPS) <= 64
    # Verify exact round-trip pack/unpack across all singleton and stacked groups.
    tmap = {}
    for i, grp in enumerate(wvk._WEIGHT_GROUPS):
        shape = (4,) if len(grp) > 1 else (2, 3)
        for j, k in enumerate(grp):
            tmap[k] = torch.full(shape, float(i * 100 + j), dtype=torch.bfloat16)
    packed = wvk._pack_weight_groups(tmap)
    assert len(packed) == len(wvk._WEIGHT_GROUPS)
    unpacked = wvk._unpack_weight_groups(packed)
    assert set(unpacked.keys()) == set(keys)
    for k in keys:
        assert torch.equal(unpacked[k], tmap[k])


def test_extract_resample_conv_handles_non_subscriptable() -> None:
    class _OpaqueResample(nn.Module):
        pass

    opaque_block = SimpleNamespace(
        upsamplers=[SimpleNamespace(resample=_OpaqueResample())]
    )
    assert wvk._extract_resample_conv(opaque_block, expected_shape=(4, 8, 3, 3)) is None
    assert (
        wvk._extract_resample_conv(
            SimpleNamespace(upsamplers=[]), expected_shape=(4, 8, 3, 3)
        )
        is None
    )
    short_block = SimpleNamespace(
        upsamplers=[SimpleNamespace(resample=nn.Sequential(nn.Identity()))]
    )
    assert wvk._extract_resample_conv(short_block, expected_shape=(4, 8, 3, 3)) is None
    conv = nn.Conv2d(8, 4, kernel_size=3)
    good_us = SimpleNamespace(resample=nn.Sequential(nn.Identity(), conv))
    got = wvk._extract_resample_conv(
        SimpleNamespace(upsamplers=[good_us]), expected_shape=(4, 8, 3, 3)
    )
    assert got is not None
    us_out, (w_out, b_out) = got
    assert us_out is good_us
    assert torch.equal(w_out, conv.weight.detach().to(torch.bfloat16))
    assert torch.equal(b_out, conv.bias.detach().to(torch.bfloat16))


@pytest.mark.parametrize("rank", [0, 3])
def test_tiled_decode_precedence_over_tile_mode_and_fallback(
    clean_vae_whole: tuple[Any, Any, Any, Any],
    monkeypatch: pytest.MonkeyPatch,
    rank: int,
) -> None:
    autoenc_cls, _, _, _ = clean_vae_whole
    orig_calls: list[tuple[int, ...]] = []

    def _sentinel_orig_tiled(
        self: object, z: torch.Tensor, return_dict: bool = True
    ) -> object:
        del self, return_dict
        orig_calls.append(tuple(z.shape))
        return "orig_tiled_fallback"

    monkeypatch.setattr(autoenc_cls, "tiled_decode", _sentinel_orig_tiled)
    monkeypatch.setenv(wvp.WAN_VAE_JAX_WHOLE_ENV, "1")
    assert wvp.apply_wan_vae_whole_patches() is True

    fake_weight = torch.zeros((1,), dtype=torch.bfloat16)
    monkeypatch.setattr(wvp, "_get_or_pack_weights", lambda vae: (fake_weight,))

    op_calls: list[tuple[tuple[int, ...], int, int]] = []
    t_lat = 5
    t_out = 1 + (t_lat - 1) * 4

    def _fake_build_op(got_t_lat: int, vmem_bytes: int):
        def _op(z_loc, rank_sh, *weights):
            del weights
            op_calls.append((tuple(z_loc.shape), got_t_lat, vmem_bytes))
            assert int(rank_sh[0]) == rank
            return torch.full((1, t_out, 360, 320, 3), rank, dtype=torch.bfloat16)

        return _op

    gather_calls: list[dict[str, Any]] = []

    def _fake_gather(tensor, gather_list=None, dst=0, group=None):
        gather_calls.append({"shape": tuple(tensor.shape), "dst": dst, "group": group})
        if gather_list is not None:
            for i, buf in enumerate(gather_list):
                buf.fill_(i)

    monkeypatch.setattr(torch.distributed, "gather", _fake_gather)
    ps_mod = types.ModuleType("vllm_omni.diffusion.distributed.parallel_state")
    ps_mod.get_world_group = lambda: SimpleNamespace(cpu_group="host_group")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, ps_mod.__name__, ps_mod)

    monkeypatch.setattr(wvp, "_build_whole_vae_jax_op", _fake_build_op)
    monkeypatch.setattr(wvp, "_runtime_unsupported_reason", lambda vmem_bytes: None)
    monkeypatch.setattr(wvp, "synchronize_tensors", lambda tensors, wait=False: None)
    seen_compiler_opts: list[dict[str, str]] = []

    from contextlib import contextmanager

    @contextmanager
    def _fake_custom_compiler_options(opts: dict[str, str]):
        seen_compiler_opts.append(dict(opts))
        yield

    _stub_torch_tpu(
        monkeypatch,
        pallas_attrs={"get_pallas_mesh": object()},
        compiler_attrs={"custom_compiler_options": _fake_custom_compiler_options},
    )
    monkeypatch.setattr(
        wvp,
        "_can_use_whole_vae_fast_path",
        lambda vae, z, group, on_chunk: (
            z.shape == (1, 16, t_lat, 90, 160) and on_chunk is None,
            rank,
        ),
    )

    class _DummyTensor:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self._inner = torch.zeros(shape, dtype=torch.bfloat16)
            self.shape = self._inner.shape
            self.dtype = self._inner.dtype
            self.device = torch.device("cpu")

        def __getitem__(self, item):
            return self._inner[item]

        def new_zeros(self, *args, **kwargs):
            return self._inner.new_zeros(*args, **kwargs)

    class _DummyVae:
        def __init__(self, parallel_size: int = 8) -> None:
            self.distributed_executor = SimpleNamespace(
                parallel_size=parallel_size,
                parallel_mode="tile",
                group="dummy_group",
            )
            self.clear_cache_calls = 0

        def is_distributed_enabled(self) -> bool:
            return True

        def clear_cache(self) -> None:
            self.clear_cache_calls += 1

    vae = _DummyVae(parallel_size=8)
    z = _DummyTensor((1, 16, t_lat, 90, 160))
    # Avoid creating a TPU tensor for rank_sh on CPU.
    vae._tpu_wan_vae_jax_whole_rank_cache = {
        (rank, "cpu"): torch.tensor([rank], dtype=torch.int32)
    }

    res = autoenc_cls.tiled_decode(vae, z, return_dict=True)
    assert orig_calls == []
    assert vae.clear_cache_calls == 1
    assert len(op_calls) == 1
    assert op_calls[0][0] == (1, 1, t_lat, 45, 40, 16)
    assert op_calls[0][1] == t_lat
    assert seen_compiler_opts == [
        {"xla_tpu_scoped_vmem_limit_kib": "60416", "xla_optimization_level": "O1"}
    ]
    assert gather_calls == [
        {"shape": (t_out, 360, 320, 3), "dst": 0, "group": "host_group"}
    ]
    if rank == 0:
        assert res.sample.shape == (1, 3, t_out, 720, 1280)
        # Pixel (row, col) comes from mesh tile (row // 360, col // 320).
        assert int(res.sample[0, 0, 0, 0, 0]) == 0
        assert int(res.sample[0, 2, -1, 719, 1279]) == 7
        assert int(res.sample[0, 1, 3, 360, 320]) == 5
    else:
        assert res.sample.shape == (0,)

    # Ineligible shape or smaller parallel_size falls back cleanly to orig_tiled_decode.
    z_small = _DummyTensor((1, 8, 3, 4, 4))
    assert (
        autoenc_cls.tiled_decode(vae, z_small, return_dict=False)
        == "orig_tiled_fallback"
    )
    vae_pp4 = _DummyVae(parallel_size=4)
    assert (
        autoenc_cls.tiled_decode(vae_pp4, z, return_dict=False) == "orig_tiled_fallback"
    )
    assert orig_calls == [(1, 8, 3, 4, 4), (1, 16, t_lat, 90, 160)]


def test_assemble_video_matches_spatial_mesh_layout() -> None:
    """Rank-0 assembly places rank r's tile at mesh cell (r // 4, r % 4)."""
    t_out = 2
    gen = torch.Generator().manual_seed(0)
    shards = [torch.randn((t_out, 360, 320, 3), generator=gen) for _ in range(8)]
    video = wvp._assemble_video(shards)
    assert video.shape == (1, 3, t_out, 720, 1280)
    for r, shard in enumerate(shards):
        rh, rw = r // 4, r % 4
        tile = video[0, :, :, rh * 360 : (rh + 1) * 360, rw * 320 : (rw + 1) * 320]
        assert torch.equal(tile, shard.permute(3, 0, 1, 2))


class _FakeTpuLatents:
    """Stand-in for a TPU latent tensor (only what the eligibility check reads)."""

    def __init__(
        self,
        shape: tuple[int, ...] = (1, 16, 21, 90, 160),
        dtype: torch.dtype = torch.bfloat16,
        device_type: str = "tpu",
    ) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = SimpleNamespace(type=device_type)


def _fake_dist(
    *,
    initialized: bool = True,
    world_size: int = 8,
    ranks: list[int] | None = None,
    rank: int = 5,
) -> SimpleNamespace:
    group_ranks = list(range(8)) if ranks is None else ranks
    return SimpleNamespace(
        is_initialized=lambda: initialized,
        get_world_size=lambda: world_size,
        get_process_group_ranks=lambda group: group_ranks,
        get_rank=lambda group: rank,
        group=SimpleNamespace(WORLD="world"),
    )


def _stub_pixel_policy(monkeypatch: pytest.MonkeyPatch, policy: object) -> None:
    mod = types.ModuleType("vllm_omni.diffusion.models.lingbot_world.pixel_output")
    mod.current_pixel_output_policy = lambda: policy  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, mod.__name__, mod)


def _canonical_vae_stub() -> SimpleNamespace:
    return SimpleNamespace(config=SimpleNamespace(patch_size=None))


def test_can_use_fast_path_accepts_canonical_720p(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wvp, "dist", _fake_dist(rank=5))
    _stub_pixel_policy(monkeypatch, None)
    vae = _canonical_vae_stub()
    for t_lat in (5, 7, 21):
        z = _FakeTpuLatents((1, 16, t_lat, 90, 160))
        assert wvp._can_use_whole_vae_fast_path(vae, z, "world", None) == (True, 5)
    assert not hasattr(vae, wvp._FALLBACK_LOGGED_ATTR)


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("on_chunk", "on_chunk"),
        ("cpu", "TPU device"),
        ("float32", "BF16"),
        ("ndim", "5D"),
        ("batch", "latent shape"),
        ("channels", "latent shape"),
        ("480p", "latent shape"),
        ("t_lat_1", "frame count"),
        ("t_lat_3", "frame count"),
        ("t_lat_even", "frame count"),
        ("patch_size", "patch_size"),
        ("dist_uninit", "world size"),
        ("world_4", "world size"),
        ("subgroup", "process group"),
        ("pixel_policy", "pixel output policy"),
    ],
)
def test_can_use_fast_path_declines_and_logs_reason(
    monkeypatch: pytest.MonkeyPatch, case: str, match: str
) -> None:
    dist_kwargs: dict[str, Any] = {}
    z_kwargs: dict[str, Any] = {}
    vae = _canonical_vae_stub()
    on_chunk = None
    policy: object = None
    if case == "on_chunk":
        on_chunk = lambda x: x  # noqa: E731
    elif case == "cpu":
        z_kwargs["device_type"] = "cpu"
    elif case == "float32":
        z_kwargs["dtype"] = torch.float32
    elif case == "ndim":
        z_kwargs["shape"] = (16, 21, 90, 160)
    elif case == "batch":
        z_kwargs["shape"] = (2, 16, 21, 90, 160)
    elif case == "channels":
        z_kwargs["shape"] = (1, 48, 21, 90, 160)
    elif case == "480p":
        z_kwargs["shape"] = (1, 16, 21, 60, 104)
    elif case == "t_lat_1":
        z_kwargs["shape"] = (1, 16, 1, 90, 160)
    elif case == "t_lat_3":
        z_kwargs["shape"] = (1, 16, 3, 90, 160)
    elif case == "t_lat_even":
        z_kwargs["shape"] = (1, 16, 6, 90, 160)
    elif case == "patch_size":
        vae.config.patch_size = 2
    elif case == "dist_uninit":
        dist_kwargs["initialized"] = False
    elif case == "world_4":
        dist_kwargs["world_size"] = 4
    elif case == "subgroup":
        dist_kwargs["ranks"] = [0, 1, 2, 3]
    elif case == "pixel_policy":
        policy = object()
    monkeypatch.setattr(wvp, "dist", _fake_dist(**dist_kwargs))
    _stub_pixel_policy(monkeypatch, policy)
    warnings: list[str] = []
    monkeypatch.setattr(
        wvp.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )

    z = _FakeTpuLatents(**z_kwargs)
    assert wvp._can_use_whole_vae_fast_path(vae, z, "world", on_chunk) == (False, -1)
    assert wvp._can_use_whole_vae_fast_path(vae, z, "world", on_chunk) == (False, -1)
    # Logged once per VAE and reason, not once per decode.
    assert len(warnings) == 1
    assert match in warnings[0]


def _stub_torch_tpu(
    monkeypatch: pytest.MonkeyPatch,
    *,
    pallas_attrs: dict[str, Any] | None = None,
    compiler_attrs: dict[str, Any] | None = None,
) -> None:
    """Install synthetic ``torch.tpu.{pallas,compiler}`` modules for CPU tests."""
    tpu_mod = types.ModuleType("torch.tpu")
    pallas_mod = types.ModuleType("torch.tpu.pallas")
    for k, v in (pallas_attrs or {}).items():
        setattr(pallas_mod, k, v)
    compiler_mod = types.ModuleType("torch.tpu.compiler")
    for k, v in (compiler_attrs or {}).items():
        setattr(compiler_mod, k, v)
    tpu_mod.pallas = pallas_mod  # type: ignore[attr-defined]
    tpu_mod.compiler = compiler_mod  # type: ignore[attr-defined]
    monkeypatch.setattr(torch, "tpu", tpu_mod, raising=False)
    monkeypatch.setitem(sys.modules, "torch.tpu", tpu_mod)
    monkeypatch.setitem(sys.modules, "torch.tpu.pallas", pallas_mod)
    monkeypatch.setitem(sys.modules, "torch.tpu.compiler", compiler_mod)


def test_runtime_unsupported_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses

    from vllm_omni_torchtpu.kernels.diffusion_attention import block_sizes

    vmem_limit_bytes = 56 * 1024 * 1024
    _stub_torch_tpu(
        monkeypatch,
        pallas_attrs={"get_pallas_mesh": object()},
        compiler_attrs={"custom_compiler_options": object()},
    )

    monkeypatch.setattr(block_sizes, "detect_spec", lambda: block_sizes.V7_SPEC)
    assert wvp._runtime_unsupported_reason(vmem_limit_bytes) is None

    small = dataclasses.replace(
        block_sizes.V7_SPEC, name="small", vmem_bytes=32 * 1024 * 1024
    )
    monkeypatch.setattr(block_sizes, "detect_spec", lambda: small)
    reason = wvp._runtime_unsupported_reason(vmem_limit_bytes)
    assert reason is not None
    assert "56 MiB" in reason and "small VMEM 32 MiB" in reason

    monkeypatch.setattr(block_sizes, "detect_spec", lambda: block_sizes.V7_SPEC)
    _stub_torch_tpu(
        monkeypatch,
        pallas_attrs={},
        compiler_attrs={"custom_compiler_options": object()},
    )
    reason = wvp._runtime_unsupported_reason(vmem_limit_bytes)
    assert reason is not None and "get_pallas_mesh" in reason

    _stub_torch_tpu(
        monkeypatch,
        pallas_attrs={"get_pallas_mesh": object()},
        compiler_attrs={},
    )
    reason = wvp._runtime_unsupported_reason(vmem_limit_bytes)
    assert reason is not None and "custom_compiler_options" in reason


def test_small_vmem_chip_falls_back_to_original_decode(
    clean_vae_whole: tuple[Any, Any, Any, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dataclasses

    from vllm_omni_torchtpu.kernels.diffusion_attention import block_sizes

    _stub_torch_tpu(
        monkeypatch,
        pallas_attrs={"get_pallas_mesh": object()},
        compiler_attrs={"custom_compiler_options": object()},
    )
    autoenc_cls, _, _, _ = clean_vae_whole
    orig_calls: list[tuple[int, ...]] = []

    def _sentinel_orig_tiled(
        self: object, z: torch.Tensor, return_dict: bool = True
    ) -> object:
        del self, return_dict
        orig_calls.append(tuple(z.shape))
        return "orig_tiled_fallback"

    monkeypatch.setattr(autoenc_cls, "tiled_decode", _sentinel_orig_tiled)
    monkeypatch.setenv(wvp.WAN_VAE_JAX_WHOLE_ENV, "1")
    assert wvp.apply_wan_vae_whole_patches() is True

    small = dataclasses.replace(
        block_sizes.V7_SPEC, name="small", vmem_bytes=32 * 1024 * 1024
    )
    monkeypatch.setattr(block_sizes, "detect_spec", lambda: small)
    monkeypatch.setattr(
        wvp, "_can_use_whole_vae_fast_path", lambda vae, z, group, on_chunk: (True, 0)
    )

    def _must_not_run(*args: object, **kwargs: object) -> object:
        raise AssertionError("kernel path must not be reached on a small-VMEM chip")

    monkeypatch.setattr(wvp, "_get_or_pack_weights", _must_not_run)
    monkeypatch.setattr(wvp, "_build_whole_vae_jax_op", _must_not_run)
    warnings: list[str] = []
    monkeypatch.setattr(
        wvp.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )

    vae = SimpleNamespace(
        distributed_executor=SimpleNamespace(parallel_size=8, group="dummy_group"),
        is_distributed_enabled=lambda: True,
    )
    z = torch.zeros((1, 16, 5, 90, 160), dtype=torch.bfloat16)
    for _ in range(2):
        assert (
            autoenc_cls.tiled_decode(vae, z, return_dict=False) == "orig_tiled_fallback"
        )
    assert orig_calls == [(1, 16, 5, 90, 160)] * 2
    assert len(warnings) == 1
    assert "exceeds detected small VMEM 32 MiB" in warnings[0]


def test_pack_vae_weights_canonical_decoder_and_topology_guard() -> None:
    diffusers = pytest.importorskip("diffusers")

    torch.manual_seed(0)
    vae = diffusers.AutoencoderKLWan()
    packed = wvk._pack_vae_weights(vae)
    assert packed is not None
    assert len(packed) == len(wvk._WEIGHT_GROUPS) == 53
    assert {t.dtype for t in packed} <= {torch.bfloat16, torch.float32}
    unpacked = wvk._unpack_weight_groups(packed)
    assert set(unpacked) == set(wvk._WEIGHT_KEYS)

    # A decoder with a different width must be rejected, not mis-packed.
    assert wvk._pack_vae_weights(diffusers.AutoencoderKLWan(base_dim=16)) is None


_TRACE_SMOKE_SCRIPT = r"""
import jax
import jax.numpy as jnp
import torch
from diffusers import AutoencoderKLWan
from jax.sharding import PartitionSpec as P

from vllm_omni_torchtpu.kernels.megakernels import wan_vae_whole as wvk

assert len(jax.devices()) == 8, jax.devices()
t_lat = 5
weights = wvk._pack_vae_weights(AutoencoderKLWan())
assert weights is not None
to_jnp = {torch.bfloat16: jnp.bfloat16, torch.float32: jnp.float32}
w_specs = [jax.ShapeDtypeStruct(tuple(t.shape), to_jnp[t.dtype]) for t in weights]
mesh = jax.make_mesh((8,), ("sp",), axis_types=(jax.sharding.AxisType.Auto,))
in_specs = (P("sp", None, None, None, None, None), P("sp"))
in_specs += (P(),) * len(weights)
body = wvk._make_whole_decode_shard_fn(t_lat, 56 * 1024 * 1024)


def fn(z, rank, *w):
    return jax.shard_map(
        body,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=P("sp", None, None, None, None),
        check_vma=False,
    )(z, rank, *w)


jaxpr = jax.make_jaxpr(fn)(
    jax.ShapeDtypeStruct((8, 1, t_lat, 45, 40, 16), jnp.bfloat16),
    jax.ShapeDtypeStruct((8,), jnp.int32),
    *w_specs,
)
(out,) = jaxpr.jaxpr.outvars
n_kernels = str(jaxpr).count("pallas_call")
print("TRACE_OK", tuple(out.aval.shape), out.aval.dtype, n_kernels)
"""


def test_whole_decode_shard_body_traces_on_8_host_devices() -> None:
    """Trace (not execute) every Pallas kernel body of the whole-VAE decode.

    The Mosaic kernels only run on TPU; tracing under ``shard_map`` on 8 host
    devices still exercises weight packing, all kernel-body Python and the
    halo/collective plumbing, and pins the output contract. It needs
    ``--xla_force_host_platform_device_count=8`` before JAX initializes, hence
    the subprocess.
    """
    import os
    import subprocess

    pytest.importorskip("diffusers")
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    proc = subprocess.run(
        [sys.executable, "-c", _TRACE_SMOKE_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("TRACE_OK")]
    assert lines == ["TRACE_OK (8, 17, 360, 320, 3) bfloat16 20"], proc.stdout[-2000:]


_CONV3D_INTERPRET_SCRIPT = r"""
import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax import lax
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from vllm_omni_torchtpu.kernels.megakernels import wan_vae_whole as wvk

assert len(jax.devices()) == 8, jax.devices()
rng = np.random.default_rng(7)

# Small 2x4 sharded shape with m_cols = bh * width = 4 * 32 = 128 lanes and
# nb = t_frames // bt = 2 (exercises double-buffered prefetch/drain, top/bottom
# and left/right inter-rank halos, fused residual add, and edge emission).
t_frames, bt = 4, 2
h_valid, bh, width = 8, 4, 32
nh = h_valid // bh
c_in, c_out = 8, 8
mh, mw = wvk._MESH_H, wvk._MESH_W  # (2, 4)
h_glob, w_glob = mh * h_valid, mw * width
m_cols = bh * width

x_glob = jnp.asarray(
    rng.standard_normal((1, 1 + t_frames, h_glob, w_glob, c_in)) * 0.4,
    jnp.bfloat16,
)
res_glob = jnp.asarray(
    rng.standard_normal((1, t_frames, h_glob, w_glob, c_out)) * 0.3,
    jnp.bfloat16,
)
w_oidhw = torch.from_numpy(
    (rng.standard_normal((c_out, c_in, 3, 3, 3)) * 0.15).astype(np.float32)
).to(torch.bfloat16)
w_nk = jnp.asarray(
    wvk.pack_conv3d_oidhw_to_nk(w_oidhw).to(torch.float32).numpy(),
    jnp.bfloat16,
)
_, w_l, w_r = wvk.unpack_nk_slices_jax(w_nk, c_in, c_out)
w_dhwio = jnp.asarray(
    w_oidhw.permute(2, 3, 4, 1, 0).to(torch.float32).numpy(),
    jnp.bfloat16,
)
bias = jnp.asarray(rng.standard_normal((c_out,)) * 0.1, jnp.bfloat16)
g_f32s = jnp.asarray(rng.uniform(0.5, 1.5, size=(c_in,)), jnp.float32)

# Exact global reference: RMSNorm+SiLU -> causal 3x3x3 conv -> + bias + res.
xn_glob = wvk._rms_norm_silu_jax(x_glob, g_f32s, axis=-1)
xn_pad = jnp.pad(xn_glob, ((0, 0), (2, 0), (1, 1), (1, 1), (0, 0)))
conv_ref = (
    lax.conv_general_dilated(
        xn_pad,
        w_dhwio,
        (1, 1, 1),
        "VALID",
        dimension_numbers=("NDHWC", "DHWIO", "NDHWC"),
        preferred_element_type=jnp.float32,
    )[:, 1:]
    .astype(jnp.bfloat16)
    + bias
    + res_glob
)[0]  # (t_frames, h_glob, w_glob, c_out)

# Shard inputs across the 8 host devices in (2, 4) spatial order.
f0_shards, x_shards, c0_shards, ce_shards, res_shards = [], [], [], [], []
for r in range(8):
    rh, rw = r // mw, r % mw
    hs = slice(rh * h_valid, (rh + 1) * h_valid)
    ws = slice(rw * width, (rw + 1) * width)
    f0_shards.append(x_glob[:, 0:1, hs, ws, :])
    xr = x_glob[0, 1:, hs, ws, :]  # (t_frames, h_valid, width, c_in)
    c0_shards.append(xr[:, :, 0, :])
    ce_shards.append(xr[:, :, width - 1, :])
    x_shards.append(
        xr.reshape(t_frames, nh, bh, width, c_in)
        .transpose(1, 0, 4, 2, 3)
        .reshape(nh, t_frames, c_in, m_cols)
    )
    rr = res_glob[0, :, hs, ws, :]
    res_shards.append(
        rr.reshape(t_frames, nh, bh, width, c_out)
        .transpose(1, 0, 4, 2, 3)
        .reshape(nh, t_frames, c_out, m_cols)
    )

op = wvk._make_packed_conv3d_op(
    t_frames,
    h_valid,
    width,
    c_in,
    bh,
    bt=bt,
    split_8_1=False,
    vmem_limit_bytes=56 * 1024 * 1024,
    c_out=c_out,
    fuse_res=True,
    emit_edges=True,
    interpret=pltpu.InterpretParams(),
)
mesh = jax.make_mesh((8,), ("sp",), axis_types=(jax.sharding.AxisType.Auto,))


def _shard_fn(x_pk, c0_x, ce_x, f0_c, res_pk):
    return op(
        x_pk[0],
        (c0_x[0], ce_x[0]),
        f0_c[0],
        w_nk,
        w_l,
        w_r,
        bias,
        g_f32s,
        res_pk=res_pk[0],
    )


out_pk_8, (e0_8, ee_8) = jax.shard_map(
    _shard_fn,
    mesh=mesh,
    in_specs=(
        P("sp", None, None, None, None),
        P("sp", None, None, None),
        P("sp", None, None, None),
        P("sp", None, None, None, None, None),
        P("sp", None, None, None, None),
    ),
    out_specs=(
        P("sp", None, None, None),
        (P("sp", None, None), P("sp", None, None)),
    ),
    check_vma=False,
)(
    jnp.stack(x_shards, axis=0),
    jnp.stack(c0_shards, axis=0),
    jnp.stack(ce_shards, axis=0),
    jnp.stack(f0_shards, axis=0),
    jnp.stack(res_shards, axis=0),
)

# Reassemble 8 shards back into (t_frames, h_glob, w_glob, c_out).
out_sh = (
    out_pk_8.reshape(mh, mw, nh, t_frames, c_out, bh, width)
    .transpose(3, 0, 2, 5, 1, 6, 4)
    .reshape(t_frames, h_glob, w_glob, c_out)
)
diff = np.abs(np.asarray(out_sh, np.float32) - np.asarray(conv_ref, np.float32))
max_err = float(diff.max())
mean_err = float(diff.mean())
assert max_err < 2e-2, f"conv3d interpret max_err={max_err} mean_err={mean_err}"

# Verify emitted left/right edge side-outputs match the shard borders.
e0_all = e0_8.reshape(mh, mw, t_frames, h_valid, c_out)
ee_all = ee_8.reshape(mh, mw, t_frames, h_valid, c_out)
for r in range(8):
    rh, rw = r // mw, r % mw
    hs = slice(rh * h_valid, (rh + 1) * h_valid)
    ws = slice(rw * width, (rw + 1) * width)
    shard_out = out_sh[:, hs, ws, :]
    assert bool(jnp.array_equal(e0_all[rh, rw], shard_out[:, :, 0, :]))
    assert bool(jnp.array_equal(ee_all[rh, rw], shard_out[:, :, width - 1, :]))

print(f"INTERPRET_OK max_err={max_err:.6f} mean_err={mean_err:.6f}")
"""


def test_packed_conv3d_pallas_interpret_matches_lax_conv3d() -> None:
    """Numerically verify the Pallas conv3d kernel body under InterpretParams.

    Runs ``_make_packed_conv3d_op`` on a small 2x4 sharded volume across 8 host
    devices using ``pltpu.InterpretParams()`` and compares both the reassembled
    output and emitted border edges against ``jax.lax.conv_general_dilated``.
    """
    import os
    import subprocess

    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    proc = subprocess.run(
        [sys.executable, "-c", _CONV3D_INTERPRET_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("INTERPRET_OK")]
    assert len(lines) == 1, proc.stdout[-2000:]
