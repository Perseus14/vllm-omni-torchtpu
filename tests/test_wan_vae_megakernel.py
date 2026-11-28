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
"""CPU unit tests for opt-in whole-VAE Pallas megakernel helpers and guards."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

from vllm_omni_torchtpu.patches import wan_vae_megakernel as wvm  # noqa: E402


def test_pack_and_unpack_nk_bit_exact() -> None:
    torch.manual_seed(0)
    for ci, co in [(192, 384), (384, 384), (192, 192), (96, 96)]:
        w = torch.randn(co, ci, 3, 3, 3, dtype=torch.bfloat16)
        nk = wvm.pack_conv3d_oidhw_to_nk(w)
        assert tuple(nk.shape) == (3 * co, 9 * ci)
        w_dhwio = jnp.asarray(
            w.permute(2, 3, 4, 1, 0).to(torch.float32).numpy(), jnp.bfloat16
        )
        nk_j = jnp.asarray(nk.to(torch.float32).numpy(), jnp.bfloat16)
        w_f0, w_wl, w_wr = wvm.unpack_nk_slices_jax(nk_j, ci, co)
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
        )
    )[0]  # (2*h, 2*w, co)

    folded = wvm.fold_subpixel_2x3_oihw(w_oihw)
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

    # Check border tap weights produce exact left (w=0) and right (w=W-1) correction!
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
    got = wvm._border_conv2d_exact_jax(s, w)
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
    got = wvm.fast_time_conv_jax(x, w, b)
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
    assert bool(jnp.array_equal(got, ref))


def test_extract_conv_wb_unwraps_wrapper_and_slices_lane_pad() -> None:
    raw = nn.Conv3d(96, 128, kernel_size=3)
    wrapped = SimpleNamespace(conv=SimpleNamespace(conv=raw))
    wb = wvm._extract_conv_wb(
        wrapped, expected_shape=(3, 96, 3, 3, 3), allow_out_slice=True
    )
    assert wb is not None
    w, b = wb
    assert tuple(w.shape) == (3, 96, 3, 3, 3)
    assert tuple(b.shape) == (3,)
    assert torch.equal(w, raw.weight.detach()[:3].to(torch.bfloat16))
    # Without allow_out_slice, shape mismatch cleanly returns None.
    assert (
        wvm._extract_conv_wb(
            wrapped, expected_shape=(3, 96, 3, 3, 3), allow_out_slice=False
        )
        is None
    )


def test_extract_rms_gamma_guards() -> None:
    for ok_bias in (None, 0.0, 0):
        good = SimpleNamespace(
            gamma=torch.ones(96, 1, 1, 1), bias=ok_bias, scale=math.sqrt(96)
        )
        g = wvm._extract_rms_gamma_f32s(good, 96)
        assert g is not None and tuple(g.shape) == (96,) and g.dtype == torch.float32
        assert np.isclose(float(g[0]), math.sqrt(96), atol=1e-4)
    # Rejects tensor bias, bool/nonzero scalar bias, or mismatched scale.
    with_bias = SimpleNamespace(
        gamma=torch.ones(96), bias=torch.zeros(96), scale=math.sqrt(96)
    )
    assert wvm._extract_rms_gamma_f32s(with_bias, 96) is None
    for bad_bias in (0.5, False, True):
        bad = SimpleNamespace(gamma=torch.ones(96), bias=bad_bias, scale=math.sqrt(96))
        assert wvm._extract_rms_gamma_f32s(bad, 96) is None
    bad_scale = SimpleNamespace(gamma=torch.ones(96), bias=0.0, scale=1.0)
    assert wvm._extract_rms_gamma_f32s(bad_scale, 96) is None


def test_env_validation_and_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(wvm.WAN_VAE_JAX_WHOLE_ENV, raising=False)
    monkeypatch.delenv(wvm.WAN_VAE_JAX_WHOLE_OPT_ENV, raising=False)
    monkeypatch.delenv(wvm.WAN_VAE_JAX_WHOLE_VMEM_KIB_ENV, raising=False)
    assert wvm._read_opt_level() == "O1"
    assert wvm._read_vmem_kib() == 60416
    # Default OFF: patch_wan_vae_jax_whole is a no-op without touching vllm_omni.
    wvm.patch_wan_vae_jax_whole()
    monkeypatch.setenv(wvm.WAN_VAE_JAX_WHOLE_OPT_ENV, "O9")
    with pytest.raises(ValueError):
        wvm._read_opt_level()
    monkeypatch.setenv(wvm.WAN_VAE_JAX_WHOLE_VMEM_KIB_ENV, "1024")
    with pytest.raises(ValueError):
        wvm._read_vmem_kib()


def test_can_use_fast_path_rejects_cpu_and_callback() -> None:
    vae = SimpleNamespace(config=SimpleNamespace(patch_size=None))
    z = torch.zeros(1, 16, 21, 90, 160, dtype=torch.bfloat16)
    assert wvm._can_use_whole_vae_fast_path(vae, z, None, None) == (False, -1)
    assert wvm._can_use_whole_vae_fast_path(vae, z, None, lambda x: x) == (False, -1)


def test_weight_keys_unique_and_complete() -> None:
    keys = wvm._WEIGHT_KEYS
    assert len(keys) == len(set(keys))
    assert len(keys) == 115
    flat_grouped = [k for grp in wvm._WEIGHT_GROUPS for k in grp]
    assert len(flat_grouped) == len(keys)
    assert set(flat_grouped) == set(keys)
    # PyTorch operator dispatcher enforces <= 64 schema arguments
    # (z_loc + rank_sh + stacked weights = 55 <= 64).
    assert 2 + len(wvm._WEIGHT_GROUPS) <= 64
    # Verify exact round-trip pack/unpack across all singleton and stacked groups.
    tmap = {}
    for i, grp in enumerate(wvm._WEIGHT_GROUPS):
        shape = (4,) if len(grp) > 1 else (2, 3)
        for j, k in enumerate(grp):
            tmap[k] = torch.full(shape, float(i * 100 + j), dtype=torch.bfloat16)
    packed = wvm._pack_weight_groups(tmap)
    assert len(packed) == len(wvm._WEIGHT_GROUPS)
    unpacked = wvm._unpack_weight_groups(packed)
    assert set(unpacked.keys()) == set(keys)
    for k in keys:
        assert torch.equal(unpacked[k], tmap[k])


def test_extract_resample_conv_handles_non_subscriptable() -> None:
    class _OpaqueResample(nn.Module):
        pass

    opaque_block = SimpleNamespace(
        upsamplers=[SimpleNamespace(resample=_OpaqueResample())]
    )
    assert wvm._extract_resample_conv(opaque_block, expected_shape=(4, 8, 3, 3)) is None
    assert (
        wvm._extract_resample_conv(
            SimpleNamespace(upsamplers=[]), expected_shape=(4, 8, 3, 3)
        )
        is None
    )
    short_block = SimpleNamespace(
        upsamplers=[SimpleNamespace(resample=nn.Sequential(nn.Identity()))]
    )
    assert wvm._extract_resample_conv(short_block, expected_shape=(4, 8, 3, 3)) is None
    conv = nn.Conv2d(8, 4, kernel_size=3)
    good_us = SimpleNamespace(resample=nn.Sequential(nn.Identity(), conv))
    got = wvm._extract_resample_conv(
        SimpleNamespace(upsamplers=[good_us]), expected_shape=(4, 8, 3, 3)
    )
    assert got is not None
    us_out, (w_out, b_out) = got
    assert us_out is good_us
    assert torch.equal(w_out, conv.weight.detach().to(torch.bfloat16))
    assert torch.equal(b_out, conv.bias.detach().to(torch.bfloat16))


def test_subpixel_upsample_skipped_when_jax_whole_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni_torchtpu.patches import wan_vae

    logged: list[str] = []
    monkeypatch.setenv("VLLM_OMNI_WAN_VAE_SUBPIXEL_UPSAMPLE", "1")
    monkeypatch.setenv(wvm.WAN_VAE_JAX_WHOLE_ENV, "1")
    monkeypatch.setattr(
        wan_vae.logger, "info", lambda msg, *a: logged.append(msg % a if a else msg)
    )
    wan_vae._patch_wan_vae_subpixel_upsample()
    assert any("sub-pixel upsampling skipped" in m for m in logged)
