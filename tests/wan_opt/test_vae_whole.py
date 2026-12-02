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
"""CPU unit tests for opt-in whole-VAE Pallas megakernel (``wan_opt.vae_whole``)."""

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
from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard  # noqa: E402
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import (  # noqa: E402
    DistributedAutoencoderKLWan,
)

from vllm_omni_torchtpu import wan_opt  # noqa: E402
from vllm_omni_torchtpu.wan_opt import vae_whole as wvm  # noqa: E402

_ORIG_TILED_DECODE = DistributedAutoencoderKLWan.tiled_decode
_ORIG_SPATIAL_DECODE = wan_spatial_shard.spatial_shard_decode


@pytest.fixture
def clean_vae_whole(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(DistributedAutoencoderKLWan, "tiled_decode", _ORIG_TILED_DECODE)
    monkeypatch.setattr(wan_spatial_shard, "spatial_shard_decode", _ORIG_SPATIAL_DECODE)
    if hasattr(DistributedAutoencoderKLWan, wvm._ORIG_TILED_DECODE_ATTR):
        monkeypatch.delattr(DistributedAutoencoderKLWan, wvm._ORIG_TILED_DECODE_ATTR)
    if hasattr(wan_spatial_shard, wvm._ORIG_SPATIAL_DECODE_ATTR):
        monkeypatch.delattr(wan_spatial_shard, wvm._ORIG_SPATIAL_DECODE_ATTR)
    yield
    monkeypatch.setattr(DistributedAutoencoderKLWan, "tiled_decode", _ORIG_TILED_DECODE)
    monkeypatch.setattr(wan_spatial_shard, "spatial_shard_decode", _ORIG_SPATIAL_DECODE)
    if hasattr(DistributedAutoencoderKLWan, wvm._ORIG_TILED_DECODE_ATTR):
        monkeypatch.delattr(DistributedAutoencoderKLWan, wvm._ORIG_TILED_DECODE_ATTR)
    if hasattr(wan_spatial_shard, wvm._ORIG_SPATIAL_DECODE_ATTR):
        monkeypatch.delattr(wan_spatial_shard, wvm._ORIG_SPATIAL_DECODE_ATTR)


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


def test_env_validation_registry_and_default_off(
    clean_vae_whole: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_vae_whole
    patch_names = [name for name, _, _ in wan_opt._WORKER_PATCHES]
    assert "vae_whole" in patch_names

    monkeypatch.delenv(wvm.ENV, raising=False)
    monkeypatch.delenv(wvm.WAN_VAE_JAX_WHOLE_OPT_ENV, raising=False)
    monkeypatch.delenv(wvm.WAN_VAE_JAX_WHOLE_VMEM_KIB_ENV, raising=False)
    assert wvm._read_opt_level() == "O1"
    assert wvm._read_vmem_kib() == 60416
    assert wvm.apply() is False
    assert DistributedAutoencoderKLWan.tiled_decode is _ORIG_TILED_DECODE
    assert wan_spatial_shard.spatial_shard_decode is _ORIG_SPATIAL_DECODE

    monkeypatch.setenv(wvm.ENV, "0")
    assert wvm.apply() is False
    assert DistributedAutoencoderKLWan.tiled_decode is _ORIG_TILED_DECODE
    assert wan_spatial_shard.spatial_shard_decode is _ORIG_SPATIAL_DECODE

    monkeypatch.setenv(wvm.WAN_VAE_JAX_WHOLE_OPT_ENV, "O9")
    with pytest.raises(ValueError):
        wvm._read_opt_level()
    monkeypatch.setenv(wvm.WAN_VAE_JAX_WHOLE_VMEM_KIB_ENV, "1024")
    with pytest.raises(ValueError):
        wvm._read_vmem_kib()

    monkeypatch.delenv(wvm.WAN_VAE_JAX_WHOLE_OPT_ENV)
    monkeypatch.delenv(wvm.WAN_VAE_JAX_WHOLE_VMEM_KIB_ENV)
    monkeypatch.setenv(wvm.ENV, "1")
    assert wvm.apply() is True
    patched_tiled = DistributedAutoencoderKLWan.tiled_decode
    patched_spatial = wan_spatial_shard.spatial_shard_decode
    assert patched_tiled is not _ORIG_TILED_DECODE
    assert patched_spatial is not _ORIG_SPATIAL_DECODE
    assert getattr(patched_tiled, wvm._PATCHED_ATTR, False) is True
    assert getattr(patched_spatial, wvm._PATCHED_ATTR, False) is True
    # Idempotent: second apply() returns False without re-wrapping.
    assert wvm.apply() is False
    assert DistributedAutoencoderKLWan.tiled_decode is patched_tiled
    assert wan_spatial_shard.spatial_shard_decode is patched_spatial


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


@pytest.mark.parametrize("rank", [0, 3])
def test_tiled_decode_precedence_over_tile_mode_and_fallback(
    clean_vae_whole: None, monkeypatch: pytest.MonkeyPatch, rank: int
) -> None:
    del clean_vae_whole
    orig_calls: list[tuple[int, ...]] = []

    def _sentinel_orig_tiled(
        self: object, z: torch.Tensor, return_dict: bool = True
    ) -> object:
        del self, return_dict
        orig_calls.append(tuple(z.shape))
        return "orig_tiled_fallback"

    monkeypatch.setattr(
        DistributedAutoencoderKLWan, "tiled_decode", _sentinel_orig_tiled
    )
    monkeypatch.setenv(wvm.ENV, "1")
    assert wvm.apply() is True

    fake_weight = torch.zeros((1,), dtype=torch.bfloat16)
    monkeypatch.setattr(wvm, "_get_or_pack_weights", lambda vae: (fake_weight,))

    op_calls: list[tuple[tuple[int, ...], int, int]] = []
    t_lat = 5
    t_out = 1 + (t_lat - 1) * 4
    fake_rank0_out = torch.zeros((1, 3, t_out, 720, 1280), dtype=torch.bfloat16)

    def _fake_build_op(got_t_lat: int, vmem_bytes: int):
        def _op(z_loc, rank_sh, *weights):
            del weights
            op_calls.append((tuple(z_loc.shape), got_t_lat, vmem_bytes))
            assert int(rank_sh[0]) == rank
            return fake_rank0_out

        return _op

    monkeypatch.setattr(wvm, "_build_whole_vae_jax_op", _fake_build_op)
    monkeypatch.setattr(
        wvm,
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

    res = DistributedAutoencoderKLWan.tiled_decode(vae, z, return_dict=True)
    assert orig_calls == []
    assert vae.clear_cache_calls == 1
    assert len(op_calls) == 1
    assert op_calls[0][0] == (1, 1, t_lat, 45, 40, 16)
    assert op_calls[0][1] == t_lat
    if rank == 0:
        assert res.sample is fake_rank0_out
    else:
        assert res.sample.shape == (0,)

    # Ineligible shape or smaller parallel_size falls back cleanly to orig_tiled_decode.
    z_small = _DummyTensor((1, 8, 3, 4, 4))
    assert (
        DistributedAutoencoderKLWan.tiled_decode(vae, z_small, return_dict=False)
        == "orig_tiled_fallback"
    )
    vae_pp4 = _DummyVae(parallel_size=4)
    assert (
        DistributedAutoencoderKLWan.tiled_decode(vae_pp4, z, return_dict=False)
        == "orig_tiled_fallback"
    )
    assert orig_calls == [(1, 8, 3, 4, 4), (1, 16, t_lat, 90, 160)]


def test_uint8_output_composition_with_whole_vae_shape() -> None:
    from vllm_omni.diffusion.media import (
        DiffusionMediaOutput,
        VideoMediaOutput,
        VideoTensorEncoding,
        VideoTensorLayout,
        VideoTensorSpec,
        VideoValueRange,
    )
    from vllm_omni.diffusion.postprocess import device_reduction
    from vllm_omni.diffusion.postprocess.media import finalize_diffusion_media
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    from vllm_omni_torchtpu.wan_opt import uint8_output

    decoded = torch.linspace(-1.0, 1.0, 1 * 3 * 5 * 16 * 32, dtype=torch.bfloat16)
    decoded = decoded.reshape(1, 3, 5, 16, 32)
    media = DiffusionMediaOutput(
        video=VideoMediaOutput(
            tensor=decoded,
            spec=VideoTensorSpec(
                layout=VideoTensorLayout.BCTHW,
                encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                value_range=VideoValueRange.NEGATIVE_ONE_TO_ONE,
            ),
        ),
        prepared_for_transport=False,
    )
    disabled_cfg = SimpleNamespace(
        video_output_transport=SimpleNamespace(enable_device_postprocess=False)
    )
    params = OmniDiffusionSamplingParams(output_type="np")
    prepared = device_reduction.prepare_diffusion_media_for_transport(
        media,
        od_config=uint8_output._OdConfigWithDevicePostprocess(disabled_cfg),
        sampling_params=params,
    )
    finalized = finalize_diffusion_media(prepared, sampling_params=params)
    frames = finalized["payload"]["video"]
    assert frames.dtype == np.uint8
    assert frames.shape == (1, 5, 16, 32, 3)
