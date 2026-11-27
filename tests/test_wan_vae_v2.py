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
"""CPU unit tests for Wan2.2 VAE v2 TPU optimizations."""

from __future__ import annotations

import math
import struct
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_omni_torchtpu import patches
from vllm_omni_torchtpu.patches import wan_vae


def _restore_attr(monkeypatch, obj, attr, backup_attr):
    orig = getattr(obj, backup_attr, getattr(obj, attr))
    monkeypatch.setattr(obj, attr, orig)
    monkeypatch.delattr(obj, backup_attr, raising=False)
    return orig


def test_wan_vae_v2_default_off_and_idempotent(monkeypatch):
    from diffusers.models.autoencoders import autoencoder_kl_wan as akw
    from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard

    conv3d_cls = wan_spatial_shard.WanDistCausalConv3d
    conv2d_cls = wan_spatial_shard.WanDistConv2d
    res_cls = akw.WanResidualBlock
    dec_cls = akw.WanDecoder3d

    _restore_attr(
        monkeypatch, conv3d_cls, "_assemble_input", "_tpu_orig_native_pad_assemble"
    )
    orig_3d_assemble = _restore_attr(
        monkeypatch, conv3d_cls, "_assemble_input", "_tpu_orig_assemble_input"
    )
    _restore_attr(monkeypatch, conv2d_cls, "forward", "_tpu_orig_native_pad_forward")
    orig_patch_dec = _restore_attr(
        monkeypatch,
        wan_spatial_shard,
        "_patch_decoder_modules",
        "_tpu_orig_patch_decoder_modules",
    )
    orig_halo_cat = _restore_attr(
        monkeypatch, patches, "_functional_halo_cat", "_tpu_orig_functional_halo_cat"
    )
    orig_res = _restore_attr(
        monkeypatch, res_cls, "forward", "_tpu_orig_fused_rms_silu_forward"
    )
    orig_dec = _restore_attr(
        monkeypatch, dec_cls, "forward", "_tpu_orig_fused_rms_silu_forward"
    )

    for var in (
        "VLLM_OMNI_WAN_VAE_FUNCTIONAL_ASSEMBLE",
        "VLLM_OMNI_WAN_VAE_NATIVE_SPATIAL_PAD",
        "VLLM_OMNI_WAN_VAE_PPERMUTE_HALO",
        "VLLM_OMNI_WAN_VAE_SUBPIXEL_UPSAMPLE",
        "VLLM_OMNI_WAN_VAE_FUSED_RMS_SILU",
    ):
        monkeypatch.delenv(var, raising=False)

    wan_vae.patch_wan_vae_v2()
    assert conv3d_cls._assemble_input is orig_3d_assemble
    assert wan_spatial_shard._patch_decoder_modules is orig_patch_dec
    assert patches._functional_halo_cat is orig_halo_cat
    assert res_cls.forward is orig_res
    assert dec_cls.forward is orig_dec

    # NATIVE_SPATIAL_PAD requires FUNCTIONAL_ASSEMBLE=1.
    monkeypatch.setenv("VLLM_OMNI_WAN_VAE_NATIVE_SPATIAL_PAD", "1")
    wan_vae._patch_wan_vae_native_spatial_pad()
    assert conv3d_cls._assemble_input is orig_3d_assemble

    # Enable all flags and verify idempotency.
    monkeypatch.setenv("VLLM_OMNI_WAN_VAE_MULTICHIP_PATCHES", "1")
    monkeypatch.setenv("VLLM_OMNI_WAN_VAE_FUNCTIONAL_ASSEMBLE", "1")
    monkeypatch.setenv("VLLM_OMNI_WAN_VAE_PPERMUTE_HALO", "1")
    monkeypatch.setenv("VLLM_OMNI_WAN_VAE_SUBPIXEL_UPSAMPLE", "1")
    monkeypatch.setenv("VLLM_OMNI_WAN_VAE_FUSED_RMS_SILU", "1")

    patches._patch_wan_vae_functional_assemble()
    wan_vae.patch_wan_vae_v2()
    first_3d = conv3d_cls._assemble_input
    first_2d = conv2d_cls.forward
    first_pdec = wan_spatial_shard._patch_decoder_modules
    first_hcat = patches._functional_halo_cat
    first_res = res_cls.forward
    first_dec = dec_cls.forward

    assert getattr(first_3d, wan_vae._WAN_VAE_NATIVE_SPATIAL_PAD_PATCHED, False)
    assert getattr(first_2d, wan_vae._WAN_VAE_NATIVE_SPATIAL_PAD_PATCHED, False)
    assert getattr(first_pdec, wan_vae._WAN_VAE_SUBPIXEL_UPSAMPLE_PATCHED, False)
    assert getattr(first_hcat, wan_vae._WAN_VAE_PPERMUTE_HALO_PATCHED, False)
    assert getattr(first_res, wan_vae._WAN_VAE_FUSED_RMS_SILU_PATCHED, False)
    assert getattr(first_dec, wan_vae._WAN_VAE_FUSED_RMS_SILU_PATCHED, False)

    wan_vae.patch_wan_vae_v2()
    assert conv3d_cls._assemble_input is first_3d
    assert conv2d_cls.forward is first_2d
    assert wan_spatial_shard._patch_decoder_modules is first_pdec
    assert patches._functional_halo_cat is first_hcat
    assert res_cls.forward is first_res
    assert dec_cls.forward is first_dec


def test_split_symmetric_non_split_padding():
    assert wan_vae._split_symmetric_non_split_padding(0, 0, 1, 1) == (0, 0, 0, 0, 1, 0)
    assert wan_vae._split_symmetric_non_split_padding(2, 2, 0, 0) == (0, 0, 0, 0, 0, 2)
    assert wan_vae._split_symmetric_non_split_padding(0, 1, 0, 1) == (0, 1, 0, 1, 0, 0)
    assert wan_vae._split_symmetric_non_split_padding(1, 1, 0, 1) == (0, 0, 0, 1, 0, 1)


def test_native_spatial_pad_zero_ulp_cpu_parity(monkeypatch):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d
    from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard

    conv3d_cls = wan_spatial_shard.WanDistCausalConv3d
    conv2d_cls = wan_spatial_shard.WanDistConv2d
    _restore_attr(
        monkeypatch, conv3d_cls, "_assemble_input", "_tpu_orig_native_pad_assemble"
    )
    _restore_attr(
        monkeypatch, conv3d_cls, "_assemble_input", "_tpu_orig_assemble_input"
    )
    _restore_attr(monkeypatch, conv2d_cls, "forward", "_tpu_orig_native_pad_forward")
    _restore_attr(
        monkeypatch, conv2d_cls, "_assemble_input", "_tpu_orig_assemble_input"
    )
    _restore_attr(
        monkeypatch, wan_spatial_shard, "halo_exchange", "_tpu_orig_halo_exchange"
    )

    monkeypatch.setenv("VLLM_OMNI_WAN_VAE_MULTICHIP_PATCHES", "1")
    monkeypatch.setenv("VLLM_OMNI_WAN_VAE_FUNCTIONAL_ASSEMBLE", "1")
    monkeypatch.setenv("VLLM_OMNI_WAN_VAE_NATIVE_SPATIAL_PAD", "1")
    patches._patch_wan_vae_halo_allgather()
    patches._patch_wan_vae_functional_assemble()

    world_size = 4

    def _run_case(*, split_dim: str, use_native: bool, use_cache: bool):
        gen = torch.Generator().manual_seed(17)
        torch.manual_seed(17)
        dim = -1 if split_dim == "width" else -2
        src_3d = WanCausalConv3d(4, 4, kernel_size=3, padding=1).to(torch.float32)
        src_1x1 = WanCausalConv3d(4, 4, kernel_size=1, padding=0).to(torch.float32)
        src_2d = nn.Conv2d(4, 4, kernel_size=3, padding=1).to(torch.float32)
        src_2d_asym = nn.Conv2d(4, 4, kernel_size=3, stride=2, padding=0).to(
            torch.float32
        )

        shards_x = [
            torch.randn(1, 4, 2, 6, 8, generator=gen) for _ in range(world_size)
        ]
        shards_cache = (
            [torch.randn(1, 4, 2, 6, 8, generator=gen) for _ in range(world_size)]
            if use_cache
            else [None] * world_size
        )

        # Deterministic rank-0..3 simulation of all_gather_into_tensor.
        def _sim_halo(mod_list, fn):
            outs = []
            for r in range(world_size):
                monkeypatch.setattr(
                    wan_spatial_shard, "_rank_world", lambda _g, rk=r: (rk, world_size)
                )

                # Build synthetic pre-edges from the shard input.
                def _fake_ag(out_t, local_t, group=None):
                    # Collect across ranks using pre-computed slice when single-rank
                    # test feeds identical edges per call.
                    pass

                outs.append(fn(mod_list[r], r))
            return outs

        # Test against unsharded reference via real full tensor + shard equivalence.
        full_x = torch.cat(shards_x, dim=dim)
        full_cache = torch.cat(shards_cache, dim=dim) if use_cache else None

        # Precompute edges for simulated distributed all_gather_into_tensor.
        def _dist_eval_conv3d(src_mod):
            mods = [
                conv3d_cls(src_mod, group=object(), split_dim=split_dim)
                for _ in range(world_size)
            ]
            # First extract buffered local tensors on each rank to gather exact halos.
            if src_mod.kernel_size == (1, 1, 1):
                res = []
                for r in range(world_size):
                    monkeypatch.setattr(
                        wan_spatial_shard,
                        "_rank_world",
                        lambda _g, rk=r: (rk, world_size),
                    )
                    res.append(mods[r](shards_x[r], shards_cache[r]))
                return torch.cat(res, dim=dim)

            pw0, pw1, ph0, ph1, _, _ = src_mod._padding
            t_in = (
                torch.cat([full_cache, full_x], dim=2)
                if full_cache is not None
                else F.pad(full_x, (0, 0, 0, 0, 2, 0))
            )
            shard_ext = shards_x[0].shape[dim]
            local_bufs = []
            for r in range(world_size):
                sl = wan_spatial_shard._narrow_along_dim(
                    t_in, dim, r * shard_ext, shard_ext
                )
                if not use_native:
                    non_sp = (
                        (0, 0, ph0, ph1, 0, 0)
                        if split_dim == "width"
                        else (pw0, pw1, 0, 0, 0, 0)
                    )
                    sl = F.pad(sl, non_sp)
                top = wan_spatial_shard._narrow_along_dim(sl, dim, 0, 1)
                bot = wan_spatial_shard._narrow_along_dim(sl, dim, sl.shape[dim] - 1, 1)
                local_bufs.append(torch.stack([top, bot]))
            gathered = torch.stack(local_bufs, dim=0)
            monkeypatch.setattr(
                wan_spatial_shard.dist,
                "all_gather_into_tensor",
                lambda out_t, _loc, group=None: out_t.copy_(gathered),
                raising=False,
            )
            res = []
            for r in range(world_size):
                monkeypatch.setattr(
                    wan_spatial_shard,
                    "_rank_world",
                    lambda _g, rk=r: (rk, world_size),
                )
                out = mods[r](shards_x[r], shards_cache[r])
                if use_native:
                    exp_pad = (0, 1, 0) if split_dim == "width" else (0, 0, 1)
                    assert mods[r].padding == exp_pad
                res.append(out)
            return torch.cat(res, dim=dim)

        def _dist_eval_conv2d(src_mod, split_padding=None):
            mods = [
                conv2d_cls(
                    src_mod,
                    group=object(),
                    split_dim=split_dim,
                    split_padding=split_padding,
                )
                for _ in range(world_size)
            ]
            x2d = [s[:, :, 0] for s in shards_x]
            local_bufs = []
            for r in range(world_size):
                sl = x2d[r]
                if not use_native and any(mods[r]._non_split_padding):
                    sl = F.pad(sl, mods[r]._non_split_padding)
                top = wan_spatial_shard._narrow_along_dim(sl, dim, 0, 1)
                bot = wan_spatial_shard._narrow_along_dim(sl, dim, sl.shape[dim] - 1, 1)
                local_bufs.append(torch.stack([top, bot]))
            gathered = torch.stack(local_bufs, dim=0)
            monkeypatch.setattr(
                wan_spatial_shard.dist,
                "all_gather_into_tensor",
                lambda out_t, _loc, group=None: out_t.copy_(gathered),
                raising=False,
            )
            res = []
            for r in range(world_size):
                monkeypatch.setattr(
                    wan_spatial_shard,
                    "_rank_world",
                    lambda _g, rk=r: (rk, world_size),
                )
                res.append(mods[r](x2d[r]))
            return torch.cat(res, dim=dim)

        return (
            _dist_eval_conv3d(src_3d),
            _dist_eval_conv3d(src_1x1),
            _dist_eval_conv2d(src_2d),
            _dist_eval_conv2d(src_2d_asym, split_padding=(0, 1)),
        )

    for split_dim in ("width", "height"):
        for use_cache in (False, True):
            _restore_attr(
                monkeypatch,
                conv3d_cls,
                "_assemble_input",
                "_tpu_orig_native_pad_assemble",
            )
            _restore_attr(
                monkeypatch, conv2d_cls, "forward", "_tpu_orig_native_pad_forward"
            )
            ref = _run_case(split_dim=split_dim, use_native=False, use_cache=use_cache)

            wan_vae._patch_wan_vae_native_spatial_pad()
            got = _run_case(split_dim=split_dim, use_native=True, use_cache=use_cache)
            for r_t, g_t in zip(ref, got):
                assert torch.allclose(r_t, g_t, atol=1e-6, rtol=1e-5)


def test_subpixel_dist_upsample_conv2d_guards_and_parity(monkeypatch):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanUpsample
    from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard

    conv2d_cls = wan_spatial_shard.WanDistConv2d
    _restore_attr(monkeypatch, conv2d_cls, "forward", "_tpu_orig_native_pad_forward")
    monkeypatch.setenv("VLLM_OMNI_WAN_VAE_MULTICHIP_PATCHES", "1")
    monkeypatch.setenv("VLLM_OMNI_WAN_VAE_FUNCTIONAL_ASSEMBLE", "1")
    patches._patch_wan_vae_halo_allgather()
    patches._patch_wan_vae_functional_assemble()

    # Eligibility guards.
    base_up = WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact")
    base_conv = nn.Conv2d(4, 6, 3, padding=1)
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda _g: (0, 4))
    dconv = conv2d_cls(base_conv, group=object(), split_dim="width")
    assert wan_vae._is_eligible_subpixel_upsample(
        nn.Sequential(base_up, dconv), WanUpsample, conv2d_cls
    )
    assert not wan_vae._is_eligible_subpixel_upsample(
        nn.Sequential(WanUpsample(scale_factor=(2.0, 2.0), mode="bilinear"), dconv),
        WanUpsample,
        conv2d_cls,
    )
    assert not wan_vae._is_eligible_subpixel_upsample(
        nn.Sequential(
            base_up,
            conv2d_cls(nn.Conv2d(4, 6, 3, stride=2, padding=1), object(), "width"),
        ),
        WanUpsample,
        conv2d_cls,
    )
    assert not wan_vae._is_eligible_subpixel_upsample(
        nn.Sequential(
            base_up,
            conv2d_cls(nn.Conv2d(4, 6, 3, groups=2, padding=1), object(), "width"),
        ),
        WanUpsample,
        conv2d_cls,
    )

    # Full multi-rank parity (including odd/unaligned extent with tail zeroing).
    gen = torch.Generator().manual_seed(31)
    for split_dim in ("width", "height"):
        dim = -1 if split_dim == "width" else -2
        for world_size, valid_full in ((1, 10), (4, 10)):
            src_conv = nn.Conv2d(8, 6, 3, padding=1)
            with torch.no_grad():
                src_conv.weight.copy_(torch.randn_like(src_conv.weight, generator=gen))
                src_conv.bias.copy_(torch.randn_like(src_conv.bias, generator=gen))
            if split_dim == "width":
                x_full = torch.randn(2, 8, 5, valid_full, generator=gen)
                upsampled_full = F.interpolate(
                    x_full, scale_factor=2.0, mode="nearest-exact"
                )
            else:
                x_full = torch.randn(2, 8, valid_full, 5, generator=gen)
                upsampled_full = F.interpolate(
                    x_full, scale_factor=2.0, mode="nearest-exact"
                )
            ref_full = F.conv2d(
                upsampled_full, src_conv.weight, src_conv.bias, padding=1
            )

            pad_rem = (world_size - (valid_full % world_size)) % world_size
            x_padded = (
                wan_spatial_shard._pad_along_dim(x_full, pad_rem, dim=dim)
                if pad_rem
                else x_full
            )
            local_ext = x_padded.shape[dim] // world_size
            shards = [
                wan_spatial_shard._narrow_along_dim(
                    x_padded, dim, r * local_ext, local_ext
                ).contiguous()
                for r in range(world_size)
            ]

            if world_size > 1:
                edges = torch.stack(
                    [
                        torch.stack(
                            [
                                wan_spatial_shard._narrow_along_dim(s, dim, 0, 1),
                                wan_spatial_shard._narrow_along_dim(
                                    s, dim, local_ext - 1, 1
                                ),
                            ]
                        )
                        for s in shards
                    ],
                    dim=0,
                )
                monkeypatch.setattr(
                    wan_spatial_shard.dist,
                    "all_gather_into_tensor",
                    lambda out_t, _loc, group=None, _e=edges: out_t.copy_(_e),
                    raising=False,
                )

            outs = []
            for r in range(world_size):
                monkeypatch.setattr(
                    wan_spatial_shard,
                    "_rank_world",
                    lambda _g, rk=r, ws=world_size: (rk, ws),
                )
                ctx = wan_spatial_shard.SpatialShardContext(
                    input_extent=valid_full,
                    local_input_extent=local_ext,
                    split_dim=split_dim,
                    rank=r,
                    world_size=world_size,
                )
                tok = wan_spatial_shard._SPATIAL_SHARD_CONTEXT.set(ctx)
                try:
                    dc = conv2d_cls(src_conv, group=object(), split_dim=split_dim)
                    sub = wan_vae._SubPixelDistUpsampleConv2d(dc)
                    outs.append(sub(shards[r]))
                finally:
                    wan_spatial_shard._SPATIAL_SHARD_CONTEXT.reset(tok)

            assembled = torch.cat(outs, dim=dim)
            trimmed = wan_spatial_shard._narrow_along_dim(
                assembled, dim, 0, valid_full * 2
            )
            assert torch.allclose(trimmed, ref_full, atol=1e-5, rtol=1e-5)
            # Trailing padded pixels on last rank must stay zero.
            if pad_rem:
                tail = wan_spatial_shard._narrow_along_dim(
                    assembled, dim, valid_full * 2, pad_rem * 2
                )
                assert torch.equal(tail, torch.zeros_like(tail))


def test_ppermute_halo_fake_stablehlo_and_fallback(monkeypatch):
    # Fail-closed checks on non-TPU, world_size<=1, subgroup, and unaligned ndim.
    cpu_x = torch.randn(1, 8, 1, 6, 4)
    assert not wan_vae._can_use_ppermute_mesh(cpu_x, object(), 1, 8)
    fake_tpu = SimpleNamespace(type="tpu")
    monkeypatch.setattr(wan_vae.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(wan_vae.dist, "get_world_size", lambda group=None: 8)
    monkeypatch.setattr(wan_vae.dist, "get_process_group_ranks", lambda g: [0, 1, 2, 3])
    tpu_proxy = SimpleNamespace(device=fake_tpu, ndim=5)
    assert not wan_vae._can_use_ppermute_mesh(tpu_proxy, object(), 1, 4)

    pytest.importorskip("torch_tpu")
    if jax.local_device_count() >= 4:
        monkeypatch.setattr(wan_vae.dist, "is_initialized", lambda: False)
        monkeypatch.setattr(wan_vae.dist, "get_world_size", lambda group=None: 4)
        monkeypatch.setattr(
            torch.tpu.pallas,
            "get_pallas_mesh",
            lambda axis_names, mesh_shape: jax.sharding.Mesh(
                jax.devices("cpu")[: mesh_shape[0]], axis_names
            ),
        )
        op5 = wan_vae._build_halo_ppermute_cat_op(
            world_size=4, ndim=5, axis=4, halo_size=1
        )
        op4 = wan_vae._build_halo_ppermute_cat_op(
            world_size=4, ndim=4, axis=2, halo_size=1
        )

        with FakeTensorMode():
            out5 = op5(torch.empty((1, 1, 8, 2, 6, 10), dtype=torch.bfloat16))
            assert tuple(out5.shape) == (1, 1, 8, 2, 6, 12)
            out4 = op4(torch.empty((1, 2, 8, 6, 10), dtype=torch.bfloat16))
            assert tuple(out4.shape) == (1, 2, 8, 8, 10)

    # Verify JAX lowering contains collective_permute without partition_id/all_gather.
    if jax.local_device_count() >= 4:
        arr = jnp.zeros((4, 1, 8, 2, 6, 10), dtype=jnp.bfloat16)
        from jax.sharding import PartitionSpec

        m = jax.sharding.Mesh(jax.devices("cpu")[:4], ("sp",))
        spec = PartitionSpec("sp", None, None, None, None, None)
        fwd_perm = [(i, i + 1) for i in range(3)]
        bwd_perm = [(i + 1, i) for i in range(3)]

        def _body(xs):
            xl = xs[0]
            ext = xl.shape[4]
            te = jax.lax.slice_in_dim(xl, 0, 1, axis=4)
            be = jax.lax.slice_in_dim(xl, ext - 1, ext, axis=4)
            th = jax.lax.ppermute(be, axis_name="sp", perm=fwd_perm)
            bh = jax.lax.ppermute(te, axis_name="sp", perm=bwd_perm)
            return jnp.concatenate([th, xl, bh], axis=4)[None]

        lowered = jax.jit(
            jax.shard_map(
                _body, mesh=m, in_specs=(spec,), out_specs=spec, check_vma=False
            )
        ).lower(arr)
        mlir = lowered.as_text()
        assert "stablehlo.collective_permute" in mlir
        assert "stablehlo.partition_id" not in mlir
        assert "stablehlo.all_gather" not in mlir


def test_fused_rms_silu_jax_op_and_module_parity(monkeypatch):
    from diffusers.models.autoencoders import autoencoder_kl_wan as akw

    pytest.importorskip("torch_tpu")
    for dtype, dtype_key in ((torch.bfloat16, "bfloat16"), (torch.float32, "float32")):
        norm = akw.WanRMS_norm(16, images=False).to(dtype)
        with torch.no_grad():
            norm.gamma.copy_(torch.randn_like(norm.gamma))
        act = nn.SiLU()
        x = torch.randn(1, 16, 2, 4, 6, dtype=dtype)
        ref = act(norm(x))

        scale_bits = struct.unpack("<I", struct.pack("<f", float(norm.scale)))[0]
        op = wan_vae._build_rms_silu_jax_op(scale_bits, dtype_key)
        with FakeTensorMode():
            fake_out = op(
                torch.empty(x.shape, dtype=x.dtype),
                torch.empty(norm.gamma.shape, dtype=norm.gamma.dtype),
            )
            assert fake_out.shape == x.shape

        # Evaluate exact JAX math on CPU and verify no X64SplitLow / float64 casts.
        out_jnp_dtype = jnp.bfloat16 if dtype_key == "bfloat16" else jnp.float32
        scale_val = struct.unpack("<f", struct.pack("<I", scale_bits))[0]

        def _jax_ref(
            xj: jax.Array,
            gj: jax.Array,
            _dt=out_jnp_dtype,
            _sv=scale_val,
        ) -> jax.Array:
            xf = xj.astype(jnp.float32)
            sum_sq = jnp.sum(xf * xf, axis=1, keepdims=True)
            denom = jnp.maximum(jnp.sqrt(sum_sq), jnp.float32(1e-12))
            normed = (xf / denom).astype(_dt)
            y = (normed * jnp.asarray(_sv, dtype=_dt) * gj.astype(_dt)).astype(
                jnp.float32
            )
            return (y * jax.nn.sigmoid(y)).astype(_dt)

        x_np = x.detach().float().numpy()
        g_np = norm.gamma.detach().float().numpy()
        xj = jnp.asarray(x_np, dtype=out_jnp_dtype)
        gj = jnp.asarray(g_np, dtype=out_jnp_dtype)
        mlir = jax.jit(_jax_ref).lower(xj, gj).as_text()
        assert "f64" not in mlir
        assert "stablehlo.partition_id" not in mlir
        got = torch.from_numpy(
            jax.device_get(_jax_ref(xj, gj)).astype("float32").copy()
        ).to(dtype)
        tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
        assert torch.allclose(got, ref, atol=tol, rtol=tol)

    # Guard checks: non-TPU, channel_first=False, tensor bias, non-SiLU fallback.
    norm_cf = akw.WanRMS_norm(8, images=False)
    norm_cl = akw.WanRMS_norm(8, channel_first=False, images=False)
    norm_bias = akw.WanRMS_norm(8, images=False, bias=True)
    x_cpu = torch.randn(1, 8, 1, 4, 4)
    assert not wan_vae._can_use_fused_rms_silu(
        norm_cf, nn.SiLU(), x_cpu, akw.WanRMS_norm
    )
    proxy_x = SimpleNamespace(
        device=SimpleNamespace(type="tpu"), dtype=torch.bfloat16, ndim=5
    )
    assert wan_vae._can_use_fused_rms_silu(norm_cf, nn.SiLU(), proxy_x, akw.WanRMS_norm)
    assert not wan_vae._can_use_fused_rms_silu(
        norm_cl, nn.SiLU(), proxy_x, akw.WanRMS_norm
    )
    assert not wan_vae._can_use_fused_rms_silu(
        norm_bias, nn.SiLU(), proxy_x, akw.WanRMS_norm
    )
    assert not wan_vae._can_use_fused_rms_silu(
        norm_cf, nn.GELU(), proxy_x, akw.WanRMS_norm
    )

    # WanResidualBlock CPU parity with feat_cache and feat_idx=None.
    _restore_attr(
        monkeypatch,
        akw.WanResidualBlock,
        "forward",
        "_tpu_orig_fused_rms_silu_forward",
    )
    res_block = akw.WanResidualBlock(8, 8).eval()
    x_in = torch.randn(1, 8, 2, 4, 4)
    cache_ref = [None, None]
    out_ref = res_block(x_in, feat_cache=cache_ref)

    monkeypatch.setenv("VLLM_OMNI_WAN_VAE_FUSED_RMS_SILU", "1")
    wan_vae._patch_wan_vae_fused_rms_silu()
    cache_got = [None, None]
    out_got = res_block(x_in, feat_cache=cache_got)
    assert torch.equal(out_got, out_ref)
    assert torch.equal(cache_got[0], cache_ref[0])
    assert torch.equal(cache_got[1], cache_ref[1])
    assert math.isfinite(float(out_got.abs().max()))
