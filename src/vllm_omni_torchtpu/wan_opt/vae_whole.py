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
"""Opt-in whole-VAE Pallas Mosaic TPU megakernel for 8-TC Wan2.2 720p decode.

Ported from upstream ``vllm-omni-torchtpu`` PR #54 (credit: Jitendra Jalwaniya).

Strictly **100% math-exact** (BF16 weights/activations, FP32 accumulation, exact
FP32 RMSNorm+SiLU, exact causal padding, exact 2D (2x4) spatial inter-TC halos
and corner pixels) and **default OFF**.

Enable via:
  - ``VLLM_OMNI_WAN_VAE_JAX_WHOLE=1``: intercept 8-rank Wan2.2 720p decode in
    ``DistributedAutoencoderKLWan.tiled_decode`` (taking precedence over
    ``vae_parallel_mode="tile"`` and ``"spatial_shard_*"``) as well as
    ``wan_spatial_shard.spatial_shard_decode``, executing a single 8-rank
    ``torch.tpu.pallas.jax_op`` over a 1D ``("sp",)`` mesh with explicit
    2D ``(2, 4)`` spatial sharding (``360x320`` pixels/TC at 720p). Composes
    cleanly with ``VLLM_OMNI_WAN_UINT8_OUTPUT=1`` and
    ``VLLM_OMNI_WAN_VAE_CONV_PAD=1``.
  - ``VLLM_OMNI_WAN_VAE_JAX_WHOLE_OPT``: ``"O1"`` (default, ~20-25 s cold
    compile vs ~86 s baseline) or ``"O2"`` (max warm decode speed).
  - ``VLLM_OMNI_WAN_VAE_JAX_WHOLE_VMEM_KIB``: scoped VMEM limit in KiB applied
    exclusively to the VAE ``jax_op`` (default ``60416``; DiT and scheduler
    scopes remain completely isolated).

Design summary (TPU v7x):
  - Two-pass exact causal chunking: frame ``f0`` (1 latent frame, exact 2D
    ``dt=2`` convs since ``dt=0,1`` see zero causal pad) produces causal
    temporal caches for ``f1..f20`` (20 latent frames -> 80 output frames).
  - Packed zero-duplication layout ``(nh, T, C, M)`` with ``M = bh * W`` an
    exact multiple of 128 lanes (``2,052 GB/s`` contiguous DMA vs ``~430 GB/s``
    for narrow minor dims) and RHS-``M`` matmuls ``(3*C_out, 9*C_in) @ (9*C_in, M)``
    (``734-897 TFLOP/s`` vs ``~366 TFLOP/s`` XLA conv3d).
  - ``up_blocks.1`` (``40x90x80`` padded to ``96``, exact bottom halo spliced
    into row 90), ``up_blocks.2`` (``80x180x160``), ``up_blocks.3``
    (``80x360x320``, ``8+1`` ``K=768`` split for exact 256-MXU fill), and
    ``conv_out`` (``96->3`` padded to 8 sublanes) all fuse ``RMSNorm+SiLU``,
    causal temporal streaming, residual addition, exact FP32 horizontal border
    halo injection, and tiny ``edge_lr`` side-outputs (eliminating full-tensor
    reshape copies).
  - ``up_blocks.2`` 2x spatial upsampler uses an exact algebraically folded
    2x2 sub-pixel Pallas kernel emitting direct BF16 ``(45, 80, 96, 2560)`` via
    ``u32`` packing + ``pltpu.bitcast`` transpose interleave.
  - ``time_conv`` (``3x1x1`` causal) uses 3 exact FP32-accumulated 1x1 dots.
  - ``mid_block`` self-attention runs T-sharded across all 8 TCs with exact
    online-softmax tiled attention (zero multi-GiB logit materialization).

Any unsupported configuration (``on_chunk`` callback, ``patch_size != None``,
``pixel_policy != None``, non-BF16, non-8 world size, unsupported shape or
decoder topology) cleanly falls back to the original decode path.
"""

from __future__ import annotations

import functools
import inspect
import math
import os
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ENV = "VLLM_OMNI_WAN_VAE_JAX_WHOLE"
WAN_VAE_JAX_WHOLE_ENV = ENV
WAN_VAE_JAX_WHOLE_OPT_ENV = "VLLM_OMNI_WAN_VAE_JAX_WHOLE_OPT"
WAN_VAE_JAX_WHOLE_VMEM_KIB_ENV = "VLLM_OMNI_WAN_VAE_JAX_WHOLE_VMEM_KIB"

_PATCHED_ATTR = "_tpu_wan_vae_jax_whole_patched"
_ORIG_TILED_DECODE_ATTR = "_tpu_wan_vae_jax_whole_orig_tiled_decode"
_ORIG_SPATIAL_DECODE_ATTR = "_tpu_orig_spatial_shard_decode"
_WEIGHT_CACHE_ATTR = "_tpu_wan_vae_jax_whole_weights"
_FALLBACK_LOGGED_ATTR = "_tpu_wan_vae_jax_whole_fallback_logged"
_VALID_OPT_LEVELS = frozenset({"O0", "O1", "O2", "O3"})

# Explicit 2D (2 rows x 4 cols) neighbor permutations on a 1D ("sp",) mesh of 8 ranks.
# Acyclic: XLA zero-fills out-of-bounds outer borders automatically.
_PERM_H_FWD = [(0, 4), (1, 5), (2, 6), (3, 7)]
_PERM_H_BWD = [(4, 0), (5, 1), (6, 2), (7, 3)]
_PERM_W_FWD = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)]
_PERM_W_BWD = [(1, 0), (2, 1), (3, 2), (5, 4), (6, 5), (7, 6)]

# Target canonical 720p 81-frame shape: z=(1, 16, 21, 90, 160), world_size=8.
_WORLD_SIZE = 8
_MESH_H = 2
_MESH_W = 4


def _read_opt_level() -> str:
    raw = os.environ.get(WAN_VAE_JAX_WHOLE_OPT_ENV, "O1").strip().upper()
    if not raw:
        return "O1"
    if raw not in _VALID_OPT_LEVELS:
        raise ValueError(
            f"{WAN_VAE_JAX_WHOLE_OPT_ENV} must be one of "
            f"{sorted(_VALID_OPT_LEVELS)}, got {raw!r}"
        )
    return raw


def _read_vmem_kib() -> int:
    raw = os.environ.get(WAN_VAE_JAX_WHOLE_VMEM_KIB_ENV, "60416").strip()
    if not raw:
        return 60416
    val = int(raw)
    if val < 32768:
        raise ValueError(
            f"{WAN_VAE_JAX_WHOLE_VMEM_KIB_ENV} must be >= 32768, got {val}"
        )
    return val


def fold_subpixel_2x3_oihw(w_oihw: np.ndarray) -> dict[str, np.ndarray]:
    """Algebraically fold ``nearest-exact 2x`` + ``3x3`` conv into two ``2x3`` kernels.

    ``w_oihw`` has shape ``(C_out, C_in, 3, 3)`` (float32 values after BF16 weight
    quantization). Returns packed RHS-``M`` numpy float32 arrays:
      - ``wt``: ``(2*C_out, 6*C_in)`` for ``[y00; y01]``, ``dh in {0, 1}``
      - ``wb``: ``(2*C_out, 6*C_in)`` for ``[y10; y11]``, ``dh in {1, 2}``
      - ``w00_l``, ``w01_r``, ``w10_l``, ``w11_r``: ``(2, C_in, C_out)`` border taps.
    """
    wf = np.asarray(w_oihw, dtype=np.float32)
    co, ci, kh, kw = wf.shape
    if (kh, kw) != (3, 3):
        raise ValueError(f"Expected 3x3 conv weight, got {(kh, kw)}")
    wt = np.zeros((2 * co, 2, 3, ci), dtype=np.float32)
    wb = np.zeros((2 * co, 2, 3, ci), dtype=np.float32)
    # y00: dh in {0, 1}, dw in {0, 1}
    wt[:co, 0, 0] = wf[:, :, 0, 0]
    wt[:co, 0, 1] = wf[:, :, 0, 1] + wf[:, :, 0, 2]
    wt[:co, 1, 0] = wf[:, :, 1, 0] + wf[:, :, 2, 0]
    wt[:co, 1, 1] = wf[:, :, 1, 1] + wf[:, :, 1, 2] + wf[:, :, 2, 1] + wf[:, :, 2, 2]
    # y01: dh in {0, 1}, dw in {1, 2}
    wt[co:, 0, 1] = wf[:, :, 0, 0] + wf[:, :, 0, 1]
    wt[co:, 0, 2] = wf[:, :, 0, 2]
    wt[co:, 1, 1] = wf[:, :, 1, 0] + wf[:, :, 1, 1] + wf[:, :, 2, 0] + wf[:, :, 2, 1]
    wt[co:, 1, 2] = wf[:, :, 1, 2] + wf[:, :, 2, 2]
    # y10: dh in {1, 2}, dw in {0, 1}
    wb[:co, 0, 0] = wf[:, :, 0, 0] + wf[:, :, 1, 0]
    wb[:co, 0, 1] = wf[:, :, 0, 1] + wf[:, :, 0, 2] + wf[:, :, 1, 1] + wf[:, :, 1, 2]
    wb[:co, 1, 0] = wf[:, :, 2, 0]
    wb[:co, 1, 1] = wf[:, :, 2, 1] + wf[:, :, 2, 2]
    # y11: dh in {1, 2}, dw in {1, 2}
    wb[co:, 0, 1] = wf[:, :, 0, 0] + wf[:, :, 0, 1] + wf[:, :, 1, 0] + wf[:, :, 1, 1]
    wb[co:, 0, 2] = wf[:, :, 0, 2] + wf[:, :, 1, 2]
    wb[co:, 1, 1] = wf[:, :, 2, 0] + wf[:, :, 2, 1]
    wb[co:, 1, 2] = wf[:, :, 2, 2]
    return {
        "wt": wt.reshape(2 * co, 6 * ci),
        "wb": wb.reshape(2 * co, 6 * ci),
        "w00_l": wt[:co, :, 0, :].transpose(1, 2, 0).copy(),
        "w01_r": wt[co:, :, 2, :].transpose(1, 2, 0).copy(),
        "w10_l": wb[:co, :, 0, :].transpose(1, 2, 0).copy(),
        "w11_r": wb[co:, :, 2, :].transpose(1, 2, 0).copy(),
    }


def pack_conv3d_oidhw_to_nk(w_oidhw: torch.Tensor) -> torch.Tensor:
    """Pack ``(C_out, C_in, 3, 3, 3)`` Conv3d weight to ``(3*C_out, 9*C_in)``."""
    co, ci, kt, kh, kw = w_oidhw.shape
    if (kt, kh, kw) != (3, 3, 3):
        raise ValueError(f"Expected 3x3x3 kernel, got {(kt, kh, kw)}")
    # Order: (dt, co, dh, dw, ci) -> (3*co, 9*ci)
    return w_oidhw.permute(2, 0, 3, 4, 1).contiguous().reshape(3 * co, 9 * ci)


def unpack_nk_slices_jax(w_nk: Any, ci: int, co: int) -> tuple[Any, Any, Any]:
    """Recover ``(w_f0_hwio, w_wl_33io, w_wr_33io)`` losslessly from ``w_nk``."""
    w5 = w_nk.reshape(3, co, 3, 3, ci)
    w_f0 = w5[2].transpose(1, 2, 3, 0)  # (3, 3, ci, co)
    w_wl = w5[:, :, :, 0, :].transpose(0, 2, 3, 1)  # (3, 3, ci, co)
    w_wr = w5[:, :, :, 2, :].transpose(0, 2, 3, 1)  # (3, 3, ci, co)
    return w_f0, w_wl, w_wr


def _border_conv2d_exact_jax(strip_thc: Any, w_33io: Any) -> Any:
    """Exact FP32 3x3 conv over a 1-px border strip ``(T+2, H+2, C_in)``."""
    import jax.numpy as jnp
    from jax import lax

    return lax.conv_general_dilated(
        strip_thc[None],
        w_33io,
        (1, 1),
        "VALID",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        preferred_element_type=jnp.float32,
    )[0]


def fast_time_conv_jax(x_5d: Any, w_dhwio: Any, b: Any) -> Any:
    """Exact causal ``3x1x1`` temporal conv after ``f0`` ``"Rep"`` (2 zero pad)."""
    import jax.numpy as jnp

    x4 = x_5d[0]
    tt, hh, ww, _ = x4.shape
    tb = jnp.pad(x4, ((2, 0), (0, 0), (0, 0), (0, 0)))
    acc = (
        jnp.einsum(
            "thwc,co->thwo",
            tb[0:tt],
            w_dhwio[0, 0, 0],
            preferred_element_type=jnp.float32,
        )
        + jnp.einsum(
            "thwc,co->thwo",
            tb[1 : tt + 1],
            w_dhwio[1, 0, 0],
            preferred_element_type=jnp.float32,
        )
        + jnp.einsum(
            "thwc,co->thwo",
            tb[2 : tt + 2],
            w_dhwio[2, 0, 0],
            preferred_element_type=jnp.float32,
        )
    ).astype(jnp.bfloat16) + b
    co2 = acc.shape[-1] // 2
    return (
        acc.reshape(tt, hh, ww, 2, co2)
        .transpose(0, 3, 1, 2, 4)
        .reshape(1, tt * 2, hh, ww, co2)
    )


def _unwrap_conv(mod: Any) -> Any:
    """Unwrap ``WanDistCausalConv3d`` / ``WanDistConv2d`` wrappers if installed."""
    cur = mod
    for _ in range(4):
        inner = getattr(cur, "conv", None)
        if inner is None:
            break
        cur = inner
    return cur


def _extract_conv_wb(
    mod: Any, *, expected_shape: tuple[int, ...], allow_out_slice: bool = False
) -> tuple[torch.Tensor, torch.Tensor] | None:
    conv = _unwrap_conv(mod)
    w = getattr(conv, "weight", None)
    b = getattr(conv, "bias", None)
    if not isinstance(w, torch.Tensor) or not isinstance(b, torch.Tensor):
        return None
    w = w.detach()
    b = b.detach()
    if allow_out_slice and w.ndim == len(expected_shape):
        co = expected_shape[0]
        if (
            w.shape[0] > co
            and tuple(w.shape[1:]) == expected_shape[1:]
            and b.shape[0] >= co
        ):
            w = w[:co]
            b = b[:co]
    if tuple(w.shape) != expected_shape or tuple(b.shape) != (expected_shape[0],):
        return None
    return w.to(torch.bfloat16), b.to(torch.bfloat16)


def _extract_resample_conv(
    up_block: Any, *, expected_shape: tuple[int, ...]
) -> tuple[Any, tuple[torch.Tensor, torch.Tensor]] | None:
    """Safely extract ``(upsampler, (w, b))`` from ``up_block.upsamplers[0]``."""
    upsamplers = getattr(up_block, "upsamplers", None)
    if (
        not isinstance(upsamplers, (torch.nn.ModuleList, list, tuple))
        or len(upsamplers) < 1
    ):
        return None
    us = upsamplers[0]
    resample = getattr(us, "resample", None)
    if (
        not isinstance(
            resample, (torch.nn.Sequential, torch.nn.ModuleList, list, tuple)
        )
        or len(resample) < 2
    ):
        return None
    wb = _extract_conv_wb(resample[1], expected_shape=expected_shape)
    if wb is None:
        return None
    return us, wb


def _extract_rms_gamma_f32s(mod: Any, expected_c: int) -> torch.Tensor | None:
    gamma = getattr(mod, "gamma", None)
    bias = getattr(mod, "bias", None)
    scale = getattr(mod, "scale", None)
    if not isinstance(gamma, torch.Tensor):
        return None
    if bias is not None and not (
        not isinstance(bias, bool)
        and isinstance(bias, (int, float))
        and float(bias) == 0.0
    ):
        return None
    if isinstance(scale, torch.Tensor):
        return None
    if scale is None or abs(float(scale) - math.sqrt(expected_c)) > 1e-4:
        return None
    g_flat = gamma.detach().reshape(-1)
    if g_flat.shape[0] != expected_c:
        return None
    # Match BF16 runtime gamma quantization, then pre-multiply by sqrt(C) in FP32.
    return g_flat.to(torch.bfloat16).to(torch.float32) * math.sqrt(expected_c)


def _canonical_weight_keys() -> tuple[str, ...]:
    keys: list[str] = [
        "pq.w",
        "pq.b",
        "cin.w",
        "cin.b",
    ]
    for ri in (0, 1):
        keys.extend(
            [
                f"m{ri}.g1",
                f"m{ri}.w1",
                f"m{ri}.b1",
                f"m{ri}.g2",
                f"m{ri}.w2",
                f"m{ri}.b2",
            ]
        )
    keys.extend(["ma.g", "ma.wqkv", "ma.bqkv", "ma.wproj", "ma.bproj"])
    # up_blocks.0 (XLA conv3d, small 20x45x40)
    for ri in range(3):
        keys.extend(
            [
                f"u0.r{ri}.g1",
                f"u0.r{ri}.w1",
                f"u0.r{ri}.b1",
                f"u0.r{ri}.g2",
                f"u0.r{ri}.w2",
                f"u0.r{ri}.b2",
            ]
        )
    keys.extend(["u0.tw", "u0.tb", "u0.rw", "u0.rb"])
    # up_blocks.1 (all 6 conv3ds packed Pallas RHS-M!)
    keys.extend(["u1.r0.scw", "u1.r0.scb"])
    for ri in range(3):
        keys.extend(
            [
                f"u1.r{ri}.g1",
                f"u1.r{ri}.nk1",
                f"u1.r{ri}.b1",
                f"u1.r{ri}.g2",
                f"u1.r{ri}.nk2",
                f"u1.r{ri}.b2",
            ]
        )
    keys.extend(["u1.tw", "u1.tb", "u1.rw", "u1.rb"])
    # up_blocks.2 (all 6 conv3ds packed Pallas RHS-M + packed subpixel up2x!)
    for ri in range(3):
        keys.extend(
            [
                f"u2.r{ri}.g1",
                f"u2.r{ri}.nk1",
                f"u2.r{ri}.b1",
                f"u2.r{ri}.g2",
                f"u2.r{ri}.nk2",
                f"u2.r{ri}.b2",
            ]
        )
    keys.extend(
        [
            "u2.rw",
            "u2.wt",
            "u2.wb",
            "u2.w00l",
            "u2.w01r",
            "u2.w10l",
            "u2.w11r",
            "u2.rb",
        ]
    )
    # up_blocks.3 (all 6 conv3ds packed Pallas RHS-M)
    for ri in range(3):
        keys.extend(
            [
                f"u3.r{ri}.g1",
                f"u3.r{ri}.nk1",
                f"u3.r{ri}.b1",
                f"u3.r{ri}.g2",
                f"u3.r{ri}.nk2",
                f"u3.r{ri}.b2",
            ]
        )
    # norm_out + conv_out
    keys.extend(["no.g", "co.w", "co.nk24", "co.b"])
    return tuple(keys)


_WEIGHT_KEYS = _canonical_weight_keys()

# PyTorch's operator dispatcher caps schema argument count at 64. Stack only
# identical-shape 1D gamma/bias vectors and tiny (2, 192, 96) border taps
# (~350 KiB total) so every Conv/Linear/Pallas weight stays an unstacked
# top-level parameter while keeping total jax_op inputs at 55 (<= 64).
_SMALL_WEIGHT_STACK_GROUPS: tuple[tuple[str, ...], ...] = (
    (
        "m0.g1",
        "m0.g2",
        "m1.g1",
        "m1.g2",
        "ma.g",
        "u0.r0.g1",
        "u0.r0.g2",
        "u0.r1.g1",
        "u0.r1.g2",
        "u0.r2.g1",
        "u0.r2.g2",
        "u1.r0.g2",
        "u1.r1.g1",
        "u1.r1.g2",
        "u1.r2.g1",
        "u1.r2.g2",
    ),
    (
        "cin.b",
        "m0.b1",
        "m0.b2",
        "m1.b1",
        "m1.b2",
        "ma.bproj",
        "u0.r0.b1",
        "u0.r0.b2",
        "u0.r1.b1",
        "u0.r1.b2",
        "u0.r2.b1",
        "u0.r2.b2",
        "u1.r0.scb",
        "u1.r0.b1",
        "u1.r0.b2",
        "u1.r1.b1",
        "u1.r1.b2",
        "u1.r2.b1",
        "u1.r2.b2",
    ),
    (
        "u1.r0.g1",
        "u2.r0.g1",
        "u2.r0.g2",
        "u2.r1.g1",
        "u2.r1.g2",
        "u2.r2.g1",
        "u2.r2.g2",
    ),
    (
        "u0.rb",
        "u1.rb",
        "u2.r0.b1",
        "u2.r0.b2",
        "u2.r1.b1",
        "u2.r1.b2",
        "u2.r2.b1",
        "u2.r2.b2",
    ),
    (
        "u3.r0.g1",
        "u3.r0.g2",
        "u3.r1.g1",
        "u3.r1.g2",
        "u3.r2.g1",
        "u3.r2.g2",
        "no.g",
    ),
    (
        "u2.rb",
        "u3.r0.b1",
        "u3.r0.b2",
        "u3.r1.b1",
        "u3.r1.b2",
        "u3.r2.b1",
        "u3.r2.b2",
    ),
    ("u0.tb", "u1.tb"),
    ("u2.w00l", "u2.w01r", "u2.w10l", "u2.w11r"),
)


def _canonical_weight_groups() -> tuple[tuple[str, ...], ...]:
    grouped = {k for grp in _SMALL_WEIGHT_STACK_GROUPS for k in grp}
    singletons = tuple((k,) for k in _WEIGHT_KEYS if k not in grouped)
    return singletons + _SMALL_WEIGHT_STACK_GROUPS


_WEIGHT_GROUPS = _canonical_weight_groups()


def _pack_weight_groups(
    tmap: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    return tuple(
        tmap[grp[0]]
        if len(grp) == 1
        else torch.stack([tmap[k] for k in grp], dim=0).contiguous()
        for grp in _WEIGHT_GROUPS
    )


def _unpack_weight_groups(weight_args: tuple[Any, ...]) -> dict[str, Any]:
    wd: dict[str, Any] = {}
    for grp, arr in zip(_WEIGHT_GROUPS, weight_args, strict=True):
        if len(grp) == 1:
            wd[grp[0]] = arr
        else:
            for idx, key in enumerate(grp):
                wd[key] = arr[idx]
    return wd


def _pack_vae_weights(vae: Any) -> tuple[torch.Tensor, ...] | None:
    """Extract and pack canonical Wan2.2 decoder weights (never mutates ``vae``)."""
    decoder = getattr(vae, "decoder", None)
    post_quant = getattr(vae, "post_quant_conv", None)
    if decoder is None or post_quant is None:
        return None
    up_blocks = getattr(decoder, "up_blocks", None)
    mid = getattr(decoder, "mid_block", None)
    if up_blocks is None or len(up_blocks) != 4 or mid is None:
        return None
    if (
        len(getattr(mid, "resnets", ())) != 2
        or len(getattr(mid, "attentions", ())) != 1
    ):
        return None
    for ub in up_blocks:
        if len(getattr(ub, "resnets", ())) != 3:
            return None

    tmap: dict[str, torch.Tensor] = {}

    def _to_dhwio(w: torch.Tensor) -> torch.Tensor:
        return w.permute(2, 3, 4, 1, 0).contiguous()

    def _to_hwio(w: torch.Tensor) -> torch.Tensor:
        return w.permute(2, 3, 1, 0).contiguous()

    pq = _extract_conv_wb(post_quant, expected_shape=(16, 16, 1, 1, 1))
    cin = _extract_conv_wb(decoder.conv_in, expected_shape=(384, 16, 3, 3, 3))
    if pq is None or cin is None:
        return None
    tmap["pq.w"] = pq[0][:, :, 0, 0, 0].t().contiguous()  # (16, 16)
    tmap["pq.b"] = pq[1].contiguous()
    tmap["cin.w"] = _to_dhwio(cin[0])
    tmap["cin.b"] = cin[1].contiguous()

    for ri in (0, 1):
        rn = mid.resnets[ri]
        g1 = _extract_rms_gamma_f32s(rn.norm1, 384)
        g2 = _extract_rms_gamma_f32s(rn.norm2, 384)
        c1 = _extract_conv_wb(rn.conv1, expected_shape=(384, 384, 3, 3, 3))
        c2 = _extract_conv_wb(rn.conv2, expected_shape=(384, 384, 3, 3, 3))
        if g1 is None or g2 is None or c1 is None or c2 is None:
            return None
        tmap[f"m{ri}.g1"] = g1.contiguous()
        tmap[f"m{ri}.w1"] = _to_dhwio(c1[0])
        tmap[f"m{ri}.b1"] = c1[1].contiguous()
        tmap[f"m{ri}.g2"] = g2.contiguous()
        tmap[f"m{ri}.w2"] = _to_dhwio(c2[0])
        tmap[f"m{ri}.b2"] = c2[1].contiguous()

    attn = mid.attentions[0]
    ga = _extract_rms_gamma_f32s(attn.norm, 384)
    qkv = _extract_conv_wb(attn.to_qkv, expected_shape=(1152, 384, 1, 1))
    proj = _extract_conv_wb(attn.proj, expected_shape=(384, 384, 1, 1))
    if ga is None or qkv is None or proj is None:
        return None
    tmap["ma.g"] = ga.contiguous()
    tmap["ma.wqkv"] = qkv[0][:, :, 0, 0].t().contiguous()
    tmap["ma.bqkv"] = qkv[1].contiguous()
    tmap["ma.wproj"] = proj[0][:, :, 0, 0].t().contiguous()
    tmap["ma.bproj"] = proj[1].contiguous()

    # up_blocks.0 (384 -> 384, time_conv 384->768, resample 384->192)
    for ri in range(3):
        rn = up_blocks[0].resnets[ri]
        g1 = _extract_rms_gamma_f32s(rn.norm1, 384)
        g2 = _extract_rms_gamma_f32s(rn.norm2, 384)
        c1 = _extract_conv_wb(rn.conv1, expected_shape=(384, 384, 3, 3, 3))
        c2 = _extract_conv_wb(rn.conv2, expected_shape=(384, 384, 3, 3, 3))
        if g1 is None or g2 is None or c1 is None or c2 is None:
            return None
        tmap[f"u0.r{ri}.g1"] = g1.contiguous()
        tmap[f"u0.r{ri}.w1"] = _to_dhwio(c1[0])
        tmap[f"u0.r{ri}.b1"] = c1[1].contiguous()
        tmap[f"u0.r{ri}.g2"] = g2.contiguous()
        tmap[f"u0.r{ri}.w2"] = _to_dhwio(c2[0])
        tmap[f"u0.r{ri}.b2"] = c2[1].contiguous()

    u0_res = _extract_resample_conv(up_blocks[0], expected_shape=(192, 384, 3, 3))
    if u0_res is None:
        return None
    us0, rs0 = u0_res
    tc0 = _extract_conv_wb(
        getattr(us0, "time_conv", None), expected_shape=(768, 384, 3, 1, 1)
    )
    if tc0 is None:
        return None
    tmap["u0.tw"] = _to_dhwio(tc0[0])
    tmap["u0.tb"] = tc0[1].contiguous()
    tmap["u0.rw"] = _to_hwio(rs0[0])
    tmap["u0.rb"] = rs0[1].contiguous()

    # up_blocks.1 (r0: 192->384+shortcut; r1,r2: 384->384; tc 384->768; rs 384->192)
    sc = _extract_conv_wb(
        up_blocks[1].resnets[0].conv_shortcut, expected_shape=(384, 192, 1, 1, 1)
    )
    if sc is None:
        return None
    tmap["u1.r0.scw"] = sc[0][:, :, 0, 0, 0].t().contiguous()
    tmap["u1.r0.scb"] = sc[1].contiguous()
    for ri in range(3):
        rn = up_blocks[1].resnets[ri]
        ci1 = 192 if ri == 0 else 384
        g1 = _extract_rms_gamma_f32s(rn.norm1, ci1)
        g2 = _extract_rms_gamma_f32s(rn.norm2, 384)
        c1 = _extract_conv_wb(rn.conv1, expected_shape=(384, ci1, 3, 3, 3))
        c2 = _extract_conv_wb(rn.conv2, expected_shape=(384, 384, 3, 3, 3))
        if g1 is None or g2 is None or c1 is None or c2 is None:
            return None
        tmap[f"u1.r{ri}.g1"] = g1.contiguous()
        tmap[f"u1.r{ri}.nk1"] = pack_conv3d_oidhw_to_nk(c1[0])
        tmap[f"u1.r{ri}.b1"] = c1[1].contiguous()
        tmap[f"u1.r{ri}.g2"] = g2.contiguous()
        tmap[f"u1.r{ri}.nk2"] = pack_conv3d_oidhw_to_nk(c2[0])
        tmap[f"u1.r{ri}.b2"] = c2[1].contiguous()

    u1_res = _extract_resample_conv(up_blocks[1], expected_shape=(192, 384, 3, 3))
    if u1_res is None:
        return None
    us1, rs1 = u1_res
    tc1 = _extract_conv_wb(
        getattr(us1, "time_conv", None), expected_shape=(768, 384, 3, 1, 1)
    )
    if tc1 is None:
        return None
    tmap["u1.tw"] = _to_dhwio(tc1[0])
    tmap["u1.tb"] = tc1[1].contiguous()
    tmap["u1.rw"] = _to_hwio(rs1[0])
    tmap["u1.rb"] = rs1[1].contiguous()

    # up_blocks.2 (192->192; resample 192->96 folded into packed 2x3 sub-pixel kernels)
    for ri in range(3):
        rn = up_blocks[2].resnets[ri]
        g1 = _extract_rms_gamma_f32s(rn.norm1, 192)
        g2 = _extract_rms_gamma_f32s(rn.norm2, 192)
        c1 = _extract_conv_wb(rn.conv1, expected_shape=(192, 192, 3, 3, 3))
        c2 = _extract_conv_wb(rn.conv2, expected_shape=(192, 192, 3, 3, 3))
        if g1 is None or g2 is None or c1 is None or c2 is None:
            return None
        tmap[f"u2.r{ri}.g1"] = g1.contiguous()
        tmap[f"u2.r{ri}.nk1"] = pack_conv3d_oidhw_to_nk(c1[0])
        tmap[f"u2.r{ri}.b1"] = c1[1].contiguous()
        tmap[f"u2.r{ri}.g2"] = g2.contiguous()
        tmap[f"u2.r{ri}.nk2"] = pack_conv3d_oidhw_to_nk(c2[0])
        tmap[f"u2.r{ri}.b2"] = c2[1].contiguous()

    u2_res = _extract_resample_conv(up_blocks[2], expected_shape=(96, 192, 3, 3))
    if u2_res is None:
        return None
    _, rs2 = u2_res
    dev = rs2[0].device
    tmap["u2.rw"] = _to_hwio(rs2[0])
    tmap["u2.rb"] = rs2[1].contiguous()
    folded = fold_subpixel_2x3_oihw(rs2[0].to(torch.float32).cpu().numpy())
    for src_k, dst_k in (
        ("wt", "u2.wt"),
        ("wb", "u2.wb"),
        ("w00_l", "u2.w00l"),
        ("w01_r", "u2.w01r"),
        ("w10_l", "u2.w10l"),
        ("w11_r", "u2.w11r"),
    ):
        tmap[dst_k] = torch.from_numpy(folded[src_k]).to(
            device=dev, dtype=torch.bfloat16
        )

    # up_blocks.3 (96->96)
    for ri in range(3):
        rn = up_blocks[3].resnets[ri]
        g1 = _extract_rms_gamma_f32s(rn.norm1, 96)
        g2 = _extract_rms_gamma_f32s(rn.norm2, 96)
        c1 = _extract_conv_wb(rn.conv1, expected_shape=(96, 96, 3, 3, 3))
        c2 = _extract_conv_wb(rn.conv2, expected_shape=(96, 96, 3, 3, 3))
        if g1 is None or g2 is None or c1 is None or c2 is None:
            return None
        tmap[f"u3.r{ri}.g1"] = g1.contiguous()
        tmap[f"u3.r{ri}.nk1"] = pack_conv3d_oidhw_to_nk(c1[0])
        tmap[f"u3.r{ri}.b1"] = c1[1].contiguous()
        tmap[f"u3.r{ri}.g2"] = g2.contiguous()
        tmap[f"u3.r{ri}.nk2"] = pack_conv3d_oidhw_to_nk(c2[0])
        tmap[f"u3.r{ri}.b2"] = c2[1].contiguous()

    # norm_out + conv_out (allow_out_slice handles DIST_CONV_OUT_LANE_PAD=1)
    gno = _extract_rms_gamma_f32s(decoder.norm_out, 96)
    co = _extract_conv_wb(
        decoder.conv_out, expected_shape=(3, 96, 3, 3, 3), allow_out_slice=True
    )
    if gno is None or co is None:
        return None
    tmap["no.g"] = gno.contiguous()
    w_co_dhwio = _to_dhwio(co[0])
    tmap["co.w"] = w_co_dhwio
    # Pad each temporal tap's 3 output channels to 8 sublanes: (24, 864)
    w_co_cpu = co[0].to(torch.float32).cpu().numpy()  # (3, 96, 3, 3, 3)
    w24 = np.zeros((24, 864), dtype=np.float32)
    for dt in range(3):
        w24[dt * 8 : dt * 8 + 3] = (
            w_co_cpu[:, :, dt, :, :].transpose(0, 2, 3, 1).reshape(3, 864)
        )
    tmap["co.nk24"] = torch.from_numpy(w24).to(device=dev, dtype=torch.bfloat16)
    tmap["co.b"] = co[1].contiguous()

    return _pack_weight_groups(tmap)


def _get_or_pack_weights(vae: Any) -> tuple[torch.Tensor, ...] | None:
    cached = getattr(vae, _WEIGHT_CACHE_ATTR, None)
    if cached is not None:
        return cached
    packed = _pack_vae_weights(vae)
    if packed is not None:
        _, sync_fn = _get_tpu_compiler_helpers()
        if sync_fn is not None and any(t.device.type == "tpu" for t in packed):
            sync_fn(list(packed), wait=False)
        setattr(vae, _WEIGHT_CACHE_ATTR, packed)
    return packed


def _build_masks_jax(bh: int, width: int) -> tuple[Any, Any]:
    import jax.numpy as jnp

    m_ext = (bh + 2) * width
    ml = np.ones((1, m_ext), dtype=np.float32)
    mr = np.ones((1, m_ext), dtype=np.float32)
    for r in range(bh + 2):
        ml[0, r * width] = 0.0
        mr[0, r * width + width - 1] = 0.0
    return jnp.asarray(ml, jnp.bfloat16), jnp.asarray(mr, jnp.bfloat16)


def _make_packed_conv3d_op(
    t_frames: int,
    h_valid: int,
    width: int,
    c_in: int,
    bh: int,
    *,
    bt: int,
    split_8_1: bool,
    vmem_limit_bytes: int,
    c_out: int | None = None,
    fuse_res: bool = False,
    emit_edges: bool = False,
) -> Any:
    """Build a full-halo exact causal 3x3x3 conv op on packed ``(nh, T, C, M)``."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    bf16, f32 = jnp.bfloat16, jnp.float32
    h_pad = ((h_valid + bh - 1) // bh) * bh
    nh = h_pad // bh
    m_cols = bh * width
    m_ext = (bh + 2) * width
    strip = ((width + 127) // 128) * 128
    top_off = m_cols - strip
    top_skip = strip - width
    nb = t_frames // bt
    co_real = c_in if c_out is None else c_out
    co_pad = ((co_real + 7) // 8) * 8
    lr_stride = 2 * bh
    lr_lanes = ((bt * lr_stride + 127) // 128) * 128
    n_lr_blks = lr_lanes // 128
    pad_tail = h_pad - h_valid

    chunk_hits: dict[int, list[tuple[int, int]]] = {}
    edge_specs: list[tuple[int, int, int]] = []
    for r in range(bh):
        pl_pos = r * width
        chunk_hits.setdefault(pl_pos // 128, []).append((pl_pos % 128, r))
        edge_specs.append((pl_pos // 128, pl_pos % 128, r))
        pr_pos = r * width + (width - 1)
        chunk_hits.setdefault(pr_pos // 128, []).append((pr_pos % 128, bh + r))
        edge_specs.append((pr_pos // 128, pr_pos % 128, bh + r))

    def _inject_lr(out_f32: Any, lr_bt: Any, base: int, iota128: Any) -> Any:
        parts = []
        for blk in range(m_cols // 128):
            ch = out_f32[:, blk * 128 : (blk + 1) * 128]
            hits = chunk_hits.get(blk)
            if hits:
                for lane_dst, rel_slot in hits:
                    src = base + rel_slot
                    sb = (src // 128) * 128
                    sl = src % 128
                    v = lr_bt[:, sb : sb + 128]
                    sh = (lane_dst - sl) % 128
                    if sh != 0:
                        v = pltpu.roll(v, sh, axis=1)
                    ch = jnp.where(iota128 == lane_dst, ch + v, ch)
            parts.append(ch)
        return jnp.concatenate(parts, axis=1)

    def _gather_edges(
        out_bf: Any, eb_chunks: list[Any], base: int, iota128: Any
    ) -> None:
        for src_blk, src_lane, rel_slot in edge_specs:
            dst = base + rel_slot
            db = dst // 128
            dl = dst % 128
            v = out_bf[:, src_blk * 128 : (src_blk + 1) * 128]
            sh = (dl - src_lane) % 128
            if sh != 0:
                v = pltpu.roll(v, sh, axis=1)
            eb_chunks[db] = jnp.where(iota128 == dl, v, eb_chunks[db])

    def _conv_one(
        xt_ext: Any, w_nk: Any, ml_b: Any, mr_b: Any, gam_col: Any
    ) -> tuple[Any, Any, Any]:
        xf = xt_ext.astype(f32)
        inv = lax.rsqrt(
            jnp.maximum(jnp.sum(xf * xf, axis=0, keepdims=True), f32(1e-24))
        )
        yy = xf * inv * gam_col
        xn = (yy * jax.nn.sigmoid(yy)).astype(bf16)
        s_l = jnp.where(ml_b, pltpu.roll(xn, 1, axis=1), bf16(0.0))
        s_r = jnp.where(mr_b, pltpu.roll(xn, m_ext - 1, axis=1), bf16(0.0))
        slices = []
        for dh in range(3):
            off = dh * width
            slices.append(s_l[:, off : off + m_cols])
            slices.append(xn[:, off : off + m_cols])
            slices.append(s_r[:, off : off + m_cols])
        if split_8_1:
            cols8 = jnp.concatenate(slices[:8], axis=0)
            y = lax.dot_general(
                w_nk[:, : 8 * c_in],
                cols8,
                (((1,), (0,)), ((), ())),
                preferred_element_type=f32,
            ) + lax.dot_general(
                w_nk[:, 8 * c_in :],
                slices[8],
                (((1,), (0,)), ((), ())),
                preferred_element_type=f32,
            )
        else:
            cols = jnp.concatenate(slices, axis=0)
            y = lax.dot_general(
                w_nk, cols, (((1,), (0,)), ((), ())), preferred_element_type=f32
            )
        return y[0:co_pad], y[co_pad : 2 * co_pad], y[2 * co_pad : 3 * co_pad]

    def kern(
        x_hbm,
        cache_hbm,
        htop_hbm,
        hbot_hbm,
        lr_hbm,
        res_hbm,
        w_ref,
        b_ref,
        g_ref,
        ml_ref,
        mr_ref,
        o_hbm,
        e_hbm,
        x_buf,
        top_buf,
        bot_buf,
        lr_buf,
        res_buf,
        o_buf,
        e_buf,
        c_buf,
        ct_buf,
        cb_buf,
        a1_ref,
        a2_ref,
        sem_x,
        sem_t,
        sem_b,
        sem_lr,
        sem_res,
        sem_w,
        sem_e,
        sem_c,
    ):
        hi = pl.program_id(0)
        w_nk = w_ref[...]
        bv = b_ref[...].reshape(co_pad, 1)
        gam = g_ref[...].reshape(c_in, 1)
        ml_b = ml_ref[...] != bf16(0.0)
        mr_b = mr_ref[...] != bf16(0.0)

        def _sr(bi, slot):
            t0 = bi * bt
            ht0 = t0 + 2
            pltpu.make_async_copy(
                x_hbm.at[hi, pl.ds(t0, bt), :, :], x_buf.at[slot], sem_x.at[slot]
            ).start()

            @pl.when(hi > 0)
            def _rt():
                pltpu.make_async_copy(
                    x_hbm.at[hi - 1, pl.ds(t0, bt), :, pl.ds(top_off, strip)],
                    top_buf.at[slot],
                    sem_t.at[slot],
                ).start()

            @pl.when(hi == 0)
            def _rt0():
                pltpu.make_async_copy(
                    htop_hbm.at[pl.ds(ht0, bt), :, :], top_buf.at[slot], sem_t.at[slot]
                ).start()

            @pl.when(hi + 1 < nh)
            def _rb():
                pltpu.make_async_copy(
                    x_hbm.at[hi + 1, pl.ds(t0, bt), :, pl.ds(0, strip)],
                    bot_buf.at[slot],
                    sem_b.at[slot],
                ).start()

            @pl.when(hi == nh - 1)
            def _rbn():
                pltpu.make_async_copy(
                    hbot_hbm.at[pl.ds(ht0, bt), :, :], bot_buf.at[slot], sem_b.at[slot]
                ).start()

            pltpu.make_async_copy(
                lr_hbm.at[hi, bi, :, :], lr_buf.at[slot], sem_lr.at[slot]
            ).start()
            if fuse_res:
                pltpu.make_async_copy(
                    res_hbm.at[hi, pl.ds(t0, bt), :, :],
                    res_buf.at[slot],
                    sem_res.at[slot],
                ).start()

        def _wr(bi, slot):
            t0 = bi * bt
            ht0 = t0 + 2
            pltpu.make_async_copy(
                x_hbm.at[hi, pl.ds(t0, bt), :, :], x_buf.at[slot], sem_x.at[slot]
            ).wait()

            @pl.when(hi > 0)
            def _wt():
                pltpu.make_async_copy(
                    x_hbm.at[hi - 1, pl.ds(t0, bt), :, pl.ds(top_off, strip)],
                    top_buf.at[slot],
                    sem_t.at[slot],
                ).wait()

            @pl.when(hi == 0)
            def _wt0():
                pltpu.make_async_copy(
                    htop_hbm.at[pl.ds(ht0, bt), :, :], top_buf.at[slot], sem_t.at[slot]
                ).wait()

            @pl.when(hi + 1 < nh)
            def _wb():
                pltpu.make_async_copy(
                    x_hbm.at[hi + 1, pl.ds(t0, bt), :, pl.ds(0, strip)],
                    bot_buf.at[slot],
                    sem_b.at[slot],
                ).wait()

            @pl.when(hi == nh - 1)
            def _wbn():
                pltpu.make_async_copy(
                    hbot_hbm.at[pl.ds(ht0, bt), :, :], bot_buf.at[slot], sem_b.at[slot]
                ).wait()

            pltpu.make_async_copy(
                lr_hbm.at[hi, bi, :, :], lr_buf.at[slot], sem_lr.at[slot]
            ).wait()
            if fuse_res:
                pltpu.make_async_copy(
                    res_hbm.at[hi, pl.ds(t0, bt), :, :],
                    res_buf.at[slot],
                    sem_res.at[slot],
                ).wait()

        _sr(0, 0)

        # Single non-zero causal prelude frame c1 = f0 (c0 is exact 0 after f0).
        pltpu.make_async_copy(cache_hbm.at[hi, 0, :, :], c_buf, sem_c.at[0]).start()

        @pl.when(hi > 0)
        def _crt():
            pltpu.make_async_copy(
                cache_hbm.at[hi - 1, 0, :, pl.ds(top_off, strip)], ct_buf, sem_c.at[1]
            ).start()

        @pl.when(hi == 0)
        def _crt0():
            pltpu.make_async_copy(htop_hbm.at[1, :, :], ct_buf, sem_c.at[1]).start()

        @pl.when(hi + 1 < nh)
        def _crb():
            pltpu.make_async_copy(
                cache_hbm.at[hi + 1, 0, :, pl.ds(0, strip)], cb_buf, sem_c.at[2]
            ).start()

        @pl.when(hi == nh - 1)
        def _crbn():
            pltpu.make_async_copy(hbot_hbm.at[1, :, :], cb_buf, sem_c.at[2]).start()

        pltpu.make_async_copy(cache_hbm.at[hi, 0, :, :], c_buf, sem_c.at[0]).wait()

        @pl.when(hi > 0)
        def _cwt():
            pltpu.make_async_copy(
                cache_hbm.at[hi - 1, 0, :, pl.ds(top_off, strip)], ct_buf, sem_c.at[1]
            ).wait()

        @pl.when(hi == 0)
        def _cwt0():
            pltpu.make_async_copy(htop_hbm.at[1, :, :], ct_buf, sem_c.at[1]).wait()

        @pl.when(hi + 1 < nh)
        def _cwb():
            pltpu.make_async_copy(
                cache_hbm.at[hi + 1, 0, :, pl.ds(0, strip)], cb_buf, sem_c.at[2]
            ).wait()

        @pl.when(hi == nh - 1)
        def _cwbn():
            pltpu.make_async_copy(hbot_hbm.at[1, :, :], cb_buf, sem_c.at[2]).wait()

        cext = jnp.concatenate(
            [ct_buf[:, top_skip:], c_buf[...], cb_buf[:, :width]], axis=1
        )
        y0_c, y1_c, _ = _conv_one(cext, w_nk, ml_b, mr_b, gam)
        a2_ref[...] = y1_c
        a1_ref[...] = y0_c
        iota128 = lax.broadcasted_iota(jnp.int32, (co_pad, 128), 1)

        def bstep(bi, _):
            cur = bi & 1
            nxt = cur ^ 1

            @pl.when(bi + 1 < nb)
            def _pf():
                _sr(bi + 1, nxt)

            _wr(bi, cur)

            @pl.when(bi >= 2)
            def _wp():
                pltpu.make_async_copy(
                    o_buf.at[cur],
                    o_hbm.at[hi, pl.ds((bi - 2) * bt, bt), :, :],
                    sem_w.at[cur],
                ).wait()
                if emit_edges:
                    pltpu.make_async_copy(
                        e_buf.at[cur], e_hbm.at[hi, bi - 2, :, :], sem_e.at[cur]
                    ).wait()

            ca1, ca2 = a1_ref[...], a2_ref[...]
            lrv = lr_buf[cur]
            eb_chunks = (
                [jnp.zeros((co_pad, 128), bf16) for _ in range(n_lr_blks)]
                if emit_edges
                else None
            )
            for j in range(bt):
                xt_ext = jnp.concatenate(
                    [
                        top_buf[cur, j, :, top_skip:],
                        x_buf[cur, j],
                        bot_buf[cur, j, :, :width],
                    ],
                    axis=1,
                )
                y0, y1, y2 = _conv_one(xt_ext, w_nk, ml_b, mr_b, gam)
                out_f32 = _inject_lr(ca2 + y2, lrv, j * lr_stride, iota128)
                out_bf = out_f32.astype(bf16) + bv
                if fuse_res:
                    out_bf = out_bf + res_buf[cur, j]
                if emit_edges:
                    _gather_edges(out_bf, eb_chunks, j * lr_stride, iota128)
                o_buf[cur, j] = out_bf
                ca2 = ca1 + y1
                ca1 = y0
            a1_ref[...] = ca1
            a2_ref[...] = ca2
            pltpu.make_async_copy(
                o_buf.at[cur], o_hbm.at[hi, pl.ds(bi * bt, bt), :, :], sem_w.at[cur]
            ).start()
            if emit_edges:
                e_buf[cur] = (
                    eb_chunks[0]
                    if n_lr_blks == 1
                    else jnp.concatenate(eb_chunks, axis=1)
                )
                pltpu.make_async_copy(
                    e_buf.at[cur], e_hbm.at[hi, bi, :, :], sem_e.at[cur]
                ).start()

        lax.fori_loop(0, nb, bstep, None)
        for k in (nb - 2, nb - 1):
            if k >= 0:
                pltpu.make_async_copy(
                    o_buf.at[k & 1],
                    o_hbm.at[hi, pl.ds(k * bt, bt), :, :],
                    sem_w.at[k & 1],
                ).wait()
                if emit_edges:
                    pltpu.make_async_copy(
                        e_buf.at[k & 1], e_hbm.at[hi, k, :, :], sem_e.at[k & 1]
                    ).wait()

    res_shape = (2, bt, co_pad, m_cols) if fuse_res else (1, 1, 8, 128)
    e_hbm_shape = (nh, nb, co_pad, lr_lanes) if emit_edges else (1, 1, 8, 128)
    e_buf_shape = (2, co_pad, lr_lanes) if emit_edges else (1, 8, 128)
    ml_c, mr_c = _build_masks_jax(bh, width)

    def _unpack_edges(e_pk: Any) -> tuple[Any, Any]:
        e = e_pk[:, :, :, : bt * 2 * bh].reshape(nh, nb, co_pad, bt, 2, bh)
        c0 = (
            e[:, :, :, :, 0, :]
            .transpose(1, 3, 0, 4, 2)
            .reshape(t_frames, h_pad, co_pad)[:, :h_valid, :]
        )
        c_e = (
            e[:, :, :, :, 1, :]
            .transpose(1, 3, 0, 4, 2)
            .reshape(t_frames, h_pad, co_pad)[:, :h_valid, :]
        )
        return c0, c_e

    def apply(
        x_pk: Any,
        edges_x: tuple[Any, Any],
        cache_f0_thwc: Any,
        w_nk: Any,
        w_l: Any,
        w_r: Any,
        bias: Any,
        g_f32s: Any,
        res_pk: Any = None,
    ) -> Any:
        c0_x, c_e_x = edges_x
        f0_hwc = cache_f0_thwc[0, 0]
        f0_pad = (
            jnp.pad(f0_hwc, ((0, pad_tail), (0, 0), (0, 0))) if pad_tail else f0_hwc
        )
        f0_pk = (
            f0_pad.reshape(nh, bh, width, c_in)
            .transpose(0, 3, 1, 2)
            .reshape(nh, 1, c_in, m_cols)
        )

        if pad_tail == 0:
            z_row = jnp.zeros((1, c_in, strip), bf16)
            htop_src = jnp.concatenate(
                [z_row, f0_pk[nh - 1, :, :, top_off:], x_pk[nh - 1, :, :, top_off:]],
                axis=0,
            )
            hbot_src = jnp.concatenate(
                [z_row, f0_pk[0, :, :, :strip], x_pk[0, :, :, :strip]], axis=0
            )
            htop = lax.ppermute(htop_src, axis_name="sp", perm=_PERM_H_FWD)
            hbot = lax.ppermute(hbot_src, axis_name="sp", perm=_PERM_H_BWD)
            x_in, f0_in = x_pk, f0_pk
            ht_l_px, ht_r_px = (
                htop[:, :, top_skip : top_skip + 1],
                htop[:, :, strip - 1 : strip],
            )
            hb_l_px, hb_r_px = hbot[:, :, 0:1], hbot[:, :, width - 1 : width]
        else:
            vrows = bh - pad_tail
            last_row_off = (vrows - 1) * width
            z_w = jnp.zeros((1, c_in, width), bf16)
            htop_w = lax.ppermute(
                jnp.concatenate(
                    [
                        z_w,
                        f0_pk[nh - 1, :, :, last_row_off : last_row_off + width],
                        x_pk[nh - 1, :, :, last_row_off : last_row_off + width],
                    ],
                    axis=0,
                ),
                axis_name="sp",
                perm=_PERM_H_FWD,
            )
            hbot_w = lax.ppermute(
                jnp.concatenate(
                    [z_w, f0_pk[0, :, :, :width], x_pk[0, :, :, :width]], axis=0
                ),
                axis_name="sp",
                perm=_PERM_H_BWD,
            )
            htop = jnp.pad(htop_w, ((0, 0), (0, 0), (top_skip, 0)))
            hbot = jnp.zeros((t_frames + 2, c_in, strip), bf16)
            rem_zero = (pad_tail - 1) * width
            t_last_x = jnp.concatenate(
                [
                    x_pk[nh - 1, :, :, : vrows * width],
                    hbot_w[2:],
                    jnp.zeros((t_frames, c_in, rem_zero), bf16),
                ],
                axis=2,
            )
            t_last_f0 = jnp.concatenate(
                [
                    f0_pk[nh - 1, :, :, : vrows * width],
                    hbot_w[1:2],
                    jnp.zeros((1, c_in, rem_zero), bf16),
                ],
                axis=2,
            )
            x_in = x_pk.at[nh - 1].set(t_last_x)
            f0_in = f0_pk.at[nh - 1].set(t_last_f0)
            ht_l_px, ht_r_px = htop_w[:, :, 0:1], htop_w[:, :, width - 1 : width]
            hb_l_px, hb_r_px = hbot_w[:, :, 0:1], hbot_w[:, :, width - 1 : width]

        z_col = jnp.zeros((1, h_valid, c_in), bf16)
        c0_c = jnp.concatenate([z_col, f0_hwc[None, :, 0, :]], axis=0)
        c_e_c = jnp.concatenate([z_col, f0_hwc[None, :, width - 1, :]], axis=0)
        col_l = jnp.concatenate(
            [
                ht_l_px.transpose(0, 2, 1),
                jnp.concatenate([c0_c, c0_x], axis=0),
                hb_l_px.transpose(0, 2, 1),
            ],
            axis=1,
        )
        col_r = jnp.concatenate(
            [
                ht_r_px.transpose(0, 2, 1),
                jnp.concatenate([c_e_c, c_e_x], axis=0),
                hb_r_px.transpose(0, 2, 1),
            ],
            axis=1,
        )

        def _norm_silu(a: Any) -> Any:
            xf = a.astype(f32)
            inv = lax.rsqrt(
                jnp.maximum(jnp.sum(xf * xf, axis=-1, keepdims=True), f32(1e-24))
            )
            yy = xf * inv * g_f32s
            return (yy * jax.nn.sigmoid(yy)).astype(bf16)

        wl = _norm_silu(lax.ppermute(col_r, axis_name="sp", perm=_PERM_W_FWD))
        wr = _norm_silu(lax.ppermute(col_l, axis_name="sp", perm=_PERM_W_BWD))

        cl = _border_conv2d_exact_jax(wl, w_l)
        cr = _border_conv2d_exact_jax(wr, w_r)
        if pad_tail:
            cl = jnp.pad(cl, ((0, 0), (0, pad_tail), (0, 0)))
            cr = jnp.pad(cr, ((0, 0), (0, pad_tail), (0, 0)))
        if co_real < co_pad:
            cl = jnp.pad(cl, ((0, 0), (0, 0), (0, co_pad - co_real)))
            cr = jnp.pad(cr, ((0, 0), (0, 0), (0, co_pad - co_real)))
            b_arg = jnp.pad(bias, (0, co_pad - co_real))
        else:
            b_arg = bias
        both = jnp.concatenate(
            [cl.reshape(nb, bt, nh, bh, co_pad), cr.reshape(nb, bt, nh, bh, co_pad)],
            axis=3,
        )
        corr_lr = both.transpose(2, 0, 4, 1, 3).reshape(nh, nb, co_pad, bt * 2 * bh)
        if corr_lr.shape[-1] < lr_lanes:
            corr_lr = jnp.pad(
                corr_lr, ((0, 0), (0, 0), (0, 0), (0, lr_lanes - corr_lr.shape[-1]))
            )

        res_arg = res_pk if fuse_res else jnp.zeros((1, 1, 8, 128), bf16)
        out_pk, e_pk = pl.pallas_call(
            kern,
            out_shape=(
                jax.ShapeDtypeStruct((nh, t_frames, co_pad, m_cols), bf16),
                jax.ShapeDtypeStruct(e_hbm_shape, bf16),
            ),
            grid=(nh,),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec((3 * co_pad, 9 * c_in), lambda _: (0, 0)),
                pl.BlockSpec((co_pad,), lambda _: (0,)),
                pl.BlockSpec((c_in,), lambda _: (0,)),
                pl.BlockSpec((1, m_ext), lambda _: (0, 0)),
                pl.BlockSpec((1, m_ext), lambda _: (0, 0)),
            ],
            out_specs=(
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ),
            scratch_shapes=[
                pltpu.VMEM((2, bt, c_in, m_cols), bf16),
                pltpu.VMEM((2, bt, c_in, strip), bf16),
                pltpu.VMEM((2, bt, c_in, strip), bf16),
                pltpu.VMEM((2, co_pad, lr_lanes), f32),
                pltpu.VMEM(res_shape, bf16),
                pltpu.VMEM((2, bt, co_pad, m_cols), bf16),
                pltpu.VMEM(e_buf_shape, bf16),
                pltpu.VMEM((c_in, m_cols), bf16),
                pltpu.VMEM((c_in, strip), bf16),
                pltpu.VMEM((c_in, strip), bf16),
                pltpu.VMEM((co_pad, m_cols), f32),
                pltpu.VMEM((co_pad, m_cols), f32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((3,)),
            ],
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",),
                vmem_limit_bytes=vmem_limit_bytes,
            ),
        )(x_in, f0_in, htop, hbot, corr_lr, res_arg, w_nk, b_arg, g_f32s, ml_c, mr_c)
        return (out_pk, _unpack_edges(e_pk)) if emit_edges else out_pk

    return apply


def _make_packed_up2x_op(t_frames: int, *, bt: int, vmem_limit_bytes: int) -> Any:
    """Direct-BF16 sub-pixel 2x upsampler ``(15,T,192,1920) -> (45,T,96,2560)``."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    bf16, f32 = jnp.bfloat16, jnp.float32
    nh_in, bh_in, w_in, c_in, c_out = 15, 12, 160, 192, 96
    m_in, m_ext, strip, top_off, top_skip = 1920, 2240, 256, 1664, 96
    nb = t_frames // bt
    lr_stride = 4 * bh_in
    lr_lanes = ((bt * lr_stride + 127) // 128) * 128
    n_lr_blks = lr_lanes // 128

    hits_l: dict[int, list[tuple[int, int]]] = {}
    hits_r: dict[int, list[tuple[int, int]]] = {}
    specs_l: list[tuple[int, int, int]] = []
    specs_r: list[tuple[int, int, int]] = []
    for r in range(bh_in):
        pl_p = r * w_in
        hits_l.setdefault(pl_p // 128, []).append((pl_p % 128, r))
        specs_l.append((pl_p // 128, pl_p % 128, r))
        pr_p = r * w_in + (w_in - 1)
        hits_r.setdefault(pr_p // 128, []).append((pr_p % 128, r))
        specs_r.append((pr_p // 128, pr_p % 128, r))

    def _inject(
        out_f32: Any,
        lr_bt: Any,
        base: int,
        hits_map: dict[int, list[tuple[int, int]]],
        iota128: Any,
    ) -> Any:
        parts = []
        for blk in range(m_in // 128):
            ch = out_f32[:, blk * 128 : (blk + 1) * 128]
            hits = hits_map.get(blk)
            if hits:
                for lane_dst, rel_slot in hits:
                    src = base + rel_slot
                    sb = (src // 128) * 128
                    sl = src % 128
                    v = lr_bt[:, sb : sb + 128]
                    sh = (lane_dst - sl) % 128
                    if sh != 0:
                        v = pltpu.roll(v, sh, axis=1)
                    ch = jnp.where(iota128 == lane_dst, ch + v, ch)
            parts.append(ch)
        return jnp.concatenate(parts, axis=1)

    def _gather(
        out_bf: Any,
        eb_c: list[Any],
        base: int,
        specs: list[tuple[int, int, int]],
        iota128: Any,
    ) -> None:
        for src_blk, src_lane, rel_slot in specs:
            dst = base + rel_slot
            db = dst // 128
            dl = dst % 128
            v = out_bf[:, src_blk * 128 : (src_blk + 1) * 128]
            sh = (dl - src_lane) % 128
            if sh != 0:
                v = pltpu.roll(v, sh, axis=1)
            eb_c[db] = jnp.where(iota128 == dl, v, eb_c[db])

    def _ilv_bf16(a: Any, b: Any) -> Any:
        au = lax.bitcast_convert_type(a.T, jnp.uint16).astype(jnp.uint32)
        bu = lax.bitcast_convert_type(b.T, jnp.uint16).astype(jnp.uint32)
        return pltpu.bitcast(au | (bu << jnp.uint32(16)), bf16).T

    def kern(
        xh,
        hth,
        hbh,
        lrh,
        wtr,
        wbr,
        br,
        mlr,
        mrr,
        oh,
        eh,
        xb,
        tb,
        bb,
        lrb,
        ob,
        eb,
        sx,
        st,
        sb,
        slr,
        sw,
        se,
    ):
        hi = pl.program_id(0)
        wt, wb = wtr[...], wbr[...]
        bv = br[...].reshape(c_out, 1)
        mlb = mlr[...] != bf16(0.0)
        mrb = mrr[...] != bf16(0.0)
        iota128 = lax.broadcasted_iota(jnp.int32, (c_out, 128), 1)

        def _sr(bi, sl):
            t0 = bi * bt
            pltpu.make_async_copy(
                xh.at[hi, pl.ds(t0, bt), :, :], xb.at[sl], sx.at[sl]
            ).start()

            @pl.when(hi > 0)
            def _rt():
                pltpu.make_async_copy(
                    xh.at[hi - 1, pl.ds(t0, bt), :, pl.ds(top_off, strip)],
                    tb.at[sl],
                    st.at[sl],
                ).start()

            @pl.when(hi == 0)
            def _rt0():
                pltpu.make_async_copy(
                    hth.at[pl.ds(t0, bt), :, :], tb.at[sl], st.at[sl]
                ).start()

            @pl.when(hi + 1 < nh_in)
            def _rb():
                pltpu.make_async_copy(
                    xh.at[hi + 1, pl.ds(t0, bt), :, pl.ds(0, strip)],
                    bb.at[sl],
                    sb.at[sl],
                ).start()

            @pl.when(hi == nh_in - 1)
            def _rbn():
                pltpu.make_async_copy(
                    hbh.at[pl.ds(t0, bt), :, :], bb.at[sl], sb.at[sl]
                ).start()

            pltpu.make_async_copy(lrh.at[hi, bi, :, :], lrb.at[sl], slr.at[sl]).start()

        def _wr(bi, sl):
            t0 = bi * bt
            pltpu.make_async_copy(
                xh.at[hi, pl.ds(t0, bt), :, :], xb.at[sl], sx.at[sl]
            ).wait()

            @pl.when(hi > 0)
            def _wt():
                pltpu.make_async_copy(
                    xh.at[hi - 1, pl.ds(t0, bt), :, pl.ds(top_off, strip)],
                    tb.at[sl],
                    st.at[sl],
                ).wait()

            @pl.when(hi == 0)
            def _wt0():
                pltpu.make_async_copy(
                    hth.at[pl.ds(t0, bt), :, :], tb.at[sl], st.at[sl]
                ).wait()

            @pl.when(hi + 1 < nh_in)
            def _wb():
                pltpu.make_async_copy(
                    xh.at[hi + 1, pl.ds(t0, bt), :, pl.ds(0, strip)],
                    bb.at[sl],
                    sb.at[sl],
                ).wait()

            @pl.when(hi == nh_in - 1)
            def _wbn():
                pltpu.make_async_copy(
                    hbh.at[pl.ds(t0, bt), :, :], bb.at[sl], sb.at[sl]
                ).wait()

            pltpu.make_async_copy(lrh.at[hi, bi, :, :], lrb.at[sl], slr.at[sl]).wait()

        _sr(0, 0)

        def bstep(bi, _):
            cur = bi & 1
            nxt = cur ^ 1

            @pl.when(bi + 1 < nb)
            def _pf():
                _sr(bi + 1, nxt)

            _wr(bi, cur)

            @pl.when(bi >= 2)
            def _wp():
                for s in range(3):
                    pltpu.make_async_copy(
                        ob.at[cur, s],
                        oh.at[hi * 3 + s, pl.ds((bi - 2) * bt, bt), :, :],
                        sw.at[cur * 3 + s],
                    ).wait()
                pltpu.make_async_copy(
                    eb.at[cur], eh.at[hi, bi - 2, :, :], se.at[cur]
                ).wait()

            lrv = lrb[cur]
            eb_c = [jnp.zeros((c_out, 128), bf16) for _ in range(n_lr_blks)]
            for j in range(bt):
                xt = jnp.concatenate(
                    [tb[cur, j, :, top_skip:], xb[cur, j], bb[cur, j, :, :w_in]], axis=1
                )
                s_l = jnp.where(mlb, pltpu.roll(xt, 1, axis=1), bf16(0.0))
                s_r = jnp.where(mrb, pltpu.roll(xt, m_ext - 1, axis=1), bf16(0.0))
                r0 = [s_l[:, :m_in], xt[:, :m_in], s_r[:, :m_in]]
                r1 = [
                    s_l[:, w_in : w_in + m_in],
                    xt[:, w_in : w_in + m_in],
                    s_r[:, w_in : w_in + m_in],
                ]
                r2 = [
                    s_l[:, 2 * w_in : 2 * w_in + m_in],
                    xt[:, 2 * w_in : 2 * w_in + m_in],
                    s_r[:, 2 * w_in : 2 * w_in + m_in],
                ]
                yt = lax.dot_general(
                    wt,
                    jnp.concatenate(r0 + r1, axis=0),
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=f32,
                )
                yb = lax.dot_general(
                    wb,
                    jnp.concatenate(r1 + r2, axis=0),
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=f32,
                )
                b0 = j * lr_stride
                y00 = _inject(yt[:c_out], lrv, b0, hits_l, iota128).astype(bf16) + bv
                y01 = (
                    _inject(yt[c_out:], lrv, b0 + bh_in, hits_r, iota128).astype(bf16)
                    + bv
                )
                y10 = (
                    _inject(yb[:c_out], lrv, b0 + 2 * bh_in, hits_l, iota128).astype(
                        bf16
                    )
                    + bv
                )
                y11 = (
                    _inject(yb[c_out:], lrv, b0 + 3 * bh_in, hits_r, iota128).astype(
                        bf16
                    )
                    + bv
                )
                _gather(y00, eb_c, b0, specs_l, iota128)
                _gather(y01, eb_c, b0 + bh_in, specs_r, iota128)
                _gather(y10, eb_c, b0 + 2 * bh_in, specs_l, iota128)
                _gather(y11, eb_c, b0 + 3 * bh_in, specs_r, iota128)
                top = _ilv_bf16(y00, y01)
                bot = _ilv_bf16(y10, y11)
                for s in range(3):
                    rows = []
                    for r in range(4):
                        off = (s * 4 + r) * 320
                        rows.append(top[:, off : off + 320])
                        rows.append(bot[:, off : off + 320])
                    ob[cur, s, j] = jnp.concatenate(rows, axis=1)
            for s in range(3):
                pltpu.make_async_copy(
                    ob.at[cur, s],
                    oh.at[hi * 3 + s, pl.ds(bi * bt, bt), :, :],
                    sw.at[cur * 3 + s],
                ).start()
            eb[cur] = eb_c[0] if n_lr_blks == 1 else jnp.concatenate(eb_c, axis=1)
            pltpu.make_async_copy(eb.at[cur], eh.at[hi, bi, :, :], se.at[cur]).start()

        lax.fori_loop(0, nb, bstep, None)
        for k in (nb - 2, nb - 1):
            if k >= 0:
                for s in range(3):
                    pltpu.make_async_copy(
                        ob.at[k & 1, s],
                        oh.at[hi * 3 + s, pl.ds(k * bt, bt), :, :],
                        sw.at[(k & 1) * 3 + s],
                    ).wait()
                pltpu.make_async_copy(
                    eb.at[k & 1], eh.at[hi, k, :, :], se.at[k & 1]
                ).wait()

    ml_c, mr_c = _build_masks_jax(bh_in, w_in)

    def apply(
        x_pk: Any,
        edges_x: tuple[Any, Any],
        wt: Any,
        wb: Any,
        w00l: Any,
        w01r: Any,
        w10l: Any,
        w11r: Any,
        bias: Any,
    ) -> tuple[Any, tuple[Any, Any]]:
        c0_x, c_e_x = edges_x
        ht = lax.ppermute(
            x_pk[nh_in - 1, :, :, top_off:], axis_name="sp", perm=_PERM_H_FWD
        )
        hb = lax.ppermute(x_pk[0, :, :, :strip], axis_name="sp", perm=_PERM_H_BWD)
        col_l = jnp.concatenate(
            [
                ht[:, :, top_skip : top_skip + 1].transpose(0, 2, 1),
                c0_x,
                hb[:, :, 0:1].transpose(0, 2, 1),
            ],
            axis=1,
        )
        col_r = jnp.concatenate(
            [
                ht[:, :, strip - 1 : strip].transpose(0, 2, 1),
                c_e_x,
                hb[:, :, w_in - 1 : w_in].transpose(0, 2, 1),
            ],
            axis=1,
        )
        wl = lax.ppermute(col_r, axis_name="sp", perm=_PERM_W_FWD)
        wr = lax.ppermute(col_l, axis_name="sp", perm=_PERM_W_BWD)
        c00 = jnp.einsum(
            "thc,co->tho", wl[:, :-2], w00l[0], preferred_element_type=f32
        ) + jnp.einsum("thc,co->tho", wl[:, 1:-1], w00l[1], preferred_element_type=f32)
        c01 = jnp.einsum(
            "thc,co->tho", wr[:, :-2], w01r[0], preferred_element_type=f32
        ) + jnp.einsum("thc,co->tho", wr[:, 1:-1], w01r[1], preferred_element_type=f32)
        c10 = jnp.einsum(
            "thc,co->tho", wl[:, 1:-1], w10l[0], preferred_element_type=f32
        ) + jnp.einsum("thc,co->tho", wl[:, 2:], w10l[1], preferred_element_type=f32)
        c11 = jnp.einsum(
            "thc,co->tho", wr[:, 1:-1], w11r[0], preferred_element_type=f32
        ) + jnp.einsum("thc,co->tho", wr[:, 2:], w11r[1], preferred_element_type=f32)
        cat4 = jnp.concatenate(
            [a.reshape(nb, bt, nh_in, bh_in, c_out) for a in (c00, c01, c10, c11)],
            axis=3,
        )
        clr = cat4.transpose(2, 0, 4, 1, 3).reshape(nh_in, nb, c_out, bt * lr_stride)
        if clr.shape[-1] < lr_lanes:
            clr = jnp.pad(clr, ((0, 0), (0, 0), (0, 0), (0, lr_lanes - clr.shape[-1])))
        out_pk, e_pk = pl.pallas_call(
            kern,
            out_shape=(
                jax.ShapeDtypeStruct((45, t_frames, c_out, 2560), bf16),
                jax.ShapeDtypeStruct((nh_in, nb, c_out, lr_lanes), bf16),
            ),
            grid=(nh_in,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 4
            + [
                pl.BlockSpec((2 * c_out, 6 * c_in), lambda _: (0, 0)),
                pl.BlockSpec((2 * c_out, 6 * c_in), lambda _: (0, 0)),
                pl.BlockSpec((c_out,), lambda _: (0,)),
                pl.BlockSpec((1, m_ext), lambda _: (0, 0)),
                pl.BlockSpec((1, m_ext), lambda _: (0, 0)),
            ],
            out_specs=(
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ),
            scratch_shapes=[
                pltpu.VMEM((2, bt, c_in, m_in), bf16),
                pltpu.VMEM((2, bt, c_in, strip), bf16),
                pltpu.VMEM((2, bt, c_in, strip), bf16),
                pltpu.VMEM((2, c_out, lr_lanes), f32),
                pltpu.VMEM((2, 3, bt, c_out, 2560), bf16),
                pltpu.VMEM((2, c_out, lr_lanes), bf16),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((6,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",),
                vmem_limit_bytes=vmem_limit_bytes,
            ),
        )(x_pk, ht, hb, clr, wt, wb, bias, ml_c, mr_c)
        ev = e_pk[:, :, :, : bt * lr_stride].reshape(nh_in, nb, c_out, bt, 4, bh_in)
        el = (
            jnp.stack([ev[:, :, :, :, 0, :], ev[:, :, :, :, 2, :]], axis=5)
            .transpose(1, 3, 0, 4, 5, 2)
            .reshape(t_frames, 360, c_out)
        )
        er = (
            jnp.stack([ev[:, :, :, :, 1, :], ev[:, :, :, :, 3, :]], axis=5)
            .transpose(1, 3, 0, 4, 5, 2)
            .reshape(t_frames, 360, c_out)
        )
        return out_pk, (el, er)

    return apply


def _make_whole_decode_shard_fn(t_lat: int, vmem_limit_bytes: int) -> Any:
    """Build pure-JAX per-rank body for 8-TC 2x4 Wan2.2 720p decode."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    bf16, f32 = jnp.bfloat16, jnp.float32
    t_rem = t_lat - 1
    t1 = t_rem * 2
    t2 = t_rem * 4
    t_out = 1 + t2
    bt96 = 8
    bt192 = 4
    bt384 = 4

    c192_384_op = _make_packed_conv3d_op(
        t1,
        90,
        80,
        192,
        8,
        bt=bt384,
        split_8_1=False,
        vmem_limit_bytes=vmem_limit_bytes,
        c_out=384,
        fuse_res=False,
        emit_edges=True,
    )
    c384_op = _make_packed_conv3d_op(
        t1,
        90,
        80,
        384,
        8,
        bt=bt384,
        split_8_1=False,
        vmem_limit_bytes=vmem_limit_bytes,
        fuse_res=False,
        emit_edges=True,
    )
    c384_res_e = _make_packed_conv3d_op(
        t1,
        90,
        80,
        384,
        8,
        bt=bt384,
        split_8_1=False,
        vmem_limit_bytes=vmem_limit_bytes,
        fuse_res=True,
        emit_edges=True,
    )
    c384_res_last = _make_packed_conv3d_op(
        t1,
        90,
        80,
        384,
        8,
        bt=bt384,
        split_8_1=False,
        vmem_limit_bytes=vmem_limit_bytes,
        fuse_res=True,
        emit_edges=False,
    )
    c192_op = _make_packed_conv3d_op(
        t2,
        180,
        160,
        192,
        12,
        bt=bt192,
        split_8_1=False,
        vmem_limit_bytes=vmem_limit_bytes,
        fuse_res=False,
        emit_edges=True,
    )
    c192_res_e = _make_packed_conv3d_op(
        t2,
        180,
        160,
        192,
        12,
        bt=bt192,
        split_8_1=False,
        vmem_limit_bytes=vmem_limit_bytes,
        fuse_res=True,
        emit_edges=True,
    )
    up2_op = _make_packed_up2x_op(t2, bt=bt192, vmem_limit_bytes=vmem_limit_bytes)
    c96_op = _make_packed_conv3d_op(
        t2,
        360,
        320,
        96,
        8,
        bt=bt96,
        split_8_1=True,
        vmem_limit_bytes=vmem_limit_bytes,
        fuse_res=False,
        emit_edges=True,
    )
    c96_res_e = _make_packed_conv3d_op(
        t2,
        360,
        320,
        96,
        8,
        bt=bt96,
        split_8_1=True,
        vmem_limit_bytes=vmem_limit_bytes,
        fuse_res=True,
        emit_edges=True,
    )
    cout_op = _make_packed_conv3d_op(
        t2,
        360,
        320,
        96,
        8,
        bt=bt96,
        split_8_1=True,
        vmem_limit_bytes=vmem_limit_bytes,
        c_out=3,
        fuse_res=False,
        emit_edges=False,
    )

    def _rms(x: Any, g_f32s: Any, *, apply_silu: bool = True) -> Any:
        xf = x.astype(f32)
        inv = lax.rsqrt(
            jnp.maximum(jnp.sum(xf * xf, axis=-1, keepdims=True), f32(1e-24))
        )
        y = xf * inv * g_f32s
        return (
            y.astype(bf16) if not apply_silu else (y * jax.nn.sigmoid(y)).astype(bf16)
        )

    def _halo_2d(x: Any, h_axis: int, w_axis: int) -> Any:
        th = lax.slice_in_dim(x, 0, 1, axis=h_axis)
        bh = lax.slice_in_dim(x, x.shape[h_axis] - 1, x.shape[h_axis], axis=h_axis)
        x = jnp.concatenate(
            [
                lax.ppermute(bh, "sp", _PERM_H_FWD),
                x,
                lax.ppermute(th, "sp", _PERM_H_BWD),
            ],
            axis=h_axis,
        )
        lw = lax.slice_in_dim(x, 0, 1, axis=w_axis)
        rw = lax.slice_in_dim(x, x.shape[w_axis] - 1, x.shape[w_axis], axis=w_axis)
        return jnp.concatenate(
            [
                lax.ppermute(rw, "sp", _PERM_W_FWD),
                x,
                lax.ppermute(lw, "sp", _PERM_W_BWD),
            ],
            axis=w_axis,
        )

    def _conv2d_f0(x_5d: Any, w_hwio: Any, bias: Any) -> Any:
        # Exact single-frame causal conv3d: dt=0,1 see zero pad -> only dt=2.
        xb = _halo_2d(x_5d[0], 1, 2)
        y = lax.conv_general_dilated(
            xb,
            w_hwio,
            (1, 1),
            "VALID",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
            preferred_element_type=f32,
        )
        return (y.astype(bf16) + bias)[None]

    def _conv3d_xla(x_5d: Any, w_dhwio: Any, bias: Any, cache: Any) -> Any:
        buf = jnp.pad(
            jnp.concatenate([cache, x_5d], axis=1),
            ((0, 0), (2 - cache.shape[1], 0), (0, 0), (0, 0), (0, 0)),
        )
        buf = _halo_2d(buf, 2, 3)
        y = lax.conv_general_dilated(
            buf,
            w_dhwio,
            (1, 1, 1),
            "VALID",
            dimension_numbers=("NDHWC", "DHWIO", "NDHWC"),
            preferred_element_type=f32,
        )
        return (y[0].astype(bf16) + bias)[None]

    def _up2x_xla(x_5d: Any, w_hwio: Any, bias: Any) -> Any:
        xu = _halo_2d(jnp.repeat(jnp.repeat(x_5d[0], 2, axis=1), 2, axis=2), 1, 2)
        y = lax.conv_general_dilated(
            xu,
            w_hwio,
            (1, 1),
            "VALID",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
            preferred_element_type=f32,
        )
        return (y.astype(bf16) + bias)[None]

    def _exact_tiled_sdpa(q: Any, k: Any, v: Any) -> Any:
        t_cur, s_len, ch = q.shape
        scale = f32(1.0 / math.sqrt(ch))
        bq_e, bkv_e = 1440, 2880
        qb_all = q.reshape(t_cur, s_len // bq_e, bq_e, ch)
        kb_all = k.reshape(t_cur, s_len // bkv_e, bkv_e, ch)
        vb_all = v.reshape(t_cur, s_len // bkv_e, bkv_e, ch)

        def _one_frame(args: tuple[Any, Any, Any]) -> Any:
            qf, kf, vf = args

            def _one_q(_: Any, qb: Any) -> tuple[None, Any]:
                def _kv(
                    carry: tuple[Any, Any, Any], kv: tuple[Any, Any]
                ) -> tuple[tuple[Any, Any, Any], None]:
                    o, m_cur, l_cur = carry
                    kb, vb = kv
                    sc = (
                        jnp.einsum("qc,kc->qk", qb, kb, preferred_element_type=f32)
                        * scale
                    )
                    m_new = jnp.maximum(m_cur, jnp.max(sc, axis=-1, keepdims=True))
                    al = jnp.exp(m_cur - m_new)
                    p = jnp.exp(sc - m_new)
                    o_new = o * al + jnp.einsum(
                        "qk,kc->qc", p.astype(bf16), vb, preferred_element_type=f32
                    )
                    l_new = l_cur * al + jnp.sum(p, axis=-1, keepdims=True)
                    return (o_new, m_new, l_new), None

                init = (
                    jnp.zeros((bq_e, ch), f32),
                    jnp.full((bq_e, 1), -jnp.inf, f32),
                    jnp.zeros((bq_e, 1), f32),
                )
                (o, _, l_fin), _ = lax.scan(_kv, init, (kf, vf))
                return None, (o / l_fin).astype(bf16)

            return lax.scan(_one_q, None, qf)[1].reshape(s_len, ch)

        return lax.map(_one_frame, (qb_all, kb_all, vb_all))

    def _mid_attn(x: Any, wd: dict[str, Any], rid: Any) -> Any:
        _, t_cur, hl, wl, ch = x.shape
        g8 = lax.all_gather(x[0], "sp", axis=0, tiled=False)
        xf = (
            g8.reshape(_MESH_H, _MESH_W, t_cur, hl, wl, ch)
            .transpose(2, 0, 3, 1, 4, 5)
            .reshape(t_cur, _MESH_H * hl, _MESH_W * wl, ch)
        )

        def _run(a: Any) -> Any:
            tt, hh, ww, cc = a.shape
            xn = _rms(a, wd["ma.g"], apply_silu=False)
            qkv = (
                jnp.einsum(
                    "thwc,co->thwo", xn, wd["ma.wqkv"], preferred_element_type=f32
                ).astype(bf16)
                + wd["ma.bqkv"]
            )
            q, k, v = jnp.split(qkv.reshape(tt, hh * ww, 3 * cc), 3, axis=-1)
            ao = _exact_tiled_sdpa(q, k, v).reshape(tt, hh, ww, cc)
            return (
                jnp.einsum(
                    "thwc,co->thwo", ao, wd["ma.wproj"], preferred_element_type=f32
                ).astype(bf16)
                + wd["ma.bproj"]
            )

        if t_cur > 1:
            pt = (-t_cur) % _WORLD_SIZE
            xp = jnp.pad(xf, ((0, pt), (0, 0), (0, 0), (0, 0))) if pt else xf
            tp = xp.shape[0] // _WORLD_SIZE
            yl = _run(lax.dynamic_slice_in_dim(xp, rid * tp, tp, axis=0))
            of = lax.all_gather(yl, "sp", axis=0, tiled=True)[:t_cur]
        else:
            of = _run(xf)
        rh, rw = rid // _MESH_W, rid % _MESH_W
        ol = lax.dynamic_slice_in_dim(
            lax.dynamic_slice_in_dim(of, rw * wl, wl, axis=2), rh * hl, hl, axis=1
        )
        return x + ol[None]

    def _shard_body(z_sh_loc: Any, rank_sh: Any, *weight_args: Any) -> Any:
        rid = rank_sh[0]
        wd = _unpack_weight_groups(weight_args)
        # Unpack lightweight f0/border views from packed w_nk (no duplicate HBM).
        sl_u1 = {}
        for ri in range(3):
            ci1 = 192 if ri == 0 else 384
            sl_u1[(ri, 1)] = unpack_nk_slices_jax(wd[f"u1.r{ri}.nk1"], ci1, 384)
            sl_u1[(ri, 2)] = unpack_nk_slices_jax(wd[f"u1.r{ri}.nk2"], 384, 384)
        sl_u2 = {}
        for ri in range(3):
            sl_u2[(ri, 1)] = unpack_nk_slices_jax(wd[f"u2.r{ri}.nk1"], 192, 192)
            sl_u2[(ri, 2)] = unpack_nk_slices_jax(wd[f"u2.r{ri}.nk2"], 192, 192)
        sl_u3 = {}
        for ri in range(3):
            sl_u3[(ri, 1)] = unpack_nk_slices_jax(wd[f"u3.r{ri}.nk1"], 96, 96)
            sl_u3[(ri, 2)] = unpack_nk_slices_jax(wd[f"u3.r{ri}.nk2"], 96, 96)

        z_loc = (
            jnp.einsum(
                "bthwc,co->bthwo", z_sh_loc[0], wd["pq.w"], preferred_element_type=f32
            ).astype(bf16)
            + wd["pq.b"]
        )

        # --- Pass 1: f0 (1 latent frame, exact 2D dt=2 convolutions) ---
        f0_c: dict[str, Any] = {}
        x0 = z_loc[:, 0:1]
        f0_c["cin"] = x0
        x0 = _conv2d_f0(x0, wd["cin.w"][2], wd["cin.b"])
        for ri in (0, 1):
            h = x0
            xn = _rms(x0, wd[f"m{ri}.g1"])
            f0_c[f"m{ri}.1"] = xn
            x0 = _conv2d_f0(xn, wd[f"m{ri}.w1"][2], wd[f"m{ri}.b1"])
            xn = _rms(x0, wd[f"m{ri}.g2"])
            f0_c[f"m{ri}.2"] = xn
            x0 = _conv2d_f0(xn, wd[f"m{ri}.w2"][2], wd[f"m{ri}.b2"]) + h
            if ri == 0:
                x0 = _mid_attn(x0, wd, rid)

        # up_blocks.0 (f0)
        for ri in range(3):
            h = x0
            xn = _rms(x0, wd[f"u0.r{ri}.g1"])
            f0_c[f"u0.{ri}.1"] = xn
            x0 = _conv2d_f0(xn, wd[f"u0.r{ri}.w1"][2], wd[f"u0.r{ri}.b1"])
            xn = _rms(x0, wd[f"u0.r{ri}.g2"])
            f0_c[f"u0.{ri}.2"] = xn
            x0 = _conv2d_f0(xn, wd[f"u0.r{ri}.w2"][2], wd[f"u0.r{ri}.b2"]) + h
        x0 = _up2x_xla(x0, wd["u0.rw"], wd["u0.rb"])

        # up_blocks.1 (f0, store pre-norm caches for Pallas fused RMS+SiLU)
        for ri in range(3):
            h = (
                jnp.einsum(
                    "bthwc,co->bthwo", x0, wd["u1.r0.scw"], preferred_element_type=f32
                ).astype(bf16)
                + wd["u1.r0.scb"]
                if ri == 0
                else x0
            )
            f0_c[f"u1.{ri}.1"] = x0
            x0 = _conv2d_f0(
                _rms(x0, wd[f"u1.r{ri}.g1"]), sl_u1[(ri, 1)][0], wd[f"u1.r{ri}.b1"]
            )
            f0_c[f"u1.{ri}.2"] = x0
            x0 = (
                _conv2d_f0(
                    _rms(x0, wd[f"u1.r{ri}.g2"]), sl_u1[(ri, 2)][0], wd[f"u1.r{ri}.b2"]
                )
                + h
            )
        x0 = _up2x_xla(x0, wd["u1.rw"], wd["u1.rb"])

        # up_blocks.2 (f0)
        for ri in range(3):
            h = x0
            f0_c[f"u2.{ri}.1"] = x0
            x0 = _conv2d_f0(
                _rms(x0, wd[f"u2.r{ri}.g1"]), sl_u2[(ri, 1)][0], wd[f"u2.r{ri}.b1"]
            )
            f0_c[f"u2.{ri}.2"] = x0
            x0 = (
                _conv2d_f0(
                    _rms(x0, wd[f"u2.r{ri}.g2"]), sl_u2[(ri, 2)][0], wd[f"u2.r{ri}.b2"]
                )
                + h
            )
        x0 = _up2x_xla(x0, wd["u2.rw"], wd["u2.rb"])

        # up_blocks.3 (f0)
        for ri in range(3):
            h = x0
            f0_c[f"u3.{ri}.1"] = x0
            x0 = _conv2d_f0(
                _rms(x0, wd[f"u3.r{ri}.g1"]), sl_u3[(ri, 1)][0], wd[f"u3.r{ri}.b1"]
            )
            f0_c[f"u3.{ri}.2"] = x0
            x0 = (
                _conv2d_f0(
                    _rms(x0, wd[f"u3.r{ri}.g2"]), sl_u3[(ri, 2)][0], wd[f"u3.r{ri}.b2"]
                )
                + h
            )

        # conv_out (f0): single-frame exact 2D conv (dt=2 only).
        f0_c["co"] = x0
        xn0 = _halo_2d(_rms(x0, wd["no.g"])[0], 1, 2)[0]  # (362, 322, 96)
        y0_acc = _border_conv2d_exact_jax(xn0, wd["co.w"][2])  # (360, 320, 3) F32
        u0 = jnp.clip((y0_acc.astype(bf16) + wd["co.b"])[None], bf16(-1.0), bf16(1.0))

        # --- Pass 2: f1..f_{t_lat-1} (t2 output frames) ---
        x = _conv3d_xla(z_loc[:, 1:t_lat], wd["cin.w"], wd["cin.b"], f0_c["cin"])
        for ri in (0, 1):
            h = x
            x = _conv3d_xla(
                _rms(x, wd[f"m{ri}.g1"]),
                wd[f"m{ri}.w1"],
                wd[f"m{ri}.b1"],
                f0_c[f"m{ri}.1"],
            )
            x = (
                _conv3d_xla(
                    _rms(x, wd[f"m{ri}.g2"]),
                    wd[f"m{ri}.w2"],
                    wd[f"m{ri}.b2"],
                    f0_c[f"m{ri}.2"],
                )
                + h
            )
            if ri == 0:
                x = _mid_attn(x, wd, rid)

        # up_blocks.0 (small: 20x45x40)
        for ri in range(3):
            h = x
            x = _conv3d_xla(
                _rms(x, wd[f"u0.r{ri}.g1"]),
                wd[f"u0.r{ri}.w1"],
                wd[f"u0.r{ri}.b1"],
                f0_c[f"u0.{ri}.1"],
            )
            x = (
                _conv3d_xla(
                    _rms(x, wd[f"u0.r{ri}.g2"]),
                    wd[f"u0.r{ri}.w2"],
                    wd[f"u0.r{ri}.b2"],
                    f0_c[f"u0.{ri}.2"],
                )
                + h
            )
        x = fast_time_conv_jax(x, wd["u0.tw"], wd["u0.tb"])
        x = _up2x_xla(x, wd["u0.rw"], wd["u0.rb"])

        # up_blocks.1 (ALL 6 conv3ds packed Pallas RHS-M!)
        x1_raw = x[0]  # (t1, 90, 80, 192)
        h0_raw = (
            jnp.einsum(
                "thwc,co->thwo", x1_raw, wd["u1.r0.scw"], preferred_element_type=f32
            ).astype(bf16)
            + wd["u1.r0.scb"]
        )

        def _pack_u1(a: Any, ch: int) -> Any:
            return (
                jnp.pad(a, ((0, 0), (0, 6), (0, 0), (0, 0)))
                .reshape(t1, 12, 8, 80, ch)
                .transpose(1, 0, 4, 2, 3)
                .reshape(12, t1, ch, 640)
            )

        e1_in = (x1_raw[:, :, 0, :], x1_raw[:, :, 79, :])
        x1_a, e1_a = c192_384_op(
            _pack_u1(x1_raw, 192),
            e1_in,
            f0_c["u1.0.1"],
            wd["u1.r0.nk1"],
            sl_u1[(0, 1)][1],
            sl_u1[(0, 1)][2],
            wd["u1.r0.b1"],
            wd["u1.r0.g1"],
        )
        x_pk1, e1 = c384_res_e(
            x1_a,
            e1_a,
            f0_c["u1.0.2"],
            wd["u1.r0.nk2"],
            sl_u1[(0, 2)][1],
            sl_u1[(0, 2)][2],
            wd["u1.r0.b2"],
            wd["u1.r0.g2"],
            res_pk=_pack_u1(h0_raw, 384),
        )
        for ri in (1, 2):
            hp = x_pk1
            xa, ea = c384_op(
                x_pk1,
                e1,
                f0_c[f"u1.{ri}.1"],
                wd[f"u1.r{ri}.nk1"],
                sl_u1[(ri, 1)][1],
                sl_u1[(ri, 1)][2],
                wd[f"u1.r{ri}.b1"],
                wd[f"u1.r{ri}.g1"],
            )
            if ri == 1:
                x_pk1, e1 = c384_res_e(
                    xa,
                    ea,
                    f0_c[f"u1.{ri}.2"],
                    wd[f"u1.r{ri}.nk2"],
                    sl_u1[(ri, 2)][1],
                    sl_u1[(ri, 2)][2],
                    wd[f"u1.r{ri}.b2"],
                    wd[f"u1.r{ri}.g2"],
                    res_pk=hp,
                )
            else:
                x_pk1 = c384_res_last(
                    xa,
                    ea,
                    f0_c[f"u1.{ri}.2"],
                    wd[f"u1.r{ri}.nk2"],
                    sl_u1[(ri, 2)][1],
                    sl_u1[(ri, 2)][2],
                    wd[f"u1.r{ri}.b2"],
                    wd[f"u1.r{ri}.g2"],
                    res_pk=hp,
                )
        x = (
            x_pk1.reshape(12, t1, 384, 8, 80)
            .transpose(1, 0, 3, 4, 2)
            .reshape(t1, 96, 80, 384)[:, :90, :, :][None]
        )
        x = fast_time_conv_jax(x, wd["u1.tw"], wd["u1.tb"])
        x = _up2x_xla(x, wd["u1.rw"], wd["u1.rb"])

        # up_blocks.2 (ALL 6 conv3ds packed Pallas RHS-M!)
        x2_0 = x[0]
        e2 = (x2_0[:, :, 0, :], x2_0[:, :, 159, :])
        x_pk2 = (
            x2_0.reshape(t2, 15, 12, 160, 192)
            .transpose(1, 0, 4, 2, 3)
            .reshape(15, t2, 192, 1920)
        )
        for ri in range(3):
            hp = x_pk2
            x1, e1_cur = c192_op(
                x_pk2,
                e2,
                f0_c[f"u2.{ri}.1"],
                wd[f"u2.r{ri}.nk1"],
                sl_u2[(ri, 1)][1],
                sl_u2[(ri, 1)][2],
                wd[f"u2.r{ri}.b1"],
                wd[f"u2.r{ri}.g1"],
            )
            x_pk2, e2 = c192_res_e(
                x1,
                e1_cur,
                f0_c[f"u2.{ri}.2"],
                wd[f"u2.r{ri}.nk2"],
                sl_u2[(ri, 2)][1],
                sl_u2[(ri, 2)][2],
                wd[f"u2.r{ri}.b2"],
                wd[f"u2.r{ri}.g2"],
                res_pk=hp,
            )

        # up_blocks.2 upsampler -> direct packed BF16 (45, t2, 96, 2560) + edges
        x_pk3, e3 = up2_op(
            x_pk2,
            e2,
            wd["u2.wt"],
            wd["u2.wb"],
            wd["u2.w00l"],
            wd["u2.w01r"],
            wd["u2.w10l"],
            wd["u2.w11r"],
            wd["u2.rb"],
        )

        # up_blocks.3 (ALL 6 conv3ds packed Pallas RHS-M, 8+1 K=768!)
        for ri in range(3):
            hp = x_pk3
            x1, e1_cur = c96_op(
                x_pk3,
                e3,
                f0_c[f"u3.{ri}.1"],
                wd[f"u3.r{ri}.nk1"],
                sl_u3[(ri, 1)][1],
                sl_u3[(ri, 1)][2],
                wd[f"u3.r{ri}.b1"],
                wd[f"u3.r{ri}.g1"],
            )
            x_pk3, e3 = c96_res_e(
                x1,
                e1_cur,
                f0_c[f"u3.{ri}.2"],
                wd[f"u3.r{ri}.nk2"],
                sl_u3[(ri, 2)][1],
                sl_u3[(ri, 2)][2],
                wd[f"u3.r{ri}.b2"],
                wd[f"u3.r{ri}.g2"],
                res_pk=hp,
            )

        # conv_out (fused norm_out + SiLU + conv_out -> clamped BF16)
        w_co = wd["co.w"]
        o_pk = cout_op(
            x_pk3,
            e3,
            f0_c["co"],
            wd["co.nk24"],
            w_co[:, :, 0, :, :],
            w_co[:, :, 2, :, :],
            wd["co.b"],
            wd["no.g"],
        )
        u1 = jnp.clip(
            o_pk[:, :, :3, :]
            .reshape(45, t2, 3, 8, 320)
            .transpose(1, 0, 3, 4, 2)
            .reshape(t2, 360, 320, 3),
            bf16(-1.0),
            bf16(1.0),
        )
        uloc = jnp.concatenate([u0, u1], axis=0)  # (t_out, 360, 320, 3)
        g8 = lax.all_gather(uloc, "sp", axis=0, tiled=False)  # (8, t_out, 360, 320, 3)
        ug = (
            g8.reshape(_MESH_H, _MESH_W, t_out, 360, 320, 3)
            .transpose(5, 2, 0, 3, 1, 4)
            .reshape(1, 3, t_out, 720, 1280)
        )
        return ug

    return _shard_body


@functools.cache
def _build_whole_vae_jax_op(t_lat: int, vmem_limit_bytes: int) -> Any:
    """Register and cache the 8-rank ``pallas.jax_op`` for whole-VAE decode."""
    import jax
    from jax.sharding import PartitionSpec
    from torch.tpu import pallas

    mesh = pallas.get_pallas_mesh(axis_names=("sp",), mesh_shape=(_WORLD_SIZE,))
    spec_z = PartitionSpec("sp", None, None, None, None, None)
    spec_rank = PartitionSpec("sp")
    spec_rep = PartitionSpec()
    spec_out = PartitionSpec("sp", None, None, None, None)
    n_weights = len(_WEIGHT_GROUPS)
    in_specs = (spec_z, spec_rank) + (spec_rep,) * n_weights
    body = _make_whole_decode_shard_fn(t_lat, vmem_limit_bytes)

    def _fn(z_loc: jax.Array, rank_sh: jax.Array, *weights: jax.Array) -> jax.Array:
        return jax.shard_map(
            body,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=spec_out,
            check_vma=False,
        )(z_loc, rank_sh, *weights)

    params = [
        inspect.Parameter(
            "z_loc", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=jax.Array
        ),
        inspect.Parameter(
            "rank_sh", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=jax.Array
        ),
    ] + [
        inspect.Parameter(
            f"w{i}", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=jax.Array
        )
        for i in range(n_weights)
    ]
    _fn.__signature__ = inspect.Signature(params, return_annotation=jax.Array)  # type: ignore[attr-defined]

    op = pallas.jax_op(
        f"pallas::wan_vae_whole_pallas_t{t_lat}_v{vmem_limit_bytes // 1024}",
        _fn,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=(spec_out,),
    )

    t_out = 1 + (t_lat - 1) * 4

    def _fake(
        z_loc: torch.Tensor, rank_sh: torch.Tensor, *weights: torch.Tensor
    ) -> torch.Tensor:
        del rank_sh, weights
        return z_loc.new_empty((1, 3, t_out, 720, 1280))

    fake_params = [
        inspect.Parameter(
            "z_loc", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=torch.Tensor
        ),
        inspect.Parameter(
            "rank_sh",
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            annotation=torch.Tensor,
        ),
    ] + [
        inspect.Parameter(
            f"w{i}", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=torch.Tensor
        )
        for i in range(n_weights)
    ]
    _fake.__signature__ = inspect.Signature(fake_params, return_annotation=torch.Tensor)  # type: ignore[attr-defined]
    op.register_fake(_fake)
    return op


def _can_use_whole_vae_fast_path(
    vae: Any,
    z: torch.Tensor,
    group: Any,
    on_chunk: Any,
) -> tuple[bool, int]:
    """Return ``(eligible, rank)`` with strict exactness guards."""
    if on_chunk is not None:
        return False, -1
    if z.device.type != "tpu" or z.dtype != torch.bfloat16 or z.ndim != 5:
        return False, -1
    bsz, ch, t_lat, h_lat, w_lat = z.shape
    if bsz != 1 or ch != 16 or h_lat != 90 or w_lat != 160:
        return False, -1
    t_rem = t_lat - 1
    # Require >= 2 blocks/kernel for exact double-buffered drain.
    if t_rem < 4 or (t_rem * 2) % 4 != 0 or (t_rem * 4) % 8 != 0:
        return False, -1
    cfg = getattr(vae, "config", None)
    if getattr(cfg, "patch_size", None) is not None:
        return False, -1
    if not dist.is_initialized() or dist.get_world_size() != _WORLD_SIZE:
        return False, -1
    try:
        ranks = dist.get_process_group_ranks(group)
    except Exception:
        if group is not dist.group.WORLD:
            return False, -1
        ranks = list(range(_WORLD_SIZE))
    if ranks != list(range(_WORLD_SIZE)):
        return False, -1
    try:
        from vllm_omni.diffusion.models.lingbot_world.pixel_output import (
            current_pixel_output_policy,
        )

        if current_pixel_output_policy() is not None:
            return False, -1
    except ImportError:
        return True, dist.get_rank(group)
    return True, dist.get_rank(group)


def _get_tpu_compiler_helpers() -> tuple[Any, Any]:
    tpu_mod = getattr(torch, "tpu", None)
    compiler_mod = getattr(tpu_mod, "compiler", None)
    custom_opts = getattr(compiler_mod, "custom_compiler_options", None)
    try:
        from vllm_torchtpu.utils import synchronize_tensors

        return custom_opts, synchronize_tensors
    except Exception:
        return custom_opts, None


def _log_fallback_once(vae: Any, reason: str) -> None:
    if not getattr(vae, _FALLBACK_LOGGED_ATTR, False):
        setattr(vae, _FALLBACK_LOGGED_ATTR, True)
        logger.warning(
            "Wan VAE whole-Pallas fast path falling back to default: %s", reason
        )


def _try_whole_vae_decode(
    vae: Any,
    z: torch.Tensor,
    *,
    group: dist.ProcessGroup,
    return_dict: bool,
    on_chunk: Any,
    vmem_limit_bytes: int,
    compiler_opts: dict[str, str],
) -> tuple[bool, Any]:
    """Run whole-VAE Pallas decode if ``vae`` and ``z`` are eligible."""
    eligible, rank = _can_use_whole_vae_fast_path(vae, z, group, on_chunk)
    if not eligible:
        return False, None

    weights = _get_or_pack_weights(vae)
    if weights is None:
        _log_fallback_once(
            vae, "decoder weight topology did not match canonical Wan2.2"
        )
        return False, None

    if hasattr(vae, "clear_cache"):
        vae.clear_cache()

    rh, rw = rank // _MESH_W, rank % _MESH_W
    hl, wl = z.shape[3] // _MESH_H, z.shape[4] // _MESH_W
    z_loc = (
        z[:, :, :, rh * hl : (rh + 1) * hl, rw * wl : (rw + 1) * wl]
        .permute(0, 2, 3, 4, 1)
        .contiguous()
        .unsqueeze(0)
    )
    op = _build_whole_vae_jax_op(int(z.shape[2]), vmem_limit_bytes)
    rank_cache: dict[tuple[int, str], torch.Tensor] = getattr(
        vae, "_tpu_wan_vae_jax_whole_rank_cache", None
    )
    if rank_cache is None:
        rank_cache = {}
        vae._tpu_wan_vae_jax_whole_rank_cache = rank_cache
    rank_key = (rank, str(z.device))
    rank_sh = rank_cache.get(rank_key)
    custom_opts, sync_fn = _get_tpu_compiler_helpers()
    if rank_sh is None:
        rank_sh = torch.tensor([rank], dtype=torch.int32, device=z.device)
        if sync_fn is not None:
            sync_fn([rank_sh], wait=False)
        rank_cache[rank_key] = rank_sh

    if custom_opts is not None and z.device.type == "tpu":
        if sync_fn is not None:
            sync_fn([z_loc], wait=False)
        with custom_opts(compiler_opts):
            out_full = op(z_loc, rank_sh, *weights)
            if sync_fn is not None:
                sync_fn([out_full], wait=False)
    else:
        out_full = op(z_loc, rank_sh, *weights)

    if rank == 0:
        out = out_full
    else:
        del out_full
        out = z.new_zeros(0)

    if not return_dict:
        return True, (out,)
    from diffusers.models.autoencoders.vae import DecoderOutput

    return True, DecoderOutput(sample=out)


def apply() -> bool:
    """Install opt-in whole-VAE Pallas hooks when enabled by env.

    Hooks both ``DistributedAutoencoderKLWan.tiled_decode`` (taking precedence
    over ``vae_parallel_mode="tile"`` / ``"spatial_shard_*"``) and
    ``wan_spatial_shard.spatial_shard_decode``.

    Returns:
        True if at least one hook was installed, False if disabled or already
        applied.
    """
    if not env_bool(ENV, False)():
        return False

    opt_level = _read_opt_level()
    vmem_kib = _read_vmem_kib()
    vmem_limit_bytes = min(56 * 1024 * 1024, (vmem_kib - 2048) * 1024)

    from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard
    from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import (
        DistributedAutoencoderKLWan,
    )

    compiler_opts = {
        "xla_tpu_scoped_vmem_limit_kib": str(vmem_kib),
        "xla_optimization_level": opt_level,
    }
    changed = False

    orig_tiled_decode = DistributedAutoencoderKLWan.tiled_decode
    if not getattr(orig_tiled_decode, _PATCHED_ATTR, False):

        def _whole_tiled_decode(
            self: Any, z: torch.Tensor, return_dict: bool = True
        ) -> Any:
            exec_obj = getattr(self, "distributed_executor", None)
            if (
                self.is_distributed_enabled()
                and exec_obj is not None
                and int(getattr(exec_obj, "parallel_size", 1)) >= _WORLD_SIZE
            ):
                handled, result = _try_whole_vae_decode(
                    self,
                    z,
                    group=exec_obj.group,
                    return_dict=return_dict,
                    on_chunk=None,
                    vmem_limit_bytes=vmem_limit_bytes,
                    compiler_opts=compiler_opts,
                )
                if handled:
                    return result
            return orig_tiled_decode(self, z, return_dict=return_dict)

        setattr(_whole_tiled_decode, _PATCHED_ATTR, True)
        setattr(
            DistributedAutoencoderKLWan,
            _ORIG_TILED_DECODE_ATTR,
            orig_tiled_decode,
        )
        DistributedAutoencoderKLWan.tiled_decode = _whole_tiled_decode
        changed = True

    orig_spatial_decode = wan_spatial_shard.spatial_shard_decode
    if not getattr(orig_spatial_decode, _PATCHED_ATTR, False):

        def _whole_spatial_shard_decode(
            vae: Any,
            z: torch.Tensor,
            *,
            group: dist.ProcessGroup,
            return_dict: bool = True,
            split_dim: str = "height",
            on_chunk: Any = None,
        ) -> Any:
            handled, result = _try_whole_vae_decode(
                vae,
                z,
                group=group,
                return_dict=return_dict,
                on_chunk=on_chunk,
                vmem_limit_bytes=vmem_limit_bytes,
                compiler_opts=compiler_opts,
            )
            if handled:
                return result
            return orig_spatial_decode(
                vae,
                z,
                group=group,
                return_dict=return_dict,
                split_dim=split_dim,
                on_chunk=on_chunk,
            )

        setattr(_whole_spatial_shard_decode, _PATCHED_ATTR, True)
        setattr(wan_spatial_shard, _ORIG_SPATIAL_DECODE_ATTR, orig_spatial_decode)
        wan_spatial_shard.spatial_shard_decode = _whole_spatial_shard_decode
        changed = True

    if changed:
        logger.info(
            "Applied TPU patch: whole-VAE Pallas megakernel "
            "(%s=1, opt=%s, vmem=%d KiB).",
            ENV,
            opt_level,
            vmem_kib,
        )
    return changed
