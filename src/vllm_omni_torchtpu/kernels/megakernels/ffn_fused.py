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
"""Fused Wan FFN megakernel (MK-FFN) for TPU.

One Pallas kernel computes the whole feed-forward sub-block of a
``WanTransformerBlock``::

    xn = AdaLN3(LayerNorm3(x))  # bf16, same rounding as native
    h = gelu_tanh(xn @ W_up + b_up)  # f32 accumulate, f32 GELU
    out = x + gate * (h @ W_dn + b_dn)  # f32 accumulate, f32 epilogue

The ``(S, ffn_dim)`` activation (524 MiB at S=18944, ffn_dim=13824) never
exists in HBM: for each ``(bm, D)`` row tile the kernel streams
``(D, bf)`` / ``(bf, D)`` weight chunks through VMEM, keeps the ``(bm, bf)``
GELU tile in VMEM, and accumulates the down-projection in an f32 ``(bm, D)``
VMEM buffer. Weights are re-read once per row tile, so ``bm`` must stay large
(>= 512) for the weight DMA to hide behind the MXU.

Math is exact: bf16 MXU operands (the model's dtype), f32 accumulation, f32
bias add, f32 tanh-GELU, f32 gate/residual. There are fewer bf16 roundings than
in the unfused graph (no bf16 round after either matmul or the GELU input).
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.layout import Layout, with_layout_constraint
from jax.experimental.pallas import tpu as pltpu

NUM_SUBLANES = 8
NUM_LANES = 128
F32 = jnp.float32
BF16 = jnp.bfloat16

_NN = (((1,), (0,)), ((), ()))  # a[m, k] @ b[k, n]
_NT = (((1,), (1,)), ((), ()))  # a[m, k] @ b[n, k].T

_GELU_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_GELU_SQRT_2_OVER_PI_X_C = _GELU_SQRT_2_OVER_PI * 0.044715


@dataclasses.dataclass(frozen=True)
class FfnTiling:
    """Static tiling of the fused FFN kernel.

    bm: rows per tile (weights are re-read once per tile). Must divide S.
    bf: ffn_dim columns per streamed weight chunk. Must divide ffn_dim.
    nc: output columns per down-projection dot (bounds the f32 dot temp).
    sub_rows / chunk_c: VREG-sized sub-tile of the norm and epilogue loops.
    row_buffers: pipeline buffers for the x / out row tiles (1 = no prefetch).
      0 keeps x / out in HBM and has no row buffers at all: the x tile is
      DMAed into the xn buffer, normalized in place, re-read for the epilogue
      and written out from the same buffer. That frees 2 * bm * D * 2 bytes of
      VMEM, which is what lets bm grow past 592 at D=5120.
    """

    bm: int = 512
    bf: int = 512
    nc: int = 1280
    sub_rows: int = 0  # 0: largest of 64/32/16/8 that divides bm
    chunk_c: int = 256
    row_buffers: int = 1
    vmem_limit_bytes: int = 59 * 1024 * 1024
    lp_scheduler: bool = True
    shape_invariant_numerics: bool = True
    tanh_impl: str = "tanh"  # "tanh" (lax.tanh) or "exp" (1 - 2 / (exp(2u) + 1))
    # Two-phase kernel (see _ffn_kernel_2p): no f32 accumulator; the down
    # projection streams (ffn_dim, bn) weight chunks over output columns.
    two_phase: bool = False
    bn: int = 256
    # Two-phase only: instead of one whole-tile dot per chunk, build each
    # (256, 256) f32 output tile from K-chunked dots and finish it (GELU or
    # epilogue) before the next, so the accumulator stays register-sized.
    # This is the dot structure Track D measured at 1,028 TF/s on v7x.
    sub_tile: bool = False
    bk_up: int = 1280
    bk_dn: int = 1536
    # Timing diagnostics for the single-phase kernel. Both give WRONG results
    # and exist only to attribute time; never set them outside a microbench.
    #   debug_fixed_weight_chunk: every grid step reads weight chunk 0, so the
    #     pipeline skips the weight DMA (same MXU work, no weight streaming).
    #   debug_no_gelu: the GELU is replaced by the identity.
    debug_fixed_weight_chunk: bool = False
    debug_no_gelu: bool = False


DEFAULT_TILING = FfnTiling()


def gelu_tanh_f32(y: jax.Array, tanh_impl: str = "tanh") -> jax.Array:
    """Exact f32 tanh-GELU, same formula as ``F.gelu(approximate="tanh")``."""
    u = y * (F32(_GELU_SQRT_2_OVER_PI) + F32(_GELU_SQRT_2_OVER_PI_X_C) * (y * y))
    if tanh_impl == "exp":
        t = F32(1.0) - F32(2.0) / (jnp.exp(F32(2.0) * u) + F32(1.0))
    else:
        t = lax.tanh(u)
    return F32(0.5) * y * (F32(1.0) + t)


def _ffn_kernel(
    x_ref: Any,
    p1_ref: Any,
    p2_ref: Any,
    gate_ref: Any,
    wup_ref: Any,
    bup_ref: Any,
    wdn_ref: Any,
    bdn_ref: Any,
    out_ref: Any,
    xn_ref: Any,
    acc_ref: Any,
    *sems: Any,
    t: FfnTiling,
    dim: int,
    n_m: int,
    n_f: int,
    eps: float,
    weights_kn: bool,
) -> None:
    f = pl.program_id(2)
    manual_rows = t.row_buffers == 0
    if manual_rows:
        # x_ref / out_ref are whole (B * S, D) arrays in HBM.
        row0 = pl.multiple_of((pl.program_id(0) * n_m + pl.program_id(1)) * t.bm, t.bm)
        x_rows = x_ref.at[pl.ds(row0, t.bm), :]
        out_rows = out_ref.at[pl.ds(row0, t.bm), :]
        sem = sems[0].at[0]

        def _copy_sync(src: Any, dst: Any) -> None:
            cp = pltpu.make_async_copy(src, dst, sem)
            cp.start()
            cp.wait()

        # The x tile lives in the xn buffer: read in place.
        x_tile, out_tile = xn_ref, xn_ref
    else:
        x_tile, out_tile = x_ref.at[0], out_ref.at[0]
    inv_dim = F32(1.0 / dim)
    n_r = t.bm // t.sub_rows
    c_slices = [
        slice(i * t.chunk_c, (i + 1) * t.chunk_c) for i in range(dim // t.chunk_c)
    ]

    def _rows(body: Any) -> None:
        if n_r == 1:
            body(0)
            return
        lax.fori_loop(0, n_r, lambda ri, _: body(ri), None)

    def _norm_rows(ri: Any) -> None:
        # Same single-pass LayerNorm + AdaLN as kernels/wan_norm_adaln.py,
        # including its bf16 rounding steps, so xn is the native norm3 output.
        r_sl = pl.ds(ri * t.sub_rows, t.sub_rows)
        x0 = x_tile[r_sl, c_slices[0]].astype(F32)
        sum_x = x0
        sum_x2 = x0 * x0
        for sl in c_slices[1:]:
            xc = x_tile[r_sl, sl].astype(F32)
            sum_x = sum_x + xc
            sum_x2 = sum_x2 + xc * xc
        mean = jnp.sum(sum_x, axis=-1, keepdims=True) * inv_dim
        mean_x2 = jnp.sum(sum_x2, axis=-1, keepdims=True) * inv_dim
        var = jnp.maximum(mean_x2 - mean * mean, F32(0.0))
        inv_std = lax.rsqrt(var + F32(eps))
        for sl in c_slices:
            # In-place safe with manual rows: this sub-row's stats are done.
            y = (x_tile[r_sl, sl].astype(F32) - mean) * inv_std
            y16 = y.astype(BF16)
            xn_ref[r_sl, sl] = y16 * p1_ref[0, 0:1, sl] + p2_ref[0, 0:1, sl]
            # The down-projection accumulator starts at its bias.
            acc_ref[r_sl, sl] = jnp.broadcast_to(
                bdn_ref[0:1, sl].astype(F32), (t.sub_rows, t.chunk_c)
            )

    @pl.when(f == 0)
    def _prologue() -> None:
        if manual_rows:
            _copy_sync(x_rows, xn_ref)
        _rows(_norm_rows)

    # Up-projection of this ffn_dim chunk; the GELU tile stays in VMEM.
    h = lax.dot_general(
        xn_ref[...],
        wup_ref[...],
        _NN if weights_kn else _NT,
        preferred_element_type=F32,
    )
    h = h + bup_ref[0:1, :].astype(F32)
    g = (h if t.debug_no_gelu else gelu_tanh_f32(h, t.tanh_impl)).astype(BF16)

    # Down-projection, accumulated in f32 across ffn_dim chunks.
    for n in range(dim // t.nc):
        sl = slice(n * t.nc, (n + 1) * t.nc)
        w = wdn_ref[:, sl] if weights_kn else wdn_ref[sl, :]
        acc_ref[:, sl] += lax.dot_general(
            g, w, _NN if weights_kn else _NT, preferred_element_type=F32
        )

    def _epilogue_rows(ri: Any) -> None:
        r_sl = pl.ds(ri * t.sub_rows, t.sub_rows)
        for sl in c_slices:
            x = x_tile[r_sl, sl].astype(F32)
            gate = gate_ref[0, 0:1, sl].astype(F32)
            out_tile[r_sl, sl] = (x + acc_ref[r_sl, sl] * gate).astype(out_ref.dtype)

    @pl.when(f == n_f - 1)
    def _epilogue() -> None:
        if manual_rows:
            _copy_sync(x_rows, xn_ref)  # xn is dead; reuse its buffer for x
        _rows(_epilogue_rows)
        if manual_rows:
            _copy_sync(xn_ref, out_rows)


def _ffn_kernel_2p(
    x_hbm: Any,
    p1_ref: Any,
    p2_ref: Any,
    gate_hbm: Any,
    wup_hbm: Any,
    bup_hbm: Any,
    wdn_hbm: Any,
    bdn_hbm: Any,
    out_hbm: Any,
    xn_ref: Any,
    g_ref: Any,
    sem: Any,
    *,
    t: FfnTiling,
    dim: int,
    ffn_dim: int,
    n_m: int,
    gate_per_batch: bool,
    eps: float,
) -> None:
    """Two-phase fused FFN over one ``(bm, D)`` row tile.

    Phase 1 streams ``(D, bf)`` up-projection chunks and stores the whole
    ``(bm, ffn_dim)`` bf16 GELU tile in VMEM. Phase 2 streams
    ``(ffn_dim, bn)`` down-projection chunks over *output* columns, so every
    down dot contracts the full ffn_dim at once and its f32 result goes
    straight through the gate/residual epilogue to the output. There is no
    f32 ``(bm, D)`` accumulator and no read-modify-write of one per chunk,
    which is what bounded the single-phase kernel. The two phases' weight
    buffers are scoped, so they share VMEM.
    """
    b = pl.program_id(0)
    m_idx = b * n_m + pl.program_id(1)
    row0 = pl.multiple_of(m_idx * t.bm, t.bm)
    inv_dim = F32(1.0 / dim)
    n_r = t.bm // t.sub_rows
    c_slices = [
        slice(i * t.chunk_c, (i + 1) * t.chunk_c) for i in range(dim // t.chunk_c)
    ]

    cp = pltpu.make_async_copy(x_hbm.at[pl.ds(row0, t.bm), :], xn_ref, sem.at[0])
    cp.start()
    cp.wait()

    def _norm_rows(ri: Any) -> None:
        # In-place LayerNorm + AdaLN, same math and bf16 rounding as
        # kernels/wan_norm_adaln.py. In place is safe: a sub-row's stats are
        # complete before any of it is overwritten.
        r_sl = pl.ds(ri * t.sub_rows, t.sub_rows)
        x0 = xn_ref[r_sl, c_slices[0]].astype(F32)
        sum_x = x0
        sum_x2 = x0 * x0
        for sl in c_slices[1:]:
            xc = xn_ref[r_sl, sl].astype(F32)
            sum_x = sum_x + xc
            sum_x2 = sum_x2 + xc * xc
        mean = jnp.sum(sum_x, axis=-1, keepdims=True) * inv_dim
        mean_x2 = jnp.sum(sum_x2, axis=-1, keepdims=True) * inv_dim
        var = jnp.maximum(mean_x2 - mean * mean, F32(0.0))
        inv_std = lax.rsqrt(var + F32(eps))
        for sl in c_slices:
            y16 = ((xn_ref[r_sl, sl].astype(F32) - mean) * inv_std).astype(BF16)
            xn_ref[r_sl, sl] = y16 * p1_ref[0, 0:1, sl] + p2_ref[0, 0:1, sl]

    if n_r == 1:
        _norm_rows(0)
    else:
        lax.fori_loop(0, n_r, lambda ri, _: _norm_rows(ri), None)

    sub = 256

    def _tile_dot(a_ref: Any, w_ref: Any, sm: int, sn: int, k_dim: int, bk: int) -> Any:
        """f32 ``(sub, sub)`` tile of ``a @ w``, accumulated over K chunks."""
        acc = jnp.zeros((sub, sub), F32)
        for k0 in range(0, k_dim, bk):
            acc = acc + lax.dot_general(
                a_ref[sm : sm + sub, k0 : k0 + bk],
                w_ref[k0 : k0 + bk, sn : sn + sub],
                _NN,
                preferred_element_type=F32,
            )
        return acc

    def _up(step: Any, wup_ref: Any, bup_ref: Any) -> None:
        f = step.index[0]
        if not t.sub_tile:
            h = lax.dot_general(
                xn_ref[...], wup_ref[...], _NN, preferred_element_type=F32
            )
            g = gelu_tanh_f32(h + bup_ref[0:1, :].astype(F32), t.tanh_impl)
            g_ref[:, pl.ds(pl.multiple_of(f * t.bf, t.bf), t.bf)] = g.astype(BF16)
            return
        for sn in range(0, t.bf, sub):
            bias = bup_ref[0:1, sn : sn + sub].astype(F32)
            cols = pl.ds(pl.multiple_of(f * t.bf + sn, sub), sub)
            for sm in range(0, t.bm, sub):
                h = _tile_dot(xn_ref, wup_ref, sm, sn, dim, t.bk_up) + bias
                g_ref[sm : sm + sub, cols] = gelu_tanh_f32(h, t.tanh_impl).astype(BF16)

    pltpu.emit_pipeline(
        _up,
        grid=(ffn_dim // t.bf,),
        in_specs=[
            pl.BlockSpec((None, dim, t.bf), lambda f: (f, 0, 0)),
            pl.BlockSpec((NUM_SUBLANES, t.bf), lambda f: (0, f)),
        ],
        _explicit_indices=True,
    )(wup_hbm, bup_hbm)

    def _dn(
        wdn_ref: Any, x_ref: Any, gate_ref: Any, bdn_ref: Any, out_ref: Any
    ) -> None:
        if not t.sub_tile:
            o = lax.dot_general(
                g_ref[...], wdn_ref[...], _NN, preferred_element_type=F32
            )
            o = (o + bdn_ref[0:1, :].astype(F32)) * gate_ref[0:1, :]
            out_ref[...] = (x_ref[...].astype(F32) + o).astype(out_ref.dtype)
            return
        for sn in range(0, t.bn, sub):
            n_sl = slice(sn, sn + sub)
            bias = bdn_ref[0:1, n_sl].astype(F32)
            gate = gate_ref[0:1, n_sl]
            for sm in range(0, t.bm, sub):
                m_sl = slice(sm, sm + sub)
                o = (_tile_dot(g_ref, wdn_ref, sm, sn, ffn_dim, t.bk_dn) + bias) * gate
                out_ref[m_sl, n_sl] = (x_ref[m_sl, n_sl].astype(F32) + o).astype(
                    out_ref.dtype
                )

    gate_b = b if gate_per_batch else 0
    pltpu.emit_pipeline(
        _dn,
        grid=(dim // t.bn,),
        in_specs=[
            pl.BlockSpec((None, ffn_dim, t.bn), lambda n: (n, 0, 0)),
            pl.BlockSpec((t.bm, t.bn), lambda n: (m_idx, n)),
            pl.BlockSpec((None, NUM_SUBLANES, t.bn), lambda n: (gate_b, 0, n)),
            pl.BlockSpec((NUM_SUBLANES, t.bn), lambda n: (0, n)),
        ],
        out_specs=[pl.BlockSpec((t.bm, t.bn), lambda n: (m_idx, n))],
    )(wdn_hbm, x_hbm, gate_hbm, bdn_hbm, out_hbm)


def _mod_param(param: jax.Array, dim: int, dtype: Any) -> tuple[jax.Array, int]:
    """Normalizes a 1D/2D/3D per-channel parameter to ``(B_p, 8, D)``."""
    if param.ndim == 1:
        param = param.reshape(1, 1, dim)
    elif param.ndim == 2:
        param = param[:, None, :]
    elif param.ndim != 3:
        raise ValueError(f"Expected a 1D/2D/3D parameter, got shape {param.shape}.")
    pb = param.shape[0]
    return jnp.broadcast_to(param.astype(dtype), (pb, NUM_SUBLANES, dim)), pb


def check_tiling(seq_len: int, dim: int, ffn_dim: int, t: FfnTiling) -> None:
    """Raises ValueError when ``t`` cannot tile ``(seq_len, dim, ffn_dim)``."""
    checks = (
        (seq_len % t.bm == 0, f"bm={t.bm} must divide S={seq_len}"),
        (t.bm % NUM_SUBLANES == 0, f"bm={t.bm} must be a multiple of 8"),
        (
            t.sub_rows > 0 and t.bm % t.sub_rows == 0,
            f"sub_rows={t.sub_rows} must divide bm={t.bm}",
        ),
        (
            t.sub_rows % NUM_SUBLANES == 0,
            f"sub_rows={t.sub_rows} must be a multiple of 8",
        ),
        (ffn_dim % t.bf == 0, f"bf={t.bf} must divide ffn_dim={ffn_dim}"),
        (t.bf % NUM_LANES == 0, f"bf={t.bf} must be a multiple of 128"),
        (dim % t.nc == 0, f"nc={t.nc} must divide D={dim}"),
        (t.nc % NUM_LANES == 0, f"nc={t.nc} must be a multiple of 128"),
        (dim % t.chunk_c == 0, f"chunk_c={t.chunk_c} must divide D={dim}"),
        (t.chunk_c % NUM_LANES == 0, f"chunk_c={t.chunk_c} must be a multiple of 128"),
        (t.tanh_impl in ("tanh", "exp"), f"unknown tanh_impl={t.tanh_impl!r}"),
        (dim % t.bn == 0, f"bn={t.bn} must divide D={dim}"),
        (t.bn % NUM_LANES == 0, f"bn={t.bn} must be a multiple of 128"),
    )
    for ok, msg in checks:
        if not ok:
            raise ValueError(f"wan_ffn_fused: {msg}.")


def vmem_bytes(dim: int, t: FfnTiling) -> int:
    """VMEM the kernel's buffers need (excluding Mosaic's dot/GELU temps)."""
    rows = 2 * t.row_buffers * t.bm * dim * 2  # x + out tiles, bf16 (0: in HBM)
    state = t.bm * dim * 2 + t.bm * dim * 4  # xn bf16 + acc f32
    weights = 2 * 2 * dim * t.bf * 2  # W_up + W_dn chunks, double-buffered
    return rows + state + weights


@functools.partial(
    jax.jit, static_argnames=("eps", "weights_kn", "tiling", "interpret")
)
def wan_ffn_fused(
    x: jax.Array,
    scale: jax.Array,
    shift: jax.Array,
    gate: jax.Array,
    w_up: jax.Array,
    b_up: jax.Array,
    w_dn: jax.Array,
    b_dn: jax.Array,
    *,
    eps: float,
    weights_kn: bool = False,
    tiling: FfnTiling = DEFAULT_TILING,
    interpret: bool = False,
) -> jax.Array:
    """``x + gate * FFN(AdaLN3(LN3(x)))`` over ``(B, S, D)`` in one kernel.

    Args:
      x: ``(B, S, D)`` bf16 hidden states.
      scale, shift, gate: AdaLN3 scale / shift and the FFN gate, each 1D
        ``(D,)``, 2D ``(1, D)`` or 3D ``(1 | B, 1, D)``.
      w_up, w_dn: the two FFN weights. With ``weights_kn=False`` they are in
        ``nn.Linear`` layout, ``(ffn_dim, D)`` and ``(D, ffn_dim)``; with
        ``weights_kn=True`` they are the chunk-major ``(K, N)`` packs of
        ``wan_kn_tile_pack``, ``(ffn_dim / bf, D, bf)`` and
        ``(ffn_dim / bf, bf, D)`` (``(D / bn, ffn_dim, bn)`` for the
        two-phase kernel, which chunks the down projection by output).
      b_up, b_dn: ``(ffn_dim,)`` and ``(D,)`` biases.
      eps: LayerNorm epsilon.
    """
    if x.ndim != 3:
        raise ValueError(f"Expected (B, S, D) input, got shape {x.shape}.")
    batch, seq_len, dim = x.shape
    ffn_dim = b_up.shape[-1]
    t = tiling
    if t.sub_rows == 0:
        sub_rows = next((r for r in (64, 32, 16, 8) if t.bm % r == 0), 8)
        t = dataclasses.replace(t, sub_rows=sub_rows)
    check_tiling(seq_len, dim, ffn_dim, t)
    n_f = ffn_dim // t.bf
    if t.two_phase and not weights_kn:
        raise ValueError("wan_ffn_fused: two_phase needs weights_kn=True packs.")
    if t.sub_tile:
        sub_ok = (
            t.two_phase
            and t.bm % 256 == 0
            and t.bf % 256 == 0
            and t.bn % 256 == 0
            and dim % t.bk_up == 0
            and ffn_dim % t.bk_dn == 0
        )
        if not sub_ok:
            raise ValueError(
                "wan_ffn_fused: sub_tile needs two_phase, bm/bf/bn multiples of "
                f"256, bk_up | D and bk_dn | ffn_dim; got {t}."
            )
    want_up = (n_f, dim, t.bf) if weights_kn else (ffn_dim, dim)
    want_dn = (n_f, t.bf, dim) if weights_kn else (dim, ffn_dim)
    if t.two_phase:
        want_dn = (dim // t.bn, ffn_dim, t.bn)
    if w_up.shape != want_up or w_dn.shape != want_dn:
        raise ValueError(
            f"wan_ffn_fused(weights_kn={weights_kn}) expects w_up {want_up} and "
            f"w_dn {want_dn}, got {w_up.shape} and {w_dn.shape}."
        )
    if not interpret:
        x = with_layout_constraint(x, Layout((0, 1, 2)))

    # bf16(1 + scale), as AdaLayerNorm.forward_native rounds it.
    p1, pb1 = _mod_param((F32(1.0) + scale.astype(F32)).astype(x.dtype), dim, x.dtype)
    p2, pb2 = _mod_param(shift, dim, x.dtype)
    gate_b, pbg = _mod_param(gate, dim, F32)
    b_up8 = jnp.broadcast_to(b_up.reshape(1, ffn_dim), (NUM_SUBLANES, ffn_dim))
    b_dn8 = jnp.broadcast_to(b_dn.reshape(1, dim), (NUM_SUBLANES, dim))

    def _mod_spec(pb: int) -> pl.BlockSpec:
        return pl.BlockSpec(
            (1, NUM_SUBLANES, dim), lambda b, m, f: (0 if pb == 1 else b, 0, 0)
        )

    def _mod_spec2(pb: int) -> pl.BlockSpec:
        return pl.BlockSpec(
            (1, NUM_SUBLANES, dim), lambda b, m: (0 if pb == 1 else b, 0, 0)
        )

    n_m = seq_len // t.bm
    scratch = [pltpu.VMEM((t.bm, dim), BF16), pltpu.VMEM((t.bm, dim), F32)]
    if t.row_buffers == 0:
        row_spec = pl.BlockSpec(memory_space=pltpu.HBM)
        x = x.reshape(batch * seq_len, dim)
        out_shape = jax.ShapeDtypeStruct((batch * seq_len, dim), x.dtype)
        scratch.append(pltpu.SemaphoreType.DMA((1,)))
    else:
        row_spec = pl.BlockSpec(
            (1, t.bm, dim),
            lambda b, m, f: (b, m, 0),
            pipeline_mode=pl.Buffered(t.row_buffers),
        )
        out_shape = jax.ShapeDtypeStruct((batch, seq_len, dim), x.dtype)
    if weights_kn:
        # Chunk-major packs: every streamed chunk is one contiguous HBM block.
        fixed = t.debug_fixed_weight_chunk
        wup_spec = pl.BlockSpec(
            (None, dim, t.bf), lambda b, m, f: (0 if fixed else f, 0, 0)
        )
        wdn_spec = pl.BlockSpec(
            (None, t.bf, dim), lambda b, m, f: (0 if fixed else f, 0, 0)
        )
    else:
        wup_spec = pl.BlockSpec((t.bf, dim), lambda b, m, f: (f, 0))
        wdn_spec = pl.BlockSpec((dim, t.bf), lambda b, m, f: (0, f))

    compiler_kwargs: dict[str, object] = {
        "dimension_semantics": ("arbitrary", "arbitrary", "arbitrary"),
    }
    if not interpret:
        compiler_kwargs["vmem_limit_bytes"] = t.vmem_limit_bytes
        compiler_kwargs["skip_device_barrier"] = True
        compiler_kwargs["disable_bounds_checks"] = True
        compiler_kwargs["shape_invariant_numerics"] = t.shape_invariant_numerics
        if t.lp_scheduler:
            compiler_kwargs["flags"] = {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True}

    if t.two_phase:
        hbm = pl.BlockSpec(memory_space=pltpu.HBM)
        out = pl.pallas_call(
            functools.partial(
                _ffn_kernel_2p,
                t=t,
                dim=dim,
                ffn_dim=ffn_dim,
                n_m=n_m,
                gate_per_batch=pbg != 1,
                eps=eps,
            ),
            out_shape=jax.ShapeDtypeStruct((batch * seq_len, dim), x.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(batch, n_m),
                in_specs=[
                    hbm,
                    _mod_spec2(pb1),
                    _mod_spec2(pb2),
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                ],
                out_specs=hbm,
                scratch_shapes=[
                    pltpu.VMEM((t.bm, dim), BF16),
                    pltpu.VMEM((t.bm, ffn_dim), BF16),
                    pltpu.SemaphoreType.DMA((1,)),
                ],
            ),
            compiler_params=pltpu.CompilerParams(
                **{**compiler_kwargs, "dimension_semantics": ("arbitrary", "arbitrary")}
            ),
            interpret=interpret,
            name="wan_ffn_fused_2p",
        )(x.reshape(batch * seq_len, dim), p1, p2, gate_b, w_up, b_up8, w_dn, b_dn8)
        out = out.reshape(batch, seq_len, dim)
        if not interpret:
            out = with_layout_constraint(out, Layout((0, 1, 2)))
        return out

    out = pl.pallas_call(
        functools.partial(
            _ffn_kernel,
            t=t,
            dim=dim,
            n_m=n_m,
            n_f=n_f,
            eps=eps,
            weights_kn=weights_kn,
        ),
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(batch, n_m, n_f),
            in_specs=[
                row_spec,
                _mod_spec(pb1),
                _mod_spec(pb2),
                _mod_spec(pbg),
                wup_spec,
                pl.BlockSpec((NUM_SUBLANES, t.bf), lambda b, m, f: (0, f)),
                wdn_spec,
                pl.BlockSpec((NUM_SUBLANES, dim), lambda b, m, f: (0, 0)),
            ],
            out_specs=row_spec,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(**compiler_kwargs),
        cost_estimate=pl.CostEstimate(
            flops=int(4 * batch * seq_len * dim * ffn_dim),
            transcendentals=int(batch * seq_len * ffn_dim),
            bytes_accessed=int(
                2 * 2 * batch * seq_len * dim
                + 2 * 2 * dim * ffn_dim * batch * (seq_len // t.bm)
            ),
        ),
        interpret=interpret,
        name="wan_ffn_fused",
    )(x, p1, p2, gate_b, w_up, b_up8, w_dn, b_dn8)
    out = out.reshape(batch, seq_len, dim)

    if not interpret:
        out = with_layout_constraint(out, Layout((0, 1, 2)))
    return out


def wan_ffn_reference(
    x: jax.Array,
    scale: jax.Array,
    shift: jax.Array,
    gate: jax.Array,
    w_up: jax.Array,
    b_up: jax.Array,
    w_dn: jax.Array,
    b_dn: jax.Array,
    *,
    eps: float,
    weights_kn: bool = False,
    fp32: bool = False,
) -> jax.Array:
    """Unfused reference of the same sub-block, for parity checks.

    ``fp32=False`` mirrors the unfused model graph (bf16 round after each
    linear and after the GELU). ``fp32=True`` is the f32 ground truth: bf16
    inputs and weights, everything else f32, a single final bf16 round.
    """
    dim = x.shape[-1]
    act = F32 if fp32 else x.dtype
    xf = x.astype(F32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.maximum(jnp.mean(xf * xf, axis=-1, keepdims=True) - mean * mean, 0.0)
    y = ((xf - mean) * lax.rsqrt(var + F32(eps))).astype(x.dtype)
    one_plus_s = (F32(1.0) + scale.astype(F32)).astype(x.dtype).reshape(-1, 1, dim)
    xn = y * one_plus_s + shift.astype(x.dtype).reshape(-1, 1, dim)
    if weights_kn:
        up = jnp.transpose(w_up, (1, 0, 2)).reshape(dim, -1)
        dn = w_dn.reshape(-1, dim)
    else:
        up, dn = w_up.T, w_dn.T
    h = jnp.einsum("bsk,kn->bsn", xn, up, preferred_element_type=F32).astype(act)
    h = (h + b_up.astype(act)).astype(F32)
    g = gelu_tanh_f32(h).astype(act if fp32 else x.dtype)
    if fp32:
        o = jnp.einsum("bsk,kn->bsn", g, dn.astype(F32)) + b_dn.astype(F32)
    else:
        o = jnp.einsum("bsk,kn->bsn", g, dn, preferred_element_type=F32).astype(act)
        o = (o + b_dn.astype(act)).astype(F32)
    return (xf + o * gate.astype(F32).reshape(-1, 1, dim)).astype(x.dtype)


@functools.cache
def wan_ffn_fused_op(
    weights_kn: bool = False, tiling: FfnTiling = DEFAULT_TILING
) -> Any:
    """Builds the torch custom op wrapping ``wan_ffn_fused``."""
    from torch.tpu import pallas

    def wan_ffn_fused_jax(
        x: jax.Array,
        scale: jax.Array,
        shift: jax.Array,
        gate: jax.Array,
        w_up: jax.Array,
        b_up: jax.Array,
        w_dn: jax.Array,
        b_dn: jax.Array,
        eps: float,
    ) -> jax.Array:
        return wan_ffn_fused(
            x,
            scale,
            shift,
            gate,
            w_up,
            b_up,
            w_dn,
            b_dn,
            eps=eps,
            weights_kn=weights_kn,
            tiling=tiling,
        )

    layout = "kn" if weights_kn else "nk"
    name = f"pallas::wan_ffn_fused_{layout}_m{tiling.bm}_f{tiling.bf}_n{tiling.nc}"
    op = pallas.jax_op(name, wan_ffn_fused_jax)
    op.register_fake(lambda x, *_: x.new_empty(x.shape))
    return op
