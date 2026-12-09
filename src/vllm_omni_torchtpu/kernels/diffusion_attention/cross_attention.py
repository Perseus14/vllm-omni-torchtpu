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
"""Fused Wan cross-attention + inline Q RMSNorm Pallas kernel for TPU.

Designed for short unmasked text-conditioning sequences (e.g. Wan2.2 T2V
``S_kv = 512``, ``S_q = 18,944``, ``H = 40``, ``D = 128``). The caller
computes ``inv_rms = rsqrt(mean(q_raw^2) + eps)`` directly from the raw ``to_q``
projection output (so XLA fuses the sum-of-squares reduction into ``to_q``'s
matmul epilogue) and pre-multiplies ``norm_q.weight`` by ``scale * LOG2_E``.

Inside a single Pallas kernel without any online-softmax loop (``bkv = S_kv``),
each tile loads ``q_raw`` once from HBM, normalizes and scales Q in VMEM,
runs ``exp2`` softmax over the full ``S_kv`` axis in FP32, and emits the
``(H, D, S_q)`` attention output in Mosaic's native ``SV`` tile layout so the
downstream ``to_out`` matmul consumes it via a zero-cost bitcast.
"""

from __future__ import annotations

import functools
import os

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from vllm_torchtpu.envs import env_bool

NUM_SUBLANES = 8
NUM_LANES = 128
MAX_SINGLE_TILE_KV_LEN = 512
DEFAULT_VMEM_LIMIT_BYTES = 38 * 1024 * 1024
TUNED_VMEM_LIMIT_BYTES = 59 * 1024 * 1024
TUNED_DEFAULT_BQ = 4736
_MAX_SCORE_TILE_BYTES = 20 * 1024 * 1024
_MAX_ACTIVE_VMEM_BYTES = 28 * 1024 * 1024

WAN_XATTN_TUNED_ENV = "VLLM_OMNI_TPU_WAN_XATTN_TUNED"
WAN_XATTN_BQ_ENV = "VLLM_OMNI_TPU_WAN_XATTN_BQ"
WAN_XATTN_LP_ENV = "VLLM_OMNI_TPU_WAN_XATTN_LP"

_NT_DIM_NUMBERS = (((1,), (1,)), ((), ()))
_SV_DIM_NUMBERS = (((0,), (0,)), ((), ()))


def wan_xattn_tuned_enabled() -> bool:
    """Return whether ``VLLM_OMNI_TPU_WAN_XATTN_TUNED=1`` is active."""
    return bool(env_bool(WAN_XATTN_TUNED_ENV, False)())


def _resolve_xattn_bq_env() -> int | None:
    raw = os.environ.get(WAN_XATTN_BQ_ENV, "").strip()
    if not raw:
        return None
    val = int(raw)
    if val < NUM_LANES or val % NUM_LANES != 0:
        raise ValueError(
            f"{WAN_XATTN_BQ_ENV}={val} must be >= {NUM_LANES} and divisible by "
            f"{NUM_LANES}."
        )
    return val


def _resolve_xattn_lp_scheduler(tuned: bool) -> bool:
    raw = os.environ.get(WAN_XATTN_LP_ENV, "").strip()
    if raw:
        return bool(env_bool(WAN_XATTN_LP_ENV, True)())
    return not tuned


def select_cross_attn_bq(
    q_len: int,
    kv_len: int,
    head_dim: int = NUM_LANES,
    *,
    max_bq: int | None = None,
) -> int | None:
    """Return largest Mosaic-aligned query tile ``bq`` dividing ``q_len``.

    Returns ``None`` if no divisor ``bq >= 128`` fits the single-tile score
    buffer in VMEM or if ``q_len % 128 != 0``.
    """
    if q_len < NUM_LANES or q_len % NUM_LANES != 0 or kv_len <= 0:
        return None
    start_bq = q_len
    if max_bq is not None:
        if max_bq < NUM_LANES or max_bq % NUM_LANES != 0:
            raise ValueError(
                f"max_bq={max_bq} must be >= {NUM_LANES} and divisible by {NUM_LANES}."
            )
        start_bq = min(q_len, max_bq)
    for bq in range(start_bq, NUM_LANES - 1, -NUM_LANES):
        if q_len % bq != 0:
            continue
        score_bytes = kv_len * bq * 4
        # Double-buffered q_ref + out_ref in bf16 (2 tensors * 2 buffers * 2B).
        io_bytes = 8 * bq * head_dim
        if (
            score_bytes <= _MAX_SCORE_TILE_BYTES
            and score_bytes + io_bytes <= _MAX_ACTIVE_VMEM_BYTES
        ):
            return bq
    return None


def supports_fused_cross_attn_shapes(
    q_len: int,
    kv_len: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> bool:
    """Whether tensor shapes satisfy the single-tile fused cross-attn kernel."""
    if head_dim != NUM_LANES:
        return False
    if num_heads <= 0 or num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        return False
    if (
        kv_len < NUM_SUBLANES
        or kv_len > MAX_SINGLE_TILE_KV_LEN
        or kv_len % NUM_SUBLANES != 0
    ):
        return False
    return select_cross_attn_bq(q_len, kv_len, head_dim) is not None


def _resolve_vmem_limit_bytes(
    vmem_limit_bytes: int | None,
    interpret: bool,
    *,
    tuned: bool = False,
) -> int | None:
    if interpret:
        return None
    if vmem_limit_bytes is not None:
        return vmem_limit_bytes
    return TUNED_VMEM_LIMIT_BYTES if tuned else DEFAULT_VMEM_LIMIT_BYTES


def _cross_attn_kernel_body(
    q_ref: jax.Ref,
    k_ref: jax.Ref,
    v_ref: jax.Ref,
    g_ref: jax.Ref,
    inv_ref: jax.Ref,
    out_ref: jax.Ref,
    *,
    bq: int,
    kv_len: int,
    head_dim: int,
) -> None:
    qf = q_ref[...].astype(jnp.float32)
    gh = jnp.broadcast_to(g_ref[0:1, :], (bq, head_dim))
    inv_bc = jnp.broadcast_to(inv_ref[:, 0:1], (bq, head_dim))
    q_norm = (qf * inv_bc * gh).astype(jnp.bfloat16)

    qk = lax.dot_general(
        k_ref[...],
        q_norm,
        _NT_DIM_NUMBERS,
        preferred_element_type=jnp.float32,
    )
    m = jnp.max(qk, axis=0, keepdims=True)
    p = jnp.exp2(qk - jnp.broadcast_to(m, (kv_len, bq)))
    denom = jnp.sum(p, axis=0, keepdims=True)
    o_raw = lax.dot_general(
        v_ref[...],
        p.astype(jnp.bfloat16),
        _SV_DIM_NUMBERS,
        preferred_element_type=jnp.float32,
    )
    l_inv = jnp.broadcast_to(1.0 / denom, (head_dim, bq))
    out_ref[...] = (o_raw * l_inv).astype(jnp.bfloat16)


def _run_single_batch(
    q_2d: jax.Array,
    k_hm: jax.Array,
    v_hm: jax.Array,
    gamma_8: jax.Array,
    inv_2d: jax.Array,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_len: int,
    kv_len: int,
    bq: int,
    interpret: bool,
    vmem_limit: int | None,
    lp_scheduler: bool = True,
) -> jax.Array:
    inner_dim = num_heads * head_dim
    heads_per_kv = num_heads // num_kv_heads
    kv_idx = (
        (lambda h, qi: (h, 0, 0))
        if heads_per_kv == 1
        else (lambda h, qi: (h // heads_per_kv, 0, 0))
    )

    compiler_kwargs: dict[str, object] = {
        "dimension_semantics": ("parallel", "arbitrary"),
        "vmem_limit_bytes": vmem_limit,
    }
    if not interpret:
        compiler_kwargs["flags"] = {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": lp_scheduler}
        compiler_kwargs["disable_bounds_checks"] = True
        compiler_kwargs["skip_device_barrier"] = True

    raw = pl.pallas_call(
        functools.partial(
            _cross_attn_kernel_body,
            bq=bq,
            kv_len=kv_len,
            head_dim=head_dim,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((bq, head_dim), lambda h, qi: (qi, h)),
                pl.BlockSpec((None, kv_len, head_dim), kv_idx),
                pl.BlockSpec((None, kv_len, head_dim), kv_idx),
                pl.BlockSpec((NUM_SUBLANES, head_dim), lambda h, qi: (0, h)),
                pl.BlockSpec((bq, NUM_SUBLANES), lambda h, qi: (qi, 0)),
            ],
            out_specs=pl.BlockSpec((None, head_dim, bq), lambda h, qi: (h, 0, qi)),
            grid=(num_heads, q_len // bq),
        ),
        compiler_params=pltpu.CompilerParams(**compiler_kwargs),
        out_shape=jax.ShapeDtypeStruct((num_heads, head_dim, q_len), jnp.bfloat16),
        cost_estimate=pl.CostEstimate(
            flops=int(4 * num_heads * q_len * kv_len * head_dim),
            transcendentals=int(num_heads * q_len * kv_len),
            bytes_accessed=int(
                2 * (2 * q_len * inner_dim + 2 * num_kv_heads * kv_len * head_dim)
            ),
        ),
        interpret=interpret,
    )(q_2d, k_hm, v_hm, gamma_8, inv_2d)
    return raw.transpose(2, 0, 1).reshape(q_len, inner_dim)


def fused_cross_attn_q_norm(
    q_raw: jax.Array,
    k: jax.Array,
    v: jax.Array,
    gamma_scale: jax.Array,
    inv_rms: jax.Array,
    *,
    kv_head_major: bool = False,
    interpret: bool = False,
    vmem_limit_bytes: int | None = None,
    tuned: bool | None = None,
    bq_override: int | None = None,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Compute cross-attention with inline Q RMSNorm from raw ``to_q`` output.

    Args:
        q_raw: ``(B, S_q, H * D)`` bfloat16 raw projection output.
        k: ``(B_kv, H_kv, S_kv, D)`` when ``kv_head_major`` else
            ``(B_kv, S_kv, H_kv, D)`` bfloat16 keys.
        v: Values matching ``k``'s layout.
        gamma_scale: ``(H * D,)`` float32 ``norm_q.weight * scale * LOG2_E``.
        inv_rms: ``(B, S_q)`` float32 inverse RMS of ``q_raw``.
        kv_head_major: Whether ``k`` and ``v`` are already ``(B_kv, H_kv, S_kv, D)``.
        interpret: Run Pallas in CPU interpret mode for unit tests.
        vmem_limit_bytes: Optional Pallas scoped VMEM limit override.
        tuned: Override ``VLLM_OMNI_TPU_WAN_XATTN_TUNED`` (59 MiB VMEM,
            ``bq <= 4736``, ``XLA_TPU_FORCE_LP_LLO_SCHEDULER=False``).
        bq_override: Optional query tile override (must be a multiple of 128).
        lp_scheduler: Optional ``XLA_TPU_FORCE_LP_LLO_SCHEDULER`` override.

    Returns:
        ``(B, S_q, H * D)`` bfloat16 attention output before ``to_out``.
    """
    if q_raw.ndim != 3:
        raise ValueError(f"Expected 3D q_raw (B, S_q, H*D), got shape {q_raw.shape}.")
    if k.ndim != 4 or v.shape != k.shape:
        raise ValueError(
            f"Expected matching 4D k/v shapes, got {k.shape} and {v.shape}."
        )
    if kv_head_major:
        batch_kv, num_kv_heads, kv_len, head_dim = k.shape
        k_hm, v_hm = k, v
    else:
        batch_kv, kv_len, num_kv_heads, head_dim = k.shape
        k_hm = k.transpose(0, 2, 1, 3)
        v_hm = v.transpose(0, 2, 1, 3)

    batch, q_len, inner_dim = q_raw.shape
    if inner_dim % head_dim != 0:
        raise ValueError(f"inner_dim ({inner_dim}) must divide head_dim ({head_dim}).")
    num_heads = inner_dim // head_dim
    if inv_rms.shape != (batch, q_len):
        raise ValueError(
            f"Expected inv_rms shape {(batch, q_len)}, got {inv_rms.shape}."
        )
    if gamma_scale.shape != (inner_dim,):
        raise ValueError(
            f"Expected gamma_scale shape {(inner_dim,)}, got {gamma_scale.shape}."
        )
    if batch_kv not in (1, batch):
        raise ValueError(f"Expected kv batch 1 or {batch}, got {batch_kv}.")
    if not supports_fused_cross_attn_shapes(
        q_len, kv_len, num_heads, num_kv_heads, head_dim
    ):
        raise ValueError(
            f"Unsupported fused cross-attn shapes: q=({batch}, {q_len}, {inner_dim}), "
            f"kv=({batch_kv}, {kv_len}, {num_kv_heads}, {head_dim})."
        )

    eff_tuned = wan_xattn_tuned_enabled() if tuned is None else bool(tuned)
    eff_bq_cap = bq_override if bq_override is not None else _resolve_xattn_bq_env()
    if eff_bq_cap is None and eff_tuned:
        eff_bq_cap = TUNED_DEFAULT_BQ
    bq = select_cross_attn_bq(q_len, kv_len, head_dim, max_bq=eff_bq_cap)
    if bq is None:
        bq = select_cross_attn_bq(q_len, kv_len, head_dim)
    assert bq is not None
    vmem_limit = _resolve_vmem_limit_bytes(vmem_limit_bytes, interpret, tuned=eff_tuned)
    eff_lp = (
        _resolve_xattn_lp_scheduler(eff_tuned)
        if lp_scheduler is None
        else bool(lp_scheduler)
    )
    gamma_8 = jnp.broadcast_to(
        gamma_scale.astype(jnp.float32)[None, :], (NUM_SUBLANES, inner_dim)
    )
    inv_3d = jnp.broadcast_to(
        inv_rms.astype(jnp.float32)[..., None], (batch, q_len, NUM_SUBLANES)
    )

    fn = functools.partial(
        _run_single_batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        q_len=q_len,
        kv_len=kv_len,
        bq=bq,
        interpret=interpret,
        vmem_limit=vmem_limit,
        lp_scheduler=eff_lp,
    )
    if batch == 1:
        return fn(q_raw[0], k_hm[0], v_hm[0], gamma_8, inv_3d[0])[None, :, :]
    if batch_kv == 1:
        return jax.vmap(fn, in_axes=(0, None, None, None, 0))(
            q_raw, k_hm[0], v_hm[0], gamma_8, inv_3d
        )
    return jax.vmap(fn, in_axes=(0, 0, 0, None, 0))(q_raw, k_hm, v_hm, gamma_8, inv_3d)
