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
"""Single-``jax_op`` Cross-Attention Sub-block for Wan2.2 on TPU.

Fuses the full ``WanTransformerBlock`` cross-attention sub-block:

  ``x -> norm2 (LayerNorm) -> cross_q (dot_general) -> norm_q inv_rms``
  ``  -> fused_cross_attn_q_norm -> to_out2 (dot_general) -> + x``

inside ONE ``pallas.jax_op`` boundary while **preserving XLA's native
~1,050 TF/s MXU ``dot_general`` GEMMs** for ``cross_q`` and ``to_out2``
(unlike custom Pallas GEMMs in Track D's ``to_out_res2``/``xattn_chain``).

Eliminates:
- Standalone ``pallas::wan_layernorm`` ``tpu_custom_call`` layout fences when
  ``..._LN2_MODE=jax`` (defaults to ``pallas`` for Wan2.2 720p),
- Explicit ``optimization_barrier`` fences before ``to_q``,
- Standalone PyTorch / TorchTPU dispatch boundaries between ``norm2``,
  ``to_q``, ``norm_q``, ``fused_cross_attn_q_norm``, ``to_out2``, and ``res2``.

Opt-in via ``VLLM_OMNI_TPU_WAN_MK_CROSS_ATTN=1`` (default OFF).
"""

from __future__ import annotations

import functools
import math
import os
import struct
from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax import lax
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu.kernels.diffusion_attention.cross_attention import (
    fused_cross_attn_q_norm,
    supports_fused_cross_attn_shapes,
)
from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import LOG2_E
from vllm_omni_torchtpu.kernels.megakernels import wan_kn_tile_pack

logger = init_logger(__name__)

WAN_MK_CROSS_ATTN_ENV = "VLLM_OMNI_TPU_WAN_MK_CROSS_ATTN"
WAN_MK_CROSS_ATTN_LN2_MODE_ENV = "VLLM_OMNI_TPU_WAN_MK_CROSS_ATTN_LN2_MODE"
WAN_MK_CROSS_ATTN_PACK_KN_ENV = "VLLM_OMNI_TPU_WAN_MK_CROSS_ATTN_PACK_KN"
WAN_MK_CROSS_ATTN_REPLACE_ENV = "VLLM_OMNI_TPU_WAN_MK_CROSS_ATTN_REPLACE_WEIGHTS"

_VALID_LN2_MODES = frozenset({"jax", "jax_fenced", "pallas"})
_PATCHED = "_tpu_wan_mk_cross_attn_patched"
_INSTALLED = "_tpu_wan_mk_cross_attn_installed"
_FOREIGN_NORM2_FLAGS = (
    "_tpu_wan_fused_norm_adaln_wrapped",
    "_tpu_wan_norm_adaln_wrapped",
)
_KN_PACKED_2D_ATTR = wan_kn_tile_pack._PACKED_2D_ATTR
_KN_WRAP_FLAG = wan_kn_tile_pack._KN_WRAP_FLAG
_LOGGED_PACK_KN_FAILURE = False


def wan_mk_cross_attn_enabled() -> bool:
    """Return whether ``VLLM_OMNI_TPU_WAN_MK_CROSS_ATTN=1`` is active."""
    return bool(env_bool(WAN_MK_CROSS_ATTN_ENV, False)())


def _resolve_ln2_mode() -> str:
    mode = os.environ.get(WAN_MK_CROSS_ATTN_LN2_MODE_ENV, "pallas").strip().lower()
    if mode not in _VALID_LN2_MODES:
        raise ValueError(
            f"Unsupported {WAN_MK_CROSS_ATTN_LN2_MODE_ENV}={mode!r}; "
            f"expected one of {sorted(_VALID_LN2_MODES)}."
        )
    return mode


def _pack_kn_requested() -> bool:
    return bool(env_bool(WAN_MK_CROSS_ATTN_PACK_KN_ENV, False)())


def _replace_weights_requested() -> bool:
    return bool(env_bool(WAN_MK_CROSS_ATTN_REPLACE_ENV, True)())


def _pad_q_len(q_len: int) -> int | None:
    """Return 128-aligned query length, padding only for ``q_len >= 512``."""
    if q_len < 128:
        return None
    if q_len % 128 == 0:
        return q_len
    if q_len < 512:
        return None
    return ((q_len + 127) // 128) * 128


def cross_attn_subblock_bshd(
    x: jax.Array,
    ln2_w: jax.Array,
    ln2_b: jax.Array,
    w_q: jax.Array,
    b_q: jax.Array | None,
    k: jax.Array,
    v: jax.Array,
    gamma_scale: jax.Array,
    w_o2: jax.Array,
    b_o2: jax.Array | None,
    *,
    pre_mean: jax.Array | None = None,
    pre_inv_std: jax.Array | None = None,
    ln_eps: float = 1e-6,
    q_eps: float = 1e-6,
    q_kn: bool = False,
    o2_kn: bool = False,
    kv_head_major: bool = True,
    ln2_mode: str = "jax",
    interpret: bool = False,
) -> jax.Array:
    """Pure-JAX ``norm2 -> to_q -> norm_q + cross_attn -> to_out2 + residual2``.

    Uses XLA ``dot_general`` with ``preferred_element_type=jnp.bfloat16`` and
    BF16 bias addition to match TorchTPU ``F.linear`` rounding, FP32
    LayerNorm / Q-RMSNorm stats, and Pallas ``fused_cross_attn_q_norm``. When
    ``pre_mean`` and ``pre_inv_std`` are supplied (from ``oproj_reva2a``),
    skips the ``norm2`` reduction/Pallas call and applies pure elementwise
    normalization so XLA fuses it directly into ``to_q``.
    """
    if ln2_mode not in _VALID_LN2_MODES:
        raise ValueError(f"Invalid ln2_mode={ln2_mode!r}")

    orig_q_len = int(x.shape[1])
    pad_q = (-orig_q_len) % 128
    if pad_q:
        x = jnp.pad(x, ((0, 0), (0, pad_q), (0, 0)))

    if pre_mean is not None and pre_inv_std is not None:
        mean_f = pre_mean.astype(jnp.float32)
        inv_std_f = pre_inv_std.astype(jnp.float32)
        if pad_q:
            mean_f = jnp.pad(mean_f, ((0, 0), (0, pad_q), (0, 0)))
            inv_std_f = jnp.pad(
                inv_std_f, ((0, 0), (0, pad_q), (0, 0)), constant_values=1.0
            )
        normed = (x.astype(jnp.float32) - mean_f) * inv_std_f
        h_norm = (
            normed * ln2_w.astype(jnp.float32)[None, None, :]
            + ln2_b.astype(jnp.float32)[None, None, :]
        ).astype(x.dtype)
    elif ln2_mode == "pallas":
        from vllm_omni_torchtpu.kernels.wan_norm_adaln import wan_layer_norm_adaln

        h_norm = wan_layer_norm_adaln(
            x,
            ln2_w,
            ln2_b,
            eps=ln_eps,
            has_adaln=False,
            interpret=interpret,
        )
    else:
        xf = x.astype(jnp.float32)
        inv_dim = jnp.float32(1.0 / xf.shape[-1])
        mean = jnp.sum(xf, axis=-1, keepdims=True) * inv_dim
        diff = xf - mean
        var = jnp.sum(diff * diff, axis=-1, keepdims=True) * inv_dim
        inv_std = lax.rsqrt(var + jnp.float32(ln_eps))
        normed = diff * inv_std
        h_norm = (
            normed * ln2_w.astype(jnp.float32)[None, None, :]
            + ln2_b.astype(jnp.float32)[None, None, :]
        ).astype(x.dtype)
        if ln2_mode == "jax_fenced":
            h_norm = lax.optimization_barrier(h_norm)

    q_contract = ((2,), (0,)) if q_kn else ((2,), (1,))
    q_raw = lax.dot_general(
        h_norm,
        w_q,
        (q_contract, ((), ())),
        preferred_element_type=jnp.bfloat16,
    )
    if b_q is not None:
        q_raw = q_raw + b_q.astype(jnp.bfloat16)[None, None, :]

    q_f32 = q_raw.astype(jnp.float32)
    mean_sq = jnp.mean(q_f32 * q_f32, axis=-1)
    inv_rms = lax.rsqrt(mean_sq + jnp.float32(q_eps))

    attn_out = fused_cross_attn_q_norm(
        q_raw,
        k,
        v,
        gamma_scale,
        inv_rms,
        kv_head_major=kv_head_major,
        interpret=interpret,
    )

    o_contract = ((2,), (0,)) if o2_kn else ((2,), (1,))
    o2 = lax.dot_general(
        attn_out,
        w_o2,
        (o_contract, ((), ())),
        preferred_element_type=jnp.bfloat16,
    )
    if b_o2 is not None:
        o2 = o2 + b_o2.astype(jnp.bfloat16)[None, None, :]

    out = (x + o2).astype(x.dtype)
    return out[:, :orig_q_len, :] if pad_q else out


def _float_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def _get_torch_pallas() -> Any:
    try:
        from torch.tpu import pallas  # type: ignore[attr-defined]

        return pallas
    except Exception:
        from torch_tpu._internal import pallas

        return pallas


@functools.cache
def _cross_attn_subblock_op(
    *,
    q_kn: bool,
    o2_kn: bool,
    has_b_q: bool,
    has_b_o2: bool,
    kv_head_major: bool,
    ln2_mode: str,
    ln_eps_bits: int,
    q_eps_bits: int,
    has_ln2_stats: bool = False,
) -> Any:
    """Build cached ``pallas.jax_op`` with explicit typed args for ``infer_schema``."""
    pallas = _get_torch_pallas()
    ln_eps = struct.unpack("<f", struct.pack("<I", ln_eps_bits))[0]
    q_eps = struct.unpack("<f", struct.pack("<I", q_eps_bits))[0]
    st_tag = "_ln2st" if has_ln2_stats else ""
    op_name = (
        f"pallas::wan_mk_xattn_sub_{int(q_kn)}{int(o2_kn)}_"
        f"{int(has_b_q)}{int(has_b_o2)}_{int(kv_head_major)}_"
        f"{ln2_mode}_{ln_eps_bits:08x}_{q_eps_bits:08x}{st_tag}"
    )

    def _run(
        x: jax.Array,
        ln2_w: jax.Array,
        ln2_b: jax.Array,
        w_q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        gamma_scale: jax.Array,
        w_o2: jax.Array,
        b_q: jax.Array | None = None,
        b_o2: jax.Array | None = None,
        pre_mean: jax.Array | None = None,
        pre_inv_std: jax.Array | None = None,
    ) -> jax.Array:
        return cross_attn_subblock_bshd(
            x,
            ln2_w,
            ln2_b,
            w_q,
            b_q,
            k,
            v,
            gamma_scale,
            w_o2,
            b_o2,
            pre_mean=pre_mean,
            pre_inv_std=pre_inv_std,
            ln_eps=ln_eps,
            q_eps=q_eps,
            q_kn=q_kn,
            o2_kn=o2_kn,
            kv_head_major=kv_head_major,
            ln2_mode=ln2_mode,
        )

    if has_ln2_stats:
        if has_b_q and has_b_o2:

            def _op(
                x: jax.Array,
                ln2_w: jax.Array,
                ln2_b: jax.Array,
                w_q: jax.Array,
                b_q: jax.Array,
                k: jax.Array,
                v: jax.Array,
                gamma_scale: jax.Array,
                w_o2: jax.Array,
                b_o2: jax.Array,
                pre_mean: jax.Array,
                pre_inv_std: jax.Array,
            ) -> jax.Array:
                return _run(
                    x,
                    ln2_w,
                    ln2_b,
                    w_q,
                    k,
                    v,
                    gamma_scale,
                    w_o2,
                    b_q=b_q,
                    b_o2=b_o2,
                    pre_mean=pre_mean,
                    pre_inv_std=pre_inv_std,
                )

            op = pallas.jax_op(op_name, _op)
            op.register_fake(
                lambda x,
                ln2_w,
                ln2_b,
                w_q,
                b_q,
                k,
                v,
                gamma_scale,
                w_o2,
                b_o2,
                pre_mean,
                pre_inv_std: x.new_empty(x.shape)
            )
            return op

        if has_b_q and not has_b_o2:

            def _op(
                x: jax.Array,
                ln2_w: jax.Array,
                ln2_b: jax.Array,
                w_q: jax.Array,
                b_q: jax.Array,
                k: jax.Array,
                v: jax.Array,
                gamma_scale: jax.Array,
                w_o2: jax.Array,
                pre_mean: jax.Array,
                pre_inv_std: jax.Array,
            ) -> jax.Array:
                return _run(
                    x,
                    ln2_w,
                    ln2_b,
                    w_q,
                    k,
                    v,
                    gamma_scale,
                    w_o2,
                    b_q=b_q,
                    b_o2=None,
                    pre_mean=pre_mean,
                    pre_inv_std=pre_inv_std,
                )

            op = pallas.jax_op(op_name, _op)
            op.register_fake(
                lambda x,
                ln2_w,
                ln2_b,
                w_q,
                b_q,
                k,
                v,
                gamma_scale,
                w_o2,
                pre_mean,
                pre_inv_std: x.new_empty(x.shape)
            )
            return op

        if not has_b_q and has_b_o2:

            def _op(
                x: jax.Array,
                ln2_w: jax.Array,
                ln2_b: jax.Array,
                w_q: jax.Array,
                k: jax.Array,
                v: jax.Array,
                gamma_scale: jax.Array,
                w_o2: jax.Array,
                b_o2: jax.Array,
                pre_mean: jax.Array,
                pre_inv_std: jax.Array,
            ) -> jax.Array:
                return _run(
                    x,
                    ln2_w,
                    ln2_b,
                    w_q,
                    k,
                    v,
                    gamma_scale,
                    w_o2,
                    b_q=None,
                    b_o2=b_o2,
                    pre_mean=pre_mean,
                    pre_inv_std=pre_inv_std,
                )

            op = pallas.jax_op(op_name, _op)
            op.register_fake(
                lambda x,
                ln2_w,
                ln2_b,
                w_q,
                k,
                v,
                gamma_scale,
                w_o2,
                b_o2,
                pre_mean,
                pre_inv_std: x.new_empty(x.shape)
            )
            return op

        def _op(
            x: jax.Array,
            ln2_w: jax.Array,
            ln2_b: jax.Array,
            w_q: jax.Array,
            k: jax.Array,
            v: jax.Array,
            gamma_scale: jax.Array,
            w_o2: jax.Array,
            pre_mean: jax.Array,
            pre_inv_std: jax.Array,
        ) -> jax.Array:
            return _run(
                x,
                ln2_w,
                ln2_b,
                w_q,
                k,
                v,
                gamma_scale,
                w_o2,
                b_q=None,
                b_o2=None,
                pre_mean=pre_mean,
                pre_inv_std=pre_inv_std,
            )

        op = pallas.jax_op(op_name, _op)
        op.register_fake(
            lambda x,
            ln2_w,
            ln2_b,
            w_q,
            k,
            v,
            gamma_scale,
            w_o2,
            pre_mean,
            pre_inv_std: x.new_empty(x.shape)
        )
        return op

    if has_b_q and has_b_o2:

        def _op(
            x: jax.Array,
            ln2_w: jax.Array,
            ln2_b: jax.Array,
            w_q: jax.Array,
            b_q: jax.Array,
            k: jax.Array,
            v: jax.Array,
            gamma_scale: jax.Array,
            w_o2: jax.Array,
            b_o2: jax.Array,
        ) -> jax.Array:
            return _run(
                x, ln2_w, ln2_b, w_q, k, v, gamma_scale, w_o2, b_q=b_q, b_o2=b_o2
            )

        op = pallas.jax_op(op_name, _op)
        op.register_fake(
            lambda x, ln2_w, ln2_b, w_q, b_q, k, v, gamma_scale, w_o2, b_o2: (
                x.new_empty(x.shape)
            )
        )
        return op

    if has_b_q and not has_b_o2:

        def _op(
            x: jax.Array,
            ln2_w: jax.Array,
            ln2_b: jax.Array,
            w_q: jax.Array,
            b_q: jax.Array,
            k: jax.Array,
            v: jax.Array,
            gamma_scale: jax.Array,
            w_o2: jax.Array,
        ) -> jax.Array:
            return _run(
                x, ln2_w, ln2_b, w_q, k, v, gamma_scale, w_o2, b_q=b_q, b_o2=None
            )

        op = pallas.jax_op(op_name, _op)
        op.register_fake(
            lambda x, ln2_w, ln2_b, w_q, b_q, k, v, gamma_scale, w_o2: x.new_empty(
                x.shape
            )
        )
        return op

    if not has_b_q and has_b_o2:

        def _op(
            x: jax.Array,
            ln2_w: jax.Array,
            ln2_b: jax.Array,
            w_q: jax.Array,
            k: jax.Array,
            v: jax.Array,
            gamma_scale: jax.Array,
            w_o2: jax.Array,
            b_o2: jax.Array,
        ) -> jax.Array:
            return _run(
                x, ln2_w, ln2_b, w_q, k, v, gamma_scale, w_o2, b_q=None, b_o2=b_o2
            )

        op = pallas.jax_op(op_name, _op)
        op.register_fake(
            lambda x, ln2_w, ln2_b, w_q, k, v, gamma_scale, w_o2, b_o2: x.new_empty(
                x.shape
            )
        )
        return op

    def _op(
        x: jax.Array,
        ln2_w: jax.Array,
        ln2_b: jax.Array,
        w_q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        gamma_scale: jax.Array,
        w_o2: jax.Array,
    ) -> jax.Array:
        return _run(x, ln2_w, ln2_b, w_q, k, v, gamma_scale, w_o2, b_q=None, b_o2=None)

    op = pallas.jax_op(op_name, _op)
    op.register_fake(
        lambda x, ln2_w, ln2_b, w_q, k, v, gamma_scale, w_o2: x.new_empty(x.shape)
    )
    return op


def _unwrap_linear(mod: Any) -> Any:
    if mod is None:
        return None
    if not hasattr(mod, "weight") and not hasattr(mod, _KN_PACKED_2D_ATTR):
        try:
            if len(mod) > 0:
                return mod[0]
        except (TypeError, IndexError) as exc:
            logger.debug("Skipping container unwrap on %r: %s", mod, exc)
    return mod


def _resolve_linear_kn_and_bias(
    linear: Any,
    *,
    expected_in: int,
    expected_out: int,
) -> tuple[torch.Tensor, torch.Tensor | None, bool] | None:
    """Resolve ``(weight, bias, weights_kn)`` across ``NK`` and ``KN`` weights."""
    linear = _unwrap_linear(linear)
    if linear is None:
        return None
    if getattr(linear, "tp_size", 1) != 1:
        return None
    if getattr(linear, "return_bias", False):
        return None

    bias = getattr(linear, "bias", None)
    if bias is not None and (
        not isinstance(bias, torch.Tensor)
        or bias.ndim != 1
        or bias.shape[0] != expected_out
    ):
        return None

    cached = getattr(linear, _KN_PACKED_2D_ATTR, None)
    w = getattr(linear, "weight", None)
    if (
        isinstance(cached, tuple)
        and len(cached) >= 2
        and cached[0] is w
        and (len(cached) < 3 or cached[2] == wan_kn_tile_pack._safe_tensor_version(w))
        and isinstance(cached[1], torch.Tensor)
        and cached[1].shape == (expected_in, expected_out)
        and cached[1].dtype == torch.bfloat16
    ):
        return cached[1], bias, True

    if (
        not isinstance(w, torch.Tensor)
        or w.ndim != 2
        or w.numel() == 0
        or w.dtype != torch.bfloat16
        or w.device.type != "tpu"
    ):
        return None

    try:
        from vllm_torchtpu.layers.adapter.linear_common import (
            KEEP_VLLM_LAYOUT_ATTR,
            WEIGHT_FLIPPED_ATTR,
        )

        keep_vllm_layout = bool(getattr(linear, KEEP_VLLM_LAYOUT_ATTR, False))
        is_flipped = bool(
            getattr(linear, WEIGHT_FLIPPED_ATTR, False) and not keep_vllm_layout
        )
    except ImportError:
        keep_vllm_layout = False
        is_flipped = False

    if is_flipped:
        if w.shape != (expected_in, expected_out):
            return None
        return w, bias, True

    if w.shape != (expected_out, expected_in):
        return None

    qm = getattr(linear, "quant_method", None)
    kn_eligible = not keep_vllm_layout and (
        qm is None or "Unquantized" in qm.__class__.__name__
    )

    # Trigger lazy (K,N) packing only when Track B2/B3 already wrapped linear.forward
    # OR when VLLM_OMNI_TPU_WAN_MK_CROSS_ATTN_PACK_KN=1 is explicitly enabled.
    already_wrapped = bool(getattr(linear.forward, _KN_WRAP_FLAG, False))
    if kn_eligible and (already_wrapped or _pack_kn_requested()):
        global _LOGGED_PACK_KN_FAILURE
        try:
            replace = (
                _replace_weights_requested()
                if _pack_kn_requested()
                else already_wrapped
            )
            wan_kn_tile_pack.wrap_kn_2d_linear(
                linear, env_name=WAN_MK_CROSS_ATTN_PACK_KN_ENV
            )
            w_kn = wan_kn_tile_pack.packed_kn_2d(linear, replace=replace)
            if (
                isinstance(w_kn, torch.Tensor)
                and w_kn.shape == (expected_in, expected_out)
                and w_kn.dtype == torch.bfloat16
            ):
                return w_kn, bias, True
        except Exception as exc:
            if not _LOGGED_PACK_KN_FAILURE:
                _LOGGED_PACK_KN_FAILURE = True
                logger.warning("Skipping lazy KN pack for %r: %s", linear, exc)
            else:
                logger.debug("Skipping lazy KN pack for %r: %s", linear, exc)

    return w, bias, False


def _uses_tpu_flash_backend(backend_pref: Any) -> bool:
    from vllm_omni_torchtpu.attention import uses_tpu_flash_diffusion_backend

    return bool(uses_tpu_flash_diffusion_backend(backend_pref))


def _is_attn2_backend_supported(attn2: Any, attn_metadata: Any) -> bool:
    if getattr(attn2, "add_k_proj", None) is not None:
        return False
    dropout = getattr(attn2, "dropout", None)
    if getattr(dropout, "p", 0.0) != 0.0:
        return False
    norm_q = getattr(attn2, "norm_q", None)
    if (
        norm_q is None
        or norm_q.__class__.__name__ == "DistributedRMSNorm"
        or not isinstance(getattr(norm_q, "weight", None), torch.Tensor)
        or not hasattr(norm_q, "variance_epsilon")
    ):
        return False
    num_heads = getattr(attn2, "num_heads", 0)
    head_dim = getattr(attn2, "head_dim", 0)
    if (
        not isinstance(num_heads, int)
        or not isinstance(head_dim, int)
        or num_heads <= 0
        or head_dim <= 0
        or norm_q.weight.shape != (num_heads * head_dim,)
    ):
        return False
    attn_layer = getattr(attn2, "attn", None)
    if attn_layer is None:
        return False
    if (
        getattr(attn_layer, "causal", False)
        or getattr(attn_layer, "use_ring", False)
        or getattr(attn_layer, "_has_custom_attention", False)
        or getattr(attn_layer, "_cross_head_limitation", None) is not None
        or getattr(attn_layer, "_cross_mask_limitation", None) is not None
    ):
        return False
    attn_impl = getattr(attn_layer, "attention", None)
    if attn_impl is not None:
        from vllm_omni_torchtpu.attention import TpuFlashAttentionImpl

        if not isinstance(attn_impl, TpuFlashAttentionImpl):
            return False
    if not _uses_tpu_flash_backend(getattr(attn_layer, "backend_pref", None)):
        return False
    is_paged = getattr(attn_layer, "is_paged_kv_active", None)
    if callable(is_paged) and is_paged():
        return False
    if getattr(attn_layer, "_kv_cache_dtype", None) not in (None, "float"):
        return False
    if attn_metadata is not None:
        for attr in (
            "attn_mask",
            "joint_attn_mask",
            "joint_query",
            "joint_key",
            "joint_value",
            "full_attn_spans",
            "query_ranges",
            "video_layout",
            "packed_padding",
        ):
            if getattr(attn_metadata, attr, None) is not None:
                return False
    return True


def _resolve_cross_kv(
    attn2: Any,
    encoder_hidden_states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, bool] | None:
    """Resolve ``(k, v, kv_head_major)`` from cross-KV cache or compute inline."""
    try:
        from vllm_omni_torchtpu import wan_cross_kv_cache as kv_cache_mod

        ctx = getattr(kv_cache_mod._ACTIVE_STATE, "current", None)
        if ctx is not None and encoder_hidden_states is ctx.embedded_text:
            kv_hm_map = getattr(ctx, "kv_hm_by_attn", None)
            if kv_hm_map is not None:
                kv_hm = kv_hm_map.get(id(attn2))
                if kv_hm is not None:
                    return kv_hm[0], kv_hm[1], True
            kv_map = getattr(ctx, "kv_by_attn", None)
            if kv_map is not None:
                kv = kv_map.get(id(attn2))
                if kv is not None:
                    return kv[0], kv[1], False
    except ImportError:
        pass

    if (
        not isinstance(encoder_hidden_states, torch.Tensor)
        or encoder_hidden_states.device.type != "tpu"
        or encoder_hidden_states.dtype != torch.bfloat16
        or encoder_hidden_states.ndim != 3
        or getattr(getattr(attn2, "to_k", None), "return_bias", False)
        or getattr(getattr(attn2, "to_v", None), "return_bias", False)
    ):
        return None
    k = attn2.to_k(encoder_hidden_states)
    v = attn2.to_v(encoder_hidden_states)
    k = attn2.norm_k(k)
    k = k.unflatten(2, (attn2.num_heads, attn2.head_dim))
    v = v.unflatten(2, (attn2.num_heads, attn2.head_dim))
    return k, v, False


_PENDING_LN2_STATS_ATTR = "_tpu_pending_ln2_stats"


def _set_pending_ln2_stats(
    block: Any,
    x: torch.Tensor,
    mean: torch.Tensor,
    inv_std: torch.Tensor,
) -> None:
    """Stash precomputed LN2 ``(mean, inv_std)`` for ``x`` on ``block``."""
    setattr(block, _PENDING_LN2_STATS_ATTR, (x, mean, inv_std))


def _clear_pending_ln2_stats(block: Any) -> None:
    """Drop any stashed LN2 stats ref on ``block`` immediately."""
    if hasattr(block, _PENDING_LN2_STATS_ATTR):
        delattr(block, _PENDING_LN2_STATS_ATTR)


def _pop_pending_ln2_stats(
    block: Any, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Pop and validate precomputed LN2 ``(mean, inv_std)`` for ``x``."""
    stashed = getattr(block, _PENDING_LN2_STATS_ATTR, None)
    if stashed is None:
        return None
    _clear_pending_ln2_stats(block)
    if not isinstance(stashed, tuple) or len(stashed) != 3:
        return None
    ref_x, mean, inv_std = stashed
    if ref_x is not x:
        return None
    batch, q_len, _ = x.shape
    if (
        not isinstance(mean, torch.Tensor)
        or not isinstance(inv_std, torch.Tensor)
        or mean.device.type != "tpu"
        or inv_std.device.type != "tpu"
        or mean.dtype != torch.float32
        or inv_std.dtype != torch.float32
        or mean.shape != (batch, q_len, 1)
        or inv_std.shape != (batch, q_len, 1)
    ):
        return None
    return mean, inv_std


def maybe_run_wan_cross_attn_subblock(
    block: Any,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    attn_metadata: Any = None,
) -> torch.Tensor | None:
    """Run ``hidden_states + attn2(norm2(hidden_states))`` in one ``jax_op``."""
    pre_ln2_stats = _pop_pending_ln2_stats(block, hidden_states)
    if (
        not isinstance(hidden_states, torch.Tensor)
        or hidden_states.device.type != "tpu"
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.ndim != 3
        or torch.compiler.is_compiling()
    ):
        return None

    norm2 = getattr(block, "norm2", None)
    attn2 = getattr(block, "attn2", None)
    if norm2 is None or attn2 is None:
        return None
    ln2_w = getattr(norm2, "weight", None)
    ln2_b = getattr(norm2, "bias", None)
    dim = int(hidden_states.shape[2])
    if (
        not getattr(norm2, "elementwise_affine", False)
        or not isinstance(ln2_w, torch.Tensor)
        or not isinstance(ln2_b, torch.Tensor)
        or not hasattr(norm2, "eps")
        or ln2_w.device.type != "tpu"
        or ln2_b.device.type != "tpu"
        or ln2_w.shape != (dim,)
        or ln2_b.shape != (dim,)
    ):
        return None

    if not _is_attn2_backend_supported(attn2, attn_metadata):
        return None

    inner_dim = int(attn2.num_heads) * int(attn2.head_dim)
    qb = _resolve_linear_kn_and_bias(
        getattr(attn2, "to_q", None), expected_in=dim, expected_out=inner_dim
    )
    ob = _resolve_linear_kn_and_bias(
        getattr(attn2, "to_out", None), expected_in=inner_dim, expected_out=dim
    )
    if qb is None or ob is None:
        return None
    w_q, b_q, q_kn = qb
    w_o2, b_o2, o2_kn = ob

    kv_resolved = _resolve_cross_kv(attn2, encoder_hidden_states)
    if kv_resolved is None:
        return None
    k, v, kv_head_major = kv_resolved
    if (
        k.device.type != "tpu"
        or v.device.type != "tpu"
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
        or k.ndim != 4
        or v.shape != k.shape
    ):
        return None

    batch, q_len, _ = hidden_states.shape
    if kv_head_major:
        batch_kv, num_kv_heads, kv_len, head_dim = k.shape
    else:
        batch_kv, kv_len, num_kv_heads, head_dim = k.shape
    if batch_kv not in (1, batch) or head_dim != attn2.head_dim:
        return None
    padded_q_len = _pad_q_len(q_len)
    if padded_q_len is None or not supports_fused_cross_attn_shapes(
        padded_q_len, kv_len, attn2.num_heads, num_kv_heads, head_dim
    ):
        return None

    ln2_mode = _resolve_ln2_mode()
    if ln2_mode == "pallas" and (dim % 128 != 0 or jax.default_backend() != "tpu"):
        ln2_mode = "jax"

    softmax_scale = float(
        getattr(attn2.attn, "softmax_scale", 1.0 / math.sqrt(attn2.head_dim))
    )
    gamma_scale = attn2.norm_q.weight.to(torch.float32) * (softmax_scale * LOG2_E)
    op_kwargs: dict[str, Any] = {
        "q_kn": q_kn,
        "o2_kn": o2_kn,
        "has_b_q": b_q is not None,
        "has_b_o2": b_o2 is not None,
        "kv_head_major": kv_head_major,
        "ln2_mode": ln2_mode,
        "ln_eps_bits": _float_bits(float(norm2.eps)),
        "q_eps_bits": _float_bits(float(attn2.norm_q.variance_epsilon)),
    }
    if pre_ln2_stats is not None:
        op_kwargs["has_ln2_stats"] = True
    op = _cross_attn_subblock_op(**op_kwargs)

    args: list[Any] = [hidden_states, ln2_w, ln2_b, w_q]
    if b_q is not None:
        args.append(b_q)
    args.extend([k, v, gamma_scale, w_o2])
    if b_o2 is not None:
        args.append(b_o2)
    if pre_ln2_stats is not None:
        args.extend(pre_ln2_stats)
    return op(*args)


class _PendingCrossAttn:
    """``attn2(norm2(x))`` deferred until ``x + pending`` triggers fused subblock."""

    def __init__(self, run: Any, x: torch.Tensor) -> None:
        self._run = run
        self._x = x

    def __radd__(self, lhs: torch.Tensor) -> torch.Tensor:
        if lhs is not self._x:
            raise RuntimeError(
                f"{WAN_MK_CROSS_ATTN_ENV}: expected `hidden + attn2(norm2(hidden))`; "
                f"unset {WAN_MK_CROSS_ATTN_ENV} for this model."
            )
        return self._run(lhs)


def _install_subblock(block: Any) -> None:
    if getattr(block, _INSTALLED, False):
        return
    norm2 = getattr(block, "norm2", None)
    attn2 = getattr(block, "attn2", None)
    if norm2 is None or attn2 is None:
        setattr(block, _INSTALLED, True)
        return

    orig_norm2 = getattr(
        norm2,
        "_tpu_orig_fused_ln_forward",
        getattr(norm2, "_tpu_orig_norm_adaln_forward", norm2.forward),
    )
    orig_attn2 = attn2.forward
    pending: dict[str, Any] = {}

    def _eligible(x: Any) -> bool:
        return (
            isinstance(x, torch.Tensor)
            and x.device.type == "tpu"
            and x.dtype == torch.bfloat16
            and x.ndim == 3
            and not torch.compiler.is_compiling()
        )

    def _norm2_forward(x: torch.Tensor) -> torch.Tensor:
        if not _eligible(x):
            pending.pop("x", None)
            return orig_norm2(x)
        pending["x"] = x
        return x

    def _attn2_forward(
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attn_metadata: Any = None,
    ) -> Any:
        raw_x = pending.pop("x", None)
        if hidden_states is not raw_x:
            return orig_attn2(hidden_states, encoder_hidden_states, attn_metadata)

        # Probe eligibility before deferring residual add so unsupported inputs
        # evaluate orig_norm2 + orig_attn2 cleanly without changing control flow.
        probe_out = maybe_run_wan_cross_attn_subblock(
            block, raw_x, encoder_hidden_states, attn_metadata
        )
        if probe_out is not None:
            # _PendingCrossAttn resolves `raw_x + attn2(norm2(raw_x))` once.
            return _PendingCrossAttn(lambda _lhs, res=probe_out: res, raw_x)
        normed = orig_norm2(raw_x).type_as(raw_x)
        return orig_attn2(normed, encoder_hidden_states, attn_metadata)

    for flag in _FOREIGN_NORM2_FLAGS:
        setattr(_norm2_forward, flag, True)
    norm2._tpu_orig_mk_cross_attn_forward = orig_norm2
    attn2._tpu_orig_mk_cross_attn_forward = orig_attn2
    norm2.forward = _norm2_forward
    attn2.forward = _attn2_forward
    setattr(block, _INSTALLED, True)


def patch_wan_cross_attn_subblock() -> None:
    """Install opt-in Track E2 single-``jax_op`` cross-attention sub-block."""
    if not wan_mk_cross_attn_enabled():
        return
    ln2_mode = _resolve_ln2_mode()

    if (
        env_bool("VLLM_OMNI_TPU_WAN_MK_XATTN_CHAIN", False)()
        or env_bool("VLLM_OMNI_TPU_WAN_MK_TO_OUT_RES2", False)()
    ):
        logger.warning(
            "Skipping %s because Track D cross-attn hook is active.",
            WAN_MK_CROSS_ATTN_ENV,
        )
        return

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    if getattr(WanTransformerBlock.forward, _PATCHED, False):
        return

    orig_block_forward = WanTransformerBlock.forward

    @functools.wraps(orig_block_forward)
    def _mk_cross_attn_block_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        _install_subblock(self)
        return orig_block_forward(self, *args, **kwargs)

    setattr(_mk_cross_attn_block_forward, _PATCHED, True)
    WanTransformerBlock._tpu_orig_mk_cross_attn_block_forward = orig_block_forward  # type: ignore[attr-defined]
    WanTransformerBlock.forward = _mk_cross_attn_block_forward  # type: ignore[method-assign]
    logger.info(
        "Applied TPU patch: %s (cross-attn subblock, ln2_mode=%s, pack_kn=%s, "
        "replace_weights=%s).",
        WAN_MK_CROSS_ATTN_ENV,
        ln2_mode,
        _pack_kn_requested(),
        _replace_weights_requested(),
    )
