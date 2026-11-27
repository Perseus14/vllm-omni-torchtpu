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
"""BHSD-native fused 2D (outer, ring, uly) Ulysses + Ring self-attention on TPU.

Opt-in with ``VLLM_OMNI_TPU_RING_ULYSSES_BHSD=1`` (default OFF -> exact
baseline parity).

When enabled for ``ring_degree > 1`` Wan2.2 self-attention, replaces the
separate PyTorch Ulysses all-to-alls + BSHD<->BHSD ``swapaxes`` glue around
``tpu_ring_flash_attention`` with a single ``pallas.jax_op`` over the 3D
``(batch, ring, uly)`` mesh:

1. Accepts ``q`` and ``k`` either directly in head-major ``(1, H, S_local, D)``
   (from ``VLLM_OMNI_TPU_WAN_QKNORM_BHSD=1``, zero transpose) or BSHD fallback
   ``(1, S_local, H, D)`` / ``(S_local, H * D)``, plus ``qkv`` ``(1, S_local,
   3 * H * D)`` (slicing V inside the JAX op so XLA fuses the slice).
2. Keeps ``D`` (128 lanes) as the minor axis throughout:
   ``jax.lax.all_to_all(..., "uly", split_axis=0, concat_axis=1, tiled=True)``
   turns ``(H, S_local, D)`` into ``(H / U, U * S_local, D)``.
3. Runs ``ring_flash_attention_bhsd`` directly in BHSD (no ``swapaxes`` in or
   out), supporting fixed-m ``_accumulate_scan`` / hybrid ``_lse_scan``,
   ``qk_prescaled=True``, and symmetric per-ring-shard ``kv_seq_len`` padding
   (F5b ``37,800`` on ``37,888``).
4. Reverses Ulysses via ``jax.lax.all_to_all(out, "uly", split_axis=1,
   concat_axis=0, tiled=True)`` (still keeping ``D = 128`` minor, never
   splitting across the lane axis) and emits ``(1, S_local, H * D)`` for
   ``to_out``.
"""

from __future__ import annotations

import functools
import math
import os
from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from jax import lax
from jax.sharding import PartitionSpec
from torch_tpu._internal import pallas
from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
    can_use_uly_split_residual,
    residual_flash_attention_bhsd,
    residual_flash_attention_uly_split_bhsd,
)
from vllm_omni_torchtpu.kernels.diffusion_attention.ring_attention import (
    RING_ULYSSES_FUSE_FINAL_NORM_ENV,
    RING_V_MAX_BOUND,
    ring_fixed_m_enabled,
    ring_flash_attention_bhsd,
    ring_flash_attention_uly_split_bhsd,
    ring_ulysses_fuse_final_norm_enabled,
)

logger = init_logger(__name__)

RING_ULYSSES_BHSD_ENV = "VLLM_OMNI_TPU_RING_ULYSSES_BHSD"
RING_OUTPUT_SLICE_A2A_ENV = "VLLM_OMNI_TPU_RING_OUTPUT_SLICE_A2A"
RING_ULYSSES_NATIVE_SPLIT_ENV = "VLLM_OMNI_TPU_RING_ULYSSES_NATIVE_SPLIT"
_PATCHED = "_tpu_ring_ulysses_bhsd_patched"


def ring_ulysses_bhsd_enabled() -> bool:
    return os.environ.get(RING_ULYSSES_BHSD_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def ring_output_slice_a2a_enabled() -> bool:
    return os.environ.get(RING_OUTPUT_SLICE_A2A_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def ring_ulysses_native_split_enabled() -> bool:
    return os.environ.get(RING_ULYSSES_NATIVE_SPLIT_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _ring_ulysses_attention_body(
    q: jax.Array,
    k: jax.Array,
    qkv: jax.Array,
    *,
    heads: int,
    head_dim: int,
    scale: float,
    ring_axis: str = "ring",
    uly_axis: str = "uly",
    qk_head_major: bool = True,
    v_head_major: bool = False,
    qk_prescaled: bool = False,
    kv_seq_len: int | None = None,
    use_fixed_m: bool | None = None,
    output_slice_a2a: bool | None = None,
    precomputed_stats: jax.Array | None = None,
    qkv_already_uly_exchanged: bool = False,
    native_uly_split: bool | None = None,
    fuse_final_norm: bool | None = None,
    residual_fn: Callable[..., tuple[jax.Array, jax.Array, jax.Array]] = (
        residual_flash_attention_bhsd
    ),
    uly_split_residual_fn: Callable[..., tuple[jax.Array, jax.Array, jax.Array]] = (
        residual_flash_attention_uly_split_bhsd
    ),
) -> jax.Array:
    """One device's fused Ulysses + Ring self-attention inside ``shard_map``.

    Args:
        q, k: ``(H, S_local, D)`` when ``qk_head_major=True``, else
            ``(S_local, H, D)``.
        qkv: ``(H, S_local, D)`` pre-transposed V when ``v_head_major=True``,
            else ``(S_local, 3 * H * D)`` QKV (V is its last third).
        heads: Total number of attention heads before Ulysses split.
        head_dim: Per-head dimension (``D``).
        scale: Attention softmax scale (unused inside kernel when
            ``qk_prescaled=True``).
        ring_axis: Mesh axis for ring K/V rotation.
        uly_axis: Mesh axis for Ulysses head/sequence all-to-all.
        qk_head_major: Whether ``q`` and ``k`` are already ``(H, S_local, D)``.
        v_head_major: Whether ``qkv`` is already head-major V ``(H, S_local, D)``.
        qk_prescaled: Whether ``q`` already carries ``scale * log2(e)``.
        kv_seq_len: Optional real per-ring-shard KV length under symmetric
            per-ring-shard padding (e.g. ``37800`` on ``37888``).
        use_fixed_m: Optional override forwarded to ``ring_flash_attention_bhsd``.
        residual_fn: Residual attention implementation (injectable for CPU tests).

    Returns:
        Attention output ``(S_local, H * D)`` in ``q.dtype``.
    """
    inner = heads * head_dim
    uly_size = lax.axis_size(uly_axis)

    if qk_head_major:
        qh = q
        kh = k
    else:
        qh = q.transpose(1, 0, 2)
        kh = k.transpose(1, 0, 2)

    if v_head_major:
        s_local = qkv.shape[1]
        v_for_check = qkv
        vh = qkv
    else:
        s_local = qkv.shape[0]
        v_for_check = qkv[:, 2 * inner : 3 * inner]
        vh = v_for_check.reshape(s_local, heads, head_dim).transpose(1, 0, 2)

    # When unpadded (kv_seq_len is None) and no precomputed_stats were supplied,
    # compute the cross-(ring, uly) |V| safety verdict pre-all_to_all. Avoid
    # lax.axis_index here: TorchTPU's pallas.jax_op SPMD partitioner rejects
    # stablehlo.partition_id, so padded runs compute masked v_ok post-all_to_all
    # inside ring_fixed_m_operands (or consume precomputed_stats directly).
    precomputed_v_ok: jax.Array | None = None
    if kv_seq_len is None and precomputed_stats is None:
        v_max_local = jnp.max(jnp.abs(v_for_check)).astype(jnp.float32)
        v_max_global = lax.pmax(v_max_local, axis_name=(ring_axis, uly_axis))
        precomputed_v_ok = v_max_global <= RING_V_MAX_BOUND

    eff_fixed_m = ring_fixed_m_enabled() if use_fixed_m is None else bool(use_fixed_m)
    eff_native_split = (
        ring_ulysses_native_split_enabled()
        if native_uly_split is None
        else bool(native_uly_split)
    )
    use_native_split = (
        eff_native_split
        and eff_fixed_m
        and uly_size > 1
        and (
            uly_split_residual_fn is not residual_flash_attention_uly_split_bhsd
            or can_use_uly_split_residual(s_local, kv_seq_len, uly_size, head_dim)
        )
    )

    if qkv_already_uly_exchanged and not use_native_split:
        raise ValueError(
            "qkv_already_uly_exchanged=True requires use_native_split=True"
        )

    if use_native_split:
        # Exchange along major axis 0 without transposing (U, H/U, S_local, D) ->
        # (H/U, U, S_local, D), eliminating SC.5/4/3 on Q/K/V and emitting
        # (U*H/U, D, S_local) directly for reverse all_to_all (zero stack/pad).
        if qkv_already_uly_exchanged:
            if not (qk_head_major and v_head_major):
                raise ValueError(
                    "qkv_already_uly_exchanged=True requires head-major Q, K, and V"
                )
            q_u, k_u, v_u = qh, kh, vh
        else:
            q_u = lax.all_to_all(qh, uly_axis, split_axis=0, concat_axis=0, tiled=True)
            k_u = lax.all_to_all(kh, uly_axis, split_axis=0, concat_axis=0, tiled=True)
            v_u = lax.all_to_all(vh, uly_axis, split_axis=0, concat_axis=0, tiled=True)

        from vllm_omni_torchtpu.kernels.megakernels import attn_v3 as _attn_v3
        from vllm_omni_torchtpu.kernels.megakernels import attn_v4 as _attn_v4

        can_mk_persistent = (
            uly_split_residual_fn is residual_flash_attention_uly_split_bhsd
            and lax.axis_size(ring_axis) == 2
        )
        if (
            can_mk_persistent
            and _attn_v4.attn_v4_enabled()
            and _attn_v4.attn_v4_rev_d2d_enabled()
            and uly_size == 2
        ):
            out_ring = _attn_v4.ring_flash_attention_uly_split_v4(
                q_u[None],
                k_u[None],
                v_u[None],
                uly_size=uly_size,
                ring_axis=ring_axis,
                uly_axis=uly_axis,
                scale=scale,
                kv_seq_len=kv_seq_len,
                qk_prescaled=qk_prescaled,
                v_ok=precomputed_v_ok,
                precomputed_stats=(
                    precomputed_stats[None] if precomputed_stats is not None else None
                ),
                precomputed_stats_already_uly_exchanged=qkv_already_uly_exchanged,
                fuse_final_norm=fuse_final_norm,
                rev_d2d=True,
            )[0]
            if _attn_v4.attn_v4_rev_d2d_t_enabled():
                return out_ring.transpose(1, 0, 2).reshape(s_local, inner)
            return (
                out_ring.reshape(uly_size, heads // uly_size, head_dim, s_local)
                .transpose(3, 0, 1, 2)
                .reshape(s_local, inner)
            )

        if (
            can_mk_persistent
            and not _attn_v4.attn_v4_enabled()
            and _attn_v3.attn_v3_enabled()
            and _attn_v3.attn_v3_rev_d2d_enabled()
            and _attn_v3._env_flag(_attn_v3.ATTN_V3_PERSISTENT_ENV, False)
            and _attn_v3._env_flag("VLLM_OMNI_TPU_ATTN_V3_DB_Q_OUT", True)
            and uly_size == 2
            and os.environ.get("VLLM_OMNI_TPU_ATTN_V3_HYBRID", "0") != "1"
            and os.environ.get("VLLM_OMNI_TPU_ATTN_V3_PERSISTENT_ONLINE", "0") != "1"
        ):
            out_ring = _attn_v3.ring_flash_attention_uly_split_v3(
                q_u[None],
                k_u[None],
                v_u[None],
                uly_size=uly_size,
                ring_axis=ring_axis,
                uly_axis=uly_axis,
                scale=scale,
                kv_seq_len=kv_seq_len,
                qk_prescaled=qk_prescaled,
                v_ok=precomputed_v_ok,
                precomputed_stats=(
                    precomputed_stats[None] if precomputed_stats is not None else None
                ),
                precomputed_stats_already_uly_exchanged=qkv_already_uly_exchanged,
                fuse_final_norm=fuse_final_norm,
                rev_d2d=True,
            )[0]
            if _attn_v3.attn_v3_rev_d2d_t_enabled():
                return out_ring.transpose(1, 0, 2).reshape(s_local, inner)
            return (
                out_ring.reshape(uly_size, heads // uly_size, head_dim, s_local)
                .transpose(3, 0, 1, 2)
                .reshape(s_local, inner)
            )

        out_ring = ring_flash_attention_uly_split_bhsd(
            q_u[None],
            k_u[None],
            v_u[None],
            uly_size=uly_size,
            ring_axis=ring_axis,
            uly_axis=uly_axis,
            scale=scale,
            kv_seq_len=kv_seq_len,
            qk_prescaled=qk_prescaled,
            v_ok=precomputed_v_ok,
            precomputed_stats=(
                precomputed_stats[None] if precomputed_stats is not None else None
            ),
            precomputed_stats_already_uly_exchanged=qkv_already_uly_exchanged,
            fuse_final_norm=fuse_final_norm,
            residual_fn=uly_split_residual_fn,
        )[0]
        out_u = lax.all_to_all(
            out_ring.reshape(uly_size, heads // uly_size, head_dim, s_local),
            uly_axis,
            split_axis=0,
            concat_axis=0,
            tiled=True,
        )
        return out_u.transpose(3, 0, 1, 2).reshape(s_local, inner)

    if uly_size > 1:

        def _seq_gather(x: jax.Array) -> jax.Array:
            # (H, S_local, D) -> (H / U, U * S_local, D), keeping D minor.
            return lax.all_to_all(x, uly_axis, split_axis=0, concat_axis=1, tiled=True)

        qh = _seq_gather(qh)
        kh = _seq_gather(kh)
        vh = _seq_gather(vh)

    eff_slice_a2a = (
        ring_output_slice_a2a_enabled() and s_local % 128 == 0
        if output_slice_a2a is None
        else bool(output_slice_a2a)
    )
    use_slice_a2a = uly_size > 1 and eff_slice_a2a

    out_ring = ring_flash_attention_bhsd(
        qh[None],
        kh[None],
        vh[None],
        ring_axis=ring_axis,
        uly_axis=uly_axis,
        scale=scale,
        kv_seq_len=kv_seq_len,
        use_fixed_m=use_fixed_m,
        qk_prescaled=qk_prescaled,
        v_ok=precomputed_v_ok,
        precomputed_stats=(
            precomputed_stats[None] if precomputed_stats is not None else None
        ),
        output_uly_split=uly_size if use_slice_a2a else 1,
        residual_fn=residual_fn,
    )

    if use_slice_a2a:
        # out_ring has shape (U, 1, H / U, S_local, D) with S_local minor and
        # D=128 2nd-minor; exchanging along major axis 0 keeps T(8,128) intact
        # and avoids HA109 dim[0]=H/U sublane padding and SC transposes.
        out_u = lax.all_to_all(
            out_ring[:, 0], uly_axis, split_axis=0, concat_axis=0, tiled=True
        )
        return out_u.transpose(2, 0, 1, 3).reshape(s_local, inner)

    out_seq = out_ring[0]
    if uly_size > 1:
        # (H / U, U * S_local, D) -> (H, S_local, D), keeping D=128 minor.
        out_h = lax.all_to_all(
            out_seq, uly_axis, split_axis=1, concat_axis=0, tiled=True
        )
    else:
        out_h = out_seq

    return out_h.transpose(1, 0, 2).reshape(s_local, inner)


@functools.cache
def _ring_ulysses_attention_op(
    outer_size: int,
    ring_size: int,
    uly_size: int,
    heads: int,
    head_dim: int,
    qk_head_major: bool,
    qk_prescaled: bool,
    kv_seq_len: int | None,
    v_head_major: bool = False,
    output_slice_a2a: bool = False,
    has_precomputed_stats: bool = False,
    qkv_already_uly_exchanged: bool = False,
    native_uly_split: bool = False,
    fuse_final_norm: bool = False,
) -> Any:
    """Builds the fused 2D (outer, ring, uly) Ulysses + Ring torch custom op."""
    if native_uly_split:
        if fuse_final_norm:
            logger.info(
                "Enabled %s + %s for wan_ring_ulysses_bhsd (uly=%d).",
                RING_ULYSSES_NATIVE_SPLIT_ENV,
                RING_ULYSSES_FUSE_FINAL_NORM_ENV,
                uly_size,
            )
        else:
            logger.info(
                "Enabled %s for wan_ring_ulysses_bhsd (uly=%d).",
                RING_ULYSSES_NATIVE_SPLIT_ENV,
                uly_size,
            )
    elif output_slice_a2a:
        logger.info(
            "Enabled %s for wan_ring_ulysses_bhsd (uly=%d).",
            RING_OUTPUT_SLICE_A2A_ENV,
            uly_size,
        )
    mesh = cast(Any, torch).tpu.pallas.get_pallas_mesh(
        axis_names=("batch", "ring", "uly"),
        mesh_shape=(outer_size, ring_size, uly_size),
    )
    spec_qk = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_2d = PartitionSpec("batch", "ring", "uly", None, None)
    spec_v = spec_qk if v_head_major else spec_2d

    v_tag = "_vhm" if v_head_major else ""
    sa_tag = "_us" if native_uly_split else ("_sa" if output_slice_a2a else "")
    fn_tag = "_fn" if (native_uly_split and fuse_final_norm) else ""
    st_tag = "_st" if has_precomputed_stats else ""
    qx_tag = "_qx" if qkv_already_uly_exchanged else ""
    if os.environ.get("VLLM_OMNI_TPU_ATTN_V4", "0") == "1":
        attn_tag = "_v4"
    elif os.environ.get("VLLM_OMNI_TPU_ATTN_V3", "0") == "1":
        attn_tag = "_v3"
    else:
        attn_tag = ""
    op_name = (
        f"pallas::wan_ring_ulysses_bhsd_{outer_size}_{ring_size}_{uly_size}"
        f"_{heads}_{head_dim}_{'hm' if qk_head_major else 'sm'}"
        f"_{'ps' if qk_prescaled else 'ns'}_{kv_seq_len or 0}"
        f"{v_tag}{sa_tag}{fn_tag}{st_tag}{qx_tag}{attn_tag}"
    )

    if has_precomputed_stats:

        def _body_stats(
            q: jax.Array,
            k: jax.Array,
            qkv: jax.Array,
            stats: jax.Array,
            scale: float,
        ) -> jax.Array:
            out = _ring_ulysses_attention_body(
                q[0, 0, 0],
                k[0, 0, 0],
                qkv[0, 0, 0],
                heads=heads,
                head_dim=head_dim,
                scale=scale,
                ring_axis="ring",
                uly_axis="uly",
                qk_head_major=qk_head_major,
                v_head_major=v_head_major,
                qk_prescaled=qk_prescaled,
                kv_seq_len=kv_seq_len,
                output_slice_a2a=output_slice_a2a,
                precomputed_stats=stats[0, 0, 0],
                qkv_already_uly_exchanged=qkv_already_uly_exchanged,
                native_uly_split=native_uly_split,
                fuse_final_norm=fuse_final_norm,
            )
            return out[None, None, None]

        def _fn_stats(
            q: jax.Array,
            k: jax.Array,
            qkv: jax.Array,
            stats: jax.Array,
            scale: float,
        ) -> jax.Array:
            return jax.shard_map(
                functools.partial(_body_stats, scale=scale),
                mesh=mesh,
                in_specs=(spec_qk, spec_qk, spec_v, spec_2d),
                out_specs=spec_2d,
                check_vma=False,
            )(q, k, qkv, stats)

        # jax_op's stub types partition specs as tuple[tuple[str, ...], ...].
        # pyrefly: ignore[no-matching-overload]
        op = pallas.jax_op(
            op_name,
            _fn_stats,
            mesh=mesh,
            input_partition_specs=(spec_qk, spec_qk, spec_v, spec_2d, None),
            output_partition_specs=(spec_2d,),
        )
        if v_head_major:
            op.register_fake(
                lambda q, k, v, stats, scale: v.new_empty(
                    (*v.shape[:3], v.shape[4], v.shape[3] * v.shape[5])
                )
            )
        else:
            op.register_fake(
                lambda q, k, qkv, stats, scale: qkv.new_empty(
                    (*qkv.shape[:4], qkv.shape[4] // 3)
                )
            )
        return op

    def _body(q: jax.Array, k: jax.Array, qkv: jax.Array, scale: float) -> jax.Array:
        out = _ring_ulysses_attention_body(
            q[0, 0, 0],
            k[0, 0, 0],
            qkv[0, 0, 0],
            heads=heads,
            head_dim=head_dim,
            scale=scale,
            ring_axis="ring",
            uly_axis="uly",
            qk_head_major=qk_head_major,
            v_head_major=v_head_major,
            qk_prescaled=qk_prescaled,
            kv_seq_len=kv_seq_len,
            output_slice_a2a=output_slice_a2a,
            qkv_already_uly_exchanged=qkv_already_uly_exchanged,
            native_uly_split=native_uly_split,
            fuse_final_norm=fuse_final_norm,
        )
        return out[None, None, None]

    def _fn(q: jax.Array, k: jax.Array, qkv: jax.Array, scale: float) -> jax.Array:
        return jax.shard_map(
            functools.partial(_body, scale=scale),
            mesh=mesh,
            in_specs=(spec_qk, spec_qk, spec_v),
            out_specs=spec_2d,
            check_vma=False,
        )(q, k, qkv)

    # jax_op's stub types partition specs as tuple[tuple[str, ...], ...].
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        op_name,
        _fn,
        mesh=mesh,
        input_partition_specs=(spec_qk, spec_qk, spec_v, None),
        output_partition_specs=(spec_2d,),
    )
    if v_head_major:
        op.register_fake(
            lambda q, k, v, scale: v.new_empty(
                (*v.shape[:3], v.shape[4], v.shape[3] * v.shape[5])
            )
        )
    else:
        op.register_fake(
            lambda q, k, qkv, scale: qkv.new_empty((*qkv.shape[:4], qkv.shape[4] // 3))
        )
    return op


def _has_plain_ring_metadata(attn_metadata: Any) -> bool:
    if attn_metadata is None:
        return True
    if (
        getattr(attn_metadata, "attn_mask", None) is not None
        or getattr(attn_metadata, "joint_query", None) is not None
        or getattr(attn_metadata, "joint_key", None) is not None
        or getattr(attn_metadata, "joint_value", None) is not None
    ):
        return False
    extra = getattr(attn_metadata, "extra", None) or {}
    return (
        extra.get("valid_kv_length") is None
        and extra.get("gate_compress") is None
        and extra.get("kv_cache_dtype") in (None, "float")
    )


def ring_ulysses_layout(
    attn: Any,
    hidden_states: torch.Tensor,
    attn_metadata: Any = None,
) -> tuple[int, int, int] | None:
    """Returns ``(outer, ring, uly)`` when the fused 2D ring op applies."""
    if hidden_states.shape[0] != 1 or hidden_states.dtype != torch.bfloat16:
        return None
    if attn.num_kv_heads != attn.num_heads or attn.head_dim % 8 != 0:
        return None
    if not _has_plain_ring_metadata(attn_metadata):
        return None

    from vllm_omni_torchtpu.attention import (
        check_ring_rank_layout,
        uses_tpu_flash_diffusion_backend,
    )

    attn_layer = getattr(attn, "attn", None)
    if attn_layer is None or not getattr(attn_layer, "use_ring", False):
        return None
    if getattr(attn_layer, "causal", False) or getattr(
        attn_layer, "_explicit_cross_contract", False
    ):
        return None
    is_paged = getattr(attn_layer, "is_paged_kv_active", None)
    if callable(is_paged) and is_paged():
        return None
    uses_hsdp = getattr(attn_layer, "_uses_hsdp_compile_boundary", None)
    if torch.compiler.is_compiling() and callable(uses_hsdp) and uses_hsdp():
        return None

    ring_runner = getattr(attn_layer, "ring_runner", None)
    sp_group = getattr(ring_runner, "_sp_group", None)
    if ring_runner is None or sp_group is None:
        return None
    if not uses_tpu_flash_diffusion_backend(
        getattr(ring_runner, "attn_backend_pref", None)
    ):
        return None

    get_strat = getattr(attn_layer, "_get_active_parallel_strategy", None)
    if callable(get_strat):
        strategy = get_strat()
        if strategy is getattr(attn_layer, "_no_parallel_strategy", None):
            return None
        strat_name = getattr(strategy, "name", "")
        if strat_name == "ulysses":
            from vllm_omni.diffusion.forward_context import (
                get_ulysses_mode,
                is_forward_context_available,
            )

            if (
                not is_forward_context_available()
                or get_ulysses_mode(default="strict") != "strict"
                or getattr(strategy, "_scatter_idx", 2) != 2
                or getattr(strategy, "_gather_idx", 1) != 1
                or getattr(strategy, "_use_sync", False)
                or getattr(strategy, "_ulysses_a2a_permute", False)
            ):
                return None
        elif strat_name != "ring":
            return None

    ring_size = int(sp_group.ring_world_size)
    uly_size = int(sp_group.ulysses_world_size)
    if ring_size <= 1 or uly_size < 1 or attn.num_heads % uly_size != 0:
        return None
    world_size = (
        torch.distributed.get_world_size()
        if torch.distributed.is_initialized()
        else ring_size * uly_size
    )
    block = ring_size * uly_size
    if world_size % block != 0:
        return None
    check_ring_rank_layout(sp_group, ring_size, uly_size)
    return world_size // block, ring_size, uly_size


def _ring_padded_kv_seq_len(
    s_local: int, *, ring_size: int, uly_size: int
) -> int | None:
    """Real per-ring-shard KV length when symmetric per-ring-shard padding is active."""
    try:
        from vllm_omni.diffusion.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )
    except ImportError:
        return None
    if not is_forward_context_available():
        return None
    ctx = get_forward_context()
    orig_seq = getattr(ctx, "sp_original_seq_len", None)
    pad_size = getattr(ctx, "sp_padding_size", 0) or 0
    if (
        bool(getattr(ctx, "sp_ring_shard_padded", False))
        and pad_size > 0
        and orig_seq is not None
        and orig_seq % ring_size == 0
    ):
        shard_real = int(orig_seq) // ring_size
        if 0 < shard_real < s_local * uly_size:
            return shard_real
    return None


def can_use_ring_ulysses_bhsd(
    attn: Any,
    hidden_states: torch.Tensor,
    attn_metadata: Any = None,
) -> bool:
    """Whether ``VLLM_OMNI_TPU_RING_ULYSSES_BHSD=1`` is active and applies."""
    return ring_ulysses_bhsd_enabled() and (
        ring_ulysses_layout(attn, hidden_states, attn_metadata) is not None
    )


def ring_ulysses_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    qkv: torch.Tensor,
    attn: Any,
    attn_metadata: Any = None,
    *,
    qk_prescaled: bool = False,
    value_bhsd: torch.Tensor | None = None,
    precomputed_stats: torch.Tensor | None = None,
    qkv_already_uly_exchanged: bool = False,
) -> torch.Tensor:
    """Fused 2D Ulysses + Ring self-attention for one ``WanSelfAttention`` call.

    Args:
        query, key: Normalized, rotated Q and K, either head-major
            ``(1, H, S_local, D)`` or sequence-major ``(1, S_local, H, D)`` /
            ``(S_local, H * D)``.
        qkv: ``(1, S_local, 3 * H * D)`` QKV projection (V is its last third
            unless ``value_bhsd`` is provided).
        attn: ``WanSelfAttention`` module.
        attn_metadata: Optional attention metadata.
        qk_prescaled: Whether ``query`` already carries ``softmax_scale * log2(e)``.
        value_bhsd: Optional pre-transposed head-major V ``(1, H, S_local, D)``
            from ``qkv_norm_rope_bhsd``; when set, bypasses V slicing/transpose
            and lets XLA free ``qkv`` immediately.
        precomputed_stats: Optional ``(1, H, C)`` float32 local QKV statistics
            (``C >= D + 3``) computed inside ``qkv_norm_rope_bhsd``; when set,
            eliminates post-all-to-all Q/K/V HBM reduction passes.

    Returns:
        Pre-``to_out`` attention output ``(1, S_local, H * D)``.
    """
    _, s_local, width = qkv.shape
    heads, head_dim = attn.num_heads, attn.head_dim
    layout = ring_ulysses_layout(attn, qkv, attn_metadata)
    if layout is None:
        raise ValueError(
            "ring_ulysses_flash_attention: fused 2D ring path does not apply"
        )
    outer, ring_size, uly_size = layout
    head_major = (
        query.ndim == 4 and query.shape[1] == heads and query.shape[2] == s_local
    )
    v_head_major = (
        value_bhsd is not None
        and value_bhsd.ndim == 4
        and value_bhsd.shape[1] == heads
        and value_bhsd.shape[2] == s_local
        and value_bhsd.shape[3] == head_dim
    )
    if precomputed_stats is not None and (
        precomputed_stats.ndim != 3
        or precomputed_stats.shape[0] != 1
        or precomputed_stats.shape[1] != heads
        or precomputed_stats.shape[2] < head_dim + 3
    ):
        raise ValueError(
            "precomputed_stats must have shape (1, heads, C) with "
            f"C >= head_dim + 3 ({head_dim + 3}), got {tuple(precomputed_stats.shape)}"
        )
    kv_seq_len = _ring_padded_kv_seq_len(
        s_local, ring_size=ring_size, uly_size=uly_size
    )
    native_uly_split = (
        ring_ulysses_native_split_enabled()
        and ring_fixed_m_enabled()
        and uly_size > 1
        and can_use_uly_split_residual(s_local, kv_seq_len, uly_size, head_dim)
    )
    fuse_final_norm = native_uly_split and ring_ulysses_fuse_final_norm_enabled()
    output_slice_a2a = (
        ring_output_slice_a2a_enabled() and uly_size > 1 and s_local % 128 == 0
    )
    op = _ring_ulysses_attention_op(
        outer,
        ring_size,
        uly_size,
        heads,
        head_dim,
        head_major,
        qk_prescaled,
        kv_seq_len,
        v_head_major=v_head_major,
        output_slice_a2a=output_slice_a2a,
        has_precomputed_stats=precomputed_stats is not None,
        qkv_already_uly_exchanged=qkv_already_uly_exchanged and native_uly_split,
        native_uly_split=native_uly_split,
        fuse_final_norm=fuse_final_norm,
    )
    qk_shape = (
        (1, 1, 1, heads, s_local, head_dim)
        if head_major
        else (1, 1, 1, s_local, heads, head_dim)
    )
    attn_layer = attn.attn
    attn_impl = getattr(attn_layer, "attention", None)
    scale = getattr(attn_impl, "softmax_scale", None)
    if scale is None:
        scale = getattr(attn_layer, "softmax_scale", None)
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    v_arg = (
        value_bhsd.reshape(1, 1, 1, heads, s_local, head_dim)
        if v_head_major and value_bhsd is not None
        else qkv.reshape(1, 1, 1, s_local, width)
    )
    if precomputed_stats is not None:
        stats_arg = precomputed_stats.reshape(
            1, 1, 1, heads, precomputed_stats.shape[2]
        )
        out = op(
            query.reshape(qk_shape),
            key.reshape(qk_shape),
            v_arg,
            stats_arg,
            float(scale),
        )
    else:
        out = op(
            query.reshape(qk_shape),
            key.reshape(qk_shape),
            v_arg,
            float(scale),
        )
    return out.reshape(1, s_local, heads * head_dim)


def _qkv_norm_rope(
    attn: Any, hidden_states: torch.Tensor, rotary_emb: tuple
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """QKV projection + fused q/k RMSNorm + RoPE (matches ``rope.py``)."""
    from vllm_omni_torchtpu import rope as rope_mod

    _repeat_pairs = rope_mod._repeat_pairs
    op_for = getattr(rope_mod, "qk_norm_rope_op_for", None)
    qk_op = op_for(attn) if op_for is not None else rope_mod._qk_norm_rope_op()

    qkv, _ = attn.to_qkv(hidden_states)
    batch, seq, width = qkv.shape
    cos, sin = rotary_emb

    def _table(t: torch.Tensor) -> torch.Tensor:
        t = _repeat_pairs(t.reshape(t.shape[0], seq, -1))
        return t.expand(batch, seq, attn.head_dim).reshape(batch * seq, -1)

    query, key = qk_op(
        qkv.reshape(batch * seq, width),
        attn.norm_q.weight,
        attn.norm_k.weight,
        _table(cos),
        _table(sin),
        attn.norm_q.variance_epsilon,
        attn.head_dim,
    )
    return qkv, query, key


def patch_wan_ring_ulysses_bhsd() -> None:
    """Route ``WanSelfAttention`` through the fused 2D ring op when opted in."""
    if not ring_ulysses_bhsd_enabled():
        return
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import WanSelfAttention

    from vllm_omni_torchtpu import rope as rope_mod
    from vllm_omni_torchtpu.rope import can_fuse_qk_norm_rope

    if getattr(rope_mod, "CALLS_RING_ULYSSES_BHSD", False):
        return

    current = WanSelfAttention.forward
    if getattr(current, _PATCHED, False):
        return

    def _ring_bhsd_forward(
        self: Any,
        hidden_states: torch.Tensor,
        rotary_emb: Any = None,
        attn_metadata: Any = None,
    ) -> torch.Tensor:
        if not can_fuse_qk_norm_rope(self, hidden_states, rotary_emb):
            return current(self, hidden_states, rotary_emb, attn_metadata)
        if ring_ulysses_layout(self, hidden_states, attn_metadata) is None:
            return current(self, hidden_states, rotary_emb, attn_metadata)
        qkv, query, key = _qkv_norm_rope(self, hidden_states, rotary_emb)
        out = ring_ulysses_flash_attention(query, key, qkv, self, attn_metadata)
        return self.dropout(self.to_out(out.type_as(qkv)))

    setattr(_ring_bhsd_forward, _PATCHED, True)
    WanSelfAttention.forward = _ring_bhsd_forward
    logger.info(
        "Applied TPU patch: %s (BHSD-native 2D Ulysses + Ring attention).",
        RING_ULYSSES_BHSD_ENV,
    )
