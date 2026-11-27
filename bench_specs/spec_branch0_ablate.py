"""Stage 3b spec benchmarking branch_0 (hybrid outlier blocks) on WAN 2.2 shapes."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_omni_torchtpu.kernels.diffusion_attention.ring_attention import (
    ring_flash_attention_uly_split_bhsd,
)
from vllm_omni_torchtpu.ring_ulysses_bhsd import _ring_ulysses_attention_body

NAME = "wan22_attn_v4_branch0"
BACKEND = "jax"
NO_COMPILE = True
NUM_BLOCKS = 1600
MAX_MAE = 5e-4
MAX_ABS = 5e-3
MIN_COSINE = 0.99999
MIN_SPEEDUP = 1.00
LLO_KERNEL_FILTER = None

OUTER = 2
RING = 2
ULY = 2
H = 40
S_LOCAL = 18944
D = 128
KV_SEQ_LEN = 37800

_MESH = None


def _get_mesh() -> Mesh:
    global _MESH
    if _MESH is None:
        devs = np.array(jax.devices()).reshape(OUTER, RING, ULY)
        _MESH = Mesh(devs, ("batch", "ring", "uly"))
    return _MESH


def make_inputs():
    mesh = _get_mesh()
    spec_qkv = NamedSharding(mesh, P("batch", "ring", "uly", None, None, None))
    spec_st = NamedSharding(mesh, P("batch", "ring", "uly", None, None))
    key = jax.random.PRNGKey(7)
    k1, k2, k3 = jax.random.split(key, 3)

    def _init_q(rng):
        idx = (
            lax.axis_index("batch") * RING + lax.axis_index("ring")
        ) * ULY + lax.axis_index("uly")
        rng = jax.random.fold_in(rng, idx)
        q_sh = (
            jax.random.normal(rng, (1, 1, 1, H, S_LOCAL, D), dtype=jnp.float32) * 0.12
        )
        # Inject orthogonal subspace Q/K norm outliers into 3/40 heads so
        # gate_bound exceeds FIXED_M_SAFE_BOUND=200 cleanly without softmax
        # saturation (mirrors WAN ~12.7% hybrid branch_0 blocks).
        q_sh = q_sh.at[:, :, :, 3:5, :512, : D // 2].set(25.0)
        q_sh = q_sh.at[:, :, :, 17:18, 2048:2560, : D // 2].set(25.0)
        return q_sh.astype(jnp.bfloat16)

    def _init_kv(rng, scale, *, with_outliers: bool = False):
        idx = (
            lax.axis_index("batch") * RING + lax.axis_index("ring")
        ) * ULY + lax.axis_index("uly")
        rng = jax.random.fold_in(rng, idx)
        arr = (
            jax.random.normal(rng, (1, 1, 1, H, S_LOCAL, D), dtype=jnp.float32) * scale
        )
        if with_outliers:
            arr = arr.at[:, :, :, 3:5, :16, D // 2 :].set(2.0)
            arr = arr.at[:, :, :, 17:18, :16, D // 2 :].set(2.0)
        return arr.astype(jnp.bfloat16)

    def _init_stats(q_sh, k_sh, v_sh):
        k_sum = jnp.sum(k_sh.astype(jnp.float32), axis=4)
        q_sq_max = jnp.max(
            jnp.sum(q_sh.astype(jnp.float32) ** 2, axis=-1), axis=4, keepdims=True
        )
        k_sq_max = jnp.max(
            jnp.sum(k_sh.astype(jnp.float32) ** 2, axis=-1), axis=4, keepdims=True
        )
        v_abs_max = jnp.max(jnp.abs(v_sh.astype(jnp.float32)), axis=(4, 5))[..., None]
        return jnp.concatenate([k_sum, q_sq_max, k_sq_max, v_abs_max], axis=-1)

    q = jax.jit(
        jax.shard_map(
            lambda: _init_q(k1),
            mesh=mesh,
            in_specs=(),
            out_specs=P("batch", "ring", "uly", None, None, None),
            check_vma=False,
        ),
        out_shardings=spec_qkv,
    )()
    k = jax.jit(
        jax.shard_map(
            lambda: _init_kv(k2, 0.15, with_outliers=True),
            mesh=mesh,
            in_specs=(),
            out_specs=P("batch", "ring", "uly", None, None, None),
            check_vma=False,
        ),
        out_shardings=spec_qkv,
    )()
    v = jax.jit(
        jax.shard_map(
            lambda: _init_kv(k3, 0.20),
            mesh=mesh,
            in_specs=(),
            out_specs=P("batch", "ring", "uly", None, None, None),
            check_vma=False,
        ),
        out_shardings=spec_qkv,
    )()
    stats = jax.jit(
        jax.shard_map(
            _init_stats,
            mesh=mesh,
            in_specs=(
                P("batch", "ring", "uly", None, None, None),
                P("batch", "ring", "uly", None, None, None),
                P("batch", "ring", "uly", None, None, None),
            ),
            out_specs=P("batch", "ring", "uly", None, None),
            check_vma=False,
        ),
        out_shardings=spec_st,
    )(q, k, v)
    jax.block_until_ready((q, k, v, stats))
    return (q, k, v, stats)


def _body_base(q, k, v, st):
    qh, kh, vh = q[0, 0, 0], k[0, 0, 0], v[0, 0, 0]
    q_u = lax.all_to_all(qh, "uly", split_axis=0, concat_axis=0, tiled=True)
    k_u = lax.all_to_all(kh, "uly", split_axis=0, concat_axis=0, tiled=True)
    v_u = lax.all_to_all(vh, "uly", split_axis=0, concat_axis=0, tiled=True)
    out_ring = ring_flash_attention_uly_split_bhsd(
        q_u[None],
        k_u[None],
        v_u[None],
        uly_size=ULY,
        ring_axis="ring",
        uly_axis="uly",
        scale=1.0 / math.sqrt(D),
        kv_seq_len=KV_SEQ_LEN,
        qk_prescaled=True,
        precomputed_stats=st[0, 0, 0][None],
        fuse_final_norm=True,
        use_megakernel=False,
    )[0]
    out_u = lax.all_to_all(
        out_ring.reshape(ULY, H // ULY, D, S_LOCAL),
        "uly",
        split_axis=0,
        concat_axis=0,
        tiled=True,
    )
    out = out_u.transpose(3, 0, 1, 2).reshape(S_LOCAL, H * D)
    return out[None, None, None]


def _body_cand(q, k, v, st):
    out = _ring_ulysses_attention_body(
        q[0, 0, 0],
        k[0, 0, 0],
        v[0, 0, 0],
        heads=H,
        head_dim=D,
        scale=1.0 / math.sqrt(D),
        ring_axis="ring",
        uly_axis="uly",
        qk_head_major=True,
        v_head_major=True,
        qk_prescaled=True,
        kv_seq_len=KV_SEQ_LEN,
        use_fixed_m=True,
        precomputed_stats=st[0, 0, 0],
        native_uly_split=True,
        fuse_final_norm=True,
    )
    return out[None, None, None]


@functools.cache
def _get_fn(kind: str):
    mesh = _get_mesh()
    spec_qkv = P("batch", "ring", "uly", None, None, None)
    spec_st = P("batch", "ring", "uly", None, None)
    spec_out = P("batch", "ring", "uly", None, None)
    body = _body_base if kind == "base" else _body_cand
    return jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(spec_qkv, spec_qkv, spec_qkv, spec_st),
            out_specs=spec_out,
            check_vma=False,
        ),
        compiler_options={
            "xla_tpu_scoped_vmem_limit_kib": "60416",
            "xla_optimization_level": "EFFORT_O2",
        },
    )


def baseline(q, k, v, stats):
    return _get_fn("base")(q, k, v, stats)


def candidate(q, k, v, stats):
    return _get_fn("cand")(q, k, v, stats)
