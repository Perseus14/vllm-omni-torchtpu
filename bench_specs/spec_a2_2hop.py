"""Stage 3b spec for Track A2: full _ring_ulysses_attention_body (with A2As + persistent 2-hop)."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from vllm_omni_torchtpu.ring_ulysses_bhsd import _ring_ulysses_attention_body
from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import LOG2_E

NAME = "wan22_attn_v3_full_2hop"
BACKEND = "jax"
NO_COMPILE = True
NUM_BLOCKS = 1600
MAX_MAE = 5e-4
MAX_ABS = 5e-3
MIN_COSINE = 0.99999
MIN_SPEEDUP = 1.01
LLO_KERNEL_FILTER = "pallas_call"

OUTER = 2
RING = 2
ULY = 2
H = 40
S_LOCAL = 18944
D = 128
KV_SEQ_LEN = 37800


def _make_mesh() -> Mesh:
    devs = np.array(jax.devices()).reshape(OUTER, RING, ULY)
    return Mesh(devs, ("batch", "ring", "uly"))


_MESH = None


def _get_mesh() -> Mesh:
    global _MESH
    if _MESH is None:
        _MESH = _make_mesh()
    return _MESH


def make_inputs():
    mesh = _get_mesh()
    spec_qkv = NamedSharding(mesh, P("batch", "ring", "uly", None, None, None))
    spec_st = NamedSharding(mesh, P("batch", "ring", "uly", None, None))
    key = jax.random.PRNGKey(2)
    k1, k2, k3 = jax.random.split(key, 3)

    def _init_shard(rng, scale):
        from jax import lax as _lax
        idx = (_lax.axis_index("batch") * RING + _lax.axis_index("ring")) * ULY + _lax.axis_index("uly")
        rng = jax.random.fold_in(rng, idx)
        return (jax.random.normal(rng, (1, 1, 1, H, S_LOCAL, D), dtype=jnp.float32) * scale).astype(
            jnp.bfloat16
        )

    def _init_stats(q_sh, k_sh, v_sh):
        k_sum = jnp.sum(k_sh.astype(jnp.float32), axis=4)
        q_sq_max = jnp.max(jnp.sum(q_sh.astype(jnp.float32) ** 2, axis=-1), axis=4, keepdims=True)
        k_sq_max = jnp.max(jnp.sum(k_sh.astype(jnp.float32) ** 2, axis=-1), axis=4, keepdims=True)
        v_abs_max = jnp.max(jnp.abs(v_sh.astype(jnp.float32)), axis=(4, 5))[..., None]
        return jnp.concatenate([k_sum, q_sq_max, k_sq_max, v_abs_max], axis=-1)

    q = jax.jit(
        jax.shard_map(
            lambda: _init_shard(k1, 0.12),
            mesh=mesh,
            in_specs=(),
            out_specs=P("batch", "ring", "uly", None, None, None),
            check_vma=False,
        ),
        out_shardings=spec_qkv,
    )()
    k = jax.jit(
        jax.shard_map(
            lambda: _init_shard(k2, 0.15),
            mesh=mesh,
            in_specs=(),
            out_specs=P("batch", "ring", "uly", None, None, None),
            check_vma=False,
        ),
        out_shardings=spec_qkv,
    )()
    v = jax.jit(
        jax.shard_map(
            lambda: _init_shard(k3, 0.20),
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


@functools.cache
def _get_base_fn():
    mesh = _get_mesh()
    spec_qkv = P("batch", "ring", "uly", None, None, None)
    spec_st = P("batch", "ring", "uly", None, None)
    spec_out = P("batch", "ring", "uly", None, None)

    def _body(q, k, v, st):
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

    return jax.jit(
        jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(spec_qkv, spec_qkv, spec_qkv, spec_st),
            out_specs=spec_out,
            check_vma=False,
        )
    )


@functools.cache
def _get_cand_fn():
    from jax import lax
    from vllm_omni_torchtpu.kernels.megakernels.attn_v3 import (
        ring_flash_attention_uly_split_v3,
    )

    mesh = _get_mesh()
    spec_qkv = P("batch", "ring", "uly", None, None, None)
    spec_st = P("batch", "ring", "uly", None, None)
    spec_out = P("batch", "ring", "uly", None, None)

    def _body(q, k, v, st):
        q_u = lax.all_to_all(q[0, 0, 0], "uly", split_axis=0, concat_axis=0, tiled=True)
        k_u = lax.all_to_all(k[0, 0, 0], "uly", split_axis=0, concat_axis=0, tiled=True)
        v_u = lax.all_to_all(v[0, 0, 0], "uly", split_axis=0, concat_axis=0, tiled=True)
        out_ring = ring_flash_attention_uly_split_v3(
            q_u[None],
            k_u[None],
            v_u[None],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            scale=1.0 / math.sqrt(D),
            kv_seq_len=KV_SEQ_LEN,
            qk_prescaled=True,
            disable_bounds_checks=True,
            skip_device_barrier=True,
            zero_q_pad=True,
            precomputed_stats=st[0, 0, 0][None],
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

    return jax.jit(
        jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(spec_qkv, spec_qkv, spec_qkv, spec_st),
            out_specs=spec_out,
            check_vma=False,
        )
    )


def baseline(q, k, v, stats):
    return _get_base_fn()(q, k, v, stats)


def candidate(q, k, v, stats):
    return _get_cand_fn()(q, k, v, stats)
