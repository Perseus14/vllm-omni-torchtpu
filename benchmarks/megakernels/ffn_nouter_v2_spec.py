"""Stage 3b microbench spec for flat 2D-grid N-outer Wan FFN v2."""

import os

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from vllm_omni_torchtpu.kernels.megakernels import (
    ffn_fused,
    ffn_nouter_v2,
    wan_kn_tile_pack,
)
from vllm_omni_torchtpu.kernels.wan_norm_adaln import wan_layer_norm_adaln

NAME = "mk_ffn_nouter_v2"
BACKEND = "jax"
NO_COMPILE = True
LLO_KERNEL_FILTER = "wan_ffn"
EPS = 1e-6


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


S = _env_int("V2_S", 18944)
D = _env_int("V2_D", 5120)
F = _env_int("V2_F", 13824)
MODE = os.environ.get("V2_MODE", "full")  # full | up | dn
PACK = os.environ.get("V2_PACK", "chunk")  # chunk | 2d
NDEV = _env_int("V2_NDEV", 8)

CFG = ffn_nouter_v2.FfnNOuterV2Config(
    bm_up=_env_int("V2_BM_UP", 256),
    bn_up=_env_int("V2_BN_UP", 2304),
    bk_up=_env_int("V2_BK_UP", 1024),
    w_buf_up=_env_int("V2_WBUF_UP", 2),
    bm_dn=_env_int("V2_BM_DN", 256),
    bn_dn=_env_int("V2_BN_DN", 1280),
    bk_dn=_env_int("V2_BK_DN", 1536),
    w_buf_dn=_env_int("V2_WBUF_DN", 1),
    ep_rows_up=_env_int("V2_EP_UP", 32),
    ep_rows_dn=_env_int("V2_EP_DN", 64),
    vmem_limit_bytes=_env_int("V2_VMEM_MIB", 59) * 1024 * 1024,
    lp_scheduler=_env_int("V2_LP", 1) == 1,
    gelu_impl=os.environ.get("V2_GELU", "tanh"),
    hybrid_xla_up=_env_int("V2_HYBRID_UP", 0) == 1,
)


def _per_core(fn):
    if NDEV == 1:
        return jax.jit(fn)
    mesh = jax.make_mesh((NDEV,), ("d",))
    spec = jax.sharding.PartitionSpec("d")

    def one(*args):
        return fn(*[a[0] for a in args])[None]

    return jax.jit(
        jax.shard_map(one, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False)
    )


def _spread(a):
    if NDEV == 1:
        return a
    mesh = jax.make_mesh((NDEV,), ("d",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("d"))
    return jax.device_put(jnp.broadcast_to(a[None], (NDEV, *a.shape)), sharding)


def make_inputs():
    rng = np.random.default_rng(0)
    bf16 = jnp.bfloat16

    def normal(shape, scale, loc=0.0):
        a = rng.standard_normal(shape, dtype=np.float32) * scale + loc
        return jnp.asarray(a).astype(bf16)

    x = normal((1, S, D), 2.0, 0.25)
    scale = normal((1, 1, D), 0.3)
    shift = normal((1, 1, D), 0.3)
    gate = normal((1, 1, D), 0.5)
    w_up = normal((F, D), 1.0 / np.sqrt(D))
    b_up = normal((F,), 0.1)
    w_dn = normal((D, F), 1.0 / np.sqrt(F))
    b_dn = normal((D,), 0.1)

    if PACK == "chunk" and not CFG.hybrid_xla_up:
        w_up_p = wan_kn_tile_pack.pack_kn_chunks(w_up, CFG.bn_up, chunk_axis="n")
    else:
        w_up_p = wan_kn_tile_pack.pack_kn(w_up)
    if PACK == "chunk":
        w_dn_p = wan_kn_tile_pack.pack_kn_chunks(w_dn, CFG.bn_dn, chunk_axis="n")
    else:
        w_dn_p = wan_kn_tile_pack.pack_kn(w_dn)

    if MODE == "dn":
        g_in = normal((1, S, F), 1.0, 0.0)
        args = (g_in, x, gate, w_dn, b_dn, w_dn_p)
    else:
        args = (x, scale, shift, gate, w_up, b_up, w_dn, b_dn, w_up_p, w_dn_p)
    return tuple(_spread(a) for a in args)


def _exact_gelu_base(h):
    hf = h.astype(jnp.float32)
    u = hf * (
        jnp.float32(ffn_fused._GELU_SQRT_2_OVER_PI)
        + jnp.float32(ffn_fused._GELU_SQRT_2_OVER_PI_X_C) * (hf * hf)
    )
    t = lax.tanh(u, accuracy=lax.AccuracyMode.HIGHEST)
    return (jnp.float32(0.5) * hf * (jnp.float32(1.0) + t)).astype(h.dtype)


def _base_impl(*args):
    if MODE == "dn":
        g_in, x, gate, w_dn, b_dn, _ = args
        o = jnp.einsum("bsk,nk->bsn", g_in, w_dn) + b_dn
        return (x + o * gate).astype(x.dtype)

    x, scale, shift, gate, w_up, b_up, w_dn, b_dn, _, _ = args
    xn = wan_layer_norm_adaln(
        x, scale, shift, eps=EPS, has_adaln=True, has_weight=False, has_bias=False
    )
    h = jnp.einsum("bsk,nk->bsn", xn, w_up) + b_up
    g = lax.optimization_barrier(_exact_gelu_base(h))
    if MODE == "up":
        return g
    o = jnp.einsum("bsk,nk->bsn", g, w_dn) + b_dn
    return (x + o * gate).astype(x.dtype)


def _cand_impl(*args):
    if MODE == "dn":
        g_in, x, gate, _, b_dn, w_dn_p = args
        return ffn_nouter_v2.wan_ffn_dn_v2(g_in, x, gate, w_dn_p, b_dn, cfg=CFG)
    x, scale, shift, gate, _, b_up, _, b_dn, w_up_p, w_dn_p = args
    if MODE == "up":
        return ffn_nouter_v2.wan_ffn_up_v2(
            x, scale, shift, w_up_p, b_up, eps=EPS, cfg=CFG
        )
    return ffn_nouter_v2.wan_ffn_nouter_v2(
        x, scale, shift, gate, w_up_p, b_up, w_dn_p, b_dn, eps=EPS, cfg=CFG
    )


def _ref_fp32_impl(*args):
    if MODE == "dn":
        g_in, x, gate, w_dn, b_dn, _ = args
        o = jnp.einsum(
            "bsk,nk->bsn", g_in.astype(jnp.float32), w_dn.astype(jnp.float32)
        )
        o = o + b_dn.astype(jnp.float32)
        return (x.astype(jnp.float32) + o * gate.astype(jnp.float32)).astype(x.dtype)
    x, scale, shift, gate, w_up, b_up, w_dn, b_dn, _, _ = args
    if MODE == "up":
        xf = x.astype(jnp.float32)
        mean = jnp.mean(xf, axis=-1, keepdims=True)
        var = jnp.maximum(jnp.mean(xf * xf, axis=-1, keepdims=True) - mean * mean, 0.0)
        y = ((xf - mean) * lax.rsqrt(var + jnp.float32(EPS))).astype(x.dtype)
        one_plus_s = (jnp.float32(1.0) + scale.astype(jnp.float32)).astype(x.dtype)
        xn = y * one_plus_s + shift.astype(x.dtype)
        h = jnp.einsum(
            "bsk,nk->bsn", xn.astype(jnp.float32), w_up.astype(jnp.float32)
        ) + b_up.astype(jnp.float32)
        return ffn_fused.gelu_tanh_f32(h).astype(x.dtype)
    return ffn_fused.wan_ffn_reference(
        x, scale, shift, gate, w_up, b_up, w_dn, b_dn, eps=EPS, fp32=True
    )


baseline = _per_core(_base_impl)
candidate = _per_core(_cand_impl)
reference_fp32 = _per_core(_ref_fp32_impl)
