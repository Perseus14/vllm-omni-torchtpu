"""Stage 3b microbench spec for the fused Wan FFN megakernel (Track B1/B2).

Run through opt_runs/bench/mk_microbench.py. Knobs are env vars so one spec
covers the whole tiling sweep:

  MKFFN_BM, MKFFN_BF, MKFFN_NC   tiling (rows / ffn_dim chunk / down-dot cols)
  MKFFN_KN=1                     pre-packed (K, N) weights (wan_kn_tile_pack)
  MKFFN_2P=1, MKFFN_BN           two-phase kernel and its output-column chunk
  MKFFN_SUB=1, MKFFN_BKUP/BKDN   two-phase: (256, 256) output tiles, K-chunked dots
  MKFFN_DBG_FIXEDW=1             timing diagnostic: no weight streaming (wrong math)
  MKFFN_DBG_NOGELU=1             timing diagnostic: identity for GELU (wrong math)
  MKFFN_TANH=tanh|exp            in-kernel tanh implementation
  MKFFN_ROWBUF=1|2               pipeline buffers for the x / out row tiles
  MKFFN_VMEM_MIB                 kernel vmem_limit_bytes
  MKFFN_SIN=0                    shape_invariant_numerics off
  MKFFN_LP=0                     LP LLO scheduler off
  MKFFN_S, MKFFN_D, MKFFN_F      shape override (default 18944, 5120, 13824)
  MKFFN_NDEV=8                   run both arms on N TensorCores at once (one
                                 independent copy per core under shard_map), to
                                 expose HBM / DMA contention between the two
                                 cores of a chip. No f32 reference in this mode.

baseline() mirrors the unfused iter_112 graph: single-pass Pallas AdaLN3,
(N, K) linear + bf16 bias, exact f32 lax.tanh GELU behind an optimization
barrier, (N, K) linear + bf16 bias, gate + residual.
"""

import os

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from vllm_omni_torchtpu.kernels.megakernels import ffn_fused, wan_kn_tile_pack
from vllm_omni_torchtpu.kernels.wan_norm_adaln import wan_layer_norm_adaln

NAME = "mk_ffn_fused"
BACKEND = "jax"
NO_COMPILE = True
LLO_KERNEL_FILTER = "wan_ffn_fused"
if os.environ.get("MKFFN_2P", "0") == "1":
    os.environ["MKFFN_KN"] = "1"  # the two-phase kernel only takes packs
EPS = 1e-6


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


S = _env_int("MKFFN_S", 18944)
D = _env_int("MKFFN_D", 5120)
F = _env_int("MKFFN_F", 13824)
KN = os.environ.get("MKFFN_KN", "0") == "1"
TILING = ffn_fused.FfnTiling(
    bm=_env_int("MKFFN_BM", 512),
    bf=_env_int("MKFFN_BF", 512),
    nc=_env_int("MKFFN_NC", 1280),
    row_buffers=_env_int("MKFFN_ROWBUF", 1),
    vmem_limit_bytes=_env_int("MKFFN_VMEM_MIB", 59) * 1024 * 1024,
    lp_scheduler=os.environ.get("MKFFN_LP", "1") == "1",
    shape_invariant_numerics=os.environ.get("MKFFN_SIN", "1") == "1",
    tanh_impl=os.environ.get("MKFFN_TANH", "tanh"),
    two_phase=os.environ.get("MKFFN_2P", "0") == "1",
    debug_fixed_weight_chunk=os.environ.get("MKFFN_DBG_FIXEDW", "0") == "1",
    debug_no_gelu=os.environ.get("MKFFN_DBG_NOGELU", "0") == "1",
    bn=_env_int("MKFFN_BN", 256),
    sub_tile=os.environ.get("MKFFN_SUB", "0") == "1",
    bk_up=_env_int("MKFFN_BKUP", 1280),
    bk_dn=_env_int("MKFFN_BKDN", 1536),
)


NDEV = _env_int("MKFFN_NDEV", 1)


def _per_core(fn):
    """Runs ``fn`` independently on each of NDEV cores (leading axis = core)."""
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
    """Gives every core its own copy of ``a``."""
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
    # Load-time pre-pack, outside the timed region.
    w_up_kn = wan_kn_tile_pack.pack_kn_chunks(w_up, TILING.bf, chunk_axis="n")
    if TILING.two_phase:
        w_dn_kn = wan_kn_tile_pack.pack_kn_chunks(w_dn, TILING.bn, chunk_axis="n")
    else:
        w_dn_kn = wan_kn_tile_pack.pack_kn_chunks(w_dn, TILING.bf, chunk_axis="k")
    args = (x, scale, shift, gate, w_up, b_up, w_dn, b_dn, w_up_kn, w_dn_kn)
    return tuple(_spread(a) for a in args)


@_per_core
def baseline(x, scale, shift, gate, w_up, b_up, w_dn, b_dn, w_up_kn, w_dn_kn):
    del w_up_kn, w_dn_kn
    xn = wan_layer_norm_adaln(
        x, scale, shift, eps=EPS, has_adaln=True, has_weight=False, has_bias=False
    )
    h = jnp.einsum("bsk,nk->bsn", xn, w_up) + b_up
    hf = h.astype(jnp.float32)
    u = hf * (
        jnp.float32(ffn_fused._GELU_SQRT_2_OVER_PI)
        + jnp.float32(ffn_fused._GELU_SQRT_2_OVER_PI_X_C) * (hf * hf)
    )
    t = lax.tanh(u, accuracy=lax.AccuracyMode.HIGHEST)
    g = (jnp.float32(0.5) * hf * (jnp.float32(1.0) + t)).astype(h.dtype)
    g = lax.optimization_barrier(g)
    o = jnp.einsum("bsk,nk->bsn", g, w_dn) + b_dn
    return (x + o * gate).astype(x.dtype)


@_per_core
def candidate(x, scale, shift, gate, w_up, b_up, w_dn, b_dn, w_up_kn, w_dn_kn):
    wu, wd = (w_up_kn, w_dn_kn) if KN else (w_up, w_dn)
    return ffn_fused.wan_ffn_fused(
        x, scale, shift, gate, wu, b_up, wd, b_dn, eps=EPS, weights_kn=KN, tiling=TILING
    )


def _reference_fp32(x, scale, shift, gate, w_up, b_up, w_dn, b_dn, w_up_kn, w_dn_kn):
    del w_up_kn, w_dn_kn
    return ffn_fused.wan_ffn_reference(
        x, scale, shift, gate, w_up, b_up, w_dn, b_dn, eps=EPS, fp32=True
    )


if NDEV == 1:
    reference_fp32 = jax.jit(_reference_fp32)
