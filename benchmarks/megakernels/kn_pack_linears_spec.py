"""Track B2 microbench: XLA (N, K) vs pre-packed (K, N) across all 6 DiT linears.

Runs all 6 WAN 2.2 DiT linear shapes concurrently on 8 TensorCores at P7 +
60416+O2 (S=18944) to measure whether load-time (K, N) weight packing beats
PyTorch's (N, K) layout inside XLA's own matmul emitter.

Env vars:
  B2_CASE=ffn_up|ffn_dn|ffn_pair|qkv|sq5120|all6
  B2_NDEV=8
  B2_CONSTRAIN_LAYOUT=0|1  pin Layout((0,1,2)) on acts & Layout((0,1)) on W_kn
"""

import os

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental.layout import Layout, with_layout_constraint

from vllm_omni_torchtpu.kernels.megakernels import ffn_fused, wan_kn_tile_pack

NAME = "mk_b2_kn_pack"
BACKEND = "jax"
NO_COMPILE = True
EPS = 1e-6

S = int(os.environ.get("B2_S", "18944"))
CASE = os.environ.get("B2_CASE", "all6")
NDEV = int(os.environ.get("B2_NDEV", "8"))
CONSTRAIN = os.environ.get("B2_CONSTRAIN_LAYOUT", "0") == "1"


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


def _exact_gelu(h):
    hf = h.astype(jnp.float32)
    u = hf * (
        jnp.float32(ffn_fused._GELU_SQRT_2_OVER_PI)
        + jnp.float32(ffn_fused._GELU_SQRT_2_OVER_PI_X_C) * (hf * hf)
    )
    t = lax.tanh(u, accuracy=lax.AccuracyMode.HIGHEST)
    return (jnp.float32(0.5) * hf * (jnp.float32(1.0) + t)).astype(h.dtype)


def make_inputs():
    rng = np.random.default_rng(7)
    bf16 = jnp.bfloat16

    def normal(shape, scale=1.0):
        return jnp.asarray(rng.standard_normal(shape, dtype=np.float32) * scale).astype(
            bf16
        )

    x5120 = normal((1, S, 5120), 1.5)
    g13824 = normal((1, S, 13824), 1.0)
    gate = normal((1, 1, 5120), 0.5)

    def mk_lin(k, n):
        w_nk = normal((n, k), 1.0 / np.sqrt(k))
        b = normal((n,), 0.1)
        w_kn = wan_kn_tile_pack.pack_kn(w_nk)
        if CONSTRAIN:
            w_kn = with_layout_constraint(w_kn, Layout((0, 1)))
        return w_nk, w_kn, b

    if CASE == "ffn_up":
        w_nk, w_kn, b = mk_lin(5120, 13824)
        args = (x5120, w_nk, w_kn, b)
    elif CASE == "ffn_dn":
        w_nk, w_kn, b = mk_lin(13824, 5120)
        args = (g13824, x5120, gate, w_nk, w_kn, b)
    elif CASE == "ffn_pair":
        wu_nk, wu_kn, bu = mk_lin(5120, 13824)
        wd_nk, wd_kn, bd = mk_lin(13824, 5120)
        args = (x5120, gate, wu_nk, wu_kn, bu, wd_nk, wd_kn, bd)
    elif CASE == "qkv":
        w_nk, w_kn, b = mk_lin(5120, 15360)
        args = (x5120, w_nk, w_kn, b)
    elif CASE == "sq5120":
        w_nk, w_kn, b = mk_lin(5120, 5120)
        args = (x5120, w_nk, w_kn, b)
    elif CASE == "all6":
        wq_nk, wq_kn, bq = mk_lin(5120, 15360)
        wo_nk, wo_kn, bo = mk_lin(5120, 5120)
        wu_nk, wu_kn, bu = mk_lin(5120, 13824)
        wd_nk, wd_kn, bd = mk_lin(13824, 5120)
        args = (
            x5120,
            gate,
            wq_nk,
            wq_kn,
            bq,
            wo_nk,
            wo_kn,
            bo,
            wu_nk,
            wu_kn,
            bu,
            wd_nk,
            wd_kn,
            bd,
        )
    else:
        raise ValueError(f"Unknown B2_CASE={CASE!r}")
    return tuple(_spread(a) for a in args)


def _lin(x, w, b, kn):
    if kn:
        return jnp.einsum("bsk,kn->bsn", x, w) + b
    return jnp.einsum("bsk,nk->bsn", x, w) + b


def _run(kn, *args):
    if CASE == "ffn_up":
        x, w_nk, w_kn, b = args
        return _exact_gelu(_lin(x, w_kn if kn else w_nk, b, kn))
    if CASE == "ffn_dn":
        g, x, gate, w_nk, w_kn, b = args
        o = _lin(g, w_kn if kn else w_nk, b, kn)
        return (x + o * gate).astype(x.dtype)
    if CASE == "ffn_pair":
        x, gate, wu_nk, wu_kn, bu, wd_nk, wd_kn, bd = args
        g = lax.optimization_barrier(
            _exact_gelu(_lin(x, wu_kn if kn else wu_nk, bu, kn))
        )
        o = _lin(g, wd_kn if kn else wd_nk, bd, kn)
        return (x + o * gate).astype(x.dtype)
    if CASE in ("qkv", "sq5120"):
        x, w_nk, w_kn, b = args
        return _lin(x, w_kn if kn else w_nk, b, kn)
    # all6: 1x QKV + 3x 5120x5120 (to_out1, cross_q, to_out2) + FFN up/dn
    x, gate, wq_nk, wq_kn, bq, wo_nk, wo_kn, bo, wu_nk, wu_kn, bu, wd_nk, wd_kn, bd = (
        args
    )
    y = lax.optimization_barrier(_lin(x, wq_kn if kn else wq_nk, bq, kn))
    # Collapse qkv back to 5120 cheaply so all 6 linears are data-dependent
    h = x + y[:, :, :5120] * jnp.bfloat16(0.01)
    for _ in range(3):
        h = lax.optimization_barrier(
            h + _lin(h, wo_kn if kn else wo_nk, bo, kn) * jnp.bfloat16(0.01)
        )
    g = lax.optimization_barrier(_exact_gelu(_lin(h, wu_kn if kn else wu_nk, bu, kn)))
    o = _lin(g, wd_kn if kn else wd_nk, bd, kn)
    return (h + o * gate).astype(x.dtype)


def _lin_f32(x, w_nk, b):
    return jnp.einsum(
        "bsk,nk->bsn",
        x.astype(jnp.float32),
        w_nk.astype(jnp.float32),
        precision=lax.Precision.HIGHEST,
    ) + b.astype(jnp.float32)


def _exact_gelu_f32(hf):
    u = hf * (
        jnp.float32(ffn_fused._GELU_SQRT_2_OVER_PI)
        + jnp.float32(ffn_fused._GELU_SQRT_2_OVER_PI_X_C) * (hf * hf)
    )
    acc_mode = getattr(getattr(lax, "AccuracyMode", None), "HIGHEST", None)
    t = lax.tanh(u, accuracy=acc_mode) if acc_mode is not None else lax.tanh(u)
    return jnp.float32(0.5) * hf * (jnp.float32(1.0) + t)


def _run_f32(*args):
    if CASE == "ffn_up":
        x, w_nk, _, b = args
        return _exact_gelu_f32(_lin_f32(x, w_nk, b))
    if CASE == "ffn_dn":
        g, x, gate, w_nk, _, b = args
        o = _lin_f32(g, w_nk, b)
        return x.astype(jnp.float32) + o * gate.astype(jnp.float32)
    if CASE == "ffn_pair":
        x, gate, wu_nk, _, bu, wd_nk, _, bd = args
        g = _exact_gelu_f32(_lin_f32(x, wu_nk, bu))
        o = _lin_f32(g, wd_nk, bd)
        return x.astype(jnp.float32) + o * gate.astype(jnp.float32)
    if CASE in ("qkv", "sq5120"):
        x, w_nk, _, b = args
        return _lin_f32(x, w_nk, b)
    x, gate, wq_nk, _, bq, wo_nk, _, bo, wu_nk, _, bu, wd_nk, _, bd = args
    scale = jnp.float32(jnp.bfloat16(0.01))
    y = _lin_f32(x, wq_nk, bq)
    h = x.astype(jnp.float32) + y[:, :, :5120] * scale
    for _ in range(3):
        h = h + _lin_f32(h, wo_nk, bo) * scale
    g = _exact_gelu_f32(_lin_f32(h, wu_nk, bu))
    o = _lin_f32(g, wd_nk, bd)
    return h + o * gate.astype(jnp.float32)


baseline = _per_core(lambda *a: _run(False, *a))
candidate = _per_core(lambda *a: _run(True, *a))
reference_fp32 = _per_core(_run_f32)
