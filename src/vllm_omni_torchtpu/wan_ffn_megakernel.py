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
"""Opt-in wiring for Track B1 (FFN megakernel) and Track B2 ((K, N) pre-pack).

Both patches are **off by default** and 100% math-exact (BF16 inputs/weights,
FP32 accumulation, exact FP32 tanh-GELU):

1. **Track B1** (``VLLM_OMNI_TPU_WAN_MK_FFN=1``): routes ``WanTransformerBlock``'s
   ``norm3 -> ffn -> * gate + hidden`` through one ``pallas.jax_op`` via
   deferring ``norm3``/``ffn`` stand-ins (composes cleanly with
   ``wan_block_boundary`` and existing norm patches). Modes via
   ``VLLM_OMNI_TPU_WAN_MK_FFN_MODE``:
     - ``nouter_hybrid`` (default): single-pass Pallas ``wan_layer_norm_adaln``
       + XLA ``(K, N)`` ``W_up`` + exact FP32 ``lax.tanh`` GELU + flat 2D-grid
       N-outer Pallas ``wan_ffn_dn_v2`` (1x weight read, 97.3% MXU, 0% spill).
     - ``nouter_pallas``: flat 2D-grid N-outer Pallas for both ``W_up`` and
       ``W_dn``.
     - ``mouter``: legacy single-phase M-outer weight-streaming kernel.
   Set ``VLLM_OMNI_TPU_WAN_MK_FFN_REPLACE_WEIGHTS=1`` (default) to release the
   original ``(N, K)`` HBM weight after one-time packing (zero static HBM bloat).

2. **Track B2** (``VLLM_OMNI_TPU_WAN_KN_PACK=1``): load-time in-place
   ``(N, K) -> (K, N)`` pre-packing of wide DiT XLA linears via
   ``pallas.jax_op`` ``jnp.einsum("bsk,kn->bsn", x, w_kn) + b`` so XLA lowers
   ``bf_io->bf`` directly without ``bf_oi->bf`` transpose overhead. Select
   targets with ``VLLM_OMNI_TPU_WAN_KN_PACK_TARGETS`` (default
   ``qkv,ffn_up,ffn_dn``; skips FFN targets automatically when
   ``VLLM_OMNI_TPU_WAN_MK_FFN=1`` handles them).
"""

from __future__ import annotations

import functools
import os
from typing import Any

import torch
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

WAN_MK_FFN_ENV = "VLLM_OMNI_TPU_WAN_MK_FFN"
WAN_KN_PACK_ENV = "VLLM_OMNI_TPU_WAN_KN_PACK"
_PATCHED = "_tpu_wan_mk_ffn_patched"
_INSTALLED = "_tpu_wan_mk_ffn_installed"
_KN_PATCHED = "_tpu_wan_kn_pack_patched"
_KN_INSTALLED = "_tpu_wan_kn_pack_installed"
_KN_LINEAR_WRAPPED = "_tpu_wan_kn_linear_wrapped"
# Flags the norm3 wrappers in patches/__init__.py check before wrapping
# norm3.forward; setting them keeps this stand-in outermost.
_FOREIGN_NORM3_FLAGS = (
    "_tpu_wan_fused_norm_adaln_wrapped",
    "_tpu_wan_norm3_dminor_fenced",
)


def _env_int(prefix: str, suffix: str, default: int) -> int:
    return int(os.environ.get(f"{prefix}_{suffix}", default))


def _mouter_tiling() -> Any:
    from vllm_omni_torchtpu.kernels.megakernels.ffn_fused import FfnTiling

    return FfnTiling(
        bm=_env_int(WAN_MK_FFN_ENV, "BM", 512),
        bf=_env_int(WAN_MK_FFN_ENV, "BF", 512),
        nc=_env_int(WAN_MK_FFN_ENV, "NC", 1280),
        row_buffers=_env_int(WAN_MK_FFN_ENV, "ROWBUF", 2),
        vmem_limit_bytes=_env_int(WAN_MK_FFN_ENV, "VMEM_MIB", 62) * 1024 * 1024,
        lp_scheduler=_env_int(WAN_MK_FFN_ENV, "LP", 0) == 1,
    )


def _nouter_cfg(hybrid_xla_up: bool) -> Any:
    from vllm_omni_torchtpu.kernels.megakernels.ffn_nouter_v2 import FfnNOuterV2Config

    return FfnNOuterV2Config(
        bm_up=_env_int(WAN_MK_FFN_ENV, "BM_UP", 512),
        bn_up=_env_int(WAN_MK_FFN_ENV, "BN_UP", 1536),
        bk_up=_env_int(WAN_MK_FFN_ENV, "BK_UP", 1024),
        w_buf_up=_env_int(WAN_MK_FFN_ENV, "WBUF_UP", 2),
        bm_dn=_env_int(WAN_MK_FFN_ENV, "BM_DN", 512),
        bn_dn=_env_int(WAN_MK_FFN_ENV, "BN_DN", 1024),
        bk_dn=_env_int(WAN_MK_FFN_ENV, "BK_DN", 1536),
        w_buf_dn=_env_int(WAN_MK_FFN_ENV, "WBUF_DN", 1),
        ep_rows_up=_env_int(WAN_MK_FFN_ENV, "EP_UP", 32),
        ep_rows_dn=_env_int(WAN_MK_FFN_ENV, "EP_DN", 64),
        vmem_limit_bytes=_env_int(WAN_MK_FFN_ENV, "VMEM_MIB", 59) * 1024 * 1024,
        lp_scheduler=_env_int(WAN_MK_FFN_ENV, "LP", 1) == 1,
        gelu_impl=os.environ.get(f"{WAN_MK_FFN_ENV}_GELU", "tanh").strip(),
        hybrid_xla_up=hybrid_xla_up,
    )


class _PendingFfn:
    """``ffn(norm3(x))`` not yet computed; resolved by ``x + pending * gate``."""

    def __init__(self, run: Any, x: torch.Tensor) -> None:
        self._run = run
        self._x = x
        self._gate: torch.Tensor | None = None

    def __mul__(self, gate: torch.Tensor) -> _PendingFfn:
        if self._gate is not None:
            raise RuntimeError(f"{WAN_MK_FFN_ENV}: FFN output was gated twice.")
        self._gate = gate
        return self

    def __radd__(self, x: torch.Tensor) -> torch.Tensor:
        if x is not self._x or self._gate is None:
            raise RuntimeError(
                f"{WAN_MK_FFN_ENV}: the block forward is not "
                "`hidden + ffn(norm3(hidden, scale, shift)) * gate`; unset "
                f"{WAN_MK_FFN_ENV} for this model."
            )
        return self._run(x, self._gate)


def _install_ffn(
    block: Any,
    *,
    mode: str,
    cfg: Any,
    weights_kn: bool,
    replace_weights: bool,
) -> None:
    """Replaces ``block.norm3`` / ``block.ffn`` forwards with deferring ones."""
    from vllm_omni_torchtpu.kernels.megakernels import wan_kn_tile_pack

    norm3, ffn = block.norm3, block.ffn
    up, dn = ffn.net_0.proj, ffn.net_2
    orig_norm3, orig_ffn = norm3.forward, ffn.forward
    eps = float(norm3.eps)
    pending: dict[str, Any] = {}
    is_nouter = mode in ("nouter_hybrid", "nouter_pallas")
    req_bm = max(cfg.bm_up, cfg.bm_dn) if is_nouter else cfg.bm
    if mode == "nouter_hybrid":
        req_bm = cfg.bm_dn

    def _supported(x: Any) -> bool:
        return (
            isinstance(x, torch.Tensor)
            and x.device.type == "tpu"
            and x.ndim == 3
            and x.dtype == torch.bfloat16
            and x.shape[1] % req_bm == 0
            and up.bias is not None
            and dn.bias is not None
            and getattr(up, "tp_size", 1) == 1
            and getattr(dn, "tp_size", 1) == 1
            and not torch.compiler.is_compiling()
        )

    def _run(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        scale, shift = pending.pop("mod")
        if is_nouter:
            from vllm_omni_torchtpu.kernels.megakernels.ffn_nouter_v2 import (
                wan_ffn_nouter_v2_op,
            )

            if mode == "nouter_hybrid":
                w_up = wan_kn_tile_pack.packed_kn_2d(up, replace=replace_weights)
            else:
                w_up = wan_kn_tile_pack.packed_weight(
                    up, cfg.bn_up, chunk_axis="n", replace=replace_weights
                )
            w_dn = wan_kn_tile_pack.packed_weight(
                dn, cfg.bn_dn, chunk_axis="n", replace=replace_weights
            )
            op = wan_ffn_nouter_v2_op(cfg, chunk_packed=True)
            return op(x, scale, shift, gate, w_up, up.bias, w_dn, dn.bias, eps)

        from vllm_omni_torchtpu.kernels.megakernels.ffn_fused import wan_ffn_fused_op

        if weights_kn:
            w_up = wan_kn_tile_pack.packed_weight(
                up, cfg.bf, chunk_axis="n", replace=replace_weights
            )
            w_dn = wan_kn_tile_pack.packed_weight(
                dn, cfg.bf, chunk_axis="k", replace=replace_weights
            )
        else:
            w_up, w_dn = up.weight, dn.weight
        op = wan_ffn_fused_op(weights_kn, cfg)
        return op(x, scale, shift, gate, w_up, up.bias, w_dn, dn.bias, eps)

    def _norm3_forward(
        x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
    ) -> Any:
        if not _supported(x):
            pending.pop("mod", None)
            return orig_norm3(x, scale, shift)
        pending["mod"] = (scale, shift)
        pending["x"] = x
        return x

    def _ffn_forward(x: torch.Tensor) -> Any:
        if "mod" not in pending or x is not pending.pop("x", None):
            return orig_ffn(x)
        return _PendingFfn(_run, x)

    for flag in _FOREIGN_NORM3_FLAGS:
        setattr(_norm3_forward, flag, True)
    norm3.forward = _norm3_forward
    ffn.forward = _ffn_forward
    setattr(block, _INSTALLED, True)


@functools.cache
def _wan_kn_linear_op(*, has_bias: bool) -> Any:
    """Builds the torch custom op for ``(K, N)`` XLA ``bf_io->bf`` linear."""
    import jax
    import jax.numpy as jnp
    from torch.tpu import pallas

    if has_bias:

        def _lin_bias(x, w_kn, b):
            return jnp.einsum("bsk,kn->bsn", x, w_kn) + b

        _lin_bias.__annotations__ = {
            "x": jax.Array,
            "w_kn": jax.Array,
            "b": jax.Array,
            "return": jax.Array,
        }
        op = pallas.jax_op("pallas::wan_kn_linear_bias", _lin_bias)
        op.register_fake(
            lambda x, w_kn, b: x.new_empty((*x.shape[:-1], w_kn.shape[-1]))
        )
        return op

    def _lin_nobias(x, w_kn):
        return jnp.einsum("bsk,kn->bsn", x, w_kn)

    _lin_nobias.__annotations__ = {
        "x": jax.Array,
        "w_kn": jax.Array,
        "return": jax.Array,
    }
    op = pallas.jax_op("pallas::wan_kn_linear_nobias", _lin_nobias)
    op.register_fake(lambda x, w_kn: x.new_empty((*x.shape[:-1], w_kn.shape[-1])))
    return op


def _wrap_kn_linear(mod: Any, *, replace_weights: bool) -> None:
    """Wrap one replicated ``nn.Linear``/``*ParallelLinear`` to use 2D ``(K, N)``."""
    if mod is None or getattr(mod.forward, _KN_LINEAR_WRAPPED, False):
        return
    if getattr(mod, "tp_size", 1) != 1:
        return
    if getattr(mod, "weight", None) is None:
        return
    qm_name = getattr(mod, "quant_method", None).__class__.__name__
    if qm_name != "NoneType" and "Unquantized" not in qm_name:
        return
    if mod.weight.ndim != 2 or mod.weight.dtype != torch.bfloat16:
        return

    from vllm_omni_torchtpu.kernels.megakernels import wan_kn_tile_pack

    orig_forward = mod.forward
    return_bias = bool(getattr(mod, "return_bias", False))
    skip_bias_add = bool(getattr(mod, "skip_bias_add", False))

    def _kn_forward(x: torch.Tensor) -> Any:
        if (
            not isinstance(x, torch.Tensor)
            or x.device.type != "tpu"
            or x.ndim != 3
            or x.dtype != torch.bfloat16
            or torch.compiler.is_compiling()
        ):
            return orig_forward(x)
        w_kn = wan_kn_tile_pack.packed_kn_2d(mod, replace=replace_weights)
        bias = getattr(mod, "bias", None)
        if bias is not None and not skip_bias_add:
            out = _wan_kn_linear_op(has_bias=True)(x, w_kn, bias)
            out_bias = None
        else:
            out = _wan_kn_linear_op(has_bias=False)(x, w_kn)
            out_bias = bias
        if return_bias:
            return out, out_bias
        return out

    setattr(_kn_forward, _KN_LINEAR_WRAPPED, True)
    mod._tpu_orig_kn_forward = orig_forward
    mod.forward = _kn_forward


def patch_wan_kn_linear_pack() -> None:
    """Pre-pack wide ``WanTransformerBlock`` linear weights in-place as ``(K, N)``."""
    if not env_bool(WAN_KN_PACK_ENV, False)():
        return

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    if getattr(WanTransformerBlock.forward, _KN_PATCHED, False):
        return

    raw_targets = os.environ.get(
        f"{WAN_KN_PACK_ENV}_TARGETS", "qkv,ffn_up,ffn_dn"
    ).strip()
    targets = {t.strip().lower() for t in raw_targets.split(",") if t.strip()}
    if env_bool(WAN_MK_FFN_ENV, False)():
        targets.discard("ffn_up")
        targets.discard("ffn_dn")
    if env_bool("VLLM_OMNI_TPU_WAN_MK_QKV", False)():
        targets.discard("qkv")
    if env_bool("VLLM_OMNI_TPU_WAN_MK_OPROJ_XATTN", False)():
        targets.discard("to_out1")
    if not targets:
        return

    replace_weights = _env_int(WAN_KN_PACK_ENV, "REPLACE_WEIGHTS", 1) == 1
    orig_forward = WanTransformerBlock.forward

    def _kn_block_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not getattr(self, _KN_INSTALLED, False):
            if "qkv" in targets:
                attn1 = getattr(self, "attn1", None)
                _wrap_kn_linear(
                    getattr(attn1, "to_qkv", None), replace_weights=replace_weights
                )
            if "ffn_up" in targets:
                ffn = getattr(self, "ffn", None)
                net0 = getattr(ffn, "net_0", None)
                _wrap_kn_linear(
                    getattr(net0, "proj", None), replace_weights=replace_weights
                )
            if "ffn_dn" in targets:
                ffn = getattr(self, "ffn", None)
                _wrap_kn_linear(
                    getattr(ffn, "net_2", None), replace_weights=replace_weights
                )
            if "to_out1" in targets:
                attn1 = getattr(self, "attn1", None)
                to_out = getattr(attn1, "to_out", None)
                if to_out is not None and len(to_out) > 0:
                    _wrap_kn_linear(to_out[0], replace_weights=replace_weights)
            if "cross_q" in targets:
                attn2 = getattr(self, "attn2", None)
                _wrap_kn_linear(
                    getattr(attn2, "to_q", None), replace_weights=replace_weights
                )
            if "to_out2" in targets:
                attn2 = getattr(self, "attn2", None)
                to_out = getattr(attn2, "to_out", None)
                if to_out is not None and len(to_out) > 0:
                    _wrap_kn_linear(to_out[0], replace_weights=replace_weights)
            setattr(self, _KN_INSTALLED, True)
        return orig_forward(self, *args, **kwargs)

    setattr(_kn_block_forward, _KN_PATCHED, True)
    WanTransformerBlock.forward = _kn_block_forward
    logger.info(
        "Applied TPU patch: %s (in-place (K,N) weight pack, targets=%s, replace=%s).",
        WAN_KN_PACK_ENV,
        sorted(targets),
        replace_weights,
    )


def patch_wan_ffn_megakernel() -> None:
    """Applies opt-in Track B1 (FFN megakernel) and Track B2 ((K, N) pack) patches."""
    patch_wan_kn_linear_pack()

    if not env_bool(WAN_MK_FFN_ENV, False)():
        return

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    if getattr(WanTransformerBlock.forward, _PATCHED, False):
        return

    mode = os.environ.get(f"{WAN_MK_FFN_ENV}_MODE", "nouter_hybrid").strip().lower()
    if mode not in ("nouter_hybrid", "nouter_pallas", "mouter"):
        raise ValueError(
            f"Unknown {WAN_MK_FFN_ENV}_MODE={mode!r}; expected "
            "'nouter_hybrid', 'nouter_pallas', or 'mouter'."
        )
    if mode == "mouter":
        cfg = _mouter_tiling()
    else:
        cfg = _nouter_cfg(hybrid_xla_up=(mode == "nouter_hybrid"))
    weights_kn = _env_int(WAN_MK_FFN_ENV, "KN", 1) == 1
    replace_weights = _env_int(WAN_MK_FFN_ENV, "REPLACE_WEIGHTS", 1) == 1
    orig_forward = WanTransformerBlock.forward

    def _mk_ffn_block_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not getattr(self, _INSTALLED, False):
            _install_ffn(
                self,
                mode=mode,
                cfg=cfg,
                weights_kn=weights_kn,
                replace_weights=replace_weights,
            )
        return orig_forward(self, *args, **kwargs)

    setattr(_mk_ffn_block_forward, _PATCHED, True)
    WanTransformerBlock.forward = _mk_ffn_block_forward
    logger.info(
        "Applied TPU patch: %s (mode=%s, weights_kn=%s, replace=%s, %s).",
        WAN_MK_FFN_ENV,
        mode,
        weights_kn,
        replace_weights,
        cfg,
    )
