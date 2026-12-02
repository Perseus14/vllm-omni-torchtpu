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
"""Opt-in Wan2.2 Pallas FFN megakernel (``mouter_up`` + rolling ``W_dn``).

Ported from upstream PR #54 by Jitendra Jalwaniya.

Off by default. Enable with ``VLLM_OMNI_TPU_WAN_MK_FFN=1`` (and optionally
``VLLM_OMNI_TPU_WAN_MK_FFN_NORM_1PASS=1`` for single-pass FP32 variance in
LN3, ``VLLM_OMNI_TPU_WAN_MK_FFN_MODE=mouter_up``). Routes
``WanTransformerBlock``'s ``norm3 -> ffn -> * gate + hidden`` through
``wan_ffn_nouter_v2_op`` via deferring ``norm3``/``ffn`` stand-ins.

Handles non-512-multiple sequence lengths (such as ``S = 18900`` on ``c2r4``)
by zero-padding ``x`` to ``ceil(S / 512) * 512`` inside the JAX op and
slicing ``[:, :S, :]`` back. Falls back to the stock PyTorch path for tiny
sequences (``S < 512``, e.g. component unit tests), non-BF16 inputs, TI2V
per-token modulation, TP-sharded or quantized/FP8 layers, autograd, or when
``VLLM_OMNI_WAN_MEGA_FFN=1`` is set.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

WAN_MK_FFN_ENV = "VLLM_OMNI_TPU_WAN_MK_FFN"
WAN_MEGA_FFN_ENV = "VLLM_OMNI_WAN_MEGA_FFN"
_PATCHED = "_tpu_wan_mk_ffn_patched"
_ORIG_ATTR = "_tpu_wan_mk_ffn_orig_forward"
_INSTALLED = "_tpu_wan_mk_ffn_installed"

# Flags checked by norm3 wrappers in patches/__init__.py; setting them keeps
# this stand-in outermost if other norm3 hooks are active.
_FOREIGN_NORM3_FLAGS = (
    "_tpu_wan_fused_norm_adaln_wrapped",
    "_tpu_wan_norm3_dminor_fenced",
)


def _env_int(prefix: str, suffix: str, default: int) -> int:
    return int(os.environ.get(f"{prefix}_{suffix}", default))


def _nouter_cfg() -> Any:
    from vllm_omni_torchtpu.kernels.megakernels.ffn_nouter_v2 import FfnNOuterV2Config

    bn_up = _env_int(WAN_MK_FFN_ENV, "BN_UP", 1536)
    bm_dn = _env_int(WAN_MK_FFN_ENV, "BM_DN", 512)
    bn_dn = _env_int(WAN_MK_FFN_ENV, "BN_DN", 1024)
    default_sub_n_up = 512 if bn_up % 512 == 0 else 256
    default_sub_m = 512 if bm_dn % 512 == 0 else 256
    default_sub_n = 512 if bn_dn % 512 == 0 else 256
    sub_m_dn = _env_int(WAN_MK_FFN_ENV, "SUB_M_DN", default_sub_m)
    sub_n_dn = _env_int(WAN_MK_FFN_ENV, "SUB_N_DN", default_sub_n)
    default_pf = (
        1
        if (bm_dn == 512 and bn_dn == 1024 and sub_m_dn == 512 and sub_n_dn == 512)
        else 0
    )
    return FfnNOuterV2Config(
        bm_up=_env_int(WAN_MK_FFN_ENV, "BM_UP", 512),
        bn_up=bn_up,
        bk_up=_env_int(WAN_MK_FFN_ENV, "BK_UP", 1024),
        w_buf_up=_env_int(WAN_MK_FFN_ENV, "WBUF_UP", 2),
        bm_dn=bm_dn,
        bn_dn=bn_dn,
        bk_dn=_env_int(WAN_MK_FFN_ENV, "BK_DN", 1536),
        w_buf_dn=_env_int(WAN_MK_FFN_ENV, "WBUF_DN", 1),
        ep_rows_up=_env_int(WAN_MK_FFN_ENV, "EP_UP", 64),
        ep_rows_dn=_env_int(WAN_MK_FFN_ENV, "EP_DN", 64),
        sub_m_dn=sub_m_dn,
        sub_n_dn=sub_n_dn,
        prefetch_w_dn=_env_int(WAN_MK_FFN_ENV, "PREFETCH_W_DN", default_pf) == 1,
        vmem_limit_bytes=_env_int(WAN_MK_FFN_ENV, "VMEM_MIB", 59) * 1024 * 1024,
        lp_scheduler=_env_int(WAN_MK_FFN_ENV, "LP", 0) == 1,
        gelu_impl=os.environ.get(f"{WAN_MK_FFN_ENV}_GELU", "logistic").strip(),
        sub_n_up=_env_int(WAN_MK_FFN_ENV, "SUB_N_UP", default_sub_n_up),
        norm_rows=_env_int(WAN_MK_FFN_ENV, "NORM_ROWS", 16),
        snake_up=_env_int(WAN_MK_FFN_ENV, "SNAKE_UP", 1) == 1,
        f32_bias_up=_env_int(WAN_MK_FFN_ENV, "F32_BIAS_UP", 1) == 1,
        one_pass_norm=_env_int(WAN_MK_FFN_ENV, "NORM_1PASS", 0) == 1,
    )


def _is_unquantized(mod: Any) -> bool:
    qm = getattr(mod, "quant_method", None)
    return qm is None or "Unquantized" in qm.__class__.__name__


def _is_broadcast_mod(t: Any, batch: int, dim: int) -> bool:
    if not isinstance(t, torch.Tensor) or t.device.type != "tpu":
        return False
    if t.dtype not in (torch.bfloat16, torch.float32):
        return False
    if t.ndim == 1:
        return t.shape[0] == dim
    if t.ndim == 2:
        return t.shape[0] in (1, batch) and t.shape[1] == dim
    if t.ndim == 3:
        return t.shape[0] in (1, batch) and t.shape[1] == 1 and t.shape[2] == dim
    return False


def _has_valid_weight(mod: Any, attr_name: str) -> bool:
    if getattr(mod, attr_name, None) is not None:
        return True
    w = getattr(mod, "weight", None)
    return (
        isinstance(w, torch.Tensor)
        and w.ndim == 2
        and w.numel() > 0
        and w.dtype == torch.bfloat16
    )


def _has_valid_bias(mod: Any, x_device: Any) -> bool:
    b = getattr(mod, "bias", None)
    if not isinstance(b, torch.Tensor) or b.ndim != 1 or b.dtype != torch.bfloat16:
        return False
    return not (isinstance(x_device, torch.device) and b.device != x_device)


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


def _install_ffn(block: Any, *, cfg: Any, replace_weights: bool) -> None:
    """Replace ``block.norm3`` / ``block.ffn`` forwards with deferring ones."""
    from vllm_omni_torchtpu.kernels.megakernels import wan_kn_tile_pack
    from vllm_omni_torchtpu.kernels.megakernels.ffn_nouter_v2 import (
        wan_ffn_nouter_v2_op,
    )

    setattr(block, _INSTALLED, True)
    norm3 = getattr(block, "norm3", None)
    ffn = getattr(block, "ffn", None)
    net_0 = getattr(ffn, "net_0", None)
    net_1 = getattr(ffn, "net_1", None)
    dn = getattr(ffn, "net_2", None)
    up = getattr(net_0, "proj", None)
    if (
        norm3 is None
        or getattr(norm3, "elementwise_affine", True)
        or up is None
        or dn is None
        or not isinstance(net_1, nn.Identity)
        or getattr(net_0, "approximate", None) != "tanh"
        or getattr(up, "bias", None) is None
        or getattr(dn, "bias", None) is None
    ):
        return

    eps = float(getattr(norm3, "eps", 1e-6))
    dim = int(dn.bias.shape[0])
    ffn_dim = int(up.bias.shape[0])
    if (
        eps <= 0
        or dim % cfg.bk_up != 0
        or dim % cfg.bn_dn != 0
        or ffn_dim % cfg.bn_up != 0
        or ffn_dim % cfg.bk_dn != 0
    ):
        return

    orig_norm3, orig_ffn = norm3.forward, ffn.forward
    pending: dict[str, Any] = {}
    req_bm = max(cfg.bm_up, cfg.bm_dn)
    dn_cache_attr = (
        wan_kn_tile_pack._PACKED_SUB_ATTR
        if cfg.prefetch_w_dn
        else wan_kn_tile_pack._PACKED_ATTR
    )

    def _supported(x: Any, scale: Any, shift: Any) -> bool:
        return (
            not torch.is_grad_enabled()
            and isinstance(x, torch.Tensor)
            and x.device.type == "tpu"
            and x.ndim == 3
            and x.dtype == torch.bfloat16
            and x.shape[0] > 0
            and x.shape[1] >= req_bm
            and x.shape[2] == dim
            and _is_broadcast_mod(scale, x.shape[0], dim)
            and _is_broadcast_mod(shift, x.shape[0], dim)
            and getattr(up, "tp_size", 1) == 1
            and getattr(dn, "tp_size", 1) == 1
            and not getattr(up, "_wan_fp8_active", False)
            and not getattr(dn, "_wan_fp8_active", False)
            and _is_unquantized(up)
            and _is_unquantized(dn)
            and _has_valid_weight(up, wan_kn_tile_pack._PACKED_ATTR)
            and _has_valid_weight(dn, dn_cache_attr)
            and _has_valid_bias(up, x.device)
            and _has_valid_bias(dn, x.device)
            and not torch.compiler.is_compiling()
        )

    def _run(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        scale, shift = pending.pop("mod")
        if not _is_broadcast_mod(gate, x.shape[0], x.shape[2]):
            raise RuntimeError(
                f"{WAN_MK_FFN_ENV}: unexpected gate shape {tuple(gate.shape)} "
                f"for hidden_states {tuple(x.shape)}."
            )
        w_up = wan_kn_tile_pack.packed_weight(
            up, cfg.bn_up, chunk_axis="n", replace=replace_weights
        )
        if cfg.prefetch_w_dn:
            w_dn = wan_kn_tile_pack.packed_weight_subchunks(
                dn, cfg.bn_dn, cfg.sub_n_dn, replace=replace_weights
            )
        else:
            w_dn = wan_kn_tile_pack.packed_weight(
                dn, cfg.bn_dn, chunk_axis="n", replace=replace_weights
            )
        op = wan_ffn_nouter_v2_op(cfg, chunk_packed=True)
        hs = x if x.is_contiguous() else x.contiguous()
        sc = scale if scale.is_contiguous() else scale.contiguous()
        sh = shift if shift.is_contiguous() else shift.contiguous()
        gt = gate if gate.is_contiguous() else gate.contiguous()
        return op(hs, sc, sh, gt, w_up, up.bias, w_dn, dn.bias, eps)

    def _norm3_forward(
        x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
    ) -> Any:
        if not _supported(x, scale, shift):
            pending.pop("mod", None)
            pending.pop("x", None)
            return orig_norm3(x, scale, shift)
        pending["mod"] = (scale, shift)
        pending["x"] = x
        return x

    def _ffn_forward(x: torch.Tensor) -> Any:
        if "mod" not in pending or x is not pending.pop("x", None):
            pending.pop("mod", None)
            return orig_ffn(x)
        return _PendingFfn(_run, x)

    for flag in _FOREIGN_NORM3_FLAGS:
        setattr(_norm3_forward, flag, True)
    norm3.forward = _norm3_forward
    ffn.forward = _ffn_forward


def patch_wan_ffn_megakernel() -> bool:
    """Apply opt-in ``mouter_up`` + rolling ``W_dn`` FFN megakernel patch."""
    if not env_bool(WAN_MK_FFN_ENV, False)():
        return False
    if env_bool(WAN_MEGA_FFN_ENV, False)():
        logger.info(
            "Skipping %s because %s=1 takes precedence.",
            WAN_MK_FFN_ENV,
            WAN_MEGA_FFN_ENV,
        )
        return False

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    if getattr(WanTransformerBlock.forward, _PATCHED, False):
        return False

    mode = os.environ.get(f"{WAN_MK_FFN_ENV}_MODE", "mouter_up").strip().lower()
    if mode != "mouter_up":
        raise ValueError(
            f"Unknown {WAN_MK_FFN_ENV}_MODE={mode!r}; only 'mouter_up' is supported."
        )
    cfg = _nouter_cfg()
    replace_weights = _env_int(WAN_MK_FFN_ENV, "REPLACE_WEIGHTS", 1) == 1
    orig_forward = getattr(WanTransformerBlock, _ORIG_ATTR, WanTransformerBlock.forward)
    setattr(WanTransformerBlock, _ORIG_ATTR, orig_forward)

    def _mk_ffn_block_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not getattr(self, _INSTALLED, False):
            _install_ffn(self, cfg=cfg, replace_weights=replace_weights)
        return orig_forward(self, *args, **kwargs)

    setattr(_mk_ffn_block_forward, _PATCHED, True)
    WanTransformerBlock.forward = _mk_ffn_block_forward
    logger.info(
        "Applied TPU patch: %s (mode=%s, replace=%s, %s).",
        WAN_MK_FFN_ENV,
        mode,
        replace_weights,
        cfg,
    )
    return True
