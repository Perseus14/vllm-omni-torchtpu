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
per-token modulation, TP-sharded or quantized layers, or autograd.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from vllm_torchtpu.envs import env_bool, env_int, env_with_choices
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

WAN_MK_FFN_ENV = "VLLM_OMNI_TPU_WAN_MK_FFN"
_PATCHED = "_tpu_wan_mk_ffn_patched"
_ORIG_ATTR = "_tpu_wan_mk_ffn_orig_forward"
_INSTALLED = "_tpu_wan_mk_ffn_installed"

_GELU_CHOICES = ["tanh", "logistic", "exp2"]
_MODE_CHOICES = ["mouter_up"]


def _nouter_cfg() -> Any:
    from vllm_omni_torchtpu.kernels.megakernels.ffn_nouter_v2 import FfnNOuterV2Config

    bn_up = env_int(f"{WAN_MK_FFN_ENV}_BN_UP", 1536)()
    bm_dn = env_int(f"{WAN_MK_FFN_ENV}_BM_DN", 512)()
    bn_dn = env_int(f"{WAN_MK_FFN_ENV}_BN_DN", 1024)()
    default_sub_n_up = 512 if bn_up % 512 == 0 else 256
    default_sub_m = 512 if bm_dn % 512 == 0 else 256
    default_sub_n = 512 if bn_dn % 512 == 0 else 256
    sub_m_dn = env_int(f"{WAN_MK_FFN_ENV}_SUB_M_DN", default_sub_m)()
    sub_n_dn = env_int(f"{WAN_MK_FFN_ENV}_SUB_N_DN", default_sub_n)()
    default_pf = bm_dn == 512 and bn_dn == 1024 and sub_m_dn == 512 and sub_n_dn == 512
    gelu_impl = (
        env_with_choices(
            f"{WAN_MK_FFN_ENV}_GELU",
            "logistic",
            _GELU_CHOICES,
            case_sensitive=False,
        )()
        or "logistic"
    ).lower()
    return FfnNOuterV2Config(
        bm_up=env_int(f"{WAN_MK_FFN_ENV}_BM_UP", 512)(),
        bn_up=bn_up,
        bk_up=env_int(f"{WAN_MK_FFN_ENV}_BK_UP", 1024)(),
        w_buf_up=env_int(f"{WAN_MK_FFN_ENV}_WBUF_UP", 2)(),
        bm_dn=bm_dn,
        bn_dn=bn_dn,
        bk_dn=env_int(f"{WAN_MK_FFN_ENV}_BK_DN", 1536)(),
        w_buf_dn=env_int(f"{WAN_MK_FFN_ENV}_WBUF_DN", 1)(),
        ep_rows_up=env_int(f"{WAN_MK_FFN_ENV}_EP_UP", 64)(),
        ep_rows_dn=env_int(f"{WAN_MK_FFN_ENV}_EP_DN", 64)(),
        sub_m_dn=sub_m_dn,
        sub_n_dn=sub_n_dn,
        prefetch_w_dn=env_bool(f"{WAN_MK_FFN_ENV}_PREFETCH_W_DN", default_pf)(),
        vmem_limit_bytes=env_int(f"{WAN_MK_FFN_ENV}_VMEM_MIB", 59)() * 1024 * 1024,
        lp_scheduler=env_bool(f"{WAN_MK_FFN_ENV}_LP", False)(),
        gelu_impl=gelu_impl,
        sub_n_up=env_int(f"{WAN_MK_FFN_ENV}_SUB_N_UP", default_sub_n_up)(),
        norm_rows=env_int(f"{WAN_MK_FFN_ENV}_NORM_ROWS", 16)(),
        snake_up=env_bool(f"{WAN_MK_FFN_ENV}_SNAKE_UP", True)(),
        f32_bias_up=env_bool(f"{WAN_MK_FFN_ENV}_F32_BIAS_UP", True)(),
        one_pass_norm=env_bool(f"{WAN_MK_FFN_ENV}_NORM_1PASS", False)(),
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


def _has_valid_weight(mod: Any, *, subchunks: bool) -> bool:
    from vllm_omni_torchtpu.kernels.megakernels import wan_kn_tile_pack

    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor) and w.numel() == 0:
        return wan_kn_tile_pack.has_packed_weight(mod, subchunks=subchunks)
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


def _weights_released(up: Any, dn: Any) -> bool:
    for mod in (up, dn):
        w = getattr(mod, "weight", None)
        if isinstance(w, torch.Tensor) and w.numel() == 0:
            return True
    return False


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
    norm3 = block.norm3
    ffn = block.ffn
    net_0 = ffn.net_0
    net_1 = ffn.net_1
    dn = ffn.net_2
    up = net_0.proj
    if (
        norm3.elementwise_affine
        or not isinstance(net_1, nn.Identity)
        or net_0.approximate != "tanh"
        or up.bias is None
        or dn.bias is None
    ):
        raise ValueError(
            f"{WAN_MK_FFN_ENV}: unsupported WanTransformerBlock FFN structure "
            f"(elementwise_affine={norm3.elementwise_affine}, "
            f"net_1={type(net_1).__name__}, approximate={net_0.approximate!r}, "
            f"up_bias={up.bias is not None}, dn_bias={dn.bias is not None})."
        )

    eps = float(norm3.eps)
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

    def _current_linears() -> tuple[Any, Any]:
        cur_net_0 = getattr(ffn, "net_0", None)
        return getattr(cur_net_0, "proj", None), getattr(ffn, "net_2", None)

    def _unsupported_reason(x: Any, scale: Any, shift: Any) -> str | None:
        if torch.is_grad_enabled():
            return "autograd is enabled"
        cur_up, cur_dn = _current_linears()
        if cur_up is not up or cur_dn is not dn:
            return "ffn linear submodules were replaced (e.g. LoRA wrapper)"
        if not isinstance(x, torch.Tensor) or x.device.type != "tpu":
            return "hidden_states is not on TPU"
        if x.ndim != 3 or x.dtype != torch.bfloat16:
            return (
                f"hidden_states has shape={tuple(x.shape)} dtype={x.dtype} "
                "(need 3D bfloat16)"
            )
        if x.shape[0] <= 0 or x.shape[1] < req_bm or x.shape[2] != dim:
            return (
                f"hidden_states shape {tuple(x.shape)} ineligible "
                f"(need seq_len >= {req_bm} and dim == {dim})"
            )
        if not _is_broadcast_mod(scale, x.shape[0], dim) or not _is_broadcast_mod(
            shift, x.shape[0], dim
        ):
            return (
                "modulation scale/shift is not broadcastable BF16/FP32 on TPU "
                "(e.g. TI2V 4D temb)"
            )
        if getattr(up, "tp_size", 1) != 1 or getattr(dn, "tp_size", 1) != 1:
            return "tensor parallelism (tp_size != 1)"
        if not _is_unquantized(up) or not _is_unquantized(dn):
            return "quantized linear layer"
        if not _has_valid_weight(up, subchunks=False) or not _has_valid_weight(
            dn, subchunks=cfg.prefetch_w_dn
        ):
            return "invalid or missing BF16 2D weight"
        if not _has_valid_bias(up, x.device) or not _has_valid_bias(dn, x.device):
            return "invalid or non-BF16 bias"
        if torch.compiler.is_compiling():
            return "torch.compiler.is_compiling() is True"
        return None

    def _run(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        scale, shift = pending.pop("mod")
        if not _is_broadcast_mod(gate, x.shape[0], x.shape[2]):
            if _weights_released(up, dn):
                raise RuntimeError(
                    f"{WAN_MK_FFN_ENV}: cannot fall back to PyTorch FFN after "
                    f"weights were released by {WAN_MK_FFN_ENV}_REPLACE_WEIGHTS=1 "
                    f"(trigger: unexpected gate shape {tuple(gate.shape)} for "
                    f"hidden_states {tuple(x.shape)}); unset "
                    f"{WAN_MK_FFN_ENV}_REPLACE_WEIGHTS if fallback requests "
                    "are expected."
                )
            return x + orig_ffn(orig_norm3(x, scale, shift)) * gate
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
        reason = _unsupported_reason(x, scale, shift)
        if reason is not None:
            pending.pop("mod", None)
            pending.pop("x", None)
            pending["fallback_reason"] = reason
            return orig_norm3(x, scale, shift)
        pending.pop("fallback_reason", None)
        pending["mod"] = (scale, shift)
        pending["x"] = x
        return x

    def _ffn_forward(x: torch.Tensor) -> Any:
        if "mod" not in pending or x is not pending.pop("x", None):
            pending.pop("mod", None)
            reason = (
                pending.pop("fallback_reason", None)
                or "norm3 was bypassed or input tensor changed"
            )
            cur_up, cur_dn = _current_linears()
            if _weights_released(cur_up or up, cur_dn or dn):
                raise RuntimeError(
                    f"{WAN_MK_FFN_ENV}: cannot fall back to PyTorch FFN after "
                    f"weights were released by {WAN_MK_FFN_ENV}_REPLACE_WEIGHTS=1 "
                    f"(trigger: {reason}); unset {WAN_MK_FFN_ENV}_REPLACE_WEIGHTS "
                    "if fallback requests are expected."
                )
            return orig_ffn(x)
        return _PendingFfn(_run, x)

    norm3.forward = _norm3_forward
    ffn.forward = _ffn_forward


def patch_wan_ffn_megakernel() -> bool:
    """Apply opt-in ``mouter_up`` + rolling ``W_dn`` FFN megakernel patch."""
    if not env_bool(WAN_MK_FFN_ENV, False)():
        return False

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    if getattr(WanTransformerBlock.forward, _PATCHED, False):
        return False

    mode = (
        env_with_choices(
            f"{WAN_MK_FFN_ENV}_MODE",
            "mouter_up",
            _MODE_CHOICES,
            case_sensitive=False,
        )()
        or "mouter_up"
    ).lower()
    cfg = _nouter_cfg()
    from vllm_omni_torchtpu.kernels.diffusion_attention.block_sizes import detect_spec

    spec = detect_spec()
    if cfg.vmem_limit_bytes > spec.vmem_bytes:
        logger.warning(
            "Skipping %s: required %d MiB VMEM exceeds detected %s VMEM (%d MiB).",
            WAN_MK_FFN_ENV,
            cfg.vmem_limit_bytes // (1024 * 1024),
            spec.name,
            spec.vmem_bytes // (1024 * 1024),
        )
        return False

    # Default False so fallback calls (S < 512, TI2V, autograd) retain the
    # original PyTorch weights and never crash on 0-element weight sentinels.
    replace_weights = env_bool(f"{WAN_MK_FFN_ENV}_REPLACE_WEIGHTS", False)()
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
