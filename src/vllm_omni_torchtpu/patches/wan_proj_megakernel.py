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
"""Opt-in Wan2.2 Pallas fused projection megakernels (``norm1+to_qkv`` & ``to_out``).

Off by default. Enable with ``VLLM_OMNI_TPU_WAN_MK_PROJ=1``. Routes
``WanTransformerBlock``'s attention projections through ``proj_nouter_v2``:

1. ``norm1 + AdaLN1 -> attn1.to_qkv`` (``K=5120, N=15360``) via
   ``wan_norm_proj_v2_op``.
2. ``attn1.to_out + bias + gate_msa * residual`` (``K=5120, N=5120``) via
   ``wan_out_proj_v2_op``.
3. ``attn2.to_out + bias + residual`` (``K=5120, N=5120``) via
   ``wan_out_proj_nogate_v2_op``.

Handles non-512-multiple sequence lengths (such as ``S = 18900`` on ``c2r4``)
by zero-padding inside the JAX ops and slicing ``[:, :S, :]`` back. Falls back
to the stock PyTorch path for tiny sequences (``S < bm``), non-BF16 inputs,
TI2V per-token modulation, TP-sharded or quantized layers, VSA
``to_gate_compress``, active dropout, or autograd.
"""

from __future__ import annotations

from typing import Any

import torch
from vllm_torchtpu.envs import env_bool, env_int
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

WAN_MK_PROJ_ENV = "VLLM_OMNI_TPU_WAN_MK_PROJ"
_PATCHED = "_tpu_wan_mk_proj_patched"
_ORIG_ATTR = "_tpu_wan_mk_proj_orig_forward"
_INSTALLED = "_tpu_wan_mk_proj_installed"


def _proj_cfg() -> Any:
    from vllm_omni_torchtpu.kernels.megakernels.proj_nouter_v2 import (
        ProjNOuterV2Config,
    )

    bn_qkv = env_int(f"{WAN_MK_PROJ_ENV}_BN_QKV", 1536)()
    bm_out = env_int(f"{WAN_MK_PROJ_ENV}_BM_OUT", 512)()
    bn_out = env_int(f"{WAN_MK_PROJ_ENV}_BN_OUT", 1024)()
    default_sub_n_qkv = 512 if bn_qkv % 512 == 0 else 256
    default_sub_m_out = 512 if bm_out % 512 == 0 else 256
    default_sub_n_out = 512 if bn_out % 512 == 0 else 256
    sub_m_out = env_int(f"{WAN_MK_PROJ_ENV}_SUB_M_OUT", default_sub_m_out)()
    sub_n_out = env_int(f"{WAN_MK_PROJ_ENV}_SUB_N_OUT", default_sub_n_out)()
    default_pf = bm_out % sub_m_out == 0 and bn_out % sub_n_out == 0
    return ProjNOuterV2Config(
        bm_qkv=env_int(f"{WAN_MK_PROJ_ENV}_BM_QKV", 512)(),
        bn_qkv=bn_qkv,
        bk_qkv=env_int(f"{WAN_MK_PROJ_ENV}_BK_QKV", 1024)(),
        w_buf_qkv=env_int(f"{WAN_MK_PROJ_ENV}_WBUF_QKV", 2)(),
        sub_n_qkv=env_int(f"{WAN_MK_PROJ_ENV}_SUB_N_QKV", default_sub_n_qkv)(),
        ep_rows_qkv=env_int(f"{WAN_MK_PROJ_ENV}_EP_QKV", 64)(),
        norm_rows=env_int(f"{WAN_MK_PROJ_ENV}_NORM_ROWS", 16)(),
        snake_qkv=env_bool(f"{WAN_MK_PROJ_ENV}_SNAKE_QKV", True)(),
        f32_bias_qkv=env_bool(f"{WAN_MK_PROJ_ENV}_F32_BIAS_QKV", False)(),
        one_pass_norm=env_bool(f"{WAN_MK_PROJ_ENV}_NORM_1PASS", True)(),
        bm_out=bm_out,
        bn_out=bn_out,
        bk_out=env_int(f"{WAN_MK_PROJ_ENV}_BK_OUT", 1024)(),
        w_buf_out=env_int(f"{WAN_MK_PROJ_ENV}_WBUF_OUT", 1)(),
        ep_rows_out=env_int(f"{WAN_MK_PROJ_ENV}_EP_OUT", 64)(),
        sub_m_out=sub_m_out,
        sub_n_out=sub_n_out,
        prefetch_w_out=env_bool(f"{WAN_MK_PROJ_ENV}_PREFETCH_W_OUT", default_pf)(),
        vmem_limit_bytes=env_int(f"{WAN_MK_PROJ_ENV}_VMEM_MIB", 59)() * 1024 * 1024,
        lp_scheduler=env_bool(f"{WAN_MK_PROJ_ENV}_LP", False)(),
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


def _weight_released(mod: Any) -> bool:
    w = getattr(mod, "weight", None)
    return isinstance(w, torch.Tensor) and w.numel() == 0


def _dropout_is_noop(dropout: Any) -> bool:
    if dropout is None:
        return True
    p = float(getattr(dropout, "p", 0.0))
    return p == 0.0 or not bool(getattr(dropout, "training", False))


class _PendingGatedProj:
    """Deferred ``attn1.to_out(a)`` resolved by ``x_res + pending * gate``."""

    def __init__(self, run: Any, x_res: torch.Tensor, fallback: Any) -> None:
        self._run = run
        self._x_res = x_res
        self._fallback = fallback
        self._gate: torch.Tensor | None = None

    def materialize_fallback(self) -> torch.Tensor:
        return self._fallback()

    def __mul__(self, gate: torch.Tensor) -> _PendingGatedProj:
        if self._gate is not None:
            raise RuntimeError(f"{WAN_MK_PROJ_ENV}: attn1 output was gated twice.")
        self._gate = gate
        return self

    def __radd__(self, x: torch.Tensor) -> torch.Tensor:
        if x is not self._x_res or self._gate is None:
            raise RuntimeError(
                f"{WAN_MK_PROJ_ENV}: the block forward is not "
                "`hidden + attn1(...) * gate`; unset "
                f"{WAN_MK_PROJ_ENV} for this model."
            )
        return self._run(x, self._gate)


class _PendingResidualProj:
    """Deferred ``attn2.to_out(a)`` resolved by ``x_res + pending``."""

    def __init__(self, run: Any, x_res: torch.Tensor, fallback: Any) -> None:
        self._run = run
        self._x_res = x_res
        self._fallback = fallback

    def materialize_fallback(self) -> torch.Tensor:
        return self._fallback()

    def __radd__(self, x: torch.Tensor) -> torch.Tensor:
        if x is not self._x_res:
            raise RuntimeError(
                f"{WAN_MK_PROJ_ENV}: the block forward is not "
                "`hidden + attn2(...)`; unset "
                f"{WAN_MK_PROJ_ENV} for this model."
            )
        return self._run(x)


def _install_proj(
    block: Any,
    *,
    cfg: Any,
    replace_weights: bool,
    enable_qkv: bool,
    enable_attn1_out: bool,
    enable_attn2_out: bool,
) -> None:
    """Install deferring hooks for Wan attention projections on ``block``."""
    from vllm_omni_torchtpu.kernels.megakernels import wan_kn_tile_pack
    from vllm_omni_torchtpu.kernels.megakernels.proj_nouter_v2 import (
        wan_norm_proj_v2_op,
        wan_out_proj_nogate_v2_op,
        wan_out_proj_v2_op,
    )

    setattr(block, _INSTALLED, True)

    norm1 = getattr(block, "norm1", None)
    attn1 = getattr(block, "attn1", None)
    to_qkv = getattr(attn1, "to_qkv", None)
    to_out1 = getattr(attn1, "to_out", None)
    dropout1 = getattr(attn1, "dropout", None)

    norm2 = getattr(block, "norm2", None)
    attn2 = getattr(block, "attn2", None)
    to_out2 = getattr(attn2, "to_out", None)
    dropout2 = getattr(attn2, "dropout", None)

    # ---- Hook 1 & 2: norm1 + attn1.to_qkv & attn1.to_out + gate * residual ----
    can_hook_qkv = (
        enable_qkv
        and norm1 is not None
        and not getattr(norm1, "elementwise_affine", True)
        and attn1 is not None
        and getattr(attn1, "to_gate_compress", None) is None
        and to_qkv is not None
        and getattr(to_qkv, "bias", None) is not None
    )
    can_hook_out1 = (
        enable_attn1_out
        and norm1 is not None
        and attn1 is not None
        and to_out1 is not None
        and getattr(to_out1, "bias", None) is not None
    )

    if can_hook_qkv:
        eps1 = float(getattr(norm1, "eps", 1e-6))
        qkv_out_dim = int(to_qkv.bias.shape[0])
        dim1 = int(getattr(attn1, "dim", qkv_out_dim // 3))
        if eps1 <= 0 or dim1 % cfg.bk_qkv != 0 or qkv_out_dim % cfg.bn_qkv != 0:
            can_hook_qkv = False
    else:
        eps1 = 1e-6
        dim1 = int(getattr(attn1, "dim", 0)) if attn1 is not None else 0

    if can_hook_out1:
        out1_dim = int(to_out1.bias.shape[0])
        in1_dim = int(getattr(attn1, "inner_dim", out1_dim))
        if in1_dim % cfg.bk_out != 0 or out1_dim % cfg.bn_out != 0:
            can_hook_out1 = False
    else:
        out1_dim = 0
        in1_dim = 0

    if can_hook_qkv or can_hook_out1:
        orig_norm1 = norm1.forward
        pending_qkv: dict[str, Any] = {}
        pending_out1: dict[str, Any] = {}

        def _qkv_unsupported_reason(x: Any, scale: Any, shift: Any) -> str | None:
            if not can_hook_qkv:
                return "qkv fusion disabled"
            if torch.is_grad_enabled():
                return "autograd is enabled"
            if getattr(attn1, "to_qkv", None) is not to_qkv:
                return "attn1.to_qkv was replaced (e.g. LoRA wrapper)"
            if getattr(attn1, "to_gate_compress", None) is not None:
                return "VSA to_gate_compress is active"
            if not isinstance(x, torch.Tensor) or x.device.type != "tpu":
                return "hidden_states is not on TPU"
            if x.ndim != 3 or x.dtype != torch.bfloat16:
                return f"hidden_states shape={tuple(x.shape)} dtype={x.dtype}"
            if x.shape[0] <= 0 or x.shape[1] < cfg.bm_qkv or x.shape[2] != dim1:
                return f"hidden_states shape {tuple(x.shape)} ineligible"
            if not _is_broadcast_mod(scale, x.shape[0], dim1) or not _is_broadcast_mod(
                shift, x.shape[0], dim1
            ):
                return "modulation scale/shift not broadcastable BF16/FP32 on TPU"
            if getattr(to_qkv, "tp_size", 1) != 1:
                return "tensor parallelism (tp_size != 1)"
            if not _is_unquantized(to_qkv):
                return "quantized to_qkv layer"
            if not _has_valid_weight(to_qkv, subchunks=False):
                return "invalid or missing BF16 2D weight"
            if not _has_valid_bias(to_qkv, x.device):
                return "invalid or non-BF16 bias"
            if torch.compiler.is_compiling():
                return "torch.compiler.is_compiling() is True"
            return None

        def _out_unsupported_reason(
            a: Any, x_res: Any, mod: Any, expect_in: int, expect_out: int
        ) -> str | None:
            if torch.is_grad_enabled():
                return "autograd is enabled"
            if not isinstance(a, torch.Tensor) or a.device.type != "tpu":
                return "attn output is not on TPU"
            if a.ndim != 3 or a.dtype != torch.bfloat16:
                return f"attn output shape={tuple(a.shape)} dtype={a.dtype}"
            if a.shape[0] <= 0 or a.shape[1] < cfg.bm_out or a.shape[2] != expect_in:
                return f"attn output shape {tuple(a.shape)} ineligible"
            if (
                not isinstance(x_res, torch.Tensor)
                or x_res.device != a.device
                or x_res.dtype != torch.bfloat16
                or x_res.shape != (a.shape[0], a.shape[1], expect_out)
            ):
                return "residual shape/dtype/device mismatch"
            if getattr(mod, "tp_size", 1) != 1:
                return "tensor parallelism (tp_size != 1)"
            if not _is_unquantized(mod):
                return "quantized to_out layer"
            if not _has_valid_weight(mod, subchunks=cfg.prefetch_w_out):
                return "invalid or missing BF16 2D weight"
            if not _has_valid_bias(mod, a.device):
                return "invalid or non-BF16 bias"
            if torch.compiler.is_compiling():
                return "torch.compiler.is_compiling() is True"
            return None

        def _norm1_forward(
            x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
        ) -> Any:
            if (
                can_hook_out1
                and isinstance(x, torch.Tensor)
                and x.device.type == "tpu"
                and x.ndim == 3
                and x.dtype == torch.bfloat16
                and x.shape[1] >= cfg.bm_out
                and x.shape[2] == out1_dim
            ):
                pending_out1["x_res"] = x
            else:
                pending_out1.pop("x_res", None)

            reason = _qkv_unsupported_reason(x, scale, shift)
            if reason is not None:
                pending_qkv.pop("mod", None)
                pending_qkv.pop("x", None)
                pending_qkv["fallback_reason"] = reason
                return orig_norm1(x, scale, shift)
            pending_qkv.pop("fallback_reason", None)
            pending_qkv["mod"] = (scale, shift)
            pending_qkv["x"] = x
            return x

        norm1.forward = _norm1_forward

        if can_hook_qkv:
            orig_to_qkv = to_qkv.forward

            def _to_qkv_forward(x: torch.Tensor) -> Any:
                if "mod" not in pending_qkv or x is not pending_qkv.pop("x", None):
                    pending_qkv.pop("mod", None)
                    reason = (
                        pending_qkv.pop("fallback_reason", None)
                        or "norm1 was bypassed or input tensor changed"
                    )
                    if _weight_released(to_qkv):
                        raise RuntimeError(
                            f"{WAN_MK_PROJ_ENV}: cannot fall back to PyTorch "
                            f"attn1.to_qkv after weights were released by "
                            f"{WAN_MK_PROJ_ENV}_REPLACE_WEIGHTS=1 "
                            f"(trigger: {reason})."
                        )
                    return orig_to_qkv(x)
                scale, shift = pending_qkv.pop("mod")
                w_qkv = wan_kn_tile_pack.packed_weight(
                    to_qkv, cfg.bn_qkv, chunk_axis="n", replace=replace_weights
                )
                op = wan_norm_proj_v2_op(cfg, chunk_packed=True)
                hs = x if x.is_contiguous() else x.contiguous()
                sc = scale if scale.is_contiguous() else scale.contiguous()
                sh = shift if shift.is_contiguous() else shift.contiguous()
                qkv = op(hs, sc, sh, w_qkv, to_qkv.bias, eps1)
                return qkv, None

            to_qkv.forward = _to_qkv_forward

        if can_hook_out1:
            orig_to_out1 = to_out1.forward

            def _to_out1_forward(a: torch.Tensor) -> Any:
                x_res = pending_out1.pop("x_res", None)
                if (
                    x_res is None
                    or getattr(attn1, "to_out", None) is not to_out1
                    or not _dropout_is_noop(dropout1)
                ):
                    if _weight_released(to_out1):
                        raise RuntimeError(
                            f"{WAN_MK_PROJ_ENV}: cannot fall back to PyTorch "
                            f"attn1.to_out after weights were released by "
                            f"{WAN_MK_PROJ_ENV}_REPLACE_WEIGHTS=1."
                        )
                    return orig_to_out1(a)
                reason = _out_unsupported_reason(a, x_res, to_out1, in1_dim, out1_dim)
                if reason is not None:
                    if _weight_released(to_out1):
                        raise RuntimeError(
                            f"{WAN_MK_PROJ_ENV}: cannot fall back to PyTorch "
                            f"attn1.to_out after weights were released by "
                            f"{WAN_MK_PROJ_ENV}_REPLACE_WEIGHTS=1 "
                            f"(trigger: {reason})."
                        )
                    return orig_to_out1(a)

                def _run_out1(x_r: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
                    if not _is_broadcast_mod(gate, x_r.shape[0], x_r.shape[2]):
                        if _weight_released(to_out1):
                            raise RuntimeError(
                                f"{WAN_MK_PROJ_ENV}: cannot fall back to PyTorch "
                                f"attn1.to_out on unexpected gate shape "
                                f"{tuple(gate.shape)}."
                            )
                        return x_r + orig_to_out1(a) * gate
                    if cfg.prefetch_w_out:
                        w_out = wan_kn_tile_pack.packed_weight_subchunks(
                            to_out1,
                            cfg.bn_out,
                            cfg.sub_n_out,
                            replace=replace_weights,
                        )
                    else:
                        w_out = wan_kn_tile_pack.packed_weight(
                            to_out1,
                            cfg.bn_out,
                            chunk_axis="n",
                            replace=replace_weights,
                        )
                    op = wan_out_proj_v2_op(cfg, chunk_packed=True)
                    a_c = a if a.is_contiguous() else a.contiguous()
                    xr_c = x_r if x_r.is_contiguous() else x_r.contiguous()
                    gt_c = gate if gate.is_contiguous() else gate.contiguous()
                    return op(a_c, xr_c, gt_c, w_out, to_out1.bias)

                return _PendingGatedProj(_run_out1, x_res, lambda: orig_to_out1(a))

            to_out1.forward = _to_out1_forward

            if dropout1 is not None:
                orig_dropout1 = dropout1.forward

                def _dropout1_forward(x: Any) -> Any:
                    if isinstance(x, _PendingGatedProj):
                        if _dropout_is_noop(dropout1):
                            return x
                        return orig_dropout1(x.materialize_fallback())
                    return orig_dropout1(x)

                dropout1.forward = _dropout1_forward

    # ---- Hook 3: attn2.to_out + bias + residual (ungated) ----
    can_hook_out2 = (
        enable_attn2_out
        and norm2 is not None
        and attn2 is not None
        and to_out2 is not None
        and getattr(to_out2, "bias", None) is not None
    )
    if can_hook_out2:
        out2_dim = int(to_out2.bias.shape[0])
        in2_dim = int(getattr(attn2, "inner_dim", out2_dim))
        if in2_dim % cfg.bk_out != 0 or out2_dim % cfg.bn_out != 0:
            can_hook_out2 = False
    else:
        out2_dim = 0
        in2_dim = 0

    if can_hook_out2:
        orig_norm2 = norm2.forward
        orig_to_out2 = to_out2.forward
        pending_out2: dict[str, Any] = {}

        def _norm2_forward(x: torch.Tensor) -> Any:
            if (
                isinstance(x, torch.Tensor)
                and x.device.type == "tpu"
                and x.ndim == 3
                and x.dtype == torch.bfloat16
                and x.shape[1] >= cfg.bm_out
                and x.shape[2] == out2_dim
            ):
                pending_out2["x_res"] = x
            else:
                pending_out2.pop("x_res", None)
            return orig_norm2(x)

        def _to_out2_forward(a: torch.Tensor) -> Any:
            x_res = pending_out2.pop("x_res", None)
            if (
                x_res is None
                or getattr(attn2, "to_out", None) is not to_out2
                or not _dropout_is_noop(dropout2)
                or torch.is_grad_enabled()
                or torch.compiler.is_compiling()
                or not isinstance(a, torch.Tensor)
                or a.device.type != "tpu"
                or a.ndim != 3
                or a.dtype != torch.bfloat16
                or a.shape[0] <= 0
                or a.shape[1] < cfg.bm_out
                or a.shape[2] != in2_dim
                or x_res.device != a.device
                or x_res.shape != (a.shape[0], a.shape[1], out2_dim)
                or getattr(to_out2, "tp_size", 1) != 1
                or not _is_unquantized(to_out2)
                or not _has_valid_weight(to_out2, subchunks=cfg.prefetch_w_out)
                or not _has_valid_bias(to_out2, a.device)
            ):
                if _weight_released(to_out2):
                    raise RuntimeError(
                        f"{WAN_MK_PROJ_ENV}: cannot fall back to PyTorch "
                        f"attn2.to_out after weights were released by "
                        f"{WAN_MK_PROJ_ENV}_REPLACE_WEIGHTS=1."
                    )
                return orig_to_out2(a)

            def _run_out2(x_r: torch.Tensor) -> torch.Tensor:
                if cfg.prefetch_w_out:
                    w_out = wan_kn_tile_pack.packed_weight_subchunks(
                        to_out2, cfg.bn_out, cfg.sub_n_out, replace=replace_weights
                    )
                else:
                    w_out = wan_kn_tile_pack.packed_weight(
                        to_out2, cfg.bn_out, chunk_axis="n", replace=replace_weights
                    )
                op = wan_out_proj_nogate_v2_op(cfg, chunk_packed=True)
                a_c = a if a.is_contiguous() else a.contiguous()
                xr_c = x_r if x_r.is_contiguous() else x_r.contiguous()
                return op(a_c, xr_c, w_out, to_out2.bias)

            return _PendingResidualProj(_run_out2, x_res, lambda: orig_to_out2(a))

        norm2.forward = _norm2_forward
        to_out2.forward = _to_out2_forward

        if dropout2 is not None:
            orig_dropout2 = dropout2.forward

            def _dropout2_forward(x: Any) -> Any:
                if isinstance(x, _PendingResidualProj):
                    if _dropout_is_noop(dropout2):
                        return x
                    return orig_dropout2(x.materialize_fallback())
                return orig_dropout2(x)

            dropout2.forward = _dropout2_forward


def patch_wan_proj_megakernel() -> bool:
    """Apply opt-in fused Pallas projection megakernel patch for Wan2.2."""
    if not env_bool(WAN_MK_PROJ_ENV, False)():
        return False

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    if getattr(WanTransformerBlock.forward, _PATCHED, False):
        return False

    cfg = _proj_cfg()
    from vllm_omni_torchtpu.kernels.diffusion_attention.block_sizes import detect_spec

    spec = detect_spec()
    if cfg.vmem_limit_bytes > spec.vmem_bytes:
        logger.warning(
            "Skipping %s: required %d MiB VMEM exceeds detected %s VMEM (%d MiB).",
            WAN_MK_PROJ_ENV,
            cfg.vmem_limit_bytes // (1024 * 1024),
            spec.name,
            spec.vmem_bytes // (1024 * 1024),
        )
        return False

    replace_weights = env_bool(f"{WAN_MK_PROJ_ENV}_REPLACE_WEIGHTS", False)()
    enable_qkv = env_bool(f"{WAN_MK_PROJ_ENV}_QKV", True)()
    enable_attn1_out = env_bool(f"{WAN_MK_PROJ_ENV}_ATTN1_OUT", True)()
    enable_attn2_out = env_bool(f"{WAN_MK_PROJ_ENV}_ATTN2_OUT", True)()

    orig_forward = getattr(WanTransformerBlock, _ORIG_ATTR, WanTransformerBlock.forward)
    setattr(WanTransformerBlock, _ORIG_ATTR, orig_forward)

    def _mk_proj_block_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not getattr(self, _INSTALLED, False):
            _install_proj(
                self,
                cfg=cfg,
                replace_weights=replace_weights,
                enable_qkv=enable_qkv,
                enable_attn1_out=enable_attn1_out,
                enable_attn2_out=enable_attn2_out,
            )
        return orig_forward(self, *args, **kwargs)

    setattr(_mk_proj_block_forward, _PATCHED, True)
    WanTransformerBlock.forward = _mk_proj_block_forward
    logger.info(
        "Applied TPU patch: %s (qkv=%s, attn1_out=%s, attn2_out=%s, replace=%s, %s).",
        WAN_MK_PROJ_ENV,
        enable_qkv,
        enable_attn1_out,
        enable_attn2_out,
        replace_weights,
        cfg,
    )
    return True
