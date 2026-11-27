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
"""Opt-in wiring of the fused Wan FFN megakernel into ``WanTransformerBlock``.

Enabled by ``VLLM_OMNI_TPU_WAN_MK_FFN=1`` (off by default). Every block
forward variant in this package ends with the same three expressions::

    norm_hidden_states = self.norm3(hidden_states, c_scale, c_shift).type_as(...)
    hidden_states = (hidden_states + self.ffn(norm_hidden_states) * c_gate).type_as(...)

The megakernel computes all of that in one call, but ``c_gate`` and the
residual are only visible in the block forward, which other patches own. So
instead of re-implementing the forward, ``norm3`` and ``ffn`` are replaced per
block by deferring stand-ins:

- ``norm3(x, scale, shift)`` records its arguments and returns ``x`` untouched.
- ``ffn(x)`` returns a ``_PendingFfn``; ``pending * gate`` records the gate and
  ``x + pending`` (``__radd__``) runs the megakernel on ``(x, scale, shift,
  gate)`` and returns the real tensor.

If the expression is used in any other shape, ``_PendingFfn`` raises instead of
guessing. Unsupported inputs (not on TPU, not bf16, S not a multiple of the
row tile, or under ``torch.compile``) fall back to the original modules.

Tiling knobs (all optional): ``VLLM_OMNI_TPU_WAN_MK_FFN_BM`` / ``_BF`` /
``_NC`` / ``_ROWBUF`` / ``_VMEM_MIB`` / ``_LP``, and ``_KN=0`` to stream the
``nn.Linear`` ``(N, K)`` weights directly instead of the chunk-major
``(K, N)`` packs (the packs cost one extra copy of both FFN weights in HBM).
"""

from __future__ import annotations

import os
from typing import Any

import torch
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

WAN_MK_FFN_ENV = "VLLM_OMNI_TPU_WAN_MK_FFN"
_PATCHED = "_tpu_wan_mk_ffn_patched"
_INSTALLED = "_tpu_wan_mk_ffn_installed"
# Flags the norm3 wrappers in patches/__init__.py check before wrapping
# norm3.forward; setting them keeps this stand-in outermost.
_FOREIGN_NORM3_FLAGS = (
    "_tpu_wan_fused_norm_adaln_wrapped",
    "_tpu_wan_norm3_dminor_fenced",
)


def _env_int(suffix: str, default: int) -> int:
    return int(os.environ.get(f"{WAN_MK_FFN_ENV}_{suffix}", default))


def _tiling() -> Any:
    from vllm_omni_torchtpu.kernels.megakernels.ffn_fused import FfnTiling

    return FfnTiling(
        bm=_env_int("BM", 512),
        bf=_env_int("BF", 512),
        nc=_env_int("NC", 1280),
        row_buffers=_env_int("ROWBUF", 2),
        vmem_limit_bytes=_env_int("VMEM_MIB", 62) * 1024 * 1024,
        lp_scheduler=_env_int("LP", 0) == 1,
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


def _install(block: Any, tiling: Any, weights_kn: bool) -> None:
    """Replaces ``block.norm3`` / ``block.ffn`` forwards with deferring ones."""
    from vllm_omni_torchtpu.kernels.megakernels import wan_kn_tile_pack
    from vllm_omni_torchtpu.kernels.megakernels.ffn_fused import wan_ffn_fused_op

    norm3, ffn = block.norm3, block.ffn
    up, dn = ffn.net_0.proj, ffn.net_2
    orig_norm3, orig_ffn = norm3.forward, ffn.forward
    eps = float(norm3.eps)
    pending: dict[str, Any] = {}

    def _supported(x: Any) -> bool:
        return (
            isinstance(x, torch.Tensor)
            and x.device.type == "tpu"
            and x.ndim == 3
            and x.dtype == torch.bfloat16
            and x.shape[1] % tiling.bm == 0
            and up.bias is not None
            and dn.bias is not None
            and not torch.compiler.is_compiling()
        )

    def _run(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        scale, shift = pending.pop("mod")
        if weights_kn:
            w_up = wan_kn_tile_pack.packed_weight(up, tiling.bf, chunk_axis="n")
            w_dn = wan_kn_tile_pack.packed_weight(dn, tiling.bf, chunk_axis="k")
        else:
            w_up, w_dn = up.weight, dn.weight
        op = wan_ffn_fused_op(weights_kn, tiling)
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


def patch_wan_ffn_megakernel() -> None:
    """Routes ``WanTransformerBlock``'s FFN sub-block through the megakernel."""
    if not env_bool(WAN_MK_FFN_ENV, False)():
        return

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    if getattr(WanTransformerBlock.forward, _PATCHED, False):
        return

    orig_forward = WanTransformerBlock.forward
    tiling = _tiling()
    weights_kn = _env_int("KN", 1) == 1

    def _mk_ffn_block_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not getattr(self, _INSTALLED, False):
            _install(self, tiling, weights_kn)
        return orig_forward(self, *args, **kwargs)

    setattr(_mk_ffn_block_forward, _PATCHED, True)
    WanTransformerBlock.forward = _mk_ffn_block_forward
    logger.info(
        "Applied TPU patch: %s (fused FFN megakernel, weights_kn=%s, %s).",
        WAN_MK_FFN_ENV,
        weights_kn,
        tiling,
    )
