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
"""TPU runtime patch for lane-dense output padding on Wan VAE ``conv_out``.

Gated behind the opt-in ``VLLM_OMNI_WAN_VAE_CONV_PAD=1`` environment variable
(default OFF).

On TPU, 3D convolutions with ``out_channels=3`` under-utilize the 128-lane
vector unit. Zero-padding the weights and bias of ``out_channels=3``
``WanCausalConv3d`` layers (the 96 -> 3 decoder ``conv_out``) to 128 output
channels and slicing ``out[:, :3]`` executes at full lane width while keeping
the output numerically equivalent (~81 dB PSNR).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    import torch

logger = init_logger(__name__)

ENV = "VLLM_OMNI_WAN_VAE_CONV_PAD"
_CONV_OUT_LANE_PADDING_PATCHED = "_tpu_conv_out_lane_padding_patched"
_TPU_LANE_WIDTH = 128


def _storage_data_ptr(tensor: torch.Tensor) -> int:
    try:
        return int(tensor.untyped_storage().data_ptr())
    except RuntimeError:
        return int(tensor.data_ptr())


def _tensor_cache_key(tensor: torch.Tensor | None) -> tuple[Any, ...] | None:
    if tensor is None:
        return None
    version = None if tensor.is_inference() else tensor._version
    return (_storage_data_ptr(tensor), tensor.dtype, version)


def apply_wan_vae_conv_pad_patch() -> bool:
    """Install 128-lane output padding on ``WanCausalConv3d._conv_forward``.

    Returns:
        True if the patch was installed, False if disabled, already applied,
        or skipped due to upstream API drift.
    """
    if not env_bool(ENV, False)():
        return False

    import torch
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d

    orig_conv_forward = getattr(WanCausalConv3d, "_conv_forward", None)
    if not callable(orig_conv_forward):
        logger.warning(
            "Skipping TPU patch apply_wan_vae_conv_pad_patch: "
            "WanCausalConv3d._conv_forward is missing."
        )
        return False
    if getattr(orig_conv_forward, _CONV_OUT_LANE_PADDING_PATCHED, False):
        return False

    def _lane_dense_conv_forward(
        self: Any,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        if (
            self.out_channels != 3
            or self.groups != 1
            or weight.shape[0] != 3
            or torch.is_grad_enabled()
        ):
            return orig_conv_forward(self, input, weight, bias)

        weight_src = (
            _tensor_cache_key(weight),
            _tensor_cache_key(bias),
        )
        if self._tpu_padded_weight_src != weight_src:
            pad_rows = _TPU_LANE_WIDTH - weight.shape[0]
            self._tpu_padded_weight = torch.cat(
                [weight, weight.new_zeros((pad_rows, *weight.shape[1:]))], dim=0
            )
            self._tpu_padded_bias = (
                None
                if bias is None
                else torch.cat([bias, bias.new_zeros(pad_rows)], dim=0)
            )
            if weight.device.type == "tpu":
                sync_tensors = [self._tpu_padded_weight]
                if self._tpu_padded_bias is not None:
                    sync_tensors.append(self._tpu_padded_bias)
                synchronize_tensors(sync_tensors, wait=False)
            self._tpu_padded_weight_src = weight_src
        out = orig_conv_forward(
            self, input, self._tpu_padded_weight, self._tpu_padded_bias
        )
        return out[:, : self.out_channels]

    setattr(_lane_dense_conv_forward, _CONV_OUT_LANE_PADDING_PATCHED, True)
    # Known initial value for the per-module cache key; instances shadow it.
    WanCausalConv3d._tpu_padded_weight_src = None
    WanCausalConv3d._tpu_orig_conv_forward = orig_conv_forward
    WanCausalConv3d._conv_forward = _lane_dense_conv_forward
    logger.info(
        "Applied TPU patch: lane-dense output padding for the Wan VAE conv_out."
    )
    return True
