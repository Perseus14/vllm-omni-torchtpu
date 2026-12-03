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
"""TPU runtime patch for device-side fused ``uint8`` video output conversion.

Stock ``vllm_omni`` leaves ``VideoOutputTransportConfig.enable_device_postprocess``
disabled by default, so rank 0 transfers a full ``[B, C, T, H, W]`` ``bfloat16``
tensor over D2H/SHM, widens and transposes it to ``float32`` on the engine CPU,
and callers then convert that ``float32`` array to ``uint8`` on CPU.

When ``VLLM_OMNI_WAN_UINT8_OUTPUT=1`` (default OFF) is set, this module patches:
- ``device_reduction.reduce_video_to_uint8_frames`` to execute the denormalize,
  ``BCTHW -> BTHWC`` transpose, ``[0, 255]`` scaling, rounding, and ``uint8``
  cast in a single fused ``pallas.jax_op`` on TPU devices (with the upstream
  PyTorch path kept on CPU).
- ``device_reduction.prepare_diffusion_media_for_transport`` (and the binding in
  ``diffusion_model_runner``) to enable device ``uint8`` preparation for
  ``output_type="np"`` requests without pending float consumers.

.. note::
   Enabling ``VLLM_OMNI_WAN_UINT8_OUTPUT=1`` changes the finalized
   ``output_type="np"`` return array from ``float32`` in ``[0.0, 1.0]`` to
   ``uint8`` in ``[0, 255]`` (via ``VideoTensorEncoding.UINT8_FRAMES``).
   Callers that expect ``float32`` outputs must leave this flag OFF.
"""

from __future__ import annotations

import functools
import inspect
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    import jax
    import torch

logger = init_logger(__name__)

ENV = "VLLM_OMNI_WAN_UINT8_OUTPUT"

_UINT8_REDUCE_PATCHED = "_tpu_wan_uint8_reduce_patched"
_UINT8_PREPARE_PATCHED = "_tpu_wan_uint8_prepare_patched"
_ORIG_REDUCE_ATTR = "_tpu_wan_orig_reduce_video_to_uint8_frames"
_ORIG_PREPARE_ATTR = "_tpu_wan_orig_prepare_diffusion_media_for_transport"
_REDUCE_REQUIRED_PARAMS = frozenset({"video", "do_denormalize", "preserve_input_dtype"})
_PREPARE_REQUIRED_PARAMS = frozenset({"media", "od_config", "sampling_params"})


def video_to_uint8_jax(
    video: jax.Array,
    do_denormalize: bool = True,
    preserve_input_dtype: bool = False,
) -> jax.Array:
    """Convert ``BCTHW`` normalized float video to ``BTHWC`` ``uint8`` in one graph.

    Matches ``device_reduction.reduce_video_to_uint8_frames`` arithmetic for both
    ``preserve_input_dtype=False`` (promote to ``float32`` before denormalize,
    matching ``VideoProcessor``) and ``True`` (denormalize in the decoded dtype
    before ``float32`` scaling).
    """
    import jax.numpy as jnp

    if preserve_input_dtype:
        x = video
        lo = jnp.asarray(0.0, x.dtype)
        hi = jnp.asarray(1.0, x.dtype)
        if do_denormalize:
            half = jnp.asarray(0.5, x.dtype)
            x = jnp.clip(x * half + half, lo, hi)
        else:
            x = jnp.clip(x, lo, hi)
        x = jnp.transpose(x, (0, 2, 3, 4, 1)).astype(jnp.float32)
    else:
        x = jnp.transpose(video.astype(jnp.float32), (0, 2, 3, 4, 1))
        if do_denormalize:
            x = jnp.clip(x * 0.5 + 0.5, 0.0, 1.0)
        else:
            x = jnp.clip(x, 0.0, 1.0)

    return jnp.clip(jnp.round(x * 255.0), 0.0, 255.0).astype(jnp.uint8)


@functools.cache
def _get_video_to_uint8_op() -> Any:
    import jax
    import torch
    from torch_tpu._internal import pallas

    def _op_fn(
        video: jax.Array,
        do_denormalize: bool,
        preserve_input_dtype: bool,
    ) -> jax.Array:
        return video_to_uint8_jax(
            video,
            do_denormalize=do_denormalize,
            preserve_input_dtype=preserve_input_dtype,
        )

    _op_fn.__annotations__ = {
        "video": jax.Array,
        "do_denormalize": bool,
        "preserve_input_dtype": bool,
        "return": jax.Array,
    }
    op = pallas.jax_op("vllm_omni_torchtpu::video_to_uint8", _op_fn)

    def _fake(
        video: torch.Tensor,
        do_denormalize: bool,
        preserve_input_dtype: bool,
    ) -> torch.Tensor:
        del do_denormalize, preserve_input_dtype
        b, c, t, h, w = video.shape
        return video.new_empty((b, t, h, w, c), dtype=torch.uint8)

    op.register_fake(_fake)
    return op


def _fast_reduce_video_to_uint8_frames(
    video: torch.Tensor,
    *,
    do_denormalize: bool = True,
    preserve_input_dtype: bool = False,
) -> torch.Tensor:
    import torch
    from vllm_omni.diffusion.postprocess import device_reduction

    orig_reduce = getattr(device_reduction, _ORIG_REDUCE_ATTR)
    if (
        video.device.type != "tpu"
        or torch.is_grad_enabled()
        or video.ndim != 5
        or video.numel() == 0
    ):
        return orig_reduce(
            video,
            do_denormalize=do_denormalize,
            preserve_input_dtype=preserve_input_dtype,
        )

    return _get_video_to_uint8_op()(
        video.contiguous(),
        bool(do_denormalize),
        bool(preserve_input_dtype),
    )


class _OdConfigWithDevicePostprocess:
    """Proxy ``od_config`` enabling device video postprocess."""

    def __init__(self, od_config: Any) -> None:
        self._od_config = od_config
        self.video_output_transport = SimpleNamespace(enable_device_postprocess=True)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._od_config, name)


def _fast_prepare_diffusion_media_for_transport(
    media: Any,
    *,
    od_config: Any,
    sampling_params: Any = None,
) -> Any:
    from vllm_omni.diffusion.postprocess import device_reduction

    orig_prepare = getattr(device_reduction, _ORIG_PREPARE_ATTR)
    transport_cfg = getattr(od_config, "video_output_transport", None)
    if getattr(transport_cfg, "enable_device_postprocess", False):
        return orig_prepare(
            media,
            od_config=od_config,
            sampling_params=sampling_params,
        )

    return orig_prepare(
        media,
        od_config=_OdConfigWithDevicePostprocess(od_config),
        sampling_params=sampling_params,
    )


def _has_required_params(fn: Any, required: frozenset[str]) -> bool:
    if not callable(fn):
        return False
    try:
        params = set(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return False
    return required.issubset(params)


def apply_wan_uint8_output_patch() -> bool:
    """Install device-side fused ``uint8`` video transport when enabled by env.

    Returns:
        True if the hooks were installed, False if disabled, already applied,
        or skipped due to upstream API drift.
    """
    if not env_bool(ENV, False)():
        return False

    from vllm_omni.diffusion.postprocess import device_reduction
    from vllm_omni.diffusion.worker import diffusion_model_runner

    orig_reduce = getattr(device_reduction, "reduce_video_to_uint8_frames", None)
    orig_prepare = getattr(
        device_reduction, "prepare_diffusion_media_for_transport", None
    )
    if not _has_required_params(
        orig_reduce, _REDUCE_REQUIRED_PARAMS
    ) or not _has_required_params(orig_prepare, _PREPARE_REQUIRED_PARAMS):
        logger.warning(
            "Skipping TPU patch apply_wan_uint8_output_patch: "
            "vllm_omni.diffusion.postprocess.device_reduction API drifted."
        )
        return False

    changed = False
    if not getattr(orig_reduce, _UINT8_REDUCE_PATCHED, False):
        setattr(device_reduction, _ORIG_REDUCE_ATTR, orig_reduce)
        setattr(_fast_reduce_video_to_uint8_frames, _UINT8_REDUCE_PATCHED, True)
        device_reduction.reduce_video_to_uint8_frames = (
            _fast_reduce_video_to_uint8_frames
        )
        changed = True

    if not getattr(orig_prepare, _UINT8_PREPARE_PATCHED, False):
        setattr(device_reduction, _ORIG_PREPARE_ATTR, orig_prepare)
        setattr(
            _fast_prepare_diffusion_media_for_transport,
            _UINT8_PREPARE_PATCHED,
            True,
        )
        device_reduction.prepare_diffusion_media_for_transport = (
            _fast_prepare_diffusion_media_for_transport
        )
        if hasattr(diffusion_model_runner, "prepare_diffusion_media_for_transport"):
            diffusion_model_runner.prepare_diffusion_media_for_transport = (
                _fast_prepare_diffusion_media_for_transport
            )
        changed = True

    if changed:
        logger.info(
            "Applied TPU patch: device-side fused uint8 video output conversion."
        )
    return changed
