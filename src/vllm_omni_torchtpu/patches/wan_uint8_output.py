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
"""TPU runtime patch fusing device-side ``uint8`` video reduction into one op.

vLLM-Omni already ships device-side ``uint8`` video transport, off by default:
``--video-output-transport '{"enable_device_postprocess": true}'``
(``VideoOutputTransportConfig.enable_device_postprocess``). With it enabled,
``prepare_diffusion_media_for_transport`` calls
``device_reduction.reduce_video_to_uint8_frames`` on the decoded
``[B, C, T, H, W]`` tensor before D2H, and ``output_type="np"`` returns
``uint8`` frames in ``[0, 255]`` instead of ``float32`` in ``[0.0, 1.0]``.

When ``VLLM_OMNI_WAN_UINT8_OUTPUT=1`` (default OFF) is set, this module replaces
``device_reduction.reduce_video_to_uint8_frames`` so that, on TPU tensors, the
denormalize, ``BCTHW -> BTHWC`` transpose, ``[0, 255]`` scaling, rounding and
``uint8`` cast run as a single fused ``pallas.jax_op``. CPU tensors,
grad-enabled calls, non-5D and empty inputs use the upstream PyTorch path.

The flag does not change whether ``uint8`` transport is used or what any
request returns: that stays the operator's ``--video-output-transport``
setting. It applies to every video pipeline that reaches the upstream
reduction, not only Wan.
"""

from __future__ import annotations

import functools
import inspect
from typing import TYPE_CHECKING, Any

from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    import jax
    import torch

logger = init_logger(__name__)

ENV = "VLLM_OMNI_WAN_UINT8_OUTPUT"

_UINT8_REDUCE_PATCHED = "_tpu_wan_uint8_reduce_patched"
_REDUCE_REQUIRED_PARAMS = frozenset({"video", "do_denormalize", "preserve_input_dtype"})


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

    # ``from __future__ import annotations`` leaves string annotations, which
    # ``pallas.jax_op`` cannot resolve for the lazily imported ``jax``; give it
    # the real types.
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


def _make_fast_reduce_video_to_uint8_frames(orig_reduce: Any) -> Any:
    @functools.wraps(orig_reduce)
    def _fast_reduce_video_to_uint8_frames(
        video: torch.Tensor,
        *,
        do_denormalize: bool = True,
        preserve_input_dtype: bool = False,
    ) -> torch.Tensor:
        import torch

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

    setattr(_fast_reduce_video_to_uint8_frames, _UINT8_REDUCE_PATCHED, True)
    return _fast_reduce_video_to_uint8_frames


def _has_required_params(fn: Any, required: frozenset[str]) -> bool:
    if not callable(fn):
        return False
    try:
        params = set(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return False
    return required.issubset(params)


def apply_wan_uint8_output_patch() -> bool:
    """Install the fused TPU ``uint8`` video reduction when enabled by env.

    Returns:
        True if the hook was installed, False if disabled, already applied,
        or skipped due to upstream API drift.
    """
    if not env_bool(ENV, False)():
        return False

    from vllm_omni.diffusion.postprocess import device_reduction

    orig_reduce = getattr(device_reduction, "reduce_video_to_uint8_frames", None)
    if not _has_required_params(orig_reduce, _REDUCE_REQUIRED_PARAMS):
        logger.warning(
            "Skipping TPU patch apply_wan_uint8_output_patch: "
            "vllm_omni.diffusion.postprocess.device_reduction API drifted."
        )
        return False
    if getattr(orig_reduce, _UINT8_REDUCE_PATCHED, False):
        return False

    device_reduction.reduce_video_to_uint8_frames = (
        _make_fast_reduce_video_to_uint8_frames(orig_reduce)
    )
    logger.info(
        "Applied TPU patch: fused device-side uint8 video reduction "
        "(used when --video-output-transport enables device postprocess)."
    )
    return True
