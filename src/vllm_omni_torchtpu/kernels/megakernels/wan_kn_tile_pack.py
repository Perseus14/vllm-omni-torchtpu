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
"""Load-time ``(K, N)`` pre-packing of frozen Wan DiT linear weights.

Ported from upstream PR #54 by Jitendra Jalwaniya and extended to handle both
``(N, K)`` PyTorch weights and ``(K, N)`` weights pre-flipped by
``VllmUnquantizedLinearMethod`` (marked via ``WEIGHT_FLIPPED_ATTR``).

Packing is a pure permutation done once per weight (no value changes, so it
is bit-exact). Callers keep the packed tensor next to the module and pass it
to the megakernel instead of ``module.weight``.
"""

from __future__ import annotations

from typing import Any

_PACKED_ATTR = "_tpu_weight_kn"
_PACKED_SUB_ATTR = "_tpu_weight_kn_sub"
_PACKED_2D_ATTR = "_tpu_weight_kn_2d"
_KN_WRAP_FLAG = "_tpu_wan_kn_linear_wrapped"


def _safe_tensor_version(t: Any) -> int | None:
    """Return ``t._version`` or ``None`` for inference tensors / non-tensors."""
    try:
        return getattr(t, "_version", None)
    except RuntimeError:
        return None


def get_cached_kn_2d(linear: Any) -> Any | None:
    """Return the cached 2D ``(K, N)`` pack for ``linear`` if still valid."""
    weight = getattr(linear, "weight", None)
    if weight is None:
        return None
    cached = getattr(linear, _PACKED_2D_ATTR, None)
    if (
        isinstance(cached, tuple)
        and len(cached) >= 3
        and cached[0] is weight
        and cached[2] == _safe_tensor_version(weight)
    ):
        return cached[1]
    return None


def wrap_kn_2d_linear(
    linear: Any,
    *,
    env_name: str = "wan_kn_tile_pack",
    wrap_flag: str = _KN_WRAP_FLAG,
    orig_attr: str = "_tpu_orig_kn_forward",
) -> None:
    """Wrap ``linear.forward`` so fallback calls remain exact after ``(K, N)`` pack."""
    if getattr(linear.forward, wrap_flag, False) or getattr(
        linear.forward, _KN_WRAP_FLAG, False
    ):
        return

    import torch

    orig_forward = linear.forward
    return_bias = bool(getattr(linear, "return_bias", False))
    skip_bias_add = bool(getattr(linear, "skip_bias_add", False))

    def _kn_forward(x: torch.Tensor) -> Any:
        w_kn = get_cached_kn_2d(linear)
        if w_kn is None or not isinstance(x, torch.Tensor) or torch.is_grad_enabled():
            weight = getattr(linear, "weight", None)
            if weight is not None and weight.numel() == 0:
                raise RuntimeError(
                    f"{env_name}: cannot run fallback on "
                    f"{type(linear).__name__} after weights were released without "
                    "a valid cached (K, N) weight."
                )
            return orig_forward(x)
        bias = getattr(linear, "bias", None)
        lin_bias = None if skip_bias_add else bias
        if (
            x.ndim >= 2
            and x.dtype == w_kn.dtype
            and x.device == w_kn.device
            and (
                lin_bias is None
                or (lin_bias.dtype == x.dtype and lin_bias.device == x.device)
            )
        ):
            if lin_bias is None:
                out = torch.matmul(x, w_kn)
            else:
                orig_out_shape = (*x.shape[:-1], w_kn.shape[-1])
                out = torch.addmm(lin_bias, x.reshape(-1, x.shape[-1]), w_kn).reshape(
                    orig_out_shape
                )
        else:
            out = torch.nn.functional.linear(x, w_kn.t(), lin_bias)
        if return_bias:
            return out, (bias if skip_bias_add else None)
        return out

    setattr(_kn_forward, _KN_WRAP_FLAG, True)
    if wrap_flag != _KN_WRAP_FLAG:
        setattr(_kn_forward, wrap_flag, True)
    object.__setattr__(linear, orig_attr, orig_forward)
    linear.forward = _kn_forward


def has_packed_weight(
    linear: Any, *, subchunks: bool = False, flat_2d: bool = False
) -> bool:
    """Return True if ``linear`` already caches a packed weight tensor."""
    if flat_2d:
        return get_cached_kn_2d(linear) is not None
    attr = _PACKED_SUB_ATTR if subchunks else _PACKED_ATTR
    return getattr(linear, attr, None) is not None


def _is_weight_flipped(linear: Any) -> bool:
    """Return True if ``linear.weight`` was transposed to ``(K, N)`` on load."""
    from vllm_torchtpu.layers.adapter.linear_common import (
        KEEP_VLLM_LAYOUT_ATTR,
        WEIGHT_FLIPPED_ATTR,
    )

    flipped = bool(getattr(linear, WEIGHT_FLIPPED_ATTR, False))
    keep_vllm = bool(getattr(linear, KEEP_VLLM_LAYOUT_ATTR, False))
    if flipped and keep_vllm:
        raise ValueError(
            f"Contradictory layout attributes on {type(linear).__name__}: "
            f"both {WEIGHT_FLIPPED_ATTR} and {KEEP_VLLM_LAYOUT_ATTR} are True."
        )
    return flipped


def _maybe_sync_and_release(
    linear: Any, weight: Any, packed: Any, replace: bool
) -> Any:
    """Materialize a torch TPU pack once and optionally release ``linear.weight``."""
    if not hasattr(packed, "device") or getattr(packed.device, "type", "") != "tpu":
        return weight
    from vllm_torchtpu.utils import synchronize_tensors

    synchronize_tensors([packed], wait=replace)
    if not replace:
        return weight
    import torch

    # Replace storage with an empty tensor so the original HBM copy is freed
    # immediately (zero static weight bloat) while keeping ``.weight`` present
    # for attribute/reload checks.
    sentinel = torch.empty(0, dtype=weight.dtype, device=weight.device)
    if isinstance(weight, torch.nn.Parameter):
        sentinel_param = torch.nn.Parameter(sentinel, requires_grad=False)
        linear._parameters["weight"] = sentinel_param
        return sentinel_param
    object.__setattr__(linear, "weight", sentinel)
    return sentinel


def pack_kn(weight: Any, *, is_flipped: bool = False) -> Any:
    """Return ``weight`` as a materialized ``(K, N)`` array."""
    if weight.ndim != 2:
        raise ValueError(f"pack_kn expects a 2D weight, got {weight.shape}.")
    is_torch = hasattr(weight, "contiguous")
    if is_flipped:
        return weight.detach().contiguous() if is_torch else weight.copy()
    return weight.detach().t().contiguous() if is_torch else weight.T.copy()


def packed_kn_2d(linear: Any, *, replace: bool = False) -> Any:
    """Return the cached 2D ``(K, N)`` pack of ``linear.weight``, packing once.

    The cache is keyed on ``(weight, packed, weight._version)``, so swapping
    ``linear.weight`` or mutating it in place (e.g. ``load_state_dict`` or
    LoRA merge) repacks. With ``replace=True``, synchronizes the packed TPU
    tensor and frees the original HBM storage to avoid duplicating weights in
    HBM.
    """
    cached = get_cached_kn_2d(linear)
    if cached is not None:
        return cached
    weight = linear.weight
    is_flipped = _is_weight_flipped(linear)
    packed = pack_kn(weight, is_flipped=is_flipped)
    key_weight = _maybe_sync_and_release(linear, weight, packed, replace)
    key_version = _safe_tensor_version(key_weight)
    # Plain attribute, not a buffer: it must not show up in state_dict.
    object.__setattr__(linear, _PACKED_2D_ATTR, (key_weight, packed, key_version))
    return packed


def pack_kn_chunks(
    weight: Any, chunk: int, *, chunk_axis: str, is_flipped: bool = False
) -> Any:
    """Pack a 2D weight chunk-major in ``(K, N)`` orientation.

    ``is_flipped=False`` expects ``(N, K)``; ``is_flipped=True`` expects ``(K, N)``.
    ``chunk_axis="n"`` returns ``(N / chunk, K, chunk)``.
    ``chunk_axis="k"`` returns ``(K / chunk, chunk, N)``.
    """
    if weight.ndim != 2:
        raise ValueError(f"pack_kn_chunks expects a 2D weight, got {weight.shape}.")
    k, n = weight.shape if is_flipped else (weight.shape[1], weight.shape[0])
    is_torch = hasattr(weight, "contiguous")
    if is_torch:
        weight = weight.detach()
    if chunk_axis == "n":
        if n % chunk:
            raise ValueError(f"chunk={chunk} must divide N={n}.")
        if is_flipped:
            # (K, N) -> (K, N / chunk, chunk) -> (N / chunk, K, chunk)
            packed = weight.reshape(k, n // chunk, chunk)
            packed = packed.permute(1, 0, 2) if is_torch else packed.transpose(1, 0, 2)
        else:
            # (N, K) -> (N / chunk, chunk, K) -> (N / chunk, K, chunk)
            packed = weight.reshape(n // chunk, chunk, k)
            packed = packed.permute(0, 2, 1) if is_torch else packed.transpose(0, 2, 1)
    elif chunk_axis == "k":
        if k % chunk:
            raise ValueError(f"chunk={chunk} must divide K={k}.")
        if is_flipped:
            packed = weight.reshape(k // chunk, chunk, n)
        else:
            packed = (weight.t() if is_torch else weight.T).reshape(
                k // chunk, chunk, n
            )
    else:
        raise ValueError(f"chunk_axis must be 'n' or 'k', got {chunk_axis!r}.")
    return packed.contiguous() if is_torch else packed.copy()


def packed_weight(
    linear: Any, chunk: int, *, chunk_axis: str, replace: bool = False
) -> Any:
    """Return the cached chunk-major pack of ``linear.weight``, packing once.

    The cache is keyed on ``(weight, weight._version, chunk, chunk_axis)``, so
    swapping ``linear.weight`` or mutating it in place (e.g. ``load_state_dict``
    or LoRA merge) repacks. With ``replace=True``, synchronizes the packed TPU
    tensor and frees the original HBM storage to avoid duplicating weights in
    HBM.
    """
    weight = linear.weight
    version = _safe_tensor_version(weight)
    key = (chunk, chunk_axis)
    cached = getattr(linear, _PACKED_ATTR, None)
    if (
        cached is not None
        and cached[0] is weight
        and cached[1] == version
        and cached[2] == key
    ):
        return cached[3]
    is_flipped = _is_weight_flipped(linear)
    packed = pack_kn_chunks(weight, chunk, chunk_axis=chunk_axis, is_flipped=is_flipped)
    key_weight = _maybe_sync_and_release(linear, weight, packed, replace)
    key_version = _safe_tensor_version(key_weight)
    # Plain attribute, not a buffer: it must not show up in state_dict.
    object.__setattr__(linear, _PACKED_ATTR, (key_weight, key_version, key, packed))
    return packed


def pack_kn_subchunks(
    weight: Any, chunk: int, sub_chunk: int, *, is_flipped: bool = False
) -> Any:
    """Pack weight into contiguous ``(N / chunk, chunk / sub_chunk, K, sub_chunk)``.

    Pure bit-exact permutation enabling contiguous per-slice async rolling
    weight prefetch in N-outer Pallas kernels (same total byte size as 2D).
    ``is_flipped=False`` expects ``(N, K)``; ``is_flipped=True`` expects ``(K, N)``.
    """
    if weight.ndim != 2:
        raise ValueError(f"pack_kn_subchunks expects a 2D weight, got {weight.shape}.")
    k, n = weight.shape if is_flipped else (weight.shape[1], weight.shape[0])
    if n % chunk:
        raise ValueError(f"chunk={chunk} must divide N={n}.")
    if chunk % sub_chunk:
        raise ValueError(f"sub_chunk={sub_chunk} must divide chunk={chunk}.")
    is_torch = hasattr(weight, "contiguous")
    if is_torch:
        weight = weight.detach()
    if is_flipped:
        reshaped = weight.reshape(k, n // chunk, chunk // sub_chunk, sub_chunk)
        packed = (
            reshaped.permute(1, 2, 0, 3) if is_torch else reshaped.transpose(1, 2, 0, 3)
        )
    else:
        reshaped = weight.reshape(n // chunk, chunk // sub_chunk, sub_chunk, k)
        packed = (
            reshaped.permute(0, 1, 3, 2) if is_torch else reshaped.transpose(0, 1, 3, 2)
        )
    return packed.contiguous() if is_torch else packed.copy()


def packed_weight_subchunks(
    linear: Any, chunk: int, sub_chunk: int, *, replace: bool = False
) -> Any:
    """Return cached 4D sub-chunk pack ``(n_c, n_s, K, sub_chunk)``, packing once."""
    weight = linear.weight
    version = _safe_tensor_version(weight)
    key = (chunk, sub_chunk)
    cached = getattr(linear, _PACKED_SUB_ATTR, None)
    if (
        cached is not None
        and cached[0] is weight
        and cached[1] == version
        and cached[2] == key
    ):
        return cached[3]
    is_flipped = _is_weight_flipped(linear)
    packed = pack_kn_subchunks(weight, chunk, sub_chunk, is_flipped=is_flipped)
    key_weight = _maybe_sync_and_release(linear, weight, packed, replace)
    key_version = _safe_tensor_version(key_weight)
    object.__setattr__(linear, _PACKED_SUB_ATTR, (key_weight, key_version, key, packed))
    return packed
