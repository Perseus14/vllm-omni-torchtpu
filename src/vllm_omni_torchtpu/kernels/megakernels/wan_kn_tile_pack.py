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

``nn.Linear`` stores its weight as ``(N, K)`` = ``(out, in)``. A matmul kernel
that streams weight chunks wants two things instead:

- ``(K, N)`` orientation: the MXU right-hand side is pushed as
  ``[contracting, non-contracting]`` tiles, so no transposed push is needed.
- chunk-major storage: the kernel re-reads every chunk once per row tile, so
  each chunk must be one contiguous HBM block. A column slice of a 2D weight
  is a strided DMA of thousands of short rows (measured on v7x: streaming
  ``(5120, 256)`` column blocks of a ``(5120, 13824)`` weight doubles the FFN
  kernel time).

Packing is a pure permutation done once per weight (no value changes, so it
is bit-exact). The packed tensor replaces nothing: callers keep it next to the
module and pass it to the megakernel instead of ``module.weight``.
"""

from __future__ import annotations

from typing import Any

_PACKED_ATTR = "_tpu_weight_kn"
_PACKED_SUB_ATTR = "_tpu_weight_kn_sub"
_PACKED_2D_ATTR = "_tpu_weight_kn_2d"


def _maybe_sync_and_release(
    linear: Any, weight: Any, packed: Any, replace: bool
) -> Any:
    """Materialize a torch TPU pack once and optionally release ``linear.weight``."""
    if not hasattr(packed, "device") or getattr(packed.device, "type", "") != "tpu":
        return weight
    try:
        from vllm_torchtpu.utils import synchronize_tensors
    except ImportError:
        return weight
    synchronize_tensors([packed], wait=replace)
    if not replace:
        return weight
    import torch

    # Replace storage with an empty tensor so the original (N, K) HBM copy is
    # freed immediately (zero static weight bloat) while keeping ``.weight``
    # present for attribute/reload checks.
    sentinel = torch.empty(0, dtype=weight.dtype, device=weight.device)
    if isinstance(weight, torch.nn.Parameter):
        sentinel_param = torch.nn.Parameter(sentinel, requires_grad=False)
        linear._parameters["weight"] = sentinel_param
        return sentinel_param
    object.__setattr__(linear, "weight", sentinel)
    return sentinel


def pack_kn(weight: Any) -> Any:
    """Returns ``weight`` ``(N, K)`` as a materialized ``(K, N)`` array.

    Works on jax arrays and torch tensors.
    """
    if weight.ndim != 2:
        raise ValueError(f"pack_kn expects a 2D (N, K) weight, got {weight.shape}.")
    if hasattr(weight, "contiguous"):  # torch
        return weight.detach().t().contiguous()
    return weight.T.copy()


def pack_kn_chunks(weight: Any, chunk: int, *, chunk_axis: str) -> Any:
    """Packs an ``(N, K)`` weight chunk-major in ``(K, N)`` orientation.

    chunk_axis="n": chunks of the output dim, ``(N / chunk, K, chunk)``
      (e.g. the FFN up-projection streamed over ``ffn_dim``).
    chunk_axis="k": chunks of the contracting dim, ``(K / chunk, chunk, N)``
      (e.g. the FFN down-projection streamed over ``ffn_dim``).

    Works on jax arrays and torch tensors.
    """
    if weight.ndim != 2:
        raise ValueError(
            f"pack_kn_chunks expects a 2D (N, K) weight, got {weight.shape}."
        )
    n, k = weight.shape
    is_torch = hasattr(weight, "contiguous")
    if is_torch:
        weight = weight.detach()
    if chunk_axis == "n":
        if n % chunk:
            raise ValueError(f"chunk={chunk} must divide N={n}.")
        # (N, K) -> (N / chunk, chunk, K) -> (N / chunk, K, chunk)
        packed = weight.reshape(n // chunk, chunk, k)
        packed = packed.permute(0, 2, 1) if is_torch else packed.transpose(0, 2, 1)
    elif chunk_axis == "k":
        if k % chunk:
            raise ValueError(f"chunk={chunk} must divide K={k}.")
        # (N, K) -> (K, N) -> (K / chunk, chunk, N)
        packed = (weight.t() if is_torch else weight.T).reshape(k // chunk, chunk, n)
    else:
        raise ValueError(f"chunk_axis must be 'n' or 'k', got {chunk_axis!r}.")
    return packed.contiguous() if is_torch else packed.copy()


def packed_kn_2d(linear: Any, *, replace: bool = False) -> Any:
    """Returns the cached 2D ``(K, N)`` pack of ``linear.weight``, packing once.

    With ``replace=True``, synchronizes the packed TPU tensor and frees the
    original ``(N, K)`` HBM storage so weights are not duplicated.
    """
    weight = linear.weight
    cached = getattr(linear, _PACKED_2D_ATTR, None)
    if cached is not None and cached[0] is weight:
        return cached[1]
    packed = pack_kn(weight)
    key_weight = _maybe_sync_and_release(linear, weight, packed, replace)
    object.__setattr__(linear, _PACKED_2D_ATTR, (key_weight, packed))
    return packed


def packed_weight(
    linear: Any, chunk: int, *, chunk_axis: str, replace: bool = False
) -> Any:
    """Returns the cached chunk-major pack of ``linear.weight``, packing once.

    The cache is keyed on the weight tensor's identity and the chunking, so
    swapping ``linear.weight`` (e.g. reloading an expert) repacks. With
    ``replace=True``, synchronizes the packed TPU tensor and frees the original
    ``(N, K)`` storage to avoid duplicating weights in HBM.
    """
    weight = linear.weight
    key = (chunk, chunk_axis)
    cached = getattr(linear, _PACKED_ATTR, None)
    if cached is not None and cached[0] is weight and cached[1] == key:
        return cached[2]
    packed = pack_kn_chunks(weight, chunk, chunk_axis=chunk_axis)
    key_weight = _maybe_sync_and_release(linear, weight, packed, replace)
    # Plain attribute, not a buffer: it must not show up in state_dict.
    object.__setattr__(linear, _PACKED_ATTR, (key_weight, key, packed))
    return packed


def pack_kn_subchunks(weight: Any, chunk: int, sub_chunk: int) -> Any:
    """Packs ``(N, K)`` into contiguous ``(N/chunk, chunk/sub_chunk, K, sub_chunk)``.

    Pure bit-exact permutation enabling contiguous per-slice async rolling
    weight prefetch in N-outer Pallas kernels (same total byte size as 2D).
    """
    if weight.ndim != 2:
        raise ValueError(
            f"pack_kn_subchunks expects a 2D (N, K) weight, got {weight.shape}."
        )
    n, k = weight.shape
    if n % chunk:
        raise ValueError(f"chunk={chunk} must divide N={n}.")
    if chunk % sub_chunk:
        raise ValueError(f"sub_chunk={sub_chunk} must divide chunk={chunk}.")
    is_torch = hasattr(weight, "contiguous")
    if is_torch:
        weight = weight.detach()
    reshaped = weight.reshape(n // chunk, chunk // sub_chunk, sub_chunk, k)
    packed = (
        reshaped.permute(0, 1, 3, 2) if is_torch else reshaped.transpose(0, 1, 3, 2)
    )
    return packed.contiguous() if is_torch else packed.copy()


def packed_weight_subchunks(
    linear: Any, chunk: int, sub_chunk: int, *, replace: bool = False
) -> Any:
    """Returns cached 4D sub-chunk pack ``(n_c, n_s, K, sub_chunk)``, packing once."""
    weight = linear.weight
    key = (chunk, sub_chunk)
    cached = getattr(linear, _PACKED_SUB_ATTR, None)
    if cached is not None and cached[0] is weight and cached[1] == key:
        return cached[2]
    packed = pack_kn_subchunks(weight, chunk, sub_chunk)
    key_weight = _maybe_sync_and_release(linear, weight, packed, replace)
    object.__setattr__(linear, _PACKED_SUB_ATTR, (key_weight, key, packed))
    return packed
