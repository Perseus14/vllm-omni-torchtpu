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
"""Dynamic, generation-portable block-size autotuner for splash attention.

Given a sequence length and the TPU hardware spec, this derives the
``(block_q, block_kv, block_kv_compute)`` for the custom splash kernel
(``kernel.flash_attention_bshd``) with no on-device sweep.

By default, behaviour matches ``vllm_torchtpu``'s calibrated autotuner. Two
opt-in environment switches allow testing G5 block_q restructurings:

- ``VLLM_OMNI_TPU_ATTN_ZERO_Q_PAD=1``: in ``fixedm`` mode, searches
  ``spec.num_lanes``-aligned (128) ``block_q`` up to physical VMEM (less
  reserve), selecting ``block_q=4736`` on 75,600 / 75,776 / 37,888 tokens.
- ``VLLM_OMNI_TPU_ATTN_BLOCK_Q=<int>``: overrides ``block_q`` in ``fixedm``
  mode after validating ``num_lanes`` alignment and physical VMEM fit.
"""

import dataclasses
import functools
import logging
import math
import os
from typing import Any

_logger = logging.getLogger(__name__)

_SAFE_KV_BLOCK_MULTIPLE = 8
_DEFAULT_USABLE_VMEM_FRACTION = 0.93
_VMEM_RESERVE_BYTES = 2**20
_FIXED_M_KERNEL_MODES = frozenset({"fixedm"})
_FIXED_M_VMEM_FRACTION: dict[int, float] = {6: 0.3, 7: 0.6}
_FIXED_M_ZERO_PAD_VMEM_FRACTION: dict[int, float] = {6: 0.4, 7: 0.75}
_KNOWN_GENERATIONS = frozenset({6, 7})

ATTN_BLOCK_Q_ENV = "VLLM_OMNI_TPU_ATTN_BLOCK_Q"
ATTN_ZERO_Q_PAD_ENV = "VLLM_OMNI_TPU_ATTN_ZERO_Q_PAD"


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _parse_block_q_override(raw: str | None) -> int | None:
    if raw is None or not raw.strip():
        return None
    val = int(raw.strip())
    if val <= 0:
        raise ValueError(f"{ATTN_BLOCK_Q_ENV} must be positive, got {val}")
    return val


@dataclasses.dataclass(frozen=True)
class TpuSpec:
    """Hardware parameters that drive the block-size derivation."""

    name: str
    generation: int
    vmem_bytes: int
    mxu_dim: int
    safe_kv_block: int
    usable_vmem_fraction: float = _DEFAULT_USABLE_VMEM_FRACTION
    num_lanes: int = 128


V7_SPEC = TpuSpec(
    name="v7",
    generation=7,
    vmem_bytes=64 * 2**20,
    mxu_dim=256,
    safe_kv_block=2048,
)


def spec_from_tpu_info(info: Any) -> TpuSpec:
    """Builds a TpuSpec from a ``get_tpu_info()`` result."""
    mxu_dim = int(info.mxu_column_size)
    generation = int(info.generation)
    return TpuSpec(
        name=f"v{generation}",
        generation=generation,
        vmem_bytes=int(info.vmem_capacity_bytes),
        mxu_dim=mxu_dim,
        safe_kv_block=_SAFE_KV_BLOCK_MULTIPLE * mxu_dim,
        num_lanes=int(info.num_lanes),
    )


@functools.cache
def detect_spec() -> TpuSpec:
    """Returns the TpuSpec for the attached accelerator (falls back to V7)."""
    import jax

    devices = jax.devices()
    if not devices or devices[0].platform != "tpu":
        _logger.warning("No TPU detected; falling back to %s spec.", V7_SPEC.name)
        return V7_SPEC

    from jax.experimental.pallas import tpu as pltpu

    spec = spec_from_tpu_info(pltpu.get_tpu_info())
    if spec.generation not in _KNOWN_GENERATIONS:
        _logger.warning(
            "TPU generation %d is not explicitly calibrated; using structural "
            "defaults (safe_kv_block=%d, mxu_dim=%d, vmem=%dMiB).",
            spec.generation,
            spec.safe_kv_block,
            spec.mxu_dim,
            spec.vmem_bytes // 2**20,
        )
    return spec


def score_tile_bytes(
    block_q: int,
    block_kv_compute: int,
    head_dim: int,
    block_kv: int,
    bytes_per_element: int = 2,
) -> int:
    """Estimates the resident VMEM footprint of one kernel step in bytes."""
    score_f32 = block_kv_compute * block_q * 4
    qkv_2x = 2 * (block_q + 2 * block_kv) * head_dim * bytes_per_element
    output_f32 = block_q * head_dim * 4
    max_sum_scratch = 2 * 8 * block_q * 4
    return score_f32 + qkv_2x + output_f32 + max_sum_scratch


def vmem_footprint_bytes(
    block_q: int,
    block_kv_compute: int,
    head_dim: int,
    block_kv: int,
) -> int:
    """Upper bound on the VMEM one kernel instance allocates, in bytes."""
    per_query_row = 4 * block_kv_compute + 13 * head_dim
    return block_q * per_query_row + 8 * block_kv * head_dim


def _vmem_max_block_q(
    seq_len: int,
    block_kv_compute: int,
    block_kv: int,
    head_dim: int,
    bytes_per_element: int,
    spec: TpuSpec,
    *,
    step: int,
) -> int:
    """Largest block_q (multiple of ``step``, <= seq_len) that fits VMEM."""
    budget = int(spec.vmem_bytes * spec.usable_vmem_fraction)
    hard_limit = spec.vmem_bytes - _VMEM_RESERVE_BYTES
    best = step
    block_q = step
    while block_q <= seq_len:
        fits = (
            score_tile_bytes(
                block_q, block_kv_compute, head_dim, block_kv, bytes_per_element
            )
            <= budget
            and vmem_footprint_bytes(block_q, block_kv_compute, head_dim, block_kv)
            <= hard_limit
        )
        if not fits:
            break
        best = block_q
        block_q += step
    return best


def tile_grid_cost(
    seq_len: int,
    kv_seq_len: int,
    block_q: int,
    block_kv: int,
    spec: TpuSpec,
) -> int:
    """Model cost of a (block_q, block_kv) tile grid (lower is better)."""
    cells = math.ceil(seq_len / block_q) * math.ceil(kv_seq_len / block_kv)
    cell_overhead = spec.mxu_dim * spec.safe_kv_block
    return cells * (block_q * block_kv + cell_overhead)


def _search_block_q(
    seq_len: int,
    block_kv_compute: int,
    block_kv: int,
    head_dim: int,
    bytes_per_element: int,
    spec: TpuSpec,
    kv_seq_len: int | None = None,
    *,
    step: int | None = None,
) -> int:
    """Cost-model search for block_q over the VMEM-feasible range."""
    kv_seq = kv_seq_len if kv_seq_len is not None else seq_len
    stride = step if step is not None else spec.mxu_dim
    vmem_max = _vmem_max_block_q(
        seq_len,
        block_kv_compute,
        block_kv,
        head_dim,
        bytes_per_element,
        spec,
        step=stride,
    )
    candidates = [
        bq
        for bq in range(stride, vmem_max + 1, stride)
        if math.ceil(seq_len / bq) >= 2
    ]
    if not candidates:
        candidates = [seq_len]
    return min(
        candidates,
        key=lambda bq: (
            tile_grid_cost(seq_len, kv_seq, bq, block_kv, spec),
            math.ceil(seq_len / bq) * bq,
            -bq,
        ),
    )


def autotune_block_sizes(
    seq_len: int,
    head_dim: int = 128,
    bytes_per_element: int = 2,
    spec: TpuSpec | None = None,
    kv_seq_len: int | None = None,
    kernel_mode: str = "online",
    *,
    zero_q_pad: bool | None = None,
    block_q_override: int | None = None,
) -> dict[str, int]:
    """Derives custom-splash block sizes for a sequence length."""
    if spec is None:
        spec = detect_spec()
    kv_seq = kv_seq_len if kv_seq_len is not None else seq_len

    use_zero_q_pad = (
        _env_flag(ATTN_ZERO_Q_PAD_ENV) if zero_q_pad is None else bool(zero_q_pad)
    )
    bq_override = (
        _parse_block_q_override(os.environ.get(ATTN_BLOCK_Q_ENV))
        if block_q_override is None
        else block_q_override
    )

    block_kv = min(spec.safe_kv_block, kv_seq)
    block_kv_compute = block_kv

    if kernel_mode in _FIXED_M_KERNEL_MODES and bq_override is not None:
        if bq_override % spec.num_lanes != 0 and bq_override < seq_len:
            raise ValueError(
                f"{ATTN_BLOCK_Q_ENV}={bq_override} must be divisible by "
                f"num_lanes={spec.num_lanes}"
            )
        clamped_bq = min(bq_override, seq_len)
        hard_limit = spec.vmem_bytes - _VMEM_RESERVE_BYTES
        if (
            vmem_footprint_bytes(clamped_bq, block_kv_compute, head_dim, block_kv)
            <= hard_limit
        ):
            return {
                "block_q": clamped_bq,
                "block_kv": block_kv,
                "block_kv_compute": block_kv_compute,
            }
        _logger.warning(
            "%s=%d exceeds VMEM (%d MiB limit); falling back to autotuner.",
            ATTN_BLOCK_Q_ENV,
            bq_override,
            hard_limit // 2**20,
        )

    if kernel_mode in _FIXED_M_KERNEL_MODES:
        fraction_map = (
            _FIXED_M_ZERO_PAD_VMEM_FRACTION
            if use_zero_q_pad
            else _FIXED_M_VMEM_FRACTION
        )
        fixed_m_fraction = fraction_map.get(spec.generation)
        if fixed_m_fraction is not None:
            spec = dataclasses.replace(
                spec,
                usable_vmem_fraction=min(spec.usable_vmem_fraction, fixed_m_fraction),
            )

    step = (
        spec.num_lanes
        if (kernel_mode in _FIXED_M_KERNEL_MODES and use_zero_q_pad)
        else spec.mxu_dim
    )
    block_q = _search_block_q(
        seq_len,
        block_kv_compute,
        block_kv,
        head_dim,
        bytes_per_element,
        spec,
        kv_seq_len=kv_seq,
        step=step,
    )

    return {
        "block_q": block_q,
        "block_kv": block_kv,
        "block_kv_compute": block_kv_compute,
    }
