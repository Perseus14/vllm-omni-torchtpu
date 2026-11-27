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
"""Track E whole-block and multi-layer megakernel orchestration for Wan 2.2."""

from vllm_omni_torchtpu.kernels.megakernels.block_persistent import (
    DEFAULT_SCAN_VMEM_LIMIT_BYTES,
    WAN_SCAN_BLOCKS_ENV,
    WAN_SCAN_DOT_F32_ENV,
    WAN_SCAN_KN_ENV,
    WAN_SCAN_PRECOMPUTE_CROSS_KV_ENV,
    WAN_SCAN_RELEASE_WEIGHTS_ENV,
    WAN_SCAN_UNROLL_ENV,
    WanBlockConfig,
    WanBlockPhaseCallbacks,
    WanStackedBlockWeights,
    make_wan_persistent_phase_runner,
    patch_wan_scan_blocks,
    precompute_stacked_cross_kv,
    run_wan_block_scan_jax,
    stack_wan_blocks,
    wan_scan_blocks_enabled,
    wan_scan_dot_f32_enabled,
)

__all__ = [
    "DEFAULT_SCAN_VMEM_LIMIT_BYTES",
    "WAN_SCAN_BLOCKS_ENV",
    "WAN_SCAN_DOT_F32_ENV",
    "WAN_SCAN_KN_ENV",
    "WAN_SCAN_PRECOMPUTE_CROSS_KV_ENV",
    "WAN_SCAN_RELEASE_WEIGHTS_ENV",
    "WAN_SCAN_UNROLL_ENV",
    "WanBlockConfig",
    "WanBlockPhaseCallbacks",
    "WanStackedBlockWeights",
    "make_wan_persistent_phase_runner",
    "patch_wan_scan_blocks",
    "precompute_stacked_cross_kv",
    "run_wan_block_scan_jax",
    "stack_wan_blocks",
    "wan_scan_blocks_enabled",
    "wan_scan_dot_f32_enabled",
]
