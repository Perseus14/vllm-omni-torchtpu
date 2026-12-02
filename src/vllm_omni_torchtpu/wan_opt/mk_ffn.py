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
"""``wan_opt`` adapter for the opt-in Wan2.2 Pallas FFN megakernel."""

from __future__ import annotations


def apply() -> bool:
    """Install ``VLLM_OMNI_TPU_WAN_MK_FFN`` if enabled and not preempted."""
    from vllm_omni_torchtpu.wan_ffn_megakernel import patch_wan_ffn_megakernel

    return patch_wan_ffn_megakernel()
