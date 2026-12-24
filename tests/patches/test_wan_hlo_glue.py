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
"""CPU unit tests for wan_hlo_glue."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_omni_torchtpu.patches import wan_hlo_glue


def test_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, raising=False)
    assert not wan_hlo_glue.wan_hlo_glue_enabled()


@pytest.mark.parametrize("ring_size,uly_size", [(4, 1), (2, 2)])
def test_sharded_patch_embedding_zero_ulp(
    monkeypatch: pytest.MonkeyPatch, ring_size: int, uly_size: int
) -> None:
    torch.manual_seed(0)
    conv = nn.Conv3d(16, 32, kernel_size=(1, 2, 2), stride=(1, 2, 2))
    conv.eval()
    x = torch.randn(1, 16, 21, 12, 16, dtype=torch.bfloat16)
    conv = conv.to(torch.bfloat16)

    with torch.no_grad():
        full_tokens = conv(x).flatten(2).transpose(1, 2)

    world_size = ring_size * uly_size
    total_tokens = full_tokens.shape[1]
    tpf = (12 // 2) * (16 // 2)
    assert total_tokens == 21 * tpf
    assert wan_hlo_glue._can_slice_patch_embed_frames(conv, x, require_tpu=False)

    fc_mod = ModuleType("vllm_omni.diffusion.forward_context")
    fc_mod.is_forward_context_available = lambda: True  # type: ignore[attr-defined]
    ps_mod = ModuleType("vllm_omni.diffusion.distributed.parallel_state")
    ps_mod.get_sequence_parallel_world_size = lambda: world_size  # type: ignore[attr-defined]
    ps_mod.get_ring_parallel_world_size = lambda: ring_size  # type: ignore[attr-defined]
    ps_mod.get_ulysses_parallel_world_size = lambda: uly_size  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.forward_context", fc_mod)
    monkeypatch.setitem(
        sys.modules, "vllm_omni.diffusion.distributed.parallel_state", ps_mod
    )

    shards = []
    max_frames_seen = 0
    for r in range(ring_size):
        for u in range(uly_size):
            ps_mod.get_ring_parallel_rank = lambda r=r: r  # type: ignore[attr-defined]
            ps_mod.get_ulysses_parallel_rank = lambda u=u: u  # type: ignore[attr-defined]
            bounds = wan_hlo_glue._compute_sp_patch_slice_params(total_tokens)
            assert bounds is not None
            g_start, g_end = bounds
            f0 = g_start // tpf
            f1 = (g_end + tpf - 1) // tpf
            max_frames_seen = max(max_frames_seen, f1 - f0)
            loc0 = g_start - f0 * tpf
            loc1 = loc0 + (g_end - g_start)
            with torch.no_grad():
                sub = x[:, :, f0:f1, :, :].contiguous()
                sh = conv(sub).flatten(2).transpose(1, 2)[:, loc0:loc1, :].clone()
            shards.append(sh)

    assert max_frames_seen <= 6
    reconstructed = torch.cat(shards, dim=1)
    assert torch.equal(reconstructed, full_tokens)


def test_rope_resolution_and_clear() -> None:
    model = SimpleNamespace(
        config=SimpleNamespace(patch_size=(1, 2, 2)),
        _cached_rope_resolution=(21, 45, 80),
        _cached_rope_emb=(torch.ones(1), torch.ones(1)),
        _tpu_rope_cache_meta=((21, 45, 80), torch.bfloat16, "cpu"),
    )
    x = torch.empty(1, 16, 21, 90, 160)
    assert wan_hlo_glue._rope_resolution(model, x) == (21, 45, 80)
    wan_hlo_glue._clear_rope_cache(model)
    assert model._cached_rope_resolution is None
    assert model._cached_rope_emb is None
    assert model._tpu_rope_cache_meta is None
