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
"""CPU tests for the diffusion flash-attention block-size search and G5 options."""

import dataclasses

import pytest

from vllm_omni_torchtpu.kernels.diffusion_attention import block_sizes as bs

_GEN6_SPEC = dataclasses.replace(
    bs.V7_SPEC, name="v6", generation=6, vmem_bytes=128 * 2**20
)

_SHAPES = [
    (q, kv, hd)
    for q, hd in [
        (75600, 128),
        (75776, 128),
        (37888, 128),
        (32760, 128),
        (18900, 128),
        (8190, 128),
        (7800, 128),
        (4608, 128),
        (4128, 128),
        (30720, 128),
        (4096, 64),
    ]
    for kv in (q, 512, 1024)
]


@pytest.mark.parametrize("spec", [bs.V7_SPEC, _GEN6_SPEC], ids=lambda s: s.name)
@pytest.mark.parametrize("mode", ["online", "fixedm"])
@pytest.mark.parametrize("q_len,kv_len,head_dim", _SHAPES)
def test_block_sizes_fit_vmem(spec, mode, q_len, kv_len, head_dim):
    blocks = bs.autotune_block_sizes(q_len, head_dim, 2, spec, kv_len, mode)
    footprint = bs.vmem_footprint_bytes(
        blocks["block_q"], blocks["block_kv_compute"], head_dim, blocks["block_kv"]
    )
    assert footprint <= spec.vmem_bytes - bs._VMEM_RESERVE_BYTES


def test_block_sizes_v6_picks():
    for seq, block_q in [(32760, 4096), (8190, 4096), (75600, 3840), (18900, 3840)]:
        assert bs.autotune_block_sizes(seq, 128, 2, _GEN6_SPEC, seq, "fixedm") == {
            "block_q": block_q,
            "block_kv": 2048,
            "block_kv_compute": 2048,
        }


def test_block_sizes_v7_picks():
    spec = bs.V7_SPEC
    for seq, block_q in [(32760, 4096), (8190, 4096), (75600, 3840), (18900, 3840)]:
        assert bs.autotune_block_sizes(seq, 128, 2, spec, seq, "fixedm") == {
            "block_q": block_q,
            "block_kv": 2048,
            "block_kv_compute": 2048,
        }
    assert bs.autotune_block_sizes(75600, 128, 2, spec, 512, "online") == {
        "block_q": 15360,
        "block_kv": 512,
        "block_kv_compute": 512,
    }


def test_zero_q_pad_and_block_q_override(monkeypatch):
    spec = bs.V7_SPEC
    for seq in (75600, 75776, 37888, 37800):
        got = bs.autotune_block_sizes(
            seq, 128, 2, spec, seq, "fixedm", zero_q_pad=True
        )
        assert got == {
            "block_q": 4736,
            "block_kv": 2048,
            "block_kv_compute": 2048,
        }
        assert bs.vmem_footprint_bytes(4736, 2048, 128, 2048) <= (
            spec.vmem_bytes - bs._VMEM_RESERVE_BYTES
        )

    # Env switches work cleanly and leave online cross-attn unchanged.
    monkeypatch.setenv(bs.ATTN_ZERO_Q_PAD_ENV, "1")
    assert bs.autotune_block_sizes(75600, 128, 2, spec, 75600, "fixedm") == {
        "block_q": 4736,
        "block_kv": 2048,
        "block_kv_compute": 2048,
    }
    assert bs.autotune_block_sizes(75600, 128, 2, spec, 512, "online") == {
        "block_q": 15360,
        "block_kv": 512,
        "block_kv_compute": 512,
    }
    monkeypatch.delenv(bs.ATTN_ZERO_Q_PAD_ENV)

    monkeypatch.setenv(bs.ATTN_BLOCK_Q_ENV, "4736")
    assert bs.autotune_block_sizes(75600, 128, 2, spec, 75600, "fixedm") == {
        "block_q": 4736,
        "block_kv": 2048,
        "block_kv_compute": 2048,
    }
    # Infeasible block_q falls back safely to autotuned size.
    monkeypatch.setenv(bs.ATTN_BLOCK_Q_ENV, "7680")
    assert bs.autotune_block_sizes(75600, 128, 2, spec, 75600, "fixedm") == {
        "block_q": 3840,
        "block_kv": 2048,
        "block_kv_compute": 2048,
    }
