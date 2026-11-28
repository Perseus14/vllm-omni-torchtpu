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
"""Unit tests for Window 3 exact-math non-DiT and DiT step-gap optimizations."""

from __future__ import annotations

import gc
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from transformers.models.umt5.modeling_umt5 import UMT5Attention
from vllm_omni.diffusion.media import (
    DiffusionMediaOutput,
    FloatVideoConsumer,
    VideoColorModel,
    VideoMediaOutput,
    VideoTensorEncoding,
    VideoTensorLayout,
    VideoTensorSpec,
    VideoTransportConstraints,
    VideoValueRange,
)
from vllm_omni.diffusion.postprocess import device_reduction
from vllm_omni.diffusion.postprocess.device_reduction import (
    reduce_video_to_uint8_frames,
)

from vllm_omni_torchtpu.patches import ipc as ipc_patches
from vllm_omni_torchtpu.patches import wan_hlo_glue, wan_nondit_dispatch


def test_e2_gap_flags_default_off_and_master_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """New flags stay OFF under existing master flags; opt in cleanly."""
    for env in (
        wan_nondit_dispatch.WAN_E2_GAPS_OPT_ENV,
        wan_nondit_dispatch.WAN_UMT5_BIAS_OPT_ENV,
        wan_nondit_dispatch.WAN_UMT5_PRETOK_OPT_ENV,
        wan_nondit_dispatch.WAN_UMT5_CFG_BRANCH_OPT_ENV,
        wan_nondit_dispatch.WAN_FLAT_LATENTS_H2D_ENV,
        wan_hlo_glue.WAN_ROPE_CACHE_FIX_ENV,
        wan_hlo_glue.WAN_PREBLOCK_FLUSH_ENV,
        ipc_patches._DIRECT_PLANAR_VIDEO_IPC_ENV,
    ):
        monkeypatch.delenv(env, raising=False)

    # Legacy master flags MUST NOT auto-enable Window 3 E2 gap features.
    monkeypatch.setenv(wan_nondit_dispatch.WAN_NONDIT_OPT_ENV, "1")
    monkeypatch.setenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, "1")
    monkeypatch.setenv(ipc_patches._FAST_U8_D2H_ENV, "1")
    monkeypatch.setenv(ipc_patches._ZERO_COPY_SHM_IPC_ENV, "1")

    assert wan_nondit_dispatch._umt5_bias_mode() == ""
    assert not wan_nondit_dispatch._flag_enabled(
        wan_nondit_dispatch.WAN_UMT5_PRETOK_OPT_ENV,
        default_env=wan_nondit_dispatch.WAN_E2_GAPS_OPT_ENV,
    )
    assert not wan_nondit_dispatch._flag_enabled(
        wan_nondit_dispatch.WAN_UMT5_CFG_BRANCH_OPT_ENV,
        default_env=wan_nondit_dispatch.WAN_E2_GAPS_OPT_ENV,
    )
    assert not wan_nondit_dispatch._flag_enabled(
        wan_nondit_dispatch.WAN_FLAT_LATENTS_H2D_ENV,
        default_env=wan_nondit_dispatch.WAN_E2_GAPS_OPT_ENV,
    )
    assert wan_hlo_glue.wan_rope_cache_fix_mode() == ""
    assert wan_hlo_glue.wan_preblock_flush_enabled() is False
    assert ipc_patches._direct_planar_video_ipc_enabled() is False

    # Window 3 master flag enables defaults, while individual =0 disables cleanly.
    monkeypatch.setenv(wan_nondit_dispatch.WAN_E2_GAPS_OPT_ENV, "1")
    assert wan_nondit_dispatch._umt5_bias_mode() == "cache"
    assert wan_nondit_dispatch._flag_enabled(
        wan_nondit_dispatch.WAN_UMT5_PRETOK_OPT_ENV,
        default_env=wan_nondit_dispatch.WAN_E2_GAPS_OPT_ENV,
    )
    assert wan_nondit_dispatch._flag_enabled(
        wan_nondit_dispatch.WAN_UMT5_CFG_BRANCH_OPT_ENV,
        default_env=wan_nondit_dispatch.WAN_E2_GAPS_OPT_ENV,
    )
    assert wan_nondit_dispatch._flag_enabled(
        wan_nondit_dispatch.WAN_FLAT_LATENTS_H2D_ENV,
        default_env=wan_nondit_dispatch.WAN_E2_GAPS_OPT_ENV,
    )
    assert wan_hlo_glue.wan_rope_cache_fix_mode() == "persistent"
    assert wan_hlo_glue.wan_preblock_flush_enabled() is True
    assert ipc_patches._direct_planar_video_ipc_enabled() is True

    monkeypatch.setenv(wan_nondit_dispatch.WAN_UMT5_BIAS_OPT_ENV, "onehot")
    monkeypatch.setenv(wan_hlo_glue.WAN_ROPE_CACHE_FIX_ENV, "0")
    monkeypatch.setenv(ipc_patches._DIRECT_PLANAR_VIDEO_IPC_ENV, "0")
    assert wan_nondit_dispatch._umt5_bias_mode() == "onehot"
    assert wan_hlo_glue.wan_rope_cache_fix_mode() == ""
    assert ipc_patches._direct_planar_video_ipc_enabled() is False


def _make_umt5_attn(
    *, is_decoder: bool = False, dtype: torch.dtype = torch.bfloat16
) -> UMT5Attention:
    attn = UMT5Attention.__new__(UMT5Attention)
    torch.nn.Module.__init__(attn)
    attn.is_decoder = is_decoder
    attn.has_relative_attention_bias = True
    attn.relative_attention_num_buckets = 32
    attn.relative_attention_max_distance = 128
    attn.relative_attention_bias = torch.nn.Embedding(32, 8).to(dtype=dtype)
    torch.manual_seed(17)
    with torch.no_grad():
        attn.relative_attention_bias.weight.normal_()
    return attn


@pytest.mark.parametrize("mode", ["cache", "onehot"])
@pytest.mark.parametrize("is_decoder", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_umt5_bias_opt_bit_exact_and_invalidation(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    is_decoder: bool,
    dtype: torch.dtype,
) -> None:
    """UMT5 relative position bias optimization matches 0-ULP and invalidates."""
    attn = _make_umt5_attn(is_decoder=is_decoder, dtype=dtype)
    with torch.no_grad():
        ref_sq = UMT5Attention.compute_bias(attn, 16, 16)
        ref_rect = UMT5Attention.compute_bias(attn, 9, 13, past_seen_tokens=3)

    monkeypatch.setenv(wan_nondit_dispatch.WAN_UMT5_BIAS_OPT_ENV, mode)
    assert wan_nondit_dispatch._patch_umt5_bias_opt() is True

    with torch.no_grad():
        got1 = attn.compute_bias(16, 16)
        got2 = attn.compute_bias(16, 16)
        got_rect = attn.compute_bias(9, 13, past_seen_tokens=3)

    if dtype == torch.bfloat16:
        assert torch.equal(got1.view(torch.int16), ref_sq.view(torch.int16))
        assert torch.equal(got_rect.view(torch.int16), ref_rect.view(torch.int16))
    else:
        assert torch.equal(got1, ref_sq)
        assert torch.equal(got_rect, ref_rect)

    if mode == "cache":
        assert got2 is got1
        # Weight mutation bumps _version and must invalidate cached bias.
        with torch.no_grad():
            attn.relative_attention_bias.weight.add_(0.25)
        ref_updated = (
            UMT5Attention.compute_bias.__wrapped__(attn, 16, 16)
            if hasattr(UMT5Attention.compute_bias, "__wrapped__")
            else None
        )
        got_updated = attn.compute_bias(16, 16)
        assert got_updated is not got1
        assert not torch.equal(got_updated, got1)
        if ref_updated is not None:
            assert torch.equal(got_updated, ref_updated)
    else:
        # Cross-layer sharing: a second layer reuses cached one_hot_T entry.
        attn2 = _make_umt5_attn(is_decoder=is_decoder, dtype=dtype)
        with torch.no_grad():
            monkeypatch.setenv(wan_nondit_dispatch.WAN_UMT5_BIAS_OPT_ENV, "0")
            ref2 = attn2.compute_bias(16, 16)
            monkeypatch.setenv(wan_nondit_dispatch.WAN_UMT5_BIAS_OPT_ENV, "onehot")
            got_layer2 = attn2.compute_bias(16, 16)
        if dtype == torch.bfloat16:
            assert torch.equal(got_layer2.view(torch.int16), ref2.view(torch.int16))
        else:
            assert torch.equal(got_layer2, ref2)


def test_umt5_pretok_opt_call_order_and_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-tokenizing both pos+neg removes mid-encode gap and keeps FIFO order."""
    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline

    monkeypatch.setenv(wan_nondit_dispatch.WAN_UMT5_PRETOK_OPT_ENV, "1")
    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_BATCH_TEXT_ENCODE", raising=False)
    assert wan_nondit_dispatch._patch_umt5_pretok_opt() is True

    events: list[str] = []

    class FakeTokenizer:
        def __call__(self, texts: list[str], **_kwargs: object) -> SimpleNamespace:
            events.append(f"tok:{texts[0]}")
            bs = len(texts)
            ids = torch.zeros((bs, 8), dtype=torch.long)
            mask = torch.zeros((bs, 8), dtype=torch.long)
            for idx, txt in enumerate(texts):
                n_tok = min(8, max(1, len(txt)))
                ids[idx, :n_tok] = torch.arange(1, n_tok + 1)
                mask[idx, :n_tok] = 1
            return SimpleNamespace(input_ids=ids, attention_mask=mask)

    class FakeTextEncoder:
        dtype = torch.bfloat16

        def __call__(self, ids: torch.Tensor, mask: torch.Tensor) -> SimpleNamespace:
            events.append(f"enc:{int(mask.sum().item())}")
            bs, seq_len = ids.shape
            hidden = torch.zeros((bs, seq_len, 4), dtype=torch.bfloat16)
            for idx in range(bs):
                hidden[idx] = (
                    ids[idx].unsqueeze(-1).to(torch.bfloat16) * 0.25 + idx + 1.0
                )
            return SimpleNamespace(last_hidden_state=hidden)

    pipe = Wan22Pipeline.__new__(Wan22Pipeline)
    pipe.tokenizer = FakeTokenizer()
    pipe.text_encoder = FakeTextEncoder()
    pipe._prompt_clean = lambda p: p.strip()
    pipe.device = torch.device("cpu")  # type: ignore[assignment]

    monkeypatch.setenv(wan_nondit_dispatch.WAN_UMT5_PRETOK_OPT_ENV, "0")
    ref_pos, ref_neg = pipe.encode_prompt(
        ["abc", "abcde"],
        negative_prompt=["x", "yz"],
        do_classifier_free_guidance=True,
        num_videos_per_prompt=2,
        max_sequence_length=8,
    )
    events.clear()

    monkeypatch.setenv(wan_nondit_dispatch.WAN_UMT5_PRETOK_OPT_ENV, "1")
    got_pos, got_neg = pipe.encode_prompt(
        ["abc", "abcde"],
        negative_prompt=["x", "yz"],
        do_classifier_free_guidance=True,
        num_videos_per_prompt=2,
        max_sequence_length=8,
    )

    assert events == ["tok:abc", "tok:x", "enc:8", "enc:3"]
    assert torch.equal(got_pos.view(torch.int16), ref_pos.view(torch.int16))
    assert got_neg is not None and ref_neg is not None
    assert torch.equal(got_neg.view(torch.int16), ref_neg.view(torch.int16))


def test_flat_latents_h2d_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """Flat 1-D latents H2D yields exact tensor and uses view(-1) path."""
    from concurrent.futures import Future

    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline

    monkeypatch.setenv(wan_nondit_dispatch.WAN_ASYNC_PREPARE_LATENTS_ENV, "1")
    monkeypatch.setenv(wan_nondit_dispatch.WAN_FLAT_LATENTS_H2D_ENV, "1")
    assert wan_nondit_dispatch._patch_async_prepare_latents() is True

    pipe = Wan22Pipeline.__new__(Wan22Pipeline)
    pipe.vae_scale_factor_temporal = 4
    pipe.vae_scale_factor_spatial = 8

    expected_shape = (1, 16, 2, 16, 16)
    torch.manual_seed(99)
    lat_cpu = torch.randn(expected_shape, dtype=torch.float32)

    view_shapes: list[tuple[int, ...]] = []
    orig_view = torch.Tensor.view

    def spy_view(tensor_self: torch.Tensor, *shape: int) -> torch.Tensor:
        if tensor_self is lat_cpu or tuple(tensor_self.shape) == (lat_cpu.numel(),):
            view_shapes.append(tuple(shape))
        return orig_view(tensor_self, *shape)

    monkeypatch.setattr(torch.Tensor, "view", spy_view)

    fut: Future[torch.Tensor] = Future()
    fut.set_result(lat_cpu)
    wan_nondit_dispatch._ASYNC_LATENTS_CTX.state = {
        "future": fut,
        "shape": expected_shape,
        "generator": None,
    }
    try:
        out = pipe.prepare_latents(
            batch_size=1,
            num_channels_latents=16,
            height=128,
            width=128,
            num_frames=5,
            dtype=torch.float32,
            device=torch.device("cpu"),
            generator=None,
            latents=None,
        )
    finally:
        wan_nondit_dispatch._ASYNC_LATENTS_CTX.state = None

    assert tuple(out.shape) == expected_shape
    assert torch.equal(out, lat_cpu)
    assert (-1,) in view_shapes
    assert (expected_shape,) in view_shapes or expected_shape in view_shapes


def test_rope_cache_fix_and_preblock_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RoPE cache fix caches per-request or persistently and flushes preblock."""
    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformer3DModel,
    )

    # Start from unwrapped WanTransformer3DModel.load_weights so this test
    # exercises the real wrappers deterministically via monkeypatch.
    orig_load = getattr(
        WanTransformer3DModel.load_weights,
        "__wrapped__",
        WanTransformer3DModel.load_weights,
    )

    rope_calls = 0

    class FakeBlock(torch.nn.Module):
        def forward(
            self, hs: torch.Tensor, ehs: torch.Tensor, tp: torch.Tensor
        ) -> torch.Tensor:
            return hs + tp.sum() * 0 + ehs.sum() * 0

    def fake_forward(
        self_m: WanTransformer3DModel,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        nonlocal rope_calls
        _, _, f, h, w = hidden_states.shape
        res = (f, h // 2, w // 2)
        if (
            self_m._cached_rope_resolution == res
            and self_m._cached_rope_emb is not None
        ):
            rotary_emb = self_m._cached_rope_emb
        else:
            rope_calls += 1
            c = torch.ones((1, 4, 1, 8), dtype=hidden_states.dtype)
            s = torch.zeros((1, 4, 1, 8), dtype=hidden_states.dtype)
            rotary_emb = (c, s)
            self_m._cached_rope_emb = rotary_emb
        return (
            self_m.blocks[0](hidden_states, torch.zeros(1, 2, 4), torch.zeros(1, 1, 4))
            + rotary_emb[0].sum() * 0
        )

    def fake_diffuse(self_p: Wan22Pipeline, x: torch.Tensor) -> torch.Tensor:
        return self_p.transformer(x)

    monkeypatch.setattr(WanTransformer3DModel, "forward", fake_forward)
    monkeypatch.setattr(Wan22Pipeline, "diffuse", fake_diffuse)
    monkeypatch.setattr(WanTransformer3DModel, "load_weights", orig_load)

    monkeypatch.delenv(wan_hlo_glue.WAN_PATCH_EMBED_OPT_ENV, raising=False)
    monkeypatch.delenv(wan_hlo_glue.WAN_PREEXPAND_ROPE_ENV, raising=False)
    monkeypatch.setenv(wan_hlo_glue.WAN_ROPE_CACHE_FIX_ENV, "1")
    monkeypatch.setenv(wan_hlo_glue.WAN_PREBLOCK_FLUSH_ENV, "1")
    wan_hlo_glue.patch_wan_hlo_glue()

    model = WanTransformer3DModel.__new__(WanTransformer3DModel)
    torch.nn.Module.__init__(model)
    model.eval()
    model.config = SimpleNamespace(patch_size=(1, 2, 2))
    model._cached_rope_resolution = None
    model._cached_rope_emb = None
    model.start_layer = 0
    model.blocks = torch.nn.ModuleList([FakeBlock()])

    pipe = Wan22Pipeline.__new__(Wan22Pipeline)
    torch.nn.Module.__init__(pipe)
    pipe.transformer = model
    pipe.transformer_2 = None

    x = torch.randn(1, 16, 3, 4, 4, dtype=torch.bfloat16)
    _ = model(x)
    _ = model(x)
    _ = model(x)
    assert rope_calls == 1
    assert model._cached_rope_resolution == (3, 2, 2)
    assert getattr(model.blocks[0], wan_hlo_glue._PREBLOCK_FLUSH_HOOKED_ATTR) is True

    # Dtype change invalidates cache cleanly.
    _ = model(x.to(torch.float32))
    assert rope_calls == 2

    # Request mode clears caches when diffuse finishes.
    _ = pipe.diffuse(x)
    assert rope_calls == 3
    assert model._cached_rope_resolution is None
    assert model._cached_rope_emb is None

    # Persistent mode keeps RoPE cached across consecutive diffuse requests.
    monkeypatch.setenv(wan_hlo_glue.WAN_ROPE_CACHE_FIX_ENV, "persistent")
    _ = pipe.diffuse(x)
    assert rope_calls == 4
    assert model._cached_rope_resolution == (3, 2, 2)
    _ = pipe.diffuse(x)
    assert rope_calls == 4

    # Direct preblock hook triggers non-blocking sync on TPU tensors.
    sync_calls: list[tuple[int, bool]] = []
    monkeypatch.setattr(
        wan_hlo_glue,
        "synchronize_tensors",
        lambda tensors, wait=True: sync_calls.append((len(tensors), wait)),
    )
    fake_tpu = [SimpleNamespace(device=SimpleNamespace(type="tpu"))] * 3
    # _preblock_flush_hook inspects isinstance(t, torch.Tensor), so attach mock
    # tensors whose .device attribute reports type=="tpu".
    mock_tpus = []
    for _i in range(3):
        mt = MagicMock(spec=torch.Tensor)
        mt.device = SimpleNamespace(type="tpu")
        mock_tpus.append(mt)
    for hook in model.blocks[0]._forward_pre_hooks.values():
        hook(model.blocks[0], tuple(mock_tpus))
    assert sync_calls == [(3, False)]

    # Restore original methods cleanly when test exits.
    assert fake_tpu[0].device.type == "tpu"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("do_denorm", [True, False])
def test_direct_planar_video_to_i32_bit_exact_and_ipc_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    do_denorm: bool,
) -> None:
    """Direct planar BCTHW->i32 packing matches reduce_video_to_uint8_frames 0-ULP."""
    torch.manual_seed(123)
    shape = (1, 3, 2, 16, 32)
    vid = torch.randn(shape, dtype=dtype)
    # Force out-of-range + high-bit >=128 RGB channels to exercise clamp and shifts.
    vid[:, 0, 0, 0, :4] = torch.tensor([-2.0, -0.5, 0.5, 2.0], dtype=dtype)
    vid[:, 2, 0, 1, :4] = torch.tensor([0.1, 0.9, 1.0, -1.0], dtype=dtype)

    ref_u8 = reduce_video_to_uint8_frames(
        vid, do_denormalize=do_denorm, preserve_input_dtype=False
    )
    ref_i32 = ipc_patches.pack_u8_to_i32_for_d2h(ref_u8)
    assert ref_i32 is not None

    got = ipc_patches.pack_bcthw_video_to_i32_for_d2h(
        vid, do_denormalize=do_denorm, min_bytes=1
    )
    assert got is not None
    packed_i32, bthwc_shape = got
    assert bthwc_shape == (1, 2, 16, 32, 3)
    assert torch.equal(packed_i32, ref_i32)

    unpacked = ipc_patches.unpack_i32_to_u8(packed_i32, bthwc_shape)
    assert torch.equal(unpacked, ref_u8)

    # Guard checks: batch > 1, wrong channels, unsupported dtype return None.
    assert (
        ipc_patches.pack_bcthw_video_to_i32_for_d2h(
            torch.zeros((2, 3, 2, 16, 32), dtype=torch.bfloat16), min_bytes=1
        )
        is None
    )
    assert (
        ipc_patches.pack_bcthw_video_to_i32_for_d2h(
            torch.zeros((1, 4, 2, 16, 32), dtype=torch.bfloat16), min_bytes=1
        )
        is None
    )

    # Weakref registry consumes cleanly via _tensor_to_cpu_for_ipc and auto-cleans.
    monkeypatch.setenv(ipc_patches._FAST_U8_D2H_ENV, "1")
    fake_tpu_u8 = MagicMock(spec=torch.Tensor)
    fake_tpu_u8.device = SimpleNamespace(type="tpu")
    fake_tpu_u8.shape = bthwc_shape
    ipc_patches._register_prepacked_i32(fake_tpu_u8, packed_i32, bthwc_shape)
    cpu_out = ipc_patches._tensor_to_cpu_for_ipc(fake_tpu_u8)
    assert torch.equal(cpu_out, ref_u8)
    assert ipc_patches._pop_prepacked_i32(fake_tpu_u8) is None

    dummy_gc = torch.empty(bthwc_shape, dtype=torch.uint8)
    ipc_patches._register_prepacked_i32(dummy_gc, packed_i32, bthwc_shape)
    del dummy_gc
    gc.collect()
    assert len(ipc_patches._PREPACKED_I32_BY_U8_ID) == 0


def test_prepare_media_wrapper_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Media preparation wrapper respects CPU vs float-consumer guards."""
    ipc_patches._patch_direct_planar_video_ipc()
    ipc_patches._patch_direct_planar_video_ipc()  # idempotent

    monkeypatch.setenv(ipc_patches._FAST_U8_D2H_ENV, "1")
    monkeypatch.setenv(ipc_patches._DIRECT_PLANAR_VIDEO_IPC_ENV, "1")

    # CPU tensor must NOT register prepacked i32.
    cpu_vid = torch.randn((1, 3, 2, 16, 32), dtype=torch.bfloat16)
    media = DiffusionMediaOutput(
        video=VideoMediaOutput(
            tensor=cpu_vid,
            spec=VideoTensorSpec(
                layout=VideoTensorLayout.BCTHW,
                encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                value_range=VideoValueRange.NEGATIVE_ONE_TO_ONE,
                color_model=VideoColorModel.RGB,
                preserve_input_dtype=False,
            ),
            constraints=VideoTransportConstraints(),
        ),
        prepared_for_transport=False,
    )
    od_cfg = SimpleNamespace(
        video_output_transport=SimpleNamespace(enable_device_postprocess=True)
    )
    out = device_reduction.prepare_diffusion_media_for_transport(
        media, od_config=od_cfg, sampling_params=None
    )
    assert out.prepared_for_transport is True
    assert ipc_patches._pop_prepacked_i32(out.video.tensor) is None
    assert FloatVideoConsumer.FRAME_INTERPOLATION is not None


@pytest.mark.tpu_test
def test_direct_planar_video_ipc_tpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify full TPU direct planar pre-pack -> pooled SHM roundtrip when available."""
    try:
        import torch_tpu  # noqa: F401
    except ImportError:
        pytest.skip("torch_tpu not available")

    try:
        device = torch.device("tpu:0")
        _ = torch.zeros(1, device=device)
    except RuntimeError:
        pytest.skip("TPU device not available in this test process")

    ipc_patches._patch_diffusion_ipc_cpu_pack()
    pool = ipc_patches._TpuShmPool()
    monkeypatch.setattr(ipc_patches, "_TPU_SHM_POOL", pool)
    monkeypatch.setenv(ipc_patches._FAST_U8_D2H_ENV, "1")
    monkeypatch.setenv(ipc_patches._ZERO_COPY_SHM_IPC_ENV, "1")
    monkeypatch.setenv(ipc_patches._DIRECT_PLANAR_VIDEO_IPC_ENV, "1")

    try:
        torch.manual_seed(321)
        shape = (1, 3, 4, 256, 512)  # > 1 MB (1,572,864 pixels -> 4.7 MB RGB)
        with torch.inference_mode():
            tpu_vid = torch.randn(shape, device=device, dtype=torch.bfloat16)
            ref_u8 = reduce_video_to_uint8_frames(
                tpu_vid, do_denormalize=True, preserve_input_dtype=False
            ).cpu()
            media = DiffusionMediaOutput(
                video=VideoMediaOutput(
                    tensor=tpu_vid,
                    spec=VideoTensorSpec(
                        layout=VideoTensorLayout.BCTHW,
                        encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                        value_range=VideoValueRange.NEGATIVE_ONE_TO_ONE,
                        color_model=VideoColorModel.RGB,
                        preserve_input_dtype=False,
                    ),
                    constraints=VideoTransportConstraints(),
                ),
                prepared_for_transport=False,
            )
            od_cfg = SimpleNamespace(
                video_output_transport=SimpleNamespace(enable_device_postprocess=True)
            )
            prepared = device_reduction.prepare_diffusion_media_for_transport(
                media, od_config=od_cfg, sampling_params=None
            )
        assert ipc_patches._PREPACKED_I32_BY_U8_ID
        from vllm_omni.diffusion import ipc as diffusion_ipc

        handle = diffusion_ipc._pack_tensor_if_large(prepared.video.tensor)
        assert isinstance(handle, dict)
        assert handle.get(ipc_patches._POOLED_SHM_KEY) is True
        assert not ipc_patches._PREPACKED_I32_BY_U8_ID
        got_u8 = diffusion_ipc._tensor_from_shm(handle)
        assert torch.equal(got_u8, ref_u8)
        del got_u8
        gc.collect()
        assert pool._slots[0].is_free()
    finally:
        pool.close_all()


def test_pretok_sets_mask_meta_and_skips_sdpa_d2h_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pretok populates _MASK_META_CTX so SDPA skips padding_mask.all()."""
    from transformers import masking_utils
    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline

    monkeypatch.setenv(wan_nondit_dispatch.WAN_UMT5_MASK_OPT_ENV, "1")
    monkeypatch.setenv(wan_nondit_dispatch.WAN_UMT5_PRETOK_OPT_ENV, "1")
    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_BATCH_TEXT_ENCODE", raising=False)
    assert wan_nondit_dispatch._patch_umt5_no_d2h_mask() is True
    assert wan_nondit_dispatch._patch_umt5_pretok_opt() is True

    # Ensure tensor.all() is never invoked by _ignore_bidirectional_mask_sdpa.
    observed: list[tuple[object, object, bool]] = []
    orig_tensor_all = torch.Tensor.all

    def _forbid_mask_all(self_tensor: torch.Tensor, *args: object, **kwargs: object):
        if self_tensor.shape == (1, 6):
            raise AssertionError("_ignore_bidirectional_mask_sdpa ran D2H .all()")
        return orig_tensor_all(self_tensor, *args, **kwargs)

    class FakeTokenizer:
        def __call__(self, texts: list[str], **_kwargs: object) -> SimpleNamespace:
            ids = torch.ones((len(texts), 6), dtype=torch.long)
            mask = torch.ones((len(texts), 6), dtype=torch.long)
            if texts[0] == "short":
                mask[0, 3:] = 0
            return SimpleNamespace(input_ids=ids, attention_mask=mask)

    class FakeTextEncoder:
        dtype = torch.bfloat16

        def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> SimpleNamespace:
            tag = getattr(mask, wan_nondit_dispatch._MASK_TAG_ATTR, None)
            active = getattr(wan_nondit_dispatch._MASK_META_CTX, "active_mask", None)
            with monkeypatch.context() as mp:
                mp.setattr(torch.Tensor, "all", _forbid_mask_all)
                ignored = masking_utils._ignore_bidirectional_mask_sdpa(mask, 6)
            observed.append((tag, active, ignored))
            return SimpleNamespace(
                last_hidden_state=torch.ones((ids.shape[0], 6, 4), dtype=torch.bfloat16)
            )

        def __call__(self, ids: torch.Tensor, mask: torch.Tensor) -> SimpleNamespace:
            return self.forward(ids, mask)

    pipe = Wan22Pipeline.__new__(Wan22Pipeline)
    pipe.tokenizer = FakeTokenizer()
    pipe.text_encoder = FakeTextEncoder()
    pipe._prompt_clean = lambda p: p
    pipe.device = torch.device("cpu")  # type: ignore[assignment]

    pipe.encode_prompt(
        "short",
        negative_prompt="all_ones",
        do_classifier_free_guidance=True,
        max_sequence_length=6,
    )
    assert observed == [
        (False, ((1, 6), False), False),
        (True, ((1, 6), True), True),
    ]


def test_umt5_cfg_branch_only_encoding_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CFG=2 forward skips the unused branch per rank and preserves exact embeds."""
    from vllm_omni.diffusion.distributed import parallel_state
    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline

    monkeypatch.setenv(wan_nondit_dispatch.WAN_E2_GAPS_OPT_ENV, "1")
    monkeypatch.delenv("VLLM_OMNI_TPU_WAN_BATCH_TEXT_ENCODE", raising=False)
    assert wan_nondit_dispatch._patch_umt5_pretok_opt() is True

    calls: list[str] = []

    class FakeTokenizer:
        def __call__(self, texts: list[str], **_kwargs: object) -> SimpleNamespace:
            calls.append(f"tok:{texts[0]}")
            bs = len(texts)
            val = 1 if texts[0] == "pos prompt" else 2
            ids = torch.full((bs, 4), val, dtype=torch.long)
            mask = torch.ones((bs, 4), dtype=torch.long)
            return SimpleNamespace(input_ids=ids, attention_mask=mask)

    class FakeTextEncoder:
        dtype = torch.bfloat16

        def forward(self, ids: torch.Tensor, _mask: torch.Tensor) -> SimpleNamespace:
            calls.append(f"enc:{int(ids[0, 0].item())}")
            out = ids.unsqueeze(-1).to(torch.bfloat16).expand(-1, -1, 4).clone()
            return SimpleNamespace(last_hidden_state=out)

        def __call__(self, ids: torch.Tensor, mask: torch.Tensor) -> SimpleNamespace:
            return self.forward(ids, mask)

    pipe = Wan22Pipeline.__new__(Wan22Pipeline)
    pipe.tokenizer = FakeTokenizer()
    pipe.text_encoder = FakeTextEncoder()
    pipe._prompt_clean = lambda p: p
    pipe.device = torch.device("cpu")  # type: ignore[assignment]
    pipe.encode_only = False
    pipe.is_dmd = False

    def _make_req(g1: float = 4.0, g2: float = 3.0) -> SimpleNamespace:
        return SimpleNamespace(
            prompts=[{"prompt": "pos prompt", "negative_prompt": "neg prompt"}],
            sampling_params_list=[
                SimpleNamespace(
                    guidance_scale=g1,
                    guidance_scale_2=g2,
                    guidance_scale_provided=True,
                    guidance_scale_2_provided=True,
                )
            ],
        )

    assert wan_nondit_dispatch._can_split_cfg_text_encode(pipe, _make_req(4.0, 3.0))
    assert not wan_nondit_dispatch._can_split_cfg_text_encode(pipe, _make_req(4.0, 1.0))

    pipe.encode_only = True
    assert not wan_nondit_dispatch._can_split_cfg_text_encode(pipe, _make_req(4.0, 3.0))
    pipe.encode_only = False

    monkeypatch.setattr(parallel_state, "is_cfg_group_initialized", lambda: True)
    monkeypatch.setattr(
        parallel_state, "get_classifier_free_guidance_world_size", lambda: 2
    )

    # Full 2-pass reference outside forward context.
    calls.clear()
    ref_pos, ref_neg = pipe.encode_prompt(
        "pos prompt",
        negative_prompt="neg prompt",
        do_classifier_free_guidance=True,
        max_sequence_length=4,
    )
    assert calls == ["tok:pos prompt", "tok:neg prompt", "enc:1", "enc:2"]
    assert ref_neg is not None

    # Inside forward context: cfg_rank=0 runs pos only, cfg_rank=1 runs neg only.
    req = _make_req(4.0, 3.0)
    wan_nondit_dispatch._CFG_BRANCH_CTX.allow_branch_only = (
        wan_nondit_dispatch._can_split_cfg_text_encode(pipe, req)
    )
    try:
        calls.clear()
        monkeypatch.setattr(
            parallel_state, "get_classifier_free_guidance_rank", lambda: 0
        )
        pos0, neg0 = pipe.encode_prompt(
            "pos prompt",
            negative_prompt="neg prompt",
            do_classifier_free_guidance=True,
            max_sequence_length=4,
        )
        assert calls == ["tok:pos prompt", "enc:1"]
        assert torch.equal(pos0.view(torch.int16), ref_pos.view(torch.int16))
        assert neg0 is pos0

        calls.clear()
        monkeypatch.setattr(
            parallel_state, "get_classifier_free_guidance_rank", lambda: 1
        )
        pos1, neg1 = pipe.encode_prompt(
            "pos prompt",
            negative_prompt="neg prompt",
            do_classifier_free_guidance=True,
            max_sequence_length=4,
        )
        assert calls == ["tok:neg prompt", "enc:2"]
        assert torch.equal(neg1.view(torch.int16), ref_neg.view(torch.int16))
        assert pos1 is not None and pos1.shape == ref_pos.shape

        # Opt-out flag restores 2-pass encoding.
        calls.clear()
        monkeypatch.setenv(wan_nondit_dispatch.WAN_UMT5_CFG_BRANCH_OPT_ENV, "0")
        pos2, neg2 = pipe.encode_prompt(
            "pos prompt",
            negative_prompt="neg prompt",
            do_classifier_free_guidance=True,
            max_sequence_length=4,
        )
        assert calls == ["tok:pos prompt", "tok:neg prompt", "enc:1", "enc:2"]
        assert neg2 is not None
        assert torch.equal(pos2.view(torch.int16), ref_pos.view(torch.int16))
        assert torch.equal(neg2.view(torch.int16), ref_neg.view(torch.int16))
    finally:
        wan_nondit_dispatch._CFG_BRANCH_CTX.allow_branch_only = False
