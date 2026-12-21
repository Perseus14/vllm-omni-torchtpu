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
from __future__ import annotations

import importlib
import sys
import types

import pytest
import torch
from vllm_omni.diffusion import ipc
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.media import (
    DiffusionMediaOutput,
    VideoMediaOutput,
    VideoTensorEncoding,
    VideoTensorLayout,
    VideoTensorSpec,
    VideoValueRange,
)
from vllm_omni.diffusion.postprocess.media import finalize_diffusion_media
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

from vllm_omni_torchtpu.patches import wan_output_path

_ORIG_PACK = ipc._pack_tensor_if_large


@pytest.fixture
def clean_ipc(monkeypatch):
    monkeypatch.setattr(ipc, "_pack_tensor_if_large", _ORIG_PACK)
    yield ipc


@pytest.fixture
def stub_orig_pack(clean_ipc, monkeypatch):
    """Install a recording stand-in for the stock packer, then the fast pack."""
    calls: list[tuple] = []

    def _orig_pack(val, d2h_stream=None, created=None, *, enable_registered_shm=False):
        calls.append((val, d2h_stream, created, enable_registered_shm))
        return {"fallback": val.dtype}

    monkeypatch.setattr(clean_ipc, "_pack_tensor_if_large", _orig_pack)
    monkeypatch.setenv(wan_output_path.ENV, "1")
    assert wan_output_path.apply_wan_output_path_patch() is True
    return calls


def test_apply_gated_and_idempotent(clean_ipc, monkeypatch):
    assert wan_output_path.ENV == "VLLM_OMNI_FAST_OUTPUT"
    monkeypatch.delenv(wan_output_path.ENV, raising=False)
    assert wan_output_path.apply_wan_output_path_patch() is False
    assert clean_ipc._pack_tensor_if_large is _ORIG_PACK

    monkeypatch.setenv(wan_output_path.ENV, "0")
    assert wan_output_path.apply_wan_output_path_patch() is False
    assert clean_ipc._pack_tensor_if_large is _ORIG_PACK

    monkeypatch.setenv(wan_output_path.ENV, "1")
    assert wan_output_path.apply_wan_output_path_patch() is True
    patched_fn = clean_ipc._pack_tensor_if_large
    assert patched_fn is not _ORIG_PACK
    assert getattr(patched_fn, wan_output_path._OUTPUT_PATH_PATCHED, False) is True
    assert wan_output_path.apply_wan_output_path_patch() is False
    assert clean_ipc._pack_tensor_if_large is patched_fn


def test_worker_drift_guards_skip_cleanly(clean_ipc, monkeypatch):
    monkeypatch.setenv(wan_output_path.ENV, "1")
    monkeypatch.setattr(clean_ipc, "_new_shm_array", None)
    assert wan_output_path.apply_wan_output_path_patch() is False
    assert clean_ipc._pack_tensor_if_large is _ORIG_PACK


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fast_shm_roundtrip_bit_identical(clean_ipc, monkeypatch, dtype):
    monkeypatch.setenv(wan_output_path.ENV, "1")
    assert wan_output_path.apply_wan_output_path_patch() is True

    torch.manual_seed(0)
    # Exceeds _SHM_TENSOR_THRESHOLD (1_000_000 bytes).
    video = torch.randn(1, 3, 17, 128, 128, dtype=dtype)
    expected = video.clone()

    media = DiffusionMediaOutput(
        video=VideoMediaOutput(
            tensor=video,
            spec=VideoTensorSpec(
                layout=VideoTensorLayout.BCTHW,
                encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                value_range=VideoValueRange.NEGATIVE_ONE_TO_ONE,
            ),
        ),
        prepared_for_transport=True,
    )
    out = DiffusionOutput(media=media)
    packed = clean_ipc.pack_diffusion_output_shm(out)
    handle = packed.media["video"]["tensor"]
    assert handle["__tensor_shm__"] is True
    assert handle["borrow_on_unpack"] is True
    assert handle["nbytes"] == expected.numel() * expected.element_size()
    if dtype == torch.bfloat16:
        assert handle["numpy_dtype"] == "uint16"
        assert handle["torch_dtype_view"] is True

    unpacked = clean_ipc.unpack_diffusion_output_shm(packed)
    got_tensor = unpacked.media.video.tensor
    assert got_tensor.dtype == dtype
    assert torch.equal(got_tensor, expected)

    # Also verify finalize_diffusion_media produces bit-identical numpy frames.
    params = OmniDiffusionSamplingParams(output_type="np")
    ref_media = DiffusionMediaOutput(
        video=VideoMediaOutput(
            tensor=expected,
            spec=VideoTensorSpec(
                layout=VideoTensorLayout.BCTHW,
                encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                value_range=VideoValueRange.NEGATIVE_ONE_TO_ONE,
            ),
        ),
        prepared_for_transport=True,
    )
    got_np = finalize_diffusion_media(unpacked.media, sampling_params=params)[
        "payload"
    ]["video"]
    ref_np = finalize_diffusion_media(ref_media, sampling_params=params)["payload"][
        "video"
    ]
    assert got_np.dtype == ref_np.dtype
    assert (got_np == ref_np).all()


def test_small_tensor_and_non_contiguous_view(clean_ipc, monkeypatch):
    monkeypatch.setenv(wan_output_path.ENV, "1")
    wan_output_path.apply_wan_output_path_patch()

    small = torch.randn(2, 4, dtype=torch.bfloat16)
    res_small = clean_ipc._pack_tensor_if_large(small)
    assert isinstance(res_small, torch.Tensor)
    assert res_small.device.type == "cpu"
    assert torch.equal(res_small, small)

    # Non-contiguous slice larger than threshold must round-trip cleanly.
    big = torch.randn(1, 3, 17, 128, 130, dtype=torch.bfloat16)[..., :128]
    assert not big.is_contiguous()
    created: list[dict] = []
    handle = clean_ipc._pack_tensor_if_large(big, created=created)
    assert len(created) == 1
    restored = clean_ipc._tensor_from_shm(handle)
    assert restored.dtype == torch.bfloat16
    assert torch.equal(restored, big)


def test_unsupported_numpy_dtype_falls_back_to_orig_pack(clean_ipc, stub_orig_pack):
    fp8 = torch.empty(1024, 1024, dtype=torch.float8_e4m3fn)
    out = clean_ipc._pack_tensor_if_large(fp8)
    assert out == {"fallback": torch.float8_e4m3fn}
    assert [call[0] for call in stub_orig_pack] == [fp8]


def test_storage_probe_error_matches_stock(clean_ipc, monkeypatch):
    """Stock ipc tolerates any untyped_storage() failure; so must the fast pack."""
    monkeypatch.setenv(wan_output_path.ENV, "1")
    assert wan_output_path.apply_wan_output_path_patch() is True

    def _raise(self):
        raise ValueError("no storage")

    monkeypatch.setattr(torch.Tensor, "untyped_storage", _raise)
    small = torch.randn(2, 4)
    assert _ORIG_PACK(small) is small
    assert clean_ipc._pack_tensor_if_large(small) is small


def test_direct_shm_copy_error_unlinks_and_falls_back(
    clean_ipc, stub_orig_pack, monkeypatch
):
    from multiprocessing import shared_memory

    created_names: list[str] = []
    orig_new_shm = clean_ipc._new_shm_array

    def _spy_new_shm(shape, dtype):
        shm, arr, handle = orig_new_shm(shape, dtype)
        created_names.append(handle["name"])
        return shm, arr, handle

    monkeypatch.setattr(clean_ipc, "_new_shm_array", _spy_new_shm)
    monkeypatch.setattr(
        torch.Tensor,
        "copy_",
        lambda self, src: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    big = torch.randn(1, 3, 17, 128, 128, dtype=torch.bfloat16)
    created: list[dict] = []
    stream = object()
    out = clean_ipc._pack_tensor_if_large(
        big, stream, created, enable_registered_shm=True
    )

    # The failed segment is gone and the stock packer got the original call.
    assert out == {"fallback": torch.bfloat16}
    assert len(stub_orig_pack) == 1
    val, d2h_stream, got_created, registered = stub_orig_pack[0]
    assert val is big
    assert d2h_stream is stream
    assert got_created is created
    assert registered is True
    assert created == []
    assert len(created_names) == 1
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=created_names[0])


def test_shm_alloc_error_falls_back(clean_ipc, stub_orig_pack, monkeypatch):
    def _fail_new_shm(shape, dtype):
        raise OSError("no space left on /dev/shm")

    monkeypatch.setattr(clean_ipc, "_new_shm_array", _fail_new_shm)
    big = torch.randn(1, 3, 17, 128, 128, dtype=torch.float32)
    assert clean_ipc._pack_tensor_if_large(big) == {"fallback": torch.float32}
    assert len(stub_orig_pack) == 1


def test_pack_value_roundtrip_non_media_containers(clean_ipc, monkeypatch):
    """The packer is global: it also serves tuple/dict/list pipeline outputs."""
    monkeypatch.setenv(wan_output_path.ENV, "1")
    assert wan_output_path.apply_wan_output_path_patch() is True

    torch.manual_seed(1)
    big_bf16 = torch.randn(1, 3, 17, 128, 128, dtype=torch.bfloat16)
    big_f32 = torch.randn(600, 600, dtype=torch.float32)
    small = torch.randn(4, 4)
    value = ({"video": big_bf16, "meta": small, "fps": 16}, [big_f32])

    created: list[dict] = []
    packed = clean_ipc._pack_value_if_large(value, created=created)
    assert len(created) == 2
    assert packed[0]["video"]["__tensor_shm__"] is True
    assert packed[0]["video"]["torch_dtype_view"] is True
    assert packed[1][0]["__tensor_shm__"] is True
    assert packed[0]["meta"] is small
    assert packed[0]["fps"] == 16

    unpacked = clean_ipc._unpack_if_shm_handle(packed)
    assert unpacked[0]["video"].dtype == torch.bfloat16
    assert torch.equal(unpacked[0]["video"], big_bf16)
    assert unpacked[1][0].dtype == torch.float32
    assert torch.equal(unpacked[1][0], big_f32)


@pytest.fixture
def clean_post_import(monkeypatch, tmp_path):
    monkeypatch.setattr(wan_output_path, "_PENDING", {})
    monkeypatch.syspath_prepend(str(tmp_path))
    names: list[str] = []

    def _make(name: str, body: str) -> str:
        (tmp_path / f"{name}.py").write_text(body)
        names.append(name)
        importlib.invalidate_caches()
        return name

    yield _make
    for name in names:
        sys.modules.pop(name, None)
    if wan_output_path._FINDER in sys.meta_path:
        sys.meta_path.remove(wan_output_path._FINDER)


def test_post_import_hook_fires_once_and_uninstalls(clean_post_import):
    name = clean_post_import("tpu_post_import_probe_ok", "VALUE = 7\n")
    seen: list[types.ModuleType] = []
    wan_output_path._when_imported(name, seen.append)
    assert seen == []
    assert wan_output_path._FINDER in sys.meta_path

    module = importlib.import_module(name)
    assert seen == [module]
    assert module.VALUE == 7
    assert wan_output_path._PENDING == {}
    assert wan_output_path._FINDER not in sys.meta_path
    # The real loader is restored, so reload / introspection see no wrapper.
    assert not isinstance(module.__spec__.loader, wan_output_path._PostImportLoader)
    assert not isinstance(module.__loader__, wan_output_path._PostImportLoader)

    importlib.reload(module)
    assert seen == [module]

    # Already-imported modules get the callback immediately.
    wan_output_path._when_imported(name, seen.append)
    assert seen == [module, module]
    assert wan_output_path._FINDER not in sys.meta_path


def test_post_import_hook_stays_pending_when_import_fails(clean_post_import):
    name = clean_post_import(
        "tpu_post_import_probe_bad", "raise RuntimeError('import boom')\n"
    )
    seen: list[types.ModuleType] = []
    wan_output_path._when_imported(name, seen.append)

    with pytest.raises(RuntimeError, match="import boom"):
        importlib.import_module(name)
    assert seen == []
    assert name in wan_output_path._PENDING
    assert wan_output_path._FINDER in sys.meta_path


def test_engine_output_path_drift_guard():
    fake_mod = types.ModuleType("fake_media")

    def _drifted_finalize(x):
        return x

    fake_mod.finalize_diffusion_media = _drifted_finalize  # type: ignore[attr-defined]
    wan_output_path._patch_postprocess_media(fake_mod)
    assert fake_mod.finalize_diffusion_media is _drifted_finalize  # type: ignore[attr-defined]


def test_engine_output_path_gated_and_bit_identical(monkeypatch):
    import numpy as np
    from vllm_omni.diffusion import diffusion_engine
    from vllm_omni.diffusion.postprocess import media as media_mod

    orig_finalize = media_mod.finalize_diffusion_media
    monkeypatch.setattr(media_mod, "finalize_diffusion_media", orig_finalize)
    monkeypatch.setattr(diffusion_engine, "finalize_diffusion_media", orig_finalize)

    monkeypatch.delenv(wan_output_path.ENV, raising=False)
    assert wan_output_path.apply_wan_output_path_engine_patch() is False
    assert media_mod.finalize_diffusion_media is orig_finalize

    monkeypatch.setenv(wan_output_path.ENV, "1")
    assert wan_output_path.apply_wan_output_path_engine_patch() is True
    assert media_mod.finalize_diffusion_media is not orig_finalize
    assert (
        diffusion_engine.finalize_diffusion_media is media_mod.finalize_diffusion_media
    )

    torch.manual_seed(3)
    for dtype in (torch.bfloat16, torch.float32):
        for value_range in (
            VideoValueRange.NEGATIVE_ONE_TO_ONE,
            VideoValueRange.ZERO_TO_ONE,
        ):
            vid = torch.randn(1, 3, 5, 32, 32, dtype=dtype).clamp(-1.0, 1.0)
            media = DiffusionMediaOutput(
                video=VideoMediaOutput(
                    tensor=vid,
                    spec=VideoTensorSpec(
                        layout=VideoTensorLayout.BCTHW,
                        encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                        value_range=value_range,
                    ),
                ),
                prepared_for_transport=True,
            )
            params = OmniDiffusionSamplingParams(output_type="np")
            ref = orig_finalize(media, sampling_params=params)["payload"]["video"]
            got = media_mod.finalize_diffusion_media(media, sampling_params=params)[
                "payload"
            ]["video"]
            assert got.dtype == ref.dtype
            assert got.flags["C_CONTIGUOUS"]
            assert np.array_equal(got, ref)

    # Grad-enabled ZERO_TO_ONE tensor detaches cleanly before .numpy().
    grad_vid = torch.rand(1, 3, 3, 16, 16, dtype=torch.float32, requires_grad=True)
    grad_media = DiffusionMediaOutput(
        video=VideoMediaOutput(
            tensor=grad_vid,
            spec=VideoTensorSpec(
                layout=VideoTensorLayout.BCTHW,
                encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                value_range=VideoValueRange.ZERO_TO_ONE,
            ),
        ),
        prepared_for_transport=True,
    )
    grad_out = media_mod.finalize_diffusion_media(
        grad_media, sampling_params=OmniDiffusionSamplingParams(output_type="np")
    )["payload"]["video"]
    assert grad_out.shape == (1, 3, 16, 16, 3)

    # Non-np output_type falls back to stock finalize.
    vid = torch.randn(1, 3, 3, 16, 16, dtype=torch.bfloat16)
    pil_media = DiffusionMediaOutput(
        video=VideoMediaOutput(
            tensor=vid,
            spec=VideoTensorSpec(
                layout=VideoTensorLayout.BCTHW,
                encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                value_range=VideoValueRange.NEGATIVE_ONE_TO_ONE,
            ),
        ),
        prepared_for_transport=True,
    )
    pil_params = OmniDiffusionSamplingParams(output_type="pil")
    pil_out = media_mod.finalize_diffusion_media(pil_media, sampling_params=pil_params)
    assert isinstance(pil_out["payload"]["video"], list)


def test_engine_output_path_pending_consumer_falls_back_to_orig(monkeypatch):
    from vllm_omni.diffusion import diffusion_engine
    from vllm_omni.diffusion.media import (
        FloatVideoConsumer,
        VideoTransportConstraints,
    )
    from vllm_omni.diffusion.postprocess import media as media_mod

    calls: list[tuple] = []

    def _spy_finalize(media, *, sampling_params):
        calls.append((media, sampling_params))
        return {"payload": {"video": "from_spy"}, "metadata": {}}

    monkeypatch.setattr(media_mod, "finalize_diffusion_media", _spy_finalize)
    monkeypatch.setattr(diffusion_engine, "finalize_diffusion_media", _spy_finalize)
    monkeypatch.setenv(wan_output_path.ENV, "1")
    assert wan_output_path.apply_wan_output_path_engine_patch() is True

    vid = torch.randn(1, 3, 3, 16, 16, dtype=torch.bfloat16)
    interp_media = DiffusionMediaOutput(
        video=VideoMediaOutput(
            tensor=vid,
            spec=VideoTensorSpec(
                layout=VideoTensorLayout.BCTHW,
                encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                value_range=VideoValueRange.NEGATIVE_ONE_TO_ONE,
            ),
            constraints=VideoTransportConstraints(
                pending_float_consumers=frozenset(
                    {FloatVideoConsumer.FRAME_INTERPOLATION}
                )
            ),
        ),
        prepared_for_transport=True,
    )
    params = OmniDiffusionSamplingParams(output_type="np")
    out = media_mod.finalize_diffusion_media(interp_media, sampling_params=params)
    assert out == {"payload": {"video": "from_spy"}, "metadata": {}}
    assert len(calls) == 1
    assert calls[0][0] is interp_media
    assert calls[0][1] is params
