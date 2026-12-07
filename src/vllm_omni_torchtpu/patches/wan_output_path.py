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
"""TPU runtime patch for fast bit-exact diffusion output transport & finalize.

When ``VLLM_OMNI_FAST_OUTPUT=1`` (default OFF). Both hooks are global: they
apply to every diffusion pipeline served by the process:

1. Worker-side: replaces ``vllm_omni.diffusion.ipc._pack_tensor_if_large`` so
   large tensors are copied directly from device into a POSIX shared-memory
   buffer via ``host_tensor.copy_(src)``, with ``bfloat16`` transferred as raw
   ``uint16`` bits (``torch_dtype_view=True``) and ``borrow_on_unpack=True``.
   The engine's existing ``ipc._tensor_from_shm`` natively borrows that SHM
   mapping and views it back to ``bfloat16`` without copying or widening to
   ``float32``. The copy is synchronous on the default stream: ``d2h_stream``
   and ``enable_registered_shm`` are ignored on the fast path. Any failure
   falls back to the previously installed packer.
2. Engine-side: installs a post-import hook on
   ``vllm_omni.diffusion.postprocess.media.finalize_diffusion_media`` for
   ``NORMALIZED_FLOAT`` ``BCTHW`` video with ``output_type="np"``: it performs
   the exact same dtype denormalize (``mul(0.5).add_(0.5).clamp_(0, 1)``), fuses
   ``BCTHW -> BTHWC`` + ``float32`` conversion, and avoids ``np.stack``'s extra
   copy.
"""

from __future__ import annotations

import functools
import importlib.abc
import inspect
import sys
import threading
from collections.abc import Callable
from types import ModuleType
from typing import Any

from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ENV = "VLLM_OMNI_FAST_OUTPUT"
_OUTPUT_PATH_PATCHED = "_tpu_wan_output_path_patched"
_ENGINE_OUTPUT_PATCHED = "_tpu_wan_engine_output_patched"
_FINALIZE_REQUIRED_PARAMS = frozenset({"media", "sampling_params"})

_PENDING: dict[str, list[Callable[[ModuleType], None]]] = {}
_PENDING_LOCK = threading.RLock()


class _PostImportLoader(importlib.abc.Loader):
    """Wraps a real loader; runs pending callbacks after ``exec_module``."""

    def __init__(self, inner: Any, name: str) -> None:
        self._inner = inner
        self._name = name

    def create_module(self, spec: Any) -> ModuleType | None:
        create = getattr(self._inner, "create_module", None)
        return create(spec) if create is not None else None

    def exec_module(self, module: ModuleType) -> None:
        self._inner.exec_module(module)
        with _PENDING_LOCK:
            callbacks = _PENDING.pop(self._name, [])
            if not _PENDING and _FINDER in sys.meta_path:
                sys.meta_path.remove(_FINDER)
        # Hand the module back to its real loader so ``importlib.reload`` and
        # ``__spec__.loader`` introspection behave as if we were never here.
        spec = getattr(module, "__spec__", None)
        if spec is not None and spec.loader is self:
            spec.loader = self._inner
        if getattr(module, "__loader__", None) is self:
            module.__loader__ = self._inner
        for callback in callbacks:
            callback(module)

    def __getattr__(self, name: str) -> Any:  # e.g. get_resource_reader
        return getattr(self._inner, name)


class _PostImportFinder(importlib.abc.MetaPathFinder):
    """Meta-path finder that wraps the loader of modules with pending hooks."""

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        with _PENDING_LOCK:
            if fullname not in _PENDING:
                return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _PostImportLoader(spec.loader, fullname)
                return spec
        return None


_FINDER = _PostImportFinder()


def _when_imported(name: str, callback: Callable[[ModuleType], None]) -> None:
    """Run ``callback(module)`` once ``name`` is imported (now, if already loaded)."""
    with _PENDING_LOCK:
        module = sys.modules.get(name)
        if module is None:
            _PENDING.setdefault(name, []).append(callback)
            if _FINDER not in sys.meta_path:
                sys.meta_path.insert(0, _FINDER)
            return
    callback(module)


def _make_fast_pack_tensor_if_large(
    orig_pack: Callable[..., Any],
) -> Callable[..., Any]:
    """Build the direct-to-SHM packer; ``orig_pack`` is the fallback."""

    def _fast_pack_tensor_if_large(
        val: Any,
        d2h_stream: Any = None,
        created: list[dict[str, Any]] | None = None,
        *,
        enable_registered_shm: bool = False,
    ) -> Any:
        import numpy as np
        import torch
        from vllm_omni.diffusion import ipc

        view_bytes = val.nelement() * val.element_size()
        try:
            storage_bytes = val.untyped_storage().nbytes()
        except Exception:
            storage_bytes = view_bytes
        if max(view_bytes, storage_bytes) <= ipc._SHM_TENSOR_THRESHOLD:
            return val.detach().cpu() if val.device.type != "cpu" else val

        def _fallback() -> Any:
            return orig_pack(
                val,
                d2h_stream,
                created,
                enable_registered_shm=enable_registered_shm,
            )

        original_dtype = val.dtype
        is_bf16 = original_dtype == torch.bfloat16
        if is_bf16:
            numpy_dtype = np.dtype(np.uint16)
        else:
            try:
                numpy_dtype = torch.empty((), dtype=original_dtype).numpy().dtype
            except TypeError:
                return _fallback()

        shm = shm_array = host_tensor = None
        succeeded = False
        try:
            src = val.detach()
            if not src.is_contiguous():
                src = src.contiguous()
            shm, shm_array, handle = ipc._new_shm_array(tuple(src.shape), numpy_dtype)
            host_tensor = torch.from_numpy(shm_array)
            if is_bf16:
                host_tensor = host_tensor.view(torch.bfloat16)
            host_tensor.copy_(src)
            handle.update(
                {
                    "__tensor_shm__": True,
                    "torch_dtype": str(original_dtype),
                    "borrow_on_unpack": True,
                    **({"torch_dtype_view": True} if is_bf16 else {}),
                }
            )
            succeeded = True
        except Exception as exc:
            logger.warning(
                "Direct-to-SHM output packing failed (%s: %s); "
                "falling back to the stock packer.",
                type(exc).__name__,
                exc,
            )
        finally:
            del host_tensor, shm_array
            if shm is not None:
                shm.close()
                if not succeeded:
                    shm.unlink()
        if not succeeded:
            return _fallback()

        if created is not None:
            created.append(handle)
        return handle

    setattr(_fast_pack_tensor_if_large, _OUTPUT_PATH_PATCHED, True)
    return _fast_pack_tensor_if_large


def apply_wan_output_path_patch() -> bool:
    """Install fast direct-to-SHM output packing when enabled by env.

    Returns:
        True if the patch was installed, False if disabled, already applied,
        or skipped due to upstream API drift.
    """
    if not env_bool(ENV, False)():
        return False

    from vllm_omni.diffusion import ipc

    orig_pack = getattr(ipc, "_pack_tensor_if_large", None)
    if not callable(orig_pack):
        logger.warning(
            "Skipping TPU patch apply_wan_output_path_patch: "
            "vllm_omni.diffusion.ipc._pack_tensor_if_large is missing."
        )
        return False
    if getattr(orig_pack, _OUTPUT_PATH_PATCHED, False):
        return False

    if not callable(getattr(ipc, "_new_shm_array", None)) or not isinstance(
        getattr(ipc, "_SHM_TENSOR_THRESHOLD", None), int
    ):
        logger.warning(
            "Skipping TPU patch apply_wan_output_path_patch: "
            "vllm_omni.diffusion.ipc SHM helpers drifted."
        )
        return False

    ipc._pack_tensor_if_large = _make_fast_pack_tensor_if_large(orig_pack)
    logger.info("Applied TPU patch: direct-to-SHM uint16/borrowed output packing.")
    return True


def _patch_postprocess_media(media_mod: ModuleType) -> None:
    orig_finalize = getattr(media_mod, "finalize_diffusion_media", None)
    if not callable(orig_finalize):
        logger.warning(
            "Skipping TPU engine patch: "
            "vllm_omni.diffusion.postprocess.media.finalize_diffusion_media is missing."
        )
        return
    if getattr(orig_finalize, _ENGINE_OUTPUT_PATCHED, False):
        return

    try:
        params = set(inspect.signature(orig_finalize).parameters)
    except (TypeError, ValueError) as exc:
        logger.warning(
            "Skipping TPU engine patch: could not inspect "
            "finalize_diffusion_media (%s).",
            exc,
        )
        return
    if not _FINALIZE_REQUIRED_PARAMS.issubset(params):
        logger.warning(
            "Skipping TPU engine patch: finalize_diffusion_media signature drifted "
            "(params=%s, required=%s).",
            sorted(params),
            sorted(_FINALIZE_REQUIRED_PARAMS),
        )
        return

    from vllm_omni.diffusion.media import (
        VideoTensorEncoding,
        VideoTensorLayout,
        VideoValueRange,
    )

    @functools.wraps(orig_finalize)
    def _fast_finalize_diffusion_media(
        media: Any,
        *,
        sampling_params: Any,
    ) -> dict[str, object]:
        if not media.prepared_for_transport:
            # Let upstream validate and raise its own error.
            return orig_finalize(media, sampling_params=sampling_params)
        media.validate()
        video = media.video
        output_type = getattr(sampling_params, "output_type", None) or "np"
        if (
            video.constraints.pending_float_consumers
            or output_type != "np"
            or video.spec.encoding is not VideoTensorEncoding.NORMALIZED_FLOAT
            or video.spec.layout is not VideoTensorLayout.BCTHW
        ):
            return orig_finalize(media, sampling_params=sampling_params)

        tensor = video.tensor
        if video.spec.value_range is VideoValueRange.NEGATIVE_ONE_TO_ONE:
            denorm = tensor.mul(0.5)
            denorm.add_(0.5)
            denorm.clamp_(0.0, 1.0)
            tensor = denorm
        frames = (
            tensor.permute(0, 2, 3, 4, 1).float().contiguous().detach().cpu().numpy()
        )
        return {
            "payload": {"video": frames},
            "metadata": {},
        }

    setattr(_fast_finalize_diffusion_media, _ENGINE_OUTPUT_PATCHED, True)
    media_mod.finalize_diffusion_media = _fast_finalize_diffusion_media
    logger.info(
        "Applied TPU engine patch: fast finalize_diffusion_media for BCTHW "
        "NORMALIZED_FLOAT np output."
    )


def _sync_diffusion_engine_binding(engine_mod: ModuleType) -> None:
    from vllm_omni.diffusion.postprocess import media as media_mod

    patched = getattr(media_mod, "finalize_diffusion_media", None)
    if callable(patched) and hasattr(engine_mod, "finalize_diffusion_media"):
        engine_mod.finalize_diffusion_media = patched


def apply_wan_output_path_engine_patch() -> bool:
    """Register post-import engine hooks when ``VLLM_OMNI_FAST_OUTPUT`` is set.

    Returns:
        True if the hooks were registered, False when disabled.
    """
    if not env_bool(ENV, False)():
        return False

    _when_imported("vllm_omni.diffusion.postprocess.media", _patch_postprocess_media)
    _when_imported(
        "vllm_omni.diffusion.diffusion_engine", _sync_diffusion_engine_binding
    )
    return True
