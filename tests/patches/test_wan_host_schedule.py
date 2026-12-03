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
"""CPU parity, registry-scope, and zero-sync tests for ``patches.wan_host_schedule``."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from vllm_omni.diffusion.distributed import pipeline_parallel
from vllm_omni.diffusion.distributed.cfg_parallel import CFGParallelMixin
from vllm_omni.diffusion.distributed.pipeline_parallel import PipelineParallelMixin
from vllm_omni.diffusion.forward_context import (
    DenoiseProgressMixin,
    get_forward_context,
    set_forward_context,
)
from vllm_omni.diffusion.models import wan2_2
from vllm_omni.diffusion.models.schedulers import FlowUniPCMultistepScheduler
from vllm_omni.diffusion.models.wan2_2 import pipeline_wan2_2
from vllm_omni.diffusion.models.wan2_2.scheduling_wan_euler import WanEulerScheduler
from vllm_omni.diffusion.models.wan2_2.wan2_2_s2v_transformer import (
    WanS2VTransformer3DModel,
)
from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
    WanTransformer3DModel,
)
from vllm_omni.diffusion.models.wan2_2.wan2_2_vace_transformer import (
    WanVACETransformer3DModel,
)
from vllm_omni.diffusion.registry import _DIFFUSION_MODELS

from vllm_omni_torchtpu import patches
from vllm_omni_torchtpu.patches import wan_host_schedule

_UPSTREAM_DIFFUSE = pipeline_wan2_2.Wan22Pipeline.diffuse
_UPSTREAM_FLOW_UNIPC = FlowUniPCMultistepScheduler


class _LoopSyncAndH2DCounter(TorchDispatchMode):
    """Counts scalar syncs and cross-device H2D copies during a denoise loop."""

    def __init__(self) -> None:
        super().__init__()
        self.scalar_syncs = 0
        self.h2d_copies = 0

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if func is torch.ops.aten._local_scalar_dense.default:
            self.scalar_syncs += 1
        elif func is torch.ops.aten._to_copy.default and args:
            src = args[0]
            dst_dev = (kwargs or {}).get("device")
            if (
                isinstance(src, torch.Tensor)
                and dst_dev is not None
                and src.device.type != torch.device(dst_dev).type
            ):
                self.h2d_copies += 1
        return func(*args, **(kwargs or {}))


@pytest.fixture
def clean_host_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        pipeline_parallel, "get_pipeline_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(pipeline_wan2_2.Wan22Pipeline, "diffuse", _UPSTREAM_DIFFUSE)
    if hasattr(pipeline_wan2_2.Wan22Pipeline, "_tpu_orig_host_schedule_diffuse"):
        monkeypatch.delattr(
            pipeline_wan2_2.Wan22Pipeline, "_tpu_orig_host_schedule_diffuse"
        )
    for module_name in wan_host_schedule._WAN_HOST_SCHEDULE_PIPELINE_MODULES:
        mod = importlib.import_module(module_name)
        monkeypatch.setattr(mod, "FlowUniPCMultistepScheduler", _UPSTREAM_FLOW_UNIPC)


class _ToyTransformer:
    def __init__(self, name: str, scale: float) -> None:
        self.name = name
        self.scale = scale
        self.do_true_cfg = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        **kwargs: Any,
    ) -> tuple[torch.Tensor]:
        del kwargs
        ts = timestep.float().mean()
        cond = encoder_hidden_states.float().mean()
        pred = hidden_states.float() * self.scale + ts * 1e-3 + cond * 0.1
        return (pred.to(hidden_states.dtype),)

    def __call__(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor]:
        return self.forward(*args, **kwargs)


class _ToyWanPipeline(PipelineParallelMixin, CFGParallelMixin, DenoiseProgressMixin):
    def __init__(
        self,
        *,
        is_dmd: bool = False,
        expand_timesteps: bool = False,
        solver_order: int = 2,
        solver_type: str = "bh2",
        predict_x0: bool = True,
        steps: int = 40,
        scheduler_cls: type = FlowUniPCMultistepScheduler,
        transformer_cls: type = _ToyTransformer,
    ) -> None:
        self.transformer = transformer_cls("high", 0.5)
        self.transformer_2 = transformer_cls("low", -0.25)
        self.transformer_config = SimpleNamespace(patch_size=(1, 2, 2))
        self.is_dmd = is_dmd
        self.expand_timesteps = expand_timesteps
        self._current_timestep = None
        if is_dmd:
            self.scheduler = WanEulerScheduler(num_train_timesteps=1000, shift=8.0)
            self.scheduler.set_timesteps(3, device="cpu")
        else:
            self.scheduler = scheduler_cls(
                num_train_timesteps=1000,
                solver_order=solver_order,
                solver_type=solver_type,
                predict_x0=predict_x0,
                shift=1.0,
                prediction_type="flow_prediction",
            )
            self.scheduler.set_timesteps(steps, device="cpu", shift=5.0)
        self.trace: list[tuple[int, str, float | None, bool, bool, int]] = []

    def progress_bar(self, total: int) -> Any:
        del total
        return nullcontext(SimpleNamespace(update=lambda: None))

    def predict_noise(self, current_model: Any = None, **kwargs: Any) -> torch.Tensor:
        model = self.transformer if current_model is None else current_model
        ctx = get_forward_context()
        ts = kwargs["timestep"]
        self.trace.append(
            (
                len(self.trace),
                model.name,
                ctx.denoise_timestep if ctx is not None else None,
                isinstance(ts, torch.Tensor),
                ts._base is None,
                ts.storage_offset(),
            )
        )
        return model(**kwargs)[0]


def test_apply_gated_and_idempotent(
    clean_host_schedule: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_host_schedule
    monkeypatch.delenv(wan_host_schedule.ENV, raising=False)
    assert wan_host_schedule.apply_wan_host_schedule_patch() is False
    assert pipeline_wan2_2.FlowUniPCMultistepScheduler is _UPSTREAM_FLOW_UNIPC

    monkeypatch.setenv(wan_host_schedule.ENV, "0")
    assert wan_host_schedule.apply_wan_host_schedule_patch() is False
    assert pipeline_wan2_2.FlowUniPCMultistepScheduler is _UPSTREAM_FLOW_UNIPC

    monkeypatch.setenv(wan_host_schedule.ENV, "1")
    assert wan_host_schedule.apply_wan_host_schedule_patch() is True
    patched_sched = pipeline_wan2_2.FlowUniPCMultistepScheduler
    assert patched_sched is not _UPSTREAM_FLOW_UNIPC
    assert (
        getattr(patched_sched, wan_host_schedule._HOST_SCHEDULE_PATCHED, False) is True
    )

    # Idempotent: second call does not re-wrap.
    assert wan_host_schedule.apply_wan_host_schedule_patch() is False
    assert pipeline_wan2_2.FlowUniPCMultistepScheduler is patched_sched


@pytest.mark.parametrize(
    "drift_kind", ["set_timesteps_sig", "step_sig", "missing_attr"]
)
def test_drift_guard_skips_cleanly(
    clean_host_schedule: None,
    monkeypatch: pytest.MonkeyPatch,
    drift_kind: str,
) -> None:
    del clean_host_schedule
    mock_warn = MagicMock()
    monkeypatch.setattr(wan_host_schedule.logger, "warning", mock_warn)
    monkeypatch.setenv(wan_host_schedule.ENV, "1")

    if drift_kind == "set_timesteps_sig":
        monkeypatch.setattr(
            _UPSTREAM_FLOW_UNIPC,
            "set_timesteps",
            lambda self, num_inference_steps: None,
        )
    elif drift_kind == "step_sig":
        monkeypatch.setattr(
            _UPSTREAM_FLOW_UNIPC,
            "step",
            lambda self, model_output, timestep, sample: None,
        )
    else:
        monkeypatch.delattr(_UPSTREAM_FLOW_UNIPC, "_init_step_index")

    assert wan_host_schedule.apply_wan_host_schedule_patch() is False
    assert mock_warn.call_count == 1
    assert pipeline_wan2_2.FlowUniPCMultistepScheduler is _UPSTREAM_FLOW_UNIPC


def _pipeline_mro_model_modules(pipeline_cls: type) -> list[Any]:
    return [
        sys.modules[base.__module__]
        for base in pipeline_cls.__mro__
        if base.__module__.startswith("vllm_omni.diffusion.models.")
    ]


def _build_pipeline_unipc_schedulers(pipeline_cls: type) -> list[Any]:
    schedulers = []
    for mod in _pipeline_mro_model_modules(pipeline_cls):
        if hasattr(mod, "build_wan_scheduler"):
            schedulers.append(mod.build_wan_scheduler("unipc", 5.0))
        if hasattr(mod, "FlowUniPCMultistepScheduler"):
            schedulers.append(
                mod.FlowUniPCMultistepScheduler(
                    num_train_timesteps=1000,
                    shift=1.0,
                    prediction_type="flow_prediction",
                )
            )
    return schedulers


def test_host_unipc_registry_scope_and_cpu_schedule(
    clean_host_schedule: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_host_schedule
    wan_folders = set()
    importable = {}
    for model_arch, (mod_folder, mod_relname, _) in _DIFFUSION_MODELS.items():
        is_wan = "wan" in model_arch.lower() or "wan" in mod_folder.lower()
        if is_wan:
            wan_folders.add(mod_folder)
        try:
            importable[model_arch] = importlib.import_module(
                f"vllm_omni.diffusion.models.{mod_folder}.{mod_relname}"
            )
        except ImportError:
            if is_wan:
                raise
    for _, submod_name, _ in pkgutil.walk_packages(
        wan2_2.__path__, f"{wan2_2.__name__}."
    ):
        importlib.import_module(submod_name)

    wan_unipc_modules = set()
    non_wan_unipc_modules = set()
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not mod_name.startswith("vllm_omni.diffusion.models."):
            continue
        if mod_name.startswith("vllm_omni.diffusion.models.schedulers"):
            continue
        sched_cls = getattr(mod, "FlowUniPCMultistepScheduler", None)
        if not (
            isinstance(sched_cls, type) and issubclass(sched_cls, _UPSTREAM_FLOW_UNIPC)
        ):
            continue
        if mod_name.split(".")[3] in wan_folders:
            wan_unipc_modules.add(mod_name)
        else:
            non_wan_unipc_modules.add(mod_name)

    assert wan_unipc_modules == set(
        wan_host_schedule._WAN_HOST_SCHEDULE_PIPELINE_MODULES
    )
    assert non_wan_unipc_modules

    monkeypatch.setenv(wan_host_schedule.ENV, "1")
    assert wan_host_schedule.apply_wan_host_schedule_patch() is True
    patched_cls = pipeline_wan2_2.FlowUniPCMultistepScheduler
    assert issubclass(patched_cls, _UPSTREAM_FLOW_UNIPC)
    assert patched_cls is not _UPSTREAM_FLOW_UNIPC

    for mod_name in wan_unipc_modules:
        assert sys.modules[mod_name].FlowUniPCMultistepScheduler is patched_cls
    for mod_name in non_wan_unipc_modules:
        assert sys.modules[mod_name].FlowUniPCMultistepScheduler is _UPSTREAM_FLOW_UNIPC

    schedulers = []
    for model_arch, (mod_folder, _, cls_name) in _DIFFUSION_MODELS.items():
        mod = importable.get(model_arch)
        if mod is None:
            continue
        pipeline_cls = getattr(mod, cls_name)
        mro_mods = _pipeline_mro_model_modules(pipeline_cls)
        if mod_folder in wan_folders:
            for mro_mod in mro_mods:
                if "FlowUniPCMultistepScheduler" in inspect.getsource(mro_mod):
                    assert (
                        getattr(mro_mod, "FlowUniPCMultistepScheduler", None)
                        is patched_cls
                    ), (model_arch, mro_mod.__name__)
            built = _build_pipeline_unipc_schedulers(pipeline_cls)
            if built:
                schedulers.extend(built)
        else:
            for mro_mod in mro_mods:
                assert (
                    getattr(mro_mod, "FlowUniPCMultistepScheduler", None)
                    is not patched_cls
                ), model_arch

    assert schedulers
    want = _UPSTREAM_FLOW_UNIPC(
        num_train_timesteps=1000, shift=1.0, prediction_type="flow_prediction"
    )
    want.set_timesteps(4, device="cpu", shift=5.0)
    for sched in schedulers:
        assert type(sched) is patched_cls
        sched.set_timesteps(4, device="meta", shift=5.0)
        assert sched.timesteps.device.type == "cpu"
        assert torch.equal(sched.timesteps, want.timesteps)
        assert torch.equal(sched.sigmas, want.sigmas)

    outside = _UPSTREAM_FLOW_UNIPC(num_train_timesteps=1000, shift=3.0)
    outside.set_timesteps(4, device="meta", shift=5.0)
    assert outside.timesteps.device.type == "meta"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("solver_order", [2, 3])
@pytest.mark.parametrize(
    "solver_type,predict_x0",
    [
        ("bh2", True),
        ("bh1", True),
        ("bh2", False),
    ],
)
def test_40_step_unipc_parity_and_zero_loop_syncs(
    clean_host_schedule: None,
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    solver_order: int,
    solver_type: str,
    predict_x0: bool,
) -> None:
    del clean_host_schedule
    monkeypatch.setenv(wan_host_schedule.ENV, "1")
    assert wan_host_schedule.apply_wan_host_schedule_patch() is True

    build_calls = 0
    orig_build = wan_host_schedule._build_precomputed_unipc_schedule

    def _spy_build(*args: Any, **kwargs: Any) -> Any:
        nonlocal build_calls
        build_calls += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(
        wan_host_schedule, "_build_precomputed_unipc_schedule", _spy_build
    )

    torch.manual_seed(42)
    latents_init = torch.randn(1, 4, 2, 4, 4, dtype=dtype)
    eps_steps = [torch.randn_like(latents_init) for _ in range(40)]

    sched_ref = _UPSTREAM_FLOW_UNIPC(
        num_train_timesteps=1000,
        solver_order=solver_order,
        solver_type=solver_type,
        predict_x0=predict_x0,
        shift=1.0,
        prediction_type="flow_prediction",
    )
    sched_ref.set_timesteps(40, device="cpu", shift=5.0)
    sched_new = pipeline_wan2_2.FlowUniPCMultistepScheduler(
        num_train_timesteps=1000,
        solver_order=solver_order,
        solver_type=solver_type,
        predict_x0=predict_x0,
        shift=1.0,
        prediction_type="flow_prediction",
    )
    sched_new.set_timesteps(40, device="cpu", shift=5.0)
    if not predict_x0 or solver_type == "bh1":
        sched_ref.sigmas[-1] = 1e-4
        sched_new.sigmas[-1] = 1e-4

    sample_ref = latents_init.clone()
    for eps, t in zip(eps_steps, sched_ref.timesteps):
        sample_ref = sched_ref.step(eps, t, sample_ref, return_dict=False)[0]

    # Run 1 populates the precomputed schedule cache.
    sample_new = latents_init.clone()
    for eps, t in zip(eps_steps, sched_new.timesteps):
        sample_new = sched_new.step(eps, t, sample_new, return_dict=False)[0]

    assert build_calls == 1
    assert torch.isfinite(sample_new).all()
    assert torch.equal(sample_new, sample_ref)

    def _forbid_upstream_step(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("unexpected fallback to upstream step()")

    # Run 2 hits cache with no fallback to upstream step() and zero scalar syncs.
    sched_new.set_timesteps(40, device="cpu", shift=5.0)
    if not predict_x0 or solver_type == "bh1":
        sched_new.sigmas[-1] = 1e-4
    sched_new.set_begin_index(0)
    sample_warm = latents_init.clone()
    with monkeypatch.context() as mp:
        mp.setattr(_UPSTREAM_FLOW_UNIPC, "step", _forbid_upstream_step)
        with _LoopSyncAndH2DCounter() as counter:
            for eps, t in zip(eps_steps, sched_new.timesteps):
                sample_warm = sched_new.step(eps, t, sample_warm, return_dict=False)[0]
    assert build_calls == 1
    assert torch.equal(sample_warm, sample_ref)
    assert counter.scalar_syncs == 0
    assert counter.h2d_copies == 0

    # Repeat warm loop with sample/model_output on ``meta`` (off-host) so any
    # CPU->device copy during cached step() increments ``h2d_copies``.
    meta = torch.device("meta")
    meta_init = torch.empty_like(latents_init, device=meta)
    meta_eps = [torch.empty_like(meta_init) for _ in range(40)]

    sched_new.set_timesteps(40, device="meta", shift=5.0)
    if not predict_x0 or solver_type == "bh1":
        sched_new.sigmas[-1] = 1e-4
    sched_new.set_begin_index(0)
    sample_meta_cold = meta_init
    for eps, t in zip(meta_eps, sched_new.timesteps):
        sample_meta_cold = sched_new.step(eps, t, sample_meta_cold, return_dict=False)[
            0
        ]
    assert build_calls == 2

    sched_new.set_timesteps(40, device="meta", shift=5.0)
    if not predict_x0 or solver_type == "bh1":
        sched_new.sigmas[-1] = 1e-4
    sched_new.set_begin_index(0)
    sample_meta_warm = meta_init
    with monkeypatch.context() as mp:
        mp.setattr(_UPSTREAM_FLOW_UNIPC, "step", _forbid_upstream_step)
        with _LoopSyncAndH2DCounter() as meta_counter:
            for eps, t in zip(meta_eps, sched_new.timesteps):
                sample_meta_warm = sched_new.step(
                    eps, t, sample_meta_warm, return_dict=False
                )[0]
    assert build_calls == 2
    assert sample_meta_warm.device == meta
    assert meta_counter.scalar_syncs == 0
    assert meta_counter.h2d_copies == 0


def test_direct_unipc_update_methods_zero_scalar_syncs(
    clean_host_schedule: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_host_schedule
    monkeypatch.setenv(wan_host_schedule.ENV, "1")
    assert wan_host_schedule.apply_wan_host_schedule_patch() is True

    sched_ref = _UPSTREAM_FLOW_UNIPC(
        num_train_timesteps=1000, shift=1.0, prediction_type="flow_prediction"
    )
    sched_ref.set_timesteps(10, device="cpu", shift=5.0)
    sched_new = pipeline_wan2_2.FlowUniPCMultistepScheduler(
        num_train_timesteps=1000, shift=1.0, prediction_type="flow_prediction"
    )
    sched_new.set_timesteps(10, device="cpu", shift=5.0)

    torch.manual_seed(0)
    x = torch.randn(1, 4, 2, 2, 2, dtype=torch.float32)
    m0 = torch.randn_like(x)
    m1 = torch.randn_like(x)
    mt = torch.randn_like(x)

    for s in (sched_ref, sched_new):
        s._step_index = 2
        s.model_outputs = [m1, m0]
        s.timestep_list = [s.timesteps[1], s.timesteps[2]]
        s.last_sample = x

    ref_p = sched_ref.multistep_uni_p_bh_update(mt, sample=x, order=2)
    ref_c = sched_ref.multistep_uni_c_bh_update(
        mt, last_sample=x, this_sample=ref_p, order=2
    )
    with _LoopSyncAndH2DCounter() as counter:
        new_p = sched_new.multistep_uni_p_bh_update(mt, sample=x, order=2)
        new_c = sched_new.multistep_uni_c_bh_update(
            mt, last_sample=x, this_sample=new_p, order=2
        )
    assert counter.scalar_syncs == 0
    assert torch.equal(new_p, ref_p)
    assert torch.equal(new_c, ref_c)


def test_begin_index_and_mid_schedule_fallback(
    clean_host_schedule: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_host_schedule
    monkeypatch.setenv(wan_host_schedule.ENV, "1")
    assert wan_host_schedule.apply_wan_host_schedule_patch() is True

    # 1) set_begin_index(k > 0) disables precomputed order-0 schedule and falls back.
    sched_ref = _UPSTREAM_FLOW_UNIPC(
        num_train_timesteps=1000,
        shift=1.0,
        prediction_type="flow_prediction",
        solver_order=2,
        predict_x0=True,
    )
    sched_new = pipeline_wan2_2.FlowUniPCMultistepScheduler(
        num_train_timesteps=1000,
        shift=1.0,
        prediction_type="flow_prediction",
        solver_order=2,
        predict_x0=True,
    )
    sched_ref.set_timesteps(10, device="cpu", shift=5.0)
    sched_new.set_timesteps(10, device="cpu", shift=5.0)
    sched_ref.set_begin_index(3)
    sched_new.set_begin_index(3)
    assert (
        sched_new._ensure_device_schedule(torch.device("cpu"), torch.bfloat16) is None
    )

    torch.manual_seed(31)
    sample_ref = torch.randn(1, 16, 2, 4, 4, dtype=torch.bfloat16)
    sample_new = sample_ref.clone()
    for t_ref, t_new in zip(sched_ref.timesteps[3:], sched_new.timesteps[3:]):
        eps = torch.randn_like(sample_ref)
        sample_ref = sched_ref.step(eps, t_ref, sample_ref, return_dict=False)[0]
        sample_new = sched_new.step(eps, t_new, sample_new, return_dict=False)[0]
    assert torch.equal(sample_new, sample_ref)

    # 2) Jumping step_index > 0 with lower_order_nums==0 & last_sample=None falls back.
    jump_ref = _UPSTREAM_FLOW_UNIPC(
        num_train_timesteps=1000,
        shift=1.0,
        prediction_type="flow_prediction",
        solver_order=2,
        predict_x0=True,
    )
    jump_new = pipeline_wan2_2.FlowUniPCMultistepScheduler(
        num_train_timesteps=1000,
        shift=1.0,
        prediction_type="flow_prediction",
        solver_order=2,
        predict_x0=True,
    )
    jump_ref.set_timesteps(10, device="cpu", shift=5.0)
    jump_new.set_timesteps(10, device="cpu", shift=5.0)
    x0 = torch.randn(1, 16, 2, 4, 4, dtype=torch.bfloat16)
    eps0 = torch.randn_like(x0)
    out_jump_ref = jump_ref.step(
        eps0, jump_ref.timesteps[4], x0.clone(), return_dict=False
    )[0]
    out_jump_new = jump_new.step(
        eps0, jump_new.timesteps[4], x0.clone(), return_dict=False
    )[0]
    assert torch.equal(out_jump_new, out_jump_ref)
    eps1 = torch.randn_like(x0)
    out_jump2_ref = jump_ref.step(
        eps1, jump_ref.timesteps[5], out_jump_ref.clone(), return_dict=False
    )[0]
    out_jump2_new = jump_new.step(
        eps1, jump_new.timesteps[5], out_jump_new.clone(), return_dict=False
    )[0]
    assert torch.equal(out_jump2_new, out_jump2_ref)


def test_fresh_timestep_moves_cpu_timestep_to_hidden_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni_torchtpu import patches

    seen: list[torch.Tensor] = []

    class _DummyTransformer:
        def forward(
            self, hidden_states: torch.Tensor, timestep: torch.Tensor
        ) -> torch.Tensor:
            del hidden_states
            seen.append(timestep)
            return timestep

    patches._wrap_fresh_timestep(_DummyTransformer)
    model = _DummyTransformer()
    hs_meta = torch.empty((1, 4, 8), dtype=torch.bfloat16, device="meta")
    ts_cpu = torch.tensor([900.0], dtype=torch.float32, device="cpu")

    # With HOST_SCHEDULE enabled, CPU timestep is moved onto hidden_states' device.
    monkeypatch.setenv(wan_host_schedule.ENV, "1")
    out_on = model.forward(hs_meta, ts_cpu)
    assert out_on.device == torch.device("meta")
    assert out_on.shape == ts_cpu.shape
    assert len(seen) == 1 and seen[-1].device == torch.device("meta")

    # With HOST_SCHEDULE disabled, original clone + synchronize path runs unchanged.
    monkeypatch.setenv(wan_host_schedule.ENV, "0")
    synced: list[object] = []
    monkeypatch.setattr(
        "vllm_torchtpu.utils.synchronize_tensors",
        lambda tensors, wait=False: synced.append((tensors, wait)),
    )
    out_off = model.forward(hs_meta, ts_cpu)
    assert out_off.device == torch.device("cpu")
    assert len(synced) == 1


@pytest.mark.parametrize("expand_timesteps", [False, True])
def test_upstream_diffuse_loop_with_host_schedule_on_other_device(
    clean_host_schedule: None,
    monkeypatch: pytest.MonkeyPatch,
    expand_timesteps: bool,
) -> None:
    """Unmodified upstream ``Wan22Pipeline.diffuse`` with latents off-host.

    The host scheduler leaves ``timesteps`` on CPU while latents live on the
    device (``meta`` here). Every transformer forward must still receive a
    timestep on the hidden-state device, which is what the
    ``_wrap_fresh_timestep`` move provides.
    """
    del clean_host_schedule
    monkeypatch.setenv(wan_host_schedule.ENV, "1")
    assert wan_host_schedule.apply_wan_host_schedule_patch() is True
    monkeypatch.setattr(
        "vllm_torchtpu.utils.synchronize_tensors", lambda tensors, wait=False: None
    )

    seen: list[tuple[str, torch.device, torch.device]] = []

    class _SameDeviceTransformer(_ToyTransformer):
        def forward(
            self,
            hidden_states: torch.Tensor,
            timestep: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            **kwargs: Any,
        ) -> tuple[torch.Tensor]:
            seen.append((self.name, timestep.device, hidden_states.device))
            assert timestep.device == hidden_states.device
            return super().forward(
                hidden_states, timestep, encoder_hidden_states, **kwargs
            )

    patches._wrap_fresh_timestep(_SameDeviceTransformer)

    steps = 6
    pipe = _ToyWanPipeline(
        steps=steps,
        expand_timesteps=expand_timesteps,
        scheduler_cls=pipeline_wan2_2.FlowUniPCMultistepScheduler,
        transformer_cls=_SameDeviceTransformer,
    )
    assert type(pipe.scheduler) is pipeline_wan2_2.FlowUniPCMultistepScheduler
    pipe.scheduler.set_timesteps(steps, device="meta", shift=5.0)
    timesteps = pipe.scheduler.timesteps
    assert timesteps.device.type == "cpu"

    meta = torch.device("meta")
    latents = torch.empty(1, 4, 2, 4, 4, dtype=torch.float32, device=meta)
    prompt = torch.empty(1, 8, 16, dtype=torch.bfloat16, device=meta)
    neg = torch.empty(1, 8, 16, dtype=torch.bfloat16, device=meta)
    extra: dict[str, Any] = {}
    if expand_timesteps:
        extra["latent_condition"] = torch.empty_like(latents)
        extra["first_frame_mask"] = torch.empty(1, 1, 2, 4, 4, device=meta)

    with set_forward_context():
        out = _UPSTREAM_DIFFUSE(
            pipe,
            latents=latents,
            timesteps=timesteps,
            prompt_embeds=prompt,
            negative_prompt_embeds=neg,
            guidance_low=4.0,
            guidance_high=3.0,
            boundary_timestep=875.0,
            dtype=torch.bfloat16,
            attention_kwargs={},
            **extra,
        )

    assert out.device == meta
    assert out.shape == latents.shape
    # Two forwards (cond + uncond) per step, on both experts, all on-device.
    assert len(seen) == 2 * steps
    assert {name for name, _, _ in seen} == {"high", "low"}
    assert all(ts_dev == meta and hs_dev == meta for _, ts_dev, hs_dev in seen)


def test_diffuse_signature_drift_guard_skips_cleanly(
    clean_host_schedule: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_host_schedule

    def _drifted_diffuse(self, latents):
        return latents

    monkeypatch.setattr(pipeline_wan2_2.Wan22Pipeline, "diffuse", _drifted_diffuse)
    monkeypatch.setenv(wan_host_schedule.ENV, "1")
    assert wan_host_schedule.apply_wan_host_schedule_patch() is True
    assert pipeline_wan2_2.Wan22Pipeline.diffuse is _drifted_diffuse


@pytest.mark.parametrize(
    "cls",
    [WanTransformer3DModel, WanVACETransformer3DModel, WanS2VTransformer3DModel],
    ids=["wan", "vace", "s2v"],
)
def test_fresh_timestep_host_schedule_paths(
    monkeypatch: pytest.MonkeyPatch, cls: type
) -> None:
    calls: list[tuple[Any, Any, tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(
        cls,
        "forward",
        lambda self, hidden_states, timestep, *args, **kwargs: calls.append(
            (hidden_states, timestep, args, kwargs)
        ),
    )
    synced: list[tuple[Any, bool]] = []
    monkeypatch.setattr(
        "vllm_torchtpu.utils.synchronize_tensors",
        lambda t, wait=True: synced.append((t, wait)),
    )
    patches._wrap_fresh_timestep(cls)

    x_meta = torch.zeros(2, 4, device="meta")
    host_t = torch.arange(6)[3].expand(2)
    fresh_meta = torch.tensor([3, 3], device="meta")
    view_meta = torch.arange(6, device="meta")[2:4]

    # Env OFF: preserves stock clone + synchronize_tensors on every call.
    monkeypatch.delenv(wan_host_schedule.ENV, raising=False)
    cls.forward(object(), x_meta, fresh_meta)
    assert len(synced) == 1
    assert calls[-1][1] is not fresh_meta

    # Env ON: CPU timestep transfers without sync; fresh buffer passes directly;
    # non-fresh device view still clones + syncs.
    monkeypatch.setenv(wan_host_schedule.ENV, "1")
    synced.clear()
    cls.forward(object(), x_meta, host_t, return_dict=False)
    assert len(synced) == 0
    assert calls[-1][1].device.type == "meta"
    assert calls[-1][1]._base is None
    assert calls[-1][1].storage_offset() == 0

    cls.forward(object(), x_meta, fresh_meta)
    assert len(synced) == 0
    assert calls[-1][1] is fresh_meta

    cls.forward(object(), x_meta, view_meta)
    assert len(synced) == 1
    assert calls[-1][1] is not view_meta


@pytest.mark.parametrize("do_cfg", [True, False])
@pytest.mark.parametrize("solver_order", [2, 3])
@pytest.mark.parametrize(
    "solver_type,predict_x0",
    [
        ("bh2", True),
        ("bh1", True),
        ("bh2", False),
    ],
)
def test_40_step_diffuse_parity_and_zero_loop_syncs(
    clean_host_schedule: None,
    monkeypatch: pytest.MonkeyPatch,
    do_cfg: bool,
    solver_order: int,
    solver_type: str,
    predict_x0: bool,
) -> None:
    del clean_host_schedule
    torch.manual_seed(42)
    latents_init = torch.randn(1, 4, 2, 4, 4, dtype=torch.float32)
    prompt = torch.randn(1, 8, 16, dtype=torch.bfloat16)
    neg = torch.randn(1, 8, 16, dtype=torch.bfloat16) if do_cfg else None

    pipe_ref = _ToyWanPipeline(
        solver_order=solver_order,
        solver_type=solver_type,
        predict_x0=predict_x0,
        steps=40,
        scheduler_cls=_UPSTREAM_FLOW_UNIPC,
    )
    if not predict_x0 or solver_type == "bh1":
        pipe_ref.scheduler.sigmas[-1] = 1e-4
    with set_forward_context():
        out_ref = _UPSTREAM_DIFFUSE(
            pipe_ref,
            latents=latents_init.clone(),
            timesteps=pipe_ref.scheduler.timesteps.clone(),
            prompt_embeds=prompt,
            negative_prompt_embeds=neg,
            guidance_low=4.0,
            guidance_high=3.0,
            boundary_timestep=875.0,
            dtype=torch.bfloat16,
            attention_kwargs={},
        )

    monkeypatch.setenv(wan_host_schedule.ENV, "1")
    assert wan_host_schedule.apply_wan_host_schedule_patch() is True

    pipe_new = _ToyWanPipeline(
        solver_order=solver_order,
        solver_type=solver_type,
        predict_x0=predict_x0,
        steps=40,
        scheduler_cls=pipeline_wan2_2.FlowUniPCMultistepScheduler,
    )
    if not predict_x0 or solver_type == "bh1":
        pipe_new.scheduler.sigmas[-1] = 1e-4
    with set_forward_context():
        out_new = pipeline_wan2_2.Wan22Pipeline.diffuse(
            pipe_new,
            latents=latents_init.clone(),
            timesteps=pipe_new.scheduler.timesteps,
            prompt_embeds=prompt,
            negative_prompt_embeds=neg,
            guidance_low=4.0,
            guidance_high=3.0,
            boundary_timestep=875.0,
            dtype=torch.bfloat16,
            attention_kwargs={},
        )

    assert torch.isfinite(out_new).all()
    assert torch.equal(out_new, out_ref)
    assert [e[:4] for e in pipe_new.trace] == [e[:4] for e in pipe_ref.trace]
    assert all(e[4] and e[5] == 0 for e in pipe_new.trace)

    # Second run with same schedule: zero scalar syncs and zero H2D copies.
    pipe_new.scheduler.set_timesteps(40, device="cpu", shift=5.0)
    if not predict_x0 or solver_type == "bh1":
        pipe_new.scheduler.sigmas[-1] = 1e-4
    with set_forward_context(), _LoopSyncAndH2DCounter() as counter:
        out_warm = pipeline_wan2_2.Wan22Pipeline.diffuse(
            pipe_new,
            latents=latents_init.clone(),
            timesteps=pipe_new.scheduler.timesteps,
            prompt_embeds=prompt,
            negative_prompt_embeds=neg,
            guidance_low=4.0,
            guidance_high=3.0,
            boundary_timestep=875.0,
            dtype=torch.bfloat16,
            attention_kwargs={},
        )
    assert torch.equal(out_warm, out_ref)
    assert counter.scalar_syncs == 0
    assert counter.h2d_copies == 0


def test_i2v_and_dmd_branches_parity(
    clean_host_schedule: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_host_schedule
    torch.manual_seed(7)
    latents_init = torch.randn(1, 4, 2, 4, 4, dtype=torch.float32)
    latent_cond = torch.randn(1, 4, 2, 4, 4, dtype=torch.float32)
    mask = torch.ones(1, 1, 2, 4, 4, dtype=torch.float32)
    mask[:, :, 0] = 0.0
    prompt = torch.randn(1, 8, 16, dtype=torch.bfloat16)
    neg = torch.randn(1, 8, 16, dtype=torch.bfloat16)

    pipe_ref = _ToyWanPipeline(
        expand_timesteps=True, steps=4, scheduler_cls=_UPSTREAM_FLOW_UNIPC
    )
    with set_forward_context():
        out_ref = _UPSTREAM_DIFFUSE(
            pipe_ref,
            latents=latents_init.clone(),
            timesteps=pipe_ref.scheduler.timesteps,
            prompt_embeds=prompt,
            negative_prompt_embeds=neg,
            guidance_low=4.0,
            guidance_high=3.0,
            boundary_timestep=875.0,
            dtype=torch.bfloat16,
            attention_kwargs={},
            latent_condition=latent_cond,
            first_frame_mask=mask,
        )

    monkeypatch.setenv(wan_host_schedule.ENV, "1")
    assert wan_host_schedule.apply_wan_host_schedule_patch() is True

    pipe_new = _ToyWanPipeline(
        expand_timesteps=True,
        steps=4,
        scheduler_cls=pipeline_wan2_2.FlowUniPCMultistepScheduler,
    )
    with set_forward_context():
        out_new = pipeline_wan2_2.Wan22Pipeline.diffuse(
            pipe_new,
            latents=latents_init.clone(),
            timesteps=pipe_new.scheduler.timesteps,
            prompt_embeds=prompt,
            negative_prompt_embeds=neg,
            guidance_low=4.0,
            guidance_high=3.0,
            boundary_timestep=875.0,
            dtype=torch.bfloat16,
            attention_kwargs={},
            latent_condition=latent_cond,
            first_frame_mask=mask,
        )
    assert torch.equal(out_new, out_ref)

    dmd_ts = torch.tensor([1000.0, 757.0, 522.0], dtype=torch.float32)
    pipe_dmd_ref = _ToyWanPipeline(is_dmd=True)
    gen_ref = torch.Generator(device="cpu").manual_seed(123)
    with set_forward_context():
        dmd_ref = _UPSTREAM_DIFFUSE(
            pipe_dmd_ref,
            latents=latents_init.clone(),
            timesteps=dmd_ts.clone(),
            prompt_embeds=prompt,
            negative_prompt_embeds=None,
            guidance_low=1.0,
            guidance_high=1.0,
            boundary_timestep=875.0,
            dtype=torch.bfloat16,
            attention_kwargs={},
            generator=gen_ref,
        )

    pipe_dmd_new = _ToyWanPipeline(is_dmd=True)
    gen_new = torch.Generator(device="cpu").manual_seed(123)
    with set_forward_context():
        dmd_new = pipeline_wan2_2.Wan22Pipeline.diffuse(
            pipe_dmd_new,
            latents=latents_init.clone(),
            timesteps=dmd_ts.clone(),
            prompt_embeds=prompt,
            negative_prompt_embeds=None,
            guidance_low=1.0,
            guidance_high=1.0,
            boundary_timestep=875.0,
            dtype=torch.bfloat16,
            attention_kwargs={},
            generator=gen_new,
        )
    assert torch.equal(dmd_new, dmd_ref)
