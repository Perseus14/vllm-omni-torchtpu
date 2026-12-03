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
from typing import Any

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from vllm_omni.diffusion.models import wan2_2
from vllm_omni.diffusion.models.schedulers import FlowUniPCMultistepScheduler
from vllm_omni.diffusion.models.wan2_2 import pipeline_wan2_2
from vllm_omni.diffusion.registry import _DIFFUSION_MODELS

from vllm_omni_torchtpu.patches import wan_host_schedule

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
    for module_name in wan_host_schedule._WAN_HOST_SCHEDULE_PIPELINE_MODULES:
        mod = importlib.import_module(module_name)
        monkeypatch.setattr(mod, "FlowUniPCMultistepScheduler", _UPSTREAM_FLOW_UNIPC)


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
    solver_order: int,
    solver_type: str,
    predict_x0: bool,
) -> None:
    del clean_host_schedule
    monkeypatch.setenv(wan_host_schedule.ENV, "1")
    assert wan_host_schedule.apply_wan_host_schedule_patch() is True

    torch.manual_seed(42)
    latents_init = torch.randn(1, 4, 2, 4, 4, dtype=torch.float32)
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

    assert torch.isfinite(sample_new).all()
    assert torch.equal(sample_new, sample_ref)

    # Run 2 hits cache with zero scalar syncs and zero H2D copies.
    sched_new.set_timesteps(40, device="cpu", shift=5.0)
    if not predict_x0 or solver_type == "bh1":
        sched_new.sigmas[-1] = 1e-4
    sched_new.set_begin_index(0)
    sample_warm = latents_init.clone()
    with _LoopSyncAndH2DCounter() as counter:
        for eps, t in zip(eps_steps, sched_new.timesteps):
            sample_warm = sched_new.step(eps, t, sample_warm, return_dict=False)[0]
    assert torch.equal(sample_warm, sample_ref)
    assert counter.scalar_syncs == 0
    assert counter.h2d_copies == 0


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
    assert torch.allclose(new_p, ref_p, atol=1e-6, rtol=1e-6)
    assert torch.allclose(new_c, ref_c, atol=1e-6, rtol=1e-6)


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
