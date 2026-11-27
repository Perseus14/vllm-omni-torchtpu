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
"""Unit tests for src/vllm_omni_torchtpu/patches/wan_unipc.py."""

from __future__ import annotations

import importlib

import pytest
import torch
from vllm_omni.diffusion.models.schedulers.scheduling_flow_unipc_multistep import (
    FlowUniPCMultistepScheduler,
)

from vllm_omni_torchtpu.patches import (
    _WAN_HOST_SCHEDULE_PIPELINE_MODULES,
    _patch_wan_host_resident_schedule,
)
from vllm_omni_torchtpu.patches import wan_unipc as wan_unipc_patches

_UPSTREAM_SET_TIMESTEPS = FlowUniPCMultistepScheduler.set_timesteps


def _reset_wan_unipc_patches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        FlowUniPCMultistepScheduler,
        "set_timesteps",
        _UPSTREAM_SET_TIMESTEPS,
    )
    for mod_name in _WAN_HOST_SCHEDULE_PIPELINE_MODULES:
        monkeypatch.setattr(
            importlib.import_module(mod_name),
            "FlowUniPCMultistepScheduler",
            FlowUniPCMultistepScheduler,
        )


def _run_unipc_rollout(
    scheduler: FlowUniPCMultistepScheduler,
    *,
    num_steps: int,
    steps_to_run: int,
    shift: float,
    latents: torch.Tensor,
    model_outputs: list[torch.Tensor],
) -> torch.Tensor:
    scheduler.set_timesteps(num_steps, device="cpu", shift=shift)
    sample = latents.clone()
    for step_idx in range(steps_to_run):
        t = scheduler.timesteps[step_idx]
        sample = scheduler.step(model_outputs[step_idx], t, sample, return_dict=False)[
            0
        ]
    return sample


@pytest.mark.parametrize("solver_order", [1, 2, 3])
@pytest.mark.parametrize("predict_x0", [True, False])
@pytest.mark.parametrize("solver_type", ["bh1", "bh2"])
def test_wan_unipc_host_scalar_math_matches_upstream_40_steps(
    monkeypatch: pytest.MonkeyPatch,
    solver_order: int,
    predict_x0: bool,
    solver_type: str,
) -> None:
    """Host-side UniPC scalar math matches upstream over a 40-step solve."""
    _reset_wan_unipc_patches(monkeypatch)
    monkeypatch.setenv("VLLM_OMNI_WAN_UNIPC_HOST_MATH", "1")
    _patch_wan_host_resident_schedule()
    wan_unipc_patches._patch_wan_unipc_host_scalar_math()
    wan_unipc_patches._patch_wan_unipc_host_scalar_math()  # idempotent

    wan_mod = importlib.import_module(wan_unipc_patches._WAN_UNIPC_PIPELINE_MODULES[0])
    patched_cls = wan_mod.FlowUniPCMultistepScheduler
    assert getattr(patched_cls, wan_unipc_patches._UNIPC_HOST_MATH_PATCHED, False)
    assert patched_cls is not FlowUniPCMultistepScheduler

    gen = torch.Generator().manual_seed(42)
    num_steps = 40
    # Upstream FlowUniPCMultistepScheduler always appends sigma=0.0 at step 39,
    # where upstream itself yields NaN for solver_type="bh1" or predict_x0=False.
    steps_to_run = num_steps if (solver_type == "bh2" and predict_x0) else num_steps - 1
    latents = torch.randn((1, 4, 3, 8, 8), generator=gen, dtype=torch.float32)
    # Match Wan2.2 T2V: bf16 transformer noise prediction, fp32 latents.
    model_outputs = [
        torch.randn((1, 4, 3, 8, 8), generator=gen, dtype=torch.bfloat16)
        for _ in range(num_steps)
    ]

    kwargs = dict(
        num_train_timesteps=1000,
        solver_order=solver_order,
        prediction_type="flow_prediction",
        shift=1.0,
        predict_x0=predict_x0,
        solver_type=solver_type,
    )
    ref_sched = FlowUniPCMultistepScheduler(**kwargs)
    cand_sched = patched_cls(**kwargs)

    ref_out = _run_unipc_rollout(
        ref_sched,
        num_steps=num_steps,
        steps_to_run=steps_to_run,
        shift=5.0,
        latents=latents,
        model_outputs=model_outputs,
    )
    cand_out = _run_unipc_rollout(
        cand_sched,
        num_steps=num_steps,
        steps_to_run=steps_to_run,
        shift=5.0,
        latents=latents,
        model_outputs=model_outputs,
    )

    assert cand_out.dtype == ref_out.dtype == torch.float32
    assert torch.isfinite(cand_out).all()
    torch.testing.assert_close(cand_out, ref_out, rtol=1e-6, atol=1e-6)


def test_wan_unipc_host_scalar_math_runs_on_meta_without_device_scalars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With host scalar math, UniPC never creates device scalar tensors or runs
    linalg.solve on the accelerator device (verified on meta tensors)."""
    _reset_wan_unipc_patches(monkeypatch)
    monkeypatch.setenv("VLLM_OMNI_WAN_UNIPC_HOST_MATH", "1")
    _patch_wan_host_resident_schedule()
    wan_unipc_patches._patch_wan_unipc_host_scalar_math()

    wan_mod = importlib.import_module(wan_unipc_patches._WAN_UNIPC_PIPELINE_MODULES[0])
    sched = wan_mod.FlowUniPCMultistepScheduler(
        num_train_timesteps=1000,
        solver_order=2,
        prediction_type="flow_prediction",
        shift=1.0,
    )
    sched.set_timesteps(6, device="meta", shift=5.0)
    assert sched.timesteps.device.type == "cpu"

    # Upstream fails on meta tensors because torch.tensor([meta_scalar], device="meta")
    # cannot extract scalar items from meta tensors. The host-math path completes
    # all steps cleanly on meta latents with zero device-scalar materializations.
    sample = torch.empty((1, 16, 2, 4, 4), device="meta", dtype=torch.float32)
    noise = torch.empty((1, 16, 2, 4, 4), device="meta", dtype=torch.bfloat16)
    for t in sched.timesteps:
        sample = sched.step(noise, t, sample, return_dict=False)[0]
        assert sample.device.type == "meta"
        assert sample.dtype == torch.float32


def test_wan_unipc_host_scalar_math_env_toggle_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VLLM_OMNI_WAN_UNIPC_HOST_MATH=0 leaves Commit 1 untouched."""
    _reset_wan_unipc_patches(monkeypatch)
    monkeypatch.setenv("VLLM_OMNI_WAN_UNIPC_HOST_MATH", "0")
    _patch_wan_host_resident_schedule()
    wan_unipc_patches._patch_wan_unipc_host_scalar_math()

    wan_mod = importlib.import_module(wan_unipc_patches._WAN_UNIPC_PIPELINE_MODULES[0])
    patched_cls = wan_mod.FlowUniPCMultistepScheduler
    assert not getattr(patched_cls, wan_unipc_patches._UNIPC_HOST_MATH_PATCHED, False)


def _reset_wan_async_step_flush(monkeypatch: pytest.MonkeyPatch) -> None:
    for mod_name, cls_name in wan_unipc_patches._WAN_ASYNC_STEP_PIPELINE_TARGETS:
        cls = getattr(importlib.import_module(mod_name), cls_name)
        if "scheduler_step_maybe_with_cfg" in cls.__dict__:
            monkeypatch.delattr(cls, "scheduler_step_maybe_with_cfg")


def test_wan_async_step_flush_flushes_live_cross_step_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Async step flush syncs latents, last_sample, and model_outputs non-blockingly
    without mutating the shared base mixin."""
    _reset_wan_async_step_flush(monkeypatch)
    monkeypatch.setenv("VLLM_OMNI_WAN_ASYNC_STEP_FLUSH", "1")

    wan_mod = importlib.import_module(
        wan_unipc_patches._WAN_ASYNC_STEP_PIPELINE_TARGETS[0][0]
    )
    i2v_mod = importlib.import_module(
        wan_unipc_patches._WAN_ASYNC_STEP_PIPELINE_TARGETS[1][0]
    )
    wan_cls = wan_mod.Wan22Pipeline
    i2v_cls = i2v_mod.Wan22I2VPipeline
    base_method = wan_cls.scheduler_step_maybe_with_cfg

    wan_unipc_patches._patch_wan_async_step_flush()
    wan_unipc_patches._patch_wan_async_step_flush()  # idempotent

    assert getattr(
        wan_cls.scheduler_step_maybe_with_cfg,
        wan_unipc_patches._WAN_ASYNC_STEP_FLUSH_PATCHED,
        False,
    )
    assert getattr(
        i2v_cls.scheduler_step_maybe_with_cfg,
        wan_unipc_patches._WAN_ASYNC_STEP_FLUSH_PATCHED,
        False,
    )
    # Shared base mixin must remain untouched.
    assert not getattr(
        base_method, wan_unipc_patches._WAN_ASYNC_STEP_FLUSH_PATCHED, False
    )

    calls: list[tuple[list[torch.Tensor], bool]] = []

    def record_sync(tensors: list[torch.Tensor], *, wait: bool = True) -> None:
        calls.append((list(tensors), wait))

    monkeypatch.setattr("vllm_torchtpu.utils.synchronize_tensors", record_sync)
    try:
        pp_mod = importlib.import_module(
            "vllm_omni.diffusion.distributed.pipeline_parallel"
        )
    except ModuleNotFoundError:
        pp_mod = None
    if pp_mod is not None and hasattr(pp_mod, "get_pipeline_parallel_world_size"):
        monkeypatch.setattr(pp_mod, "get_pipeline_parallel_world_size", lambda: 1)

    class _DummyWan(wan_cls):
        def __init__(self, scheduler: FlowUniPCMultistepScheduler) -> None:
            self.scheduler = scheduler

        def scheduler_step(
            self,
            noise_pred: torch.Tensor,
            t: torch.Tensor,
            latents: torch.Tensor,
            per_request_scheduler: object | None = None,
            generator: object | None = None,
        ) -> torch.Tensor:
            sched = per_request_scheduler or self.scheduler
            return sched.step(noise_pred, t, latents, return_dict=False)[0]

    sched = FlowUniPCMultistepScheduler(
        num_train_timesteps=1000,
        solver_order=2,
        prediction_type="flow_prediction",
        shift=1.0,
    )
    sched.set_timesteps(4, device="cpu", shift=5.0)
    pipe = _DummyWan(sched)
    latents = torch.randn((1, 4, 2, 4, 4), dtype=torch.float32)
    noise = torch.randn((1, 4, 2, 4, 4), dtype=torch.bfloat16)

    for step_idx in range(3):
        latents = pipe.scheduler_step_maybe_with_cfg(
            noise, sched.timesteps[step_idx], latents, True
        )
        assert len(calls) == step_idx + 1
        flushed, wait_flag = calls[-1]
        assert wait_flag is False
        flushed_ids = [id(t) for t in flushed]
        assert len(flushed_ids) == len(set(flushed_ids))
        assert id(latents) in flushed_ids
        assert id(sched.last_sample) in flushed_ids
        for out in sched.model_outputs:
            if out is not None:
                assert id(out) in flushed_ids

    # Verify per_request_scheduler override flushes the override scheduler's state.
    override_sched = FlowUniPCMultistepScheduler(
        num_train_timesteps=1000,
        solver_order=2,
        prediction_type="flow_prediction",
        shift=1.0,
    )
    override_sched.set_timesteps(4, device="cpu", shift=5.0)
    latents = pipe.scheduler_step_maybe_with_cfg(
        noise,
        override_sched.timesteps[0],
        latents,
        True,
        per_request_scheduler=override_sched,
    )
    flushed, wait_flag = calls[-1]
    assert wait_flag is False
    flushed_ids = {id(t) for t in flushed}
    assert id(latents) in flushed_ids
    assert id(override_sched.last_sample) in flushed_ids
    assert id(override_sched.model_outputs[-1]) in flushed_ids


def test_wan_async_step_flush_env_toggle_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VLLM_OMNI_WAN_ASYNC_STEP_FLUSH=0 skips installing the step-flush hook."""
    _reset_wan_async_step_flush(monkeypatch)
    monkeypatch.setenv("VLLM_OMNI_WAN_ASYNC_STEP_FLUSH", "0")
    wan_unipc_patches._patch_wan_async_step_flush()

    wan_mod = importlib.import_module(
        wan_unipc_patches._WAN_ASYNC_STEP_PIPELINE_TARGETS[0][0]
    )
    assert not getattr(
        wan_mod.Wan22Pipeline.scheduler_step_maybe_with_cfg,
        wan_unipc_patches._WAN_ASYNC_STEP_FLUSH_PATCHED,
        False,
    )


def test_collect_cross_step_tensors_deduplicates_and_skips_non_tensors() -> None:
    """Tuple outputs, duplicate references, and non-tensor placeholders are safe."""
    t1 = torch.zeros(2)
    t2 = torch.ones(2)
    sched = type(
        "_S",
        (),
        {"last_sample": t1, "model_outputs": [None, t1, t2]},
    )()
    collected = wan_unipc_patches._collect_cross_step_tensors((t1, object()), sched)
    assert [id(t) for t in collected] == [id(t1), id(t2)]
