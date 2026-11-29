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
"""P6-1: Host-side UniPC schedule and non-blocking per-step constants for Wan2.2.

Gated on ``VLLM_OMNI_WAN_HOST_SCHEDULE=1`` (default off). Eliminates per-step
host synchronizations and blocking host-to-device scalar transfers along the
Wan2.2 denoising loop:

1. Port of upstream ``vllm-omni-torchtpu`` PR #34: keep
   ``FlowUniPCMultistepScheduler.timesteps`` on CPU for Wan pipelines so the
   expert-boundary compare and ``index_for_timestep`` lookup stay on host.
2. Precompute the entire UniPC B(h) scalar coefficient schedule on CPU and
   upload/cache per-step independent device vectors (``_base is None``,
   ``storage_offset() == 0``) once before the loop, removing all per-step
   ``sigmas[i].to(device)``, ``torch.tensor(rks/b)`` ``.item()`` syncs, and
   device ``linalg.solve`` calls inside ``step()``.
3. Pre-upload and cache per-step ``timestep`` device tensors before
   ``Wan22Pipeline.diffuse`` enters the loop so ``_fresh_timestep_forward``
   consumes fresh buffers directly without per-step H2D copies or clones.
"""

from __future__ import annotations

import functools
import importlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from diffusers.schedulers.scheduling_utils import SchedulerOutput
from diffusers.utils import deprecate
from diffusers.utils.torch_utils import randn_tensor
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm_omni.diffusion.distributed.pipeline_parallel import AsyncLatents

logger = init_logger(__name__)

ENV = "VLLM_OMNI_WAN_HOST_SCHEDULE"
_HOST_SCHEDULE_PATCHED = "_tpu_wan_host_schedule_patched"
_WAN_HOST_SCHEDULE_PIPELINE_MODULES = (
    "vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2",
    "vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_s2v",
)


@dataclass(frozen=True)
class _PrecomputedUniPCSchedule:
    """Cached per-step device coefficient vectors for one UniPC schedule."""

    solver_order: int
    step_f32_vecs: tuple[torch.Tensor, ...]
    step_rho_vecs: tuple[torch.Tensor, ...]


def _flush_device_tensors(tensors: list[torch.Tensor], device: torch.device) -> None:
    if device.type == "tpu" and tensors:
        from vllm_torchtpu.utils import synchronize_tensors

        synchronize_tensors(tensors, wait=False)


def _tensor_bytes_key(tensor: torch.Tensor) -> bytes:
    return tensor.detach().cpu().contiguous().numpy().tobytes()


def _compute_unipc_bh_scalars(
    sigmas: torch.Tensor,
    step_idx: int,
    order: int,
    *,
    is_corrector: bool,
    predict_x0: bool,
    solver_type: str,
    x_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """Compute exact CPU scalar coefficients for UniP/UniC B(h) at ``step_idx``."""
    from vllm_omni.diffusion.utils.flow_matching import safe_linalg_solve

    s_t_idx = step_idx if is_corrector else step_idx + 1
    s_s0_idx = step_idx - 1 if is_corrector else step_idx
    si_offset = 1 if is_corrector else 0

    sigma_t = sigmas[s_t_idx]
    sigma_s0 = sigmas[s_s0_idx]
    alpha_t = 1 - sigma_t
    alpha_s0 = 1 - sigma_s0

    lambda_t = torch.log(alpha_t) - torch.log(sigma_t)
    lambda_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
    h = lambda_t - lambda_s0

    rks_list: list[torch.Tensor] = []
    for i in range(1, order):
        si = step_idx - (i + si_offset)
        sigma_si = sigmas[si]
        alpha_si = 1 - sigma_si
        lambda_si = torch.log(alpha_si) - torch.log(sigma_si)
        rks_list.append((lambda_si - lambda_s0) / h)

    rks = torch.stack([*rks_list, torch.ones_like(h)]).to(torch.get_default_dtype())

    hh = -h if predict_x0 else h
    h_phi_1 = torch.expm1(hh)
    h_phi_k = h_phi_1 / hh - 1

    if solver_type == "bh1":
        b_h = hh
    elif solver_type == "bh2":
        b_h = torch.expm1(hh)
    else:
        raise NotImplementedError(f"Unsupported solver_type: {solver_type}")

    r_rows: list[torch.Tensor] = []
    b_list: list[torch.Tensor] = []
    factorial_i = 1
    for i in range(1, order + 1):
        r_rows.append(torch.pow(rks, i - 1))
        b_list.append(h_phi_k * factorial_i / b_h)
        factorial_i *= i + 1
        h_phi_k = h_phi_k / hh - 1 / factorial_i

    r_mat = torch.stack(r_rows)
    b_vec = torch.stack(b_list).to(torch.get_default_dtype())

    if is_corrector:
        if order == 1:
            rhos = torch.tensor([0.5], dtype=x_dtype, device=sigmas.device)
        else:
            rhos = safe_linalg_solve(r_mat, b_vec).to(
                device=sigmas.device, dtype=x_dtype
            )
    else:
        if order <= 1:
            rhos = torch.empty((0,), dtype=x_dtype, device=sigmas.device)
        elif order == 2:
            rhos = torch.tensor([0.5], dtype=x_dtype, device=sigmas.device)
        else:
            rhos = safe_linalg_solve(r_mat[:-1, :-1], b_vec[:-1]).to(
                device=sigmas.device, dtype=x_dtype
            )

    if predict_x0:
        x_scale = sigma_t / sigma_s0
        m0_scale = alpha_t * h_phi_1
        bh_scale = alpha_t * b_h
    else:
        x_scale = alpha_t / alpha_s0
        m0_scale = sigma_t * h_phi_1
        bh_scale = sigma_t * b_h

    return x_scale, m0_scale, bh_scale, rks_list, rhos


def _build_precomputed_unipc_schedule(
    scheduler: Any,
    device: torch.device,
    x_dtype: torch.dtype,
) -> _PrecomputedUniPCSchedule:
    """Precompute and materialize all UniPC step constants on ``device`` once."""
    # Compute B(h) scalars on target device so transcendental ops (log/expm1/solve)
    # match stock FlowUniPCMultistepScheduler hardware rounding bit-for-bit.
    sigmas = scheduler.sigmas.to(device=device)
    num_steps = len(scheduler.timesteps)
    solver_order = int(scheduler.config.solver_order)
    lower_order_final = bool(scheduler.config.lower_order_final)
    predict_x0 = bool(scheduler.predict_x0)
    solver_type = str(scheduler.config.solver_type)
    disable_corrector = set(scheduler.disable_corrector)

    # Layout per step:
    # f32_vec: [sigma_s, c_x, c_m0, c_bh, c_rks(K-1), p_x, p_m0, p_bh, p_rks(K-1)]
    # rho_vec: [c_rhos(K), p_rhos(K-1)]
    rk_slots = max(0, solver_order - 1)
    zero_f32 = torch.zeros((), dtype=torch.float32, device=device)

    step_f32_vecs: list[torch.Tensor] = []
    step_rho_vecs: list[torch.Tensor] = []

    lower_order_nums = 0
    this_order = 1
    for step_idx in range(num_steps):
        row_f32: list[torch.Tensor] = [sigmas[step_idx].to(torch.float32)]
        use_corrector = step_idx > 0 and (step_idx - 1) not in disable_corrector
        if use_corrector:
            c_x, c_m0, c_bh, c_rks, c_rhos = _compute_unipc_bh_scalars(
                sigmas,
                step_idx,
                this_order,
                is_corrector=True,
                predict_x0=predict_x0,
                solver_type=solver_type,
                x_dtype=x_dtype,
            )
            row_f32.extend(
                [c_x.to(torch.float32), c_m0.to(torch.float32), c_bh.to(torch.float32)]
            )
            for idx in range(rk_slots):
                row_f32.append(
                    c_rks[idx].to(torch.float32) if idx < len(c_rks) else zero_f32
                )
            if c_rhos.numel() < solver_order:
                c_rho_pad = torch.cat(
                    [
                        c_rhos,
                        torch.zeros(
                            solver_order - c_rhos.numel(), dtype=x_dtype, device=device
                        ),
                    ]
                )
            else:
                c_rho_pad = c_rhos
        else:
            row_f32.extend([zero_f32] * (3 + rk_slots))
            c_rho_pad = torch.zeros((solver_order,), dtype=x_dtype, device=device)

        if lower_order_final:
            step_order = min(solver_order, num_steps - step_idx)
        else:
            step_order = solver_order
        this_order = min(step_order, lower_order_nums + 1)

        p_x, p_m0, p_bh, p_rks, p_rhos = _compute_unipc_bh_scalars(
            sigmas,
            step_idx,
            this_order,
            is_corrector=False,
            predict_x0=predict_x0,
            solver_type=solver_type,
            x_dtype=x_dtype,
        )
        row_f32.extend(
            [p_x.to(torch.float32), p_m0.to(torch.float32), p_bh.to(torch.float32)]
        )
        for idx in range(rk_slots):
            row_f32.append(
                p_rks[idx].to(torch.float32) if idx < len(p_rks) else zero_f32
            )
        if p_rhos.numel() < rk_slots:
            p_rho_pad = torch.cat(
                [
                    p_rhos,
                    torch.zeros(
                        rk_slots - p_rhos.numel(), dtype=x_dtype, device=device
                    ),
                ]
            )
        else:
            p_rho_pad = p_rhos

        # Give every step its own storage_offset==0 vector so torch_tpu shares one
        # compiled graph across steps of the same UniPC order.
        step_f32_vecs.append(torch.stack(row_f32).clone())
        step_rho_vecs.append(torch.cat([c_rho_pad, p_rho_pad]).clone())

        if lower_order_nums < solver_order:
            lower_order_nums += 1

    _flush_device_tensors([*step_f32_vecs, *step_rho_vecs], device)
    return _PrecomputedUniPCSchedule(
        solver_order=solver_order,
        step_f32_vecs=tuple(step_f32_vecs),
        step_rho_vecs=tuple(step_rho_vecs),
    )


def _apply_unipc_bh_update(
    x: torch.Tensor,
    m0: torch.Tensor,
    model_outputs: list[torch.Tensor | None],
    order: int,
    x_scale: torch.Tensor,
    m0_scale: torch.Tensor,
    bh_scale: torch.Tensor,
    f32_vec: torch.Tensor,
    rk_start: int,
    rhos: torch.Tensor,
    *,
    model_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply precomputed UniP/UniC B(h) update with zero syncs or H2D copies."""
    x_t_ = x_scale * x - m0_scale * m0
    if order > 1:
        d1_list = []
        for i in range(1, order):
            mi = model_outputs[-(i + 1)]
            assert mi is not None
            rk = f32_vec[rk_start + i - 1]
            d1_list.append((mi - m0) / rk)
        d1_stack = torch.stack(d1_list, dim=1)
        rho_weights = rhos[: order - 1]
        res: torch.Tensor | int = torch.einsum("k,bkc...->bc...", rho_weights, d1_stack)
    else:
        res = 0

    if model_t is not None:
        d1_t = model_t - m0
        res = res + rhos[order - 1] * d1_t

    return (x_t_ - bh_scale * res).to(x.dtype)


def _unipc_bh_update_no_sync(
    self: Any,
    model_output: torch.Tensor,
    *args: Any,
    is_corrector: bool,
    last_sample: torch.Tensor | None = None,
    this_sample: torch.Tensor | None = None,
    sample: torch.Tensor | None = None,
    order: int | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Sync-free fallback for direct UniP/UniC update calls."""
    from vllm_omni.diffusion.utils.flow_matching import safe_linalg_solve

    timestep_arg = (
        args[0]
        if len(args) > 0
        else kwargs.pop("this_timestep" if is_corrector else "prev_timestep", None)
    )
    if is_corrector:
        if last_sample is None:
            if len(args) > 1:
                last_sample = args[1]
            else:
                raise ValueError("missing `last_sample` as a required keyword argument")
        if this_sample is None:
            if len(args) > 2:
                this_sample = args[2]
            else:
                raise ValueError("missing `this_sample` as a required keyword argument")
        if order is None:
            if len(args) > 3:
                order = args[3]
            else:
                raise ValueError("missing `order` as a required keyword argument")
        x = last_sample
        x_t = this_sample
        model_t = model_output
        s_t_idx = self.step_index
        s_s0_idx = self.step_index - 1
        si_offset = 1
    else:
        if sample is None:
            if len(args) > 1:
                sample = args[1]
            else:
                raise ValueError("missing `sample` as a required keyword argument")
        if order is None:
            if len(args) > 2:
                order = args[2]
            else:
                raise ValueError("missing `order` as a required keyword argument")
        if self.solver_p:
            return self.solver_p.step(
                model_output, self.timestep_list[-1], sample
            ).prev_sample
        x = sample
        x_t = sample
        model_t = None
        s_t_idx = self.step_index + 1
        s_s0_idx = self.step_index
        si_offset = 0

    if timestep_arg is not None:
        dep_name = "this_timestep" if is_corrector else "prev_timestep"
        deprecate(
            dep_name,
            "1.0.0",
            f"Passing `{dep_name}` is deprecated and has no effect.",
        )

    model_output_list = self.model_outputs
    m0 = model_output_list[-1]
    device = x_t.device

    sigma_t = self.sigmas[s_t_idx].to(device)
    sigma_s0 = self.sigmas[s_s0_idx].to(device)
    alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sigma_t)
    alpha_s0, sigma_s0 = self._sigma_to_alpha_sigma_t(sigma_s0)

    lambda_t = torch.log(alpha_t) - torch.log(sigma_t)
    lambda_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
    h = lambda_t - lambda_s0

    rks_list: list[torch.Tensor] = []
    d1s: list[torch.Tensor] = []
    for i in range(1, order):
        si = self.step_index - (i + si_offset)
        mi = model_output_list[-(i + 1)]
        alpha_si, sigma_si = self._sigma_to_alpha_sigma_t(self.sigmas[si].to(device))
        lambda_si = torch.log(alpha_si) - torch.log(sigma_si)
        rk = (lambda_si - lambda_s0) / h
        rks_list.append(rk)
        assert mi is not None
        d1s.append((mi - m0) / rk)

    rks = torch.stack([*rks_list, torch.ones_like(h)]).to(torch.get_default_dtype())

    hh = -h if self.predict_x0 else h
    h_phi_1 = torch.expm1(hh)
    h_phi_k = h_phi_1 / hh - 1
    if self.config.solver_type == "bh1":
        b_h = hh
    elif self.config.solver_type == "bh2":
        b_h = torch.expm1(hh)
    else:
        raise NotImplementedError()

    r_rows = []
    b_list = []
    factorial_i = 1
    for i in range(1, order + 1):
        r_rows.append(torch.pow(rks, i - 1))
        b_list.append(h_phi_k * factorial_i / b_h)
        factorial_i *= i + 1
        h_phi_k = h_phi_k / hh - 1 / factorial_i

    r_mat = torch.stack(r_rows)
    b_vec = torch.stack(b_list).to(torch.get_default_dtype())
    d1_stack = torch.stack(d1s, dim=1) if d1s else None

    if is_corrector:
        if order == 1:
            rhos = torch.tensor([0.5], dtype=x.dtype, device=device)
        else:
            rhos = safe_linalg_solve(r_mat, b_vec).to(device).to(x.dtype)
    else:
        if order == 2:
            rhos = torch.tensor([0.5], dtype=x.dtype, device=device)
        else:
            rhos = (
                safe_linalg_solve(r_mat[:-1, :-1], b_vec[:-1]).to(device).to(x.dtype)
                if d1_stack is not None
                else None
            )

    if self.predict_x0:
        x_t_ = sigma_t / sigma_s0 * x - alpha_t * h_phi_1 * m0
        b_coeff = alpha_t * b_h
    else:
        x_t_ = alpha_t / alpha_s0 * x - sigma_t * h_phi_1 * m0
        b_coeff = sigma_t * b_h

    if is_corrector:
        assert rhos is not None and model_t is not None
        corr_res = (
            torch.einsum("k,bkc...->bc...", rhos[:-1], d1_stack)
            if d1_stack is not None
            else 0
        )
        d1_t = model_t - m0
        out = x_t_ - b_coeff * (corr_res + rhos[-1] * d1_t)
    else:
        pred_res = (
            torch.einsum("k,bkc...->bc...", rhos, d1_stack)
            if d1_stack is not None and rhos is not None
            else 0
        )
        out = x_t_ - b_coeff * pred_res

    return out.to(x.dtype)


def _prepare_device_timesteps(
    owner: Any,
    timesteps: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    """Pre-upload and cache fresh ``storage_offset == 0`` step timesteps."""
    cache_key = (
        _tensor_bytes_key(timesteps),
        int(batch_size),
        str(device),
        timesteps.dtype,
    )
    cached = getattr(owner, "_tpu_dev_timesteps_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]

    num_steps = int(timesteps.shape[0])
    cpu_expanded = (
        timesteps.detach().cpu().reshape(num_steps, 1).expand(num_steps, batch_size)
    )
    dev_packed = cpu_expanded.contiguous().to(device=device)
    dev_timesteps = tuple(dev_packed[i].clone() for i in range(num_steps))
    _flush_device_tensors(list(dev_timesteps), device)
    owner._tpu_dev_timesteps_cache = (cache_key, dev_timesteps)
    return dev_timesteps


def _diffuse_host_schedule(
    self: Any,
    latents: torch.Tensor,
    timesteps: torch.Tensor,
    prompt_embeds: torch.Tensor,
    negative_prompt_embeds: torch.Tensor | None,
    guidance_low: float,
    guidance_high: float,
    boundary_timestep: float | None,
    dtype: torch.dtype,
    attention_kwargs: dict[str, Any],
    latent_condition: torch.Tensor | None = None,
    first_frame_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor | AsyncLatents:
    if attention_kwargs is None:
        attention_kwargs = {}

    t_host = (
        timesteps.tolist() if isinstance(timesteps, torch.Tensor) else list(timesteps)
    )
    if (
        not self.is_dmd
        and timesteps is getattr(self.scheduler, "timesteps", None)
        and hasattr(self.scheduler, "set_begin_index")
        and getattr(self.scheduler, "begin_index", None) is None
        and getattr(self.scheduler, "step_index", None) is None
        and t_host
        and t_host.count(t_host[0]) == 1
    ):
        self.scheduler.set_begin_index(0)

    dev_timesteps: tuple[torch.Tensor, ...] | None = None
    if isinstance(timesteps, torch.Tensor) and timesteps.ndim == 1:
        dev_timesteps = _prepare_device_timesteps(
            self, timesteps, latents.shape[0], latents.device
        )

    ensure_sched = getattr(self.scheduler, "_ensure_device_schedule", None)
    if callable(ensure_sched):
        ensure_sched(latents.device, latents.dtype)

    with self.progress_bar(total=len(timesteps)) as pbar:
        for step_idx, t in enumerate(timesteps):
            t_host_step = t_host[step_idx]
            self._current_timestep = t
            self.record_denoise_step(step_idx, t_host_step)

            if boundary_timestep is not None and t_host_step < boundary_timestep:
                current_guidance_scale = guidance_high
                if self.transformer_2 is not None:
                    current_model = self.transformer_2
                elif self.transformer is not None:
                    current_model = self.transformer
                else:
                    raise RuntimeError("No transformer available for low-noise stage")
            else:
                current_guidance_scale = guidance_low
                if self.transformer is not None:
                    current_model = self.transformer
                elif self.transformer_2 is not None:
                    current_model = self.transformer_2
                else:
                    raise RuntimeError("No transformer available for high-noise stage")

            t_dev = dev_timesteps[step_idx] if dev_timesteps is not None else None
            if self.expand_timesteps and latent_condition is not None:
                latent_model_input = (
                    1 - first_frame_mask
                ) * latent_condition + first_frame_mask * latents
                latent_model_input = latent_model_input.to(dtype)

                patch_size = self.transformer_config.patch_size
                patch_height = latents.shape[3] // patch_size[1]
                patch_width = latents.shape[4] // patch_size[2]

                patch_mask = first_frame_mask[
                    :, :, :, :: patch_size[1], :: patch_size[2]
                ]
                patch_mask = patch_mask[:, :, :, :patch_height, :patch_width]
                t_scalar = t_dev[0] if t_dev is not None else t
                temp_ts = (patch_mask[0][0] * t_scalar).flatten()
                timestep = temp_ts.unsqueeze(0).expand(latents.shape[0], -1)
            else:
                latent_model_input = latents.to(dtype)
                timestep = t_dev if t_dev is not None else t.expand(latents.shape[0])

            do_true_cfg = (
                current_guidance_scale > 1.0 and negative_prompt_embeds is not None
            )
            positive_kwargs = {
                "hidden_states": latent_model_input,
                "timestep": timestep,
                "encoder_hidden_states": prompt_embeds,
                "attention_kwargs": attention_kwargs,
                "return_dict": False,
                "current_model": current_model,
            }
            if do_true_cfg:
                negative_kwargs = {
                    "hidden_states": latent_model_input,
                    "timestep": timestep,
                    "encoder_hidden_states": negative_prompt_embeds,
                    "attention_kwargs": attention_kwargs,
                    "return_dict": False,
                    "current_model": current_model,
                }
            else:
                negative_kwargs = None

            noise_pred = self.predict_noise_maybe_with_cfg(
                do_true_cfg=do_true_cfg,
                true_cfg_scale=current_guidance_scale,
                positive_kwargs=positive_kwargs,
                negative_kwargs=negative_kwargs,
                cfg_normalize=False,
            )

            if self.is_dmd:
                t_dmd = t_dev[0] if t_dev is not None else t
                pred_clean = self.scheduler.predict_clean(
                    noise_pred, latents, t_dmd
                ).to(noise_pred.dtype)
                if step_idx + 1 < len(timesteps):
                    noise = randn_tensor(
                        latents.shape,
                        generator=generator,
                        device=latents.device,
                        dtype=pred_clean.dtype,
                    )
                    next_t_dmd = (
                        dev_timesteps[step_idx + 1][0]
                        if dev_timesteps is not None
                        else timesteps[step_idx + 1]
                    )
                    latents = self.scheduler.add_noise(pred_clean, noise, next_t_dmd)
                else:
                    latents = pred_clean
            else:
                latents = self.scheduler_step_maybe_with_cfg(
                    noise_pred, t, latents, do_true_cfg
                )
            pbar.update()

    return latents


def _make_host_unipc_cls(base_cls: type) -> type:
    """Create the Wan host-resident + precomputed-constant UniPC subclass."""

    class _WanHostFlowUniPCMultistepScheduler(base_cls):  # type: ignore[valid-type, misc]
        def set_timesteps(
            self,
            num_inference_steps: Any = None,
            device: Any = None,
            *args: Any,
            **kwargs: Any,
        ) -> None:
            del device
            super().set_timesteps(num_inference_steps, "cpu", *args, **kwargs)

        def _ensure_device_schedule(
            self, device: torch.device, x_dtype: torch.dtype
        ) -> _PrecomputedUniPCSchedule | None:
            if (
                self.config.thresholding
                or self.config.prediction_type != "flow_prediction"
                or self.solver_p is not None
                or getattr(self, "begin_index", None) not in (None, 0)
                or self.sigmas is None
                or self.timesteps is None
                or len(self.timesteps) == 0
            ):
                return None
            cache_key = (
                _tensor_bytes_key(self.sigmas),
                _tensor_bytes_key(self.timesteps),
                int(self.config.solver_order),
                bool(self.config.lower_order_final),
                bool(self.predict_x0),
                str(self.config.solver_type),
                tuple(self.disable_corrector),
                str(device),
                x_dtype,
            )
            cached = getattr(self, "_tpu_device_schedule_cache", None)
            if cached is not None and cached[0] == cache_key:
                return cached[1]
            schedule = _build_precomputed_unipc_schedule(self, device, x_dtype)
            self._tpu_device_schedule_cache = (cache_key, schedule)
            return schedule

        def multistep_uni_p_bh_update(
            self,
            model_output: torch.Tensor,
            *args: Any,
            sample: torch.Tensor | None = None,
            order: int | None = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            return _unipc_bh_update_no_sync(
                self,
                model_output,
                *args,
                is_corrector=False,
                sample=sample,
                order=order,
                **kwargs,
            )

        def multistep_uni_c_bh_update(
            self,
            this_model_output: torch.Tensor,
            *args: Any,
            last_sample: torch.Tensor | None = None,
            this_sample: torch.Tensor | None = None,
            order: int | None = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            return _unipc_bh_update_no_sync(
                self,
                this_model_output,
                *args,
                is_corrector=True,
                last_sample=last_sample,
                this_sample=this_sample,
                order=order,
                **kwargs,
            )

        def step(
            self,
            model_output: torch.Tensor,
            timestep: int | torch.Tensor,
            sample: torch.Tensor,
            return_dict: bool = True,
            generator: torch.Generator | None = None,
        ) -> SchedulerOutput | tuple[torch.Tensor]:
            del generator
            if self.num_inference_steps is None:
                raise ValueError(
                    "Number of inference steps is 'None', you need to run "
                    "'set_timesteps' after creating the scheduler"
                )

            schedule = self._ensure_device_schedule(sample.device, sample.dtype)
            if schedule is None:
                return super().step(
                    model_output,
                    timestep,
                    sample,
                    return_dict=return_dict,
                )

            if self.step_index is None:
                self._init_step_index(timestep)

            step_idx = self.step_index
            assert step_idx is not None
            expected_lower = min(step_idx, int(self.config.solver_order))
            if getattr(self, "lower_order_nums", 0) != expected_lower or (
                step_idx > 0 and self.last_sample is None
            ):
                return super().step(
                    model_output,
                    timestep,
                    sample,
                    return_dict=return_dict,
                )
            f32_vec = schedule.step_f32_vecs[step_idx]
            rho_vec = schedule.step_rho_vecs[step_idx]
            solver_order = schedule.solver_order
            rk_slots = max(0, solver_order - 1)

            use_corrector = (
                step_idx > 0
                and step_idx - 1 not in self.disable_corrector
                and self.last_sample is not None
            )

            sigma_s = f32_vec[0]
            if self.predict_x0:
                model_output_convert = sample - sigma_s * model_output
            else:
                model_output_convert = sample - (1 - sigma_s) * model_output

            if use_corrector:
                assert self.last_sample is not None
                m0 = self.model_outputs[-1]
                assert m0 is not None
                sample = _apply_unipc_bh_update(
                    self.last_sample,
                    m0,
                    self.model_outputs,
                    self.this_order,
                    f32_vec[1],
                    f32_vec[2],
                    f32_vec[3],
                    f32_vec,
                    4,
                    rho_vec[:solver_order],
                    model_t=model_output_convert,
                )

            for i in range(self.config.solver_order - 1):
                self.model_outputs[i] = self.model_outputs[i + 1]
                self.timestep_list[i] = self.timestep_list[i + 1]

            self.model_outputs[-1] = model_output_convert
            self.timestep_list[-1] = timestep

            if self.config.lower_order_final:
                this_order = min(
                    self.config.solver_order, len(self.timesteps) - step_idx
                )
            else:
                this_order = self.config.solver_order

            self.this_order = min(this_order, self.lower_order_nums + 1)
            assert self.this_order > 0

            self.last_sample = sample
            p_base = 4 + rk_slots
            m0_pred = self.model_outputs[-1]
            assert m0_pred is not None
            prev_sample = _apply_unipc_bh_update(
                sample,
                m0_pred,
                self.model_outputs,
                self.this_order,
                f32_vec[p_base],
                f32_vec[p_base + 1],
                f32_vec[p_base + 2],
                f32_vec,
                p_base + 3,
                rho_vec[solver_order : solver_order + rk_slots],
            )

            if self.lower_order_nums < self.config.solver_order:
                self.lower_order_nums += 1

            assert self._step_index is not None
            self._step_index += 1

            if not return_dict:
                return (prev_sample,)
            return SchedulerOutput(prev_sample=prev_sample)

    setattr(_WanHostFlowUniPCMultistepScheduler, _HOST_SCHEDULE_PATCHED, True)
    setattr(
        _WanHostFlowUniPCMultistepScheduler.set_timesteps,
        _HOST_SCHEDULE_PATCHED,
        True,
    )
    return _WanHostFlowUniPCMultistepScheduler


def apply() -> bool:
    """Install host-resident UniPC schedule and pre-uploaded step constants."""
    if not env_bool(ENV, False)():
        return False

    from vllm_omni.diffusion.distributed.pipeline_parallel import AsyncLatents
    from vllm_omni.diffusion.models.schedulers.scheduling_flow_unipc_multistep import (
        FlowUniPCMultistepScheduler,
    )
    from vllm_omni.diffusion.models.wan2_2 import pipeline_wan2_2

    applied_any = False

    modules = [
        importlib.import_module(module_name)
        for module_name in _WAN_HOST_SCHEDULE_PIPELINE_MODULES
    ]
    if not all(
        getattr(module.FlowUniPCMultistepScheduler, _HOST_SCHEDULE_PATCHED, False)
        for module in modules
    ):
        host_cls = _make_host_unipc_cls(FlowUniPCMultistepScheduler)
        for module in modules:
            module.FlowUniPCMultistepScheduler = host_cls
        applied_any = True

    wan_cls = pipeline_wan2_2.Wan22Pipeline
    orig_diffuse = wan_cls.diffuse
    if not getattr(orig_diffuse, _HOST_SCHEDULE_PATCHED, False):
        has_pp_wrapper = hasattr(orig_diffuse, "__wrapped__")

        @functools.wraps(orig_diffuse)
        def _patched_diffuse(self: Any, *args: Any, **kwargs: Any) -> Any:
            if not has_pp_wrapper:
                return _diffuse_host_schedule(self, *args, **kwargs)
            try:
                latents = _diffuse_host_schedule(self, *args, **kwargs)
                if isinstance(latents, AsyncLatents):
                    latents = torch.as_tensor(latents)
                return latents
            finally:
                self._sync_pp_send()

        wan_cls._tpu_orig_host_schedule_diffuse = orig_diffuse
        setattr(_patched_diffuse, _HOST_SCHEDULE_PATCHED, True)
        wan_cls.diffuse = _patched_diffuse
        applied_any = True

    if applied_any:
        logger.info(
            "Applied TPU patch: wan_opt P6-1 host-resident UniPC schedule and "
            "pre-uploaded per-step constants."
        )
    return applied_any
