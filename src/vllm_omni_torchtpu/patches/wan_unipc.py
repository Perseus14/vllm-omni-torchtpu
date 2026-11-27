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
"""TPU runtime patches for the Wan FlowUniPC scheduler and denoise step boundary."""

from __future__ import annotations

import importlib
import os
from typing import Any

import torch
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_UNIPC_HOST_MATH_PATCHED = "_tpu_unipc_host_math_patched"
_WAN_ASYNC_STEP_FLUSH_PATCHED = "_tpu_wan_async_step_flush_patched"
_WAN_UNIPC_PIPELINE_MODULES = (
    "vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2",
    "vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_s2v",
)
_WAN_ASYNC_STEP_PIPELINE_TARGETS = (
    ("vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2", "Wan22Pipeline"),
    ("vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_i2v", "Wan22I2VPipeline"),
)


def _env_flag_enabled(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def _compute_uni_bh_host_coeffs(
    scheduler: Any,
    *,
    sigma_t: torch.Tensor,
    sigma_s0: torch.Tensor,
    si_indices: list[int],
    order: int,
    x_dtype: torch.dtype,
    is_corrector: bool,
) -> tuple[float, float, float, list[float], float | None]:
    """Compute FlowUniPC predictor/corrector scalar coefficients on CPU.

    Returns ``(c_x, c_m0, scale_b, d1_weights, corr_t_weight)`` where:
      - ``x_t_ = c_x * x - c_m0 * m0``
      - each history difference ``(mi - m0)`` gets weight ``scale_b * d1_weights[i]``
      - for corrector steps, ``(model_t - m0)`` gets weight ``scale_b * corr_t_weight``
    """
    from vllm_omni.diffusion.utils.flow_matching import safe_linalg_solve

    alpha_t, sigma_t = scheduler._sigma_to_alpha_sigma_t(sigma_t)
    alpha_s0, sigma_s0 = scheduler._sigma_to_alpha_sigma_t(sigma_s0)

    lambda_t = torch.log(alpha_t) - torch.log(sigma_t)
    lambda_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
    h = lambda_t - lambda_s0

    rks_list: list[Any] = []
    for si in si_indices:
        alpha_si, sigma_si = scheduler._sigma_to_alpha_sigma_t(scheduler.sigmas[si])
        lambda_si = torch.log(alpha_si) - torch.log(sigma_si)
        rks_list.append((lambda_si - lambda_s0) / h)

    rks_list.append(1.0)
    rks = torch.tensor(rks_list, dtype=sigma_t.dtype)

    hh = -h if scheduler.predict_x0 else h
    h_phi_1 = torch.expm1(hh)
    h_phi_k = h_phi_1 / hh - 1
    factorial_i = 1

    if scheduler.config.solver_type == "bh1":
        b_h = hh
    elif scheduler.config.solver_type == "bh2":
        b_h = torch.expm1(hh)
    else:
        raise NotImplementedError()

    r_rows = []
    b_vals = []
    for i in range(1, order + 1):
        r_rows.append(torch.pow(rks, i - 1))
        b_vals.append(h_phi_k * factorial_i / b_h)
        factorial_i *= i + 1
        h_phi_k = h_phi_k / hh - 1 / factorial_i

    r_mat = torch.stack(r_rows)
    b_vec = torch.tensor(b_vals, dtype=sigma_t.dtype)

    if is_corrector:
        if order == 1:
            rhos = torch.tensor([0.5], dtype=x_dtype)
        else:
            rhos = safe_linalg_solve(r_mat, b_vec).to(x_dtype)
        d1_weights = [
            float((rhos[idx] / rks[idx].to(x_dtype)).to(x_dtype))
            for idx in range(len(si_indices))
        ]
        corr_t_weight: float | None = float(rhos[-1].to(x_dtype))
    else:
        if len(si_indices) > 0:
            if order == 2:
                rhos = torch.tensor([0.5], dtype=x_dtype)
            else:
                rhos = safe_linalg_solve(r_mat[:-1, :-1], b_vec[:-1]).to(x_dtype)
            d1_weights = [
                float((rhos[idx] / rks[idx].to(x_dtype)).to(x_dtype))
                for idx in range(len(si_indices))
            ]
        else:
            d1_weights = []
        corr_t_weight = None

    if scheduler.predict_x0:
        c_x = float((sigma_t / sigma_s0).to(x_dtype))
        c_m0 = float((alpha_t * h_phi_1).to(x_dtype))
        scale_b = float((alpha_t * b_h).to(x_dtype))
    else:
        c_x = float((alpha_t / alpha_s0).to(x_dtype))
        c_m0 = float((sigma_t * h_phi_1).to(x_dtype))
        scale_b = float((sigma_t * b_h).to(x_dtype))

    return c_x, c_m0, scale_b, d1_weights, corr_t_weight


def _patch_wan_unipc_host_scalar_math() -> None:
    """Keep FlowUniPCMultistepScheduler scalar math on CPU for Wan pipelines.

    Upstream provenance (vllm-omni 0.32.0rc1 / 0.33.0rc1):
    ``vllm_omni/diffusion/models/schedulers/scheduling_flow_unipc_multistep.py``
    (``convert_model_output``, ``multistep_uni_p_bh_update``, and
    ``multistep_uni_c_bh_update``).

    Even after keeping ``scheduler.timesteps`` on CPU, upstream UniPC copies
    individual scalar sigmas to TPU every step and builds ``rks`` / ``b`` via
    ``torch.tensor(list_of_device_scalars, device=device)`` (which forces
    hidden D2H scalar reads in PyTorch: 4 blocking syncs per step across
    predictor and corrector), runs a 2x2/3x3 ``torch.linalg.solve`` on TPU,
    and stacks 5-D latents into 6-D tensors for a 1-term ``einsum``.

    Computing all scalar schedule coefficients on CPU (where ``self.sigmas``
    already resides) eliminates all per-step H2D scalar transfers, hidden D2H
    syncs, TPU small-matrix ``linalg.solve`` launches, and 6-D ``stack`` /
    ``einsum`` glue, leaving only direct scalar-multiplied latent tensor ops
    on TPU.

    Gated by ``VLLM_OMNI_WAN_UNIPC_HOST_MATH`` (default ``1``). Must run after
    ``_patch_wan_host_resident_schedule`` so it patches only the Wan-scoped
    ``FlowUniPCMultistepScheduler`` subclass.
    """
    if not _env_flag_enabled("VLLM_OMNI_WAN_UNIPC_HOST_MATH", default=True):
        logger.info(
            "Skipping Wan FlowUniPC host scalar math patch "
            "(VLLM_OMNI_WAN_UNIPC_HOST_MATH=0)."
        )
        return

    from vllm_omni.diffusion.models.schedulers.scheduling_flow_unipc_multistep import (
        FlowUniPCMultistepScheduler,
    )

    wan_mod = importlib.import_module(_WAN_UNIPC_PIPELINE_MODULES[0])
    target_cls = wan_mod.FlowUniPCMultistepScheduler
    if target_cls is FlowUniPCMultistepScheduler:
        logger.warning(
            "Skipping Wan FlowUniPC host scalar math patch: Wan-scoped "
            "FlowUniPCMultistepScheduler subclass is not installed."
        )
        return
    if getattr(target_cls, _UNIPC_HOST_MATH_PATCHED, False):
        return

    orig_convert = FlowUniPCMultistepScheduler.convert_model_output
    orig_uni_p = FlowUniPCMultistepScheduler.multistep_uni_p_bh_update
    orig_uni_c = FlowUniPCMultistepScheduler.multistep_uni_c_bh_update

    def _host_convert_model_output(
        self: Any,
        model_output: torch.Tensor,
        *args: Any,
        sample: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if self.sigmas.device.type != "cpu":
            return orig_convert(self, model_output, *args, sample=sample, **kwargs)
        timestep = args[0] if len(args) > 0 else kwargs.pop("timestep", None)
        if sample is None:
            if len(args) > 1:
                sample = args[1]
            else:
                raise ValueError("missing `sample` as a required keyword argument")
        if timestep is not None:
            from diffusers.utils import deprecate

            deprecate(
                "timesteps",
                "1.0.0",
                "Passing `timesteps` is deprecated and has no effect as model output "
                "conversion is now handled via an internal counter `self.step_index`",
            )
        if self.config.prediction_type != "flow_prediction":
            raise ValueError(
                f"prediction_type given as {self.config.prediction_type} must be "
                "`flow_prediction` for the FlowUniPCMultistepScheduler."
            )

        sigma = self.sigmas[self.step_index]
        # In PyTorch, `0D_fp32_tensor * bf16_tensor` casts the 0-D scalar to
        # `model_output.dtype` before multiplying, whereas `python_float *
        # bf16_tensor` computes in fp32 and rounds the product. Casting `sigma`
        # on CPU to `model_output.dtype` first matches upstream bit-for-bit.
        sigma_val = float(sigma.to(model_output.dtype))
        if self.predict_x0:
            x0_pred = sample - sigma_val * model_output
            if self.config.thresholding:
                x0_pred = self._threshold_sample(x0_pred)
            return x0_pred
        if self.config.thresholding:
            x0_pred = self._threshold_sample(sample - sigma_val * model_output)
            return model_output + x0_pred
        one_minus_sigma_val = float((1 - sigma).to(model_output.dtype))
        return sample - one_minus_sigma_val * model_output

    def _host_multistep_uni_p_bh_update(
        self: Any,
        model_output: torch.Tensor,
        *args: Any,
        sample: torch.Tensor | None = None,
        order: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if self.sigmas.device.type != "cpu" or self.solver_p:
            return orig_uni_p(
                self, model_output, *args, sample=sample, order=order, **kwargs
            )
        prev_timestep = args[0] if len(args) > 0 else kwargs.pop("prev_timestep", None)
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
        if prev_timestep is not None:
            from diffusers.utils import deprecate

            deprecate(
                "prev_timestep",
                "1.0.0",
                "Passing `prev_timestep` is deprecated and has no effect.",
            )

        model_output_list = self.model_outputs
        m0 = model_output_list[-1]
        x = sample
        assert m0 is not None

        si_indices = [self.step_index - i for i in range(1, order)]
        sigma_t = self.sigmas[self.step_index + 1]
        sigma_s0 = self.sigmas[self.step_index]
        c_x, c_m0, scale_b, d1_weights, _ = _compute_uni_bh_host_coeffs(
            self,
            sigma_t=sigma_t,
            sigma_s0=sigma_s0,
            si_indices=si_indices,
            order=order,
            x_dtype=x.dtype,
            is_corrector=False,
        )

        x_t = c_x * x - c_m0 * m0

        if d1_weights:
            pred_res: torch.Tensor | None = None
            for idx, weight in enumerate(d1_weights):
                mi = model_output_list[-(idx + 2)]
                assert mi is not None
                term = (mi - m0) * weight
                pred_res = term if pred_res is None else pred_res + term
            assert pred_res is not None
            x_t = x_t - scale_b * pred_res

        return x_t if x_t.dtype == x.dtype else x_t.to(x.dtype)

    def _host_multistep_uni_c_bh_update(
        self: Any,
        this_model_output: torch.Tensor,
        *args: Any,
        last_sample: torch.Tensor | None = None,
        this_sample: torch.Tensor | None = None,
        order: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if self.sigmas.device.type != "cpu":
            return orig_uni_c(
                self,
                this_model_output,
                *args,
                last_sample=last_sample,
                this_sample=this_sample,
                order=order,
                **kwargs,
            )
        this_timestep = args[0] if len(args) > 0 else kwargs.pop("this_timestep", None)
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
        if this_timestep is not None:
            from diffusers.utils import deprecate

            deprecate(
                "this_timestep",
                "1.0.0",
                "Passing `this_timestep` is deprecated and has no effect.",
            )

        model_output_list = self.model_outputs
        m0 = model_output_list[-1]
        x = last_sample
        model_t = this_model_output
        assert m0 is not None

        si_indices = [self.step_index - (i + 1) for i in range(1, order)]
        sigma_t = self.sigmas[self.step_index]
        sigma_s0 = self.sigmas[self.step_index - 1]
        c_x, c_m0, scale_b, d1_weights, corr_t_weight = _compute_uni_bh_host_coeffs(
            self,
            sigma_t=sigma_t,
            sigma_s0=sigma_s0,
            si_indices=si_indices,
            order=order,
            x_dtype=x.dtype,
            is_corrector=True,
        )
        assert corr_t_weight is not None

        x_t = c_x * x - c_m0 * m0
        corr_term = corr_t_weight * (model_t - m0)
        if d1_weights:
            corr_res: torch.Tensor | None = None
            for idx, weight in enumerate(d1_weights):
                mi = model_output_list[-(idx + 2)]
                assert mi is not None
                term = (mi - m0) * weight
                corr_res = term if corr_res is None else corr_res + term
            assert corr_res is not None
            corr_term = corr_res + corr_term

        x_t = x_t - scale_b * corr_term
        return x_t if x_t.dtype == x.dtype else x_t.to(x.dtype)

    target_cls.convert_model_output = _host_convert_model_output
    target_cls.multistep_uni_p_bh_update = _host_multistep_uni_p_bh_update
    target_cls.multistep_uni_c_bh_update = _host_multistep_uni_c_bh_update
    setattr(target_cls, _UNIPC_HOST_MATH_PATCHED, True)
    logger.info(
        "Applied TPU patch: host-side scalar coefficient math for Wan FlowUniPC."
    )


def _collect_cross_step_tensors(
    result: Any,
    scheduler: Any,
) -> list[torch.Tensor]:
    """Collect unique live tensors that cross a Wan denoising step boundary."""
    seen: set[int] = set()
    to_flush: list[torch.Tensor] = []

    def _add(item: Any) -> None:
        if isinstance(item, torch.Tensor):
            tid = id(item)
            if tid not in seen:
                seen.add(tid)
                to_flush.append(item)

    if isinstance(result, (tuple, list)):
        for elem in result:
            _add(elem)
    else:
        _add(result)

    if scheduler is not None:
        _add(getattr(scheduler, "last_sample", None))
        model_outputs = getattr(scheduler, "model_outputs", None)
        if isinstance(model_outputs, (list, tuple)):
            for output in model_outputs:
                _add(output)

    return to_flush


def _patch_wan_async_step_flush() -> None:
    """Flush live cross-step tensors asynchronously at each Wan step boundary.

    Upstream provenance (vllm-omni 0.32.0rc1 / 0.33.0rc1):
    ``vllm_omni/diffusion/models/wan2_2/pipeline_wan2_2.py`` (``Wan22Pipeline``,
    and subclasses ``Wan22VACEPipeline`` / ``WanT2VDMD2Pipeline``) and
    ``pipeline_wan2_2_i2v.py`` (``Wan22I2VPipeline`` / ``WanI2VDMD2Pipeline``)
    each call ``self.scheduler_step_maybe_with_cfg(...)`` once per denoise step.

    Once host-side UniPC scalar math eliminates upstream's hidden D2H scalar
    reads, nothing cuts torch_tpu's ``DEFER_AND_FUSE`` lazy graph at the end of
    a scheduler step; deferred IR for ``latents``, ``scheduler.last_sample``,
    and ``scheduler.model_outputs`` can otherwise bleed into the next step's
    fused graph or into VAE decode. Issuing a single non-blocking
    ``synchronize_tensors(..., wait=False)`` across all live cross-step tensors
    cuts the lazy graph cleanly every step without stalling the host.

    Scoped to Wan2.2 pipeline classes without modifying ``CFGParallelMixin``
    globally. Gated by ``VLLM_OMNI_WAN_ASYNC_STEP_FLUSH`` (default ``1``).
    """
    if not _env_flag_enabled("VLLM_OMNI_WAN_ASYNC_STEP_FLUSH", default=True):
        logger.info(
            "Skipping Wan async step boundary flush patch "
            "(VLLM_OMNI_WAN_ASYNC_STEP_FLUSH=0)."
        )
        return

    patched_any = False
    for module_name, cls_name in _WAN_ASYNC_STEP_PIPELINE_TARGETS:
        mod = importlib.import_module(module_name)
        cls = getattr(mod, cls_name)
        orig_step = cls.scheduler_step_maybe_with_cfg
        if getattr(orig_step, _WAN_ASYNC_STEP_FLUSH_PATCHED, False):
            continue

        def _make_wrapper(orig: Any) -> Any:
            def _flushed_scheduler_step_maybe_with_cfg(
                self: Any,
                noise_pred: Any,
                t: Any,
                latents: Any,
                do_true_cfg: bool,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                result = orig(
                    self, noise_pred, t, latents, do_true_cfg, *args, **kwargs
                )
                scheduler = (
                    args[0] if len(args) > 0 else kwargs.get("per_request_scheduler")
                )
                if scheduler is None:
                    scheduler = getattr(self, "scheduler", None)
                to_flush = _collect_cross_step_tensors(result, scheduler)
                if to_flush:
                    from vllm_torchtpu.utils import synchronize_tensors

                    synchronize_tensors(to_flush, wait=False)
                return result

            setattr(
                _flushed_scheduler_step_maybe_with_cfg,
                _WAN_ASYNC_STEP_FLUSH_PATCHED,
                True,
            )
            return _flushed_scheduler_step_maybe_with_cfg

        cls.scheduler_step_maybe_with_cfg = _make_wrapper(orig_step)
        patched_any = True

    if patched_any:
        logger.info(
            "Applied TPU patch: non-blocking async step boundary flush for Wan2.2."
        )
