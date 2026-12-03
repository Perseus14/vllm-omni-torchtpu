# Omni (vLLM-Omni on TPU)

This package is the TPU platform plugin for
[vLLM-Omni](https://github.com/vllm-project/vllm-omni). vLLM-Omni loads it
through the `vllm_omni.platform_plugins` entry point `torchtpu_omni`
(`vllm_omni_torchtpu:register_omni_tpu_platform`), which returns
`vllm_omni_torchtpu.platform.OmniTpuPlatform` when TPU chips are present.
Model code comes from vLLM-Omni; TPU fixes are applied as runtime patches.

## Environment variables

Opt-in runtime patches are controlled by `VLLM_OMNI_*` environment variables
(all default to OFF):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VLLM_OMNI_WAN_HOST_SCHEDULE` | `0` | Keeps Wan2.2 `FlowUniPCMultistepScheduler.timesteps` on CPU, precomputes per-step B(h) scalar coefficients into cached `storage_offset == 0` device vectors, pre-uploads per-step `Wan22Pipeline.diffuse` timesteps, and bypasses per-step timestep clones in `_wrap_fresh_timestep` when already fresh. Scheduler patch applies to T2V, I2V, TI2V, VACE and S2V UniPC (run on TPU for T2V-A14B only); pre-upload covers `Wan22Pipeline.diffuse` only. |

## Roadmap

See [ROADMAP.md](ROADMAP.md).

## Contributing

Before you work on a new feature, bug fix, or model in `vllm-omni-torchtpu`:

1. Open an issue in this repository first to propose the change.
2. Wait for a repository maintainer to confirm the scope on the issue before
   starting work (standalone `CODEOWNERS` and `CONTRIBUTING.md` policies are
   pending post-split setup).
3. Link the issue in your pull request and run the local verification commands
   in [testing.md](testing.md).
