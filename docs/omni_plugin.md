# Omni (vLLM-Omni on TPU)

This package is the TPU platform plugin for
[vLLM-Omni](https://github.com/vllm-project/vllm-omni). vLLM-Omni loads it
through the `vllm_omni.platform_plugins` entry point `torchtpu_omni`
(`vllm_omni_torchtpu:register_omni_tpu_platform`), which returns
`vllm_omni_torchtpu.platform.OmniTpuPlatform` when TPU chips are present.
Model code comes from vLLM-Omni; TPU fixes are applied as runtime patches.

## Environment Variables

Opt-in runtime patches are controlled by `VLLM_OMNI_*` environment variables
(all default to OFF):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VLLM_OMNI_WAN_FAST_OUTPUT` | `0` | Applies to all diffusion pipelines, not only Wan. Copies large diffusion output tensors directly from TPU into POSIX shared memory (transferring `bfloat16` as borrowed `uint16` views) and uses a bit-exact fast path in `finalize_diffusion_media` for `BCTHW` `NORMALIZED_FLOAT` NumPy output. |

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
