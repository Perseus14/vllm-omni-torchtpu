# Omni (vLLM-Omni on TPU)

This package is the TPU platform plugin for
[vLLM-Omni](https://github.com/vllm-project/vllm-omni). vLLM-Omni loads it
through the `vllm_omni.platform_plugins` entry point `torchtpu_omni`
(`vllm_omni_torchtpu:register_omni_tpu_platform`), which returns
`vllm_omni_torchtpu.platform.OmniTpuPlatform` when TPU chips are present.
Model code comes from vLLM-Omni; TPU fixes are applied as runtime patches.

## Environment Variables

Opt-in performance patches (all default OFF):

| Variable | Default | Description |
| --- | --- | --- |
| `VLLM_OMNI_WAN_VAE_JAX_WHOLE` | `0` | Enable the opt-in 8-rank whole-VAE Pallas Mosaic decoder for Wan2.2 720p decode on TPU. |
| `VLLM_OMNI_WAN_VAE_JAX_WHOLE_OPT` | `O1` | Scoped XLA optimization level for the whole-VAE `jax_op` (`O0`, `O1`, `O2`, or `O3`). |
| `VLLM_OMNI_WAN_VAE_JAX_WHOLE_VMEM_KIB` | `60416` | Scoped Mosaic VMEM limit in KiB (`>= 32768`) applied exclusively to the whole-VAE `jax_op`. |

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
