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
| `VLLM_OMNI_WAN_VAE_CONV_PAD` | `0` | On TPU, with autograd disabled, zero-pads the weights/bias of every `WanCausalConv3d` with `out_channels == 3` and `groups == 1` (the decoder `conv_out` of any `AutoencoderKLWan` with 3 output channels; not the 12-channel Wan2.2 TI2V-5B VAE) to 128 vector lanes and slices the result back to 3 channels. Applies to the non-sharded and tile-parallel decode paths only; spatial-shard decode (`WanDistCausalConv3d`) is unaffected. |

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
