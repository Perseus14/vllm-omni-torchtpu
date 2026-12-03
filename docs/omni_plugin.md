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
| `VLLM_OMNI_WAN_VAE_JAX_WHOLE` | `0` | Enable the opt-in 8-rank whole-VAE Pallas Mosaic decoder for Wan2.2 720p decode on TPU. |
| `VLLM_OMNI_WAN_VAE_JAX_WHOLE_OPT` | `O1` | Scoped XLA optimization level for the whole-VAE `jax_op` (`O0`, `O1`, `O2`, or `O3`). |
| `VLLM_OMNI_WAN_VAE_JAX_WHOLE_VMEM_KIB` | `60416` | Scoped Mosaic VMEM limit in KiB (`>= 32768`) applied exclusively to the whole-VAE `jax_op`. |

`VLLM_OMNI_WAN_VAE_JAX_WHOLE=1` only takes effect when all of the following
hold; otherwise the stock decode runs and the reason is logged once per VAE:

- TPU v7x (the kernel's VMEM budget must fit the detected chip) and a
  `torch_tpu` wheel that provides `torch.tpu.pallas.get_pallas_mesh`.
- Exactly 8 ranks, with distributed VAE decode enabled
  (`vae_patch_parallel_size=8`) and VAE tiling on (`vae_use_tiling`), so decode
  goes through `tiled_decode` or `spatial_shard_decode`.
- One 1280x720 video per decode (latents `(1, 16, T, 90, 160)`), BF16, the
  canonical 16-channel Wan VAE decoder, no `on_chunk` callback, no
  `patch_size`, no pixel output policy.
- `8k+1` frames with `k >= 2` (17, 25, ..., 81). Only 81 frames has been
  validated on TPU.

The decoder weights are repacked once per VAE object into the kernel layout
and kept on the VAE for its lifetime (about 141 MiB per rank on top of the
original weights). The packed copy is not refreshed if the VAE's weights are
later changed in place (`load_state_dict`, `.to()`); build a new VAE object
instead.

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
