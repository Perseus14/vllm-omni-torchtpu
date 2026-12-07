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
| `VLLM_OMNI_WAN_VAE_FAST_MERGE` | `0` | Replaces per-row/column Python loops in `DistributedAutoencoderKLWan.blend_v`/`blend_h` and `tile_merge` with vectorized blending and a single-graph JAX tile merge (`vllm_omni_torchtpu::vae_tile_merge_list`) on TPU; off TPU `tile_merge` stays the stock implementation. The vectorized `blend_v`/`blend_h` also serve `encode_tile_merge` and the non-distributed `tiled_encode`/`tiled_decode` of that class. Bit-exactness in `bfloat16` assumes power-of-two blend extents (e.g. the defaults 64, 32, 8). |
| `VLLM_OMNI_WAN_VAE_TILE_2X4` | `0` | Uses a `2x4` tile grid (8 tiles; 1 tile per rank at `pp_size == 8`) for 1280x720 Wan VAE decoding when `pp_size == 8`. This moves the tile seams, so the output is not bit-identical to the stock grid. Non-720p inputs, `pp_size != 8` and patchified VAEs (`patch_size` set) keep the stock grid. |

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
