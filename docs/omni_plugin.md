# Omni (vLLM-Omni on TPU)

This package is the TPU platform plugin for
[vLLM-Omni](https://github.com/vllm-project/vllm-omni). vLLM-Omni loads it
through the `vllm_omni.platform_plugins` entry point `torchtpu_omni`
(`vllm_omni_torchtpu:register_omni_tpu_platform`), which returns
`vllm_omni_torchtpu.platform.OmniTpuPlatform` when TPU chips are present.
It also registers the `vllm_omni.general_plugins` entry point `torchtpu_omni`
(`vllm_omni_torchtpu:register_omni_general_plugins`), which vLLM-Omni runs in
every process. On TPU, that hook applies the patches that must be in place
before a diffusion engine starts.
vLLM's own platform (`TpuPlatform`) comes from `vllm-torchtpu-core`'s
`torchtpu` entry point in `vllm.platform_plugins`; this package registers no
vLLM platform plugin, so a `VLLM_PLUGINS` allowlist must name both `torchtpu`
and `torchtpu_omni` (see [installation.md](installation.md#vllm_plugins-setting)).
Model code comes from vLLM-Omni; TPU fixes are applied as runtime patches.

## Environment variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VLLM_OMNI_COMPILE` | `"0"` | Selects the opt-in DiT `torch.compile` mode for the `torch_tpu` `"tpu"` backend (`dynamic=False`). `"0"` keeps the DiT eager. `"regional"` compiles each repeated transformer block (and wraps blocks of allow-listed DiTs — FLUX, FLUX.2, Qwen-Image, Wan — as `torch_tpu` SPMD-safe regions so sequence-parallel collectives stay inside the compiled program), and `"full"` compiles the whole DiT (case-insensitive). In `"regional"` mode the plugin has the sequence-parallel split hook clone each shard once per forward (`clone_shard`), so every rank feeds the compiled blocks tensors with the same strides and storage offset 0 and runs the same block programs. With compile on, Dynamo's `recompile_limit` is raised to 64 (one compile per prompt length). Requires Omni `enforce_eager=False`. Pipelines that define their own `setup_compile()` stay eager. Diffusion workers scope their compiled executables through `torch.compiler.config.cache_key_tag`. |
| `VLLM_OMNI_FAST_OUTPUT` | `0` | Applies to all diffusion pipelines. Copies large diffusion output tensors directly from TPU into POSIX shared memory (transferring `bfloat16` as borrowed `uint16` views) and uses a bit-exact fast path in `finalize_diffusion_media` for `BCTHW` `NORMALIZED_FLOAT` NumPy output. |
| `VLLM_OMNI_WAN_VAE_CONV_PAD` | `0` | On TPU, with autograd disabled, zero-pads the weights/bias of every `WanCausalConv3d` with `out_channels == 3` and `groups == 1` (the decoder `conv_out` of any `AutoencoderKLWan` with 3 output channels; not the 12-channel Wan2.2 TI2V-5B VAE) to 128 vector lanes and slices the result back to 3 channels. Applies to the non-sharded and tile-parallel decode paths only; spatial-shard decode (`WanDistCausalConv3d`) is unaffected. |
| `VLLM_OMNI_WAN_HOST_SCHEDULE` | `0` | Keeps Wan2.2 `FlowUniPCMultistepScheduler.timesteps` on CPU, precomputes per-step B(h) scalar coefficients into cached `storage_offset == 0` device vectors, pre-uploads per-step `Wan22Pipeline.diffuse` timesteps, and bypasses per-step timestep clones in `_wrap_fresh_timestep` when already fresh. Scheduler patch applies to T2V, I2V, TI2V, VACE and S2V UniPC (run on TPU for T2V-A14B only); pre-upload covers `Wan22Pipeline.diffuse` only. |
| `VLLM_OMNI_WAN_VAE_FAST_MERGE` | `0` | Replaces per-row/column Python loops in `DistributedAutoencoderKLWan.blend_v`/`blend_h` and `tile_merge` with vectorized blending and a single-graph JAX tile merge (`vllm_omni_torchtpu::vae_tile_merge_list`) on TPU; off TPU `tile_merge` stays the stock implementation. The vectorized `blend_v`/`blend_h` also serve `encode_tile_merge` and the non-distributed `tiled_encode`/`tiled_decode` of that class. Bit-exactness in `bfloat16` assumes power-of-two blend extents (e.g. the defaults 64, 32, 8). |
| `VLLM_OMNI_WAN_VAE_TILE_2X4` | `0` | Uses a `2x4` tile grid (8 tiles; 1 tile per rank at `pp_size == 8`) for 1280x720 Wan VAE decoding when `pp_size == 8`. This moves the tile seams, so the output is not bit-identical to the stock grid. Non-720p inputs, `pp_size != 8` and patchified VAEs (`patch_size` set) keep the stock grid. |

## Roadmap

See [ROADMAP.md](ROADMAP.md).

## Contributing

Before you work on a new feature, bug fix, or model in `vllm-omni-torchtpu`:

1. Open an issue in this repository first to propose the change.
2. Wait for a repository maintainer (see
   [`.github/CODEOWNERS`](../.github/CODEOWNERS)) to confirm the scope on the
   issue before starting work.
3. Link the issue in your pull request and run the local verification commands
   in [testing.md](testing.md).
