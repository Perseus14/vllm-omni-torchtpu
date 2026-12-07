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
| `VLLM_OMNI_RING_KERNEL` | `True` | Enables the Pallas ICI-DMA diffusion ring attention kernel on TPU v7. Set this variable to `0` to fall back to the `ppermute` residual ring attention path. |
| `VLLM_OMNI_RING_FIXED_M` | `True` | Enables hybrid per-head fixed-m softmax in the Pallas ICI-DMA diffusion ring attention kernel. Set this variable to `0` to run online softmax on every head. |
| `VLLM_OMNI_RING_UNIFORM` | `False` | Enables the uniform all-fixed-m fast path in the Pallas ICI-DMA diffusion ring attention kernel (omitting the `m` VMEM scratch buffer and per-head online branch when all heads satisfy the fixed-m bound, falling back to hybrid via `lax.cond` otherwise). |
| `VLLM_OMNI_RING_DYNAMIC_C` | `False` | Computes sequence-length-aware fixed-m recenter and safety-bound constants (`get_fixed_m_constants`, assuming `max(\|V\|) <= 256.0`) instead of static defaults in the Pallas ICI-DMA diffusion ring attention kernel. |
| `VLLM_OMNI_RING_PER_Q_BLOCK` | `False` | Evaluates fixed-m eligibility and precomputed stabilizers `m_B` per `(head, Q-block)` using squared-norm bounds, sequence-aware two-sided constants (`get_fixed_m_constants`), and a runtime `max(V^2) <= 256^2` value guard (failing closed to online softmax when violated). |
| `VLLM_OMNI_RING_FUSED_PREP` | `False` | Fuses Wan self-attention Q/K RMSNorm, interleaved RoPE, head-major padding, Q score scaling, and local row-norm reductions into one Pallas kernel inside the ring attention `shard_map`. |
| `VLLM_OMNI_FAST_OUTPUT` | `0` | Applies to all diffusion pipelines. Copies large diffusion output tensors directly from TPU into POSIX shared memory (transferring `bfloat16` as borrowed `uint16` views) and uses a bit-exact fast path in `finalize_diffusion_media` for `BCTHW` `NORMALIZED_FLOAT` NumPy output. |
| `VLLM_OMNI_WAN_VAE_CONV_PAD` | `0` | On TPU, with autograd disabled, zero-pads the weights/bias of every `WanCausalConv3d` with `out_channels == 3` and `groups == 1` (the decoder `conv_out` of any `AutoencoderKLWan` with 3 output channels; not the 12-channel Wan2.2 TI2V-5B VAE) to 128 vector lanes and slices the result back to 3 channels. Applies to the non-sharded and tile-parallel decode paths only; spatial-shard decode (`WanDistCausalConv3d`) is unaffected. |
| `VLLM_OMNI_WAN_HOST_SCHEDULE` | `0` | Keeps Wan2.2 `FlowUniPCMultistepScheduler.timesteps` on CPU and precomputes per-step B(h) scalar coefficients into cached `storage_offset == 0` device vectors to eliminate per-step scalar syncs and `linalg.solve` overhead. Applies to the UniPC scheduler of the Wan2.2 T2V, I2V, TI2V, VACE and S2V pipelines; run on TPU for T2V-A14B only (the TI2V per-token timestep path has not been run on TPU). |
| `VLLM_OMNI_WAN_VAE_FAST_MERGE` | `0` | Replaces per-row/column Python loops in `DistributedAutoencoderKLWan.blend_v`/`blend_h` and `tile_merge` with vectorized blending and a single-graph JAX tile merge (`vllm_omni_torchtpu::vae_tile_merge_list`) on TPU; off TPU `tile_merge` stays the stock implementation. The vectorized `blend_v`/`blend_h` also serve `encode_tile_merge` and the non-distributed `tiled_encode`/`tiled_decode` of that class. Bit-exactness in `bfloat16` assumes power-of-two blend extents (e.g. the defaults 64, 32, 8). |
| `VLLM_OMNI_WAN_VAE_TILE_2X4` | `0` | Uses a `2x4` tile grid (8 tiles; 1 tile per rank at `pp_size == 8`) for 1280x720 Wan VAE decoding when `pp_size == 8`. This moves the tile seams, so the output is not bit-identical to the stock grid. Non-720p inputs, `pp_size != 8` and patchified VAEs (`patch_size` set) keep the stock grid. |
| `VLLM_OMNI_TPU_WAN_MK_FFN` | `0` | Enable the opt-in Wan2.2 Pallas FFN megakernel (`mouter_up` + rolling `W_dn`) on TPU v7x (skipped if detected chip VMEM < kernel budget). Output is **not** bit-identical to OFF because LN3, tanh-GELU, and `b_up` run in FP32 instead of BF16. With `REPLACE_WEIGHTS=0`, packed FFN weights are held alongside PyTorch weights (~11 GB extra HBM across 40 blocks x 2 experts). |
| `VLLM_OMNI_TPU_WAN_MK_FFN_MODE` | `mouter_up` | FFN megakernel mode (`mouter_up`). |
| `VLLM_OMNI_TPU_WAN_MK_FFN_NORM_1PASS` | `0` | Use single-pass FP32 variance in fused LN3 (`one_pass_norm`). |
| `VLLM_OMNI_TPU_WAN_MK_FFN_REPLACE_WEIGHTS` | `0` | Replace original PyTorch FFN weights with 0-element sentinels after first pack to avoid the ~11 GB extra HBM copy. Leaves the model unable to save (`state_dict()` emits empty weights), reload (`load_state_dict()` fails on shape), or merge LoRA in place (`add_()` raises); any fallback request (`S < 512`, TI2V, autograd) after the first large request raises `RuntimeError` mid-request (small requests before the first large request still work). |
| `VLLM_OMNI_TPU_WAN_MK_FFN_GELU` | `logistic` | FP32 tanh-GELU implementation (`logistic`, `tanh`, or `exp2`). |
| `VLLM_OMNI_TPU_WAN_MK_FFN_PREFETCH_W_DN` | auto (`1` for default tiles) | Enable peeled rolling 4D weight prefetch for `W_dn`. |
| `VLLM_OMNI_TPU_WAN_MK_FFN_VMEM_MIB` | `59` | Mosaic VMEM limit in MiB for the FFN megakernel. |
| `VLLM_OMNI_TPU_WAN_MK_FFN_LP` | `0` | Enable `XLA_TPU_FORCE_LP_LLO_SCHEDULER` for the FFN megakernel. |
| `VLLM_OMNI_TPU_WAN_MK_FFN_SNAKE_UP` | `1` | Enable snake traversal across output chunks in `W_up`. |
| `VLLM_OMNI_TPU_WAN_MK_FFN_F32_BIAS_UP` | `1` | Add `b_up` in FP32 before GELU. |
| `VLLM_OMNI_TPU_WAN_MK_FFN_{BM,BN,BK,WBUF,EP}_{UP,DN}`, `SUB_M_DN`, `SUB_N_DN`, `SUB_N_UP`, `NORM_ROWS` | v7x defaults | Tile and buffer sizes for `FfnNOuterV2Config`. |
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
