# Supported Models & Features

This page lists the models and features that `vllm-omni-torchtpu` validates on
TPU and how each one is tested. It covers the image and video diffusion models
(FLUX, Qwen-Image, Wan, LTX-2) validated on TPU v7x.

## Validation Levels

| Level | Meaning |
| :--- | :--- |
| PR CI | Runs on every pull request on a single-chip TPU v7x slice (`Unit Tests - Omni (PR)`, `pytest -m 'not nightly'`). |
| Nightly | Covered by a `@pytest.mark.nightly` test on the full checkpoint. The PR lane skips these; the nightly single-chip lane (`Unit Tests - Omni (Nightly)`, `pytest -m 'not multichip'`) runs them together with the PR CI tests. |
| Multichip | Runs in the nightly multichip lane on a TPU v7x `2x2x1` slice (`Unit Tests - Omni Multichip (Nightly)`, `pytest -m 'multichip'`) and checks multi-device output against a golden or single-device reference. |
| Recipe | Has a `vllm serve --omni` recipe in [v7x_recipes.md](v7x_recipes.md). CI does not run the recipe commands directly. |

The lanes are defined in
[`.buildkite/pipeline.yml`](../.buildkite/pipeline.yml); see
[testing.md](testing.md) to run them locally.

## Validated Models

### Text-to-image

| Model | Validation | Test | Recipe |
| :--- | :--- | :--- | :--- |
| `black-forest-labs/FLUX.1-dev` | Nightly, Multichip | [`test_flux_nightly.py`](../tests/models/flux/test_flux_nightly.py), [`test_flux_multirank.py`](../tests/models/flux/test_flux_multirank.py) | [FLUX.1-dev](v7x_recipes.md#black-forest-labsflux1-dev-1-device-tp8-cfg2-tp4) |
| `black-forest-labs/FLUX.1-schnell` | PR CI, Nightly | [`test_flux_pr.py`](../tests/models/flux/test_flux_pr.py), [`test_flux_nightly.py`](../tests/models/flux/test_flux_nightly.py) | [FLUX.1-dev recipe](v7x_recipes.md#black-forest-labsflux1-dev-1-device-tp8-cfg2-tp4) (same flags) |
| `black-forest-labs/FLUX.2-klein-4B` | Nightly | [`test_flux_nightly.py`](../tests/models/flux/test_flux_nightly.py) | [FLUX.2-klein-4B](v7x_recipes.md#black-forest-labsflux2-klein-4b-1-device) |
| `Qwen/Qwen-Image` | Nightly | [`test_qwen_image_nightly.py`](../tests/models/qwen_image/test_qwen_image_nightly.py) | [Qwen-Image](v7x_recipes.md#qwenqwen-image-1-device) |

### Image editing

| Model | Validation | Test | Recipe |
| :--- | :--- | :--- | :--- |
| `Qwen/Qwen-Image-Edit` | PR CI, Nightly | [`test_qwen_image_edit_pr.py`](../tests/models/qwen_image/test_qwen_image_edit_pr.py), [`test_qwen_image_nightly.py`](../tests/models/qwen_image/test_qwen_image_nightly.py) | [Qwen-Image recipe](v7x_recipes.md#qwenqwen-image-1-device) (same flags) |
| `Qwen/Qwen-Image-Edit-2511` | Nightly | [`test_qwen_image_nightly.py`](../tests/models/qwen_image/test_qwen_image_nightly.py) | [Qwen-Image-Edit-2511](v7x_recipes.md#qwenqwen-image-edit-2511-cfg2-ulysses4) |

### Text-to-video

| Model | Validation | Test | Recipe |
| :--- | :--- | :--- | :--- |
| `Lightricks/LTX-2` (video with audio) | Nightly, Multichip | [`test_ltx2_nightly.py`](../tests/models/ltx2/test_ltx2_nightly.py) | [LTX-2](v7x_recipes.md#lightricksltx-2-cfg2-ulysses4) |
| `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | PR CI, Multichip | [`test_wan_pr.py`](../tests/models/wan/test_wan_pr.py), [`test_wan_multirank.py`](../tests/models/wan/test_wan_multirank.py) | |
| `Wan-AI/Wan2.1-T2V-14B-Diffusers` | Nightly, Multichip | [`test_wan_nightly.py`](../tests/models/wan/test_wan_nightly.py), [`test_wan_multirank.py`](../tests/models/wan/test_wan_multirank.py) | |

### Image-to-video

| Model | Validation | Test | Recipe |
| :--- | :--- | :--- | :--- |
| `Wan-AI/Wan2.1-I2V-14B-480P-Diffusers` | Nightly | [`test_wan_nightly.py`](../tests/models/wan/test_wan_nightly.py) | |
| `Wan-AI/Wan2.1-I2V-14B-720P-Diffusers` | Nightly | [`test_wan_nightly.py`](../tests/models/wan/test_wan_nightly.py) | |
| `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | Nightly | [`test_wan_nightly.py`](../tests/models/wan/test_wan_nightly.py) | [Wan2.2-I2V-A14B](v7x_recipes.md#wan-aiwan22-i2v-a14b-diffusers-cfg2-ulysses4) |
| `Wan-AI/Wan2.2-TI2V-5B-Diffusers` (text-image-to-video) | Nightly | [`test_wan_nightly.py`](../tests/models/wan/test_wan_nightly.py) | |

### Reference-conditioned video (VACE)

| Model | Validation | Test | Recipe |
| :--- | :--- | :--- | :--- |
| `Wan-AI/Wan2.1-VACE-1.3B-diffusers` | Nightly | [`test_wan_nightly.py`](../tests/models/wan/test_wan_nightly.py) | |

## Feature Support

| Feature | How to enable | Validated with |
| :--- | :--- | :--- |
| Pallas flash attention for diffusion transformers | Default (`TPU_FLASH_ATTN`). `--diffusion-attention-backend TORCH_SDPA` selects the PyTorch SDPA fallback; masked, causal, or non-bf16 calls fall back to SDPA automatically. | [`test_diffusion_flash_attention.py`](../tests/kernels/test_diffusion_flash_attention.py) and every model test above |
| Fused q/k RMSNorm + RoPE Pallas kernel for Wan | Automatic for bf16 Wan self-attention with equal q/kv heads and `head_dim` divisible by 128 | [`test_wan_qk_norm_rope.py`](../tests/kernels/test_wan_qk_norm_rope.py), Wan model tests |
| Opt-in DiT `torch.compile` | `VLLM_OMNI_COMPILE=regional` or `full` (default `0`, eager); requires `enforce_eager=False`. Regional mode wraps FLUX, FLUX.2, Qwen-Image, and Wan blocks as SPMD-safe regions. LTX-2 compiles one block shared by all its transformer blocks in both modes. The LTX-2 recipe runs eager (`--enforce-eager`). See [omni_plugin.md](omni_plugin.md#environment-variables). | CPU unit tests of the compile gate and SPMD-safe wrapping ([`test_dit_compile.py`](../tests/test_dit_compile.py), [`test_dit_compile_prompt_length.py`](../tests/test_dit_compile_prompt_length.py), [`test_dit_compile_graph_breaks.py`](../tests/test_dit_compile_graph_breaks.py)). LTX-2 also has a nightly golden test with `VLLM_OMNI_COMPILE=regional` ([`test_ltx2_nightly.py`](../tests/models/ltx2/test_ltx2_nightly.py)); the other model tests above run eager. |
| [Tensor parallelism](parallelism.md) | `--tensor-parallel-size N` | FLUX.1-dev, Wan2.1-T2V-1.3B (Multichip) |
| [CFG parallelism](parallelism.md) | `--cfg-parallel-size N` | FLUX.1-dev, Wan2.1-T2V, LTX-2 (Multichip) |
| [Ulysses sequence parallelism](parallelism.md) | `--ulysses-degree N` (or `--usp N`) | Wan2.1-T2V, LTX-2 (Multichip) |
| [Ring attention](parallelism.md) (Pallas kernel) | `--ring-degree N` | Wan2.1-T2V (Multichip) |

## See Also

- [parallelism.md](parallelism.md): parallelism dimensions and validated
  layouts.
- [v7x_recipes.md](v7x_recipes.md): `vllm serve --omni` recipes for TPU v7x.
- [testing.md](testing.md): running the PR, nightly, and multichip lanes.
- [ROADMAP.md](ROADMAP.md): planned models and features.
