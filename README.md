# vllm-omni-torchtpu

**This repository is in migration from [vllm-project/vllm-torchtpu](https://github.com/vllm-project/vllm-torchtpu). During the migration, please continue to use [vllm-torchtpu](https://github.com/vllm-project/vllm-torchtpu).**

`vllm-omni-torchtpu` (`vllm_omni_torchtpu`) is the Google Cloud TPU platform
plugin for [vLLM-Omni](https://github.com/vllm-project/vllm-omni). Maintainers
extracted this repository from
[`vllm-project/vllm-torchtpu`](https://github.com/vllm-project/vllm-torchtpu)
and preserved the commit history with `Upstream-commit` trailers.

This package provides `OmniTpuPlatform`, TPU diffusion attention backends, RoPE
helpers, multimodal autoregressive workers, and runtime model patches. The
diffusion-attention Pallas kernels now live in this package
(`vllm_omni_torchtpu.kernels.diffusion_attention`), while `TpuPlatform` and the
other core TPU kernels stay in `vllm-torchtpu-core`. See the
[plugin overview](docs/omni_plugin.md), [installation guide](docs/installation.md),
[testing guide](docs/testing.md), [v7x serving recipes](docs/v7x_recipes.md),
and [roadmap](docs/ROADMAP.md) for details.

## Quickstart (Python 3.12)

Clone the repository, create a Python 3.12 virtual environment with `uv`
(`>= 0.6`), install the prebuilt `vllm-torchtpu==0.34.0` runtime and this
repository, and set the `VLLM_PLUGINS` allowlist:

```bash
git clone https://github.com/vllm-project/vllm-omni-torchtpu.git
cd vllm-omni-torchtpu
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend cpu "vllm-torchtpu==0.34.0"
uv pip install --torch-backend cpu -e .
export VLLM_PLUGINS=torchtpu,torchtpu_omni,torchtpu_layers,vllm_omni_register_models
```

See the [installation guide](docs/installation.md) for the `test` group and
building `vllm` from source.

## Required `VLLM_PLUGINS` Setting

`vllm-torchtpu-core>=0.34.0` registers `torchtpu` only in
`vllm.platform_plugins` (vLLM's `TpuPlatform`). `vllm-omni-torchtpu` registers
`torchtpu_omni` in `vllm_omni.platform_plugins` (`OmniTpuPlatform`) and in
`vllm_omni.general_plugins` (the pre-engine Omni patches), and no vLLM platform
plugin. Both vLLM and vLLM-Omni filter every plugin group by entry-point name
through `VLLM_PLUGINS`, so an allowlist must name both `torchtpu` and
`torchtpu_omni`:

```bash
export VLLM_PLUGINS=torchtpu,torchtpu_omni,torchtpu_layers,vllm_omni_register_models
```

Leaving `VLLM_PLUGINS` unset also works: every plugin loads. The Docker images
and CI set the allowlist above so the plugin set stays fixed. An allowlist
without `torchtpu`, such as the older
`torchtpu_omni,torchtpu_layers,vllm_omni_register_models`, is not supported.
vLLM then falls back to its builtin TPU platform, which needs `tpu_inference`
and fails to import without it.

## Running CPU Checks

`tests/conftest.py` sets the `VLLM_PLUGINS` default automatically before
`pytest` imports `vllm`. On a CPU host without TPU devices, install the `test`
group, run the packaging entry-point test, and verify full test collection:

```bash
uv pip install --torch-backend cpu -e . --group test
pytest tests/test_packaging.py
pytest tests --collect-only -q
```

Model and worker tests in `tests/` synchronize the TPU accelerator during
fixture setup and require a TPU host to execute.
