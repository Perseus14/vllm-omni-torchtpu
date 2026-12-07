# Installation

Maintainers adapted this guide from the omni installation sections of
[`vllm-project/vllm-torchtpu`](https://github.com/vllm-project/vllm-torchtpu).
In `vllm-torchtpu`, users enabled omni support with `--extra omni`. In
`vllm-omni-torchtpu`, `vllm-omni==0.34.0` and the CPU `torchaudio==2.11.0`
pin are base dependencies, so a plain `uv pip install -e .` covers it.

## Python 3.12 Virtual Environment

`vllm-omni-torchtpu` requires Python 3.12 (`>=3.12,<3.13`) because TPU runtime
wheels target `cp312` only. Clone the repository, create a virtual environment
in the repository root with `uv` (`>= 0.6`), install the prebuilt
`vllm-torchtpu==0.34.0` wheel, and then install this repository with the `test`
group:

```bash
git clone https://github.com/vllm-project/vllm-omni-torchtpu.git
cd vllm-omni-torchtpu
uv venv --python 3.12
source .venv/bin/activate

uv pip install --torch-backend cpu "vllm-torchtpu==0.34.0"
uv pip install --torch-backend cpu -e . --group test

export VLLM_PLUGINS=torchtpu,torchtpu_omni,torchtpu_layers,vllm_omni_register_models
```

The base dependency floor is the released `vllm-torchtpu-core>=0.34.0`, so this
resolves from PyPI without any version override. `0.34.0` is the first core
release with `TPUWorker.model_runner_cls`, which `TPUARWorker` (the
autoregressive worker for Qwen3-Omni stages) relies on.

## Building `vllm` from Source

If you prefer to build `vllm` from source in one step instead of using the
prebuilt `vllm-torchtpu==0.34.0` wheel, pass `VLLM_TARGET_DEVICE=empty` and
`--group vllm`, which builds the `vllm` tag pinned in `pyproject.toml`:

```bash
VLLM_TARGET_DEVICE=empty \
  uv pip install --torch-backend cpu \
  -e . --group vllm --group test
```

## `VLLM_PLUGINS` Setting

`vllm-torchtpu-core>=0.34.0` registers only `torchtpu` (in
`vllm.platform_plugins`), and `vllm-omni-torchtpu` registers only
`torchtpu_omni` (in `vllm_omni.platform_plugins` and
`vllm_omni.general_plugins`). An allowlist must therefore name both:

```bash
export VLLM_PLUGINS=torchtpu,torchtpu_omni,torchtpu_layers,vllm_omni_register_models
```

Leaving `VLLM_PLUGINS` unset also works, because every plugin then loads. An
allowlist without `torchtpu` is not supported. vLLM then falls back to its
builtin TPU platform, which needs `tpu_inference` and fails to import without
it. See the [top-level README](../README.md#required-vllm_plugins-setting) for
details on how both plugin loaders filter entry points, and see
[testing.md](testing.md) to verify your installation.
