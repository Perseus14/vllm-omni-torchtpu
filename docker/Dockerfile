# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Omni image for vllm-omni-torchtpu, layered on the upstream vllm-torchtpu
# developer image. Docker Hub publishes a dated per-commit tag for every
# nightly (`nightly-<date>-<vllm-torchtpu commit>-<vllm tag>`); the default
# pins one by digest so CI builds stay reproducible.
# Release tags such as `v0.34.0` are the slimmer `prod` variant without the
# test tooling (bktec, buildkite-agent, gcloud) the TPU pipeline needs, so
# override `BASE_IMAGE` (setup_docker_env.sh reads it from the environment)
# only with another `nightly-*` developer image.
#
# Build from the repository root:
#   DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile --target omni -t vllm-omni-torchtpu:dev .
#
# Stages (docker/build_image.sh --target <stage> wraps the build args):
#   omni  CI image (.buildkite/scripts/setup_docker_env.sh): the base image's
#         vllm-torchtpu-core, test tools, this repository installed editable.
#   dev   the omni stage on an unpinned dev base (vllm/vllm-torchtpu:nightly),
#         with CORE_COMMIT and VLLM_COMMIT_HASH empty, so it keeps the base
#         image's vllm-torchtpu-core and vLLM. Published to Docker Hub as
#         vllm/vllm-omni-torchtpu:nightly.
#   prod  vllm-omni-torchtpu installed as a regular package on a vllm-torchtpu
#         release image (PROD_BASE_IMAGE, vllm/vllm-torchtpu:vX.Y.Z), without
#         test tooling. Published to Docker Hub as vllm/vllm-omni-torchtpu:vX.Y.Z.
ARG BASE_IMAGE=vllm/vllm-torchtpu:nightly-20261204-08cbd64-v0.34.0@sha256:6d7318d7957dbf6ce8bdb63545531f67e928fb207d952df2466472fea40d114d
ARG PROD_BASE_IMAGE=vllm/vllm-torchtpu:latest
FROM ${BASE_IMAGE} AS omni

# vllm-omni depends on opencv-python (not -headless), whose cv2 links libGL and
# glib; without them multi-rank diffusion workers crash at startup.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/vllm-omni-torchtpu

# By default (CORE_COMMIT empty) every stage keeps the base image's own
# editable vllm-torchtpu-core; the `--overrides` pin below keeps the omni
# install from moving it even if it is stamped 0.0.0.
# Optional override (docker/build_image.sh --core-commit): reinstall
# vllm-torchtpu-core at that upstream commit (`--no-deps` preserves all
# pre-installed base runtime pins). The upstream `dev` image installs core
# editable from `/workspace/vllm-torchtpu`, so remove that tree first to
# prevent an older checkout from shadowing the reinstalled package.
# CORE_VERSION (--core-version), if set, stamps the git build's version.
ARG CORE_COMMIT=""
ARG CORE_VERSION=""
RUN if [ -n "${CORE_COMMIT}" ]; then \
      rm -rf /workspace/vllm-torchtpu && \
      if [ -n "${CORE_VERSION}" ]; then \
        export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_TORCHTPU_CORE="${CORE_VERSION}"; \
      fi && \
      uv pip install --system --no-cache --no-deps --reinstall-package vllm-torchtpu-core \
        "vllm-torchtpu-core @ git+https://github.com/vllm-project/vllm-torchtpu.git@${CORE_COMMIT}"; \
    fi

# Pre-install omni and test dependencies before copying the full tree so edits
# under src/ or tests/ reuse this layer. The base image already ships vLLM, and
# nothing in this package's dependencies requires `vllm`, so a plain install
# leaves the base image's vLLM untouched. When `VLLM_COMMIT_HASH` is set (CI
# always passes it), the `vllm` group is added at that commit so vLLM's
# dependency pins constrain the resolution and a different commit is rebuilt
# from source (`VLLM_TARGET_DEVICE=empty` comes from the base image).
COPY pyproject.toml README.md LICENSE ./
ARG VLLM_COMMIT_HASH=""
RUN if [ -n "$VLLM_COMMIT_HASH" ]; then \
      sed -i -E "s|(git\+https://github\.com/vllm-project/vllm\.git@)[a-zA-Z0-9.-]+|\1${VLLM_COMMIT_HASH}|g" pyproject.toml; \
    fi

RUN --mount=type=cache,target=/root/.cache/uv \
    set -eu && \
    core="$(python3 -c 'import importlib.metadata as m; print(m.version("vllm-torchtpu-core"))')" && \
    echo "vllm-torchtpu-core==${core}" > /tmp/core-override.txt && \
    set -- --overrides /tmp/core-override.txt && \
    if [ -n "${VLLM_COMMIT_HASH:-}" ]; then set -- "$@" --group vllm; fi && \
    uv pip install --system \
      -r pyproject.toml \
      --group test \
      "$@" && \
    rm /tmp/core-override.txt

COPY . .
RUN if [ -n "$VLLM_COMMIT_HASH" ]; then \
      sed -i -E "s|(git\+https://github\.com/vllm-project/vllm\.git@)[a-zA-Z0-9.-]+|\1${VLLM_COMMIT_HASH}|g" pyproject.toml; \
    fi

RUN --mount=type=cache,target=/root/.cache/uv \
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_OMNI_TORCHTPU=0.0.0 \
    uv pip install --system --no-deps -e . && \
    git config --global --add safe.directory /workspace/vllm-omni-torchtpu

# Select core's vLLM platform (torchtpu), this package's Omni platform and
# general plugin (torchtpu_omni), core's custom layers and vllm-omni model
# registration.
ENV VLLM_PLUGINS=torchtpu,torchtpu_omni,torchtpu_layers,vllm_omni_register_models
ENV PYTHONPATH="/workspace/vllm-omni-torchtpu/src:/workspace/vllm-omni-torchtpu"
CMD ["/bin/bash"]


# Developer image: the omni stage, built by docker/build_image.sh --target dev
# on an unpinned vllm-torchtpu dev image (nightly), and published to Docker Hub
# as vllm/vllm-omni-torchtpu:nightly by .buildkite/scripts/publish_nightly_images.sh.
# Keeps the base image's editable core tree at /workspace/vllm-torchtpu on
# PYTHONPATH alongside this repository.
FROM omni AS dev
ENV PYTHONPATH="/workspace/vllm-omni-torchtpu/src:/workspace/vllm-omni-torchtpu:/workspace/vllm-torchtpu/src:/workspace/vllm-torchtpu"


# Production image: vllm-omni-torchtpu installed as a regular (non-editable)
# package on a vllm-torchtpu release image, without the test tooling (bktec,
# buildkite-agent, gcloud, pytest) of the omni and dev images. The release
# pipeline (.buildkite/release/) builds it from the release checkout before the
# wheel is on PyPI, stages it in GAR, and after approval copies it by digest to
# Docker Hub as vllm/vllm-omni-torchtpu:vX.Y.Z.
FROM ${PROD_BASE_IMAGE} AS prod

# vllm-omni depends on opencv-python (not -headless), whose cv2 links libGL and
# glib; without them multi-rank diffusion workers crash at startup.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

# Take torch, torchvision and torchaudio from the PyTorch CPU index (also set
# by the vllm-torchtpu base, and by [tool.uv.sources]): the PyPI torchaudio is
# a CUDA build that fails to load libcudart, which breaks every vLLM import.
ENV UV_TORCH_BACKEND=cpu

# The base image's vllm-torchtpu-core (the release this image pairs with) and
# vLLM stay as they are: the override pins core to whatever version the base
# reports (its source build may stamp 0.0.0, below the >=0.34.0 floor), while
# the other protected base packages are pinned to their installed versions as
# constraints so uv refuses to move them at resolve time. `uv pip check
# --system` verifies the final package set (allowing only the single known
# base-image 0.0.0 core stamp line). The package is built from a bind of the
# build context (writable for this step only), so no source tree is left in the
# image; the version check fails the build if the version stamp didn't apply.
ARG OMNI_VERSION=0.0.0
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,target=/tmp/vllm-omni-torchtpu,rw \
    cd /tmp/vllm-omni-torchtpu && \
    core="$(python3 -c 'import importlib.metadata as m; print(m.version("vllm-torchtpu-core"))')" && \
    echo "vllm-torchtpu-core==${core}" > /tmp/core-override.txt && \
    python3 docker/check_prod_deps.py protected-constraints /tmp/protected-constraints.txt && \
    uv pip install --system -r pyproject.toml \
      --overrides /tmp/core-override.txt \
      --constraints /tmp/protected-constraints.txt && \
    rm /tmp/core-override.txt /tmp/protected-constraints.txt && \
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_OMNI_TORCHTPU="${OMNI_VERSION}" \
    uv pip install --system --no-deps --reinstall-package vllm-omni-torchtpu . && \
    python3 -c "import importlib.metadata as m, sys; v = m.version('vllm-omni-torchtpu'); sys.exit(None if v == sys.argv[1] else f'vllm-omni-torchtpu {v} != {sys.argv[1]}')" "${OMNI_VERSION}" && \
    python3 docker/check_prod_deps.py check-pip

WORKDIR /workspace
# Select core's vLLM platform (torchtpu), this package's Omni platform and
# general plugin (torchtpu_omni), core's custom layers and vllm-omni model
# registration.
ENV VLLM_PLUGINS=torchtpu,torchtpu_omni,torchtpu_layers,vllm_omni_register_models
CMD ["/bin/bash"]
