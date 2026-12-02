#!/usr/bin/env python3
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
"""Dependency guards for the prod stage of docker/Dockerfile.

Invoked during the prod Docker build from the bind-mounted build context (not
copied into the final image) to:
  1. Write pip/uv constraints pinning installed protected base packages to
     their current versions so uv refuses to move them at resolve time.
  2. Run `uv pip check --system` and fail on any incompatibility other than the
     single known base-image `vllm-torchtpu-core` 0.0.0 stamp line.
"""

from __future__ import annotations

import importlib.metadata
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

# Pre-installed base packages that the prod omni install must not move.
PROTECTED_PACKAGES = frozenset(
    {
        "torch",
        "vllm",
        "transformers",
        "diffusers",
        "accelerate",
        "tokenizers",
        "huggingface-hub",
        "safetensors",
        "vllm-torchtpu-core",
        "torch-tpu",
        "torchvision",
    }
)

_UV_CHECK_HEADER_RE = re.compile(
    r"^(?:Using Python .+|Checked \d+ packages? in .+|"
    r"All installed packages are compatible|"
    r"Found \d+ incompatibilit(?:y|ies))$"
)


def build_protected_constraints(
    packages: Iterable[str] = PROTECTED_PACKAGES,
    get_version: Callable[[str], str] = importlib.metadata.version,
) -> list[str]:
    """Build exact-version constraint lines for installed protected packages."""
    constraints: list[str] = []
    for name in sorted({canonicalize_name(pkg) for pkg in packages}):
        # Exclude vllm-torchtpu-core: the Dockerfile's --overrides already pins
        # it to the installed version, and a constraint alone cannot satisfy
        # omni's >=0.33.0 floor when a source-built base stamps 0.0.0.
        if name == "vllm-torchtpu-core":
            continue
        try:
            version = get_version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        constraints.append(f"{name}=={version}")
    return constraints


def write_protected_constraints(out_path: str | None = None) -> None:
    """Write protected-package constraints to ``out_path`` (or stdout if omitted)."""
    lines = build_protected_constraints()
    payload = "\n".join(lines) + ("\n" if lines else "")
    if out_path is None:
        sys.stdout.write(payload)
    else:
        Path(out_path).write_text(payload, encoding="utf-8")
        print(f"Wrote {len(lines)} protected-package constraints to {out_path}")


def _omni_core_requirement() -> str | None:
    """Return ``vllm-omni-torchtpu``'s ``vllm-torchtpu-core`` requirement string."""
    for raw in importlib.metadata.requires("vllm-omni-torchtpu") or []:
        req = Requirement(raw)
        if canonicalize_name(req.name) == "vllm-torchtpu-core":
            return f"{req.name}{req.specifier}"
    return None


def verify_uv_pip_check(
    output: str,
    returncode: int,
    core_req: str | None = None,
    core_version: str | None = None,
) -> None:
    """Fail if ``uv pip check`` reports anything beyond the known 0.0.0 core stamp."""
    if output:
        print(output.rstrip())
    if returncode == 0:
        return

    problems = [
        line.strip()
        for line in output.splitlines()
        if line.strip() and not _UV_CHECK_HEADER_RE.match(line.strip())
    ]

    allowed: str | None = None
    if core_version == "0.0.0" and core_req is not None:
        allowed = (
            f"The package `vllm-omni-torchtpu` requires `{core_req}`, "
            "but `0.0.0` is installed"
        )

    if allowed is not None and problems == [allowed]:
        print(
            "uv pip check: only the known base-image 0.0.0 core stamp "
            "incompatibility was reported; continuing."
        )
        return

    if not problems:
        sys.stdout.flush()
        sys.exit(
            f"ERROR: uv pip check failed with exit code {returncode} "
            "and no recognized incompatibility lines."
        )

    unexpected = [line for line in problems if line != allowed]
    sys.stdout.flush()
    sys.exit(
        "ERROR: uv pip check reported unexpected incompatibilities:\n"
        + "\n".join(f"  {line}" for line in (unexpected or problems))
    )


def run_uv_pip_check() -> None:
    """Run ``uv pip check --system`` and validate its output."""
    env = {**os.environ, "NO_COLOR": "1"}
    proc = subprocess.run(
        ["uv", "pip", "check", "--system"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        check=False,
    )
    core_version = importlib.metadata.version("vllm-torchtpu-core")
    core_req = _omni_core_requirement()
    verify_uv_pip_check(
        proc.stdout,
        proc.returncode,
        core_req=core_req,
        core_version=core_version,
    )


COMMANDS = {
    "protected-constraints": write_protected_constraints,
    "check-pip": run_uv_pip_check,
}


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("Usage: check_prod_deps.py <command> [args...]")
    cmd = sys.argv[1]
    if cmd not in COMMANDS:
        sys.exit(f"ERROR: unknown command '{cmd}'.")
    COMMANDS[cmd](*sys.argv[2:])


if __name__ == "__main__":
    main()
