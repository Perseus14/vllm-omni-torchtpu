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
"""Opt-in ring attention branch counter (``VLLM_OMNI_RING_BRANCH_STATS=1``).

Diagnostic only, default OFF. When ON, the Pallas ring attention ops return a
second, tiny int32 output per call (``ring_kernel.RING_BRANCH_STATS_FIELDS``):
whether the uniform fixed-m branch of the ``lax.cond`` ran, and how many heads
(and, under ``VLLM_OMNI_RING_PER_Q_BLOCK=1``, ``(head, Q-block)`` entries)
failed the fixed-m bound. The attention inputs and output are untouched.

The stats tensors stay on the device, unread, for the whole denoising loop.
They are read back once, when ``Wan22Pipeline.diffuse`` returns, and each
worker process then logs one line, ``RING_BRANCH_STATS_JSON=`` followed by a
compact JSON object. If ``VLLM_OMNI_RING_BRANCH_STATS_DIR`` names a directory,
the same line is also appended to ``<dir>/ring_branch_stats_pid<pid>.jsonl``
(one file per worker process, so long lines cannot interleave).

Every rank logs its own line. ``u`` (uniform branch) and ``fh`` (failing heads)
are identical on all ring ranks of one CFG lane because the bound uses
ring-global ``pmax`` norms; the two CFG lanes can differ. ``fe`` (failing
entries) is rank-local under per-Q-block and equals ``fh`` otherwise.

Step, expert and CFG branch come from wrapping ``record_denoise_step`` and
``predict_noise`` on ``Wan22Pipeline``; the block index is the call order
within one transformer forward. ``attribution`` in the line says whether every
forward saw exactly one call per transformer block.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from typing import Any

import torch
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ENV = "VLLM_OMNI_RING_BRANCH_STATS"
DIR_ENV = "VLLM_OMNI_RING_BRANCH_STATS_DIR"
LOG_PREFIX = "RING_BRANCH_STATS_JSON="
NUM_FIELDS = 5
_READ_CHUNK = 64
_PATCHED = "_tpu_ring_branch_stats_patched"

enabled = env_bool(ENV, False)


class _State:
    """Per-process recording state (the denoising loop is single-threaded)."""

    def __init__(self) -> None:
        self.req_seq = 0
        self.active = False
        self.step: int | None = None
        self.forward_idx = -1
        self.forwards: list[dict[str, Any]] = []
        self.acc: torch.Tensor | None = None
        self.calls_outside_request = 0
        self.uninstrumented = 0


_state = _State()


def reset() -> None:
    """Drops all recorded state (tests)."""
    global _state
    _state = _State()


def begin_request() -> None:
    _state.req_seq += 1
    _state.active = True
    _state.step = None
    _state.forward_idx = -1
    _state.forwards = []
    _state.acc = None
    _state.calls_outside_request = 0
    _state.uninstrumented = 0


def set_step(step_idx: int | None) -> None:
    if _state.active:
        _state.step = None if step_idx is None else int(step_idx)


def begin_forward(
    expert: str, cfg_branch: str | None, num_blocks: int | None = None
) -> None:
    if not _state.active:
        return
    _state.forward_idx += 1
    _state.forwards.append(
        {
            "step": _state.step,
            "expert": expert,
            "cfg": cfg_branch,
            "num_blocks": num_blocks,
            "n": 0,
            "stats": [],
        }
    )


def record(stats: torch.Tensor) -> None:
    """Keeps one call's device stats tensor until end_forward compacts it."""
    if not _state.active or not _state.forwards:
        _state.calls_outside_request += 1
        return
    fwd = _state.forwards[-1]
    fwd["stats"].append(stats)
    fwd["n"] += 1


def end_forward() -> None:
    """Compacts this forward's stats into one small device tensor (no host sync).

    Holding 1600 separate jax_op output tensors across 40 steps exhausts TPU
    HBM; compacting once per forward keeps a single <=32 KiB device buffer live.
    """
    if not _state.active or not _state.forwards:
        return
    fwd = _state.forwards[-1]
    tensors: list[torch.Tensor] = fwd["stats"]
    if not tensors:
        return
    fwd["stats"] = []
    step_buf = torch.cat([t.reshape(1, NUM_FIELDS) for t in tensors], dim=0)
    _state.acc = (
        step_buf if _state.acc is None else torch.cat([_state.acc, step_buf], dim=0)
    )
    if _state.acc.device.type == "tpu":
        from vllm_torchtpu.utils import synchronize_tensors

        synchronize_tensors(_state.acc, wait=False)


def record_uninstrumented() -> None:
    """Counts a ring attention call on an op that returns no stats."""
    _state.uninstrumented += 1


def _read(
    tensors: list[torch.Tensor], acc: torch.Tensor | None = None
) -> list[list[int]]:
    """Reads all stats tensors back with one host transfer."""
    parts: list[torch.Tensor] = []
    if acc is not None:
        parts.append(acc)
    for i in range(0, len(tensors), _READ_CHUNK):
        parts.append(
            torch.cat(
                [t.reshape(1, NUM_FIELDS) for t in tensors[i : i + _READ_CHUNK]], dim=0
            )
        )
    if not parts:
        return []
    merged = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    return merged.to("cpu").to(torch.int64).tolist()


def _ranks() -> dict[str, Any]:
    out: dict[str, Any] = {
        "rank": None,
        "world": None,
        "cfg_rank": None,
        "ring_rank": None,
    }
    try:
        if torch.distributed.is_initialized():
            out["rank"] = int(torch.distributed.get_rank())
            out["world"] = int(torch.distributed.get_world_size())
        from vllm_omni.diffusion.distributed import parallel_state as ps

        if ps.is_cfg_group_initialized():
            out["cfg_rank"] = int(ps.get_classifier_free_guidance_rank())
        if getattr(ps, "_SP", None) is not None:
            out["ring_rank"] = int(ps.get_sp_group().ring_rank)
    except Exception as exc:  # diagnostics must never fail a request
        out["rank_error"] = repr(exc)
    return out


def _mode() -> dict[str, int]:
    return {
        "fixed_m": int(env_bool("VLLM_OMNI_RING_FIXED_M", True)()),
        "uniform": int(env_bool("VLLM_OMNI_RING_UNIFORM", False)()),
        "dynamic_c": int(env_bool("VLLM_OMNI_RING_DYNAMIC_C", False)()),
        "per_q_block": int(env_bool("VLLM_OMNI_RING_PER_Q_BLOCK", False)()),
        "fused_prep": int(env_bool("VLLM_OMNI_RING_FUSED_PREP", False)()),
    }


def summarize(
    forwards: list[dict[str, Any]], rows: list[list[int]], *, per_q_block: bool
) -> dict[str, Any]:
    """Builds the per-request summary from per-forward metadata and stats rows."""
    summary: dict[str, Any] = {
        "forwards": len(forwards),
        "calls": len(rows),
        "uniform": 0,
        "fallback": 0,
        "num_heads": sorted({r[2] for r in rows}),
        "num_entries": sorted({r[4] for r in rows}),
    }
    by_expert: dict[str, dict[str, int]] = {}
    by_block: dict[str, list[int]] = {"calls": [], "fallback": [], "fail_heads": []}
    hist: Counter[int] = Counter()
    entry_hist: Counter[int] = Counter()
    per_step: list[dict[str, Any]] = []
    attribution = "ok"
    pos = 0
    for fwd in forwards:
        n = fwd.get("n", len(fwd["stats"]))
        chunk = rows[pos : pos + n]
        pos += n
        if fwd["step"] is None or (
            fwd["num_blocks"] is not None and n != fwd["num_blocks"]
        ):
            attribution = "incomplete"
        fallback = sum(1 for r in chunk if not r[0])
        exp = by_expert.setdefault(
            fwd["expert"],
            {"calls": 0, "fallback": 0, "fail_heads": 0, "fail_entries": 0},
        )
        exp["calls"] += n
        exp["fallback"] += fallback
        exp["fail_heads"] += sum(r[1] for r in chunk)
        exp["fail_entries"] += sum(r[3] for r in chunk)
        for block, r in enumerate(chunk):
            while len(by_block["calls"]) <= block:
                for values in by_block.values():
                    values.append(0)
            by_block["calls"][block] += 1
            by_block["fallback"][block] += 0 if r[0] else 1
            by_block["fail_heads"][block] += r[1]
            hist[r[1]] += 1
            entry_hist[r[3]] += 1
        entry: dict[str, Any] = {
            "step": fwd["step"],
            "expert": fwd["expert"],
            "cfg": fwd["cfg"],
            "calls": n,
            "fallback": fallback,
            "u": "".join("1" if r[0] else "0" for r in chunk),
            "fh": [r[1] for r in chunk],
        }
        if per_q_block:
            entry["fe"] = [r[3] for r in chunk]
        per_step.append(entry)
        summary["uniform"] += n - fallback
        summary["fallback"] += fallback
    summary["by_expert"] = by_expert
    summary["by_block"] = by_block
    summary["fail_heads_hist"] = {str(k): hist[k] for k in sorted(hist)}
    if per_q_block:
        summary["fail_entries_hist"] = {
            str(k): entry_hist[k] for k in sorted(entry_hist)
        }
    summary["per_step"] = per_step
    summary["attribution"] = attribution
    return summary


def end_request() -> str | None:
    """Reads the request's stats back once and logs the JSON line."""
    if not _state.active:
        return None
    _state.active = False
    forwards = _state.forwards
    acc = _state.acc
    _state.forwards = []
    _state.acc = None
    mode = _mode()
    line: dict[str, Any] = {"v": 1, "req_seq": _state.req_seq, **_ranks(), "mode": mode}
    try:
        rows = _read([t for fwd in forwards for t in fwd["stats"]], acc=acc)
        line.update(summarize(forwards, rows, per_q_block=bool(mode["per_q_block"])))
    except Exception as exc:  # diagnostics must never fail a request
        line["error"] = repr(exc)
    line["scope"] = {"u": "ring", "fh": "ring", "fe": "rank"}
    line["calls_outside_request"] = _state.calls_outside_request
    line["uninstrumented_ring_calls"] = _state.uninstrumented
    text = LOG_PREFIX + json.dumps(line, separators=(",", ":"))
    logger.info("%s", text)
    out_dir = os.environ.get(DIR_ENV)
    if out_dir:
        try:
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, f"ring_branch_stats_pid{os.getpid()}.jsonl")
            with open(path, "a", encoding="utf-8") as f:
                f.write(text[len(LOG_PREFIX) :] + "\n")
        except OSError as exc:
            logger.warning("Could not write ring branch stats to %s: %r", out_dir, exc)
    return text


def apply_ring_branch_stats_patch() -> bool:
    """Wraps ``Wan22Pipeline`` to attribute and flush ring branch stats."""
    if not enabled():
        return False
    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline

    if getattr(Wan22Pipeline.diffuse, _PATCHED, False):
        return False

    orig_diffuse = Wan22Pipeline.diffuse
    orig_record_step = Wan22Pipeline.record_denoise_step
    orig_predict_noise = Wan22Pipeline.predict_noise

    def _diffuse(self: Any, *args: Any, **kwargs: Any) -> Any:
        begin_request()
        try:
            return orig_diffuse(self, *args, **kwargs)
        finally:
            end_request()

    def _record_denoise_step(
        self: Any, step_idx: int | None, *args: Any, **kwargs: Any
    ) -> Any:
        set_step(step_idx)
        return orig_record_step(self, step_idx, *args, **kwargs)

    def _predict_noise(self: Any, current_model: Any = None, **kwargs: Any) -> Any:
        low = getattr(self, "transformer_2", None)
        model = current_model if current_model is not None else self.transformer
        blocks = getattr(model, "blocks", None)
        begin_forward(
            "low" if low is not None and model is low else "high",
            getattr(getattr(self, "transformer", None), "cfg_branch", None),
            len(blocks) if blocks is not None else None,
        )
        try:
            return orig_predict_noise(self, current_model=current_model, **kwargs)
        finally:
            end_forward()

    setattr(_diffuse, _PATCHED, True)
    Wan22Pipeline.diffuse = _diffuse
    Wan22Pipeline.record_denoise_step = _record_denoise_step
    Wan22Pipeline.predict_noise = _predict_noise
    logger.info("Applied TPU patch: ring attention branch stats (%s=1).", ENV)
    return True
