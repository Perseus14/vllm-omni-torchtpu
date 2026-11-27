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
"""Rebased ``torch.compile(backend="tpu")`` modes for Wan2.2 T2V on ``a1b935e``.

Opt-in via ``VLLM_OMNI_TPU_WAN_COMPILE_MODE`` (default off):
- ``shared``: Compile ONE ``WanTransformerBlock`` and share its XLA executable
  across all 40 blocks of both experts via ``stateless._reparametrize_module``.
- ``stride<K>`` (e.g. ``stride2``, ``stride4``, ``stride8``): Compile ``K``
  consecutive homogeneous blocks into one shared chunk executable so XLA can
  overlap collectives & matmuls across adjacent layers (5-20 chunks instead of
  40 or 1).
- ``full``: Compile the block stack as a single 40-block ``torch.compile`` graph.

Pre-resolves all ``a1b935e`` ``@run_once`` / ``@cache`` Pallas custom ops
outside TorchDynamo so compilation stays clean without editing peer tracks'
files (``rope.py``, ``ring_ulysses_bhsd.py``, ``wan_fused_cross_attn.py``).
"""

from __future__ import annotations

import contextlib
import functools
import os
from typing import Any

import torch
import torch.nn as nn
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

WAN_COMPILE_MODE_ENV = "VLLM_OMNI_TPU_WAN_COMPILE_MODE"
WAN_SHARED_COMPILE_LEGACY_ENV = "VLLM_OMNI_TPU_WAN_SHARED_BLOCK_COMPILE"
_PREWARMED_ATTR = "_tpu_wan_compile_ops_prewarmed"


def get_wan_compile_mode() -> str:
    raw = os.environ.get(WAN_COMPILE_MODE_ENV, "").strip().lower()
    if raw and raw not in ("0", "false", "off", "no"):
        return raw
    legacy = os.environ.get(WAN_SHARED_COMPILE_LEGACY_ENV, "0").strip().lower()
    if legacy in ("1", "true", "yes", "on"):
        return "shared"
    return "off"


def _parse_stride(mode: str) -> int | None:
    if not mode.startswith("stride"):
        return None
    suffix = mode[len("stride") :].lstrip("_-=")
    if not suffix.isdigit():
        raise ValueError(f"Invalid {WAN_COMPILE_MODE_ENV}={mode!r}")
    stride = int(suffix)
    if stride <= 0:
        raise ValueError(f"Compile stride must be positive, got {stride}")
    return stride


def _wrap_zero_arg_op_factory(mod: Any, attr: str) -> None:
    """Replace a ``@run_once`` custom-op factory with an already-materialized returner."""
    fn = getattr(mod, attr, None)
    if fn is None or getattr(fn, _PREWARMED_ATTR, False):
        return
    prewarmed = fn()

    def _cached_factory() -> Any:
        return prewarmed

    setattr(_cached_factory, _PREWARMED_ATTR, True)
    setattr(mod, attr, _cached_factory)


def _prewarm_wan_custom_ops_for_compile(pipeline: Any, all_blocks: list[Any]) -> None:
    """Materialize all Wan Pallas/XLA custom-op handles outside TorchDynamo."""
    from vllm_torchtpu.envs import env_bool

    from vllm_omni_torchtpu import patches
    from vllm_omni_torchtpu import ring_ulysses_bhsd as ring_mod
    from vllm_omni_torchtpu import rope as rope_mod
    from vllm_omni_torchtpu import wan_fused_cross_attn as xattn_mod

    for attr in (
        "_optimization_barrier_op",
        "_wan_exact_tanh_gelu_op",
        "_wan_adaln_op",
        "_wan_layernorm_op",
        "_wan_pin_dminor_op",
    ):
        with contextlib.suppress(Exception):
            _wrap_zero_arg_op_factory(patches, attr)

    # Pre-wrap norm1/2/3 and attn2.to_q ahead of Dynamo so blocks never mutate
    # module attributes lazily inside a traced torch.compile frame.
    if env_bool("VLLM_OMNI_TPU_WAN_FUSED_NORM_ADALN", False)():
        for blk in all_blocks:
            patches._wrap_wan_adaln_module(getattr(blk, "norm1", None), is_norm3=False)
            patches._wrap_wan_layernorm_module(getattr(blk, "norm2", None))
            patches._wrap_wan_adaln_module(getattr(blk, "norm3", None), is_norm3=True)

    # Pre-wrap attn2.to_q fusion fence so WanCrossAttention doesn't mutate it lazily.
    if env_bool("VLLM_OMNI_TPU_WAN_CROSS_ATTN_TO_Q_BARRIER", True)():
        for blk in all_blocks:
            attn2 = getattr(blk, "attn2", None)
            to_q = getattr(attn2, "to_q", None)
            if to_q is not None and not getattr(
                to_q.forward, patches._WAN_CROSS_ATTN_TO_Q_FENCED, False
            ):
                orig_to_q = to_q.forward
                barrier = patches._optimization_barrier_op()

                def _make_fenced_to_q(orig_fn: Any, b_op: Any) -> Any:
                    def _fenced_to_q(x: torch.Tensor, *qa: Any, **qkw: Any) -> Any:
                        if x.device.type == "tpu":
                            out = orig_fn(b_op(x), *qa, **qkw)
                            return (
                                (b_op(out[0]), *out[1:])
                                if isinstance(out, tuple)
                                else b_op(out)
                            )
                        return orig_fn(x, *qa, **qkw)

                    setattr(_fenced_to_q, patches._WAN_CROSS_ATTN_TO_Q_FENCED, True)
                    return _fenced_to_q

                to_q._tpu_orig_forward = orig_to_q
                to_q.forward = _make_fenced_to_q(orig_to_q, barrier)

    # Pre-materialize valid_local_len tensors outside Dynamo.
    orig_valid_len = getattr(rope_mod, "_get_valid_local_len_tensor", None)
    if orig_valid_len is not None and not getattr(orig_valid_len, _PREWARMED_ATTR, False):
        attn0 = getattr(all_blocks[0], "attn1", None)
        dev = next(all_blocks[0].parameters()).device
        pre_valid: dict[tuple[int, int], torch.Tensor] = {}
        if attn0 is not None and dev.type == "tpu":
            for s_loc in (18900, 18944):
                with contextlib.suppress(Exception):
                    pre_valid[(s_loc, id(dev))] = orig_valid_len(attn0, s_loc, dev)

        def _pre_valid_len(attn: Any, seq_local: int, device: torch.device) -> torch.Tensor:
            if torch.compiler.is_compiling():
                for (s, _), t in pre_valid.items():
                    if s == seq_local:
                        return t
            return orig_valid_len(attn, seq_local, device)

        setattr(_pre_valid_len, _PREWARMED_ATTR, True)
        rope_mod._get_valid_local_len_tensor = _pre_valid_len  # type: ignore[assignment]

    # Pre-warm @functools.cache op builders so TorchDynamo calls pure CustomOpDef.
    orig_qkv_stats = getattr(rope_mod, "_qkv_norm_rope_bhsd_stats_op", None)
    if orig_qkv_stats is not None and not getattr(orig_qkv_stats, _PREWARMED_ATTR, False):
        qkv_br = rope_mod._wan_qkv_stats_block_rows()
        op_t = orig_qkv_stats(qkv_br, prescaled=True)
        op_f = orig_qkv_stats(qkv_br, prescaled=False)

        def _pre_qkv_stats(block_rows: int = qkv_br, *, prescaled: bool = False) -> Any:
            if block_rows == qkv_br:
                return op_t if prescaled else op_f
            return orig_qkv_stats.__wrapped__(block_rows, prescaled=prescaled)

        setattr(_pre_qkv_stats, _PREWARMED_ATTR, True)
        rope_mod._qkv_norm_rope_bhsd_stats_op = _pre_qkv_stats  # type: ignore[assignment]

    orig_cross_op = getattr(xattn_mod, "_cross_attn_op", None)
    if orig_cross_op is not None and not getattr(orig_cross_op, _PREWARMED_ATTR, False):
        xop_t = orig_cross_op(kv_head_major=True)
        xop_f = orig_cross_op(kv_head_major=False)

        def _pre_cross_op(*, kv_head_major: bool = False) -> Any:
            return xop_t if kv_head_major else xop_f

        setattr(_pre_cross_op, _PREWARMED_ATTR, True)
        xattn_mod._cross_attn_op = _pre_cross_op  # type: ignore[assignment]

    # Pre-bind the ring+ulysses custom op lookup when running distributed Wan2.2.
    t_mod = getattr(pipeline, "transformer", None)
    blocks = getattr(t_mod, "blocks", None)
    orig_ring_op = getattr(ring_mod, "_ring_ulysses_attention_op", None)
    if (
        blocks
        and orig_ring_op is not None
        and not getattr(orig_ring_op, _PREWARMED_ATTR, False)
    ):
        attn1 = getattr(blocks[0], "attn1", None)
        ring_runner = getattr(getattr(attn1, "attn", None), "ring_runner", None)
        sp_group = getattr(ring_runner, "_sp_group", None)
        if attn1 is not None and sp_group is not None:
            ring_size = int(getattr(sp_group, "ring_world_size", 1))
            uly_size = int(getattr(sp_group, "ulysses_world_size", 1))
            world_size = (
                torch.distributed.get_world_size()
                if torch.distributed.is_initialized()
                else ring_size * uly_size
            )
            if ring_size > 1 and world_size % (ring_size * uly_size) == 0:
                outer_size = world_size // (ring_size * uly_size)
                heads = int(attn1.num_heads)
                head_dim = int(attn1.head_dim)
                pre_map: dict[tuple[Any, ...], Any] = {}
                for kv_len in (None, 37800):
                    for hm in (True, False):
                        for v_hm in (True, False):
                            for st in (True, False):
                                for ns in (True, False):
                                    for fn in (True, False):
                                        if fn and not ns:
                                            continue
                                        key = (
                                            outer_size,
                                            ring_size,
                                            uly_size,
                                            heads,
                                            head_dim,
                                            hm,
                                            True,
                                            kv_len,
                                            v_hm,
                                            uly_size > 1,
                                            st,
                                            ns,
                                            fn,
                                        )
                                        with contextlib.suppress(Exception):
                                            pre_map[key] = orig_ring_op(
                                                outer_size,
                                                ring_size,
                                                uly_size,
                                                heads,
                                                head_dim,
                                                hm,
                                                True,
                                                kv_len,
                                                v_head_major=v_hm,
                                                output_slice_a2a=uly_size > 1,
                                                has_precomputed_stats=st,
                                                native_uly_split=ns,
                                                fuse_final_norm=fn,
                                            )

                def _pre_ring_op(
                    o: int,
                    r: int,
                    u: int,
                    h: int,
                    d: int,
                    qk_hm: bool,
                    qk_ps: bool,
                    kv_seq_len: int | None,
                    v_head_major: bool = False,
                    output_slice_a2a: bool = False,
                    has_precomputed_stats: bool = False,
                    native_uly_split: bool = False,
                    fuse_final_norm: bool = False,
                ) -> Any:
                    k = (
                        o,
                        r,
                        u,
                        h,
                        d,
                        qk_hm,
                        qk_ps,
                        kv_seq_len,
                        v_head_major,
                        output_slice_a2a,
                        has_precomputed_stats,
                        native_uly_split,
                        fuse_final_norm,
                    )
                    if k in pre_map:
                        return pre_map[k]
                    return orig_ring_op(
                        o,
                        r,
                        u,
                        h,
                        d,
                        qk_hm,
                        qk_ps,
                        kv_seq_len,
                        v_head_major=v_head_major,
                        output_slice_a2a=output_slice_a2a,
                        has_precomputed_stats=has_precomputed_stats,
                        native_uly_split=native_uly_split,
                        fuse_final_norm=fuse_final_norm,
                    )

                setattr(_pre_ring_op, _PREWARMED_ATTR, True)
                ring_mod._ring_ulysses_attention_op = _pre_ring_op  # type: ignore[assignment]


@contextlib.contextmanager
def _suspend_cross_kv_cache():
    """Suspend ``wan_cross_kv_cache`` thread-local state around compiled blocks.

    ``shared`` and ``stride<K>`` reparametrize ``template_block`` across all 40
    layer weights, so ``id(template_block.attn2)`` would otherwise look up only
    layer 0's cached cross-attention K/V for every layer.
    """
    try:
        from vllm_omni_torchtpu import wan_cross_kv_cache as xkv_mod
    except ImportError:
        yield
        return
    state = getattr(xkv_mod, "_ACTIVE_STATE", None)
    prev = getattr(state, "current", None) if state is not None else None
    if state is None or prev is None:
        yield
        return
    state.current = None
    try:
        yield
    finally:
        state.current = prev


def _blocks_share_state_keys(blocks: list[Any], label: str) -> bool:
    """Return True when all blocks expose identical parameter and buffer keys."""
    if not blocks:
        return False
    tmpl = blocks[0]
    p_keys = {k for k, _ in tmpl.named_parameters()}
    b_keys = {k for k, _ in tmpl.named_buffers()}
    for idx, blk in enumerate(blocks[1:], start=1):
        if {k for k, _ in blk.named_parameters()} != p_keys or {
            k for k, _ in blk.named_buffers()
        } != b_keys:
            logger.warning(
                "Skipping %s compiled blocks: block %d state keys differ from block 0.",
                label,
                idx,
            )
            return False
    return True


def _detached_block_state(blk: Any) -> dict[str, torch.Tensor]:
    """Extract detached parameter/buffer dict for ``stateless._reparametrize_module``."""
    state: dict[str, torch.Tensor] = {}
    for k, p in blk.named_parameters():
        state[k] = p.detach()
    for k, b in blk.named_buffers():
        state[k] = b.detach()
    return state


def _install_wan_shared_block_compile(pipeline: Any) -> bool:
    """Compile ONE shared block and bind every expert block to it."""
    from torch.nn.utils import stateless

    transformers = [
        getattr(pipeline, attr, None)
        for attr in (getattr(pipeline, "_dit_modules", None) or ("transformer", "transformer_2"))
        if getattr(pipeline, attr, None) is not None
    ]
    if not transformers:
        return False

    all_blocks: list[Any] = []
    for t in transformers:
        blocks = list(getattr(t, "blocks", ()) or ())
        if not blocks:
            return False
        all_blocks.extend(blocks)

    if not _blocks_share_state_keys(all_blocks, "Wan2.2"):
        return False

    _prewarm_wan_custom_ops_for_compile(pipeline, all_blocks)

    template_block = all_blocks[0]
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    orig_forward = getattr(
        WanTransformerBlock,
        "_tpu_orig_fused_norm_adaln_forward",
        WanTransformerBlock.forward,
    )

    def _run_block_with_state(
        params_and_buffers: dict[str, torch.Tensor], *args: Any, **kwargs: Any
    ) -> Any:
        with stateless._reparametrize_module(template_block, params_and_buffers):
            return orig_forward(template_block, *args, **kwargs)

    compiled_fn = torch.compile(
        _run_block_with_state, backend="tpu", dynamic=False, fullgraph=False
    )
    for blk in all_blocks:
        state_tensors = _detached_block_state(blk)

        def _make_bound(pb: dict[str, torch.Tensor]) -> Any:
            @functools.wraps(orig_forward)
            def _bound(*args: Any, **kwargs: Any) -> Any:
                with _suspend_cross_kv_cache():
                    return compiled_fn(pb, *args, **kwargs)

            return _bound

        blk.forward = _make_bound(state_tensors)

    logger.info(
        "Applied TPU patch: %s=shared compiled WanTransformerBlock across %d blocks.",
        WAN_COMPILE_MODE_ENV,
        len(all_blocks),
    )
    return True


def _install_wan_chunked_block_compile(
    pipeline: Any, stride: int
) -> bool:
    """Compile groups of ``stride`` blocks per ``WanTransformer3DModel``."""
    from torch.nn.utils import stateless

    transformers = [
        getattr(pipeline, attr, None)
        for attr in (getattr(pipeline, "_dit_modules", None) or ("transformer", "transformer_2"))
        if getattr(pipeline, attr, None) is not None
    ]
    if not transformers:
        return False

    all_blocks: list[Any] = []
    for t in transformers:
        blocks = list(getattr(t, "blocks", ()) or ())
        if not blocks or len(blocks) % stride != 0:
            return False
        all_blocks.extend(blocks)

    if not _blocks_share_state_keys(all_blocks, "Wan2.2"):
        return False

    _prewarm_wan_custom_ops_for_compile(pipeline, all_blocks)

    template_chunk = nn.ModuleList(all_blocks[:stride])
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    orig_blk_forward = getattr(
        WanTransformerBlock,
        "_tpu_orig_fused_norm_adaln_forward",
        WanTransformerBlock.forward,
    )

    def _run_chunk_with_state(
        chunk_params: dict[str, torch.Tensor],
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        hidden_states_mask: torch.Tensor | None,
        vsa_dit_seq_shape: tuple[int, int, int] | None,
        preserve_vsa_all_blocks: bool,
    ) -> torch.Tensor:
        with stateless._reparametrize_module(template_chunk, chunk_params):
            hs = hidden_states
            for blk in template_chunk:
                hs = orig_blk_forward(
                    blk,
                    hs,
                    encoder_hidden_states,
                    temb,
                    rotary_emb,
                    hidden_states_mask,
                    vsa_dit_seq_shape,
                    preserve_vsa_all_blocks,
                )
            return hs

    compiled_chunk = torch.compile(
        _run_chunk_with_state, backend="tpu", dynamic=False, fullgraph=False
    )

    for t in transformers:
        blocks = list(t.blocks)
        num_chunks = len(blocks) // stride
        chunk_states: list[dict[str, torch.Tensor]] = []
        for ci in range(num_chunks):
            merged: dict[str, torch.Tensor] = {}
            for local_i in range(stride):
                blk_state = _detached_block_state(blocks[ci * stride + local_i])
                for k, v in blk_state.items():
                    merged[f"{local_i}.{k}"] = v
            chunk_states.append(merged)

        # Install chunk runner on block[ci * stride] and identity pass-through on rest.
        for ci in range(num_chunks):
            state = chunk_states[ci]

            def _make_head(cs: dict[str, torch.Tensor]) -> Any:
                def _head_forward(
                    hidden_states: torch.Tensor,
                    encoder_hidden_states: torch.Tensor,
                    temb: torch.Tensor,
                    rotary_emb: tuple[torch.Tensor, torch.Tensor],
                    hidden_states_mask: torch.Tensor | None = None,
                    vsa_dit_seq_shape: tuple[int, int, int] | None = None,
                    preserve_vsa_all_blocks: bool = False,
                ) -> torch.Tensor:
                    with _suspend_cross_kv_cache():
                        return compiled_chunk(
                            cs,
                            hidden_states,
                            encoder_hidden_states,
                            temb,
                            rotary_emb,
                            hidden_states_mask,
                            vsa_dit_seq_shape,
                            preserve_vsa_all_blocks,
                        )

                return _head_forward

            blocks[ci * stride].forward = _make_head(state)
            for local_i in range(1, stride):
                blocks[ci * stride + local_i].forward = lambda hs, *_a, **_kw: hs

    logger.info(
        "Applied TPU patch: %s=stride%d compiled Wan blocks (%d blocks).",
        WAN_COMPILE_MODE_ENV,
        stride,
        len(all_blocks),
    )
    return True


def maybe_apply_wan_compile(pipeline: Any) -> bool:
    """Apply opt-in Wan2.2 ``torch.compile`` when ``VLLM_OMNI_TPU_WAN_COMPILE_MODE`` is set."""
    mode = get_wan_compile_mode()
    if mode == "off":
        return False

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformer3DModel,
    )

    t_mod = getattr(pipeline, "transformer", None)
    if not isinstance(t_mod, WanTransformer3DModel):
        return False

    if mode == "shared":
        return _install_wan_shared_block_compile(pipeline)
    if mode == "full":
        return _install_wan_chunked_block_compile(pipeline, len(t_mod.blocks))
    stride = _parse_stride(mode)
    if stride is not None:
        return _install_wan_chunked_block_compile(pipeline, stride)
    raise ValueError(f"Unsupported {WAN_COMPILE_MODE_ENV}={mode!r}")
