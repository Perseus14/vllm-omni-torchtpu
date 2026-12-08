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
"""TPU runtime patches for diffusion ring attention."""

from __future__ import annotations

import functools
from typing import Any

import torch
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu import ring_branch_stats

logger = init_logger(__name__)

_DIFFUSION_INIT_DEVICE_WRAPPED = "_tpu_diffusion_init_device_wrapped"
_RING_PREP_ENV = "VLLM_OMNI_RING_FUSED_PREP"
_RING_PREP_PATCHED = "_tpu_wan_ring_prep_patched"
_RING_PREP_ORIG_ATTR = "_tpu_orig_ring_prep_forward"


def _patch_diffusion_worker_init_device() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once vLLM-Omni passes OmniDiffusionConfig (or parallel_config)
    # to a platform worker-init hook before set_device() in
    # DiffusionWorker.init_device().
    #
    # Problem: DiffusionWorker.init_device()
    # (vllm_omni/diffusion/worker/diffusion_worker.py) calls
    # current_omni_platform.set_device(self.device) before
    # init_diffusion_worker_vllm_config(vllm_config). OmniTpuPlatform.set_device()
    # needs self.od_config.parallel_config.ring_degree before creating the PjRt
    # client so it can keep SparseCore dense all-to-all offload off when
    # ring_degree > 1. WorkerProc._create_worker calls get_diffusion_worker_cls()
    # inside each worker process after DiffusionWorker is defined and before
    # DiffusionWorker.__init__ calls init_device().
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    from vllm_omni_torchtpu.platform import OmniTpuPlatform

    if getattr(DiffusionWorker.init_device, _DIFFUSION_INIT_DEVICE_WRAPPED, False):
        return

    orig_init_device = DiffusionWorker.init_device

    @functools.wraps(orig_init_device)
    def _tpu_init_device(self: Any) -> None:
        parallel_config = getattr(
            getattr(self, "od_config", None), "parallel_config", None
        )
        raw_ring_degree = getattr(parallel_config, "ring_degree", 1)
        OmniTpuPlatform._diffusion_ring_degree = max(1, int(raw_ring_degree or 1))
        orig_init_device(self)

    setattr(_tpu_init_device, _DIFFUSION_INIT_DEVICE_WRAPPED, True)
    DiffusionWorker.init_device = _tpu_init_device
    logger.info(
        "Applied TPU patch: record ring_degree before DiffusionWorker.init_device."
    )


_RING_ATTENTION_PATCHED = "_tpu_ring_attention_patched"


def _patch_ring_attention() -> None:
    """Route RingParallelAttention and hybrid Ring+Ulysses to TPU Pallas ring."""
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once vLLM-Omni dispatches RingParallelAttention
    # and hybrid Ring+Ulysses attention through OmniPlatform (or an out-of-tree
    # ring attention backend hook) instead of hardcoding CUDA/ROCm
    # FlashAttention, torch.distributed P2P ring sends, and separate Ulysses
    # all-to-alls.
    #
    # Problem: RingParallelAttention.run_attention
    # (vllm_omni/diffusion/attention/parallel/ring.py) only implements CUDA/ROCm
    # ring kernels and torch.distributed P2P sends/recvs (which hang on TPU),
    # and Attention._forward_impl runs Ulysses all-to-alls outside the ring
    # runner rather than fusing 2D Ring+Ulysses inside one Pallas op.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.attention.layer import Attention
    from vllm_omni.diffusion.attention.parallel.ring import RingParallelAttention

    from vllm_omni_torchtpu.attention import (
        can_fuse_tpu_ring_ulysses,
        can_run_tpu_ring_attention,
        tpu_ring_flash_attention,
    )

    if not getattr(RingParallelAttention.run_attention, _RING_ATTENTION_PATCHED, False):
        orig_run = RingParallelAttention.run_attention

        def _tpu_run_attention(
            self: Any,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_metadata: Any = None,
            softmax_scale: float | None = None,
            causal: bool = False,
        ) -> torch.Tensor:
            if not can_run_tpu_ring_attention(
                self, query, key, value, attn_metadata, causal=causal
            ):
                if int(self._sp_group.ring_world_size) > 1:
                    # The upstream fallback exchanges K/V with torch.distributed
                    # P2P sends, which are not supported on TPU, so fail loudly.
                    raise NotImplementedError(
                        "Ring attention call does not fit the TPU Pallas ring "
                        f"kernel (dtype={query.dtype}, causal={causal}, "
                        "attn_backend_pref="
                        f"{getattr(self, 'attn_backend_pref', None)}, "
                        f"metadata={type(attn_metadata).__name__}), and the "
                        "vLLM-Omni RingParallelAttention fallback (torch.distributed "
                        "P2P sends) is not supported on TPU."
                    )
                logger.warning_once(
                    "Ring attention call does not fit the TPU Pallas ring kernel "
                    "(dtype=%s, causal=%s, attn_backend_pref=%s, metadata=%s); "
                    "falling back to vLLM-Omni RingParallelAttention "
                    "(ring_world_size is 1, so no K/V exchange).",
                    str(query.dtype),
                    causal,
                    getattr(self, "attn_backend_pref", None),
                    type(attn_metadata).__name__,
                )
                return orig_run(
                    self,
                    query,
                    key,
                    value,
                    attn_metadata,
                    softmax_scale=softmax_scale,
                    causal=causal,
                )
            sp_group = self._sp_group
            return tpu_ring_flash_attention(
                query,
                key,
                value,
                softmax_scale,
                ring_size=int(sp_group.ring_world_size),
                uly_size=int(getattr(sp_group, "ulysses_world_size", 1)),
                fuse_ulysses=False,
            )

        setattr(_tpu_run_attention, _RING_ATTENTION_PATCHED, True)
        RingParallelAttention.run_attention = _tpu_run_attention

    if not getattr(Attention._forward_impl, _RING_ATTENTION_PATCHED, False):
        orig_forward_impl = Attention._forward_impl

        def _tpu_attention_forward_impl(
            self: Any,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_metadata: Any = None,
        ) -> torch.Tensor:
            # Layers without a ring runner (every non-ring pipeline) return to
            # the upstream path before any strategy or metadata work.
            if not getattr(self, "use_ring", False) or (
                getattr(self, "ring_runner", None) is None
            ):
                return orig_forward_impl(self, query, key, value, attn_metadata)
            strategy = self._get_active_parallel_strategy()
            checked_meta = self._with_kv_cache_dtype(attn_metadata)
            if can_fuse_tpu_ring_ulysses(
                self, strategy, query, key, value, checked_meta
            ):
                sp_group = self.ring_runner._sp_group
                return tpu_ring_flash_attention(
                    query,
                    key,
                    value,
                    self.softmax_scale,
                    ring_size=int(sp_group.ring_world_size),
                    uly_size=int(sp_group.ulysses_world_size),
                    fuse_ulysses=True,
                )
            # Pure ring (ulysses_world_size <= 1) has no Ulysses to fuse: the
            # ring runner below is the intended TPU kernel path, so only warn
            # when a Ulysses all-to-all really runs outside the kernel.
            sp_group = getattr(self.ring_runner, "_sp_group", None)
            if (
                getattr(strategy, "name", None) == "ulysses"
                and int(getattr(sp_group, "ulysses_world_size", 1)) > 1
            ):
                logger.warning_once(
                    "Attention call cannot fuse Ulysses into the TPU Pallas ring "
                    "kernel (strategy=%s, dtype=%s); running vLLM-Omni's Ulysses "
                    "all-to-all around the ring attention runner instead.",
                    getattr(strategy, "name", None),
                    str(query.dtype),
                )
            return orig_forward_impl(self, query, key, value, attn_metadata)

        setattr(_tpu_attention_forward_impl, _RING_ATTENTION_PATCHED, True)
        Attention._forward_impl = _tpu_attention_forward_impl
    logger.info("Applied TPU patch: Pallas 2D Ring-Ulysses diffusion attention.")
    _patch_wan_ring_prep()
    ring_branch_stats.apply_ring_branch_stats_patch()


@functools.cache
def _pallas_ring_prep_attention_op(
    outer_size: int,
    ring_size: int,
    uly_size: int,
    scale: float,
    eps_q: float,
    eps_k: float,
    use_fixed_m: bool,
    opt_cfg: Any,
):
    """Builds the torch custom op wrapping fused ring prep + ring attention."""
    import jax
    import numpy as np
    from jax.sharding import PartitionSpec
    from torch_tpu._internal import pallas

    from vllm_omni_torchtpu.attention import (
        _ring_opt_suffix,
        validate_ring_mesh_groups,
    )
    from vllm_omni_torchtpu.kernels.diffusion_attention.ring_prep import (
        ring_prep_attention_sharded,
    )

    validate_ring_mesh_groups(outer_size, ring_size, uly_size)
    axis_names = ("batch", "ring", "uly")
    mesh = pallas.get_pallas_mesh(
        axis_names=axis_names,
        mesh_shape=(outer_size, ring_size, uly_size),
    )

    sharded_6d_spec = PartitionSpec("batch", "ring", "uly", None, None, None)
    sharded_7d_spec = PartitionSpec("batch", "ring", "uly", None, None, None, None)
    replicated_1d_spec = PartitionSpec(None)
    prep_kwargs: dict[str, Any] = {
        "ring_axis": "ring",
        "axis_names": axis_names,
        "scale": scale,
        "eps_q": eps_q,
        "eps_k": eps_k,
        "head_dim": 128,
        "use_fixed_m": use_fixed_m,
        "uniform_fixed_m": opt_cfg.uniform_fixed_m,
        "use_dynamic_c": opt_cfg.use_dynamic_c,
        "per_q_block": opt_cfg.per_q_block,
    }
    stats_spec = PartitionSpec("batch", "ring", "uly", None)
    out_specs: Any = sharded_7d_spec
    if opt_cfg.branch_stats:
        prep_kwargs["return_stats"] = True
        out_specs = (sharded_7d_spec, stats_spec)

    def _fn(
        qkv: jax.Array,
        wq: jax.Array,
        wk: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
    ) -> Any:
        return jax.shard_map(
            functools.partial(ring_prep_attention_sharded, **prep_kwargs),
            mesh=mesh,
            in_specs=(
                sharded_6d_spec,
                replicated_1d_spec,
                replicated_1d_spec,
                sharded_6d_spec,
                sharded_6d_spec,
            ),
            out_specs=out_specs,
            check_vma=False,
        )(qkv, wq, wk, cos, sin)

    # Resolve postponed annotations (`from __future__ import annotations`) for
    # `pallas.jax_op` schema inference.
    _fn.__annotations__ = {
        "qkv": jax.Array,
        "wq": jax.Array,
        "wk": jax.Array,
        "cos": jax.Array,
        "sin": jax.Array,
        "return": (tuple[jax.Array, jax.Array] if opt_cfg.branch_stats else jax.Array),
    }

    def _hex64(val: float) -> str:
        return f"{int(np.float64(val).view(np.uint64)):016x}"

    fm_tag = "fm1" if use_fixed_m else "fm0"
    suffix = _ring_opt_suffix(opt_cfg)
    op_name = (
        f"pallas::wan_ring_prep_attn_"
        f"{outer_size}_{ring_size}_{uly_size}_{fm_tag}_"
        f"{_hex64(scale)}_{_hex64(eps_q)}_{_hex64(eps_k)}{suffix}"
    )
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        op_name,
        _fn,
        mesh=mesh,
        input_partition_specs=(
            sharded_6d_spec,
            replicated_1d_spec,
            replicated_1d_spec,
            sharded_6d_spec,
            sharded_6d_spec,
        ),
        output_partition_specs=(
            (sharded_7d_spec, stats_spec)
            if opt_cfg.branch_stats
            else (sharded_7d_spec,)
        ),
    )

    def _fake(
        qkv: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Any:
        del wq, wk, cos, sin
        head_dim = 128
        num_heads = (qkv.shape[5] // 3) // head_dim
        out = qkv.new_empty((1, 1, 1, qkv.shape[3], qkv.shape[4], num_heads, head_dim))
        if not opt_cfg.branch_stats:
            return out
        stats = qkv.new_empty(
            (1, 1, 1, ring_branch_stats.NUM_FIELDS), dtype=torch.int32
        )
        return out, stats

    op.register_fake(_fake)
    return op


def can_fuse_ring_prep(
    attn: Any,
    hidden_states: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
    attn_metadata: Any | None = None,
) -> bool:
    """Whether a ``WanSelfAttention`` call fits fused ring prep + ICI ring."""
    from vllm_omni_torchtpu.attention import (
        _SHORT_SHARD_2D_RING_MAX,
        _ici_ring_kernel_hw_supported,
        _ring_metadata_supported,
        uses_tpu_flash_diffusion_backend,
    )
    from vllm_omni_torchtpu.rope import can_fuse_qk_norm_rope

    if torch.is_grad_enabled():
        return False
    if hidden_states.device.type != "tpu" or hidden_states.ndim != 3:
        return False
    if not can_fuse_qk_norm_rope(attn, hidden_states, rotary_emb):
        return False
    if getattr(attn, "head_dim", None) != 128:
        return False
    assert rotary_emb is not None
    if len(rotary_emb) != 2:
        return False
    cos, sin = rotary_emb
    if cos.device != hidden_states.device or sin.device != hidden_states.device:
        return False
    batch_size = int(hidden_states.shape[0])
    seq_len = int(hidden_states.shape[1])
    valid_rope = (cos.ndim == 2 and cos.shape == (seq_len, 64)) or (
        cos.ndim == 4
        and cos.shape[0] in (1, batch_size)
        and cos.shape[1] == seq_len
        and cos.shape[2] == 1
        and cos.shape[3] == 64
    )
    if cos.shape != sin.shape or not valid_rope:
        return False
    if (
        not env_bool("VLLM_OMNI_RING_KERNEL", True)()
        or not _ici_ring_kernel_hw_supported()
    ):
        return False

    attn_layer = getattr(attn, "attn", None)
    ring_runner = getattr(attn_layer, "ring_runner", None)
    if (
        attn_layer is None
        or not getattr(attn_layer, "use_ring", False)
        or ring_runner is None
        or getattr(attn_layer, "causal", False)
        or getattr(attn_layer, "_explicit_cross_contract", False)
        or attn_layer.is_paged_kv_active()
        or not uses_tpu_flash_diffusion_backend(
            getattr(ring_runner, "attn_backend_pref", None)
        )
    ):
        return False

    strategy = attn_layer._get_active_parallel_strategy()
    if strategy is getattr(attn_layer, "_no_parallel_strategy", None):
        return False
    if getattr(strategy, "name", None) == "ulysses":
        return False

    sp_group = getattr(ring_runner, "_sp_group", None)
    ring_size = int(getattr(sp_group, "ring_world_size", 0))
    uly_size = int(getattr(sp_group, "ulysses_world_size", 1))
    if ring_size < 2 or uly_size != 1:
        return False

    if seq_len < 256:
        return False
    if ring_size >= 4 and ring_size % 2 == 0 and seq_len <= _SHORT_SHARD_2D_RING_MAX:
        return False

    checked_meta = attn_layer._with_kv_cache_dtype(attn_metadata)
    return _ring_metadata_supported(checked_meta)


def wan_self_attention_ring_prep(
    attn: Any,
    hidden_states: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    attn_metadata: Any | None = None,
) -> torch.Tensor:
    """Runs ``WanSelfAttention.forward`` with fused ring prep + ICI ring."""
    del attn_metadata
    from vllm_omni_torchtpu.attention import _ring_opt_config

    qkv, _ = attn.to_qkv(hidden_states)
    batch, seq, _ = qkv.shape
    cos, sin = rotary_emb
    cos_t = cos.reshape(1 if cos.ndim == 2 else cos.shape[0], seq, -1)
    sin_t = sin.reshape(1 if sin.ndim == 2 else sin.shape[0], seq, -1)
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    if not cos_t.is_contiguous():
        cos_t = cos_t.contiguous()
    if not sin_t.is_contiguous():
        sin_t = sin_t.contiguous()

    attn_layer = attn.attn
    sp_group = attn_layer.ring_runner._sp_group
    ring_size = int(sp_group.ring_world_size)
    uly_size = int(getattr(sp_group, "ulysses_world_size", 1))
    world_size = (
        torch.distributed.get_world_size()
        if torch.distributed.is_initialized()
        else ring_size * uly_size
    )
    outer_size = max(1, world_size // (ring_size * uly_size))
    use_fixed_m = env_bool("VLLM_OMNI_RING_FIXED_M", True)()
    scale = float(attn_layer.softmax_scale)

    opt_cfg = _ring_opt_config()
    op = _pallas_ring_prep_attention_op(
        outer_size,
        ring_size,
        uly_size,
        scale,
        float(attn.norm_q.variance_epsilon),
        float(attn.norm_k.variance_epsilon),
        use_fixed_m,
        opt_cfg,
    )
    out = op(
        qkv.unsqueeze(0).unsqueeze(0).unsqueeze(0),
        attn.norm_q.weight,
        attn.norm_k.weight,
        cos_t.unsqueeze(0).unsqueeze(0).unsqueeze(0),
        sin_t.unsqueeze(0).unsqueeze(0).unsqueeze(0),
    )
    if opt_cfg.branch_stats:
        out, stats = out
        ring_branch_stats.record(stats)
    out = out.reshape(batch, seq, attn.num_heads * attn.head_dim).type_as(qkv)
    return attn.dropout(attn.to_out(out))


def _patch_wan_ring_prep() -> bool:
    """Install fused Wan ring-prep hook when ``VLLM_OMNI_RING_FUSED_PREP=1``."""
    if not env_bool(_RING_PREP_ENV, False)():
        return False

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanSelfAttention,
    )

    if getattr(WanSelfAttention.forward, _RING_PREP_PATCHED, False):
        return False

    orig_forward = WanSelfAttention.forward

    def _ring_prep_self_attention_forward(
        self: Any,
        hidden_states: torch.Tensor,
        rotary_emb: Any = None,
        attn_metadata: Any = None,
    ) -> torch.Tensor:
        if not can_fuse_ring_prep(self, hidden_states, rotary_emb, attn_metadata):
            return orig_forward(self, hidden_states, rotary_emb, attn_metadata)
        return wan_self_attention_ring_prep(
            self, hidden_states, rotary_emb, attn_metadata
        )

    setattr(_ring_prep_self_attention_forward, _RING_PREP_PATCHED, True)
    setattr(WanSelfAttention, _RING_PREP_ORIG_ATTR, orig_forward)
    WanSelfAttention.forward = _ring_prep_self_attention_forward
    logger.info(
        "Applied TPU patch: fused q/k RMSNorm + RoPE + ring prep (%s=1).",
        _RING_PREP_ENV,
    )
    return True
