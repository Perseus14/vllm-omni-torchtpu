#!/usr/bin/env bash
# Capture exact mainline S=18944 (c2r2u2, 60416 KiB + O2, P-state 7) XProf +
# optional HLO dump via slot_capture.sh.
#
# Why this wrapper exists: slot_capture.sh does NOT auto-inject slot_trial.sh's
# mainline env vars or ring_degree=2, so raw invocations profile S=18900
# (ulysses=4) and trigger Track B's S % 128 == 0 / S % 512 == 0 fallback.
#
# Usage:
#   WAN22_SLOT=nap-1 benchmarks/megakernels/capture_ffn_xprof.sh \
#     --out_dir /abs/local/out --preset nouter_hybrid --dump-hlo
#
# Presets:
#   baseline        : exact mainline a1b935e flags (no Track B flags)
#   kn_ffn          : KN_PACK=1 TARGETS=ffn_up,ffn_dn
#   kn_cross_q      : KN_PACK=1 TARGETS=ffn_up,ffn_dn,cross_q
#   kn_cross_q_o2   : KN_PACK=1 TARGETS=ffn_up,ffn_dn,cross_q,to_out2
#   nouter_hybrid   : MK_FFN=1 MODE=nouter_hybrid (flat 2D N-outer W_dn)
#   nouter_pallas   : MK_FFN=1 MODE=nouter_pallas (both W_up and W_dn)
#   custom          : mainline flags only; supply your own WAN22_ENV_* vars
#
# Extra flags:
#   --steps N         denoising steps per request (default: 4 = 2 high + 2 low)
#   --n-pre N         warm unprofiled requests before capture (default: 1)
#   --n-post N        warm unprofiled requests after capture (default: 0)
#   --timeout_min N   slot_capture.sh timeout in minutes (default: 40)
#   --no-profile      skip torch XProf trace (e.g. HLO-dump-only capture)
#   --dump-hlo        append --xla_dump_to=@POD_RUN@/xla_dump to XLA_FLAGS
#   --method M        set VLLM_OMNI_TPU_WAN_KN_PACK_METHOD (jax_op|matmul)
#   --dry-run         print the resolved env + command without calling TPU
#   -- <args...>      extra args forwarded to wan22_profile.py
set -euo pipefail

CAMP="${WAN22_CAMP:-/usr/local/google/home/jalwaniya/.gemini/jetski/scratch/wan22_v7x8_megakernel}"
SLOT_CAPTURE="$CAMP/opt_runs/bench/slot_capture.sh"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_SRC="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

OUT_DIR=""
PRESET="custom"
STEPS=4
N_PRE=1
N_POST=0
TIMEOUT_MIN=40
DO_PROFILE=1
DUMP_HLO=0
KN_METHOD=""
DRY_RUN=0
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --out_dir|--out-dir) OUT_DIR="$2"; shift 2 ;;
    --out_dir=*|--out-dir=*) OUT_DIR="${1#*=}"; shift ;;
    --preset) PRESET="$2"; shift 2 ;;
    --preset=*) PRESET="${1#*=}"; shift ;;
    --steps) STEPS="$2"; shift 2 ;;
    --n-pre) N_PRE="$2"; shift 2 ;;
    --n-post) N_POST="$2"; shift 2 ;;
    --timeout_min) TIMEOUT_MIN="$2"; shift 2 ;;
    --no-profile) DO_PROFILE=0; shift ;;
    --dump-hlo) DUMP_HLO=1; shift ;;
    --method) KN_METHOD="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --) shift; EXTRA_ARGS=("$@"); break ;;
    -h|--help) sed -n '2,32p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "capture_ffn_xprof.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done

[ -n "$OUT_DIR" ] || { echo "capture_ffn_xprof.sh: --out_dir is required" >&2; exit 2; }
if [ "$DRY_RUN" = "0" ]; then
  : "${WAN22_SLOT:?set WAN22_SLOT to a ready slot id (never launch without slot assignment)}"
  [ -x "$SLOT_CAPTURE" ] || { echo "capture_ffn_xprof.sh: missing $SLOT_CAPTURE" >&2; exit 2; }
fi

export WAN22_SRC_DIR="${WAN22_SRC_DIR:-$DEFAULT_SRC}"

# Helper: set WAN22_ENV_<name>=<val> only if the caller did not already override it.
set_default_env() {
  local var="WAN22_ENV_$1"
  if [ -z "${!var+x}" ]; then
    export "$var=$2"
  fi
}

# Helper: append a flag to LIBTPU_INIT_ARGS / XLA_FLAGS if its key is not present.
append_flag_once() {
  local var_name="$1"
  local key="$2"
  local flag="$3"
  local cur="${!var_name:-}"
  case " $cur " in
    *" ${key}"*) ;;
    *) export "$var_name=${cur:+$cur }${flag}" ;;
  esac
}

# --- Mainline LIBTPU_INIT_ARGS (mirrors slot_trial.sh lines 155-171) ---
append_flag_once LIBTPU_INIT_ARGS "--xla_tpu_dvfs_p_state=" "--xla_tpu_dvfs_p_state=7"
append_flag_once LIBTPU_INIT_ARGS "--xla_tpu_overlap_compute_collective_tc=" "--xla_tpu_overlap_compute_collective_tc=true"
append_flag_once LIBTPU_INIT_ARGS "--xla_enable_async_collective_permute=" "--xla_enable_async_collective_permute=true"

if [ "$DUMP_HLO" = "1" ]; then
  append_flag_once XLA_FLAGS "--xla_dump_to=" "--xla_dump_to=@POD_RUN@/xla_dump"
  append_flag_once XLA_FLAGS "--xla_dump_hlo_as_text=" "--xla_dump_hlo_as_text=true"
fi

# --- Mainline env vars (mirrors slot_trial.sh lines 173-228 for a1b935e) ---
# MAINLINE_RING
set_default_env VLLM_OMNI_TPU_RING_FIXED_M 1
set_default_env VLLM_OMNI_TPU_ATTN_UNIFORM_FIXED_M 1
set_default_env VLLM_OMNI_TPU_ATTN_FAST_COMPILER_PARAMS 1
set_default_env VLLM_OMNI_TPU_ATTN_ZERO_Q_PAD 1
# MAINLINE_SUB94
set_default_env VLLM_OMNI_WAN_VAE_DIST_CONV_OUT_LANE_PAD 1
set_default_env VLLM_OMNI_WAN_VAE_FAST_UPSAMPLE 1
set_default_env VLLM_OMNI_WAN_VAE_FUNCTIONAL_ASSEMBLE 1
set_default_env VLLM_OMNI_TPU_WAN_LANE_PAD 1
set_default_env VLLM_OMNI_TPU_RING_ULYSSES_BHSD 1
set_default_env VLLM_OMNI_TPU_WAN_QKNORM_BHSD 1
set_default_env VLLM_OMNI_TPU_WAN_QKNORM_BLOCK_ROWS 512
set_default_env VLLM_OMNI_TPU_WAN_PRESCALE_QK 1
set_default_env VLLM_OMNI_WAN_UNIPC_HOST_MATH 1
set_default_env VLLM_OMNI_WAN_ASYNC_STEP_FLUSH 1
set_default_env VLLM_OMNI_TPU_WAN_BLOCK_BOUNDARY 1
set_default_env VLLM_OMNI_TPU_WAN_CROSS_ATTN_NORM_OPT 1
set_default_env VLLM_OMNI_TPU_WAN_CROSS_ATTN_TO_Q_BARRIER 1
set_default_env VLLM_OMNI_TPU_FAST_U8_D2H 1
set_default_env VLLM_OMNI_TPU_ZERO_COPY_SHM_IPC 1
set_default_env VLLM_OMNI_TPU_ZERO_COPY_SHM_SLOTS 2
set_default_env VLLM_OMNI_TPU_WAN_CACHE_CROSS_ATTN_KV 1
# MAINLINE_QKV_BHSD
set_default_env VLLM_OMNI_TPU_WAN_QKV_BHSD 1
set_default_env VLLM_OMNI_TPU_RING_FIXED_M_1PASS 1
# MAINLINE_DIT_CCO + MAINLINE_SUB91
set_default_env VLLM_OMNI_TPU_RING_OUTPUT_SLICE_A2A 1
set_default_env VLLM_OMNI_TPU_WAN_EXACT_TANH_GELU 1
set_default_env VLLM_OMNI_TPU_WAN_NORM3_DMINOR_FENCE 1
set_default_env VLLM_OMNI_TPU_WAN_QKV_PRECOMPUTE_STATS 1
set_default_env VLLM_OMNI_TPU_RING_ULYSSES_NATIVE_SPLIT 1
set_default_env VLLM_OMNI_TPU_WAN_DIT_OPT_LEVEL O2
# MAINLINE_NORM_ADALN
set_default_env VLLM_OMNI_TPU_WAN_FUSED_NORM_ADALN 1
# MAINLINE_SUB90
set_default_env VLLM_OMNI_TPU_WAN_FUSED_CROSS_ATTN 1
# MAINLINE_SUB89 (60416 KiB scoped VMEM supersedes 49152/46080)
set_default_env VLLM_OMNI_TPU_RING_ULYSSES_FUSE_FINAL_NORM 1
set_default_env VLLM_OMNI_WAN_VAE_PPERMUTE_HALO 1
set_default_env VLLM_OMNI_WAN_VAE_NATIVE_SPATIAL_PAD 1
set_default_env VLLM_OMNI_WAN_VAE_SUBPIXEL_UPSAMPLE 1
set_default_env VLLM_OMNI_WAN_VAE_FUSED_RMS_SILU 1
set_default_env VLLM_OMNI_TPU_WAN_DIT_SCOPED_VMEM_KIB 60416

# --- Track B preset flags ---
case "$PRESET" in
  baseline)
    set_default_env VLLM_OMNI_TPU_WAN_MK_FFN 0
    set_default_env VLLM_OMNI_TPU_WAN_KN_PACK 0
    ;;
  kn_ffn)
    set_default_env VLLM_OMNI_TPU_WAN_MK_FFN 0
    set_default_env VLLM_OMNI_TPU_WAN_KN_PACK 1
    set_default_env VLLM_OMNI_TPU_WAN_KN_PACK_TARGETS "ffn_up,ffn_dn"
    ;;
  kn_cross_q)
    set_default_env VLLM_OMNI_TPU_WAN_MK_FFN 0
    set_default_env VLLM_OMNI_TPU_WAN_KN_PACK 1
    set_default_env VLLM_OMNI_TPU_WAN_KN_PACK_TARGETS "ffn_up,ffn_dn,cross_q"
    ;;
  kn_cross_q_o2)
    set_default_env VLLM_OMNI_TPU_WAN_MK_FFN 0
    set_default_env VLLM_OMNI_TPU_WAN_KN_PACK 1
    set_default_env VLLM_OMNI_TPU_WAN_KN_PACK_TARGETS "ffn_up,ffn_dn,cross_q,to_out2"
    ;;
  nouter_hybrid)
    set_default_env VLLM_OMNI_TPU_WAN_MK_FFN 1
    set_default_env VLLM_OMNI_TPU_WAN_MK_FFN_MODE nouter_hybrid
    set_default_env VLLM_OMNI_TPU_WAN_KN_PACK 0
    ;;
  nouter_pallas)
    set_default_env VLLM_OMNI_TPU_WAN_MK_FFN 1
    set_default_env VLLM_OMNI_TPU_WAN_MK_FFN_MODE nouter_pallas
    set_default_env VLLM_OMNI_TPU_WAN_KN_PACK 0
    ;;
  custom)
    ;;
  *)
    echo "capture_ffn_xprof.sh: unknown --preset '$PRESET'" >&2
    exit 2
    ;;
esac

if [ -n "$KN_METHOD" ]; then
  export WAN22_ENV_VLLM_OMNI_TPU_WAN_KN_PACK_METHOD="$KN_METHOD"
fi

# wan22_profile.py lacks --ring-degree / --vae-patch-parallel-size CLI flags;
# pass them via --omni-kwargs (matching wan22_bench.py lines 289-296).
OMNI_KWARGS='{"ring_degree":2,"vae_patch_parallel_size":8,"vae_parallel_mode":"spatial_shard_width","video_output_transport":{"enable_device_postprocess":true}}'

CMD=(
  "$SLOT_CAPTURE"
  --out_dir "$OUT_DIR"
  --timeout_min "$TIMEOUT_MIN"
  --
  --cfg-parallel-size 2
  --ulysses-degree 2
  --omni-kwargs "$OMNI_KWARGS"
  --steps "$STEPS"
  --n-pre "$N_PRE"
  --n-post "$N_POST"
)
if [ "$DO_PROFILE" = "1" ]; then
  CMD+=(--profile)
fi
if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

if [ "$DRY_RUN" = "1" ]; then
  echo "WAN22_SLOT=${WAN22_SLOT:-<unset>}"
  echo "WAN22_SRC_DIR=$WAN22_SRC_DIR"
  echo "LIBTPU_INIT_ARGS=${LIBTPU_INIT_ARGS:-}"
  echo "XLA_FLAGS=${XLA_FLAGS:-}"
  env | grep '^WAN22_ENV_' | sort
  printf 'CMD:'
  printf ' %q' "${CMD[@]}"
  printf '\n'
  exit 0
fi

exec "${CMD[@]}"
