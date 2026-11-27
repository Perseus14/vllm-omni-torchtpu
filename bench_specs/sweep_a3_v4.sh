#!/bin/bash
# Track A3 (`ATTN_V4`) parameterized Stage 3b ablation sweep.
# Usage: bash bench_specs/sweep_a3_v4.sh <slot> [pairs]
set -euo pipefail

SLOT="${1:-gsc-8}"
PAIRS="${2:-10}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WT="$(cd "$SCRIPT_DIR/.." && pwd)"
ROOT="$(cd "$WT/../.." && pwd)"
MB="$ROOT/opt_runs/bench/mk_microbench.py"
OUT_DIR="${ATTN_V4_OUT_DIR:-$ROOT/opt_runs/runs/mk-attn/stage3b_v4}"
mkdir -p "$OUT_DIR"

run_case() {
  local name="$1"
  local spec="$2"
  shift 2
  echo "=== Running $name on $SLOT ($spec, pairs=$PAIRS) ==="
  python3 "$MB" --slot "$SLOT" --worktree "$WT" --spec "$spec" \
    --pairs "$PAIRS" --dump-llo --out "$OUT_DIR/res_${name}.json" "$@" \
    > "$OUT_DIR/log_${name}.txt" 2>&1 || true
  python3 -c "
import json, sys
p = '$OUT_DIR/res_${name}.json'
try:
    d = json.load(open(p))
    r = d['results'][0] if 'results' in d else d
    t = r.get('timing', {}); pr = r.get('parity', {})
    print(f'$name:', r.get('status'),
          'base=', t.get('base_med_ms'), 'cand=', t.get('cand_med_ms'),
          'spd=', t.get('speedup'), 'mae=', pr.get('mae'), 'cos=', pr.get('cosine'))
except Exception as exc:
    print(f'$name ERROR:', exc)
"
}

SPEC_B1="$WT/bench_specs/spec_a2_2hop.py"
SPEC_B0="$WT/bench_specs/spec_branch0_ablate.py"

# --- branch_1 (fixed-m) zero-branch split_uk + spill-cut micro-tiling ---
run_case b1_4736_k2048 "$SPEC_B1" \
  --env VLLM_OMNI_TPU_ATTN_ZERO_Q_PAD=1 \
  --env VLLM_OMNI_TPU_ATTN_V4=1 \
  --env VLLM_OMNI_TPU_ATTN_V4_FIXED_BKV_COMPUTE=2048

run_case b1_4736_k512 "$SPEC_B1" \
  --env VLLM_OMNI_TPU_ATTN_ZERO_Q_PAD=1 \
  --env VLLM_OMNI_TPU_ATTN_V4=1 \
  --env VLLM_OMNI_TPU_ATTN_V4_FIXED_BKV_COMPUTE=512 \
  --env VLLM_OMNI_TPU_ATTN_V4_ROLL_INNER=1

run_case b1_512_k512 "$SPEC_B1" \
  --env VLLM_OMNI_TPU_ATTN_ZERO_Q_PAD=1 \
  --env VLLM_OMNI_TPU_ATTN_BLOCK_Q=512 \
  --env VLLM_OMNI_TPU_ATTN_V4=1 \
  --env VLLM_OMNI_TPU_ATTN_V4_FIXED_BKV_COMPUTE=512 \
  --env VLLM_OMNI_TPU_ATTN_V4_ROLL_INNER=1

run_case b1_512_k256 "$SPEC_B1" \
  --env VLLM_OMNI_TPU_ATTN_ZERO_Q_PAD=1 \
  --env VLLM_OMNI_TPU_ATTN_BLOCK_Q=512 \
  --env VLLM_OMNI_TPU_ATTN_V4=1 \
  --env VLLM_OMNI_TPU_ATTN_V4_FIXED_BKV_COMPUTE=256 \
  --env VLLM_OMNI_TPU_ATTN_V4_ROLL_INNER=1

run_case b1_256_k256 "$SPEC_B1" \
  --env VLLM_OMNI_TPU_ATTN_ZERO_Q_PAD=1 \
  --env VLLM_OMNI_TPU_ATTN_BLOCK_Q=512 \
  --env VLLM_OMNI_TPU_ATTN_V4=1 \
  --env VLLM_OMNI_TPU_ATTN_V4_SUB_Q=256 \
  --env VLLM_OMNI_TPU_ATTN_V4_FIXED_BKV_COMPUTE=256 \
  --env VLLM_OMNI_TPU_ATTN_V4_ROLL_INNER=1

# --- branch_0 (hybrid outlier blocks) persistent rolled-256 vs _direct_hybrid_lse_scan ---
run_case b0_direct_v3 "$SPEC_B0" \
  --env VLLM_OMNI_TPU_ATTN_ZERO_Q_PAD=1 \
  --env VLLM_OMNI_TPU_ATTN_V4=1 \
  --env VLLM_OMNI_TPU_ATTN_V4_PERSISTENT_BRANCH0=0

run_case b0_pers_512_256 "$SPEC_B0" \
  --env VLLM_OMNI_TPU_ATTN_ZERO_Q_PAD=1 \
  --env VLLM_OMNI_TPU_ATTN_BLOCK_Q=512 \
  --env VLLM_OMNI_TPU_ATTN_V4=1 \
  --env VLLM_OMNI_TPU_ATTN_V4_PERSISTENT_BRANCH0=1 \
  --env VLLM_OMNI_TPU_ATTN_V4_FIXED_BKV_COMPUTE=256 \
  --env VLLM_OMNI_TPU_ATTN_V4_ONLINE_BKV_COMPUTE=256 \
  --env VLLM_OMNI_TPU_ATTN_V4_ROLL_INNER=1

run_case b0_pers_256_256 "$SPEC_B0" \
  --env VLLM_OMNI_TPU_ATTN_ZERO_Q_PAD=1 \
  --env VLLM_OMNI_TPU_ATTN_BLOCK_Q=512 \
  --env VLLM_OMNI_TPU_ATTN_V4=1 \
  --env VLLM_OMNI_TPU_ATTN_V4_PERSISTENT_BRANCH0=1 \
  --env VLLM_OMNI_TPU_ATTN_V4_SUB_Q=256 \
  --env VLLM_OMNI_TPU_ATTN_V4_FIXED_BKV_COMPUTE=256 \
  --env VLLM_OMNI_TPU_ATTN_V4_ONLINE_BKV_COMPUTE=256 \
  --env VLLM_OMNI_TPU_ATTN_V4_ROLL_INNER=1
