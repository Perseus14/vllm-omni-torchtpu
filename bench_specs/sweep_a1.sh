#!/bin/bash
# Sequential A1 fixed-path sweep on gsc-2.
WT=/usr/local/google/home/jalwaniya/.gemini/jetski/scratch/wan22_v7x8_megakernel/worktrees/mk-attn
MB=/usr/local/google/home/jalwaniya/.gemini/jetski/scratch/wan22_v7x8_megakernel/opt_runs/bench/mk_microbench.py
run() { name=$1; shift
  python3 $MB --slot gsc-2 --worktree $WT --spec $WT/bench_specs/spec_a1_fixed.py --env VLLM_OMNI_TPU_ATTN_V3_PERSISTENT=0 "$@" --pairs 6 --out $WT/bench_specs/res_$name.json > $WT/bench_specs/log_$name.txt 2>&1
  echo "== $name rc=$?"; python3 -c "
import json,sys
try:
  d=json.load(open('$WT/bench_specs/res_$name.json'))
  r=d['results'][0] if 'results' in d else d
  t=r.get('timing',{}); p=r.get('parity',{})
  print(r.get('status'), 'base',t.get('base_med_ms'),'cand',t.get('cand_med_ms'),'spd',t.get('speedup'),'mae',p.get('mae'),'maxabs',p.get('max_abs_err'),'cos',p.get('cosine'))
except Exception as e: print('noresult',e); print(open('$WT/bench_specs/log_$name.txt').read()[-1500:])
"; }
run pp512 --env VLLM_OMNI_TPU_ATTN_V3_FIXED_VARIANT=pingpong_fixed --env VLLM_OMNI_TPU_ATTN_V3_PINGPONG_SUB=512
run fs2048 --env VLLM_OMNI_TPU_ATTN_V3_FIXED_VARIANT=fixed_single
run fs1024 --env VLLM_OMNI_TPU_ATTN_V3_FIXED_VARIANT=fixed_single --env VLLM_OMNI_TPU_ATTN_V3_FIXED_BKV_COMPUTE=1024
run pp256 --env VLLM_OMNI_TPU_ATTN_V3_FIXED_VARIANT=pingpong_fixed --env VLLM_OMNI_TPU_ATTN_V3_PINGPONG_SUB=256
run st2 --env VLLM_OMNI_TPU_ATTN_V3_FIXED_VARIANT=stacked2_fixed --env VLLM_OMNI_TPU_ATTN_V3_FIXED_BKV_COMPUTE=512
