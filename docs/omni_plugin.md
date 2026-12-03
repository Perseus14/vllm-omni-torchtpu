# Omni (vLLM-Omni on TPU)

This package is the TPU platform plugin for
[vLLM-Omni](https://github.com/vllm-project/vllm-omni). vLLM-Omni loads it
through the `vllm_omni.platform_plugins` entry point `torchtpu_omni`
(`vllm_omni_torchtpu:register_omni_tpu_platform`), which returns
`vllm_omni_torchtpu.platform.OmniTpuPlatform` when TPU chips are present.
Model code comes from vLLM-Omni; TPU fixes are applied as runtime patches.

## Environment variables

Opt-in runtime patches are controlled by `VLLM_OMNI_*` environment variables
(all default to OFF):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VLLM_OMNI_TPU_WAN_MK_FFN` | `0` | Enable the opt-in Wan2.2 Pallas FFN megakernel (`mouter_up` + rolling `W_dn`) on TPU v7x (skipped if detected chip VMEM < kernel budget). Output is **not** bit-identical to OFF because LN3, tanh-GELU, and `b_up` run in FP32 instead of BF16. With `REPLACE_WEIGHTS=0`, packed FFN weights are held alongside PyTorch weights (~11 GB extra HBM across 40 blocks x 2 experts). |
| `VLLM_OMNI_TPU_WAN_MK_FFN_MODE` | `mouter_up` | FFN megakernel mode (`mouter_up`). |
| `VLLM_OMNI_TPU_WAN_MK_FFN_NORM_1PASS` | `0` | Use single-pass FP32 variance in fused LN3 (`one_pass_norm`). |
| `VLLM_OMNI_TPU_WAN_MK_FFN_REPLACE_WEIGHTS` | `0` | Replace original PyTorch FFN weights with 0-element sentinels after first pack to avoid the ~11 GB extra HBM copy. Leaves the model unable to save (`state_dict()` emits empty weights), reload (`load_state_dict()` fails on shape), or merge LoRA in place (`add_()` raises); any fallback request (`S < 512`, TI2V, autograd) after the first large request raises `RuntimeError` mid-request (small requests before the first large request still work). |
| `VLLM_OMNI_TPU_WAN_MK_FFN_GELU` | `logistic` | FP32 tanh-GELU implementation (`logistic`, `tanh`, or `exp2`). |
| `VLLM_OMNI_TPU_WAN_MK_FFN_PREFETCH_W_DN` | auto (`1` for default tiles) | Enable peeled rolling 4D weight prefetch for `W_dn`. |
| `VLLM_OMNI_TPU_WAN_MK_FFN_VMEM_MIB` | `59` | Mosaic VMEM limit in MiB for the FFN megakernel. |
| `VLLM_OMNI_TPU_WAN_MK_FFN_LP` | `0` | Enable `XLA_TPU_FORCE_LP_LLO_SCHEDULER` for the FFN megakernel. |
| `VLLM_OMNI_TPU_WAN_MK_FFN_SNAKE_UP` | `1` | Enable snake traversal across output chunks in `W_up`. |
| `VLLM_OMNI_TPU_WAN_MK_FFN_F32_BIAS_UP` | `1` | Add `b_up` in FP32 before GELU. |
| `VLLM_OMNI_TPU_WAN_MK_FFN_{BM,BN,BK,WBUF,EP}_{UP,DN}`, `SUB_M_DN`, `SUB_N_DN`, `SUB_N_UP`, `NORM_ROWS` | v7x defaults | Tile and buffer sizes for `FfnNOuterV2Config`. |

## Roadmap

See [ROADMAP.md](ROADMAP.md).

## Contributing

Before you work on a new feature, bug fix, or model in `vllm-omni-torchtpu`:

1. Open an issue in this repository first to propose the change.
2. Wait for a repository maintainer to confirm the scope on the issue before
   starting work (standalone `CODEOWNERS` and `CONTRIBUTING.md` policies are
   pending post-split setup).
3. Link the issue in your pull request and run the local verification commands
   in [testing.md](testing.md).
