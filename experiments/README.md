# Looped-Qwen4-35B-A3B Experiments & MLX-Serve Stack (`exp01`–`exp12`)

Permanent record of all Apple Silicon (`mlx-serve v26.12.1`, M1 Ultra 128 GB) experiments on **Looped Qwen4-35B-A3B** (V1 `layer_tap` & V2 `core_exit`), SVD-merged Hugging Face LoRA packs, DFlash2 speculative decoding, Dynamic `T=1↔T=2` routing, and Dynamic Route LoRA.

## Full Master Ledger

See [thai_code_100/experiment_ledger.md](thai_code_100/experiment_ledger.md) and [thai_code_100/experiment_ledger.json](thai_code_100/experiment_ledger.json), plus the per-item 11-way matrix in [thai_code_100/thai_code_100_11way_report.json](thai_code_100/thai_code_100_11way_report.json).

### Highlights (100-Problem Thai 50 + Code 50 Benchmark, Real Unit-Test Execution)

| Run | Stack | Score /100 | Thai /50 | Code /50 | Avg Decode (Peak) | CJK | RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| `exp01` | Stock `T=1` (Base 5-bit) | 68/100 | 33/50 | 35/50 | 29.0 tok/s | — | 38.6 GB |
| `exp07` | V1 + Static 3-LoRA + `T=2 Dyn` + DFlash2 | 73/100 | 39/50 | 34/50 | 45.04 tok/s (73.1) | 0/50 | 23.25 GB |
| `exp10` | **V2 + MF-only `lm_head` (14 MB) + `T=2 Dyn` + DFlash2** | **72/100** | 38/50 | 34/50 | **53.52 tok/s (90.9)** | 0/50 | **23.14 GB** |
| `exp11` | **V2 + 3-LoRA + `T=2 Dyn` + DynLoRA `mode=2` + DFlash2** | **72/100** | 38/50 | 34/50 | 50.43 tok/s (88.4) | 0/50 | 23.18 GB |
| `exp12` | 🏆 **V1 + 3-LoRA + `T=2 Dyn` + DynLoRA `mode=2` + DFlash2** | 🏆 **74/100** | **39/50** | **35/50** | **49.58 tok/s (88.5)** | **0/50** | 23.24 GB |

## Directory Contents

- `thai_code_100/`: Benchmark dataset (`bench_thai_code_100.jsonl`), all raw JSONL outputs (`exp01`–`exp12`), Part A 7-prompt speed JSONs (`temp=0.0` & `temp=0.6`), DFlash2 tap/block sweep (`dflash2_bench_report.json`), comparison reports (`3way`..`11way`), and `experiment_ledger.{md,json}`.
- `qwen4_35b_h200_v2/`: H200 BF16 V2 training 4-arm scorecard (`scorecard_4arm.json`) and dataset summary (`dataset.summary.json`).
- `manifests/`: JSON metadata manifests for V1/V2 loop sidecars, SVD-merged LoRA packs (`mf_only`, `2way`, `3way_hermes`, `4way`), and the cleaned DFlash2 config (`dflash2_mlx_config.json`).
- `../plugins/looped_qwen4_moe/`: Standalone Zig outside plugin source for `mlx-serve v26.12.1+` implementing 4-stream HC recurrent core, on-demand POSIX `pread` PLE L1 (`-13.4 GB` GPU RAM), Auto-Thai `LoopCD ω=0`, zero-compute DFlash2 mode-1 tap, Dynamic `T=1↔T=2`, and Dynamic Route LoRA with zero-overhead fused `gd.in`/`at.qkv` restoration.
- `../scripts/merge_hf_loras_svd.py`: Lossless / energy-preserving SVD merger for combining Hugging Face LoRA adapters onto `extra_svd_lora.safetensors`.

## Reproducing the Champion (`exp12`)

```bash
LOOPED_QWEN4_MOE_NUM_PASSES=2 \
LOOPED_QWEN4_MOE_DYNAMIC_T=1 \
LOOPED_QWEN4_MOE_DYNAMIC_LORA=2 \
mlx-serve \
  --model /path/to/Looped-Qwen4-35B-A3B-Uncensored-T3-MLX-5bit \
  --drafter /path/to/Qwen4-35B-A3B-Dflash2-mlx \
  --serve --host 127.0.0.1 --port 11234 --max-tokens 4096
```
