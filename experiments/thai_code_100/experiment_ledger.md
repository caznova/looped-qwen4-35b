# Looped-Qwen4-35B-A3B Experiment Ledger (Permanent Comparison)

| Run | Config | Total /100 | Thai /50 | Code /50 | Avg Decode (Peak) | Temp 0.6 (7-task) | AL | Clean Stop | Avg Tok | 100-Q Wall | CJK | RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp01_stock_t1` | Stock T=1 (Base 5-bit) | **68/100** | 33/50 | 35/50 | 29.0 tok/s | — | — | — | — | — | — | 38.6 GB |
| `exp02_looped_t3_w015` | Looped T=3 (ω=0.15, no SVD, no drafter) | **64/100** | 29/50 | 35/50 | 15.3 tok/s | — | — | — | — | — | — | — |
| `exp03_native_t3_thai_w0` | Native T=3 (Auto-Thai ω=0.0, no SVD, no drafter) [Thai 50 only] | — | 38/50 | — | 17.72 tok/s | — | — | — | — | — | 5/50 | 22.8 GB |
| `exp04_native_t3_svd4` | Native T=3 + 4-LoRA SVD (MF + Pi-Agent + AntiSlop + Pi-Hermes-Concise, no drafter) | **72/100** | 39/50 | 33/50 | 18.15 tok/s (34.0) | — | — | 100/100 | 283.3 | — | 0/50 | 22.4 GB |
| `exp05_native_t3_svd4_dflash2` | Native T=3 + 4-LoRA SVD + DFlash2 (6-prompt speed bench) | — | — | — | 29.23 tok/s (36.4) | 25.93 tok/s | 3.43 | — | — | — | 0/50 | 23.16 GB |
| `exp06_t2_dyn_svd2_dflash2` | Native T=2 Dyn (T1↔T2) + 2-LoRA (MF + Pi-Agent, no AntiSlop/Hermes) + DFlash2 | **72/100** | 39/50 | 33/50 | 46.91 tok/s (76.9) | 43.27 tok/s | 3.61 | 95/100 | 352.9 | 955.0s | 0/50 | 23.13 GB |
| `exp07_t2_dyn_svd3_hermes_dflash2` | Native T=2 Dyn (T1↔T2) + 3-LoRA (MF + Pi-Agent + Pi-Hermes-Concise, no AntiSlop) + DFlash2 | **73/100** | 39/50 | 34/50 | 45.04 tok/s (73.1) | 45.37 tok/s | 3.66 | 97/100 | 311.8 | 892.2s | 0/50 | 23.25 GB |
| `exp08_v2_t2_dyn_pure_dflash2` | Qwen Loop v2 Pure (no extra HF LoRA) + T=2 Dyn (T1↔T2) + DFlash2 | **71/100** | 37/50 | 34/50 | 53.47 tok/s (88.9) | 52.36 tok/s | 3.61 | 92/100 | 375.1 | 894.5s | 4/50 | 23.15 GB |
| `exp09_v2_t2_dyn_svd3_hermes_dflash2` | Qwen Loop v2 + 3-LoRA (MF + Pi-Agent + Pi-Hermes-Concise) + T=2 Dyn (T1↔T2) + DFlash2 | **71/100** | 38/50 | 33/50 | 45.04 tok/s (73.0) | 42.71 tok/s | 3.65 | 94/100 | 320.0 | 915.4s | 0/50 | 23.18 GB |
| `exp10_v2_t2_dyn_mf_only_dflash2` | Qwen Loop v2 + MF-only lm_head (14 MB, 0 trunk LoRA) + T=2 Dyn + DFlash2 | **72/100** | 38/50 | 34/50 | 53.52 tok/s (90.9) | 51.26 tok/s | 3.63 | 93/100 | 368.3 | 880.4s | 0/50 | 23.14 GB |
| `exp11_v2_t2_dyn_dynlora2_dflash2` | Qwen Loop v2 + 3-LoRA + T=2 Dyn + Dynamic Route LoRA (mode=2: Thai->3L, Code->Fused+MF) + DFlash2 | **72/100** | 38/50 | 34/50 | 50.43 tok/s (88.4) | 47.17 tok/s | 3.59 | 95/100 | 349.0 | 910.5s | 0/50 | 23.18 GB |
| `exp12_v1_t2_dyn_dynlora2_dflash2` | Qwen Loop v1 + 3-LoRA + T=2 Dyn + Dynamic Route LoRA (mode=2: Thai->3L, Code->Fused+MF) + DFlash2 | **74/100** | 39/50 | 35/50 | 49.58 tok/s (88.5) | 46.0 tok/s | 3.54 | 96/100 | 354.6 | 940.7s | 0/50 | 23.24 GB |
| `exp13_stock_5bit_fused3_8bitmixed_nodrafter` | Stock 5-bit + Fused 3-LoRA (MF+Pi-Agent+Hermes, 8-bit mixed on 311 fused projs, built-in qwen4_exp, NO plugin/loop/drafter) | **76/100** | 40/50 | 36/50 | 43.1 tok/s (56.8) | 30.5 tok/s | — | 97/100 | 318.2 | 834.7s | 0/50 | 26.03 GB |

## Category Breakdown (100 Problems)

| Category (n) | Stock T=1 | V1 T=3 ω=.15 | V1 T=3 +4L | V1 T=2 +2L | V1 T=2 +3L | V2 Pure | V2 +3L | V2 +MF | V2 DynLoRA2 | V1 DynLoRA2 | **Stock 5b Fused 3L** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `code_bigcodebench_hard` (17) | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | **5** |
| `code_humaneval_hard` (20) | 20 | 19 | 19 | 19 | 19 | 20 | 19 | 20 | 20 | 20 | **20** |
| `code_mbpp_hard` (13) | 10 | 11 | 9 | 9 | 10 | 9 | 9 | 9 | 9 | 10 | **11** |
| `thai_alevel_lang_soc` (8) | 3 | 1 | 4 | 4 | 5 | 3 | 3 | 3 | 3 | 5 | **3** |
| `thai_alevel_math_sci` (12) | 8 | 5 | 8 | 8 | 9 | 9 | 9 | 9 | 9 | 9 | **9** |
| `thai_ic_finance` (5) | 4 | 4 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | **5** |
| `thai_mgsm_math` (10) | 6 | 6 | 10 | 10 | 9 | 9 | 10 | 10 | 10 | 9 | **10** |
| `thai_tpat1_tgat` (15) | 12 | 13 | 12 | 12 | 11 | 11 | 11 | 11 | 11 | 11 | **13** |
