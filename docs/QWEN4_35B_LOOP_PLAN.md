# Plan: Looping `Qwen/Qwen4-35B-A3B` (`qwen4_moe`)

Written 2026-12-04, the day the weights were released. Status: plan only, no code changed yet.

## 1. Summary

`Qwen4-35B-A3B` is the same architecture family as `Qwen3.8-Flash-Next` (`qwen4_exp`), which this
repo already loops. The port is mostly a re-dimensioning plus a new model-type registration, then a
full retrain, because no existing adapter tensor has a compatible shape.

The work splits into five phases, each ending in a gate:

| Phase | What | Gate to pass | Needs GPU |
|---|---|---|---|
| 0 | Stock baseline on our own suites | Baseline scorecard recorded | Endpoint only |
| 1 | Make the code family-agnostic, add `qwen4_moe` | Step-0 identity (`T=1 == T=2 == T=3`, diff `0.0`) on real weights | 1 GPU, minutes |
| 2 | Rebuild on-policy data with the Qwen4 tokenizer | Prompt prefixes token-identical to the reference encoder | Endpoint only |
| 3 | Train (v4 open-channel recipe) | `state_gain_t2 >= +0.025` nats, `mean_abs_tanh_gs >= 0.20` | 1 GPU, hours |
| 4 | 4-arm evaluation | Looped beats both Stock `T=1` and the 1-pass same-LoRA control | 1 GPU |
| 5 | Release (vLLM plugin, MLX sidecars, installers) | Existing export and plugin tests pass for both families | Mac + 1 GPU |

## 2. What is known, and what is not

### Checked against the published configs and weight index

| | `Qwen3.8-Flash-Next` (`qwen4_exp`) | `Qwen4-35B-A3B` (`qwen4_moe`) |
|---|---|---|
| Top-level class | `Qwen4ExpForConditionalGeneration` | `Qwen4MoeForConditionalGeneration` |
| Text `model_type` | `qwen4_exp_text` | `qwen4_moe_text` |
| Layers | 48 = 12 x [3 GDN + 1 QSA] | 40 = 10 x [3 GDN + 1 QSA] |
| `hidden_size` (4 streams) | 2560 (10,240) | 2048 (8,192) |
| `hc_lowrank` | 320 | 256 |
| Experts / top-k / width | 512 / 10 / 640 | 256 / 8 / 512 |
| `num_attention_heads` / GDN value heads | 24 / 48 | 16 / 32 |
| N-gram table | `ngram_vocab_size_base` 20M, `ple_embed_dim` 2560 | 10M, 2048 |
| `make_ngram_vocab_size_divisible_by` | 128 | 512 |
| `ple_layer_ids` | `[2]` | `[2]` |
| `max_position_embeddings` | 262,144 | 1,048,576 |
| FP8 checkpoint size | 185.5 GB | 60.2 GB |
| License | other | Apache 2.0 |

Unchanged between the two: `hc_count = 4`, `full_attention_interval = 4`, the QSA indexer settings
(`indexer_budget 2048`, ratio 4, 4 query heads, 1 key head), `head_dim 256`, the 1-layer hybrid MTP
head, vocab size 248,320, and the token ids for `<|im_start|>` (248045), `<|im_end|>` (248046) and
`<think>` (248068).

The weight key layout is the same (`model.language_model.layers.N.linear_attn.*`,
`.attn_hyper_connection.*`, `.mlp.experts.K.*_proj.weight` + `weight_scale_inv`,
`hyper_connection_mixer.*`), so the FP8 loaders should need no key remapping.

The tokenizer uses the same BPE vocabulary as before, but the chat encoding changed:

- The reference encoder is `encoding_qwen4.py` (`AutoTokenizer(..., trust_remote_code=True)`, needs
  `tiktoken`). It must be called with `tokenize=True`.
- Reasoning effort is now a system message (`Reasoning effort is set to high.`). Levels are `xhigh`,
  `high` (default), `low`, `off`. There is no `medium`.
- The Jinja template in `tokenizer-compat/` renders the same text but can produce different token ids.
  Qwen recommends the reference encoder to avoid a train/inference mismatch.

### Not verified yet (resolve in Phase 1)

- The vLLM module and class names for `qwen4_moe`. The plugin currently imports
  `vllm.models.qwen4_exp.{nvidia,amd}.model` and looks up `Qwen4ExpForCausalLM`,
  `Qwen4ExpDecoderLayer` and `_QWEN4_EXP_IGNORED_MISSING_SUFFIXES`. The `qwen4_moe` equivalents, and
  the minimum vLLM version, need to be read from the vLLM source.
- The `transformers` class path. `src/looped_qwen_next/model.py` imports from
  `transformers.models.qwen4_exp.modeling_qwen4_exp`. The 35B config was written by
  `transformers 5.26.0.dev0`.
- Whether `--engram-config '{"cpu_offload": true}'` applies unchanged to the 10M-entry table.
- Residual stream RMS at the loop boundary. Flash-Next measured 15-30; the v4 recipe's RMS matching
  handles any value, but the diagnostics should be re-measured.
- Whether `</think>` is still 248069 (the trainer's default `--stop-token-ids` is `248069,248046`).
- GPU memory and throughput. All figures in section 8 are estimates.

## 3. Layer split

Flash-Next uses thirds: prelude `L0..15`, core `L16..31`, coda `L32..47`, with LoRA on `L32..39` and
the last 8 layers frozen under `lm_head`. The core must start after a QSA layer and end on one, so
splits move in steps of 4 layers.

| | Prelude | Core (looped) | Coda LoRA | Frozen readout | Mixer layers | Extra compute at `T=2` |
|---|---|---|---|---|---|---|
| **A (default)** | `L0..11` | `L12..27` (16) | `L28..31` | `L32..39` | 15, 19, 23, 27 | +40% |
| B (fallback) | `L0..15` | `L16..27` (12) | `L28..31` | `L32..39` | 19, 23, 27 | +30% |

Split A keeps a 16-layer core and the 8-layer frozen readout that fixed the subword glitches in
SFT-v2. Split B matches the 12-layer core used in the DeepSeek loop and is cheaper per pass. Both
satisfy the existing assertion that every `ple_layer_ids` entry sits in the prelude.

Start with A. Run B only if A fails the Phase 3 scaffold gate, or as a cheap comparison using the
150-step LoRA-frozen warmup, which measures pure state transfer.

Trainer flags for split A: `--core-start 12 --core-end 28 --coda-lora-layers 4 --mixer-layers 15,19,23,27`.

## 4. Phase 0: stock baseline (before any training)

Qwen says Qwen4 thinks more concisely at every effort level. A large part of the Flash-Next result
was token reduction, so the headroom has to be measured first.

1. Serve stock `Qwen/Qwen4-35B-A3B-FP8` (vLLM, or the hosted `qwen4-35b-a3b` endpoint).
2. Run the existing 222-item hard suite (`data/hard_suites_manifest.json`: LCB v6 Hard80, LCB v6
   Medium Direct52, HMMT Feb 2025, AIME 2026, GPQA Diamond 30) at `xhigh`, `high` and `off`.
3. Run `lcb60` and `all33` from `jasontitus/dsv41-loop-eval` (`bench_data/lcb_eval.py`) so the result
   lines up with the looped DeepSeek numbers.
4. Record accuracy, mean and median completion tokens, and cap hits per suite, in the same format as
   `data/stock_t1_hard_scorecard.json`.

Use Qwen's sampling (`temperature 1.0, top_p 0.95, top_k 20` for thinking) for the headline numbers.
Check that the server actually applies `reasoning_effort`: on vLLM it goes in `chat_template_kwargs`,
not as a top-level field.

**Decision point.** If stock accuracy is already above about 85% on a suite, that suite cannot show a
gain and should be dropped or replaced. Add an agentic suite here, since the published numbers put
Qwen4-35B's weakest results on Terminal-Bench and FrontierCode.

## 5. Phase 1: code changes

Goal: one codebase that loops both families, with every dimension read from the model config.

### 5.1 A family spec instead of constants

Add a small resolver (for example `src/looped_qwen_next/family.py`) that takes the HF config and
returns: `family` (`qwen4_exp` or `qwen4_moe`), `hidden_size`, `hc_count`, `num_hidden_layers`,
`num_experts`, `num_experts_per_tok`, `layer_types`, `ple_layer_ids`, and the default split from
section 3. Everything below reads from it.

Files with the most hard-coded Flash-Next values (count of matching lines, from a grep for
`2560`, `10240`, `512`, `48`, `core_start`, `qwen4_exp` and similar):

| File | Lines | What to change |
|---|---|---|
| `src/looped_qwen_next/model.py` | 61 | `transformers.models.qwen4_exp` import, layer counts, stream width |
| `vllm_looped_qwen4_exp/modeling_looped_qwen4_exp.py` | 53 | Defaults in `VllmLoopNextRuntimeConfig` (`core_start 16`, `core_end 32`, `hidden_size 2560`, `mixer_layers`), vLLM import, class lookup |
| `mlx_flash/looped_qwen38_flash.py` | 44 | Split defaults, stream width |
| `mlx_flash/qwen4_exp_mlx.py` | 40 | Accept `qwen4_moe` / `qwen4_moe_text` in `ModelArgs` / `TextArgs` and `load_qwen4_exp_model` |
| `src/looped_qwen_next/infer_cache.py` | 40 | Cache shapes, the 2-GPU prelude stash split |
| `src/looped_qwen_next/h200_kernels.py` | 28 | MoE tile schedule sized for 512 experts / top-10 |
| `src/looped_qwen_next/anchor_store.py` | 25 | Anchor record is `[S, 4, hidden]`: 16,384 B/token instead of 20,480; boundary index |
| `src/looped_qwen_next/loop_math.py` | 18 | `LoopNextConfig` defaults; LoRA LR scale `sqrt(2560 / d_out)` becomes `sqrt(hidden / d_out)` |
| `mlx_flash/pack_resolver.py` | 10 | Pack validation only accepts `qwen4_exp`; adapter repo table; RAM tiers |
| `scripts/*.py`, `install_*.sh` | ~130 | Model ids, tokenizer ids, split defaults, pack sizes |

### 5.2 vLLM plugin

- Register `LoopedQwen4MoeForCausalLM` and `LoopedQwen4MoeForConditionalGeneration` next to the
  existing classes in `vllm_looped_qwen4_exp/__init__.py`. The controller class
  (`extra_pass_layers` sharing `mlp.experts`, per-pass QSA indexer prefixes) is already written
  against generic decoder layers and should be reused.
- Generalize `_import_vllm_qwen4_exp_module()` and the `getattr` lookups to try the `qwen4_moe`
  names first when the config says so.
- Keep the checkpoint JSON carrying `core_start`, `core_end`, `hidden_size` and add `family`, so a
  35B adapter cannot be loaded onto Flash-Next or the reverse. Fail with a clear error on mismatch.

### 5.3 MLX

- `qwen4_exp_mlx.py`: accept the new model types. The module is already config-driven for layer
  types, expert counts and n-gram sizes; check `make_ngram_vocab_size_divisible_by 512` in the
  n-gram table size computation.
- Community packs already exist (`unsloth/Qwen4-35B-A3B-MLX-4bit`,
  `mlx-community/Qwen4-35B-A3B-3bit-text`). Check their n-gram sidecar layout against
  `_MmapSidecarTable` before writing a converter.
- The MTP head has the same shape pattern (1 hybrid layer); `speculative_flash.py` needs the
  `pre_fc_norm_hidden` width changed from 10,240 to 8,192 if it is hard-coded.

### 5.4 Tests (the Phase 1 gate)

1. Extend the miniature synthetic-checkpoint tests (`tests/test_loop_invariants_and_bptt.py`,
   `tests/test_v4_open_channel_flash.py`, `tests/test_mlx_flash_runtime.py`) with a `qwen4_moe`
   shaped mini config: 40-layer pattern scaled down, `hc_count 4`, top-k < experts.
2. Keep every existing `qwen4_exp` test passing unchanged.
3. On real FP8 weights: Step-0 identity for `T = 1, 2, 3` (logit diff `0.0` in PyTorch, `< 1e-5` in
   MLX), and stock vLLM vs plugin at `num_passes=1` on a fixed prompt set.
4. Cross-family guard: loading a Flash-Next checkpoint on 35B raises, and the reverse.

## 6. Phase 2: data

The existing tokenized sets (`data/train_v21_tokenized.jsonl` and earlier) are Flash-Next on-policy
traces under the Flash-Next chat template. They cannot be reused as they are: the traces are from a
different model, and the prompt encoding changed.

1. **Problems.** Reuse the problem lists and decontamination from `build_hard_suites.py` and
   `build_sft_v21_dataset.py` (zero overlap with the 222 eval items stays a hard requirement).
2. **Traces.** Generate stock `T=1` traces from Qwen4-35B itself, verified by the existing graders.
   `deepinfra_eval_and_distill.py` hard-codes the Flash-Next template; make the template a
   parameter, or point it at a local vLLM server so the server applies the encoding.
3. **Effort tiers.** Map the old `xhigh / medium / low / direct` buckets to
   `xhigh / high / low / off`. Keep the direct (`off`) share: it was the canary that caught the
   direct-mode regressions in earlier adapters.
4. **Tokenization.** In `tokenize_verified_rows.py`, switch to the reference encoder
   (`trust_remote_code=True`, `tokenize=True`). The gate is that every prompt prefix matches the
   reference encoder token for token, and that the assistant side round-trips through
   `parse_assistant_response_ids`.
5. **Size.** Start from the SFT-v2.1 shape (263 supervised documents, about 1.2M tokens; 96
   retention documents; 44 held-out validation rows, about 282K tokens). Fix the validation rows
   once and never change them, as was done for Flash-Next.
6. **Anchors.** `produce_fp8_anchors.py` with the new boundary (12 for split A). Storage is about
   16.4 KB per token, so roughly 28 GB for the set above.

## 7. Phase 3: training

Use the v4 open-channel recipe from `docs/OPEN_CHANNEL_V4_GUIDE.md` from scratch. Warm-starting is
not possible (shapes differ), and the v3 recipe is known to leave the inter-pass channel nearly
shut.

```bash
# Anchors (once)
python3 scripts/produce_fp8_anchors.py \
  --model-path Qwen/Qwen4-35B-A3B-FP8 \
  --dataset data/q4_35b_train_tokenized.jsonl \
  --out-dir /workspace/anchors_q4_35b

# Phase A (150 steps, LoRAs frozen) + Phase B (200 joint steps)
PYTHONPATH=src python3 scripts/train_fp8_sft.py \
  --model-path Qwen/Qwen4-35B-A3B-FP8 \
  --anchor-store /workspace/anchors_q4_35b \
  --out-dir runs/q4_35b_v4 \
  --core-start 12 --core-end 28 --coda-lora-layers 4 --mixer-layers 15,19,23,27 \
  --delta-rms-match --freeze-lora-steps 150 --anchor-dropout 0.25 \
  --lr 2.5e-4 --gate-lr-mult 10.0 --warmup-steps 25 --lora-lr 2.5e-5 \
  --gate-lora-rank 8 --steps 350 --eval-every 50

# Matched T=1 LoRA control (same data, rank, steps)
PYTHONPATH=src python3 scripts/train_fp8_sft.py \
  --model-path Qwen/Qwen4-35B-A3B-FP8 \
  --anchor-store /workspace/anchors_q4_35b \
  --out-dir runs/q4_35b_matched_t1 \
  --core-start 12 --core-end 28 --coda-lora-layers 4 --mixer-layers 15,19,23,27 \
  --control-t1 --lora-lr 2.5e-5 --gate-lora-rank 8 --steps 200 --eval-every 50
```

These flags exist today; the model path and split values are what Phase 1 has to make work.

Starting hyperparameters are the Flash-Next ones. Things to re-tune first if the gates fail:

- Entry and mixer rank: 128 was chosen for a 10,240-wide stream. Try 96 or 128 on 8,192.
- LoRA rank 16 on smaller projections is proportionally larger; if `nll_anchor_only_t2` drops fast
  (the LoRA shortcut), lower `--lora-lr` before lowering rank.
- `--pack-len`: the default 24,576 was sized for an H200 with Flash-Next. 35B should allow more per
  step; measure before changing.

**Gates** (same definitions as the v4 guide, on the fixed validation rows):

- End of Phase A (step 150): `mean_abs_tanh_gs >= 0.20` and
  `state_gain_t2 = nll_anchor_only_t2 - nll_t2 >= +0.025` nats. During Phase A,
  `nll_anchor_only_t2` must equal `nll_base_t1` exactly, since no LoRA is active.
- End of Phase B: state share (state gain / total loop gain) at or above the 64-68% that SFT-v2
  reached, with zero subword glitches and zero prose-before-code in direct mode.
- If Phase A fails on split A, run Phase A only on split B and compare state gain.

Stage 2 RLVR (`train_fp8_rlvr.py`, with the contrastive 1-pass baseline from the v4 guide) is
optional and comes only after the SFT adapter passes Phase 4. Its 2-GPU layer placement
(`L0..23` / `L24..47`) needs the same family treatment; on 35B it likely fits one GPU.

## 8. Phase 4: evaluation

Report four arms on the same prompts and seeds, as the v4 guide requires:

1. Stock `T=1` (from Phase 0).
2. Matched standalone `T=1` LoRA.
3. The adapter at 1 pass with the channel shut (`VLLM_LOOPED_CONTROL_T1=1`).
4. The adapter looped at `T=2` and `T=3`, with and without LoopCD (`omega 0.15`, `ref first`).

Suites: the 222-item hard suite, `lcb60` / `all33` for the DeepSeek comparison, a GPQA guard for
out-of-domain regressions, a direct-mode canary (HumanEval+ Direct), and the agentic suite chosen in
Phase 0. Report accuracy, tokens, wall-clock and paired McNemar p-values (`eval_vllm_paired.py`).

The claim to test is that arm 4 beats arm 1 and arm 3. Beating only arm 1 means the gain is the
LoRA, not the loop.

Context for expectations, from public numbers on 2026-12-04 (vendor-reported, different harnesses):
stock Qwen4-35B is at 61.8 on DeepSWE v1.1 against 77.0 for stock DeepSeek-V4.1-Flash-1017, and 25
against 32 on the Artificial Analysis index. A looped 35B is a local, single-GPU model that may
narrow that gap on LiveCodeBench-style tasks; it is not expected to pass looped DeepSeek.

### Hardware and cost estimates (unmeasured)

| Step | Estimate | Basis |
|---|---|---|
| Serving FP8, n-gram table on CPU | about 40 GB GPU; fits 1x 48 GB tightly, 1x 80 GB comfortably | 60.2 GB checkpoint, about 20 GB of it the n-gram table |
| Training with prelude stashed | 1x 80 GB | Flash-Next needed 87.9 GiB at 180B total |
| 350-step run | 2-3 hours on 1x H100/H200 | Flash-Next took about 5.5 h on 1x H200; 35B has half the active parameters and 5/6 of the layers |
| Mac, 4-bit | about 20 GB RAM, n-gram table mmapped from SSD | 35B at 4 bpw; Flash-Next uses the same mmap path |

## 9. Phase 5: release

- **Adapter repo.** A new HF repo (suggested `sliderforthewin/Looped-Qwen4-35B-A3B`), not a
  subfolder of the Flash-Next one, so `pack_resolver.py` and the vLLM auto-download cannot pick the
  wrong family. Add the variant table entry in `mlx_flash/pack_resolver.py`.
- **vLLM.** `vllm serve Qwen/Qwen4-35B-A3B-FP8 --hf-overrides '{"architectures": ["LoopedQwen4MoeForCausalLM"]}'`.
  Re-measure `--max-num-seqs`, `--max-model-len` and the `VLLM_CACHE_ROOT` isolation per topology.
- **MLX sidecars.** `export_mlx_serve_loop.py` pre-folded bundles for `T=2` and `T=3`;
  `MlxLoopedQwen4Adapter` needs the family check.
- **Installers.** `install_mac.sh` RAM tiers drop sharply (the 64 GB floor for Flash-Next should
  become roughly 24-32 GB; measure). `install_cuda.sh` gains a single-48 GB path. Use a different
  local port from the Flash-Next install so both can run side by side.
- **Docs.** README section and a results doc in the format of `docs/PROGRESS_2026-11-30.md`.
- Qwen4-35B is Apache 2.0; the adapter can stay MIT.

## 10. Risks

| Risk | Why it matters | Mitigation |
|---|---|---|
| Less headroom from concision | Qwen4 already thinks more briefly; the token-reduction headline may shrink | Phase 0 measures this before any GPU spend on training |
| LoRA shortcut | On Flash-Next v3, about 89% of the gain came from the LoRA, not the loop | v4 recipe from step 0, Phase A gate, 4-arm report |
| Tokenizer mismatch | Compat template gives different ids for control-like text | Reference encoder everywhere, prefix-identity gate in Phase 2 |
| vLLM `qwen4_moe` internals differ from `qwen4_exp` | The plugin shares expert buffers and per-pass QSA caches by attribute name | Read the vLLM source first; Step-0 identity on real weights is the gate |
| Smaller model, same loop width | A 16-layer core is 40% of this model against 33% of Flash-Next | Split B fallback; report accuracy against wall-clock |
| Top-8 of 256 routing under looping | Router LoRA (`gate_lora_rank 8`) behaviour may differ with fewer experts | Track expert-usage entropy per pass in eval |
| More open Qwen4 sizes are coming | The model card says the open series is "on its way" | The family spec in 5.1 makes each new size a config, not a port |

## 11. Order of work

1. Phase 0 baseline (no code changes needed; can start today).
2. Phase 1 family spec and mini-config tests, in this repo, CPU only.
3. Phase 1 real-weight identity gate on one rented GPU.
4. Phase 2 data build, in parallel with step 3.
5. Phase 3 training, split A.
6. Phase 4 evaluation, then decide on RLVR and release.
