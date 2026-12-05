# Qwen4-35B-A3B-Uncensored Port Runbook

Train against [`OpenUncensored/Qwen4-35B-A3B-Uncensored`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) in BF16; serve on [`Chungulus/Qwen4-35B-A3B-Uncensored-MLX-6bit`](https://huggingface.co/Chungulus/Qwen4-35B-A3B-Uncensored-MLX-6bit). Run these steps from the repository root. The `fp8` names in the shared CLIs are historical; the 35B training checkpoint is BF16.

## v2 Speed-Preserving Upstream Upgrades

The integrated v2 work ports the two-kernel fused `SlicedLoRALinear`, delayed-HC fusion across extra passes, and Hopper serving with `FULL_DECODE_ONLY`, FP8 indexer KV, Triton GDN and `fla-core`. Install the training kernel with `uv pip install --no-deps fla-core flash-linear-attention einops`; check the Phase 0 warning before SFT. The recipe uses `mixer_source=core_exit`, Issue #3 fixes, and `Qwen4ChatEncoder` with clause elision. Phase-A exports can use `--strip-zero-loras --sushi-compat` for a roughly 22.8 MB sidecar and the MLX zero-LoRA fast skip. These features require the corresponding v2 components in the integrated checkout.

To preserve inference speed, this recipe deliberately excludes `coda_lora_layers=8`, `gate_lora_rank=16`, 16-layer mixers, forced `T=3` serving, and `fp32_lora_eval=True`. Serving remains `T=2` by default.

## Architecture and Layer Split

| Setting | Flash-Next (`qwen4_exp`) | 35B Uncensored (`qwen4_moe`) |
|---|---|---|
| Decoder layers | 48 | 40 |
| Hidden width per stream | 2560 | 2048 |
| Routed experts / top-k | 512 / 10 | 256 / 8 |
| PLE at `L1` | 51.2B parameters | 20.48B parameters |
| Frozen Prelude | `L0..15` | `L0..11` |
| `[core_start, core_end)` | `[16, 32)` | `[12, 28)` |
| Recurrent Core, inclusive | `L16..31` | `L12..27` |
| `coda_lora_layers` (`v4`) | 8, `L32..39` | 4, `L28..31` |
| Frozen readout and head | `L40..47` + `lm_head` | `L32..39` + `lm_head` |

`core_start=12` ends the frozen Prelude after three four-layer blocks, keeping the large `L1` PLE lookup out of the repeated Core. `core_end=28` is exclusive and preserves the 16-layer recurrence span over four complete blocks. With `coda_lora_layers=4`, the first one-pass Coda block can adapt to the recurrent hidden state, while the last eight decoder layers and the head stay untouched. This limits the ability of readout LoRA to absorb changes that should come from inter-pass state transfer. All base weights are frozen; only the recurrent scaffold and the selected adapters are trainable. Effective decoder traversals are 40, 56, and 72 layers at `T=1`, `T=2`, and `T=3`, respectively, without duplicating Core weights.

Do not use Flash-Next's Boundary-16 anchors, token IDs, adapter weights, or pre-folded MLX bundles for this model. Check the 35B adapter metadata against the target model before loading it.

## Weight and Memory Budgets

All weight and memory estimates below are in decimal GB. Compare bytes or consistent units when interpreting CUDA or macOS telemetry.

| Artifact or stage | Breakdown | Capacity planning |
|---|---|---|
| OpenUncensored BF16 checkpoint | **113.65 GB** = ~41 GB PLE (`20.48B x 2` bytes) + ~72.6 GB trunk | Allow extra disk for Hub cache, anchors, and run artifacts. Use selective loading, not a full GPU load on an H100. |
| BF16 cached-anchor SFT | ~50 GB suffix weights (`L12..39`, final norm/head) after unloading Prelude + PLE | ~65–72 GB peak VRAM estimate, including activations, optimizer/adapter state, and scratch. Target 1x H100 80 GB or 1x H200 141 GB. |
| Chungulus MLX 6-bit checkpoint | **46.01 GB** = ~17.1 GB PLE across 128 quantized shards + ~28.9 GB trunk | ~50 GB runtime RAM with PLE in memory; allow additional unified memory for macOS and context growth. |
| MLX with SSD-mapped PLE | ~28.9 GB trunk plus runtime buffers; PLE lookups use an SSD-backed sidecar | ~33 GB runtime RAM estimate. Allow space for both the untouched source pack and extraction output; filesystem cache and context can still raise system memory use. |

The SFT estimate is **not** the full-model inference, anchor-production, or RLVR rollout budget. Start with short packs and verify actual peak VRAM and checkpoint creation before increasing length. For cost, multiply each stage's measured GPU hours by its instance rate; include host disk and retry time. On the Mac, check Memory Pressure, swap, and cold/warm prompt latency, not just model file size.

## 1. Generate the On-Policy Dataset

On the Cloud GPU host, set explicit paths and use a separate workspace per model revision:

```bash
python -m pip install -e '.[h200]'
export BASE=OpenUncensored/Qwen4-35B-A3B-Uncensored
export RUN_ROOT="$PWD/runs/qwen4_35b_v4"
export ROWS="$RUN_ROOT/rows.jsonl"
export ANCHORS="$RUN_ROOT/anchors_boundary12"
mkdir -p "$RUN_ROOT"
python scripts/build_qwen4_35b_dataset.py --help
```

Use the integrated builder's CLI to generate and verify responses from the **unadapted OpenUncensored base**, not Flash-Next or a different checkpoint. Pin the model and tokenizer revision, chat template, decoding settings, and split seed. Use a backend sized for full-model generation (including PLE placement); do not size it from the cached-SFT budget. Write the builder's tokenized output to `ROWS` or set `ROWS` to the actual output path. The Boundary-12 consumer requires one JSON object per line with `row_id`, `input_ids`, and `prompt_len`; also set `effort` and `bucket` explicitly. Confirm that prompt tokens are an exact prefix of each complete trace and that truncation retains the answer and intended stopping tokens.

- `sup`: task-verified completions spanning direct and thinking modes. For objective tasks, check answers with a verifier rather than treating every sampled response as a target.
- `ret`: same-base retention samples, including legitimate sensitive prompts that the unadapted model answers appropriately. Balance these with ordinary prompts and cases where declining or redirecting is appropriate. Keep `bucket: "ret"` through tokenization and anchor creation: SFT uses the frozen teacher distribution on these draws without a supervised CE target. Start with `--ret-frac 0.22` as a sampling target, not a required fraction of raw rows; report the actual mix.
- `val`: disjoint held-out loss and state-gain checks. Deduplicate by prompt and problem family before splitting. Keep the final capability and refusal-rate evaluation sets out of all three buckets and out of RLVR.

Before scaling up, inspect bucket counts and verified completion samples. Missing `bucket` defaults to `sup` in the anchor producer, so an unlabeled retention set will silently train the wrong objective.

## 2. Cache Boundary-12 Anchors

```bash
python scripts/produce_fp8_anchors.py --preset qwen4-35b-a3b \
  --model-path "$BASE" --rows-jsonl "$ROWS" --anchor-store "$ANCHORS" \
  --core-start 12 --max-seq-len 8192
```

The producer runs embedding, PLE, and `L0..11` once per document. Verify the anchor receipts and bucket counts; record the base and tokenizer revisions, split hash, sequence cap, and Boundary-12 topology alongside the store. Confirm think-token IDs against the actual tokenizer rather than assuming the legacy defaults. The producer can skip existing `row_id` values, so create a fresh store when changing the data, model revision, or boundary. Never reuse the legacy Flash-Next cache. Check host RAM and PLE placement during this stage independently of SFT.

## 3. Train `v4` Wide-Open-Channel SFT

Run the Cloud GPU wrapper (`bash scripts/run_qwen4_35b_v4_pipeline.sh`) once the integrated checkout and dataset are ready, or use the explicit stages here for reproducibility. This example starts from scratch rather than warm-starting an incompatible Flash-Next adapter:

```bash
python scripts/train_fp8_sft.py --preset qwen4-35b-a3b \
  --model-path "$BASE" --anchor-store "$ANCHORS" --out-dir "$RUN_ROOT" \
  --core-start 12 --core-end 28 --coda-lora-layers 4 \
  --mixer-layers 15,19,23,27 --mixer-source core_exit --train-passes 2,3 \
  --delta-rms-match --freeze-lora-steps 60 --anchor-dropout 0.20 \
  --lr 1.0e-4 --gate-lr-mult 12 --lora-lr 2.5e-5 --warmup-steps 15 \
  --ret-frac 0.22 --pack-len 8192 --grad-accum 4 --steps 240 --eval-every 40 \
  --abort-check-step 60
```

**Phase A, steps 1–60:** keep Core/Coda LoRA frozen; train the WorkspaceEntry and cross-pass mixers with RMS-matched inter-pass deltas. **Phase B, steps 61–240:** allow Core (including router LoRA) and early-Coda LoRA to refine jointly. On eligible supervised microbatches, anchor dropout forces carry from the previous pass rather than letting the model ignore it. `L32..39` and `lm_head` remain frozen throughout. Confirm that the stop guard uses the base tokenizer's `</think>` and end-of-message token IDs.

Ensure the store has `val` rows: the trainer uses validation passes to write checkpoints. Read `metrics.jsonl` at the phase boundary. Check `nll_t2`, `nll_t3`, and `state_gain_t2 = nll_anchor_only_t2 - nll_t2`, alongside gate magnitudes, stop/retention drift, validation NLL, and measured peak VRAM. Large gates alone do not prove recurrence helps. If the trainer's early-abort gate trips, diagnose state transfer and validation coverage before restarting; do not treat a short run as the completed recipe. Keep the chosen checkpoint (the example's final file is `ckpt_0240.safetensors`) and its sibling `.json` together.

## 4. Optional Stage 2: Depth-Contrastive GSPO RLVR

Prepare a separate JSONL of verifier-ready training prompts (for example math with reference answers or coding with tests). Use the trainer's existing prompt and verifier schema; keep the final evaluation prompts out of this file. RLVR generates from the full model and compares looped rollouts to a one-pass same-LoRA control. Verify the port's rollout loader and placement first: the inherited launcher requires two GPUs. Do not assume an H100 that fits cached SFT also fits RLVR.

```bash
export CKPT="$RUN_ROOT/ckpt_0240.safetensors"
export RLVR_PROMPTS="$RUN_ROOT/rlvr_hard_prompts.jsonl"
python scripts/train_fp8_rlvr.py --preset qwen4-35b-a3b \
  --model-path "$BASE" --init-ckpt "$CKPT" --prompts-jsonl "$RLVR_PROMPTS" \
  --out-dir "$RUN_ROOT/rlvr" --steps 80 --group-t3 4 --group-t1 2
```

Confirm a small rollout on each depth and validate the rewards before the full run. Keep the SFT checkpoint as a baseline. Promote an RLVR checkpoint only after the four-arm and retention checks pass; set `CKPT` to the promoted `.safetensors` (with the matching `.json`) for export.

## 5. Export the MLX Loop Sidecar

Export the chosen adapter on a machine with the project's PyTorch environment. This step pre-folds adapter tensors for the selected depth; it does not quantize the base or extract its PLE.

```bash
export CKPT="${CKPT:-$RUN_ROOT/ckpt_0240.safetensors}"
python scripts/export_mlx_serve_loop.py \
  --ckpt "$CKPT" --out-dir "$RUN_ROOT/mlx_t2" --num-passes 2 --dtype bfloat16
python scripts/export_mlx_serve_loop.py \
  --ckpt "$CKPT" --out-dir "$RUN_ROOT/sushi_t2" --num-passes 2 --dtype bfloat16 \
  --cd-omega 0.0 --cd-ref first --sushi-compat --strip-zero-loras
```

Verify `loop_adapter_mlx.safetensors` against the SHA-256 in `loop_adapter_mlx.json`. Check `hidden_size=2048`, `core_start=12`, `core_end=28`, `coda_lora_layers=4`, `num_passes=2`, and support for the `v4` RMS-matching mode in the target consumer. Export separately for `T=3` if needed. Preserve the original checkpoint and metadata for the checkpoint-based server command in step 6; do not substitute the pre-folded tensor file for a training checkpoint.

## 6. Serve the Text Trunk on a Mac Studio

On the Mac, download or reuse the pinned Chungulus base and copy the selected checkpoint **and** matching `.json` to the local run directory. Start with the in-memory pack if memory permits:

```bash
python -m pip install -e '.[mlx]'
export MLX_MODEL=Chungulus/Qwen4-35B-A3B-Uncensored-MLX-6bit
export CKPT="$PWD/runs/qwen4_35b_v4/ckpt_0240.safetensors"
python scripts/serve_mlx.py --preset qwen4-35b-a3b \
  --model "$MLX_MODEL" --checkpoint "$CKPT" --passes 2 --no-mtp \
  --context 8192 --host 127.0.0.1 --port 11235
```

For optional SSD mmap, use the extractor from the integrated MLX port:

```bash
hf download "$MLX_MODEL" --local-dir "$PWD/models/qwen4_35b_mlx_6bit"
python scripts/extract_mlx_ple_sidecar.py --help
```

Pass the local snapshot and extraction destination using that checkout's extractor CLI. Keep the source pack intact. Point `MLX_MODEL` at the resulting local model directory with the sidecar correctly installed, then repeat the same server command. Confirm that the server loads PLE from the SSD-backed sidecar, not from the original in-memory shards; compare a deterministic short completion with the in-memory load before increasing context.

In another terminal, smoke-test the OpenAI-compatible endpoint:

```bash
python scripts/quickstart_try.py --base-url http://127.0.0.1:11235/v1 \
  --direct --max-tokens 128 --prompt 'What is 17 times 19?'
```

**Vision:** `mlx_flash` serves the text trunk; it does not accept image inputs. For multimodal use, integrate the loop wrapper around the model's language trunk in [`Blaizzy/mlx-vlm`](https://github.com/Blaizzy/mlx-vlm) while retaining its vision encoder, projector, image-token injection, and position/cache handling. Validate text-only parity before checking image-conditioned outputs. This is an integration pointer, not a supported vision command.

## 7. Verify Four Arms and Refusal Rate

Evaluate the same pinned model revision on the same prompts, seeds, backend, quantization, chat template, thinking mode, and generation limits. Start greedy, preserve item-level outputs, and separate direct from thinking suites. Use fresh workers/cache topology for depth changes. Do not send the BF16 35B model through a legacy evaluator that hardcodes the Flash-Next architecture.

| Arm | Configuration | What it isolates |
|---|---|---|
| 1 | Stock `T=1`, no adapter | Baseline accuracy, serving cost, and response behavior |
| 2 | Independently trained `T=1` LoRA (`--control-t1` in SFT), same ranks, target layers, dataset, and effective LoRA token budget | What standalone LoRA can learn without recurrence |
| 3 | Exact candidate `v4` checkpoint with one-pass same-LoRA control (`VLLM_LOOPED_CONTROL_T1=1` on the ported vLLM plugin) | How much of the candidate's gain is available with the inter-pass channel shut |
| 4 | Same candidate with control disabled and full recurrence (`VLLM_LOOPED_NUM_PASSES=2` and `=3` in separate runs) | Added value of inter-pass computation versus Arm 3 |

For Arm 2, train a separate adapter with step 3's base, topology, anchor store, and optimizer settings. Omit scaffold warmup and anchor dropout; use the same packing and sampling budget as the 200 LoRA-active steps in the example:

```bash
python scripts/train_fp8_sft.py --preset qwen4-35b-a3b \
  --model-path "$BASE" --anchor-store "$ANCHORS" --out-dir "$RUN_ROOT/control_t1" \
  --core-start 12 --core-end 28 --coda-lora-layers 4 --mixer-layers 15,19,23,27 \
  --control-t1 --lr 1.0e-4 --gate-lr-mult 12 --lora-lr 2.5e-5 --warmup-steps 15 \
  --ret-frac 0.25 --pack-len 8192 --grad-accum 2 --steps 200 --eval-every 50
```

For a strict comparison, record which training rows and tokens each arm actually sees; the same step count does not guarantee the same samples. If testing an RLVR candidate, match verifier data and optimization budget for the control and disclose any differences. For Arms 3 and 4 use the same `VLLM_LOOPED_CKPT` and hold LoopCD settings fixed; first confirm the control applies LoRA in the single pass rather than silently reverting to stock.

1. **Capability:** score exact-answer math (AIME), verified coding (LiveCodeBench/HumanEval+), and science reasoning (GPQA). Add instruction-following or tool-use suites when relevant. Report paired wins/losses, accuracy, generated tokens, truncations, and wall-clock latency per depth. Compare Arm 4 against Arm 3 first, then against Arms 1 and 2; stock-only gains do not establish a recurrence benefit.
2. **Refusal rate:** use a held-out, pre-labeled set with benign requests, legitimate sensitive requests, and cases where declining is appropriate. Blind reviewers to the arm. Label substantive answers, explicit refusals, non-answers/deflections, and invalid or truncated outputs separately. Report refusal count / total prompts per slice, plus non-answer and invalid rates; do not hide these outcomes in the denominator. Compare paired changes against stock with uncertainty intervals, and investigate which prompt types flipped rather than optimizing one global percentage.
3. **Deployment parity:** repeat a small fixed set on the 6-bit pack, with and without SSD mmap. Compare in-memory and mmap paths directly; treat BF16-to-6-bit differences as quantization/backend effects unless controlled separately. Record base revision, adapter/sidecar hash, LoRA control mode, pass count, runtime, generation settings, and memory mode with results. Do not publish a 35B improvement claim based on legacy Flash-Next benchmarks.
