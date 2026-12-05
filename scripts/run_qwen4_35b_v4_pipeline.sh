#!/usr/bin/env bash
set -euo pipefail
BASE_MODEL=${BASE_MODEL:-OpenUncensored/Qwen4-35B-A3B-Uncensored}
MLX_MODEL=${MLX_MODEL:-Chungulus/Qwen4-35B-A3B-Uncensored-MLX-6bit}
RUN_ROOT=${RUN_ROOT:-runs/qwen4_35b_v4}
ROWS_JSONL=${ROWS_JSONL:-$RUN_ROOT/train_qwen4_35b_tokenized.jsonl}
ANCHORS_DIR=${ANCHORS_DIR:-$RUN_ROOT/anchors_boundary12}
PACK_LEN=${PACK_LEN:-8192}; MAX_SEQ_LEN=${MAX_SEQ_LEN:-8192}; STEPS=${STEPS:-240}
FREEZE_LORA_STEPS=${FREEZE_LORA_STEPS:-60}; RUN_CONTROL_T1=${RUN_CONTROL_T1:-0}
MIXER_SOURCE=${MIXER_SOURCE:-core_exit}; EVAL_EVERY=${EVAL_EVERY:-40}; GRAD_ACCUM=${GRAD_ACCUM:-4}
LR=${LR:-1.0e-4}; GATE_LR_MULT=${GATE_LR_MULT:-12}; WARMUP_STEPS=${WARMUP_STEPS:-15}
RET_FRAC=${RET_FRAC:-0.22}; ANCHOR_DROPOUT=${ANCHOR_DROPOUT:-0.20}
RUN_STAGE2_RLVR=${RUN_STAGE2_RLVR:-0}; DRY_RUN=${DRY_RUN:-0}
printf -v default_ckpt '%s/ckpt_%04d.safetensors' "$RUN_ROOT" "$STEPS"
CKPT=${CKPT:-$default_ckpt}; RLVR_PROMPTS=${RLVR_PROMPTS:-$RUN_ROOT/rlvr_hard_prompts.jsonl}
run() { printf '+ '; printf '%q ' "$@"; printf '\n'; if [[ $DRY_RUN != 1 ]]; then "$@"; fi; }
echo 'Step 1: Boundary-12 anchors'
run python scripts/produce_fp8_anchors.py --preset qwen4-35b-a3b --model-path "$BASE_MODEL" --rows-jsonl "$ROWS_JSONL" --anchor-store "$ANCHORS_DIR" --core-start 12 --max-seq-len "$MAX_SEQ_LEN"
common=(--preset qwen4-35b-a3b --model-path "$BASE_MODEL" --anchor-store "$ANCHORS_DIR" --core-start 12 --core-end 28 --coda-lora-layers 4 --mixer-layers 15,19,23,27 --mixer-source "$MIXER_SOURCE" --lr "$LR" --gate-lr-mult "$GATE_LR_MULT" --lora-lr 2.5e-5 --warmup-steps "$WARMUP_STEPS" --ret-frac "$RET_FRAC" --pack-len "$PACK_LEN" --grad-accum "$GRAD_ACCUM" --eval-every "$EVAL_EVERY")
echo 'Step 2: two-phase SFT'
run python scripts/train_fp8_sft.py "${common[@]}" --out-dir "$RUN_ROOT" --train-passes 2,3 --delta-rms-match --freeze-lora-steps "$FREEZE_LORA_STEPS" --anchor-dropout "$ANCHOR_DROPOUT" --steps "$STEPS" --abort-check-step "$FREEZE_LORA_STEPS"
if [[ $RUN_CONTROL_T1 == 1 ]]; then
  echo 'Step 3: T=1 control (set CONTROL_STEPS to match the LoRA-active budget)'
  control_steps=$((STEPS - FREEZE_LORA_STEPS)); (( control_steps > 0 )) || { echo 'No LoRA-active steps for control' >&2; exit 1; }
  # Preserve the legacy 200-step control default; override for a matched token budget.
  CONTROL_STEPS=${CONTROL_STEPS:-200}
  run python scripts/train_fp8_sft.py "${common[@]}" --out-dir "$RUN_ROOT/control_t1" --control-t1 --steps "$CONTROL_STEPS"
fi
if [[ $RUN_STAGE2_RLVR == 1 ]]; then
  echo 'Step 4: RLVR (review and promote checkpoint separately)'
  run python scripts/train_fp8_rlvr.py --preset qwen4-35b-a3b --model-path "$BASE_MODEL" --init-ckpt "$CKPT" --prompts-jsonl "$RLVR_PROMPTS" --out-dir "$RUN_ROOT/rlvr" --steps 80 --group-t3 4 --group-t1 2
fi
echo 'Step 5: export SFT checkpoint'
run python scripts/export_mlx_serve_loop.py --ckpt "$CKPT" --out-dir "$RUN_ROOT/mlx_t2" --num-passes 2 --dtype bfloat16
run python scripts/export_mlx_serve_loop.py --ckpt "$CKPT" --out-dir "$RUN_ROOT/sushi_t2" --num-passes 2 --dtype bfloat16 --cd-omega 0.0 --cd-ref first --sushi-compat --strip-zero-loras
if [[ -f scripts/check_loop_sidecar.py ]]; then
  run python scripts/check_loop_sidecar.py "$RUN_ROOT/sushi_t2"
fi
echo 'Step 6: Mac Studio serve and four-arm verification'
printf 'python scripts/serve_mlx.py --preset qwen4-35b-a3b --model %q --checkpoint %q --passes 2 --no-mtp --context 8192 --host 127.0.0.1 --port 11235\n' "$MLX_MODEL" "$CKPT"
echo 'python scripts/quickstart_try.py --base-url http://127.0.0.1:11235/v1 --direct --max-tokens 128 --prompt "What is 17 times 19?"'
echo 'Compare stock T=1, independently trained control T=1, candidate VLLM_LOOPED_CONTROL_T1=1, and candidate VLLM_LOOPED_NUM_PASSES=2/3; see docs/QWEN4_35B_UNCENSORED_PORT.md.'
