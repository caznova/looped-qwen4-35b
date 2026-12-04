#!/usr/bin/env bash
set -euo pipefail
BASE_MODEL=${BASE_MODEL:-OpenUncensored/Qwen4-35B-A3B-Uncensored}
MLX_MODEL=${MLX_MODEL:-Chungulus/Qwen4-35B-A3B-Uncensored-MLX-6bit}
RUN_ROOT=${RUN_ROOT:-runs/qwen4_35b_v4}
ROWS_JSONL=${ROWS_JSONL:-$RUN_ROOT/train_qwen4_35b_tokenized.jsonl}
ANCHORS_DIR=${ANCHORS_DIR:-$RUN_ROOT/anchors_boundary12}
PACK_LEN=${PACK_LEN:-8192}; MAX_SEQ_LEN=${MAX_SEQ_LEN:-8192}; STEPS=${STEPS:-350}
FREEZE_LORA_STEPS=${FREEZE_LORA_STEPS:-150}; RUN_CONTROL_T1=${RUN_CONTROL_T1:-0}
RUN_STAGE2_RLVR=${RUN_STAGE2_RLVR:-0}; DRY_RUN=${DRY_RUN:-0}
printf -v default_ckpt '%s/ckpt_%04d.safetensors' "$RUN_ROOT" "$STEPS"
CKPT=${CKPT:-$default_ckpt}; RLVR_PROMPTS=${RLVR_PROMPTS:-$RUN_ROOT/rlvr_hard_prompts.jsonl}
run() { printf '+ '; printf '%q ' "$@"; printf '\n'; if [[ $DRY_RUN != 1 ]]; then "$@"; fi; }
echo 'Step 1: Boundary-12 anchors'
run python scripts/produce_fp8_anchors.py --preset qwen4-35b-a3b --model-path "$BASE_MODEL" --rows-jsonl "$ROWS_JSONL" --anchor-store "$ANCHORS_DIR" --core-start 12 --max-seq-len "$MAX_SEQ_LEN"
common=(--preset qwen4-35b-a3b --model-path "$BASE_MODEL" --anchor-store "$ANCHORS_DIR" --core-start 12 --core-end 28 --coda-lora-layers 4 --mixer-layers 15,19,23,27 --lr 2.5e-4 --gate-lr-mult 10 --lora-lr 2.5e-5 --warmup-steps 25 --ret-frac 0.25 --pack-len "$PACK_LEN" --grad-accum 2 --eval-every 50)
echo 'Step 2: two-phase SFT'
run python scripts/train_fp8_sft.py "${common[@]}" --out-dir "$RUN_ROOT" --train-passes 2,3 --delta-rms-match --freeze-lora-steps "$FREEZE_LORA_STEPS" --anchor-dropout 0.25 --steps "$STEPS" --abort-check-step 150
if [[ $RUN_CONTROL_T1 == 1 ]]; then
  echo 'Step 3: matched T=1 control'
  control_steps=$((STEPS - FREEZE_LORA_STEPS)); (( control_steps > 0 )) || { echo 'No LoRA-active steps for control' >&2; exit 1; }
  run python scripts/train_fp8_sft.py "${common[@]}" --out-dir "$RUN_ROOT/control_t1" --control-t1 --steps "$control_steps"
fi
if [[ $RUN_STAGE2_RLVR == 1 ]]; then
  echo 'Step 4: RLVR (review and promote checkpoint separately)'
  run python scripts/train_fp8_rlvr.py --preset qwen4-35b-a3b --model-path "$BASE_MODEL" --init-ckpt "$CKPT" --prompts-jsonl "$RLVR_PROMPTS" --out-dir "$RUN_ROOT/rlvr" --steps 80 --group-t3 4 --group-t1 2
fi
echo 'Step 5: export SFT checkpoint'
run python scripts/export_mlx_serve_loop.py --ckpt "$CKPT" --out-dir "$RUN_ROOT/mlx_t2" --num-passes 2 --dtype bfloat16
echo 'Step 6: Mac Studio serve and four-arm verification'
printf 'python scripts/serve_mlx.py --preset qwen4-35b-a3b --model %q --checkpoint %q --passes 2 --no-mtp --context 8192 --host 127.0.0.1 --port 11235\n' "$MLX_MODEL" "$CKPT"
echo 'python scripts/quickstart_try.py --base-url http://127.0.0.1:11235/v1 --direct --max-tokens 128 --prompt "What is 17 times 19?"'
echo 'Compare stock T=1, independently trained control T=1, candidate VLLM_LOOPED_CONTROL_T1=1, and candidate VLLM_LOOPED_NUM_PASSES=2/3; see docs/QWEN4_35B_UNCENSORED_PORT.md.'
