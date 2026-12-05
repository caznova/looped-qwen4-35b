#!/usr/bin/env bash
# ==============================================================================
# Looped Qwen3.8-Flash-Next — One-Command NVIDIA CUDA (`vLLM 0.34+`) Installer
# ==============================================================================
# Auto-detects NVIDIA GPU count & VRAM (`1x H200/B200` FP8, `2x 80GB+` FP8 TP=2,
# or `1x 80GB+` / `2x 48GB` NVFP4), installs `vllm==0.34.0` (`cu130` wheel) and
# our zero-fork `loopedqwen-next` plugin (preserving `vLLM`'s exact PyTorch build),
# pre-caches the 268 MB Merged Adapter (`ckpt_final.safetensors`), writes
# `~/.local/bin/looped-qwen-next-cuda`, and starts `vllm serve` (or `--test`!).
#
# Usage:
#   # Launch OpenAI server on :8000 (`--engram-config '{"cpu_offload": true}'`):
#   curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen-next/main/install_cuda.sh | bash
#
#   # Launch server in background, run a one-shot test prompt, and print tok/s:
#   curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen-next/main/install_cuda.sh | bash -s -- --test
# ==============================================================================
set -euo pipefail

GITHUB_REPO="jasontitus/loopedqwen-next"
VLLM_VERSION="${VLLM_VERSION:-0.34.0}"
VLLM_CU130_INDEX="https://wheels.vllm.ai/0.34.0/cu130"

MODE="serve"          # serve | test
MODEL_CHOICE="auto"   # auto | fp8 | nvfp4 | bf16 | <explicit HF repo>
CKPT_SPEC="sliderforthewin/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors"
VARIANT="merged"      # merged | sft_v21_direct | alesha_v3
NUM_PASSES=""         # "" -> 2 for merged, 3 for sft_v21_direct
CD_OMEGA=""
TP_SIZE="auto"
MAX_MODEL_LEN=""
GPU_MEM_UTIL=""
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
START_SERVER="1"
SKIP_MODELS="0"
DIRECT_FLAG=""
DRY_RUN="0"
INSTALL_ROOT="${LOOPED_QWEN_NEXT_HOME:-$HOME/.looped-qwen-next}"

usage() {
  cat <<'EOF'
Usage: install_cuda.sh [options]

Launch modes:
  (default)              Start vLLM OpenAI-compatible server on http://0.0.0.0:8000/v1
  --test                 Start server temporarily, run a live test prompt + tok/s, and exit

Model & runtime options:
  --fp8                  Force FP8 base model (Qwen/Qwen3.8-Flash-Next-FP8; 1x >=135 GB or 2x >=80 GB)
  --nvfp4                Force NVFP4 base model (nvidia/Qwen3.8-Flash-Next-NVFP4; 1x >=80 GB or 2x >=48 GB)
  --bf16                 Force BF16 base model (Qwen/Qwen3.8-Flash-Next)
  --model <repo|dir>     Explicit HuggingFace model ID or local checkpoint directory
  --variant <name>       Adapter variant: merged (default, T=2), sft_v21_direct (T=3), alesha_v3
  --ckpt <spec>          Explicit local .safetensors or HF repo:file spec
  --passes <1..8>        Recurrent core passes T (default: 2 for merged)
  --omega <float>        LoopCD-Hidden extrapolation weight (default: 0.0 at T=2, 0.15 at T>=3)
  --tp <1|2>             Tensor parallel size (auto-detected from GPU count & VRAM)
  --max-model-len <n>    Maximum context length (auto-tuned for VRAM)
  --gpu-mem <0..1>       vLLM --gpu-memory-utilization (auto-tuned for VRAM)
  --direct               Use Direct (non-<think>) mode when running --test
  --port <n>             vLLM OpenAI server port (default: 8000)
  --host <ip>            vLLM bind address (default: 0.0.0.0)
  --no-start             Install plugin, pre-cache adapter, & write launcher without starting server
  --skip-models          Install plugin & launcher only (skip pre-caching adapter)
  --dry-run              Detect GPUs & print planned vLLM command without installing anything
  -h, --help             Show this help message
EOF
}

need_arg() {
  if (( $1 < 2 )); then
    echo "ERROR: $2 requires a value." >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --serve) MODE="serve"; shift ;;
    --test|--smoke) MODE="test"; shift ;;
    --fp8) MODEL_CHOICE="fp8"; shift ;;
    --nvfp4) MODEL_CHOICE="nvfp4"; shift ;;
    --bf16) MODEL_CHOICE="bf16"; shift ;;
    --model) need_arg "$#" "$1"; MODEL_CHOICE="$2"; shift 2 ;;
    --variant) need_arg "$#" "$1"; VARIANT="$2"; shift 2 ;;
    --ckpt) need_arg "$#" "$1"; CKPT_SPEC="$2"; VARIANT="custom"; shift 2 ;;
    --passes) need_arg "$#" "$1"; NUM_PASSES="$2"; shift 2 ;;
    --omega) need_arg "$#" "$1"; CD_OMEGA="$2"; shift 2 ;;
    --tp) need_arg "$#" "$1"; TP_SIZE="$2"; shift 2 ;;
    --max-model-len) need_arg "$#" "$1"; MAX_MODEL_LEN="$2"; shift 2 ;;
    --gpu-mem) need_arg "$#" "$1"; GPU_MEM_UTIL="$2"; shift 2 ;;
    --direct|--no-thinking) DIRECT_FLAG="--direct"; shift ;;
    --port) need_arg "$#" "$1"; PORT="$2"; shift 2 ;;
    --host) need_arg "$#" "$1"; HOST="$2"; shift 2 ;;
    --no-start) START_SERVER="0"; shift ;;
    --skip-models) SKIP_MODELS="1"; START_SERVER="0"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

case "$VARIANT" in
  merged|default|v3.1)
    CKPT_SPEC="sliderforthewin/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors"
    [[ -z "$NUM_PASSES" ]] && NUM_PASSES="2"
    ;;
  sft_v21_direct)
    CKPT_SPEC="sliderforthewin/Looped-Qwen3.8-Flash-Next:sft_v21_direct/ckpt_0024.safetensors"
    [[ -z "$NUM_PASSES" ]] && NUM_PASSES="3"
    ;;
  alesha_v3)
    CKPT_SPEC="alesha-pro/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors"
    [[ -z "$NUM_PASSES" ]] && NUM_PASSES="2"
    ;;
  custom)
    [[ -z "$NUM_PASSES" ]] && NUM_PASSES="2"
    ;;
  *)
    echo "ERROR: Unknown --variant '$VARIANT' (choose merged, sft_v21_direct, or alesha_v3)." >&2
    exit 1
    ;;
esac

if ! [[ "$NUM_PASSES" =~ ^[1-8]$ ]]; then
  echo "ERROR: --passes must be an integer in 1..8, got '$NUM_PASSES'." >&2
  exit 1
fi

if [[ -z "$CD_OMEGA" ]]; then
  if [[ "$VARIANT" == "sft_v21_direct" ]]; then
    CD_OMEGA="0.15"
  else
    CD_OMEGA="0.0"
  fi
fi

GPU_COUNT=0
PER_GPU_MB=0
GPU_NAME="none"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_COUNT="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | wc -l | tr -d ' ')"
  if (( GPU_COUNT > 0 )); then
    PER_GPU_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ')"
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)"
  fi
fi
PER_GPU_GB=$(( PER_GPU_MB / 1024 ))

# Auto-select model & TP based on detected GPUs (with CPU PLE offload enabled)
DTYPE_ARGS=()
if [[ "$MODEL_CHOICE" == "auto" ]]; then
  if (( GPU_COUNT == 0 || PER_GPU_GB >= 135 )); then
    BASE_MODEL="Qwen/Qwen3.8-Flash-Next-FP8"
    [[ "$TP_SIZE" == "auto" ]] && TP_SIZE="1"
    [[ -z "$GPU_MEM_UTIL" ]] && GPU_MEM_UTIL="0.965"
    [[ -z "$MAX_MODEL_LEN" ]] && MAX_MODEL_LEN="26624"
  elif (( GPU_COUNT >= 2 && PER_GPU_GB >= 75 )); then
    BASE_MODEL="Qwen/Qwen3.8-Flash-Next-FP8"
    [[ "$TP_SIZE" == "auto" ]] && TP_SIZE="2"
    [[ -z "$GPU_MEM_UTIL" ]] && GPU_MEM_UTIL="0.92"
    [[ -z "$MAX_MODEL_LEN" ]] && MAX_MODEL_LEN="32768"
  elif (( PER_GPU_GB >= 75 )); then
    BASE_MODEL="nvidia/Qwen3.8-Flash-Next-NVFP4"
    [[ "$TP_SIZE" == "auto" ]] && TP_SIZE="1"
    [[ -z "$GPU_MEM_UTIL" ]] && GPU_MEM_UTIL="0.94"
    [[ -z "$MAX_MODEL_LEN" ]] && MAX_MODEL_LEN="32768"
  elif (( GPU_COUNT >= 2 && PER_GPU_GB >= 44 )); then
    BASE_MODEL="nvidia/Qwen3.8-Flash-Next-NVFP4"
    [[ "$TP_SIZE" == "auto" ]] && TP_SIZE="2"
    [[ -z "$GPU_MEM_UTIL" ]] && GPU_MEM_UTIL="0.92"
    [[ -z "$MAX_MODEL_LEN" ]] && MAX_MODEL_LEN="24576"
  else
    BASE_MODEL="Qwen/Qwen3.8-Flash-Next-FP8"
    [[ "$TP_SIZE" == "auto" ]] && TP_SIZE="1"
    [[ -z "$GPU_MEM_UTIL" ]] && GPU_MEM_UTIL="0.95"
    [[ -z "$MAX_MODEL_LEN" ]] && MAX_MODEL_LEN="26624"
  fi
elif [[ "$MODEL_CHOICE" == "fp8" ]]; then
  BASE_MODEL="Qwen/Qwen3.8-Flash-Next-FP8"
  if [[ "$TP_SIZE" == "auto" ]]; then
    if (( GPU_COUNT >= 2 && PER_GPU_GB < 135 )); then TP_SIZE="2"; else TP_SIZE="1"; fi
  fi
elif [[ "$MODEL_CHOICE" == "nvfp4" ]]; then
  BASE_MODEL="nvidia/Qwen3.8-Flash-Next-NVFP4"
  [[ "$TP_SIZE" == "auto" ]] && TP_SIZE="1"
elif [[ "$MODEL_CHOICE" == "bf16" ]]; then
  BASE_MODEL="Qwen/Qwen3.8-Flash-Next"
  DTYPE_ARGS=(--dtype bfloat16)
  [[ "$TP_SIZE" == "auto" ]] && TP_SIZE="2"
else
  BASE_MODEL="$MODEL_CHOICE"
  [[ "$TP_SIZE" == "auto" ]] && TP_SIZE="1"
fi

[[ -z "$GPU_MEM_UTIL" ]] && GPU_MEM_UTIL="0.95"
[[ -z "$MAX_MODEL_LEN" ]] && MAX_MODEL_LEN="26624"

echo "========================================================================"
echo " Looped Qwen3.8-Flash-Next — NVIDIA CUDA (vLLM ${VLLM_VERSION}) Setup"
echo "========================================================================"
echo "  Detected GPUs           : ${GPU_COUNT}x ${GPU_NAME} (${PER_GPU_GB} GB each)"
echo "  Selected Base Model     : ${BASE_MODEL} (TP=${TP_SIZE}, max_len=${MAX_MODEL_LEN}, gpu_mem=${GPU_MEM_UTIL})"
echo "  PLE 51.2B Table         : CPU pinned offload (--engram-config '{\"cpu_offload\": true}')"
echo "  Looped Adapter          : ${CKPT_SPEC} (T=${NUM_PASSES}, omega=${CD_OMEGA})"
echo "  OpenAI Endpoint         : http://${HOST}:${PORT}/v1"
echo "  Launcher Path           : $HOME/.local/bin/looped-qwen-next-cuda"
echo "========================================================================"

if (( GPU_COUNT == 0 )) && [[ "$DRY_RUN" == "0" && "$START_SERVER" == "1" ]]; then
  echo "WARNING: nvidia-smi did not detect an NVIDIA GPU. Switching to --no-start (install only)."
  START_SERVER="0"
fi

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[dry-run] Planned launch command:"
  echo "  VLLM_LOOPED_CKPT='${CKPT_SPEC}' VLLM_LOOPED_NUM_PASSES=${NUM_PASSES} VLLM_LOOPED_CD_OMEGA=${CD_OMEGA} \\"
  echo "  vllm serve ${BASE_MODEL} --hf-overrides '{\"architectures\":[\"LoopedQwen4ExpForCausalLM\"]}' \\"
  echo "    --engram-config '{\"cpu_offload\": true}' --tensor-parallel-size ${TP_SIZE} \\"
  echo "    --gpu-memory-utilization ${GPU_MEM_UTIL} --max-model-len ${MAX_MODEL_LEN} --host ${HOST} --port ${PORT}"
  exit 0
fi

PY_BIN="${PYTHON:-$(command -v python3 || command -v python || true)}"
if [[ -z "$PY_BIN" ]]; then
  echo "ERROR: python3 not found on PATH." >&2
  exit 1
fi

SCRIPT_SOURCE_DIR=""
if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
  SCRIPT_SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

mkdir -p "$INSTALL_ROOT/scripts" "$HOME/.local/bin"
if [[ -n "$SCRIPT_SOURCE_DIR" && -f "$SCRIPT_SOURCE_DIR/scripts/quickstart_try.py" ]]; then
  cp "$SCRIPT_SOURCE_DIR/scripts/quickstart_try.py" "$INSTALL_ROOT/scripts/quickstart_try.py"
else
  curl -fsSL --retry 3 \
    -o "$INSTALL_ROOT/scripts/quickstart_try.py" \
    "https://raw.githubusercontent.com/${GITHUB_REPO}/main/scripts/quickstart_try.py"
fi
chmod +x "$INSTALL_ROOT/scripts/quickstart_try.py"

if ! "$PY_BIN" -c "import vllm, vllm.models.qwen4_exp" >/dev/null 2>&1; then
  echo "==> [1/3] Installing vLLM ${VLLM_VERSION} (with qwen4_exp CUDA 13 kernels)..."
  "$PY_BIN" -m pip install --upgrade --extra-index-url "$VLLM_CU130_INDEX" "vllm==${VLLM_VERSION}" hf_transfer
else
  echo "==> [1/3] Found existing vLLM with qwen4_exp support in $PY_BIN; ensuring hf_transfer..."
  "$PY_BIN" -m pip install --quiet --upgrade hf_transfer "huggingface_hub>=0.26.0" "safetensors>=0.4.5"
fi

echo "==> [2/3] Installing zero-fork loopedqwen-next vLLM plugin (--no-deps to preserve vLLM PyTorch)..."
if [[ -n "$SCRIPT_SOURCE_DIR" && -f "$SCRIPT_SOURCE_DIR/pyproject.toml" ]]; then
  "$PY_BIN" -m pip install --no-deps -e "$SCRIPT_SOURCE_DIR"
else
  "$PY_BIN" -m pip install --no-deps --upgrade "git+https://github.com/${GITHUB_REPO}.git"
fi

CACHED_CKPT="$CKPT_SPEC"
if [[ "$SKIP_MODELS" == "0" ]]; then
  echo "==> Pre-caching 268 MB Looped Qwen3.8-Flash-Next adapter from HuggingFace..."
  CACHED_CKPT="$(HF_HUB_ENABLE_HF_TRANSFER=1 "$PY_BIN" -c "
from vllm_looped_qwen4_exp.modeling_looped_qwen4_exp import resolve_vllm_ckpt_spec
p, _ = resolve_vllm_ckpt_spec('${CKPT_SPEC}')
print(p)
")"
  echo "    Cached adapter at: $CACHED_CKPT"
fi

LAUNCHER="$HOME/.local/bin/looped-qwen-next-cuda"
DTYPE_STR="${DTYPE_ARGS[*]:-}"
cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_ENABLE_HF_TRANSFER="\${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export VLLM_LOOPED_CKPT="\${VLLM_LOOPED_CKPT:-$CACHED_CKPT}"
export VLLM_LOOPED_NUM_PASSES="\${VLLM_LOOPED_NUM_PASSES:-$NUM_PASSES}"
export VLLM_LOOPED_CD_OMEGA="\${VLLM_LOOPED_CD_OMEGA:-$CD_OMEGA}"

SUBCMD="serve"
if [[ \$# -gt 0 ]]; then
  case "\$1" in
    serve|test|smoke) SUBCMD="\$1"; shift ;;
  esac
fi

if [[ "\$SUBCMD" == "test" || "\$SUBCMD" == "smoke" ]]; then
  exec "$PY_BIN" "$INSTALL_ROOT/scripts/quickstart_try.py" --base-url "http://127.0.0.1:$PORT/v1" "\$@"
fi

MODEL="$BASE_MODEL"
TP="$TP_SIZE"
MAX_LEN="$MAX_MODEL_LEN"
GMEM="$GPU_MEM_UTIL"
PORT="$PORT"
HOST="$HOST"
DTYPE_FLAG="$DTYPE_STR"
EXTRA=()

_need_arg() {
  if (( \$1 < 2 )); then
    echo "ERROR: \$2 requires a value." >&2
    exit 1
  fi
}

while [[ \$# -gt 0 ]]; do
  case "\$1" in
    --passes) _need_arg "\$#" "\$1"; export VLLM_LOOPED_NUM_PASSES="\$2"; shift 2 ;;
    --passes=*) export VLLM_LOOPED_NUM_PASSES="\${1#*=}"; shift ;;
    --omega) _need_arg "\$#" "\$1"; export VLLM_LOOPED_CD_OMEGA="\$2"; shift 2 ;;
    --omega=*) export VLLM_LOOPED_CD_OMEGA="\${1#*=}"; shift ;;
    --ckpt) _need_arg "\$#" "\$1"; export VLLM_LOOPED_CKPT="\$2"; shift 2 ;;
    --ckpt=*) export VLLM_LOOPED_CKPT="\${1#*=}"; shift ;;
    --model) _need_arg "\$#" "\$1"; MODEL="\$2"; shift 2 ;;
    --model=*) MODEL="\${1#*=}"; shift ;;
    --fp8) MODEL="Qwen/Qwen3.8-Flash-Next-FP8"; DTYPE_FLAG=""; shift ;;
    --nvfp4) MODEL="nvidia/Qwen3.8-Flash-Next-NVFP4"; DTYPE_FLAG=""; shift ;;
    --bf16) MODEL="Qwen/Qwen3.8-Flash-Next"; DTYPE_FLAG="--dtype bfloat16"; shift ;;
    --tp|-tp) _need_arg "\$#" "\$1"; TP="\$2"; shift 2 ;;
    --tp=*|-tp=*) TP="\${1#*=}"; shift ;;
    --max-model-len) _need_arg "\$#" "\$1"; MAX_LEN="\$2"; shift 2 ;;
    --gpu-mem|--gpu-memory-utilization) _need_arg "\$#" "\$1"; GMEM="\$2"; shift 2 ;;
    --port) _need_arg "\$#" "\$1"; PORT="\$2"; shift 2 ;;
    --host) _need_arg "\$#" "\$1"; HOST="\$2"; shift 2 ;;
    *) EXTRA+=("\$1"); shift ;;
  esac
done

CMD=(
  "$PY_BIN" -m vllm.entrypoints.openai.api_server
  --model "\$MODEL"
  --hf-overrides '{"architectures":["LoopedQwen4ExpForCausalLM"]}'
  --engram-config '{"cpu_offload": true}'
  --trust-remote-code
  --attention-config '{"indexer_kv_dtype": "fp8"}'
  --additional-config '{"gdn_prefill_backend": "triton"}'
  --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}'
  --tensor-parallel-size "\$TP"
  --gpu-memory-utilization "\$GMEM"
  --max-num-batched-tokens 16384
  --max-num-seqs 64
  --max-model-len "\$MAX_LEN"
  --host "\$HOST"
  --port "\$PORT"
)
if [[ -n "\$DTYPE_FLAG" ]]; then
  # shellcheck disable=SC2206
  CMD+=(\$DTYPE_FLAG)
fi
if (( \${#EXTRA[@]} > 0 )); then
  CMD+=("\${EXTRA[@]}")
fi

echo "Launching Looped Qwen3.8-Flash-Next on vLLM (T=\$VLLM_LOOPED_NUM_PASSES, omega=\$VLLM_LOOPED_CD_OMEGA, ckpt=\$VLLM_LOOPED_CKPT)..."
exec "\${CMD[@]}"
EOF
chmod +x "$LAUNCHER"

echo "==> [3/3] Installed CUDA launcher: $LAUNCHER"
echo "    • Start vLLM server  : $LAUNCHER"
echo "    • Send smoke prompt  : $LAUNCHER test"
echo "    • Switch pass count  : $LAUNCHER --passes 3 --omega 0.15"

if [[ "$START_SERVER" == "1" ]]; then
  if [[ "$MODE" == "test" ]]; then
    echo ""
    echo "==> Starting temporary vLLM server for --test smoke check..."
    "$LAUNCHER" &
    SRV_PID=$!
    trap 'kill "$SRV_PID" 2>/dev/null || true' EXIT
    for _ in $(seq 1 300); do
      if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        break
      fi
      sleep 2
    done
    "$PY_BIN" "$INSTALL_ROOT/scripts/quickstart_try.py" --base-url "http://127.0.0.1:${PORT}/v1" ${DIRECT_FLAG}
    exit 0
  fi
  echo ""
  exec "$LAUNCHER"
fi
