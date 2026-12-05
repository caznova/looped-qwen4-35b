import importlib.util
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pod_orchestrator_v2", ROOT / "scripts/run_qwen4_35b_full_on_pod.py")
pod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pod)


def test_vllm_attempts():
    fast, engram, base = pod.build_vllm_launch_attempts(
        "/model", served_name="model", port=1234, max_model_len=8192
    )
    assert fast[:len(base)] == engram[:len(base)] == base
    assert fast[fast.index("--engram-config") + 1] == '{"cpu_offload": true}'
    assert json.loads(fast[fast.index("--attention-config") + 1]) == {"indexer_kv_dtype": "fp8"}
    assert json.loads(fast[fast.index("--additional-config") + 1]) == {"gdn_prefill_backend": "triton"}
    assert json.loads(fast[fast.index("--compilation-config") + 1]) == {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
    assert fast[fast.index("--max-num-seqs") + 1] == "104"
    assert fast[fast.index("--max-num-batched-tokens") + 1] == "16384"
    assert "--no-enable-prefix-caching" in fast
    assert engram[len(base):] == ["--engram-config", '{"cpu_offload": true}']
    assert "--engram-config" not in base


def test_best_checkpoint(tmp_path):
    for step, val in [(40, {"nll_t3": 1.0}), (80, {"nll_t3": 2.0}), (120, {"nll_t2": 1.5})]:
        (tmp_path / f"ckpt_{step:04d}.safetensors").touch()
        (tmp_path / f"ckpt_{step:04d}.json").write_text(json.dumps({"val": val}))
    assert pod._pick_best_sft_checkpoint(tmp_path).name == "ckpt_0040.safetensors"
    (tmp_path / "ckpt_best.safetensors").touch()
    assert pod._pick_best_sft_checkpoint(tmp_path).name == "ckpt_best.safetensors"


def test_shell_pipeline():
    pipeline = ROOT / "scripts/run_qwen4_35b_v4_pipeline.sh"
    subprocess.run(["bash", "-n", str(pipeline)], check=True)
    subprocess.run(["bash", "-n", str(ROOT / "install_cuda.sh")], check=True)
    result = subprocess.run(["bash", str(pipeline)], cwd=ROOT, env={**os.environ, "DRY_RUN": "1", "MIXER_SOURCE": "core_exit"}, text=True, capture_output=True, check=True)
    for flag in ("--mixer-source core_exit", "--coda-lora-layers 4", "--sushi-compat", "--strip-zero-loras"):
        assert flag in result.stdout
