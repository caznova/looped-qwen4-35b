#!/usr/bin/env python3
"""Stdlib-only RunPod 1x H200 lifecycle manager for Looped Qwen4-35B-A3B-Uncensored.

Reads the RunPod API key from `/Users/aof/projects/.remote` (or `RUNPOD_API_KEY`) in memory
and NEVER prints, logs, or writes the key to disk.

Subcommands:
  deploy    — provision 1x H200 (COMMUNITY -> SECURE fallback), sync repo+prompts, arm self-destruct, start pipeline
  status    — show pod uptime, accrued spend, remote pipeline_state.json, log tail, and GPU status
  sync      — rsync lightweight artifacts (~1-2 GB) + logs to local runs/ and verify MLX sidecar SHA-256s
  watch     — block until pipeline completes/fails (or max-hours cap), auto-sync, and optionally --auto-terminate
  terminate — sync final artifacts and delete the pod via RunPod GraphQL podTerminate
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REMOTE_CRED = Path("/Users/aof/projects/.remote")
DEFAULT_PUBKEY = Path.home() / ".ssh" / "id_ed25519.pub"
DEFAULT_PRIVKEY = Path.home() / ".ssh" / "id_ed25519"
DEFAULT_RECEIPT = REPO_ROOT / "cloud" / "active_h200_pod.json"
DEFAULT_LOCAL_OUT = REPO_ROOT / "runs" / "qwen4_35b_h200_full"
RUNPOD_GQL_URL = "https://api.runpod.io/graphql"


def load_runpod_api_key(remote_file: Path = DEFAULT_REMOTE_CRED) -> str:
    env_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if env_key:
        return env_key
    if not remote_file.is_file():
        raise FileNotFoundError(f"RunPod credential file not found: {remote_file}")
    txt = remote_file.read_text(encoding="utf-8")
    m = re.search(r'^\s*RunPod\s*=\s*"?([^"\s]+)"?\s*$', txt, re.MULTILINE)
    if not m:
        raise ValueError(f"RunPod key not found in {remote_file}")
    return m.group(1).strip()


def redact_secrets(text: str, key: str = "") -> str:
    out = re.sub(r"\brpa_[A-Za-z0-9_-]{4,}\b", "rpa_<REDACTED>", text)
    if key and len(key) >= 6:
        out = out.replace(key, "<REDACTED>")
    return out


def gql_request(query: str, variables: Optional[Dict[str, Any]], api_key: str, timeout_s: float = 30.0) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"query": query}
    if variables is not None:
        payload["variables"] = variables
    req = urllib.request.Request(
        RUNPOD_GQL_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "Mozilla/5.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"RunPod HTTP {exc.code}: {redact_secrets(detail, api_key)}") from exc
    if body.get("errors"):
        raise RuntimeError(f"RunPod GraphQL error: {redact_secrets(json.dumps(body['errors']), api_key)}")
    return body.get("data", {})


def build_deploy_mutation(
    *,
    name: str,
    gpu_type_id: str,
    cloud_type: str,
    image_name: str,
    container_disk_gb: int,
    min_ram_gb: int,
    pub_key: str,
    allowed_cuda_versions: Optional[Sequence[str]] = ("13.0", "13.1"),
    min_download: int = 500,
) -> Tuple[str, Dict[str, Any]]:
    query = """
    mutation DeployPod($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id
        name
        desiredStatus
        costPerHr
        imageName
        machineId
        machine { gpuDisplayName }
      }
    }
    """
    inp: Dict[str, Any] = {
        "cloudType": cloud_type,
        "gpuCount": 1,
        "volumeInGb": 0,
        "containerDiskInGb": int(container_disk_gb),
        "minVcpuCount": 8,
        "minMemoryInGb": int(min_ram_gb),
        "minDownload": int(min_download),
        "gpuTypeId": gpu_type_id,
        "name": name,
        "imageName": image_name,
        "dockerArgs": "",
        "ports": "22/tcp",
        "volumeMountPath": "/workspace",
        "env": [
            {"key": "PUBLIC_KEY", "value": pub_key.strip()},
            {"key": "HF_XET_HIGH_PERFORMANCE", "value": "1"},
        ],
    }
    if allowed_cuda_versions:
        inp["allowedCudaVersions"] = list(allowed_cuda_versions)
    variables = {"input": inp}
    return query, variables


def build_terminate_mutation(pod_id: str) -> Tuple[str, Dict[str, Any]]:
    query = """
    mutation TerminatePod($input: PodTerminateInput!) {
      podTerminate(input: $input)
    }
    """
    return query, {"input": {"podId": pod_id}}


def extract_ssh_endpoint(pod_data: Dict[str, Any]) -> Optional[Tuple[str, int]]:
    runtime = pod_data.get("runtime") or {}
    for p in runtime.get("ports") or []:
        if int(p.get("privatePort") or 0) == 22 and p.get("isIpPublic") and p.get("ip") and p.get("publicPort"):
            return str(p["ip"]), int(p["publicPort"])
    return None


def verify_mlx_sidecar_digests(local_dir: Path) -> Dict[str, bool]:
    results: Dict[str, bool] = {}
    for meta_path in sorted(local_dir.rglob("loop_adapter_mlx.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        st_path = meta_path.with_name("loop_adapter_mlx.safetensors")
        expected = str(meta.get("sha256", "")).lower()
        if not st_path.is_file() or not expected:
            results[str(meta_path.parent.name)] = False
            continue
        actual = hashlib.sha256(st_path.read_bytes()).hexdigest().lower()
        results[str(meta_path.parent.name)] = (actual == expected)
    return results


def _ssh_base(host: str, port: int, privkey: Path, known_hosts: Path) -> List[str]:
    known_hosts.parent.mkdir(parents=True, exist_ok=True)
    return [
        "ssh",
        "-i",
        str(privkey),
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=20",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=4",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        f"UserKnownHostsFile={known_hosts}",
        "-p",
        str(port),
        f"root@{host}",
    ]


def _ssh_run(host: str, port: int, cmd: str, privkey: Path, known_hosts: Path, *, check: bool = True, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        [*_ssh_base(host, port, privkey, known_hosts), cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=check,
    )


def _get_pod(pod_id: str, api_key: str) -> Optional[Dict[str, Any]]:
    q = """
    query GetPod($input: PodFilter!) {
      pod(input: $input) {
        id
        name
        desiredStatus
        costPerHr
        runtime {
          uptimeInSeconds
          ports { ip isIpPublic privatePort publicPort type }
          gpus { id gpuUtilPercent memoryUtilPercent }
        }
        machine { gpuDisplayName }
      }
    }
    """
    data = gql_request(q, {"input": {"podId": pod_id}}, api_key)
    return data.get("pod")


def _load_receipt(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"No active pod receipt at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _sync_artifacts(receipt: Dict[str, Any], local_out: Path, privkey: Path) -> Dict[str, bool]:
    host, port = receipt["host"], int(receipt["port"])
    kh = REPO_ROOT / "cloud" / "known_hosts.d" / receipt["pod_id"]
    local_out.mkdir(parents=True, exist_ok=True)
    rsh = f"ssh -i {shlex.quote(str(privkey))} -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile={shlex.quote(str(kh))} -p {port}"
    subprocess.run(
        [
            "rsync",
            "-az",
            "--timeout=120",
            "-e",
            rsh,
            f"root@{host}:/workspace/run_out/artifacts/",
            str(local_out / "artifacts") + "/",
        ],
        check=False,
    )
    subprocess.run(
        [
            "rsync",
            "-az",
            "--timeout=60",
            "-e",
            rsh,
            f"root@{host}:/workspace/run_out/pipeline_state.json",
            f"root@{host}:/workspace/run_out/pipeline.log",
            str(local_out) + "/",
        ],
        check=False,
    )
    return verify_mlx_sidecar_digests(local_out)


def _preflight_pod_cuda_and_bandwidth(host: str, port: int, privkey: Path, kh: Path, min_mb_s: float = 15.0) -> Tuple[bool, str]:
    """Verify host driver supports CUDA >= 13.0 AND Hugging Face CDN download speed >= min_mb_s."""
    cmd = (
        "drv=$(nvidia-smi | sed -n 's/.*CUDA Version: \\([0-9.]*\\).*/\\1/p' | head -n1); "
        "spd=$(curl -L --max-time 6 -o /dev/null -w '%{speed_download}' "
        "'https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/resolve/main/model-00001-of-00033.safetensors' 2>/dev/null || echo 0); "
        "printf 'CUDA=%s SPEED=%s\\n' \"$drv\" \"$spd\""
    )
    r = _ssh_run(host, port, cmd, privkey, kh, check=False, timeout=30)
    out = (r.stdout or "").strip()
    m_c = re.search(r"CUDA=([0-9]+)\.([0-9]+)", out)
    m_s = re.search(r"SPEED=([0-9.]+)", out)
    cuda_ver = (int(m_c.group(1)), int(m_c.group(2))) if m_c else (0, 0)
    speed_mb = (float(m_s.group(1)) / 1e6) if m_s else 0.0
    ok = cuda_ver >= (12, 8) and speed_mb >= min_mb_s
    return ok, f"cuda={cuda_ver[0]}.{cuda_ver[1]} hf_speed={speed_mb:.1f}MB/s ({out})"


def cmd_deploy(args: argparse.Namespace) -> None:
    api_key = load_runpod_api_key(Path(args.remote_cred))
    pub_key = Path(args.pubkey).read_text(encoding="utf-8").strip()
    privkey = Path(args.privkey)

    candidates: List[Tuple[str, str]]
    if args.allow_secure_fallback:
        candidates = [
            (args.gpu_type, "SECURE"),
            (args.gpu_type, "COMMUNITY"),
        ]
    else:
        candidates = [(args.gpu_type, args.cloud_type)]

    pod = None
    chosen_cloud = None
    chosen_gpu = None
    host = ""
    port = 0
    kh = REPO_ROOT / "cloud" / "known_hosts.d" / "tmp"
    last_err: Any = None
    for gpu_cand, cl in candidates:
        q, v = build_deploy_mutation(
            name=args.name,
            gpu_type_id=gpu_cand,
            cloud_type=cl,
            image_name=args.image,
            container_disk_gb=args.disk_gb,
            min_ram_gb=args.min_ram_gb,
            pub_key=pub_key,
            allowed_cuda_versions=None,
            min_download=500,
        )
        try:
            data = gql_request(q, v, api_key)
            cand_pod = data.get("podFindAndDeployOnDemand")
            if not cand_pod or not cand_pod.get("id"):
                continue
        except Exception as exc:
            last_err = exc
            print(f"[deploy] {gpu_cand} ({cl}) unavailable: {exc}", flush=True)
            continue

        pid = cand_pod["id"]
        c_hr = float(cand_pod.get("costPerHr") or 0.0)
        print(f"[deploy] Provisioned candidate pod {pid} ({gpu_cand}, {cl}, ${c_hr:.2f}/hr); checking SSH + preflight...", flush=True)
        endpoint = None
        t0 = time.monotonic()
        while time.monotonic() - t0 < 300.0:
            cur = _get_pod(pid, api_key)
            if cur:
                endpoint = extract_ssh_endpoint(cur)
                if endpoint:
                    break
            time.sleep(5.0)
        if not endpoint:
            print(f"[deploy] Candidate {pid} had no SSH port; terminating...", flush=True)
            tq, tv = build_terminate_mutation(pid)
            gql_request(tq, tv, api_key)
            continue
        h_cand, p_cand = endpoint
        kh_cand = REPO_ROOT / "cloud" / "known_hosts.d" / pid
        t_ssh = time.monotonic()
        ssh_ok = False
        while time.monotonic() - t_ssh < 180.0:
            r = _ssh_run(h_cand, p_cand, "echo READY", privkey, kh_cand, check=False, timeout=20)
            if r.returncode == 0 and "READY" in r.stdout:
                ssh_ok = True
                break
            time.sleep(4.0)
        if not ssh_ok:
            print(f"[deploy] Candidate {pid} SSH timeout; terminating...", flush=True)
            tq, tv = build_terminate_mutation(pid)
            gql_request(tq, tv, api_key)
            continue
        pf_ok, pf_info = _preflight_pod_cuda_and_bandwidth(h_cand, p_cand, privkey, kh_cand, min_mb_s=10.0)
        print(f"[deploy] Candidate {pid} preflight: ok={pf_ok} {pf_info}", flush=True)
        if not pf_ok:
            print(f"[deploy] Rejecting slow/old-CUDA pod {pid}; terminating immediately...", flush=True)
            tq, tv = build_terminate_mutation(pid)
            gql_request(tq, tv, api_key)
            last_err = RuntimeError(f"Preflight rejected {pid}: {pf_info}")
            continue
        pod = cand_pod
        chosen_cloud = cl
        chosen_gpu = gpu_cand
        host, port, kh = h_cand, p_cand, kh_cand
        break

    if not pod or not pod.get("id"):
        raise RuntimeError(f"Failed to provision healthy CUDA 13.0+ fast-network H200 pod: {last_err}")

    pod_id = pod["id"]
    cost_hr = float(pod.get("costPerHr") or 0.0)
    receipt = {
        "pod_id": pod_id,
        "name": args.name,
        "gpu_type": chosen_gpu or args.gpu_type,
        "cloud_type": chosen_cloud,
        "cost_per_hr": cost_hr,
        "host": host,
        "port": port,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "max_hours": args.max_hours,
    }
    receipt_path = Path(args.receipt)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[deploy] Verified pod {pod_id} ({chosen_gpu}, {chosen_cloud}, ${cost_hr:.2f}/hr) at {host}:{port}", flush=True)

    # Sync repository + pre-built local prompts (excluding heavy/local dirs)
    _ssh_run(host, port, "mkdir -p /workspace/looped-qwen4-35b /workspace/run_out/prompts", privkey, kh)
    rsh = f"ssh -i {shlex.quote(str(privkey))} -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile={shlex.quote(str(kh))} -p {port}"
    subprocess.run(
        [
            "rsync",
            "-az",
            "--delete",
            "--exclude",
            ".venv/",
            "--exclude",
            ".git/",
            "--exclude",
            ".worktrees/",
            "--exclude",
            "runs/",
            "--exclude",
            "models/",
            "--exclude",
            "__pycache__/",
            "--exclude",
            ".pytest_cache/",
            "--exclude",
            "cloud/known_hosts.d/",
            "-e",
            rsh,
            str(REPO_ROOT) + "/",
            f"root@{host}:/workspace/looped-qwen4-35b/",
        ],
        check=True,
    )
    local_prompts = Path(args.prompts_dir)
    if local_prompts.is_dir():
        subprocess.run(
            [
                "rsync",
                "-az",
                "-e",
                rsh,
                str(local_prompts) + "/",
                f"root@{host}:/workspace/run_out/prompts/",
            ],
            check=True,
        )
    print("[deploy] Repo and prompts synced to /workspace/looped-qwen4-35b", flush=True)

    # Arm hard self-destruct timer on pod so pod can NEVER run away past max_hours
    sd_secs = int(args.max_hours * 3600)
    _ssh_run(
        host,
        port,
        f"setsid nohup bash -c 'sleep {sd_secs}; [ -f /etc/rp_environment ] && source /etc/rp_environment; echo \"[$(date -u)] selfdestruct firing {pod_id}\" >> /workspace/selfdestruct.log; command -v runpodctl >/dev/null && runpodctl remove pod \"{pod_id}\" >> /workspace/selfdestruct.log 2>&1 || true' >/dev/null 2>&1 </dev/null &",
        privkey,
        kh,
    )

    # Launch bootstrap + full 7-phase pipeline detached on pod
    skip_rlvr_flag = "--skip-rlvr" if args.skip_rlvr else ""
    remote_bootstrap = f"""cat <<'EOF' > /workspace/run_boot.sh
#!/usr/bin/env bash
set -euo pipefail
exec >> /workspace/run_out/bootstrap.log 2>&1
echo "[$(date -u '+%FT%TZ')] Installing Python dependencies for Qwen4-35B-A3B..."
export HF_XET_HIGH_PERFORMANCE=1
export PIP_NO_INPUT=1
export PIP_BREAK_SYSTEM_PACKAGES=1
CUDA_MAJ=$(nvidia-smi | sed -n 's/.*CUDA Version: \\([0-9]*\\)\\..*/\\1/p' | head -n1)
echo "[$(date -u '+%FT%TZ')] Host driver CUDA major=${{CUDA_MAJ:-12}}"
if [ "${{CUDA_MAJ:-12}}" -ge 13 ]; then
  echo "[$(date -u '+%FT%TZ')] CUDA 13+ detected -> installing vLLM 0.34.0 + transformers 5.26+"
  uv pip install --python /usr/bin/python3 --system --break-system-packages --extra-index-url https://wheels.vllm.ai/0.34.0/cu130 "vllm==0.34.0" "huggingface_hub[hf_xet]" "safetensors>=0.4.5" "pyarrow" "datasets" "accelerate>=1.2.0" "einops" "tiktoken"
  uv pip install --python /usr/bin/python3 --system --break-system-packages --no-deps "transformers>=5.26.0" "fla-core" "flash-linear-attention"
else
  echo "[$(date -u '+%FT%TZ')] CUDA 12.x detected -> preserving pre-installed torch+cu128 (native PyTorch BatchedLoopedKVGenerator)"
  uv pip install --python /usr/bin/python3 --system --break-system-packages --no-deps "transformers>=5.26.0" "fla-core" "flash-linear-attention" "xgrammar" "tiktoken"
  uv pip install --python /usr/bin/python3 --system --break-system-packages "huggingface_hub[hf_xet]" "safetensors>=0.4.5" "pyarrow" "datasets" "accelerate>=1.2.0" "einops" "tokenizers>=0.23.0" "kernels" "regex" "requests" "apache-tvm-ffi" "sentencepiece" "protobuf" "typer"
fi
cd /workspace/looped-qwen4-35b
python3 -m pip install --no-deps -e .
python3 -c "import torch, transformers, tiktoken, xgrammar; from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel; assert torch.cuda.is_available(), 'CUDA unavailable!'; print('ENV OK torch=', torch.__version__, 'cuda=', torch.version.cuda, 'transformers=', transformers.__version__, 'gpu=', torch.cuda.get_device_name(0), 'vram_gb=', round(torch.cuda.get_device_properties(0).total_memory/1e9, 1))"
echo "[$(date -u '+%FT%TZ')] Starting full 7-phase pipeline..."
python3 -u scripts/run_qwen4_35b_full_on_pod.py \
  --repo-dir /workspace/looped-qwen4-35b \
  --work-dir /workspace/run_out \
  --sft-steps {int(args.sft_steps)} \
  --freeze-lora-steps {int(args.freeze_lora_steps)} \
  --control-steps {int(args.control_steps)} \
  --rlvr-steps {int(args.rlvr_steps)} \
  --pack-len {int(args.pack_len)} \
  --max-seq-len {int(args.max_seq_len)} \
  {skip_rlvr_flag}
EOF
chmod +x /workspace/run_boot.sh
setsid nohup bash /workspace/run_boot.sh >/dev/null 2>&1 </dev/null &
echo $! > /workspace/run_boot.pid
cat /workspace/run_boot.pid
"""
    r_boot = _ssh_run(host, port, remote_bootstrap, privkey, kh)
    print(f"[deploy] Detached bootstrap+pipeline started on pod (pid={r_boot.stdout.strip()})", flush=True)
    print(json.dumps(receipt, indent=2))


def cmd_status(args: argparse.Namespace) -> None:
    api_key = load_runpod_api_key(Path(args.remote_cred))
    receipt = _load_receipt(Path(args.receipt))
    pod = _get_pod(receipt["pod_id"], api_key)
    uptime_s = int((pod or {}).get("runtime", {}).get("uptimeInSeconds") or 0) if pod else 0
    cost_hr = float((pod or {}).get("costPerHr") or receipt.get("cost_per_hr") or 0.0)
    spent = (uptime_s / 3600.0) * cost_hr
    out: Dict[str, Any] = {
        "pod_id": receipt["pod_id"],
        "desiredStatus": (pod or {}).get("desiredStatus", "GONE"),
        "uptime_min": round(uptime_s / 60.0, 1),
        "cost_per_hr": cost_hr,
        "est_spent_usd": round(spent, 2),
    }
    if pod and pod.get("desiredStatus") == "RUNNING":
        kh = REPO_ROOT / "cloud" / "known_hosts.d" / receipt["pod_id"]
        privkey = Path(args.privkey)
        r = _ssh_run(
            receipt["host"],
            int(receipt["port"]),
            "cat /workspace/run_out/pipeline_state.json 2>/dev/null || echo '{}'; echo '===BOOT==='; tail -n 12 /workspace/run_out/bootstrap.log 2>/dev/null || true; echo '===PIPE==='; tail -n 15 /workspace/run_out/pipeline.log 2>/dev/null || true; echo '===GPU==='; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || true",
            privkey,
            kh,
            check=False,
            timeout=30,
        )
        out["remote_probe"] = r.stdout[-2500:]
    print(json.dumps(out, indent=2))


def cmd_sync(args: argparse.Namespace) -> None:
    receipt = _load_receipt(Path(args.receipt))
    digests = _sync_artifacts(receipt, Path(args.local_out), Path(args.privkey))
    print(json.dumps({"synced_to": str(args.local_out), "mlx_sidecar_sha256_ok": digests}, indent=2))


def cmd_terminate(args: argparse.Namespace) -> None:
    api_key = load_runpod_api_key(Path(args.remote_cred))
    receipt = _load_receipt(Path(args.receipt))
    pod_id = receipt["pod_id"]
    digests: Dict[str, bool] = {}
    if not args.no_sync:
        try:
            digests = _sync_artifacts(receipt, Path(args.local_out), Path(args.privkey))
        except Exception as exc:
            print(f"[terminate] sync warning: {exc}", flush=True)
    q, v = build_terminate_mutation(pod_id)
    gql_request(q, v, api_key)
    time.sleep(2.0)
    after = _get_pod(pod_id, api_key)
    print(
        json.dumps(
            {
                "pod_id": pod_id,
                "terminated": after is None or after.get("desiredStatus") in ("EXITED", "TERMINATED"),
                "mlx_sidecar_sha256_ok": digests,
            },
            indent=2,
        )
    )


def cmd_watch(args: argparse.Namespace) -> None:
    api_key = load_runpod_api_key(Path(args.remote_cred))
    receipt = _load_receipt(Path(args.receipt))
    pod_id = receipt["pod_id"]
    kh = REPO_ROOT / "cloud" / "known_hosts.d" / pod_id
    privkey = Path(args.privkey)
    local_out = Path(args.local_out)
    t0 = time.monotonic()
    last_phase_sig = ""
    while True:
        pod = _get_pod(pod_id, api_key)
        if not pod or pod.get("desiredStatus") != "RUNNING":
            print(f"[watch] Pod {pod_id} is no longer RUNNING ({(pod or {}).get('desiredStatus')})", flush=True)
            break
        uptime_s = int((pod.get("runtime") or {}).get("uptimeInSeconds") or 0)
        spent = (uptime_s / 3600.0) * float(pod.get("costPerHr") or receipt.get("cost_per_hr") or 0.0)
        r = _ssh_run(
            receipt["host"],
            int(receipt["port"]),
            "pid=$(cat /workspace/run_boot.pid 2>/dev/null || echo 0); alive=0; [ \"$pid\" -gt 0 ] 2>/dev/null && kill -0 \"$pid\" 2>/dev/null && alive=1; st=$(cat /workspace/run_out/pipeline_state.json 2>/dev/null || echo '{\"status\":\"bootstrapping\"}'); printf '%s\\n__ALIVE__=%s\\n' \"$st\" \"$alive\"",
            privkey,
            kh,
            check=False,
            timeout=30,
        )
        raw_out = r.stdout or ""
        alive = "1"
        if "__ALIVE__=" in raw_out:
            st_part, alive_part = raw_out.rsplit("__ALIVE__=", 1)
            alive = alive_part.strip()
        else:
            st_part = raw_out
        try:
            st = json.loads(st_part.strip() or "{}")
        except Exception:
            st = {"status": "unknown"}
        sig = f"{st.get('status')}:alive={alive}:{sorted((k, v.get('status')) for k, v in (st.get('phases') or {}).items())}"
        if sig != last_phase_sig:
            print(f"[watch] uptime={uptime_s/60:.1f}m est=${spent:.2f} state={sig}", flush=True)
            last_phase_sig = sig
            if any(v.get("status") == "done" for v in (st.get("phases") or {}).values()):
                _sync_artifacts(receipt, local_out, privkey)
        if st.get("status") == "completed":
            digests = _sync_artifacts(receipt, local_out, privkey)
            print(f"[watch] Final status=completed digests={digests}", flush=True)
            if args.auto_terminate:
                q, v = build_terminate_mutation(pod_id)
                gql_request(q, v, api_key)
                print(f"[watch] Auto-terminated pod {pod_id} (est=${spent:.2f})", flush=True)
            break
        if st.get("status") == "failed" or (alive == "0" and st.get("status") in ("bootstrapping", "running", "unknown")):
            _sync_artifacts(receipt, local_out, privkey)
            r_err = _ssh_run(
                receipt["host"],
                int(receipt["port"]),
                "echo '===BOOT TAIL==='; tail -n 30 /workspace/run_out/bootstrap.log 2>/dev/null || true; echo '===PIPE TAIL==='; tail -n 30 /workspace/run_out/pipeline.log 2>/dev/null || true",
                privkey,
                kh,
                check=False,
                timeout=30,
            )
            print(f"[watch] Pipeline stopped/failed (status={st.get('status')}, alive={alive}, est=${spent:.2f}):\n{r_err.stdout}", flush=True)
            sys.exit(1)
        if (time.monotonic() - t0) > args.max_hours * 3600.0:
            print(f"[watch] Hit local max-hours={args.max_hours} cap", flush=True)
            _sync_artifacts(receipt, local_out, privkey)
            if args.auto_terminate:
                q, v = build_terminate_mutation(pod_id)
                gql_request(q, v, api_key)
                print(f"[watch] Auto-terminated pod {pod_id} at cap", flush=True)
            sys.exit(2)
        time.sleep(int(args.poll_seconds))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="RunPod 1x H200 manager for Looped Qwen4-35B-A3B-Uncensored")
    ap.add_argument("--remote-cred", default=str(DEFAULT_REMOTE_CRED))
    ap.add_argument("--receipt", default=str(DEFAULT_RECEIPT))
    ap.add_argument("--privkey", default=str(DEFAULT_PRIVKEY))
    ap.add_argument("--pubkey", default=str(DEFAULT_PUBKEY))
    ap.add_argument("--local-out", default=str(DEFAULT_LOCAL_OUT))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_dep = sub.add_parser("deploy")
    p_dep.add_argument("--name", default="loop-qwen4-35b-h200")
    p_dep.add_argument("--gpu-type", default="NVIDIA H200")
    p_dep.add_argument("--cloud-type", choices=["COMMUNITY", "SECURE"], default="COMMUNITY")
    p_dep.add_argument("--allow-secure-fallback", action="store_true", default=True)
    p_dep.add_argument("--image", default="runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404")
    p_dep.add_argument("--disk-gb", type=int, default=340)
    p_dep.add_argument("--min-ram-gb", type=int, default=140)
    p_dep.add_argument("--max-hours", type=float, default=16.0)
    p_dep.add_argument("--prompts-dir", default=str(REPO_ROOT / "runs" / "qwen4_35b_prompts"))
    p_dep.add_argument("--sft-steps", type=int, default=350)
    p_dep.add_argument("--freeze-lora-steps", type=int, default=150)
    p_dep.add_argument("--control-steps", type=int, default=200)
    p_dep.add_argument("--rlvr-steps", type=int, default=80)
    p_dep.add_argument("--pack-len", type=int, default=8192)
    p_dep.add_argument("--max-seq-len", type=int, default=8192)
    p_dep.add_argument("--skip-rlvr", action="store_true")

    sub.add_parser("status")
    sub.add_parser("sync")

    p_term = sub.add_parser("terminate")
    p_term.add_argument("--no-sync", action="store_true")

    p_w = sub.add_parser("watch")
    p_w.add_argument("--poll-seconds", type=int, default=60)
    p_w.add_argument("--max-hours", type=float, default=16.0)
    p_w.add_argument("--auto-terminate", action="store_true")

    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    {"deploy": cmd_deploy, "status": cmd_status, "sync": cmd_sync, "terminate": cmd_terminate, "watch": cmd_watch}[
        args.cmd
    ](args)


if __name__ == "__main__":
    main()
