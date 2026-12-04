"""Unit tests for `cloud/runpod_h200_manager.py` and `scripts/run_qwen4_35b_full_on_pod.py`."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from cloud import runpod_h200_manager as mgr
from scripts import run_qwen4_35b_full_on_pod as pod_run


def test_load_runpod_api_key_and_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    cred = tmp_path / ".remote"
    cred.write_text('OTHER=123\nRunPod="rpa_TESTSECRET987654321"\n', encoding="utf-8")
    key = mgr.load_runpod_api_key(cred)
    assert key == "rpa_TESTSECRET987654321"
    redacted = mgr.redact_secrets(f"Bearer {key} failed with rpa_OTHER99999", key)
    assert "TESTSECRET" not in redacted
    assert "OTHER99999" not in redacted
    assert "<REDACTED>" in redacted


def test_graphql_payload_builders_and_ssh_extraction() -> None:
    q, v = mgr.build_deploy_mutation(
        name="loop-test",
        gpu_type_id="NVIDIA H200",
        cloud_type="COMMUNITY",
        image_name="runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",
        container_disk_gb=340,
        min_ram_gb=140,
        pub_key="ssh-ed25519 AAAATEST user@host",
    )
    assert "podFindAndDeployOnDemand" in q
    inp = v["input"]
    assert inp["gpuTypeId"] == "NVIDIA H200"
    assert inp["cloudType"] == "COMMUNITY"
    assert inp["containerDiskInGb"] == 340
    assert any(e["key"] == "PUBLIC_KEY" and "AAAATEST" in e["value"] for e in inp["env"])

    tq, tv = mgr.build_terminate_mutation("pod123")
    assert "podTerminate" in tq and tv == {"input": {"podId": "pod123"}}

    pod_payload = {
        "runtime": {
            "ports": [
                {"ip": "10.0.0.1", "isIpPublic": False, "privatePort": 22, "publicPort": 22},
                {"ip": "203.0.113.10", "isIpPublic": True, "privatePort": 22, "publicPort": 22123},
            ]
        }
    }
    assert mgr.extract_ssh_endpoint(pod_payload) == ("203.0.113.10", 22123)
    assert mgr.extract_ssh_endpoint({"runtime": {"ports": []}}) is None


def test_verify_mlx_sidecar_digests(tmp_path: Path) -> None:
    d = tmp_path / "mlx_sft_t2"
    d.mkdir()
    payload = b"synthetic-safetensors-bytes"
    (d / "loop_adapter_mlx.safetensors").write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    (d / "loop_adapter_mlx.json").write_text(json.dumps({"sha256": sha}), encoding="utf-8")
    assert mgr.verify_mlx_sidecar_digests(tmp_path) == {"mlx_sft_t2": True}
    (d / "loop_adapter_mlx.safetensors").write_bytes(b"corrupted")
    assert mgr.verify_mlx_sidecar_digests(tmp_path) == {"mlx_sft_t2": False}


def test_full_on_pod_dry_run_walks_all_7_phases(tmp_path: Path) -> None:
    work = tmp_path / "work"
    args = pod_run.parse_args(
        [
            "--repo-dir",
            str(Path(__file__).resolve().parents[1]),
            "--work-dir",
            str(work),
            "--dry-run",
        ]
    )
    st = pod_run.run_pipeline(args)
    assert st["status"] == "completed"
    for ph in pod_run.PHASES:
        assert st["phases"][ph]["status"] == "done"
    assert (work / "pipeline_state.json").is_file()
    assert (work / "pipeline.log").is_file()
    assert (work / "artifacts" / "scorecard_4arm.json").is_file()
