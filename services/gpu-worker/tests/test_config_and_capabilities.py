"""Tests for layered worker config, bearer auth, and dynamic /v1/capabilities probing."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from unstrung_gpu_worker.app import create_app
from unstrung_gpu_worker.config import WorkerConfig, load_config


def test_layered_config_toml_and_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    toml_file = tmp_path / "worker.toml"
    toml_file.write_text(
        """
[server]
host = "0.0.0.0"
port = 18000
api_key = "toml-secret"

[compute]
device = "cpu"
model_cache_dir = "./custom_cache"
profiles_dir = "./custom_profiles"

[vocal]
audio_gen_url = "http://127.0.0.1:19000/generate"
""",
        encoding="utf-8",
    )

    monkeypatch.setenv("UNSTRUNG_WORKER_CONFIG", str(toml_file))
    monkeypatch.setenv("UNSTRUNG_WORKER_PORT", "18123")
    monkeypatch.setenv("UNSTRUNG_WORKER_API_KEY", "env-override-key")

    cfg = load_config()
    assert cfg.host == "0.0.0.0"
    assert cfg.port == 18123
    assert cfg.device == "cpu"
    assert cfg.api_key == "env-override-key"
    assert cfg.model_cache_dir == "./custom_cache"
    assert cfg.profiles_dir == "./custom_profiles"
    assert cfg.audio_gen_url == "http://127.0.0.1:19000/generate"


def test_invalid_device_fails_fast(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("UNSTRUNG_WORKER_CONFIG", str(tmp_path / "missing.toml"))
    monkeypatch.setenv("UNSTRUNG_WORKER_DEVICE", "tpu_fake")
    with pytest.raises(ValueError, match="Unsupported UNSTRUNG_WORKER_DEVICE"):
        load_config()


def test_capabilities_schema_and_bearer_auth(tmp_path: Path) -> None:
    cfg = WorkerConfig(
        device="cpu",
        api_key="test-token-123",
        profiles_dir=str(tmp_path / "profiles"),
        model_cache_dir=str(tmp_path / "cache"),
    )
    client = TestClient(create_app(cfg))

    # / and /v1/health stay open for browser/liveness probes
    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["ok"] is True
    assert root.json()["service"] == "unstrung-gpu-worker"
    assert "/v1/health" in root.json()["routes"]

    health = client.get("/v1/health")
    assert health.status_code == 200
    assert health.json()["ok"] is True
    assert health.json()["device"] == "cpu"

    # Protected route rejects missing or wrong token
    unauth = client.get("/v1/capabilities")
    assert unauth.status_code == 401
    assert unauth.json()["code"] == "UNAUTHORIZED"

    wrong = client.get("/v1/capabilities", headers={"Authorization": "Bearer wrong"})
    assert wrong.status_code == 401

    # Valid bearer token returns exact GpuWorkerCapabilities schema
    resp = client.get("/v1/capabilities", headers={"Authorization": "Bearer test-token-123"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["reachable"] is True
    assert body["device"] == "cpu"
    assert isinstance(body["deviceName"], str) and len(body["deviceName"]) > 0
    expected_keys = {
        "humming",
        "separator",
        "piano_transcription",
        "vocal_svs",
        "vocal_svc",
        "audio_reference",
        "marw_trainer",
    }
    assert set(body["backends"].keys()) == expected_keys
    for key in expected_keys:
        entry = body["backends"][key]
        assert isinstance(entry["available"], bool)
        assert isinstance(entry["backendName"], str) and len(entry["backendName"]) > 0
        if not entry["available"]:
            assert isinstance(entry.get("installHint"), str) and len(entry["installHint"]) > 0

    assert body["backends"]["humming"]["available"] is True
    assert body["backends"]["marw_trainer"]["available"] is True
    assert body["backends"]["audio_reference"]["available"] is False


def test_capabilities_reports_torchcrepe_when_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "unstrung_gpu_worker.capabilities._has_module",
        lambda name: name in {"torchcrepe", "torch"},
    )
    cfg = WorkerConfig(
        device="cpu",
        profiles_dir=str(tmp_path / "profiles"),
        model_cache_dir=str(tmp_path / "cache"),
    )
    client = TestClient(create_app(cfg))
    body = client.get("/v1/capabilities").json()
    assert body["backends"]["humming"] == {"available": True, "backendName": "torchcrepe"}
