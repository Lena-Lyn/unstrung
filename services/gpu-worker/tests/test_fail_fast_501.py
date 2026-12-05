"""Tests for 501 fail-fast behavior on uninstalled heavy backends, vocal proxy, and separation DTOs."""

from __future__ import annotations

import base64
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from unstrung_gpu_worker.app import create_app
from unstrung_gpu_worker.audio_io import synthesize_sine_sequence_wav
from unstrung_gpu_worker.config import WorkerConfig
from unstrung_gpu_worker.separation import notes_to_action_sequence_and_piece


def test_separation_returns_501_when_ml_backends_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("unstrung_gpu_worker.separation._has_module", lambda _name: False)
    cfg = WorkerConfig(
        device="cpu",
        profiles_dir=str(tmp_path / "profiles"),
        model_cache_dir=str(tmp_path / "cache"),
    )
    client = TestClient(create_app(cfg))
    wav_bytes = synthesize_sine_sequence_wav([(60, 0.1, 0.4)])
    resp = client.post(
        "/v1/audio/separate-and-transcribe",
        files={"file": ("song.wav", wav_bytes, "audio/wav")},
    )
    assert resp.status_code == 501
    err = resp.json()
    assert err["code"] == "CAPABILITY_NOT_INSTALLED"
    assert "uv pip install" in err["actionHint"]
    assert "installHint" not in err


def test_vocal_modes_fail_fast_501_when_uninstalled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("unstrung_gpu_worker.vocal._has_module", lambda _name: False)
    cfg = WorkerConfig(
        device="cpu",
        profiles_dir=str(tmp_path / "profiles"),
        model_cache_dir=str(tmp_path / "cache"),
    )
    client = TestClient(create_app(cfg))

    svs_resp = client.post(
        "/v1/vocal/synthesize",
        json={"mode": "svs", "lyrics": "la", "bpm": 90.0, "notes": []},
    )
    assert svs_resp.status_code == 501
    svs_err = svs_resp.json()
    assert svs_err["code"] == "CAPABILITY_NOT_INSTALLED"
    assert svs_err["capability"] == "vocal_svs"
    assert svs_err["actionHint"]
    assert "installHint" not in svs_err

    # Missing sourceAudioBase64 fails fast with 400
    svc_bad = client.post("/v1/vocal/synthesize", json={"mode": "svc"})
    assert svc_bad.status_code == 400
    assert svc_bad.json()["code"] == "MISSING_SOURCE_AUDIO"

    svc_resp = client.post(
        "/v1/vocal/synthesize",
        json={
            "mode": "svc",
            "sourceAudioBase64": base64.b64encode(b"RIFF....WAVE").decode("ascii"),
        },
    )
    assert svc_resp.status_code == 501
    svc_err = svc_resp.json()
    assert svc_err["code"] == "CAPABILITY_NOT_INSTALLED"
    assert svc_err["capability"] == "vocal_svc"
    assert svc_err["actionHint"]
    assert "installHint" not in svc_err

    ref_resp = client.post(
        "/v1/vocal/synthesize",
        json={"mode": "audio_reference", "prompt": "warm piano ballad"},
    )
    assert ref_resp.status_code == 501
    ref_err = ref_resp.json()
    assert ref_err["code"] == "CAPABILITY_NOT_INSTALLED"
    assert ref_err["capability"] == "audio_reference"
    assert ref_err["actionHint"]
    assert "installHint" not in ref_err


def test_audio_reference_http_proxy_marks_non_symbolic(tmp_path: Path) -> None:
    wav_bytes = synthesize_sine_sequence_wav([(69, 0.0, 0.3)])

    class FakeAudioGenHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            assert body["prompt"] == "lyrical soprano"
            payload = json.dumps(
                {
                    "audioBase64": base64.b64encode(wav_bytes).decode("ascii"),
                    "sampleRate": 16000,
                    "format": "wav",
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = HTTPServer(("127.0.0.1", 0), FakeAudioGenHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        cfg = WorkerConfig(
            device="cpu",
            audio_gen_url=f"http://127.0.0.1:{port}/generate",
            profiles_dir=str(tmp_path / "profiles"),
            model_cache_dir=str(tmp_path / "cache"),
        )
        client = TestClient(create_app(cfg))
        resp = client.post(
            "/v1/vocal/synthesize",
            json={"mode": "audio_reference", "prompt": "lyrical soprano", "bpm": 88.0},
        )
        assert resp.status_code == 200
        out = resp.json()
        assert out["mode"] == "audio_reference"
        assert out["backend"] == "http_proxy"
        assert out["sampleRate"] == 16000
        assert out["isSymbolicAligned"] is False
        assert base64.b64decode(out["audioBase64"]) == wav_bytes
    finally:
        srv.shutdown()
        srv.server_close()


def test_notes_to_action_sequence_and_concert_piece_contract() -> None:
    bpm, seq, piece = notes_to_action_sequence_and_piece(
        stem_notes={
            "piano": [
                {"startSec": 0.0, "endSec": 0.5, "midi": 48, "velocity": 70},
                {"startSec": 0.5, "endSec": 1.0, "midi": 72, "velocity": 84},
            ],
            "vocals": [
                {"startSec": 1.0, "endSec": 1.8, "midi": 76, "velocity": 90},
            ],
        },
        pedal_events=[{"timeSec": 0.0, "cc": 64, "value": 0.85, "channel": 0}],
        duration_sec=2.0,
        title="Test Piece",
    )
    assert bpm > 0.0
    assert seq["schemaVersion"] == 4
    assert len(seq["events"]) == 6  # 3 note-on + 3 note-off
    assert seq["controls"] == [
        {"timestampMs": 0.0, "channel": 0, "cc": 64, "value": 0.85}
    ]
    assert piece["schemaVersion"] == 4
    assert piece["source"] == "audio_separation"
    assert len(piece["measures"]) >= 1
    tonic = piece["homeTonicPc"]
    for m in piece["measures"]:
        for mel in m["melody"]:
            assert mel["midiOverride"] == 72 + tonic + mel["relSemitone"]


def test_vocal_svs_cli_adapter_marks_symbolic_aligned(tmp_path: Path) -> None:
    helper_script = tmp_path / "fake_svs_cli.py"
    sample_wav = synthesize_sine_sequence_wav([(69, 0.0, 0.25)])
    out_b64 = base64.b64encode(sample_wav).decode("ascii")
    helper_script.write_text(
        f"""import base64, pathlib, sys
in_path, out_path = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
assert in_path.is_file()
out_path.write_bytes(base64.b64decode("{out_b64}"))
""",
        encoding="utf-8",
    )
    cfg = WorkerConfig(
        device="cpu",
        svs_cli_cmd=f"{sys.executable} {helper_script} {{input}} {{output}}",
        profiles_dir=str(tmp_path / "profiles"),
        model_cache_dir=str(tmp_path / "cache"),
    )
    client = TestClient(create_app(cfg))
    resp = client.post(
        "/v1/vocal/synthesize",
        json={"mode": "svs", "lyrics": "ah", "bpm": 90.0, "notes": []},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "svs"
    assert body["backend"] == "svs_cli_adapter"
    assert body["isSymbolicAligned"] is True
    assert base64.b64decode(body["audioBase64"]) == sample_wav


def test_capabilities_never_contradicts_vocal_501_for_rvc_or_stubs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    fake_rvc = types.ModuleType("rvc_python")
    fake_seed_stub = types.ModuleType("seed_vc")  # missing convert()
    fake_diff_stub = types.ModuleType("diffsinger")  # missing synthesize()
    monkeypatch.setitem(sys.modules, "rvc_python", fake_rvc)
    monkeypatch.setitem(sys.modules, "seed_vc", fake_seed_stub)
    monkeypatch.setitem(sys.modules, "diffsinger", fake_diff_stub)
    monkeypatch.setattr(
        "unstrung_gpu_worker.capabilities._has_module",
        lambda name: name in {"rvc_python", "seed_vc", "diffsinger"},
    )
    monkeypatch.setattr(
        "unstrung_gpu_worker.vocal._has_module",
        lambda name: name in {"rvc_python", "seed_vc", "diffsinger"},
    )

    cfg = WorkerConfig(
        device="cpu",
        profiles_dir=str(tmp_path / "profiles"),
        model_cache_dir=str(tmp_path / "cache"),
    )
    client = TestClient(create_app(cfg))

    caps = client.get("/v1/capabilities").json()
    assert caps["backends"]["vocal_svs"]["available"] is False
    assert caps["backends"]["vocal_svc"]["available"] is False

    svs_resp = client.post(
        "/v1/vocal/synthesize",
        json={"mode": "svs", "lyrics": "la", "bpm": 90.0, "notes": []},
    )
    assert svs_resp.status_code == 501

    svc_resp = client.post(
        "/v1/vocal/synthesize",
        json={
            "mode": "svc",
            "sourceAudioBase64": base64.b64encode(b"RIFF....WAVE").decode("ascii"),
        },
    )
    assert svc_resp.status_code == 501
