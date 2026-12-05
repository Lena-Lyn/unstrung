"""Tests for real YIN DSP humming transcription accuracy and /v1/humming/transcribe."""

from __future__ import annotations

import io
import struct
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from unstrung_gpu_worker.app import create_app
from unstrung_gpu_worker.audio_io import synthesize_sine_sequence_wav
from unstrung_gpu_worker.config import WorkerConfig
from unstrung_gpu_worker.humming import transcribe_wav_bytes


def _encode_float32_wav(samples: np.ndarray, sr: int = 16000) -> bytes:
    data_bytes = samples.astype("<f4").tobytes()
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(data_bytes),
        b"WAVE",
        b"fmt ",
        16,
        3,  # IEEE float
        1,
        sr,
        sr * 4,
        4,
        32,
        b"data",
        len(data_bytes),
    )
    return header + data_bytes


def test_humming_detects_exact_c_major_multi_note_melody() -> None:
    # C4 -> E4 -> G4 -> C5 -> A4 -> F4 -> G4 -> C5 at ~100 BPM (0.6s per quarter beat)
    expected_midis = [60, 64, 67, 72, 69, 65, 67, 72]
    sequence = [(midi, i * 0.55 + 0.1, 0.42) for i, midi in enumerate(expected_midis)]
    wav_bytes = synthesize_sine_sequence_wav(sequence, sample_rate=16000)

    result = transcribe_wav_bytes(wav_bytes, filename="c_major.wav")
    assert result["ok"] is True
    assert result["backend"] in {"dsp_yin", "basic_pitch", "torchcrepe", "rmvpe"}
    assert result["keyTonicPc"] == 0
    assert result["isMinor"] is False
    assert 60.0 <= result["estimatedBpm"] <= 160.0
    assert len(result["pitchContour"]) > 20
    assert len(result["tempoCurve"]) >= 1

    detected_midis = [n["midi"] for n in result["notes"]]
    assert detected_midis == expected_midis
    for note in result["notes"]:
        assert note["endSec"] > note["startSec"]
        assert 1 <= note["velocity"] <= 127
        assert note["confidence"] >= 0.7
        assert abs(note["pitchBendCents"]) < 25.0


def test_humming_detects_a_minor_melody_and_ieee_float_wav() -> None:
    # A4 -> C5 -> E5 -> D5 -> C5 -> B4 -> A4 (A minor)
    expected_midis = [69, 72, 76, 74, 72, 71, 69]
    sr = 22050
    total_sec = 4.2
    buf = np.zeros(int(total_sec * sr), dtype=np.float32)
    for idx, midi in enumerate(expected_midis):
        t0 = idx * 0.55 + 0.1
        i0 = int(t0 * sr)
        i1 = int((t0 + 0.44) * sr)
        t = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        buf[i0:i1] = 0.5 * np.sin(2.0 * np.pi * freq * t)

    wav_bytes = _encode_float32_wav(buf, sr=sr)
    result = transcribe_wav_bytes(wav_bytes, filename="a_minor_f32.wav")
    detected_midis = [n["midi"] for n in result["notes"]]
    assert detected_midis == expected_midis
    assert result["keyTonicPc"] == 9
    assert result["isMinor"] is True


def test_humming_silence_returns_zero_notes_no_mock() -> None:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(16000, dtype="<i2").tobytes())

    result = transcribe_wav_bytes(buf.getvalue(), filename="silence.wav")
    assert result["ok"] is True
    assert result["notes"] == []


def _encode_pcm24_stereo_wav(samples: np.ndarray, sr: int = 16000) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    ints = (clipped * 8388607.0).astype(np.int32)
    packed = bytearray()
    for val in ints:
        b = int(val).to_bytes(3, byteorder="little", signed=True)
        # Duplicate mono into stereo L + R
        packed.extend(b)
        packed.extend(b)
    data_bytes = bytes(packed)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(data_bytes),
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        2,  # stereo
        sr,
        sr * 2 * 3,
        6,
        24,
        b"data",
        len(data_bytes),
    )
    return header + data_bytes


def test_humming_pcm24_stereo_wav_transcribes_exact_pitches() -> None:
    expected_midis = [64, 67, 71, 76]
    sr = 16000
    buf = np.zeros(int(2.6 * sr), dtype=np.float32)
    for idx, midi in enumerate(expected_midis):
        i0 = int((idx * 0.55 + 0.1) * sr)
        i1 = int((idx * 0.55 + 0.52) * sr)
        t = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        buf[i0:i1] = 0.4 * np.sin(2.0 * np.pi * freq * t)

    wav_bytes = _encode_pcm24_stereo_wav(buf, sr=sr)
    result = transcribe_wav_bytes(wav_bytes, filename="stereo24.wav")
    assert [n["midi"] for n in result["notes"]] == expected_midis


def test_humming_endpoint_contract_and_error_handling(tmp_path: Path) -> None:
    cfg = WorkerConfig(
        device="cpu",
        profiles_dir=str(tmp_path / "profiles"),
        model_cache_dir=str(tmp_path / "cache"),
    )
    client = TestClient(create_app(cfg))

    wav_bytes = synthesize_sine_sequence_wav([(62, 0.1, 0.4), (66, 0.6, 0.4), (69, 1.1, 0.4)])
    resp = client.post(
        "/v1/humming/transcribe",
        files={"file": ("phrase.wav", wav_bytes, "audio/wav")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert [n["midi"] for n in body["notes"]] == [62, 66, 69]

    # Empty upload fails cleanly with 400
    bad = client.post(
        "/v1/humming/transcribe",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert bad.status_code == 400
    assert bad.json()["code"] == "EMPTY_AUDIO"
