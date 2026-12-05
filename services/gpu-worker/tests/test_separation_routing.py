"""Tests for GPU device resolution in separation/PTI and multi-stem channel routing."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from unstrung_gpu_worker.audio_io import encode_wav_bytes, synthesize_sine_sequence_wav
from unstrung_gpu_worker.config import WorkerConfig
from unstrung_gpu_worker.separation import (
    DRUM_HIHAT_MIDI,
    DRUM_KICK_MIDI,
    DRUM_SNARE_MIDI,
    _separate_with_demucs,
    _transcribe_bass_wav,
    _transcribe_drums_wav,
    _transcribe_guitar_wav,
    _transcribe_piano_wav,
    notes_to_action_sequence_and_piece,
)


def test_piano_transcription_resolves_auto_device_to_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    class FakePianoTranscription:
        def __init__(self, device: str = "cpu") -> None:
            captured["device"] = device

        def transcribe(self, audio: np.ndarray, midi_path: str | None = None) -> dict[str, object]:
            captured["samples"] = len(audio)
            return {
                "est_note_events": [
                    {"onset_time": 0.1, "offset_time": 0.5, "midi_note": 60, "velocity": 80}
                ],
                "est_pedal_events": [{"onset_time": 0.05, "offset_time": 0.55}],
            }

    fake_pti = types.ModuleType("piano_transcription_inference")
    fake_pti.PianoTranscription = FakePianoTranscription  # type: ignore[attr-defined]
    fake_pti.sample_rate = 16000  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "piano_transcription_inference", fake_pti)
    monkeypatch.setattr(
        "unstrung_gpu_worker.separation._has_module",
        lambda name: name == "piano_transcription_inference",
    )
    monkeypatch.setattr(
        "unstrung_gpu_worker.separation.resolve_device",
        lambda _req: ("cuda", "Fake CUDA GPU"),
    )

    wav_path = tmp_path / "piano.wav"
    wav_path.write_bytes(synthesize_sine_sequence_wav([(60, 0.1, 0.4)]))
    cfg = WorkerConfig(device="auto")

    backend, notes, pedals = _transcribe_piano_wav(wav_path, cfg)
    assert backend == "piano_transcription_inference"
    assert captured["device"] == "cuda"
    assert len(notes) == 1 and notes[0]["midi"] == 60
    assert len(pedals) == 2 and pedals[0]["cc"] == 64


def test_demucs_receives_explicit_resolved_device_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(cmd)
        out_idx = cmd.index("-o") + 1
        stem_dir = Path(cmd[out_idx]) / "htdemucs_6s" / "input"
        stem_dir.mkdir(parents=True, exist_ok=True)
        (stem_dir / "vocals.wav").write_bytes(b"RIFF")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("unstrung_gpu_worker.separation.subprocess.run", fake_run)
    in_wav = tmp_path / "input.wav"
    in_wav.write_bytes(b"RIFF")

    for resolved_tag, expected_flag in [("cuda", "cuda"), ("mps", "mps"), ("mlx", "cpu"), ("cpu", "cpu")]:
        monkeypatch.setattr(
            "unstrung_gpu_worker.separation.resolve_device",
            lambda _req, tag=resolved_tag: (tag, f"Fake {tag}"),
        )
        out_dir = tmp_path / f"out_{resolved_tag}"
        stems = _separate_with_demucs(in_wav, out_dir, WorkerConfig(device="auto"))
        assert "vocals" in stems
        cmd = recorded_cmds[-1]
        d_idx = cmd.index("-d") + 1
        assert cmd[d_idx] == expected_flag


def test_multi_stem_channel_routing_and_key_isolation() -> None:
    bpm, seq, piece = notes_to_action_sequence_and_piece(
        stem_notes={
            "piano": [{"startSec": 0.0, "endSec": 0.5, "midi": 60, "velocity": 80}],
            "other": [{"startSec": 0.5, "endSec": 1.0, "midi": 64, "velocity": 75}],
            "vocals": [{"startSec": 0.0, "endSec": 0.8, "midi": 72, "velocity": 88}],
            "guitar": [{"startSec": 0.25, "endSec": 0.9, "midi": 55, "velocity": 76}],
            "bass": [{"startSec": 0.0, "endSec": 0.9, "midi": 43, "velocity": 84}],
            "drums": [
                {"startSec": 0.0, "endSec": 0.08, "midi": DRUM_KICK_MIDI, "velocity": 100},
                {"startSec": 0.5, "endSec": 0.58, "midi": DRUM_SNARE_MIDI, "velocity": 95},
                {"startSec": 0.75, "endSec": 0.83, "midi": DRUM_HIHAT_MIDI, "velocity": 78},
            ],
        },
        pedal_events=[],
        duration_sec=1.5,
        title="Full Band Routing",
    )
    assert bpm > 0.0
    note_ons = [ev for ev in seq["events"] if ev["isNoteOn"]]
    channels_by_midi = {(ev["midi"], ev["channel"]) for ev in note_ons}
    assert (60, 0) in channels_by_midi
    assert (64, 0) in channels_by_midi
    assert (72, 2) in channels_by_midi
    assert (55, 6) in channels_by_midi
    assert (43, 7) in channels_by_midi
    assert (36, 9) in channels_by_midi
    assert (38, 9) in channels_by_midi
    assert (42, 9) in channels_by_midi
    # Drum notes stay out of pitched ConcertPiece melody
    piece_mel_channels = {m["channel"] for meas in piece["measures"] for m in meas["melody"]}
    assert 9 not in piece_mel_channels


def test_drums_bass_and_guitar_real_dsp_extractors(tmp_path: Path) -> None:
    # 1. Drums WAV: Kick (60Hz burst @ 0.1s), Snare (400-1200Hz burst @ 0.6s), Hi-Hat (>7kHz burst @ 1.1s)
    sr_d = 44100
    dur_d = 1.6
    drums = np.zeros(int(sr_d * dur_d), dtype=np.float32)
    rng = np.random.default_rng(7)

    # Kick at 0.10s
    k0, k1 = int(0.10 * sr_d), int(0.22 * sr_d)
    tk = np.arange(k1 - k0, dtype=np.float32) / float(sr_d)
    drums[k0:k1] = 0.8 * np.sin(2.0 * np.pi * 65.0 * tk) * np.exp(-22.0 * tk)

    # Snare at 0.60s (mid-band transient + noise)
    s0, s1 = int(0.60 * sr_d), int(0.74 * sr_d)
    ts = np.arange(s1 - s0, dtype=np.float32) / float(sr_d)
    noise_s = rng.normal(0.0, 1.0, size=len(ts)).astype(np.float32)
    spec_s = np.fft.rfft(noise_s)
    freqs_s = np.fft.rfftfreq(len(ts), d=1.0 / sr_d)
    spec_s[(freqs_s < 350.0) | (freqs_s > 2200.0)] = 0.0
    snare_sig = np.fft.irfft(spec_s, n=len(ts)).astype(np.float32)
    snare_sig /= max(float(np.max(np.abs(snare_sig))), 1e-6)
    drums[s0:s1] = (0.5 * snare_sig + 0.35 * np.sin(2.0 * np.pi * 240.0 * ts)) * np.exp(-18.0 * ts)

    # Hi-hat at 1.10s (high-band > 7 kHz)
    h0, h1 = int(1.10 * sr_d), int(1.20 * sr_d)
    th = np.arange(h1 - h0, dtype=np.float32) / float(sr_d)
    noise_h = rng.normal(0.0, 1.0, size=len(th)).astype(np.float32)
    spec_h = np.fft.rfft(noise_h)
    freqs_h = np.fft.rfftfreq(len(th), d=1.0 / sr_d)
    spec_h[freqs_h < 7000.0] = 0.0
    hh_sig = np.fft.irfft(spec_h, n=len(th)).astype(np.float32)
    hh_sig /= max(float(np.max(np.abs(hh_sig))), 1e-6)
    drums[h0:h1] = 0.7 * hh_sig * np.exp(-32.0 * th)

    drums_wav = tmp_path / "drums.wav"
    drums_wav.write_bytes(encode_wav_bytes(drums, sample_rate=sr_d))
    cfg = WorkerConfig(device="cpu")
    _, drum_notes = _transcribe_drums_wav(drums_wav, cfg)
    drum_midis = [n["midi"] for n in drum_notes]
    assert DRUM_KICK_MIDI in drum_midis
    assert DRUM_SNARE_MIDI in drum_midis
    assert DRUM_HIHAT_MIDI in drum_midis

    # 2. Bass WAV: low-register C2 (36) -> E2 (40) -> G2 (43) -> C3 (48)
    bass_midis_expected = [36, 40, 43, 48]
    bass_wav = tmp_path / "bass.wav"
    bass_wav.write_bytes(
        synthesize_sine_sequence_wav(
            [(m, 0.1 + i * 0.55, 0.42) for i, m in enumerate(bass_midis_expected)],
            sample_rate=16000,
        )
    )
    _, bass_notes = _transcribe_bass_wav(bass_wav, cfg)
    assert [n["midi"] for n in bass_notes] == bass_midis_expected
    assert all(36 <= n["midi"] <= 64 for n in bass_notes)

    # 3. Guitar WAV: E3 (52) -> G3 (55) -> B3 (59) -> E4 (64)
    guitar_midis_expected = [52, 55, 59, 64]
    guitar_wav = tmp_path / "guitar.wav"
    guitar_wav.write_bytes(
        synthesize_sine_sequence_wav(
            [(m, 0.1 + i * 0.55, 0.42) for i, m in enumerate(guitar_midis_expected)],
            sample_rate=22050,
        )
    )
    _, guitar_notes = _transcribe_guitar_wav(guitar_wav, cfg)
    assert [n["midi"] for n in guitar_notes] == guitar_midis_expected
