"""Multi-stem audio separation and polyphonic MIDI/ActionSequence/ConcertPiece transcription."""

from __future__ import annotations

import base64
import logging
import math
import subprocess
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from .audio_io import decode_audio_bytes, encode_wav_bytes
from .capabilities import _has_module, resolve_device
from .config import WorkerConfig
from .errors import CapabilityNotInstalledError, WorkerError
from .humming import (
    _segment_notes_from_contour,
    _torchcrepe_pitch_contour,
    _yin_pitch_contour,
    estimate_key_and_mode,
    estimate_tempo_and_curve,
    transcribe_samples,
)

logger = logging.getLogger(__name__)

_PTI_CACHE: dict[tuple[int, str], Any] = {}
_PTI_LOCK = threading.Lock()

# General MIDI drum map targets for spectral energy band splitting
DRUM_KICK_MIDI = 36
DRUM_SNARE_MIDI = 38
DRUM_HIHAT_MIDI = 42

BASS_MIDI_MIN = 36
BASS_MIDI_MAX = 64
GUITAR_MIDI_MIN = 40
GUITAR_MIDI_MAX = 88


def _channel_and_hand_for_role(role: str, midi: int) -> tuple[int, str]:
    """Map separated stem role to UNSTRUNG 16-channel rack & HandRole."""
    norm = role.strip().lower()
    if norm == "vocals":
        return 2, "ensemble"
    if norm == "guitar":
        return 6, "ensemble"
    if norm == "bass":
        return 7, "left"
    if norm == "drums":
        return 9, "ensemble"
    if norm == "strings":
        return 1, "ensemble"
    return 0, ("left" if midi < 60 else "right")


def _infer_chord_from_pitches(pitches: list[int], tonic_pc: int) -> dict[str, Any]:
    """Infer a unstrung-protocol ChordSpec from simultaneous/measure bass & harmony pitches."""
    if not pitches:
        return {
            "rootRelPc": 0,
            "quality": "maj",
            "bassRelPc": None,
            "roman": "I",
            "isBorrowed": False,
            "tension": 0.15,
            "tensionPhase": "home",
        }

    low = sorted(pitches)
    bass_pc = low[0] % 12
    pcs = sorted({p % 12 for p in low})
    root_pc = bass_pc
    rel_intervals = {(pc - root_pc) % 12 for pc in pcs}

    if 3 in rel_intervals and 7 in rel_intervals:
        quality = "m7" if 10 in rel_intervals else "min"
    elif 4 in rel_intervals and 11 in rel_intervals:
        quality = "maj7"
    elif 4 in rel_intervals and 10 in rel_intervals:
        quality = "7"
    elif 3 in rel_intervals and 6 in rel_intervals:
        quality = "dim"
    elif 2 in rel_intervals and 4 not in rel_intervals and 3 not in rel_intervals:
        quality = "sus2"
    elif 5 in rel_intervals and 4 not in rel_intervals and 3 not in rel_intervals:
        quality = "sus4"
    elif 4 in rel_intervals and 2 in rel_intervals:
        quality = "add9"
    elif 3 in rel_intervals:
        quality = "min"
    else:
        quality = "maj"

    root_rel = (root_pc - tonic_pc) % 12
    tension = 0.55 if quality in {"7", "dim"} else (0.35 if quality in {"min", "m7", "sus4"} else 0.2)
    return {
        "rootRelPc": int(root_rel),
        "quality": quality,
        "bassRelPc": None,
        "roman": "",
        "isBorrowed": False,
        "tension": tension,
        "tensionPhase": "motion" if root_rel != 0 else "home",
    }


def notes_to_action_sequence_and_piece(
    *,
    stem_notes: dict[str, list[dict[str, Any]]],
    pedal_events: list[dict[str, float]],
    duration_sec: float,
    title: str,
    piece_id: str | None = None,
) -> tuple[float, dict[str, Any], dict[str, Any]]:
    """Build lossless ActionSequence and ConcertPiece JSON matching unstrung-protocol."""
    pid = piece_id or f"sep_{uuid.uuid4().hex[:10]}"
    all_notes: list[dict[str, Any]] = []
    for role, notes in stem_notes.items():
        for n in notes:
            all_notes.append({**n, "role": role})
    all_notes.sort(key=lambda item: (float(item["startSec"]), int(item["midi"])))

    pitched_notes = [n for n in all_notes if str(n.get("role", "")) != "drums"]
    tempo_source = pitched_notes if len(pitched_notes) >= 4 else all_notes
    key_source = pitched_notes if pitched_notes else all_notes

    bpm, _ = estimate_tempo_and_curve(tempo_source, default_bpm=90.0)
    tonic_pc, is_minor = estimate_key_and_mode(key_source)
    sec_per_beat = 60.0 / max(bpm, 20.0)
    beats_per_measure = 4.0
    sec_per_measure = beats_per_measure * sec_per_beat
    total_measures = max(1, math.ceil(max(duration_sec, 0.5) / sec_per_measure))

    # 1. Lossless ActionSequence across all separated stems & channels
    raw_events: list[dict[str, Any]] = []
    for n in all_notes:
        midi = int(np.clip(n["midi"], 0, 127))
        vel = int(np.clip(n.get("velocity", 72), 1, 127))
        start_ms = max(0.0, float(n["startSec"]) * 1000.0)
        end_ms = max(start_ms + 25.0, float(n["endSec"]) * 1000.0)
        measure_idx = max(0, int(float(n["startSec"]) // sec_per_measure))

        role = str(n.get("role", "piano"))
        channel, hand = _channel_and_hand_for_role(role, midi)

        raw_events.append(
            {
                "timestampMs": round(start_ms, 3),
                "hand": hand,
                "channel": channel,
                "midi": midi,
                "velocity": vel,
                "isNoteOn": True,
                "measureIndex": measure_idx,
                "branch": "standard",
            }
        )
        raw_events.append(
            {
                "timestampMs": round(end_ms, 3),
                "hand": hand,
                "channel": channel,
                "midi": midi,
                "velocity": 0,
                "isNoteOn": False,
                "measureIndex": measure_idx,
                "branch": "standard",
            }
        )

    raw_events.sort(key=lambda e: (e["timestampMs"], 0 if not e["isNoteOn"] else 1, e["channel"], e["midi"]))

    controls: list[dict[str, Any]] = []
    for ev in pedal_events:
        controls.append(
            {
                "timestampMs": round(max(0.0, float(ev["timeSec"]) * 1000.0), 3),
                "channel": int(ev.get("channel", 0)),
                "cc": int(ev.get("cc", 64)),
                "value": round(float(np.clip(ev["value"], 0.0, 1.0)), 4),
            }
        )

    action_sequence = {
        "schemaVersion": 4,
        "pieceId": pid,
        "title": title,
        "bpm": round(bpm, 2),
        "durationMs": round(max(duration_sec * 1000.0, 100.0), 3),
        "events": raw_events,
        "controls": controls,
    }

    # 2. MeasureScore-based ConcertPiece (pitched instruments for harmonic/melodic grid)
    measures: list[dict[str, Any]] = []
    anchor_midi = 72 + tonic_pc

    for m_idx in range(total_measures):
        m_start = m_idx * sec_per_measure
        m_end = (m_idx + 1) * sec_per_measure
        m_notes = [n for n in pitched_notes if m_start <= float(n["startSec"]) < m_end]

        left_pitches = [int(n["midi"]) for n in m_notes if int(n["midi"]) < 60]
        right_notes = [
            n
            for n in m_notes
            if int(n["midi"]) >= 60 or str(n.get("role", "")) in {"vocals", "guitar"}
        ]
        if not right_notes and m_notes:
            right_notes = m_notes

        chord_spec = _infer_chord_from_pitches(
            left_pitches if left_pitches else [int(n["midi"]) for n in m_notes],
            tonic_pc,
        )
        chords = [
            {
                "beat": 0.0,
                "duration": beats_per_measure,
                "chord": chord_spec,
                "arpStyle": "lyrical_roll",
                "dynamics": 0.55,
                "pedalDepth": 0.72,
                "pedalRefresh": True,
                "arpDensity": None,
            }
        ]

        melody: list[dict[str, Any]] = []
        for n in right_notes:
            beat = max(0.0, min(beats_per_measure - 0.05, (float(n["startSec"]) - m_start) / sec_per_beat))
            dur_beats = max(0.125, (float(n["endSec"]) - float(n["startSec"])) / sec_per_beat)
            midi = int(np.clip(n["midi"], 0, 127))
            ch, _ = _channel_and_hand_for_role(str(n.get("role", "piano")), midi)
            melody.append(
                {
                    "beat": round(beat, 3),
                    "duration": round(dur_beats, 3),
                    "relSemitone": int(midi - anchor_midi),
                    "velocity": int(np.clip(n.get("velocity", 72), 1, 127)),
                    "articulation": "legato",
                    "midiOverride": midi,
                    "channel": ch,
                }
            )

        measures.append(
            {
                "measureIndex": m_idx,
                "sectionName": f"Measure {m_idx + 1}",
                "beatsPerMeasure": beats_per_measure,
                "rubatoFactor": 1.0,
                "causalNote": "",
                "chords": chords,
                "melody": melody,
            }
        )

    piece = {
        "schemaVersion": 4,
        "id": pid,
        "title": title,
        "titleEn": title,
        "subtitle": "Separated & Transcribed Multi-Track Score",
        "composer": "Audio Separation",
        "composerEn": "Audio Separation",
        "homeTonicPc": int(tonic_pc),
        "isMinorMode": bool(is_minor),
        "baseBpm": round(bpm, 2),
        "beatsPerMeasure": beats_per_measure,
        "defaultArpStyle": "lyrical_roll",
        "difficulty": "intermediate",
        "tags": ["separated", "transcribed"],
        "durationSec": round(duration_sec, 3),
        "favorite": False,
        "source": "audio_separation",
        "description": "Extracted multi-stem transcription",
        "measures": measures,
    }
    return bpm, action_sequence, piece


def _separate_with_audio_separator(
    in_wav_path: Path,
    out_dir: Path,
    config: WorkerConfig,
) -> dict[str, Path]:
    from audio_separator.separator import Separator  # type: ignore[import-not-found]

    config.cache_path.mkdir(parents=True, exist_ok=True)
    separator = Separator(
        output_dir=str(out_dir),
        model_file_dir=str(config.cache_path),
        output_format="WAV",
    )
    if config.separator_model and config.separator_model != "htdemucs_6s":
        separator.load_model(model_filename=config.separator_model)
    else:
        separator.load_model()
    output_files = separator.separate(str(in_wav_path))

    stems: dict[str, Path] = {}
    for rel_or_abs in output_files:
        p = Path(rel_or_abs)
        if not p.is_absolute():
            p = out_dir / p
        lower = p.stem.lower()
        if "vocal" in lower:
            stems["vocals"] = p
        elif "piano" in lower or "instrumental" in lower or "no_vocals" in lower:
            stems["piano"] = p
        elif "guitar" in lower:
            stems["guitar"] = p
        elif "bass" in lower:
            stems["bass"] = p
        elif "drum" in lower:
            stems["drums"] = p
        elif "other" in lower:
            stems["other"] = p
        else:
            stems[lower] = p
    return stems


def _demucs_device_flag(config: WorkerConfig) -> str:
    resolved_dev, _ = resolve_device(config.device)
    if resolved_dev == "cuda":
        return "cuda"
    if resolved_dev == "mps":
        return "mps"
    return "cpu"


def _separate_with_demucs(
    in_wav_path: Path,
    out_dir: Path,
    config: WorkerConfig,
) -> dict[str, Path]:
    model_name = config.separator_model or "htdemucs_6s"
    demucs_device = _demucs_device_flag(config)
    cmd = [
        sys.executable,
        "-m",
        "demucs.separate",
        "-n",
        model_name,
        "-d",
        demucs_device,
        "-o",
        str(out_dir),
        str(in_wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
    if proc.returncode != 0:
        raise WorkerError(
            500,
            "SEPARATION_FAILED",
            f"Demucs stem separation failed with exit code {proc.returncode}",
            detail=proc.stderr[-500:] if proc.stderr else None,
        )
    stems: dict[str, Path] = {}
    for wav_file in out_dir.rglob("*.wav"):
        stems[wav_file.stem.lower()] = wav_file
    return stems


def _get_piano_transcriptor(pti_cls: Any, device: str) -> Any:
    cache_key = (id(pti_cls), device)
    with _PTI_LOCK:
        cached = _PTI_CACHE.get(cache_key)
        if cached is not None:
            return cached
        instance = pti_cls(device=device)
        _PTI_CACHE[cache_key] = instance
        return instance


def _transcribe_piano_wav(
    wav_path: Path,
    config: WorkerConfig,
) -> tuple[str, list[dict[str, Any]], list[dict[str, float]]]:
    """Transcribe polyphonic piano/other stem using installed high-res model on resolved device."""
    if _has_module("piano_transcription_inference"):
        from piano_transcription_inference import (  # type: ignore[import-not-found]
            PianoTranscription,
        )
        from piano_transcription_inference import (  # type: ignore[import-not-found]
            sample_rate as pti_sr,
        )

        audio, _ = decode_audio_bytes(
            wav_path.read_bytes(),
            filename=wav_path.name,
            target_sr=int(pti_sr),
        )
        if len(audio) == 0 or float(np.max(np.abs(audio))) < 1e-4:
            return "piano_transcription_inference", [], []

        resolved_dev, _ = resolve_device(config.device)
        device = "cuda" if resolved_dev == "cuda" else "cpu"
        transcriptor = _get_piano_transcriptor(PianoTranscription, device)
        res = transcriptor.transcribe(audio, midi_path=None)
        notes: list[dict[str, Any]] = []
        for ev in res.get("est_note_events", []):
            notes.append(
                {
                    "startSec": round(float(ev["onset_time"]), 4),
                    "endSec": round(max(float(ev["onset_time"]) + 0.03, float(ev["offset_time"])), 4),
                    "midi": int(np.clip(int(ev["midi_note"]), 0, 127)),
                    "velocity": int(np.clip(int(ev.get("velocity", 72)), 1, 127)),
                    "confidence": 0.9,
                    "pitchBendCents": 0.0,
                }
            )
        pedals: list[dict[str, float]] = []
        for ped in res.get("est_pedal_events", []):
            pedals.append({"timeSec": float(ped["onset_time"]), "cc": 64, "value": 1.0, "channel": 0})
            pedals.append({"timeSec": float(ped["offset_time"]), "cc": 64, "value": 0.0, "channel": 0})
        return "piano_transcription_inference", notes, pedals

    if _has_module("basic_pitch"):
        from basic_pitch.inference import predict  # type: ignore[import-not-found]

        _, _, note_events = predict(str(wav_path))
        notes = []
        for start_s, end_s, pitch_midi, amp, _ in note_events:
            notes.append(
                {
                    "startSec": round(max(0.0, float(start_s)), 4),
                    "endSec": round(max(float(start_s) + 0.03, float(end_s)), 4),
                    "midi": int(np.clip(round(pitch_midi), 0, 127)),
                    "velocity": int(np.clip(round(40.0 + 80.0 * float(amp)), 24, 124)),
                    "confidence": round(float(np.clip(amp, 0.0, 1.0)), 4),
                    "pitchBendCents": 0.0,
                }
            )
        return "basic_pitch", notes, []

    raise CapabilityNotInstalledError(
        capability="piano_transcription",
        message="Polyphonic piano transcription backend is not installed.",
        install_hint="uv pip install 'unstrung-gpu-worker[transcription]'",
    )


def _lowpass_bass(samples: np.ndarray, sr: int, cutoff_hz: float = 380.0) -> np.ndarray:
    """Zero-phase low-pass filter isolating fundamental bass energy below ~380 Hz."""
    if len(samples) < 32:
        return samples
    try:
        from scipy.signal import butter, sosfiltfilt  # type: ignore[import-not-found]

        nyq = 0.5 * float(sr)
        norm = min(0.95, max(0.02, cutoff_hz / nyq))
        sos = butter(4, norm, btype="low", output="sos")
        return sosfiltfilt(sos, samples.astype(np.float64)).astype(np.float32)
    except ImportError:
        spec = np.fft.rfft(samples.astype(np.float64))
        freqs = np.fft.rfftfreq(len(samples), d=1.0 / float(sr))
        taper = 1.0 / (1.0 + (freqs / cutoff_hz) ** 8)
        return np.fft.irfft(spec * taper, n=len(samples)).astype(np.float32)


def _transcribe_bass_wav(
    wav_path: Path,
    config: WorkerConfig,
) -> tuple[str, list[dict[str, Any]]]:
    """Dedicated low-register bass pitch extraction (MIDI 36..=64 -> channel 7)."""
    samples, sr = decode_audio_bytes(wav_path.read_bytes(), filename=wav_path.name, target_sr=16000)
    duration_sec = float(len(samples)) / float(max(1, sr))
    if len(samples) < 512 or float(np.max(np.abs(samples))) < 0.008:
        return "bass_pitch", []

    filtered = _lowpass_bass(samples, sr, cutoff_hz=380.0)
    if float(np.max(np.abs(filtered))) < 0.005:
        filtered = samples

    backend_used = "dsp_yin_bass"
    times_sec: np.ndarray
    f0_hz: np.ndarray
    conf: np.ndarray
    rms: np.ndarray

    if _has_module("torchcrepe") and _has_module("torch"):
        try:
            times_sec, f0_hz, conf, rms = _torchcrepe_pitch_contour(
                filtered,
                sr=sr,
                config=config,
                f_min_hz=62.0,
                f_max_hz=340.0,
                hop_len=160,
            )
            backend_used = "torchcrepe_bass"
        except Exception as exc:
            logger.warning("torchcrepe bass extraction failed; falling back to YIN bass: %s", exc)
            times_sec, f0_hz, conf, rms = _yin_pitch_contour(
                filtered,
                sr=sr,
                frame_len=2048,
                hop_len=160,
                f_min_hz=62.0,
                f_max_hz=340.0,
            )
    else:
        times_sec, f0_hz, conf, rms = _yin_pitch_contour(
            filtered,
            sr=sr,
            frame_len=2048,
            hop_len=160,
            f_min_hz=62.0,
            f_max_hz=340.0,
        )

    notes = _segment_notes_from_contour(times_sec, f0_hz, conf, rms, duration_sec)
    for note in notes:
        midi = int(note["midi"])
        while midi < BASS_MIDI_MIN:
            midi += 12
        while midi > BASS_MIDI_MAX:
            midi -= 12
        note["midi"] = int(np.clip(midi, BASS_MIDI_MIN, BASS_MIDI_MAX))
    return backend_used, notes


def _compute_stft_and_onsets(
    samples: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_len: int = 512,
    wait_frames: int = 4,
    delta: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute STFT magnitude [bins, frames], freq axis [bins], and perceptual onset frame indices."""
    y = samples.astype(np.float32, copy=False)
    if _has_module("librosa"):
        import librosa  # type: ignore[import-not-found]

        stft_mag = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_len))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_len)
        onsets = librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=hop_len,
            units="frames",
            backtrack=False,
            delta=delta,
            wait=wait_frames,
        )
        return stft_mag, freqs, np.asarray(onsets, dtype=np.int64)

    # Pure NumPy STFT + log-spaced band spectral flux (perceptually balanced across bass & treble)
    pad = n_fft // 2
    padded = np.pad(y.astype(np.float64), (pad, pad))
    n_frames = 1 + max(0, (len(padded) - n_fft) // hop_len)
    win = np.hanning(n_fft)
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop_len)[:, None]
    frames = padded[idx] * win[None, :]
    stft_mag = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)).T
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

    edges = np.geomspace(35.0, max(1000.0, 0.45 * float(sr)), 33)
    band_energies = np.zeros((32, n_frames), dtype=np.float64)
    for b_idx in range(32):
        mask = (freqs >= edges[b_idx]) & (freqs <= edges[b_idx + 1])
        if np.any(mask):
            band_energies[b_idx] = np.mean(stft_mag[mask], axis=0)

    log_mag = np.log1p(band_energies)
    flux = np.zeros(n_frames, dtype=np.float64)
    if n_frames > 1:
        diff = np.maximum(0.0, log_mag[:, 1:] - log_mag[:, :-1])
        flux[1:] = np.sum(diff, axis=0)
    peak_flux = float(np.max(flux)) if n_frames > 0 else 0.0
    thresh = max(1e-4, delta * 2.0 * peak_flux)

    onsets_list: list[int] = []
    last = -wait_frames - 1
    for i in range(n_frames):
        left = flux[i - 1] if i > 0 else 0.0
        right = flux[i + 1] if i + 1 < n_frames else 0.0
        if flux[i] >= thresh and flux[i] >= left and flux[i] >= right and (i - last) >= wait_frames:
            onsets_list.append(i)
            last = i
    return stft_mag, freqs, np.asarray(onsets_list, dtype=np.int64)


def _compute_guitar_cqt_profile(
    samples: np.ndarray,
    sr: int,
    hop_len: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute semitone energy [49, n_frames] for MIDI 40..=88 and frame RMS."""
    if _has_module("librosa"):
        import librosa  # type: ignore[import-not-found]

        cqt = np.abs(
            librosa.cqt(
                samples.astype(np.float32),
                sr=sr,
                hop_length=hop_len,
                fmin=float(librosa.midi_to_hz(GUITAR_MIDI_MIN)),
                n_bins=GUITAR_MIDI_MAX - GUITAR_MIDI_MIN + 1,
                bins_per_octave=12,
            )
        )
        rms = librosa.feature.rms(y=samples.astype(np.float32), frame_length=1024, hop_length=hop_len)[0]
        n_f = min(cqt.shape[1], len(rms))
        return cqt[:, :n_f], rms[:n_f]

    # Pure NumPy STFT mapped to nearest semitone centers across MIDI 40..=88
    n_fft = 4096
    stft_mag, freqs, _ = _compute_stft_and_onsets(samples, sr=sr, n_fft=n_fft, hop_len=hop_len)
    n_bins = GUITAR_MIDI_MAX - GUITAR_MIDI_MIN + 1
    n_frames = stft_mag.shape[1]
    cqt = np.zeros((n_bins, n_frames), dtype=np.float64)
    for k in range(n_bins):
        midi = GUITAR_MIDI_MIN + k
        center_hz = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        bw = center_hz * 0.032
        mask = np.abs(freqs - center_hz) <= max(bw, float(sr) / float(n_fft))
        if np.any(mask):
            cqt[k] = np.max(stft_mag[mask], axis=0)

    pad = 512
    padded = np.pad(samples.astype(np.float64), (pad, pad))
    centers = np.clip(np.arange(n_frames) * hop_len, 0, max(0, len(samples) - 1))
    idx = np.arange(1024)[None, :] + centers[:, None]
    rms = np.sqrt(np.mean(padded[idx] ** 2, axis=1) + 1e-12)
    return cqt, rms


def _transcribe_guitar_wav(
    wav_path: Path,
    _config: WorkerConfig,
) -> tuple[str, list[dict[str, Any]]]:
    """Guitar stem polyphonic/melodic transcription mapped to channel 6 (MIDI 40..=88)."""
    if _has_module("basic_pitch"):
        from basic_pitch.inference import predict  # type: ignore[import-not-found]

        _, _, note_events = predict(str(wav_path))
        notes: list[dict[str, Any]] = []
        for start_s, end_s, pitch_midi, amp, _ in note_events:
            midi = round(float(pitch_midi))
            if midi < 36 or midi > 92:
                continue
            notes.append(
                {
                    "startSec": round(max(0.0, float(start_s)), 4),
                    "endSec": round(max(float(start_s) + 0.04, float(end_s)), 4),
                    "midi": int(np.clip(midi, GUITAR_MIDI_MIN, GUITAR_MIDI_MAX)),
                    "velocity": int(np.clip(round(40.0 + 80.0 * float(amp)), 24, 124)),
                    "confidence": round(float(np.clip(amp, 0.0, 1.0)), 4),
                    "pitchBendCents": 0.0,
                }
            )
        notes.sort(key=lambda n: (n["startSec"], n["midi"]))
        return "basic_pitch_guitar", notes

    samples, sr = decode_audio_bytes(wav_path.read_bytes(), filename=wav_path.name, target_sr=22050)
    duration_sec = float(len(samples)) / float(max(1, sr))
    if len(samples) < 512 or float(np.max(np.abs(samples))) < 0.008:
        return "guitar_cqt", []

    hop_len = 256
    cqt, rms = _compute_guitar_cqt_profile(samples, sr=sr, hop_len=hop_len)
    _, _, onsets = _compute_stft_and_onsets(
        samples,
        sr=sr,
        n_fft=2048,
        hop_len=hop_len,
        wait_frames=8,
        delta=0.10,
    )

    n_frames = cqt.shape[1]
    if n_frames == 0 or float(np.max(rms)) < 0.006:
        return "guitar_cqt", []

    peak_rms = float(np.max(rms))
    rms_floor = max(0.008, 0.18 * peak_rms)

    # Ensure initial active attack isn't missed if note starts near frame 0
    boundaries = sorted({int(f) for f in onsets if 0 <= int(f) < n_frames})
    if rms[0] >= rms_floor and (not boundaries or boundaries[0] > 3):
        boundaries.insert(0, 0)
    if not boundaries:
        active_idx = np.where(rms >= rms_floor)[0]
        if len(active_idx) == 0:
            return "guitar_cqt", []
        boundaries = [int(active_idx[0])]

    boundaries.append(n_frames)
    raw_notes: list[dict[str, Any]] = []
    frame_sec = float(hop_len) / float(sr)

    for idx_b in range(len(boundaries) - 1):
        s_f = boundaries[idx_b]
        e_f = boundaries[idx_b + 1]
        seg_rms = rms[s_f:e_f]
        active = np.where(seg_rms >= rms_floor)[0]
        if len(active) < 3:
            continue

        # Split contiguous active regions so silent gaps inside an inter-onset interval are never bridged
        runs = np.split(active, np.where(np.diff(active) > 2)[0] + 1)
        for run in runs:
            if len(run) < 3:
                continue
            first_act = s_f + int(run[0])
            last_act = s_f + int(run[-1]) + 1
            start_sec = max(0.0, float(first_act) * frame_sec)
            end_sec = min(duration_sec, float(last_act) * frame_sec)
            if (end_sec - start_sec) < 0.045:
                continue

            core_start = first_act + 1 if (last_act - first_act) >= 5 else first_act
            core_end = min(last_act, core_start + max(3, int(0.18 / frame_sec)))
            profile = np.mean(cqt[:, core_start:core_end], axis=1)
            prof_max = float(np.max(profile))
            if prof_max <= 1e-6:
                continue

            # Local semitone peaks above threshold, suppressing octave/twelfth harmonics
            candidates: list[tuple[float, int]] = []
            for k in range(len(profile)):
                val = float(profile[k])
                if val < 0.36 * prof_max:
                    continue
                left_v = float(profile[k - 1]) if k > 0 else 0.0
                right_v = float(profile[k + 1]) if k + 1 < len(profile) else 0.0
                if val < left_v or val < right_v:
                    continue
                # Suppress 2nd harmonic (octave) and 3rd harmonic (octave+5th) when lower root dominates
                if k >= 12 and float(profile[k - 12]) >= 0.60 * val:
                    continue
                if k >= 19 and float(profile[k - 19]) >= 0.72 * val:
                    continue
                candidates.append((val, GUITAR_MIDI_MIN + k))

            candidates.sort(key=lambda pair: pair[0], reverse=True)
            seg_mean_rms = float(np.mean(rms[first_act:last_act]))
            rel_amp = np.clip(seg_mean_rms / max(peak_rms, 1e-4), 0.0, 1.0)
            vel = int(np.clip(round(42.0 + 78.0 * np.sqrt(rel_amp)), 28, 124))

            for val, midi in candidates[:6]:
                raw_notes.append(
                    {
                        "startSec": round(start_sec, 4),
                        "endSec": round(max(start_sec + 0.03, end_sec), 4),
                        "midi": int(midi),
                        "velocity": vel,
                        "confidence": round(float(np.clip(val / prof_max, 0.35, 0.96)), 4),
                        "pitchBendCents": 0.0,
                    }
                )

    # Merge contiguous same-pitch segments split only by attack transients without an amplitude dip
    raw_notes.sort(key=lambda n: (n["midi"], n["startSec"]))
    notes: list[dict[str, Any]] = []
    for item in raw_notes:
        if notes and notes[-1]["midi"] == item["midi"]:
            prev = notes[-1]
            gap = float(item["startSec"]) - float(prev["endSec"])
            if gap <= 0.045:
                f_mid0 = max(0, round(float(prev["endSec"]) / frame_sec) - 1)
                f_mid1 = min(n_frames, round(float(item["startSec"]) / frame_sec) + 2)
                dip_rms = float(np.min(rms[f_mid0:f_mid1])) if f_mid1 > f_mid0 else 0.0
                if dip_rms >= 0.45 * rms_floor and dip_rms >= 0.35 * peak_rms:
                    prev["endSec"] = max(float(prev["endSec"]), float(item["endSec"]))
                    prev["velocity"] = max(int(prev["velocity"]), int(item["velocity"]))
                    prev["confidence"] = max(float(prev["confidence"]), float(item["confidence"]))
                    continue
        notes.append(item)

    notes.sort(key=lambda n: (n["startSec"], n["midi"]))
    return "guitar_cqt", notes


def _transcribe_drums_wav(
    wav_path: Path,
    _config: WorkerConfig,
) -> tuple[str, list[dict[str, Any]]]:
    """Real spectral onset drum extractor splitting Kick(36)/Snare(38)/Hi-Hat(42) on channel 9."""
    samples, sr = decode_audio_bytes(wav_path.read_bytes(), filename=wav_path.name, target_sr=44100)
    duration_sec = float(len(samples)) / float(max(1, sr))
    if len(samples) < 512 or float(np.max(np.abs(samples))) < 0.008:
        return "drums_onset_bands", []

    n_fft = 2048
    hop_len = 512
    stft_mag, freqs, onsets = _compute_stft_and_onsets(
        samples,
        sr=sr,
        n_fft=n_fft,
        hop_len=hop_len,
        wait_frames=4,
        delta=0.07,
    )
    n_frames = stft_mag.shape[1]
    if n_frames == 0:
        return "drums_onset_bands", []

    power = stft_mag * stft_mag
    low_mask = (freqs >= 25.0) & (freqs <= 150.0)
    mid_mask = (freqs >= 200.0) & (freqs <= 2500.0)
    high_mask = (freqs >= 5000.0) & (freqs <= min(18000.0, 0.48 * float(sr)))

    frame_sec = float(hop_len) / float(sr)
    peak_sample_abs = float(np.max(np.abs(samples)))
    hit_stats: list[tuple[float, float, float, float, float]] = []

    # Check if energy starts abruptly at frame 0 (first hit missed by flux)
    onset_list = [int(f) for f in onsets if 0 <= int(f) < n_frames]
    win_start_rms = float(np.sqrt(np.mean(samples[: min(len(samples), 2048)] ** 2) + 1e-12))
    if win_start_rms >= 0.15 * peak_sample_abs and (not onset_list or onset_list[0] > 3):
        onset_list.insert(0, 0)

    for f_idx in onset_list:
        s0 = max(0, f_idx * hop_len - 256)
        s1 = min(len(samples), s0 + 2048)
        hit_rms = float(np.sqrt(np.mean(samples[s0:s1] ** 2) + 1e-12))
        if hit_rms < max(0.01, 0.06 * peak_sample_abs):
            continue

        f_end = min(n_frames, f_idx + 4)
        e_low = float(np.sum(power[low_mask, f_idx:f_end])) if np.any(low_mask) else 0.0
        e_mid = float(np.sum(power[mid_mask, f_idx:f_end])) if np.any(mid_mask) else 0.0
        e_high = float(np.sum(power[high_mask, f_idx:f_end])) if np.any(high_mask) else 0.0
        t_sec = max(0.0, float(f_idx) * frame_sec)
        hit_stats.append((t_sec, hit_rms, e_low, e_mid, e_high))

    if not hit_stats:
        return "drums_onset_bands", []

    peak_rms = max(h[1] for h in hit_stats)
    peak_low = max(h[2] for h in hit_stats)
    peak_high = max(h[4] for h in hit_stats)

    notes: list[dict[str, Any]] = []
    for t_sec, hit_rms, e_low, e_mid, e_high in hit_stats:
        total_e = e_low + e_mid + e_high + 1e-12
        band_scores = [
            (e_low, DRUM_KICK_MIDI),
            (e_mid, DRUM_SNARE_MIDI),
            (e_high, DRUM_HIHAT_MIDI),
        ]
        band_scores.sort(key=lambda item: item[0], reverse=True)
        top_e, top_midi = band_scores[0]
        if top_e <= 1e-9:
            continue

        chosen = [top_midi]
        # Allow simultaneous kick + hi-hat when both extreme bands surge cleanly
        if (
            top_midi == DRUM_KICK_MIDI
            and e_high >= max(0.28 * e_low, 0.35 * peak_high)
            and e_mid < 0.75 * e_low
        ):
            chosen.append(DRUM_HIHAT_MIDI)
        elif (
            top_midi == DRUM_HIHAT_MIDI
            and e_low >= max(0.28 * e_high, 0.35 * peak_low)
            and e_mid < 0.75 * e_high
        ):
            chosen.append(DRUM_KICK_MIDI)

        vel = int(np.clip(round(44.0 + 78.0 * np.sqrt(hit_rms / max(peak_rms, 1e-5))), 32, 124))
        conf = float(np.clip(top_e / total_e, 0.4, 0.98))
        for midi_drum in chosen:
            notes.append(
                {
                    "startSec": round(t_sec, 4),
                    "endSec": round(min(duration_sec, t_sec + 0.08), 4),
                    "midi": midi_drum,
                    "velocity": vel,
                    "confidence": round(conf, 4),
                    "pitchBendCents": 0.0,
                }
            )

    notes.sort(key=lambda n: (n["startSec"], n["midi"]))
    return "drums_onset_bands", notes


def separate_and_transcribe_bytes(
    audio_bytes: bytes,
    filename: str,
    config: WorkerConfig,
) -> dict[str, Any]:
    """Separate uploaded audio into stems and transcribe into ActionSequence + ConcertPiece."""
    has_audio_sep = _has_module("audio_separator")
    has_demucs = _has_module("demucs")
    has_pti = _has_module("piano_transcription_inference")
    has_bp = _has_module("basic_pitch")

    if not (has_audio_sep or has_demucs) and not (has_pti or has_bp):
        raise CapabilityNotInstalledError(
            capability="separator_and_transcription",
            message=(
                "Audio stem separation and polyphonic transcription require optional ML models "
                "(audio-separator/demucs and piano_transcription_inference/basic_pitch)."
            ),
            install_hint="uv pip install 'unstrung-gpu-worker[separation,transcription]'",
        )

    if not (has_pti or has_bp):
        raise CapabilityNotInstalledError(
            capability="piano_transcription",
            message="Polyphonic transcription model is not installed.",
            install_hint="uv pip install 'unstrung-gpu-worker[transcription]'",
        )

    samples, sr = decode_audio_bytes(audio_bytes, filename=filename, target_sr=44100)
    duration_sec = float(len(samples)) / float(max(1, sr))
    title = Path(filename).stem or "Separated Piece"

    with tempfile.TemporaryDirectory(prefix="unstrung_sep_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        in_wav = tmp_dir / "input.wav"
        in_wav.write_bytes(encode_wav_bytes(samples, sample_rate=sr))

        sep_backend_used = ""
        stem_files: dict[str, Path] = {}

        if config.separator_backend == "demucs" and has_demucs:
            stem_files = _separate_with_demucs(in_wav, tmp_dir / "stems", config)
            sep_backend_used = "demucs"
        elif has_audio_sep:
            stem_files = _separate_with_audio_separator(in_wav, tmp_dir / "stems", config)
            sep_backend_used = "audio_separator"
        elif has_demucs:
            stem_files = _separate_with_demucs(in_wav, tmp_dir / "stems", config)
            sep_backend_used = "demucs"
        else:
            # Transcriber-only fallback on the full mix if user intentionally installed only [transcription]
            stem_files = {"piano": in_wav}
            sep_backend_used = "direct_mix"

        stem_notes: dict[str, list[dict[str, Any]]] = {}
        all_pedals: list[dict[str, float]] = []
        transcriber_used = ""
        stems_payload: list[dict[str, Any]] = []

        for role, stem_path in sorted(stem_files.items()):
            stem_raw = stem_path.read_bytes()
            if role == "vocals":
                vocal_res = transcribe_samples(
                    *decode_audio_bytes(stem_raw, filename=stem_path.name, target_sr=16000),
                    config=config,
                )
                notes = vocal_res["notes"]
                stem_notes.setdefault("vocals", []).extend(notes)
            elif role == "drums":
                _, notes = _transcribe_drums_wav(stem_path, config)
                stem_notes.setdefault("drums", []).extend(notes)
            elif role == "bass":
                _, notes = _transcribe_bass_wav(stem_path, config)
                stem_notes.setdefault("bass", []).extend(notes)
            elif role == "guitar":
                _, notes = _transcribe_guitar_wav(stem_path, config)
                stem_notes.setdefault("guitar", []).extend(notes)
            else:
                # "piano", "other", or fallback mix -> ByteDance high-res piano transcription w/ CC64 pedal
                transcriber_used, notes, pedals = _transcribe_piano_wav(stem_path, config)
                stem_notes.setdefault(role, []).extend(notes)
                all_pedals.extend(pedals)

            stems_payload.append(
                {
                    "name": stem_path.name,
                    "role": role,
                    "noteCount": len(notes),
                    "format": "wav",
                    "audioBase64": base64.b64encode(stem_raw).decode("ascii"),
                }
            )

        bpm, action_seq, piece = notes_to_action_sequence_and_piece(
            stem_notes=stem_notes,
            pedal_events=all_pedals,
            duration_sec=duration_sec,
            title=title,
        )
        backend_label = (
            f"{sep_backend_used}+{transcriber_used}" if transcriber_used else sep_backend_used
        )
        return {
            "ok": True,
            "backend": backend_label,
            "durationSec": round(duration_sec, 4),
            "estimatedBpm": bpm,
            "stems": stems_payload,
            "actionSequence": action_seq,
            "piece": piece,
        }
