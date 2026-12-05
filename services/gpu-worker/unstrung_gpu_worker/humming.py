"""Real humming WAV pitch contour, onset/note segmentation, key/mode, and BPM estimator."""

from __future__ import annotations

import logging
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .audio_io import decode_audio_bytes, encode_wav_bytes, resample_mono
from .capabilities import _has_module, resolve_device
from .config import WorkerConfig

logger = logging.getLogger(__name__)

TARGET_SR = 16000
FRAME_LEN = 1024
HOP_LEN = 160  # 10 ms at 16 kHz
F_MIN_HZ = 65.0
F_MAX_HZ = 1100.0
YIN_THRESHOLD = 0.16

# Krumhansl-Kessler pitch-class key profiles
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)


def _hz_to_midi(hz: np.ndarray | float) -> np.ndarray | float:
    return 69.0 + 12.0 * np.log2(np.maximum(hz, 1e-6) / 440.0)


def _median_filter_1d(arr: np.ndarray, kernel: int = 5) -> np.ndarray:
    """Median filter ignoring zeros (unvoiced frames stay unvoiced)."""
    if len(arr) == 0 or kernel <= 1:
        return arr
    pad = kernel // 2
    out = arr.copy()
    for i in range(len(arr)):
        if arr[i] <= 0.0:
            continue
        lo = max(0, i - pad)
        hi = min(len(arr), i + pad + 1)
        voiced = arr[lo:hi]
        voiced = voiced[voiced > 0.0]
        if len(voiced) > 0:
            out[i] = float(np.median(voiced))
    return out


def _yin_pitch_contour(
    samples: np.ndarray,
    sr: int = TARGET_SR,
    frame_len: int = FRAME_LEN,
    hop_len: int = HOP_LEN,
    f_min_hz: float = F_MIN_HZ,
    f_max_hz: float = F_MAX_HZ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized batched FFT-accelerated YIN pitch estimator.
    Returns (times_sec, f0_hz, confidence, rms) per frame.
    """
    n_samples = len(samples)
    if n_samples < frame_len:
        samples = np.pad(samples, (0, frame_len - n_samples))
        n_samples = len(samples)

    # Gentle DC removal
    x = samples.astype(np.float64)
    x = x - np.mean(x)

    n_frames = 1 + max(0, (n_samples - frame_len) // hop_len)
    # Build strided frames [n_frames, frame_len]
    idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop_len)[:, None]
    frames = x[idx]
    times_sec = (np.arange(n_frames, dtype=np.float64) * hop_len + frame_len * 0.25) / float(sr)

    w_half = frame_len // 2
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_rms = float(np.max(rms)) if len(rms) > 0 else 0.0
    rms_thresh = max(0.006, 0.055 * peak_rms)

    # Batched FFT cross-correlation R(t, tau) = sum_{j=0}^{w_half-1} x[j] * x[j + tau]
    n_fft = 1 << (frame_len + w_half - 1).bit_length()
    x0 = frames[:, :w_half]
    x_full = frames[:, :frame_len]
    fft_x0 = np.fft.rfft(x0, n=n_fft, axis=1)
    fft_full = np.fft.rfft(x_full, n=n_fft, axis=1)
    acf = np.fft.irfft(np.conj(fft_x0) * fft_full, n=n_fft, axis=1)[:, :w_half]

    # Cumulative energy terms for exact YIN difference function d(tau)
    sq = frames * frames
    csum = np.concatenate([np.zeros((n_frames, 1), dtype=np.float64), np.cumsum(sq, axis=1)], axis=1)
    e0 = csum[:, w_half : w_half + 1]
    taus = np.arange(w_half, dtype=np.int32)
    e_tau = csum[:, w_half + taus] - csum[:, taus]
    diff = np.maximum(0.0, e0 + e_tau - 2.0 * acf)

    # Cumulative mean normalized difference function (CMNDF)
    cmndf = np.ones_like(diff)
    if w_half > 1:
        cum_diff = np.cumsum(diff[:, 1:], axis=1)
        tau_div = np.arange(1, w_half, dtype=np.float64)[None, :]
        denom = np.maximum(cum_diff, 1e-12)
        cmndf[:, 1:] = diff[:, 1:] * tau_div / denom

    tau_min = max(2, math.floor(sr / f_max_hz))
    tau_max = min(w_half - 2, math.ceil(sr / f_min_hz))

    f0_hz = np.zeros(n_frames, dtype=np.float64)
    conf = np.zeros(n_frames, dtype=np.float64)

    for i in range(n_frames):
        if rms[i] < rms_thresh:
            continue
        row = cmndf[i]
        sub = row[tau_min : tau_max + 1]
        if len(sub) < 3:
            continue

        # Find first dip below YIN_THRESHOLD, walking to its local minimum
        below = np.where(sub < YIN_THRESHOLD)[0]
        if len(below) > 0:
            k = int(below[0])
            while k + 1 < len(sub) and sub[k + 1] <= sub[k]:
                k += 1
            tau = tau_min + k
        else:
            k = int(np.argmin(sub))
            tau = tau_min + k

        val = float(row[tau])
        periodicity = max(0.0, min(1.0, 1.0 - val))
        if val > 0.35:
            continue

        # Parabolic sub-sample refinement
        if 1 <= tau < w_half - 1:
            y_m1 = row[tau - 1]
            y_0 = row[tau]
            y_p1 = row[tau + 1]
            denom_p = 2.0 * (y_m1 - 2.0 * y_0 + y_p1)
            if abs(denom_p) > 1e-12:
                shift = np.clip((y_m1 - y_p1) / denom_p, -0.5, 0.5)
                tau_refined = float(tau) + float(shift)
            else:
                tau_refined = float(tau)
        else:
            tau_refined = float(tau)

        freq = float(sr) / max(tau_refined, 1.0)
        if f_min_hz <= freq <= f_max_hz:
            f0_hz[i] = freq
            conf[i] = periodicity

    return times_sec, f0_hz, conf, rms


def _centered_frame_rms(
    samples: np.ndarray,
    n_frames: int,
    frame_len: int = 320,
    hop_len: int = HOP_LEN,
) -> np.ndarray:
    """Compute centered frame RMS aligned with torchcrepe's pad=True frame centers."""
    if n_frames <= 0 or len(samples) == 0:
        return np.zeros(max(0, n_frames), dtype=np.float64)
    half = frame_len // 2
    padded = np.pad(samples.astype(np.float64), (half, half))
    centers = np.clip(np.arange(n_frames, dtype=np.int64) * hop_len, 0, len(samples) - 1)
    idx = np.arange(frame_len, dtype=np.int64)[None, :] + centers[:, None]
    frames = padded[idx]
    return np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)


def _torchcrepe_pitch_contour(
    samples: np.ndarray,
    sr: int = TARGET_SR,
    config: WorkerConfig | None = None,
    f_min_hz: float = F_MIN_HZ,
    f_max_hz: float = F_MAX_HZ,
    hop_len: int = HOP_LEN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run CREPE neural pitch tracking via torchcrepe on resolved cuda/mps/cpu device."""
    import torch
    import torchcrepe  # type: ignore[import-not-found]

    work = resample_mono(samples, sr, TARGET_SR) if sr != TARGET_SR else samples.astype(np.float32, copy=False)
    n_frames_est = 1 + len(work) // hop_len
    rms_est = _centered_frame_rms(work, n_frames_est, frame_len=320, hop_len=hop_len)
    if len(work) == 0 or (len(rms_est) > 0 and float(np.max(rms_est)) < 1e-4):
        times_empty = np.arange(n_frames_est, dtype=np.float64) * (hop_len / float(TARGET_SR))
        zeros = np.zeros(n_frames_est, dtype=np.float64)
        return times_empty, zeros, zeros, rms_est

    req_dev = config.device if config is not None else "auto"
    resolved_dev, _ = resolve_device(req_dev)
    torch_dev = resolved_dev if resolved_dev in {"cuda", "mps"} else "cpu"

    audio = torch.from_numpy(np.ascontiguousarray(work, dtype=np.float32)).unsqueeze(0)
    pitch_t, period_t = torchcrepe.predict(
        audio,
        TARGET_SR,
        hop_length=hop_len,
        fmin=float(f_min_hz),
        fmax=float(f_max_hz),
        model="full",
        decoder=torchcrepe.decode.viterbi,
        batch_size=2048,
        device=torch_dev,
        return_periodicity=True,
    )
    f0_raw = pitch_t.squeeze(0).detach().cpu().numpy().astype(np.float64)
    period = period_t.squeeze(0).detach().cpu().numpy().astype(np.float64)
    n_frames = len(f0_raw)
    times_sec = np.arange(n_frames, dtype=np.float64) * (hop_len / float(TARGET_SR))
    rms = _centered_frame_rms(work, n_frames, frame_len=320, hop_len=hop_len)

    peak_rms = float(np.max(rms)) if len(rms) > 0 else 0.0
    rms_thresh = max(0.006, 0.055 * peak_rms)
    voiced = (
        (rms >= rms_thresh)
        & (period >= 0.25)
        & (f0_raw >= f_min_hz)
        & (f0_raw <= f_max_hz)
    )
    f0_hz = np.where(voiced, f0_raw, 0.0)
    conf = np.where(voiced, np.clip(period, 0.0, 1.0), 0.0)
    return times_sec, f0_hz, conf, rms


def _segment_notes_from_contour(
    times_sec: np.ndarray,
    f0_hz: np.ndarray,
    conf: np.ndarray,
    rms: np.ndarray,
    duration_sec: float,
) -> list[dict[str, Any]]:
    """Convert frame-level F0 contour into clean TranscribedNote dicts."""
    n = len(times_sec)
    if n == 0 or not np.any(f0_hz > 0.0):
        return []

    midi_raw = np.where(f0_hz > 0.0, _hz_to_midi(np.maximum(f0_hz, 1.0)), 0.0)
    midi_smooth = _median_filter_1d(midi_raw, kernel=5)
    hop_sec = float(times_sec[1] - times_sec[0]) if n > 1 else (HOP_LEN / float(TARGET_SR))

    peak_rms = float(np.max(rms)) if len(rms) > 0 else 1.0
    min_rms = max(1e-5, float(np.percentile(rms[f0_hz > 0.0], 10))) if np.any(f0_hz > 0.0) else 1e-5

    raw_segments: list[tuple[int, int]] = []
    cur_start: int | None = None
    cur_pitches: list[float] = []
    local_peak_rms = 0.0
    dip_low_rms = float("inf")

    for i in range(n):
        m = float(midi_smooth[i])
        r = float(rms[i])
        if m <= 0.0:
            if cur_start is not None:
                raw_segments.append((cur_start, i - 1))
                cur_start = None
                cur_pitches = []
                local_peak_rms = 0.0
                dip_low_rms = float("inf")
            continue

        if cur_start is None:
            cur_start = i
            cur_pitches = [m]
            local_peak_rms = r
            dip_low_rms = r
            continue

        med_pitch = float(np.median(cur_pitches))
        pitch_jump = abs(m - med_pitch) > 0.65

        # Detect clear re-articulation dip in amplitude (same-pitch repeated notes)
        local_peak_rms = max(local_peak_rms, r)
        if r < 0.42 * local_peak_rms:
            dip_low_rms = min(dip_low_rms, r)
        rearticulated = (
            dip_low_rms < 0.42 * local_peak_rms
            and r > max(dip_low_rms * 1.85, 0.55 * local_peak_rms)
            and (i - cur_start) >= 4
        )

        if pitch_jump or rearticulated:
            raw_segments.append((cur_start, i - 1))
            cur_start = i
            cur_pitches = [m]
            local_peak_rms = r
            dip_low_rms = r
        else:
            cur_pitches.append(m)

    if cur_start is not None:
        raw_segments.append((cur_start, n - 1))

    notes: list[dict[str, Any]] = []
    for s_idx, e_idx in raw_segments:
        # Trim 1 edge frame on long notes to exclude pitch-glide transients
        trim = 1 if (e_idx - s_idx) >= 5 else 0
        core_pitches = midi_smooth[s_idx + trim : e_idx + 1 - trim]
        core_pitches = core_pitches[core_pitches > 0.0]
        if len(core_pitches) == 0:
            continue

        start_sec = max(0.0, float(times_sec[s_idx]) - 0.5 * hop_sec)
        end_sec = min(duration_sec, float(times_sec[e_idx]) + 0.5 * hop_sec)
        dur = end_sec - start_sec
        if dur < 0.045:
            continue

        median_midi = float(np.median(core_pitches))
        midi_int = int(np.clip(round(median_midi), 0, 127))
        cents = float((median_midi - midi_int) * 100.0)

        seg_rms = float(np.mean(rms[s_idx : e_idx + 1]))
        rel_amp = (seg_rms - min_rms) / max(peak_rms - min_rms, 1e-4)
        velocity = int(np.clip(round(48.0 + 70.0 * np.sqrt(np.clip(rel_amp, 0.0, 1.0))), 24, 124))
        seg_conf = float(np.mean(conf[s_idx : e_idx + 1]))

        notes.append(
            {
                "startSec": round(start_sec, 4),
                "endSec": round(max(start_sec + 0.02, end_sec), 4),
                "midi": midi_int,
                "velocity": velocity,
                "confidence": round(float(np.clip(seg_conf, 0.0, 1.0)), 4),
                "pitchBendCents": round(cents, 2),
            }
        )

    return notes


def estimate_key_and_mode(notes: list[dict[str, Any]]) -> tuple[int, bool]:
    """Estimate (key_tonic_pc, is_minor) via duration-weighted Krumhansl-Schmuckler correlation."""
    if not notes:
        return 0, False

    pc_hist = np.zeros(12, dtype=np.float64)
    for note in notes:
        dur = max(0.05, float(note["endSec"]) - float(note["startSec"]))
        pc = int(note["midi"]) % 12
        pc_hist[pc] += dur

    if np.sum(pc_hist) <= 0.0 or np.std(pc_hist) <= 1e-9:
        first_pc = int(notes[0]["midi"]) % 12
        return first_pc, False

    best_corr = -1e9
    best_tonic = 0
    best_minor = False
    hist_norm = pc_hist - np.mean(pc_hist)
    hist_std = float(np.linalg.norm(hist_norm))

    for tonic in range(12):
        for is_minor, prof in ((False, _MAJOR_PROFILE), (True, _MINOR_PROFILE)):
            rotated = np.roll(prof, tonic)
            prof_norm = rotated - np.mean(rotated)
            denom = hist_std * float(np.linalg.norm(prof_norm))
            corr = float(np.dot(hist_norm, prof_norm) / denom) if denom > 1e-12 else 0.0
            # Slight tie-breaker favoring tonic matching first/last note
            if int(notes[0]["midi"]) % 12 == tonic:
                corr += 0.02
            if int(notes[-1]["midi"]) % 12 == tonic:
                corr += 0.03
            if corr > best_corr:
                best_corr = corr
                best_tonic = tonic
                best_minor = is_minor

    return best_tonic, best_minor


def estimate_tempo_and_curve(
    notes: list[dict[str, Any]],
    default_bpm: float = 90.0,
) -> tuple[float, list[list[float]]]:
    """Estimate global BPM and elastic tempo curve from note inter-onset intervals."""
    if len(notes) < 2:
        t0 = float(notes[0]["startSec"]) if notes else 0.0
        return round(default_bpm, 2), [[round(t0, 3), round(default_bpm, 2)]]

    onsets = np.array([float(n["startSec"]) for n in notes], dtype=np.float64)
    iois = np.diff(onsets)
    valid_iois = iois[(iois >= 0.14) & (iois <= 2.4)]
    if len(valid_iois) == 0:
        return round(default_bpm, 2), [[round(float(onsets[0]), 3), round(default_bpm, 2)]]

    candidate_bpms = np.linspace(54.0, 172.0, 237)
    best_bpm = default_bpm
    best_score = -1e9
    # Simple rhythmic grid ratios (sixteenth, eighth, dotted eighth, quarter, dotted quarter, half)
    grid = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0], dtype=np.float64)

    for bpm in candidate_bpms:
        beat_sec = 60.0 / bpm
        beats = valid_iois / beat_sec
        dist = np.min(np.abs(beats[:, None] - grid[None, :]), axis=1)
        alignment = float(np.mean(np.exp(-((dist / 0.12) ** 2))))
        # Gentle prior centering human humming around ~96 BPM to avoid 2x/0.5x octave confusion
        prior = 0.08 * math.exp(-(((bpm - 96.0) / 42.0) ** 2))
        score = alignment + prior
        if score > best_score:
            best_score = score
            best_bpm = float(bpm)

    # Elastic local tempo curve computed over sliding 3-IOI windows snapped near best_bpm
    base_beat = 60.0 / best_bpm
    curve: list[list[float]] = []
    for idx in range(len(valid_iois)):
        lo = max(0, idx - 1)
        hi = min(len(valid_iois), idx + 2)
        local_iois = valid_iois[lo:hi]
        ratios = np.clip(np.round(local_iois / base_beat * 2.0) / 2.0, 0.5, 4.0)
        est_beats = local_iois / ratios
        local_bpm = float(np.clip(60.0 / np.median(est_beats), best_bpm * 0.72, best_bpm * 1.35))
        curve.append([round(float(onsets[idx]), 3), round(local_bpm, 2)])

    return round(best_bpm, 2), curve


def _transcribe_with_basic_pitch(samples: np.ndarray, sr: int, duration_sec: float) -> dict[str, Any]:
    from basic_pitch.inference import predict

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        Path(tmp.name).write_bytes(encode_wav_bytes(samples, sample_rate=sr))
        _, _, note_events = predict(tmp.name)

    notes: list[dict[str, Any]] = []
    for start_s, end_s, pitch_midi, amplitude, pitch_bends in note_events:
        bend_cents = 0.0
        if pitch_bends is not None and len(pitch_bends) > 0:
            bend_cents = float(np.median(pitch_bends)) * 33.33
        notes.append(
            {
                "startSec": round(max(0.0, float(start_s)), 4),
                "endSec": round(min(duration_sec, max(float(start_s) + 0.02, float(end_s))), 4),
                "midi": int(np.clip(round(pitch_midi), 0, 127)),
                "velocity": int(np.clip(round(40.0 + 80.0 * float(amplitude)), 24, 124)),
                "confidence": round(float(np.clip(amplitude, 0.0, 1.0)), 4),
                "pitchBendCents": round(bend_cents, 2),
            }
        )
    notes.sort(key=lambda n: (n["startSec"], n["midi"]))

    # Also compute lightweight YIN contour for visual display
    times_sec, f0_hz, _, _ = _yin_pitch_contour(samples, sr)
    contour = [
        [round(float(t), 4), round(float(f), 2)]
        for t, f in zip(times_sec[::2], f0_hz[::2], strict=False)
        if f > 0.0
    ]
    est_bpm, tempo_curve = estimate_tempo_and_curve(notes)
    tonic, is_minor = estimate_key_and_mode(notes)
    return {
        "ok": True,
        "backend": "basic_pitch",
        "durationSec": round(duration_sec, 4),
        "estimatedBpm": est_bpm,
        "keyTonicPc": tonic,
        "isMinor": is_minor,
        "notes": notes,
        "tempoCurve": tempo_curve,
        "pitchContour": contour,
    }


def _build_contour_response(
    backend: str,
    times_sec: np.ndarray,
    f0_hz: np.ndarray,
    conf: np.ndarray,
    rms: np.ndarray,
    duration_sec: float,
    contour_stride: int = 2,
) -> dict[str, Any]:
    """Segment notes/tempo/key from a frame-level F0 contour into HummingTranscription payload."""
    notes = _segment_notes_from_contour(times_sec, f0_hz, conf, rms, duration_sec)
    est_bpm, tempo_curve = estimate_tempo_and_curve(notes)
    tonic, is_minor = estimate_key_and_mode(notes)
    contour = [
        [round(float(t), 4), round(float(f), 2)]
        for t, f in zip(times_sec[::contour_stride], f0_hz[::contour_stride], strict=False)
        if f > 0.0
    ]
    return {
        "ok": True,
        "backend": backend,
        "durationSec": round(duration_sec, 4),
        "estimatedBpm": est_bpm,
        "keyTonicPc": tonic,
        "isMinor": is_minor,
        "notes": notes,
        "tempoCurve": tempo_curve,
        "pitchContour": contour,
    }


def transcribe_samples(
    samples: np.ndarray,
    sr: int,
    config: WorkerConfig | None = None,
) -> dict[str, Any]:
    """Transcribe mono float32 audio samples into pitch contour, notes, BPM, and key."""
    duration_sec = float(len(samples)) / float(max(1, sr))
    if len(samples) == 0:
        return {
            "ok": True,
            "backend": "dsp_yin",
            "durationSec": 0.0,
            "estimatedBpm": 90.0,
            "keyTonicPc": 0,
            "isMinor": False,
            "notes": [],
            "tempoCurve": [[0.0, 90.0]],
            "pitchContour": [],
        }

    # 1. Optional RMVPE neural F0 backend if explicitly installed & weights exist in cache
    if _has_module("rmvpe") and config is not None:
        try:
            import rmvpe  # type: ignore[import-not-found]

            ckpt = config.cache_path / "rmvpe.pt"
            if hasattr(rmvpe, "RMVPE") and ckpt.is_file():
                model = rmvpe.RMVPE(str(ckpt))
                f0 = np.asarray(model.infer_from_audio(samples, thred=0.03), dtype=np.float64)
                times = np.arange(len(f0), dtype=np.float64) * 0.01
                rms = np.interp(times, np.linspace(0.0, duration_sec, len(samples)), np.abs(samples))
                conf = np.where(f0 > 0.0, 0.92, 0.0)
                return _build_contour_response(
                    "rmvpe", times, f0, conf, rms, duration_sec, contour_stride=1
                )
        except Exception as exc:
            logger.warning("RMVPE humming backend failed; falling back to next backend: %s", exc)

    # 2. Neural CREPE pitch tracker via torchcrepe on resolved cuda/mps/cpu device
    if _has_module("torchcrepe") and _has_module("torch"):
        try:
            times_sec, f0_hz, conf, rms = _torchcrepe_pitch_contour(samples, sr=sr, config=config)
            return _build_contour_response("torchcrepe", times_sec, f0_hz, conf, rms, duration_sec)
        except Exception as exc:
            logger.warning("torchcrepe humming backend failed; falling back to next backend: %s", exc)

    # 3. Optional Basic Pitch fallback
    if _has_module("basic_pitch"):
        try:
            return _transcribe_with_basic_pitch(samples, sr, duration_sec)
        except Exception as exc:
            logger.warning("basic_pitch humming backend failed; falling back to dsp_yin: %s", exc)

    # 4. Built-in vectorized FFT YIN DSP
    times_sec, f0_hz, conf, rms = _yin_pitch_contour(samples, sr=sr)
    return _build_contour_response("dsp_yin", times_sec, f0_hz, conf, rms, duration_sec)


def transcribe_wav_bytes(
    audio_bytes: bytes,
    filename: str = "humming.wav",
    config: WorkerConfig | None = None,
) -> dict[str, Any]:
    """Decode uploaded audio bytes and run real pitch/note/key/tempo transcription."""
    samples, sr = decode_audio_bytes(audio_bytes, filename=filename, target_sr=TARGET_SR)
    return transcribe_samples(samples, sr, config=config)
