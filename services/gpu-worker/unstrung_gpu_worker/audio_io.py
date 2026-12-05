"""Audio decoding, resampling, and WAV encoding utilities."""

from __future__ import annotations

import io
import logging
import math
import shutil
import struct
import subprocess
import wave
from collections.abc import Iterable

import numpy as np

from .errors import WorkerError

logger = logging.getLogger(__name__)


def _parse_wav_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    """Decode PCM (8/16/24/32-bit) and IEEE float (32/64-bit) RIFF WAV bytes to mono float32."""
    if len(raw) < 44 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("Not a valid RIFF/WAVE buffer")

    offset = 12
    fmt_code: int | None = None
    channels: int = 1
    sample_rate: int = 16000
    bits_per_sample: int = 16
    pcm_bytes: bytes | None = None

    while offset + 8 <= len(raw):
        chunk_id = raw[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", raw, offset + 4)[0]
        data_start = offset + 8
        data_end = min(len(raw), data_start + chunk_size)

        if chunk_id == b"fmt " and chunk_size >= 16:
            fmt_code, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from(
                "<HHIIHH", raw, data_start
            )
            if fmt_code == 0xFFFE and chunk_size >= 40:
                sub_fmt = struct.unpack_from("<H", raw, data_start + 24)[0]
                fmt_code = sub_fmt
        elif chunk_id == b"data":
            pcm_bytes = raw[data_start:data_end]

        # RIFF chunks are word-aligned (padded to even byte boundary)
        offset = data_start + chunk_size + (chunk_size & 1)

    if fmt_code is None or pcm_bytes is None:
        raise ValueError("WAV missing fmt or data chunk")
    if channels <= 0 or sample_rate <= 0:
        raise ValueError("Invalid WAV channel count or sample rate")

    if fmt_code == 1:  # PCM integer
        if bits_per_sample == 8:
            arr = (np.frombuffer(pcm_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif bits_per_sample == 16:
            usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
            arr = np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
        elif bits_per_sample == 24:
            usable = len(pcm_bytes) - (len(pcm_bytes) % 3)
            b = np.frombuffer(pcm_bytes[:usable], dtype=np.uint8).reshape(-1, 3)
            vals = (
                b[:, 0].astype(np.int32)
                | (b[:, 1].astype(np.int32) << 8)
                | (b[:, 2].astype(np.int32) << 16)
            )
            vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
            arr = vals.astype(np.float32) / 8388608.0
        elif bits_per_sample == 32:
            usable = len(pcm_bytes) - (len(pcm_bytes) % 4)
            arr = np.frombuffer(pcm_bytes[:usable], dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported PCM bit depth: {bits_per_sample}")
    elif fmt_code == 3:  # IEEE float
        if bits_per_sample == 32:
            usable = len(pcm_bytes) - (len(pcm_bytes) % 4)
            arr = np.frombuffer(pcm_bytes[:usable], dtype="<f4").astype(np.float32)
        elif bits_per_sample == 64:
            usable = len(pcm_bytes) - (len(pcm_bytes) % 8)
            arr = np.frombuffer(pcm_bytes[:usable], dtype="<f8").astype(np.float32)
        else:
            raise ValueError(f"Unsupported IEEE float bit depth: {bits_per_sample}")
    else:
        raise ValueError(f"Unsupported WAV format code: {fmt_code}")

    if channels > 1:
        frames = len(arr) // channels
        arr = arr[: frames * channels].reshape(frames, channels).mean(axis=1)

    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(arr, -1.0, 1.0).astype(np.float32), int(sample_rate)


def resample_mono(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample mono float32 waveform cleanly using scipy when present or FFT/linear fallback."""
    if src_sr == dst_sr or len(samples) == 0:
        return samples.astype(np.float32, copy=False)

    try:
        from scipy.signal import resample_poly

        gcd = math.gcd(src_sr, dst_sr)
        up = dst_sr // gcd
        down = src_sr // gcd
        out = resample_poly(samples, up, down)
        return np.clip(out, -1.0, 1.0).astype(np.float32)
    except ImportError:
        pass

    target_len = max(1, round(len(samples) * (dst_sr / float(src_sr))))
    # Anti-aliased Fourier resampling when downsampling or upsampling
    if len(samples) >= 32:
        spec = np.fft.rfft(samples.astype(np.float64))
        new_spec = np.zeros((target_len // 2) + 1, dtype=np.complex128)
        copy_bins = min(len(spec), len(new_spec))
        new_spec[:copy_bins] = spec[:copy_bins]
        out = np.fft.irfft(new_spec, n=target_len) * (target_len / float(len(samples)))
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    src_x = np.linspace(0.0, 1.0, len(samples), endpoint=False)
    dst_x = np.linspace(0.0, 1.0, target_len, endpoint=False)
    return np.interp(dst_x, src_x, samples).astype(np.float32)


def decode_audio_bytes(
    data: bytes,
    filename: str = "",
    target_sr: int | None = None,
) -> tuple[np.ndarray, int]:
    """Decode WAV (built-in) or MP3/FLAC/OGG (via soundfile or ffmpeg) to mono float32."""
    if not data:
        raise WorkerError(400, "EMPTY_AUDIO", "Uploaded audio payload is empty.")

    # 1. Native RIFF/WAV parser (zero external dependency)
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        try:
            samples, sr = _parse_wav_bytes(data)
            if target_sr is not None and sr != target_sr:
                samples = resample_mono(samples, sr, target_sr)
                sr = target_sr
            return samples, sr
        except ValueError as exc:
            raise WorkerError(400, "INVALID_WAV", f"Malformed WAV audio: {exc}") from exc

    # 2. soundfile (libsndfile handles FLAC/OGG/WAV/AIFF)
    try:
        import soundfile as sf

        arr, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        mono = arr.mean(axis=1).astype(np.float32)
        if target_sr is not None and int(sr) != target_sr:
            mono = resample_mono(mono, int(sr), target_sr)
            sr = target_sr
        return mono, int(sr)
    except ImportError:
        pass
    except Exception as exc:
        logger.debug("soundfile decode failed for '%s': %s", filename, exc)

    # 3. ffmpeg subprocess fallback (handles MP3/M4A/AAC/FLAC if installed on host)
    if shutil.which("ffmpeg"):
        sr_arg = str(target_sr) if target_sr is not None else "16000"
        proc = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-ac",
                "1",
                "-ar",
                sr_arg,
                "-f",
                "wav",
                "pipe:1",
            ],
            input=data,
            capture_output=True,
            timeout=30,
            check=False,
        )
        if proc.returncode == 0 and len(proc.stdout) >= 44:
            samples, sr = _parse_wav_bytes(proc.stdout)
            return samples, sr

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "unknown"
    raise WorkerError(
        400,
        "UNSUPPORTED_AUDIO_FORMAT",
        f"Cannot decode audio format '{ext}': send PCM/Float WAV or install soundfile/ffmpeg.",
        install_hint="uv pip install soundfile",
    )


def encode_wav_bytes(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode mono float32 samples in [-1, 1] into valid 16-bit PCM WAV bytes."""
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def synthesize_sine_sequence_wav(
    notes: Iterable[tuple[int, float, float]],
    sample_rate: int = 16000,
) -> bytes:
    """Helper used only by tests or explicit callers: render (midi, start_sec, dur_sec) tones."""
    notes_list = list(notes)
    total_sec = max((s + d for _, s, d in notes_list), default=0.5) + 0.05
    n_samples = math.ceil(total_sec * sample_rate)
    buf = np.zeros(n_samples, dtype=np.float32)
    for midi, start_sec, dur_sec in notes_list:
        i0 = max(0, round(start_sec * sample_rate))
        i1 = min(n_samples, round((start_sec + dur_sec) * sample_rate))
        if i1 <= i0:
            continue
        t = np.arange(i1 - i0, dtype=np.float32) / float(sample_rate)
        freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        env = np.ones_like(t)
        fade = min(len(t) // 4, int(0.015 * sample_rate))
        if fade > 1:
            env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        tone = 0.45 * np.sin(2.0 * np.pi * freq * t) + 0.12 * np.sin(4.0 * np.pi * freq * t)
        buf[i0:i1] += tone * env
    return encode_wav_bytes(buf, sample_rate=sample_rate)
