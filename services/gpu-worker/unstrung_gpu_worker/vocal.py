"""Strictly mode-separated vocal synthesis & conversion adapters (SVS / SVC / Audio Reference)."""

from __future__ import annotations

import asyncio
import base64
import json
import shlex
import shutil
import tempfile
from pathlib import Path
from typing import Any

import httpx

from .audio_io import decode_audio_bytes
from .capabilities import _has_module
from .config import WorkerConfig
from .errors import CapabilityNotInstalledError, WorkerError


async def _run_async_cli(cmd: list[str], timeout_sec: float = 180.0) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
    except TimeoutError as exc:
        proc.kill()
        await proc.wait()
        raise WorkerError(504, "VOCAL_CLI_TIMEOUT", "Vocal CLI subprocess timed out.") from exc
    return int(proc.returncode or 0), stderr_bytes.decode("utf-8", errors="replace")


async def _proxy_audio_reference(
    payload: dict[str, Any],
    config: WorkerConfig,
) -> dict[str, Any]:
    """Forward non-symbolic reference audio generation to configured UNSTRUNG_AUDIO_GEN_URL."""
    if not config.audio_gen_url:
        raise CapabilityNotInstalledError(
            capability="audio_reference",
            message="Audio reference generator URL (UNSTRUNG_AUDIO_GEN_URL) is not configured.",
            install_hint="Set UNSTRUNG_AUDIO_GEN_URL or [vocal].audio_gen_url in worker.toml",
        )

    headers = {"Accept": "application/json, audio/wav"}
    if config.audio_gen_api_key:
        headers["Authorization"] = f"Bearer {config.audio_gen_api_key}"

    request_body = {
        "prompt": str(payload.get("prompt") or ""),
        "lyrics": str(payload.get("lyrics") or ""),
        "bpm": float(payload.get("bpm") or 90.0),
    }

    try:
        async with httpx.AsyncClient(timeout=config.audio_gen_timeout_sec) as client:
            resp = await client.post(config.audio_gen_url, json=request_body, headers=headers)
    except httpx.HTTPError as exc:
        raise WorkerError(
            502,
            "AUDIO_REFERENCE_UNREACHABLE",
            f"Failed to contact configured audio reference service: {exc}",
        ) from exc

    if resp.status_code >= 400:
        raise WorkerError(
            502,
            "AUDIO_REFERENCE_ERROR",
            f"Configured audio reference service returned HTTP {resp.status_code}",
            detail=resp.text[:400],
        )

    ctype = resp.headers.get("content-type", "").lower()
    if "audio/" in ctype or resp.content[:4] == b"RIFF":
        _, sr = decode_audio_bytes(resp.content, filename="ref.wav")
        audio_b64 = base64.b64encode(resp.content).decode("ascii")
        fmt = "wav"
    else:
        data = resp.json()
        audio_b64 = str(
            data.get("audioBase64") or data.get("audio_base64") or data.get("audio") or ""
        )
        if not audio_b64:
            raise WorkerError(
                502,
                "AUDIO_REFERENCE_INVALID_RESPONSE",
                "Audio reference endpoint did not return audioBase64 or WAV bytes.",
            )
        sr = int(data.get("sampleRate") or data.get("sample_rate") or 44100)
        fmt = str(data.get("format") or "wav")

    return {
        "ok": True,
        "mode": "audio_reference",
        "backend": "http_proxy",
        "sampleRate": sr,
        "audioBase64": audio_b64,
        "format": fmt,
        "isSymbolicAligned": False,
    }


async def _run_svs(payload: dict[str, Any], config: WorkerConfig) -> dict[str, Any]:
    """Run MIDI+lyrics aligned Singing Voice Synthesis via configured SVS adapter or DiffSinger."""
    if config.svs_backend_url:
        try:
            async with httpx.AsyncClient(timeout=config.audio_gen_timeout_sec) as client:
                resp = await client.post(config.svs_backend_url, json=payload)
        except httpx.HTTPError as exc:
            raise WorkerError(502, "SVS_UNREACHABLE", f"SVS adapter error: {exc}") from exc
        if resp.status_code >= 400:
            raise WorkerError(502, "SVS_ERROR", f"SVS adapter HTTP {resp.status_code}", detail=resp.text[:300])
        data = resp.json()
        return {
            "ok": True,
            "mode": "svs",
            "backend": str(data.get("backend") or "svs_http_adapter"),
            "sampleRate": int(data.get("sampleRate") or data.get("sample_rate") or 44100),
            "audioBase64": str(data.get("audioBase64") or data.get("audio_base64") or ""),
            "format": str(data.get("format") or "wav"),
            "isSymbolicAligned": True,
        }

    if config.svs_cli_cmd:
        tokens = shlex.split(config.svs_cli_cmd)
        if tokens and shutil.which(tokens[0]):
            with tempfile.TemporaryDirectory(prefix="unstrung_svs_") as tmp_dir_str:
                tmp_dir = Path(tmp_dir_str)
                in_json = tmp_dir / "score.json"
                out_wav = tmp_dir / "vocal.wav"
                in_json.write_text(json.dumps(payload), encoding="utf-8")
                cmd = [
                    arg.replace("{input}", str(in_json)).replace("{output}", str(out_wav))
                    for arg in tokens
                ]
                rc, stderr_text = await _run_async_cli(cmd, timeout_sec=180.0)
                if rc != 0 or not out_wav.is_file():
                    raise WorkerError(
                        500,
                        "SVS_CLI_FAILED",
                        f"SVS CLI failed with exit code {rc}",
                        detail=stderr_text[-400:],
                    )
                wav_bytes = out_wav.read_bytes()
                _, sr = decode_audio_bytes(wav_bytes, filename="vocal.wav")
                return {
                    "ok": True,
                    "mode": "svs",
                    "backend": "svs_cli_adapter",
                    "sampleRate": sr,
                    "audioBase64": base64.b64encode(wav_bytes).decode("ascii"),
                    "format": "wav",
                    "isSymbolicAligned": True,
                }

    if _has_module("diffsinger"):
        import diffsinger  # type: ignore[import-not-found]

        if callable(getattr(diffsinger, "synthesize", None)):
            wav_bytes, sr = diffsinger.synthesize(
                lyrics=str(payload.get("lyrics") or ""),
                notes=payload.get("notes") or [],
                bpm=float(payload.get("bpm") or 90.0),
                voice_bank=str(payload.get("voiceBank") or ""),
            )
            return {
                "ok": True,
                "mode": "svs",
                "backend": "diffsinger",
                "sampleRate": int(sr),
                "audioBase64": base64.b64encode(wav_bytes).decode("ascii"),
                "format": "wav",
                "isSymbolicAligned": True,
            }

    raise CapabilityNotInstalledError(
        capability="vocal_svs",
        message="Symbolic Singing Voice Synthesis (DiffSinger / OpenUtau) is not installed or configured.",
        install_hint="Configure [vocal].svs_backend_url / svs_cli_cmd in worker.toml or install DiffSinger",
    )


async def _run_svc(payload: dict[str, Any], config: WorkerConfig) -> dict[str, Any]:
    """Run zero-shot Singing Voice Conversion preserving source timing & vibrato."""
    source_b64 = payload.get("sourceAudioBase64") or payload.get("source_audio_base64")
    if not source_b64:
        raise WorkerError(
            400,
            "MISSING_SOURCE_AUDIO",
            "SVC mode requires sourceAudioBase64 preserving vocal timing and vibrato.",
        )

    if config.svc_backend_url:
        try:
            async with httpx.AsyncClient(timeout=config.audio_gen_timeout_sec) as client:
                resp = await client.post(config.svc_backend_url, json=payload)
        except httpx.HTTPError as exc:
            raise WorkerError(502, "SVC_UNREACHABLE", f"SVC adapter error: {exc}") from exc
        if resp.status_code >= 400:
            raise WorkerError(502, "SVC_ERROR", f"SVC adapter HTTP {resp.status_code}", detail=resp.text[:300])
        data = resp.json()
        return {
            "ok": True,
            "mode": "svc",
            "backend": str(data.get("backend") or "svc_http_adapter"),
            "sampleRate": int(data.get("sampleRate") or data.get("sample_rate") or 44100),
            "audioBase64": str(data.get("audioBase64") or data.get("audio_base64") or ""),
            "format": str(data.get("format") or "wav"),
            "isSymbolicAligned": True,
        }

    if config.svc_cli_cmd:
        tokens = shlex.split(config.svc_cli_cmd)
        if tokens and shutil.which(tokens[0]):
            with tempfile.TemporaryDirectory(prefix="unstrung_svc_") as tmp_dir_str:
                tmp_dir = Path(tmp_dir_str)
                src_wav = tmp_dir / "source.wav"
                ref_wav = tmp_dir / "reference.wav"
                out_wav = tmp_dir / "converted.wav"
                src_wav.write_bytes(base64.b64decode(source_b64))
                ref_b64 = payload.get("referenceVoiceBase64") or payload.get("reference_voice_base64")
                if ref_b64:
                    ref_wav.write_bytes(base64.b64decode(ref_b64))
                cmd = [
                    arg.replace("{source}", str(src_wav))
                    .replace("{reference}", str(ref_wav))
                    .replace("{output}", str(out_wav))
                    for arg in tokens
                ]
                rc, stderr_text = await _run_async_cli(cmd, timeout_sec=180.0)
                if rc != 0 or not out_wav.is_file():
                    raise WorkerError(
                        500,
                        "SVC_CLI_FAILED",
                        f"SVC CLI failed with exit code {rc}",
                        detail=stderr_text[-400:],
                    )
                wav_bytes = out_wav.read_bytes()
                _, sr = decode_audio_bytes(wav_bytes, filename="converted.wav")
                return {
                    "ok": True,
                    "mode": "svc",
                    "backend": "svc_cli_adapter",
                    "sampleRate": sr,
                    "audioBase64": base64.b64encode(wav_bytes).decode("ascii"),
                    "format": "wav",
                    "isSymbolicAligned": True,
                }

    if _has_module("seed_vc"):
        import seed_vc  # type: ignore[import-not-found]

        if callable(getattr(seed_vc, "convert", None)):
            ref_b64 = payload.get("referenceVoiceBase64") or payload.get("reference_voice_base64")
            wav_bytes, sr = seed_vc.convert(
                source_wav_bytes=base64.b64decode(source_b64),
                reference_wav_bytes=base64.b64decode(ref_b64) if ref_b64 else None,
            )
            return {
                "ok": True,
                "mode": "svc",
                "backend": "seed_vc",
                "sampleRate": int(sr),
                "audioBase64": base64.b64encode(wav_bytes).decode("ascii"),
                "format": "wav",
                "isSymbolicAligned": True,
            }

    raise CapabilityNotInstalledError(
        capability="vocal_svc",
        message="Zero-shot Singing Voice Conversion (Seed-VC) is not installed or configured.",
        install_hint="Configure [vocal].svc_backend_url / svc_cli_cmd in worker.toml or install Seed-VC adapter",
    )


async def synthesize_vocal(payload: dict[str, Any], config: WorkerConfig) -> dict[str, Any]:
    """Dispatch vocal synthesis strictly by explicit mode (svs | svc | audio_reference)."""
    mode = str(payload.get("mode") or "").strip().lower()
    if mode == "svs":
        return await _run_svs(payload, config)
    if mode == "svc":
        return await _run_svc(payload, config)
    if mode == "audio_reference":
        return await _proxy_audio_reference(payload, config)
    raise WorkerError(
        400,
        "INVALID_VOCAL_MODE",
        f"Unsupported vocal synthesis mode '{mode}'. Expected 'svs', 'svc', or 'audio_reference'.",
    )
