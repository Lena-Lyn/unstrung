"""FastAPI application and CLI entrypoint for UNSTRUNG v4 GPU/CPU Compute Worker."""

from __future__ import annotations

import argparse
import os
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from starlette.datastructures import UploadFile

from . import __version__
from .capabilities import detect_marw_backend_name, probe_capabilities, resolve_device
from .config import BearerAuthMiddleware, WorkerConfig, load_config
from .errors import WorkerError, worker_error_handler
from .humming import transcribe_wav_bytes
from .marw_trainer import MarwTrainer
from .separation import separate_and_transcribe_bytes
from .vocal import synthesize_vocal


async def _extract_uploaded_audio(request: Request, max_mb: int) -> tuple[bytes, str]:
    """Extract uploaded audio bytes from multipart form field 'file' (or fallback 'audio')."""
    try:
        form = await request.form()
    except Exception as exc:
        raise WorkerError(400, "INVALID_MULTIPART", f"Failed to parse multipart form: {exc}") from exc

    upload = form.get("file") or form.get("audio")
    if not isinstance(upload, UploadFile):
        raise WorkerError(
            400,
            "MISSING_AUDIO_FILE",
            "Expected multipart upload field 'file' (or 'audio').",
        )

    data = await upload.read()
    max_bytes = max_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise WorkerError(
            413,
            "PAYLOAD_TOO_LARGE",
            f"Audio upload exceeds maximum allowed {max_mb} MB.",
        )
    if not data:
        raise WorkerError(400, "EMPTY_AUDIO", "Uploaded audio file is empty.")
    return data, upload.filename or "audio.wav"


def create_app(config: WorkerConfig | None = None) -> FastAPI:
    """Create configured UNSTRUNG v4 GPU Worker FastAPI app."""
    cfg = config or load_config()
    trainer = MarwTrainer(cfg)

    application = FastAPI(
        title="UNSTRUNG v4 GPU Worker",
        version=__version__,
        description="Portable compute worker for humming transcription, stem separation, vocal adapters, and MARW v1 training.",
    )
    application.state.config = cfg
    application.state.trainer = trainer

    application.add_exception_handler(WorkerError, worker_error_handler)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    if cfg.api_key:
        application.add_middleware(BearerAuthMiddleware, api_key=cfg.api_key)

    @application.get("/")
    async def root() -> dict[str, Any]:
        dev, dev_name = resolve_device(cfg.device)
        return {
            "ok": True,
            "service": "unstrung-gpu-worker",
            "version": __version__,
            "device": dev,
            "deviceName": dev_name,
            "routes": [
                "/v1/health",
                "/v1/capabilities",
                "/v1/humming/transcribe",
                "/v1/audio/separate-and-transcribe",
                "/v1/vocal/synthesize",
                "/v1/personal/calibrate",
                "/v1/personal/dpo",
                "/docs",
            ],
            "note": "Compute worker API. Start unstrung-engine (default http://127.0.0.1:17888) or Tauri desktop app for the UNSTRUNG stage UI.",
        }

    @application.get("/v1/health")
    async def health() -> dict[str, Any]:
        dev, dev_name = resolve_device(cfg.device)
        return {
            "ok": True,
            "service": "unstrung-gpu-worker",
            "version": __version__,
            "device": dev,
            "deviceName": dev_name,
            "marwBackend": detect_marw_backend_name(cfg.device),
        }

    @application.get("/v1/capabilities")
    async def capabilities(request: Request) -> dict[str, Any]:
        endpoint = str(request.base_url).rstrip("/")
        return probe_capabilities(cfg, endpoint=endpoint)

    @application.post("/v1/humming/transcribe")
    async def humming_transcribe(request: Request) -> dict[str, Any]:
        audio_bytes, filename = await _extract_uploaded_audio(request, cfg.max_upload_mb)
        return await run_in_threadpool(transcribe_wav_bytes, audio_bytes, filename, cfg)

    @application.post("/v1/audio/separate-and-transcribe")
    async def separate_and_transcribe(request: Request) -> dict[str, Any]:
        audio_bytes, filename = await _extract_uploaded_audio(request, cfg.max_upload_mb)
        return await run_in_threadpool(
            separate_and_transcribe_bytes, audio_bytes, filename, cfg
        )

    @application.post("/v1/vocal/synthesize")
    async def vocal_synthesize(request: Request) -> dict[str, Any]:
        ctype = request.headers.get("content-type", "").lower()
        if "multipart/form-data" in ctype:
            form = await request.form()
            payload = {k: v for k, v in form.items() if not isinstance(v, UploadFile)}
        else:
            try:
                payload = await request.json()
            except Exception as exc:
                raise WorkerError(400, "INVALID_JSON", f"Invalid JSON body: {exc}") from exc
        if not isinstance(payload, dict):
            raise WorkerError(400, "INVALID_JSON", "Request body must be a JSON object.")
        return await synthesize_vocal(payload, cfg)

    @application.post("/v1/personal/calibrate")
    async def personal_calibrate(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception as exc:
            raise WorkerError(400, "INVALID_JSON", f"Invalid JSON body: {exc}") from exc
        if not isinstance(body, dict):
            raise WorkerError(400, "INVALID_JSON", "Request body must be a JSON object.")

        profile_id = str(body.get("profileId") or body.get("profile_id") or "default")
        frames = body.get("frames")
        ref_residual = body.get("refResidual") if "refResidual" in body else body.get("ref_residual")
        song_states = body.get("songStates") if "songStates" in body else body.get("song_states")
        if frames is None or ref_residual is None:
            raise WorkerError(
                400,
                "MISSING_CALIBRATION_DATA",
                "Required fields: frames and refResidual.",
            )
        steps = int(body.get("steps", 150))
        base_marw = body.get("baseMarwBase64") or body.get("base_marw_base64")

        return await run_in_threadpool(
            trainer.calibrate,
            profile_id=profile_id,
            frames=frames,
            ref_residual=ref_residual,
            song_states=song_states,
            steps=steps,
            base_marw_base64=base_marw,
        )

    @application.post("/v1/personal/dpo")
    async def personal_dpo(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception as exc:
            raise WorkerError(400, "INVALID_JSON", f"Invalid JSON body: {exc}") from exc
        if not isinstance(body, dict):
            raise WorkerError(400, "INVALID_JSON", "Request body must be a JSON object.")

        profile_id = str(body.get("profileId") or body.get("profile_id") or "default")
        preferred = body.get("preferred") or body.get("preferredTrajectory")
        rejected = body.get("rejected") or body.get("rejectedTrajectory")
        if not isinstance(preferred, dict) or not isinstance(rejected, dict):
            raise WorkerError(
                400,
                "MISSING_DPO_TRAJECTORIES",
                "Required object fields: preferred and rejected ({frames, output}).",
            )
        steps = int(body.get("steps", 25))
        base_marw = body.get("baseMarwBase64") or body.get("base_marw_base64")

        return await run_in_threadpool(
            trainer.dpo_update,
            profile_id=profile_id,
            preferred=preferred,
            rejected=rejected,
            base_marw_base64=base_marw,
            steps=steps,
        )

    return application


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="UNSTRUNG v4 GPU/CPU Compute Worker")
    parser.add_argument("--config", default=None, help="Path to worker.toml")
    parser.add_argument("--host", default=None, help="Bind host override")
    parser.add_argument("--port", type=int, default=None, help="Bind port override")
    parser.add_argument("--device", default=None, help="Device override (auto|cuda|mps|mlx|cpu)")
    args = parser.parse_args()

    if args.config:
        os.environ["UNSTRUNG_WORKER_CONFIG"] = args.config
    if args.host:
        os.environ["UNSTRUNG_WORKER_HOST"] = args.host
    if args.port is not None:
        os.environ["UNSTRUNG_WORKER_PORT"] = str(args.port)
    if args.device:
        os.environ["UNSTRUNG_WORKER_DEVICE"] = args.device

    cfg = load_config(args.config)
    application = create_app(cfg)
    uvicorn.run(application, host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
