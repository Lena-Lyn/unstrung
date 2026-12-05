"""Layered zero-hardcode configuration and bearer auth for UNSTRUNG GPU worker."""

from __future__ import annotations

import os
import secrets
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response


@dataclass(slots=True)
class WorkerConfig:
    """Runtime configuration resolved from defaults -> worker.toml -> UNSTRUNG_WORKER_* env vars."""

    host: str = "127.0.0.1"
    port: int = 17891
    device: str = "auto"
    api_key: str = ""
    model_cache_dir: str = "./cache/models"
    profiles_dir: str = "./data/profiles"
    max_upload_mb: int = 128
    cors_origins: list[str] = field(default_factory=lambda: ["*"])

    separator_backend: str = "auto"
    separator_model: str = "htdemucs_6s"

    audio_gen_url: str = ""
    audio_gen_api_key: str = ""
    audio_gen_timeout_sec: float = 120.0

    svs_backend_url: str = ""
    svs_cli_cmd: str = ""

    svc_backend_url: str = ""
    svc_cli_cmd: str = ""

    config_path_loaded: str = ""

    @property
    def cache_path(self) -> Path:
        return Path(self.model_cache_dir)

    @property
    def profiles_path(self) -> Path:
        return Path(self.profiles_dir)


def _apply_toml(cfg: WorkerConfig, data: dict[str, Any]) -> None:
    server = data.get("server", {})
    if isinstance(server, dict):
        if "host" in server:
            cfg.host = str(server["host"])
        if "port" in server:
            cfg.port = int(server["port"])
        if "api_key" in server:
            cfg.api_key = str(server["api_key"])
        if "max_upload_mb" in server:
            cfg.max_upload_mb = max(1, int(server["max_upload_mb"]))
        if "cors_origins" in server and isinstance(server["cors_origins"], list):
            cfg.cors_origins = [str(item) for item in server["cors_origins"]]

    compute = data.get("compute", {})
    if isinstance(compute, dict):
        if "device" in compute:
            cfg.device = str(compute["device"]).lower()
        if "model_cache_dir" in compute:
            cfg.model_cache_dir = str(compute["model_cache_dir"])
        if "profiles_dir" in compute:
            cfg.profiles_dir = str(compute["profiles_dir"])

    separation = data.get("separation", {})
    if isinstance(separation, dict):
        if "backend" in separation:
            cfg.separator_backend = str(separation["backend"]).lower()
        if "model_name" in separation:
            cfg.separator_model = str(separation["model_name"])

    vocal = data.get("vocal", {})
    if isinstance(vocal, dict):
        if "audio_gen_url" in vocal:
            cfg.audio_gen_url = str(vocal["audio_gen_url"]).strip()
        if "audio_gen_api_key" in vocal:
            cfg.audio_gen_api_key = str(vocal["audio_gen_api_key"]).strip()
        if "audio_gen_timeout_sec" in vocal:
            cfg.audio_gen_timeout_sec = max(1.0, float(vocal["audio_gen_timeout_sec"]))
        if "svs_backend_url" in vocal:
            cfg.svs_backend_url = str(vocal["svs_backend_url"]).strip()
        if "svs_cli_cmd" in vocal:
            cfg.svs_cli_cmd = str(vocal["svs_cli_cmd"]).strip()
        if "svc_backend_url" in vocal:
            cfg.svc_backend_url = str(vocal["svc_backend_url"]).strip()
        if "svc_cli_cmd" in vocal:
            cfg.svc_cli_cmd = str(vocal["svc_cli_cmd"]).strip()


def load_config(config_path: str | Path | None = None) -> WorkerConfig:
    """Load layered worker configuration without hardcoded paths or model names."""
    cfg = WorkerConfig()

    candidate_paths: list[Path] = []
    if config_path is not None:
        candidate_paths.append(Path(config_path))
    env_cfg = os.environ.get("UNSTRUNG_WORKER_CONFIG", "").strip()
    if env_cfg:
        candidate_paths.append(Path(env_cfg))
    else:
        candidate_paths.append(Path.cwd() / "worker.toml")
        candidate_paths.append(Path.cwd() / "worker.local.toml")

    loaded_files: list[str] = []
    for path in candidate_paths:
        if path.is_file():
            with path.open("rb") as fh:
                parsed = tomllib.load(fh)
            _apply_toml(cfg, parsed)
            loaded_files.append(str(path))

    cfg.config_path_loaded = ", ".join(loaded_files)

    # Environment overrides (highest precedence)
    if host := os.environ.get("UNSTRUNG_WORKER_HOST", "").strip():
        cfg.host = host
    if port_raw := os.environ.get("UNSTRUNG_WORKER_PORT", "").strip():
        cfg.port = int(port_raw)
    if device := os.environ.get("UNSTRUNG_WORKER_DEVICE", "").strip().lower():
        cfg.device = device
    if "UNSTRUNG_WORKER_API_KEY" in os.environ:
        cfg.api_key = os.environ["UNSTRUNG_WORKER_API_KEY"].strip()
    if cache_dir := os.environ.get("UNSTRUNG_MODEL_CACHE_DIR", "").strip():
        cfg.model_cache_dir = cache_dir
    if profiles_dir := os.environ.get("UNSTRUNG_PROFILE_DIR", "").strip():
        cfg.profiles_dir = profiles_dir
    if audio_gen_url := os.environ.get("UNSTRUNG_AUDIO_GEN_URL", "").strip():
        cfg.audio_gen_url = audio_gen_url
    if audio_gen_key := os.environ.get("UNSTRUNG_AUDIO_GEN_API_KEY", "").strip():
        cfg.audio_gen_api_key = audio_gen_key
    if svs_url := os.environ.get("UNSTRUNG_SVS_URL", "").strip():
        cfg.svs_backend_url = svs_url
    if svs_cmd := os.environ.get("UNSTRUNG_SVS_CMD", "").strip():
        cfg.svs_cli_cmd = svs_cmd
    if svc_url := os.environ.get("UNSTRUNG_SVC_URL", "").strip():
        cfg.svc_backend_url = svc_url
    if svc_cmd := os.environ.get("UNSTRUNG_SVC_CMD", "").strip():
        cfg.svc_cli_cmd = svc_cmd
    if sep_model := os.environ.get("UNSTRUNG_SEPARATOR_MODEL", "").strip():
        cfg.separator_model = sep_model
    if sep_backend := os.environ.get("UNSTRUNG_SEPARATOR_BACKEND", "").strip().lower():
        cfg.separator_backend = sep_backend

    if cfg.device not in {"auto", "cuda", "mps", "mlx", "cpu"}:
        raise ValueError(
            f"Unsupported UNSTRUNG_WORKER_DEVICE '{cfg.device}'. Expected auto|cuda|mps|mlx|cpu."
        )

    return cfg


class BearerAuthMiddleware(BaseHTTPMiddleware):
    """Optional bearer token middleware protecting /v1/* endpoints except /v1/health."""

    def __init__(self, app: Any, api_key: str) -> None:
        super().__init__(app)
        self._api_key = api_key

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if not self._api_key or request.method == "OPTIONS":
            return await call_next(request)
        path = request.url.path.rstrip("/")
        if path in {"/v1/health", "/health", ""}:
            return await call_next(request)

        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return JSONResponse(
                status_code=401,
                content={
                    "ok": False,
                    "code": "UNAUTHORIZED",
                    "message": "Missing bearer token in Authorization header.",
                },
            )
        token = auth[len("Bearer ") :].strip()
        if not secrets.compare_digest(token, self._api_key):
            return JSONResponse(
                status_code=401,
                content={
                    "ok": False,
                    "code": "UNAUTHORIZED",
                    "message": "Invalid worker API key.",
                },
            )
        return await call_next(request)
