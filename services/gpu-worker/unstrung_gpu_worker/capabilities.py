"""Dynamic hardware device and optional ML backend capability probing."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import platform
import shlex
import shutil
import subprocess
import sys
from typing import Any

from .config import WorkerConfig

logger = logging.getLogger(__name__)


def _has_module(module_name: str) -> bool:
    """Safely check if a Python module can be imported without importing heavy weights."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def _probe_cpu_name() -> str:
    if sys.platform == "darwin" and platform.machine() == "arm64":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
            ).strip()
            if out:
                return out
        except Exception as exc:
            logger.debug("sysctl cpu brand probe failed: %s", exc)
    proc = platform.processor().strip()
    if proc:
        return proc
    return platform.machine() or "CPU"


def resolve_device(requested: str = "auto") -> tuple[str, str]:
    """
    Probe real compute hardware without any hardcoded machine names.
    Returns (device_tag, human_readable_device_name) where device_tag in {cuda, mps, mlx, cpu}.
    """
    req = (requested or "auto").strip().lower()

    if req == "cpu":
        return "cpu", _probe_cpu_name()

    if req in {"auto", "cuda"} and _has_module("torch"):
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda", str(torch.cuda.get_device_name(0))
        except Exception as exc:
            logger.debug("CUDA device probe failed: %s", exc)
        if req == "cuda":
            return "cpu", f"{_probe_cpu_name()} (cuda unavailable)"

    if req in {"auto", "mlx"} and sys.platform == "darwin" and platform.machine() == "arm64":
        if _has_module("mlx.core"):
            try:
                import mlx.core as mx

                metal_ok = True
                if hasattr(mx, "metal") and hasattr(mx.metal, "is_available"):
                    metal_ok = bool(mx.metal.is_available())
                if metal_ok:
                    return "mlx", f"{_probe_cpu_name()} (MLX Metal)"
            except Exception as exc:
                logger.debug("MLX Metal probe failed: %s", exc)
        if req == "mlx":
            return "cpu", f"{_probe_cpu_name()} (mlx unavailable)"

    if req in {"auto", "mps"} and _has_module("torch"):
        try:
            import torch

            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps", f"{_probe_cpu_name()} (PyTorch MPS)"
        except Exception as exc:
            logger.debug("PyTorch MPS probe failed: %s", exc)
        if req == "mps":
            return "cpu", f"{_probe_cpu_name()} (mps unavailable)"

    return "cpu", _probe_cpu_name()


def _has_cli_executable(cmd: str) -> bool:
    tokens = shlex.split(cmd) if cmd.strip() else []
    if not tokens:
        return False
    return bool(shutil.which(tokens[0]))


def _has_callable_attr(module_name: str, attr_name: str) -> bool:
    if not _has_module(module_name):
        return False
    try:
        mod = importlib.import_module(module_name)
        return callable(getattr(mod, attr_name, None))
    except Exception:
        return False


def _detect_humming_backend(config: WorkerConfig) -> dict[str, Any]:
    if _has_module("rmvpe") and (config.cache_path / "rmvpe.pt").is_file():
        return {"available": True, "backendName": "rmvpe"}
    if _has_module("torchcrepe") and _has_module("torch"):
        return {"available": True, "backendName": "torchcrepe"}
    if _has_module("basic_pitch"):
        return {"available": True, "backendName": "basic_pitch"}
    # Core numpy YIN DSP is always installed and operates directly on real waveform samples.
    return {"available": True, "backendName": "dsp_yin"}


def _detect_separator_backend() -> dict[str, Any]:
    if _has_module("audio_separator"):
        return {"available": True, "backendName": "audio_separator"}
    if _has_module("demucs"):
        return {"available": True, "backendName": "demucs"}
    return {
        "available": False,
        "backendName": "uninstalled",
        "installHint": "uv pip install 'unstrung-gpu-worker[separation]'",
    }


def _detect_piano_transcription_backend() -> dict[str, Any]:
    if _has_module("piano_transcription_inference"):
        return {"available": True, "backendName": "piano_transcription_inference"}
    if _has_module("basic_pitch"):
        return {"available": True, "backendName": "basic_pitch"}
    return {
        "available": False,
        "backendName": "uninstalled",
        "installHint": "uv pip install 'unstrung-gpu-worker[transcription]'",
    }


def _detect_vocal_svs_backend(config: WorkerConfig) -> dict[str, Any]:
    if config.svs_backend_url:
        return {"available": True, "backendName": "svs_http_adapter"}
    if config.svs_cli_cmd and _has_cli_executable(config.svs_cli_cmd):
        return {"available": True, "backendName": "svs_cli_adapter"}
    if _has_callable_attr("diffsinger", "synthesize"):
        return {"available": True, "backendName": "diffsinger"}
    return {
        "available": False,
        "backendName": "uninstalled",
        "installHint": "Configure [vocal] svs_backend_url / svs_cli_cmd or install DiffSinger/OpenUtau adapter",
    }


def _detect_vocal_svc_backend(config: WorkerConfig) -> dict[str, Any]:
    if config.svc_backend_url:
        return {"available": True, "backendName": "svc_http_adapter"}
    if config.svc_cli_cmd and _has_cli_executable(config.svc_cli_cmd):
        return {"available": True, "backendName": "svc_cli_adapter"}
    if _has_callable_attr("seed_vc", "convert"):
        return {"available": True, "backendName": "seed_vc"}
    return {
        "available": False,
        "backendName": "uninstalled",
        "installHint": "Configure [vocal] svc_backend_url / svc_cli_cmd or install Seed-VC adapter",
    }


def _detect_audio_reference_backend(config: WorkerConfig) -> dict[str, Any]:
    if config.audio_gen_url:
        return {"available": True, "backendName": "http_proxy"}
    return {
        "available": False,
        "backendName": "unconfigured",
        "installHint": "Set UNSTRUNG_AUDIO_GEN_URL or [vocal].audio_gen_url in worker.toml",
    }


def detect_marw_backend_name(requested_device: str = "auto") -> str:
    """Determine the real compute backend used for MARW v1 training."""
    device, _ = resolve_device(requested_device)
    if device == "mlx" and _has_module("mlx.core"):
        return "mlx"
    if _has_module("torch"):
        if device in {"cuda", "mps"}:
            return f"torch_{device}"
        return "torch_cpu"
    return "numpy_cpu"


def probe_capabilities(config: WorkerConfig, endpoint: str = "") -> dict[str, Any]:
    """Return live capabilities matching unstrung-protocol GpuWorkerCapabilities schema."""
    device, device_name = resolve_device(config.device)
    marw_backend = detect_marw_backend_name(config.device)

    return {
        "ok": True,
        "reachable": True,
        "endpoint": endpoint,
        "device": device,
        "deviceName": device_name,
        "backends": {
            "humming": _detect_humming_backend(config),
            "separator": _detect_separator_backend(),
            "piano_transcription": _detect_piano_transcription_backend(),
            "vocal_svs": _detect_vocal_svs_backend(config),
            "vocal_svc": _detect_vocal_svc_backend(config),
            "audio_reference": _detect_audio_reference_backend(config),
            "marw_trainer": {
                "available": True,
                "backendName": marw_backend,
            },
        },
    }
