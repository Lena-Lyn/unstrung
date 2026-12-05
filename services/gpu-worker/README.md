# Unstrung GPU / Compute Worker

Standalone FastAPI service providing optional heavy audio/ML capabilities and personal `MARW` v1 weight training for Unstrung. Deployable on any host (local macOS Apple Silicon, Linux/WSL2 CUDA workstation, or CPU server).

## Endpoints

- `GET /v1/health` — Service liveness, active device, and MARW trainer backend.
- `GET /v1/capabilities` — Live probe of compute device (`cuda` / `mps` / `mlx` / `cpu`) and installed backends (`humming`, `separator`, `piano_transcription`, `vocal_svs`, `vocal_svc`, `audio_reference`, `marw_trainer`).
- `POST /v1/humming/transcribe` — Multipart audio (`file`) -> `HummingTranscription` (`rmvpe` -> `torchcrepe` -> `basic_pitch` -> built-in real YIN DSP `dsp_yin`).
- `POST /v1/audio/separate-and-transcribe` — Multipart audio (`file`) -> stem separation (`audio_separator` / `demucs`) + high-res transcription (`piano_transcription_inference` / `basic_pitch`) -> `stems`, `ActionSequence`, and `ConcertPiece` JSON. Returns HTTP `501 CAPABILITY_NOT_INSTALLED` if optional ML packages are not installed.
- `POST /v1/vocal/synthesize` — Strictly mode-separated vocal synthesis/conversion (`svs`, `svc`, `audio_reference`). Unconfigured/uninstalled modes return HTTP `501 CAPABILITY_NOT_INSTALLED`.
- `POST /v1/personal/calibrate` — Trains personal `MARW` v1 weights (11-lag softmin alignment + Conditional InfoNCE + Jacobian floor + Modality dropout + 15ms safety validator) and returns exact 182,912-byte base64 `MARW` v1 binary.
- `POST /v1/personal/dpo` — Runs Closed-Form Gaussian Trajectory DPO with replay buffer + KL anchor + trust-region pullback (`<= 0.015`).

## Quickstart

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
cp worker.example.toml worker.toml
.venv/bin/unstrung-gpu-worker --host 127.0.0.1 --port 17891
```

### Optional Dependency Groups

- CUDA PyTorch: `uv pip install -e ".[cuda]"` (or run `bash deploy/install_wsl2_cuda.sh` on Linux/WSL2)
- Apple Silicon MLX: `uv pip install -e ".[mlx]"`
- Stem Separation: `uv pip install -e ".[separation]"`
- Polyphonic Piano Transcription: `uv pip install -e ".[transcription]"`
- Vocal Adapters: `uv pip install -e ".[vocal]"`

## Configuration

Settings load cleanly from:
1. Defaults
2. `UNSTRUNG_WORKER_CONFIG` (or `./worker.toml`, `./worker.local.toml`)
3. Environment variables (`UNSTRUNG_WORKER_HOST`, `UNSTRUNG_WORKER_PORT`, `UNSTRUNG_WORKER_DEVICE`, `UNSTRUNG_WORKER_API_KEY`, `UNSTRUNG_MODEL_CACHE_DIR`, `UNSTRUNG_PROFILE_DIR`, `UNSTRUNG_AUDIO_GEN_URL`, `UNSTRUNG_SVS_URL`, `UNSTRUNG_SVC_URL`)
