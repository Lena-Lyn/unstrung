#!/usr/bin/env bash
# Portable Linux / WSL2 CUDA setup script for UNSTRUNG v4 GPU Worker.
# Zero hardcoded local paths, hostnames, or GPU model names.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${WORKER_DIR}"

PYTHON_VERSION="${UNSTRUNG_PYTHON_VERSION:-3.12}"
TORCH_CUDA_INDEX="${UNSTRUNG_TORCH_CUDA_INDEX:-https://download.pytorch.org/whl/cu124}"
INSTALL_EXTRAS="${UNSTRUNG_WORKER_EXTRAS:-separation,transcription,vocal}"

if ! command -v uv >/dev/null 2>&1; then
  echo "[unstrung-gpu-worker] uv not found; installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi

echo "[unstrung-gpu-worker] Creating Python ${PYTHON_VERSION} venv in ${WORKER_DIR}/.venv"
uv venv --python "${PYTHON_VERSION}" .venv

echo "[unstrung-gpu-worker] Installing PyTorch CUDA wheels from ${TORCH_CUDA_INDEX}"
uv pip install --python .venv/bin/python torch torchaudio --index-url "${TORCH_CUDA_INDEX}"

echo "[unstrung-gpu-worker] Installing unstrung-gpu-worker + optional extras [${INSTALL_EXTRAS}]"
if [[ -n "${INSTALL_EXTRAS}" ]]; then
  uv pip install --python .venv/bin/python -e ".[${INSTALL_EXTRAS}]"
else
  uv pip install --python .venv/bin/python -e "."
fi

if [[ ! -f "worker.toml" && -f "worker.example.toml" ]]; then
  cp worker.example.toml worker.toml
  echo "[unstrung-gpu-worker] Created worker.toml from worker.example.toml"
fi

echo ""
echo "[unstrung-gpu-worker] Installation complete. Verify CUDA & start with:"
echo "  UNSTRUNG_WORKER_DEVICE=cuda ${WORKER_DIR}/.venv/bin/unstrung-gpu-worker --host 0.0.0.0 --port 17891"
