#!/usr/bin/env bash
set -euo pipefail

echo "=== PI-CMGT Environment Setup (UNISMUH ComputeHub) ==="
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/5] Checking Python version & preinstalled PyTorch/CUDA..."
PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "Active Python: $PY_VER"
if [[ "$PY_VER" == "3.13" ]]; then
  echo "WARNING: Python 3.13 detected. Recommended version for pyradiomics/antspyx is Python 3.11 or 3.10."
fi

python3 -c "import torch; print('Preinstalled PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())" || echo "INFO: torch check skipped or running on CPU session."
df -h "$REPO_ROOT"

echo "[2/5] Installing medical imaging, GNN, and radiomics packages (no .venv needed on ComputeHub)..."
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements-computehub.txt

echo "[3/5] Preparing /persist workspace directories..."
if [[ -d "/persist" ]]; then
  export PI_CMGT_DATA_ROOT="${PI_CMGT_DATA_ROOT:-/persist/pi_cmgt_data}"
  mkdir -p "$PI_CMGT_DATA_ROOT" /persist/runs
  echo "Using ComputeHub persistent storage: PI_CMGT_DATA_ROOT=$PI_CMGT_DATA_ROOT"
  echo "TensorBoard log directory ready: /persist/runs"
else
  export PI_CMGT_DATA_ROOT="${PI_CMGT_DATA_ROOT:-$REPO_ROOT/data}"
  mkdir -p "$PI_CMGT_DATA_ROOT"
  echo "WARNING: /persist not found; using fallback PI_CMGT_DATA_ROOT=$PI_CMGT_DATA_ROOT"
fi

echo "[4/5] Running unit tests..."
python3 -m pytest -v

echo "[5/5] Setup Complete!"
echo "Next: Submit scripts/run_computehub_phase1_job.py via 'Daftar Job -> Submit Job' (0 min GPU quota)."
