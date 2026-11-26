#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo
echo "============================================================"
echo " Face Anonymization V2 - Environment Setup"
echo "============================================================"
echo

# ------------------------------------------------------------
# Find conda
# ------------------------------------------------------------

CONDA_EXE="$(type -P conda 2>/dev/null || true)"

if [ -z "$CONDA_EXE" ]; then
    for candidate in \
        "$HOME/miniconda3/bin/conda" \
        "$HOME/miniforge3/bin/conda" \
        "$HOME/anaconda3/bin/conda"
    do
        if [ -x "$candidate" ]; then
            CONDA_EXE="$candidate"
            break
        fi
    done
fi

if [ -z "$CONDA_EXE" ]; then
    echo "[FATAL] Conda was not found."
    echo
    echo "Please install Miniconda or Miniforge first."
    exit 1
fi

echo "[OK] conda = $CONDA_EXE"


# ------------------------------------------------------------
# NVIDIA GPU
# ------------------------------------------------------------

echo
echo "============================================================"
echo "[1/4] NVIDIA GPU"
echo "============================================================"

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[FATAL] nvidia-smi was not found."
    echo "Please install/update the NVIDIA driver first."
    exit 1
fi

nvidia-smi --query-gpu=name,driver_version,memory.total \
    --format=csv,noheader


# ------------------------------------------------------------
# SCRFD environment
# ------------------------------------------------------------

echo
echo "============================================================"
echo "[2/4] SCRFD / ONNX environment"
echo "============================================================"

if "$CONDA_EXE" env list | awk '{print $1}' | grep -qx "scrfd310"; then
    echo "[SKIP] scrfd310 already exists"
else
    "$CONDA_EXE" env create \
        -f "$ROOT/env/scrfd310.yml"
fi


# ------------------------------------------------------------
# SDXL environment
# ------------------------------------------------------------

echo
echo "============================================================"
echo "[3/4] SDXL environment"
echo "============================================================"

if "$CONDA_EXE" env list | awk '{print $1}' | grep -qx "anon_sdxl"; then
    echo "[SKIP] anon_sdxl already exists"
else
    "$CONDA_EXE" env create \
        -f "$ROOT/env/anon_sdxl.yml"
fi


# ------------------------------------------------------------
# PyTorch CUDA 12.8
# ------------------------------------------------------------

echo
echo "============================================================"
echo "[4/4] PyTorch CUDA"
echo "============================================================"

"$CONDA_EXE" run \
--no-capture-output \
-n anon_sdxl \
python -m pip install \
    torch==2.9.0 \
    torchvision \
    --index-url https://download.pytorch.org/whl/cu128


echo
echo "============================================================"
echo " Environment installation complete"
echo "============================================================"

echo
echo "Next:"
echo
echo "    bash check_gpu.sh"
echo
