#!/usr/bin/env bash

set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# 默认环境名称
# 老师电脑直接运行时：
#   scrfd310 + anon_sdxl
#
# 当前云端测试时可以临时指定：
#   SDXL_ENV=base bash check_gpu.sh
SCRFD_ENV="${SCRFD_ENV:-scrfd310}"
SDXL_ENV="${SDXL_ENV:-anon_sdxl}"

PASS=1

echo
echo "============================================================"
echo " Face Anonymization V2 - System Check"
echo "============================================================"


# ------------------------------------------------------------
# Conda
# ------------------------------------------------------------

echo
echo "---------- Conda ----------"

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
    echo "[FAIL] conda not found"
    PASS=0
else
    echo "[PASS] $CONDA_EXE"
fi


# ------------------------------------------------------------
# Runtime library paths
# 与正式 run_pipeline.sh 保持一致
# ------------------------------------------------------------

if [ -n "$CONDA_EXE" ]; then

    CUDA_EXTRA="$(
    "$CONDA_EXE" run -n "$SCRFD_ENV" python -c '
import os, site

subs = [
    "nvidia/cublas/lib",
    "nvidia/cudnn/lib",
    "nvidia/cuda_runtime/lib",
    "nvidia/cufft/lib",
    "nvidia/curand/lib",
    "nvidia/cusolver/lib",
    "nvidia/cusparse/lib",
    "nvidia/nvjitlink/lib",
]

out = []

for sp in site.getsitepackages():
    for sub in subs:
        p = os.path.join(sp, sub)
        if os.path.isdir(p):
            out.append(p)

print(":".join(out))
' 2>/dev/null
    )"

    export LD_LIBRARY_PATH="${CUDA_EXTRA}:/usr/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu/blas:/usr/lib/x86_64-linux-gnu/lapack:${LD_LIBRARY_PATH:-}"

fi


# ------------------------------------------------------------
# NVIDIA
# ------------------------------------------------------------

echo
echo "---------- NVIDIA GPU ----------"

if command -v nvidia-smi >/dev/null 2>&1; then

    nvidia-smi \
        --query-gpu=name,driver_version,memory.total \
        --format=csv,noheader

else

    echo "[FAIL] nvidia-smi not found"
    PASS=0

fi


# ------------------------------------------------------------
# FFmpeg
# ------------------------------------------------------------

echo
echo "---------- FFmpeg ----------"

if command -v ffmpeg >/dev/null 2>&1; then

    if ffmpeg -version >/dev/null 2>&1; then
        echo "[PASS] $(command -v ffmpeg)"
        ffmpeg -version | head -1
    else
        echo "[FAIL] ffmpeg exists but cannot run"
        PASS=0
    fi

else

    echo "[FAIL] ffmpeg not installed"
    echo
    echo "Ubuntu/WSL installation:"
    echo "    sudo apt update"
    echo "    sudo apt install -y ffmpeg"
    PASS=0

fi


# ------------------------------------------------------------
# Models
# ------------------------------------------------------------

echo
echo "---------- Models ----------"

models=(
"models/insightface/buffalo_l/det_10g.onnx"
"models/insightface/buffalo_l/w600k_r50.onnx"
"models/insightface/inswapper/inswapper_128.onnx"
"models/privacy_age_gender/onnx/model.onnx"
"models/sdxl-inpainting/model_index.json"
"models/sdxl-inpainting/unet/diffusion_pytorch_model.fp16.safetensors"
"models/sdxl-inpainting/text_encoder/model.fp16.safetensors"
"models/sdxl-inpainting/text_encoder_2/model.fp16.safetensors"
"models/sdxl-inpainting/vae/diffusion_pytorch_model.fp16.safetensors"
)

for f in "${models[@]}"
do
    if [ -f "$ROOT/$f" ]; then
        echo "[PASS] $f"
    else
        echo "[FAIL] $f"
        PASS=0
    fi
done


if [ -z "$CONDA_EXE" ]; then
    echo
    echo "[FAIL] Cannot test Python environments without conda."
else

    # --------------------------------------------------------
    # SCRFD CUDA
    # --------------------------------------------------------

    echo
    echo "---------- SCRFD CUDA ----------"

    export ANON_PROJECT_ROOT="$ROOT"

    if "$CONDA_EXE" run \
        --no-capture-output \
        -n "$SCRFD_ENV" \
        python - <<'PY'
import os
import sys
import onnxruntime as ort

if hasattr(ort, "preload_dlls"):
    ort.preload_dlls(directory="")

print("python =", sys.executable)
print("ORT    =", ort.__version__)
print("providers =", ort.get_available_providers())

if "CUDAExecutionProvider" not in ort.get_available_providers():
    raise SystemExit("CUDAExecutionProvider unavailable")

from insightface.model_zoo import get_model

model = os.path.join(
    os.environ["ANON_PROJECT_ROOT"],
    "models",
    "insightface",
    "buffalo_l",
    "det_10g.onnx",
)

det = get_model(
    model,
    providers=[
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ],
)

det.prepare(
    ctx_id=0,
    input_size=(1280,1280),
    det_thresh=0.12,
)

print("[PASS] SCRFD CUDA session")
PY
    then
        :
    else
        echo "[FAIL] SCRFD CUDA test"
        PASS=0
    fi


    # --------------------------------------------------------
    # SDXL CUDA
    # --------------------------------------------------------

    echo
    echo "---------- PyTorch / SDXL CUDA ----------"

    if "$CONDA_EXE" run \
        --no-capture-output \
        -n "$SDXL_ENV" \
        python - <<'PY'
import torch
import diffusers
import transformers

print("torch        =", torch.__version__)
print("torch CUDA   =", torch.version.cuda)
print("diffusers    =", diffusers.__version__)
print("transformers =", transformers.__version__)
print("CUDA usable  =", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise SystemExit("PyTorch CUDA unavailable")

print("GPU          =", torch.cuda.get_device_name(0))

x = torch.zeros(
    (1024,1024),
    device="cuda",
)

del x
torch.cuda.empty_cache()

print("[PASS] PyTorch CUDA allocation")
PY
    then
        :
    else
        echo "[FAIL] SDXL CUDA test"
        PASS=0
    fi

fi


echo
echo "============================================================"

if [ "$PASS" -eq 1 ]; then

    echo "[ALL PASS]"
    echo
    echo "The machine is ready."
    echo
    echo "Run:"
    echo
    echo "    bash run_pipeline.sh inputs/test.mp4"
    echo
    exit 0

else

    echo "[CHECK FAILED]"
    echo
    echo "Fix the FAIL items above before running the pipeline."
    echo
    exit 1

fi
