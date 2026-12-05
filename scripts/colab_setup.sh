#!/usr/bin/env bash
# Colab (A100 / L4) setup for SoccerNarrate (v8.12), in its own Python 3.11 venv (Colab's Python and torch untouched).
# About 5 min; run once per session. Versions: torch 2.7.1 + flash-attn 2.8.3 as their env_infer.sh, but
# transformers 4.57.1 (the version that wrote the checkpoint; their pins 4.51.3 / 4.52.4 cannot import their code,
# see yes_flow/sn_compat.py) and av unpinned (av 14.4.0 has no wheel for this Python: the whole install failed).
# (v8.12) Every `uv pip install` names the venv's Python (--python $PY): Colab sets UV_SYSTEM_PYTHON, and then uv
# installs into Colab's own Python even with the venv activated (seen on Colab: "No module named 'torch'" in the venv).
#   VENV=/content/sn-venv SN_REPO=/content/SoccerNarrate HF_HOME=/content/hf bash scripts/colab_setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
VENV=${VENV:-/content/sn-venv}
SN_REPO=${SN_REPO:-/content/SoccerNarrate}
SN_COMMIT=${SN_COMMIT:-8bba5f3}
HF_HOME=${HF_HOME:-/content/hf}
MODEL=${MODEL:-JiaZihan1/SoccerNarrate-7B}
export HF_HOME
unset UV_SYSTEM_PYTHON UV_PYTHON PIP_TARGET || true
PY="$VENV/bin/python"

echo "== 0. GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo "== 1. SoccerNarrate code (commit $SN_COMMIT)"
[ -d "$SN_REPO/.git" ] || git clone -q https://github.com/MCG-NJU/SoccerNarrate.git "$SN_REPO"
git -C "$SN_REPO" checkout -q "$SN_COMMIT" 2>/dev/null || echo "WARNING: commit $SN_COMMIT not found, using the current one"
git -C "$SN_REPO" log --oneline -1

echo "== 2. Python 3.11 venv $VENV (uv)"
command -v uv >/dev/null || pip install -q uv
[ -x "$PY" ] || uv venv -q "$VENV" --python 3.11 --seed
"$PY" --version
uv pip install -q --python "$PY" torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1
uv pip install -q --python "$PY" "transformers==4.57.1" "accelerate==1.8.1" "qwen_vl_utils==0.0.11" "decord==0.6.0" av \
  "numpy==2.2.6" "liger_kernel==0.6.1" ffmpeg-python opencv-python-headless pillow sentencepiece timm einops \
  huggingface_hub hf_transfer safetensors tqdm psutil
uv pip install -q --python "$PY" -e "$SN_REPO/streaming-vlm/streaming_vlm/livecc_utils"
"$PY" -c "import torch, transformers, decord, qwen_vl_utils; print('venv OK: torch', torch.__version__, '| transformers', transformers.__version__, '| CUDA', torch.cuda.is_available())"

echo "== 3. flash-attn 2.8.3 (prebuilt wheel for torch 2.7 / CUDA 12 / Python 3.11)"
if ! "$PY" -c "import flash_attn" 2>/dev/null; then
  ABI=$("$PY" -c "import torch; print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')")
  uv pip install -q --python "$PY" "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abi${ABI}-cp311-cp311-linux_x86_64.whl"
fi
"$PY" -c "import flash_attn; print('flash-attn', flash_attn.__version__)"

echo "== 4. model $MODEL -> $HF_HOME"
HF_HUB_ENABLE_HF_TRANSFER=1 "$PY" -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL'))"

echo "== 5. checks"
"$PY" -m yes_flow.check_env --sn_repo "$SN_REPO"
