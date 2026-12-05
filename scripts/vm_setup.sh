#!/usr/bin/env bash
# One-time setup of the GPU VM for the yes flow (v8.7): tools, Python 3.11 env, SoccerNarrate, flash-attn, checks.
#   bash scripts/vm_setup.sh            (run from the repository folder; needs sudo for apt)
# Ends with yes_flow/check_env.py: every line must say OK before a long run.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/vm_env.sh

echo "== 0. GPU and driver"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
nvcc --version 2>/dev/null | tail -1 || echo "nvcc not found (only needed if flash-attn must be built)"

echo "== 1. tools (git, ffmpeg, tmux, rclone, uv)"
sudo apt-get update -qq
sudo apt-get install -y -qq git ffmpeg tmux curl unzip build-essential >/dev/null
command -v rclone >/dev/null || curl -fsSL https://rclone.org/install.sh | sudo bash
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
export PATH="$HOME/.local/bin:$PATH"
sudo mkdir -p "$(dirname "$VENV")" "$DATA" "$WORK" "$HF_HOME" && sudo chown -R "$USER" "$(dirname "$VENV")" "$DATA" "$WORK" "$HF_HOME"

echo "== 2. SoccerNarrate code (commit $SN_COMMIT)"
if [ ! -d "$SN_REPO/.git" ]; then
  sudo mkdir -p "$SN_REPO" && sudo chown "$USER" "$SN_REPO"
  git clone -q https://github.com/MCG-NJU/SoccerNarrate.git "$SN_REPO"
fi
git -C "$SN_REPO" fetch -q origin && git -C "$SN_REPO" checkout -q "$SN_COMMIT" || echo "WARNING: commit $SN_COMMIT not found, using the current one"
git -C "$SN_REPO" log --oneline -1

echo "== 3. Python 3.11 environment $VENV"
[ -x "$VENV/bin/python" ] || uv venv "$VENV" --python 3.11 --seed
source "$VENV/bin/activate"
unset UV_SYSTEM_PYTHON UV_PYTHON || true  # (v8.12) uv must install into this venv, never the system Python
# torch 2.7.1 built for CUDA 12.8: the first build with Blackwell kernels (B200 / B300). Their env uses the CUDA 12.6
# build, which has no kernels for this GPU.
uv pip install -q --python "$VENV/bin/python" torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
# transformers 4.57.1: the version that wrote the checkpoint (their pins 4.51.3 / 4.52.4 cannot import their code,
# see yes_flow/sn_compat.py); av unpinned (14.4.0 has no wheel for Python 3.11 here)
uv pip install -q --python "$VENV/bin/python" "transformers==4.57.1" "accelerate==1.8.1" "qwen_vl_utils==0.0.11" "decord==0.6.0" av \
  "numpy==2.2.6" "liger_kernel==0.6.1" ffmpeg-python opencv-python-headless pillow sentencepiece timm einops \
  huggingface_hub hf_transfer safetensors tqdm psutil ninja packaging
uv pip install -q --python "$VENV/bin/python" -e "$SN_REPO/streaming-vlm/streaming_vlm/livecc_utils"

echo "== 4. flash-attn"
if ! python -c "import flash_attn" 2>/dev/null; then
  uv pip install -q --python "$VENV/bin/python" --no-build-isolation "flash-attn==2.8.3" || true
fi
if ! python - <<'PY'
import torch
from flash_attn import flash_attn_func
q = torch.randn(1, 64, 8, 64, device="cuda", dtype=torch.bfloat16)
flash_attn_func(q, q, q, causal=True); torch.cuda.synchronize(); print("flash-attn OK")
PY
then
  echo "flash-attn wheel does not run on this GPU: building it for Blackwell (sm_100, 30-60 min, needs nvcc >= 12.8)"
  uv pip uninstall -q --python "$VENV/bin/python" flash-attn || true
  FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS="100" MAX_JOBS=${MAX_JOBS:-12} \
    pip install --no-build-isolation --no-cache-dir "flash-attn==2.8.3"
fi

echo "== 5. model download ($MODEL -> $HF_HOME)"
HF_HUB_ENABLE_HF_TRANSFER=1 python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL'))"

echo "== 6. checks"
python -m yes_flow.check_env --sn_repo "$SN_REPO"
echo "Setup done. Next: rclone config (Google Drive), then bash scripts/vm_fetch_data.sh"
