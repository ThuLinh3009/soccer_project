#!/usr/bin/env bash
# Python environments for SoccerNarrate on a rented Linux GPU server (v8.17). Run from the repository folder:
#   bash paper/server/setup_env.sh infer     # streaming inference (both codes)
#   bash paper/server/setup_env.sh train     # SFT + DPO training (retraining code only)
# Two envs, as their README (streamingvlm-infer / streamingvlm-sft), made with uv instead of conda. Same versions as
# the Modal run of v8.16 for inference. One change from their env files, for both envs: transformers 4.57.1, the
# version that wrote both released checkpoints (SoccerNarrate-7B and -7B-SFT config.json); their pins 4.51.3 / 4.52.4
# cannot import their own code (paper/sn_common/sn_compat.py; checked again for train.py / train_dpo.py in v8.17).
# Training env: qwen_vl_utils 0.0.14 (their train_dpo.py imports VIDEO_MAX_TOKEN_NUM, which 0.0.11 does not have),
# deepspeed 0.17.1 and peft as their env_sft.sh.
# Safe to run again: what is already installed is kept.
set -euo pipefail
cd "$(dirname "$0")/../.."
source paper/server/config.sh
KIND=${1:?usage: setup_env.sh infer|train}

command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
export PATH="$HOME/.local/bin:$PATH"
unset UV_SYSTEM_PYTHON UV_PYTHON PIP_TARGET || true
command -v git >/dev/null && command -v ffmpeg >/dev/null && command -v unzip >/dev/null || {
  echo "installing git ffmpeg unzip (needs sudo)"; sudo apt-get update -qq && sudo apt-get install -y -qq git ffmpeg unzip >/dev/null; }

echo "== SoccerNarrate code $SN_REPO (commit $SN_COMMIT)"
[ -d "$SN_REPO/.git" ] || git clone -q https://github.com/MCG-NJU/SoccerNarrate.git "$SN_REPO"
git -C "$SN_REPO" checkout -q "$SN_COMMIT"
git -C "$SN_REPO" log --oneline -1

if [ "$KIND" = infer ]; then VENV=$INFER_VENV; else VENV=$TRAIN_VENV; fi
PY="$VENV/bin/python"
echo "== $KIND env $VENV"
[ -x "$PY" ] || uv venv -q "$VENV" --python 3.11 --seed
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "GPU: $GPU_NAME x $(nvidia-smi -L | wc -l)"
# torch 2.7.1 for CUDA 12.8 on Blackwell (B200/B300: the CUDA 12.6 build has no kernels for it), else the default
case "$GPU_NAME" in *B200*|*B300*|*GB200*|*GB300*|*RTX\ PRO\ 6000*|*5090*) TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128};; esac
uv pip install -q --python "$PY" torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 ${TORCH_INDEX:+--index-url $TORCH_INDEX}
COMMON=("transformers==4.57.1" "accelerate==1.8.1" "decord==0.6.0" av "liger_kernel==0.6.1" ffmpeg-python
        pillow sentencepiece timm einops huggingface_hub hf_transfer safetensors tqdm psutil requests ninja packaging)
if [ "$KIND" = infer ]; then
  uv pip install -q --python "$PY" "${COMMON[@]}" "qwen_vl_utils==0.0.11" "numpy==2.2.6" opencv-python-headless
else
  uv pip install -q --python "$PY" "${COMMON[@]}" "qwen_vl_utils==0.0.14" "deepspeed==0.17.1" peft datasets \
    "numpy==1.26.4" "opencv-python-headless==4.10.0.84"
fi
uv pip install -q --python "$PY" -e "$SN_REPO/streaming-vlm/streaming_vlm/livecc_utils"

echo "== flash-attn 2.8.3"
if ! "$PY" -c "import flash_attn" 2>/dev/null; then
  ABI=$("$PY" -c "import torch; print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')")
  uv pip install -q --python "$PY" "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abi${ABI}-cp311-cp311-linux_x86_64.whl" || true
fi
if ! "$PY" - <<'PY'
import torch
from flash_attn import flash_attn_func
q = torch.randn(1, 64, 8, 64, device="cuda", dtype=torch.bfloat16)
flash_attn_func(q, q, q, causal=True); torch.cuda.synchronize(); print("flash-attn OK on", torch.cuda.get_device_name())
PY
then
  echo "the prebuilt flash-attn does not run on this GPU: building it (30-60 min, needs nvcc >= 12.8 for Blackwell)"
  uv pip uninstall -q --python "$PY" flash-attn || true
  ARCH=$("$PY" -c "import torch; m,n=torch.cuda.get_device_capability(); print(f'{m}{n}')")
  FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS="$ARCH" MAX_JOBS=${MAX_JOBS:-12} \
    "$PY" -m pip install --no-build-isolation --no-cache-dir "flash-attn==2.8.3"
fi

echo "== import check (their code, with the compatibility fix)"
cd "$SN_REPO/streaming-vlm"
if [ "$KIND" = infer ]; then
  PYTHONPATH="$COMPAT_PATH" "$PY" -c "import streaming_vlm.inference.inference; print('inference code imports OK')"
else
  for f in train.py train_dpo.py; do
    PYTHONPATH="$COMPAT_PATH" "$PY" "$f" --help >/dev/null && echo "$f imports OK"
  done
  "$PY" -c "import deepspeed, peft; print('deepspeed', deepspeed.__version__, '| peft', peft.__version__)"
fi
"$PY" -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__, '| GPUs', torch.cuda.device_count())"
echo "$KIND env ready: $VENV"
