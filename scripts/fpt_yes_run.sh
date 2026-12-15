#!/usr/bin/env bash
# YES flow only (v8.37): SoccerNarrate-7B on the video of one match, on a rented Linux GPU VM
# (FPT AI Factory H100 / RTX PRO 6000; RunPod L40S / RTX PRO 6000 with DATA=/workspace/data). Same model run as
# pipeline/yes_run.py on Colab (v8.31): video only, no metadata, no check, no NO flow.
#
#   tmux new -s yes                                  # always in tmux: a lost SSH does not stop the run
#   cd soccer_project
#   DURATION=600 bash scripts/fpt_yes_run.sh         # test: first 10 min of each half
#   bash scripts/fpt_yes_run.sh                      # whole match (the 10 min already done are kept)
#
# Video first (from the PC, scp): $VIDEO_DIR/1_720p.mp4 and 2_720p.mp4 ((v8.46) or .mkv: SoccerNet games)
# Output: $OUT/{1,2}_720p.vtt (one cue per second), {1,2}_720p.txt (sentences + mm:ss), timing.json, run_*.log,
#         and $OUT/../yes_output.tgz with all of them (to copy back with scp)
# Run the same command again after any stop: what is installed is kept, a half done is skipped, a half stopped in
# the middle goes on from its last second.
#
# Steps: 1 GPU | 2 video | 3 system packages | 4 Python env (+ CUDA 12.8 compiler only if flash-attn has to be built)
# | (paper/server/setup_env.sh infer: torch 2.7.1 cu128, transformers 4.57.1, flash-attn 2.8.3)
# | 5 weights JiaZihan1/SoccerNarrate-7B | 6 checks (ALL OK) | 7 model on the halves (in parallel if >= 70 GB)
# | 8 output.
# Local test without GPU or model: FAKE=1 DURATION=120 DATA=/tmp/x VIDEO_DIR=... bash scripts/fpt_yes_run.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export DATA=${DATA:-/data}            # RunPod: DATA=/workspace/data (only /workspace is kept when the pod stops)
# (v8.37) uv's Python and cache under $DATA too: on RunPod the rest of the disk is wiped when the pod stops, and a venv
# whose Python was there would be broken.
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$DATA/uv/python} UV_CACHE_DIR=${UV_CACHE_DIR:-$DATA/uv/cache}
GAME=${GAME:-"2026-07-05 - Brazil 1 - 2 Norway"}
VIDEO_DIR=${VIDEO_DIR:-$DATA/video/$GAME}
OUT=${OUT:-$DATA/output/yes_v8.37/$GAME}
DURATION=${DURATION:-0}
HALVES=${HALVES:-"1 2"}
PARALLEL=${PARALLEL:-auto}          # auto = halves in parallel if the GPU has >= 70 GB; 1 / 0
FAKE=${FAKE:-0}
SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
mkdir -p "$DATA" "$OUT"

if [ "$FAKE" = 1 ]; then
  PY=${PY:-python}; EXTRA="--fake"; WEIGHTS=none; SN_REPO=none; GPU_MB=0
  echo "FAKE run: no GPU, no model"
else
  source paper/server/config.sh
  PY="$INFER_VENV/bin/python"; EXTRA=""

  echo "== 1. GPU"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv \
    || { echo "STOP: nvidia-smi does not run: the VM has no NVIDIA driver (choose the image 'Ubuntu 24.04 for Blackwell GPU')"; exit 1; }
  GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
fi

echo "== 2. video $VIDEO_DIR"
vid() { for e in mp4 mkv; do [ -f "$VIDEO_DIR/$1_720p.$e" ] && { echo "$VIDEO_DIR/$1_720p.$e"; return 0; }; done; return 1; }
for h in $HALVES; do
  vid "$h" >/dev/null || { echo "STOP: no $VIDEO_DIR/${h}_720p.mp4 (or .mkv): copy the videos first (scp, see the guide)"; exit 1; }
  ls -la "$(vid "$h")"
done

if [ "$FAKE" != 1 ]; then
  echo "== 3. system packages"
  need=""
  for c in git ffmpeg unzip tmux gcc g++ make curl wget; do command -v $c >/dev/null || need="$need $c"; done
  if [ -n "$need" ]; then
    echo "installing:$need"
    $SUDO apt-get update -qq
    $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git ffmpeg unzip tmux build-essential curl wget >/dev/null
  fi

  # (v8.33) Only if the prebuilt flash-attn does not run and has to be built: torch 2.7.1 is built with CUDA 12.8, so
  # the build needs nvcc 12.8 or 12.9 (the FPT Blackwell image has CUDA 13.1: torch refuses it). Checked 2026-12-09:
  # the prebuilt flash-attn 2.8.3 wheel (cu12torch2.7, built with CUDA 12.9.1) has sm_80/90/100/120 code, so on an
  # RTX PRO 6000 (sm_120), H100 or B300 this is not expected to be used.
  cuda128() {
    local d
    for d in /usr/local/cuda-12.8 /usr/local/cuda-12.9 /usr/local/cuda; do
      if [ -x "$d/bin/nvcc" ] && "$d/bin/nvcc" --version | grep -qE "release 12\.(8|9)"; then
        export CUDA_HOME=$d PATH="$d/bin:$PATH"; return 0; fi
    done
    echo "installing cuda-toolkit-12-8 (about 5 min, several GB; the driver is not touched)"
    . /etc/os-release
    wget -q "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${VERSION_ID//./}/x86_64/cuda-keyring_1.1-1_all.deb" -O /tmp/cuda-keyring.deb
    $SUDO dpkg -i /tmp/cuda-keyring.deb >/dev/null
    $SUDO apt-get update -qq
    $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cuda-toolkit-12-8 >/dev/null
    export CUDA_HOME=/usr/local/cuda-12.8 PATH="/usr/local/cuda-12.8/bin:$PATH"
  }
  export MAX_JOBS=${MAX_JOBS:-$(( $(nproc) / 2 > 4 ? $(nproc) / 2 : 4 ))}

  echo "== 4. Python env (first time 10-20 min)"
  if [ -f "$INFER_VENV/.ready" ] && "$PY" -c "import torch, flash_attn, transformers" 2>/dev/null; then
    echo "already installed: $INFER_VENV"
  else
    if ! bash paper/server/setup_env.sh infer; then
      echo "setup failed (see above): if it was the flash-attn build, again with the CUDA 12.8 compiler (+30-60 min)"
      cuda128
      nvcc --version | tail -2 | head -1
      bash paper/server/setup_env.sh infer
    fi
    touch "$INFER_VENV/.ready"
  fi

  echo "== 5. weights JiaZihan1/SoccerNarrate-7B (16.6 GB, once)"
  WEIGHTS=$("$PY" -c "from huggingface_hub import snapshot_download; print(snapshot_download('JiaZihan1/SoccerNarrate-7B'))" | tail -1)
  [ -f "$WEIGHTS/model.safetensors.index.json" ] || { echo "STOP: weights not found in $WEIGHTS"; exit 1; }
  echo "weights: $WEIGHTS"

  echo "== 6. checks"
  first=$(echo $HALVES | cut -d' ' -f1)
  "$PY" -m yes_flow.check_env --sn_repo "$SN_REPO" --video "$(vid "$first")" 2>&1 | tee "$OUT/check_env.log" || true
  grep -q "ALL OK" "$OUT/check_env.log" || { echo "STOP: a check failed: send the lines above"; exit 1; }
fi

echo "== 7. SoccerNarrate on halves $HALVES -> $OUT"
if [ "$PARALLEL" = auto ]; then [ "$GPU_MB" -ge 70000 ] && PARALLEL=1 || PARALLEL=0; fi
if [ "$PARALLEL" = 1 ]; then GROUPS_=$HALVES; else GROUPS_=$(echo $HALVES | tr ' ' '_'); fi
pids=()
for g in $GROUPS_; do
  log="$OUT/run_$g.log"
  echo "halves ${g//_/ }: log $log"
  PYTHONBREAKPOINT=0 HF_HUB_OFFLINE=1 "$PY" -m pipeline.yes_run --video_dir "$VIDEO_DIR" --out "$OUT" \
    --halves ${g//_/ } --duration "$DURATION" --sn_repo "$SN_REPO" --weights "$WEIGHTS" $EXTRA >> "$log" 2>&1 &
  pids+=($!)
  if [ "$PARALLEL" = 1 ]; then sleep 60; fi   # the next process loads the model after the first: less disk and RAM at once
done
running() { for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
while running; do
  sleep "${PROGRESS_EVERY:-120}" || true
  echo "--- $(date +%H:%M:%S)"
  for g in $GROUPS_; do echo "  halves ${g//_/ }: $(grep -v -e '^os\.' -e '^livecc' -e '^`torch' "$OUT/run_$g.log" | grep . | tail -1)"; done
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done

echo "== 8. output $OUT"
for g in $GROUPS_; do echo "--- run_$g.log"; tail -3 "$OUT/run_$g.log"; done
if [ -f "$OUT/timing.json" ]; then cat "$OUT/timing.json"; echo; fi
for h in $HALVES; do
  if [ -f "$OUT/${h}_720p.txt" ]; then echo "--- ${h}_720p.txt (first 20 lines)"; head -20 "$OUT/${h}_720p.txt"; fi
done
( cd "$OUT" && tar czf ../yes_output.tgz $(ls *_720p.vtt *_720p.txt timing.json run_*.log check_env.log 2>/dev/null) )
echo "packed: $(dirname "$OUT")/yes_output.tgz"
if [ "$status" != 0 ]; then
  echo "SOME HALF FAILED: send the last 40 lines of $OUT/run_*.log; run the same command again to go on"
  exit 1
fi
echo "DONE"
