#!/usr/bin/env bash
# (v8.51) YES + NO with LOCAL models, one match, on a Linux GPU (Colab L4 or RunPod L40S). Shared by
# no_flow_local/runpod_newcastle.sh and the Colab notebook no_flow_local/notebooks/colab_local_newcastle_v8.56.ipynb.
#
#   YES   SoccerNarrate-7B on the video of both halves, FROM SCRATCH (scripts/fpt_yes_run.sh -> $YES_DIR/{1,2}_720p.vtt;
#         a half already finished in $YES_DIR is kept, a half stopped in the middle goes on). It ends before the NO
#         flow starts: the GPU holds one model at a time
#   NO    Qwen/Qwen3-4B-Instruct-2507 through a vLLM server (own env), stopped when the pool is written
#   voice Qwen3-TTS Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice, voice Ryan (own env with the pipeline)
#   -> $OUT: timeline/, video/match_commentary.mp4, summary.md, LOCAL.md, local_report.json, ../local_output.tgz
# No API key. The weights come from HuggingFace the first time (~8 GB + ~4.5 GB) into $HF_HOME.
#
# Environment (defaults in brackets):
#   DATA [/workspace/data]  GAME [2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea]
#   META [$DATA/metadata/$GAME]  VIDEO_DIR [$DATA/video/$GAME]  YES_DIR [$DATA/output/yes_local_v8.51/$GAME]
#   OUT [$DATA/output/fill_local_v8.51/$GAME]  ENVS [$DATA/envs]  HF_HOME [$DATA/hf]
#   HALVES ["1 2"]  DURATION [0 = whole half]  TTS_START= TTS_END= (voice of one part only, MM:SS)
#   VIDEO [1] (0 = no mp4, only the clips + audio_timeline.json)   ORIGINAL_VOLUME [0]   SMALL [0]
#   LLM_MODEL [Qwen/Qwen3-4B-Instruct-2507]  LLM_BACKEND [vllm | hf]  VLLM_ARGS [--gpu-memory-utilization 0.85
#   --max-model-len 8192]  TTS_MODEL_ID [Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice]  VOICE [Ryan] (or Aiden)
#   TTS_BATCH [8]  LOCAL_TTS [qwen | fake]  WPS= (words/s of the voice for the schedule, e.g. 2.2; empty = 2.1
#   since v8.55: Ryan measured 2.08-2.17)  TTS_PAUSE [0.45] (v8.55: s of silence between two lines; was 1.65 on average)  NO_REUSE [5400] (v8.54: a FILL fact of the NO pool comes
#   back only this many seconds of match later)  OLD_FILLER [0] (1 = the old choice of facts, to compare)
#   FLASH_ATTN [0] (1 = install flash-attn for Qwen3-TTS: faster on L4/L40S, may build for a long time)
#   OVERWRITE [0] (1 = write the NO pool again)   RUN_YES [1] (0 = no SoccerNarrate here: the .vtt must already be
#   in $YES_DIR, e.g. made by the Colab notebook before)
#   NO_ONLY [0] (v8.52: 1 = the NO flow alone, to test it first: no SoccerNarrate, no .vtt; Qwen3-4B writes the
#   commentary, Qwen3-TTS speaks it -> no_flow_local/run_no_local.py; OUT default $DATA/output/no_local_v8.52/$GAME;
#   the videos are optional: VIDEO=0 = audio only, the half lengths from HALF_LENGTHS or $META/half_lengths.txt)
#   FILL_MODULE [no_flow_local.run_fill_local] (v8.62: yes_spot.run_fused = YES events of SoccerNarrate + E2E-Spot,
#   with SPOT_DIR=<yes_spot.live_multi out> SPOT_MODE=live8s1 FUSE_MODE=fuse; the NO flow and the voice unchanged)
# A run stopped in the middle can be started again: the pool and the voice clips already made are reused.
set -euo pipefail
cd "$(dirname "$0")/.."
export DATA=${DATA:-/workspace/data}
GAME=${GAME:-"2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea"}
META=${META:-$DATA/metadata/$GAME}
VIDEO_DIR=${VIDEO_DIR:-$DATA/video/$GAME}
YES_DIR=${YES_DIR:-$DATA/output/yes_local_v8.51/$GAME}
NO_ONLY=${NO_ONLY:-0}
if [ "$NO_ONLY" = 1 ]; then OUT=${OUT:-$DATA/output/no_local_v8.52/$GAME}; else OUT=${OUT:-$DATA/output/fill_local_v8.51/$GAME}; fi
ENVS=${ENVS:-$DATA/envs}
export HF_HOME=${HF_HOME:-$DATA/hf}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$ENVS/uv/python} UV_CACHE_DIR=${UV_CACHE_DIR:-$ENVS/uv/cache}
HALVES=${HALVES:-"1 2"}
DURATION=${DURATION:-0}
LLM_MODEL=${LLM_MODEL:-Qwen/Qwen3-4B-Instruct-2507}
LLM_BACKEND=${LLM_BACKEND:-vllm}
VLLM_ARGS=${VLLM_ARGS:-"--gpu-memory-utilization 0.85 --max-model-len 8192"}
TTS_MODEL_ID=${TTS_MODEL_ID:-Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice}
VOICE=${VOICE:-Ryan}
TTS_BATCH=${TTS_BATCH:-8}
LOCAL_TTS=${LOCAL_TTS:-qwen}
unset UV_SYSTEM_PYTHON UV_PYTHON PIP_TARGET || true   # Colab sets them: uv would install into Colab's own Python
SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
mkdir -p "$OUT" "$ENVS" "$HF_HOME"

echo "== 1. GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || { echo "STOP: no NVIDIA GPU"; exit 1; }

echo "== 2. inputs (no labels here: they are read only by the scoring, afterwards)"
for h in $HALVES; do
  [ -f "$VIDEO_DIR/${h}_720p.mkv" ] || [ -f "$VIDEO_DIR/${h}_720p.mp4" ] || [ "${VIDEO:-1}" = 0 ] \
    || { echo "STOP: no $VIDEO_DIR/${h}_720p.mkv / .mp4 (VIDEO_DIR=...)"; exit 1; }
done
[ -f "$META/lineups.csv" ] || { echo "STOP: no $META/lineups.csv (META=...)"; exit 1; }
for d in "$META" "$VIDEO_DIR" $([ "$NO_ONLY" = 1 ] || echo "$YES_DIR"); do
  for f in Labels-v2.json Labels-caption.json; do
    [ -f "$d/$f" ] && { echo "STOP: $d/$f: the labels are the answer, copy only videos / metadata / .vtt"; exit 1; }
  done
done
if [ -f "$META/prekickoff/facts.csv" ]; then
  echo "pre-kickoff facts (Wikipedia before the match day): $(($(wc -l < "$META/prekickoff/facts.csv") - 1))"
else
  echo "WARNING: no $META/prekickoff/facts.csv: the NO flow has fewer facts"
fi

echo "== 3. YES: SoccerNarrate-7B -> $YES_DIR"
if [ "$NO_ONLY" = 1 ]; then
  echo "NO_ONLY=1: no SoccerNarrate (test of the NO flow alone)"
elif [ "${RUN_YES:-1}" = 1 ]; then
  # always called: it skips a half already finished and goes on with a half stopped in the middle (a .vtt that
  # exists may be cut short), so a run started again never says a half is done when it is not
  echo "SoccerNarrate (scripts/fpt_yes_run.sh: env + 16.6 GB weights the first time, then ~80 min for the match on an L40S)"
  OUT="$YES_DIR" VIDEO_DIR="$VIDEO_DIR" DURATION="$DURATION" HALVES="$HALVES" GAME="$GAME" bash scripts/fpt_yes_run.sh
else
  for h in $HALVES; do
    [ -f "$YES_DIR/${h}_720p.vtt" ] || { echo "STOP: RUN_YES=0 and no $YES_DIR/${h}_720p.vtt"; exit 1; }
  done
  echo "SoccerNarrate made before (RUN_YES=0): $(ls "$YES_DIR"/*_720p.vtt | tr '\n' ' ')"
fi

echo "== 4. system packages"
need=""
for c in ffmpeg curl; do command -v $c >/dev/null || need="$need $c"; done
if [ -n "$need" ]; then
  $SUDO apt-get update -qq && $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg curl >/dev/null
fi
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }

echo "== 5. Python envs ($ENVS; first time 5-15 min)"
MAIN="$ENVS/local-main"; PY="$MAIN/bin/python"
if [ -f "$MAIN/.ready-v8.51" ] && "$PY" -c "import numpy, SoccerNet, qwen_tts, soundfile" 2>/dev/null; then
  echo "pipeline + Qwen3-TTS env: already installed ($MAIN)"
else
  rm -rf "$MAIN"
  uv venv -q "$MAIN" --python 3.12 --seed
  uv pip install -q --python "$PY" -U qwen-tts soundfile numpy tqdm SoccerNet "huggingface_hub[cli]" accelerate
  touch "$MAIN/.ready-v8.51"
fi
if [ "${FLASH_ATTN:-0}" = 1 ] && ! "$PY" -c "import flash_attn" 2>/dev/null; then
  echo "flash-attn for Qwen3-TTS (may build for 10-40 min)"
  MAX_JOBS=${MAX_JOBS:-4} uv pip install -q --python "$PY" flash-attn --no-build-isolation \
    || echo "WARNING: flash-attn not installed: Qwen3-TTS runs with the default attention (slower)"
fi
"$PY" -c "import torch, qwen_tts, transformers; print('pipeline env OK: torch', torch.__version__, '| transformers', transformers.__version__, '| CUDA', torch.cuda.is_available())"
VARGS=()
if [ "$LLM_BACKEND" = vllm ]; then
  VENV="$ENVS/local-vllm"; VPY="$VENV/bin/python"
  if [ -f "$VENV/.ready-v8.51" ] && "$VPY" -c "import vllm" 2>/dev/null; then
    echo "vLLM env: already installed ($VENV)"
  else
    rm -rf "$VENV"
    uv venv -q "$VENV" --python 3.12 --seed
    uv pip install -q --python "$VPY" vllm
    touch "$VENV/.ready-v8.51"
  fi
  "$VPY" -c "import vllm; print('vLLM env OK:', vllm.__version__)"
  VARGS=(--vllm_python "$VPY" --vllm_args "$VLLM_ARGS")
fi

if [ "$NO_ONLY" = 1 ]; then
  echo "== 6. NO flow alone (commentary with $LLM_MODEL -> voice with $TTS_MODEL_ID$([ "${VIDEO:-1}" = 1 ] && echo ' -> video'))"
  MOD=no_flow_local.run_no_local; ARGS=(--metadata "$META")
  [ -n "${HALF_LENGTHS:-}" ] && ARGS+=(--half_lengths "$HALF_LENGTHS")
else
  echo "== 6. pipeline (NO pool with $LLM_MODEL -> voice with $TTS_MODEL_ID -> video)"
  # (v8.62) FILL_MODULE=yes_spot.run_fused: the YES events of SoccerNarrate + E2E-Spot (SPOT_DIR, SPOT_MODE,
  # FUSE_MODE read by that module); the NO flow and the voice are the same code
  MOD=${FILL_MODULE:-no_flow_local.run_fill_local}; ARGS=(--metadata "$META" --yes_vtt_dir "$YES_DIR")
fi
ARGS+=(--out "$OUT" --python "$PY" --halves $HALVES
      --duration "$DURATION" --llm_backend "$LLM_BACKEND" --llm_model "$LLM_MODEL" "${VARGS[@]}"
      --local_tts "$LOCAL_TTS" --tts_model_id "$TTS_MODEL_ID" --voice_yes "$VOICE" --tts_batch "$TTS_BATCH"
      --original_volume "${ORIGINAL_VOLUME:-0}" --no_extra "--min_llm_share 0.6")
[ "${VIDEO:-1}" = 1 ] && ARGS+=(--video_dir "$VIDEO_DIR")
[ -n "${WPS:-}" ] && ARGS+=(--wps_yes "$WPS" --wps_no "$WPS" --no_wps "$WPS")
[ -n "${TTS_PAUSE:-}" ] && ARGS+=(--tts_pause "$TTS_PAUSE")
[ -n "${NO_REUSE:-}" ] && ARGS+=(--no_fill_reuse "$NO_REUSE")
[ "${OLD_FILLER:-0}" = 1 ] && ARGS+=(--old_filler)
[ -n "${TTS_START:-}" ] && ARGS+=(--tts_start "$TTS_START")
[ -n "${TTS_END:-}" ] && ARGS+=(--tts_end "$TTS_END")
[ "${OVERWRITE:-0}" = 1 ] && ARGS+=(--overwrite)
PYTHONIOENCODING=utf-8 "$PY" -m $MOD "${ARGS[@]}" 2>&1 | tee -a "$OUT/run.log"

echo "== 7. output $OUT"
cat "$OUT/LOCAL.md" "$OUT/NO_ONLY.md" "$OUT/summary.md" 2>/dev/null || true
if [ "${SMALL:-0}" = 1 ] && [ -f "$OUT/video/match_commentary.mp4" ]; then
  ffmpeg -y -loglevel error -i "$OUT/video/match_commentary.mp4" -c:v libx264 -preset veryfast -crf 28 -c:a aac \
    -b:a 128k "$OUT/video/match_commentary_small.mp4"
fi
ls -la "$OUT/video/"*.mp4 "$OUT/video/"*.wav 2>/dev/null || true
if [ "$NO_ONLY" = 1 ]; then  # the voice to listen to on the PC: small .m4a next to the big .wav (not packed)
  for w in "$OUT/video/"*_demo.wav "$OUT/video/"*_commentary.wav; do
    if [ -f "$w" ]; then ffmpeg -y -loglevel error -i "$w" -c:a aac -b:a 96k "${w%.wav}.m4a"; echo "listen: ${w%.wav}.m4a"; fi
  done
fi
( cd "$OUT" && tar czf ../local_output.tgz --exclude=video/clips --exclude='*.mp4' --exclude='*.wav' . )
echo "packed: $(dirname "$OUT")/local_output.tgz"
echo "DONE"
