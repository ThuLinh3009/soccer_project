#!/usr/bin/env bash
# CODE 1 (v8.17): SoccerNarrate-7B as released (weights from Hugging Face, their code and settings unchanged) on the
# 45 SoccerNarrate test games, from an empty server to the metrics of Table 2 of their paper.
# Not an improvement: a reproduction of their result. Data: the full-data zip, not split (SoccerNet_full.zip, made by
# pack_drive_dataset.py --mode full, copied to $ZIP_DIR): their test list picks the 45 games, and only those are
# extracted (v8.19).
#
#   cd soccer_project                                   # the repository folder
#   export QWEN_API_URL=https://openrouter.ai/api/v1/chat/completions QWEN_MODEL=qwen/qwen3-235b-a22b-2507
#   read -s QWEN_API_KEY; export QWEN_API_KEY          # typed, never written in a file
#   SMOKE=1 bash paper/server/run_test45_pretrained.sh  # 10 min check: 1 game, 2 halves x 5 min
#   bash paper/server/run_test45_pretrained.sh          # the full run (90 halves), in tmux / nohup
#
# Steps (each one is skipped when already done, so after any stop just run the same command again):
#   1. environment (paper/server/setup_env.sh infer)
#   2. videos + labels of the 45 games (zips in $ZIP_DIR: full-data or split ones; else Hugging Face with HF_TOKEN)
#   3. weights JiaZihan1/SoccerNarrate-7B -> $WEIGHTS_DIR/SoccerNarrate-7B
#   4. inference on all GPUs, judge, table (paper/server/infer_and_eval.sh)
# Results: $WORK/test45_pretrained/
#   SoccerNarrate-7B/<league>_<season>/<match>/{1,2}_720p.vtt   the commentary (their output format)
#   official_eval/SoccerNarrate-7B/sliding_window_event_mentions_summary.json (+ .jsonl: every judged window)
#   summary/   speaking time, words per minute, time per step, goal excerpts
#   metrics.md, metrics.json   Recall / Precision / F1 (class / overall) next to the paper's numbers
set -euo pipefail
cd "$(dirname "$0")/../.."
source paper/server/config.sh
SMOKE=${SMOKE:-0}
[ "$NGPU" -gt 0 ] || { echo "no GPU found (nvidia-smi)"; exit 1; }
[ -n "${QWEN_API_URL:-}" ] && [ -n "${QWEN_API_KEY:-}" ] && [ -n "${QWEN_MODEL:-}" ] || {
  echo "set QWEN_API_URL, QWEN_API_KEY, QWEN_MODEL first (see the top of this file)"; exit 1; }
echo "== code 1: SoccerNarrate-7B (released) on the 45 test games | $NGPU GPU | data $DATA | smoke=$SMOKE"

[ -f "$INFER_VENV/.ready" ] || { bash paper/server/setup_env.sh infer && touch "$INFER_VENV/.ready"; }
PY="$INFER_VENV/bin/python"
"$PY" paper/server/check_judge.py

"$PY" paper/server/fetch_data.py --sets test45 --video_root "$VIDEO_ROOT" --zip_dir "$ZIP_DIR"

MODEL="$WEIGHTS_DIR/SoccerNarrate-7B"
[ -f "$MODEL/model.safetensors.index.json" ] || \
  "$PY" -c "from huggingface_hub import snapshot_download as s; print(s('JiaZihan1/SoccerNarrate-7B', local_dir='$MODEL'))"

RUN_DIR="$WORK/test45_pretrained$([ "$SMOKE" = 1 ] && echo _smoke)"
MODEL_PATH="$MODEL" MODEL_NAME=SoccerNarrate-7B GAMES=eval RUN_DIR="$RUN_DIR" SMOKE="$SMOKE" \
  bash paper/server/infer_and_eval.sh
