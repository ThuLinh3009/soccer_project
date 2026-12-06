#!/usr/bin/env bash
# CODE 2 (v8.17): retrain SoccerNarrate with their published code on a train / val / test split, then the same test
# and metrics as code 1. From an empty server to the metrics table.
# Not an improvement: the same code, data and settings as theirs; only the split differs (they train on train + valid
# and watch the loss on the test file; here 45 val games are held out). Data: the split zips in $ZIP_DIR
# (pack_drive_dataset.py --mode split, v8.21: SoccerNet_train.zip, SoccerNet_val.zip, SoccerNet_test.zip).
#
#   split (paper/server/make_split.py, lists in paper/sn_common/lists/, fixed for everybody):
#     test   45 games  their test set, unchanged (snarr_eval_45.txt)            -> same numbers as code 1 and the paper
#     val    45 games  taken out of their training games (split3_val45.txt)    -> SFT validation loss (their eval_*)
#     train 347 games  the rest (split3_train.txt)                              -> SFT samples and DPO pairs
#   Their own release trains on train + valid merged (782 halves) and reports the loss on the test file; here val is
#   held out instead, so the retrained model sees 45 games less than the released one.
#
#   training = their README, their scripts unchanged:
#     SFT  streaming-vlm/tools/sft_stage_1.sh  from mit-han-lab/StreamingVLM, lr 1e-5, 1 epoch
#     DPO  streaming-vlm/tools/dpo.sh          (MWPA) from the SFT checkpoint, lr 1e-6, beta 0.1, length norm,
#                                              prefix video, reference model = the SFT checkpoint
#   Their README runs both on 8 GPUs; batch = GPUs x gradient accumulation (16 in their scripts) = 128. With another
#   number of GPUs the SFT accumulation is set to 128 / GPUs (their script reads GRADIENT_ACCUMULATION_STEPS); their
#   dpo.sh has 16 written in it, so the DPO batch is GPUs x 16 (= theirs only with 8 GPUs).
#
#   cd soccer_project                                   # the repository folder
#   export QWEN_API_URL=https://openrouter.ai/api/v1/chat/completions QWEN_MODEL=qwen/qwen3-235b-a22b-2507
#   read -s QWEN_API_KEY; export QWEN_API_KEY
#   SMOKE=1 bash paper/server/run_retrain_split.sh   # check of every step: 64 SFT samples, 256 DPO pairs, 2x5 min test
#   bash paper/server/run_retrain_split.sh           # the real run, in tmux / nohup
# Options: EVAL_SFT=1 also scores the SFT checkpoint on the test games; EVAL_VAL=1 also scores the final model on
# the 45 val games (to choose settings without looking at the test set).
#
# Each step is skipped when done (marker files in $RD). A training step cut off in the middle starts again from its
# beginning (their scripts name every run with the time, so they do not resume it).
# Disk: about 1 TB of videos + 3 x 17 GB of weights + about 100 GB per training checkpoint (DeepSpeed states).
# Results: $WORK/retrain_val45/
#   data/         sft_train / sft_val / dpo_train files and split.json
#   ckpt/sft, ckpt/dpo   their checkpoints;  sft_checkpoint.txt, dpo_checkpoint.txt: the ones used
#   logs/         sft.log, dpo.log
#   test45/       the .vtt, official_eval/, summary/, metrics.md of the retrained model
#   metrics.md    paper | released weights (code 1, if run) | retrained, side by side
set -euo pipefail
cd "$(dirname "$0")/../.."
source paper/server/config.sh
SMOKE=${SMOKE:-0}
EVAL_SFT=${EVAL_SFT:-0}
EVAL_VAL=${EVAL_VAL:-0}
RD="$WORK/retrain_val45$([ "$SMOKE" = 1 ] && echo _smoke)"
mkdir -p "$RD/logs"
[ "$NGPU" -gt 0 ] || { echo "no GPU found (nvidia-smi)"; exit 1; }
[ -n "${QWEN_API_URL:-}" ] && [ -n "${QWEN_API_KEY:-}" ] && [ -n "${QWEN_MODEL:-}" ] || {
  echo "set QWEN_API_URL, QWEN_API_KEY, QWEN_MODEL first (see the top of this file)"; exit 1; }
[ $((128 % NGPU)) = 0 ] || { echo "NGPU=$NGPU does not divide 128 (the batch of their README): use 1, 2, 4 or 8 GPUs"; exit 1; }
[ "$NGPU" = 8 ] || echo "NOTE: $NGPU GPUs: SFT batch kept at 128 (accumulation $((128 / NGPU))); DPO batch $((NGPU * 16)) (theirs: 128 on 8 GPUs)"
echo "== code 2: retrain SoccerNarrate (train 347 / val 45 / test 45) | $NGPU GPU | data $DATA | smoke=$SMOKE"

echo "== 1. environments"
[ -f "$INFER_VENV/.ready" ] || { bash paper/server/setup_env.sh infer && touch "$INFER_VENV/.ready"; }
[ -f "$TRAIN_VENV/.ready" ] || { bash paper/server/setup_env.sh train && touch "$TRAIN_VENV/.ready"; }
PY="$INFER_VENV/bin/python"
"$PY" paper/server/check_judge.py

echo "== 2. videos + labels (437 games)"
"$PY" paper/server/fetch_data.py --sets test45 val45 train --video_root "$VIDEO_ROOT" --zip_dir "$ZIP_DIR"

echo "== 3. training data cut along the split -> $RD/data"
HFD="$DATA/hf_data/SoccerNarrate-Data"
[ -f "$HFD/dpo/dpo_cross_event_15s.jsonl" ] || "$PY" -c "
from huggingface_hub import snapshot_download as s; print(s('JiaZihan1/SoccerNarrate-Data', repo_type='dataset', local_dir='$HFD'))"
if [ ! -f "$RD/data/split.json" ]; then
  "$PY" paper/server/make_split.py data --hf_dir "$HFD" --out "$RD/data" --video_root "$VIDEO_ROOT" \
    $([ "$SMOKE" = 1 ] && echo "--limit 64")
fi
# their files name videos "SoccerNet/videos/<league>/<season>/<match>/1_720p.mkv", relative to DATASET_PATH
mkdir -p "$RD/data/SoccerNet"
[ -e "$RD/data/SoccerNet/videos" ] || ln -s "$VIDEO_ROOT" "$RD/data/SoccerNet/videos"
first=$(head -c 400 "$RD/data/sft_train_with_seeks.jsonl" | grep -o '"video": "[^"]*"' | head -1 | cut -d'"' -f4)
[ -f "$RD/data/$first" ] || { echo "video of the first SFT sample not found: $RD/data/$first"; exit 1; }

echo "== 4. base model mit-han-lab/StreamingVLM (their SFT starting point)"
BASE="$WEIGHTS_DIR/StreamingVLM"
[ -f "$BASE/config.json" ] || "$PY" -c "
from huggingface_hub import snapshot_download as s; print(s('mit-han-lab/StreamingVLM', local_dir='$BASE'))"

last_ckpt() {  # newest checkpoint-* folder under $1, made after the marker $2, that holds a config.json
  # (their Trainer saves one at the end of training: save_strategy steps; save_total_limit 1 keeps only the last)
  find "$1" -maxdepth 2 -type d -name 'checkpoint-*' -newer "$2" -exec test -f '{}/config.json' ';' \
    -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-; }
train_env() {  # their training env, with the compatibility fix in every torchrun process
  # shellcheck disable=SC1091
  source "$TRAIN_VENV/bin/activate"
  export PYTHONPATH="$COMPAT_PATH" HF_HUB_OFFLINE=1 DATASET_PATH="$RD/data" GPUS_PER_NODE="$NGPU" NNODES=1 NODE_RANK=0; }

echo "== 5. SFT (their tools/sft_stage_1.sh)"
if [ ! -f "$RD/sft_checkpoint.txt" ]; then
  touch "$RD/logs/.sft_start"
  ( train_env
    export TRAIN_DATASET_NAMES=sft_train_with_seeks.jsonl VALID_DATASET_NAMES=sft_val_with_seeks.jsonl \
      PRETRAINED_MODEL_NAME_OR_PATH="$BASE" OUTPUT_DIR="$RD/ckpt/sft" LEARNING_RATE=1e-5 \
      GRADIENT_ACCUMULATION_STEPS=$([ "$SMOKE" = 1 ] && echo 1 || echo $((128 / NGPU)))
    bash "$SN_REPO/streaming-vlm/tools/sft_stage_1.sh" ) 2>&1 | tee "$RD/logs/sft.log"
  SFT=$(last_ckpt "$RD/ckpt/sft" "$RD/logs/.sft_start")
  [ -n "$SFT" ] || { echo "SFT ended without a checkpoint, see $RD/logs/sft.log"; exit 1; }
  echo "$SFT" > "$RD/sft_checkpoint.txt"
fi
SFT=$(cat "$RD/sft_checkpoint.txt"); echo "SFT checkpoint: $SFT"

echo "== 6. DPO / MWPA (their tools/dpo.sh)"
if [ ! -f "$RD/dpo_checkpoint.txt" ]; then
  touch "$RD/logs/.dpo_start"
  ( train_env
    export TRAIN_DATASET_NAMES=dpo_train.jsonl PRETRAINED_MODEL_NAME_OR_PATH="$SFT" REF_MODEL_NAME_OR_PATH="$SFT" \
      OUTPUT_DIR="$RD/ckpt/dpo" LEARNING_RATE=1e-6 BETA=0.1 LENGTH_NORM=True INCLUDE_PREFIX_VIDEO=True
    bash "$SN_REPO/streaming-vlm/tools/dpo.sh" ) 2>&1 | tee "$RD/logs/dpo.log"
  DPO=$(last_ckpt "$RD/ckpt/dpo" "$RD/logs/.dpo_start")
  [ -n "$DPO" ] || { echo "DPO ended without a checkpoint, see $RD/logs/dpo.log"; exit 1; }
  echo "$DPO" > "$RD/dpo_checkpoint.txt"
fi
DPO=$(cat "$RD/dpo_checkpoint.txt"); echo "DPO checkpoint (final model): $DPO"

echo "== 7. test: inference on the 45 test games + SoccerNarrate-Eval"
MODEL_PATH="$DPO" MODEL_NAME=SoccerNarrate-7B-retrain GAMES=eval RUN_DIR="$RD/test45" SMOKE="$SMOKE" \
  bash paper/server/infer_and_eval.sh
ROWS=()
PRE="$WORK/test45_pretrained/official_eval/SoccerNarrate-7B/sliding_window_event_mentions_summary.json"
[ -f "$PRE" ] && ROWS+=(--summary "$PRE" --name "SoccerNarrate-7B released weights (code 1)")
if [ "$EVAL_SFT" = 1 ]; then
  MODEL_PATH="$SFT" MODEL_NAME=SoccerNarrate-7B-SFT-retrain GAMES=eval RUN_DIR="$RD/test45_sft" SMOKE="$SMOKE" \
    bash paper/server/infer_and_eval.sh
  ROWS+=(--summary "$RD/test45_sft/official_eval/SoccerNarrate-7B-SFT-retrain/sliding_window_event_mentions_summary.json"
         --name "retrained SFT only (train 347 games)")
fi
ROWS+=(--summary "$RD/test45/official_eval/SoccerNarrate-7B-retrain/sliding_window_event_mentions_summary.json"
       --name "retrained SFT + DPO (train 347 games)")
if [ "$EVAL_VAL" = 1 ]; then
  MODEL_PATH="$DPO" MODEL_NAME=SoccerNarrate-7B-retrain GAMES="$REPO_DIR/paper/sn_common/lists/split3_val45.txt" \
    RUN_DIR="$RD/val45" SMOKE="$SMOKE" bash paper/server/infer_and_eval.sh
  echo "(val metrics: $RD/val45/metrics.md; not in the test table)"
fi
"$PY" paper/server/paper_table.py "${ROWS[@]}" --out "$RD"
[ "$SMOKE" = 1 ] && echo "(smoke test: a few training steps and 2 x 5 min of test; only the pipeline is checked)"
echo "DONE: $RD"
