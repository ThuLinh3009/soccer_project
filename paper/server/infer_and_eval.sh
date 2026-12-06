#!/usr/bin/env bash
# Streaming inference of a SoccerNarrate checkpoint on a list of games, then SoccerNarrate-Eval (v8.17).
# Used by run_test45_pretrained.sh and run_retrain_split.sh; can also be run alone:
#   MODEL_PATH=/data/weights/SoccerNarrate-7B MODEL_NAME=SoccerNarrate-7B GAMES=eval RUN_DIR=/data/work/x \
#     bash paper/server/infer_and_eval.sh
# Inference = their README command (streaming-vlm/streaming_vlm/inference/baseline_infer.py, settings unchanged),
# split over NGPU x PROCS_PER_GPU processes with their own --num_shards / --shard_id. Output, as their script writes it:
#   $RUN_DIR/$MODEL_NAME/<league>_<season>/<match>/{1,2}_720p.vtt
# A half cut off (crash, reboot) is moved to $RUN_DIR/_incomplete/ and run again from 0 s; finished halves are kept:
# run the same command again after any stop. Then: summary (speaking time, words/min), the Qwen3 judge with the
# paper's settings (30 s windows, 15 s stride, delta 15 s), and the table of the paper in $RUN_DIR/metrics.md.
# SMOKE=1: first game only, 2 halves x 5 min (checks everything in about 10 minutes).
set -euo pipefail
cd "$(dirname "$0")/../.."
source paper/server/config.sh
: "${MODEL_PATH:?}" "${MODEL_NAME:?}" "${GAMES:?}" "${RUN_DIR:?}"
SMOKE=${SMOKE:-0}
ROUNDS=${ROUNDS:-3}
PY="$INFER_VENV/bin/python"
OUT="$RUN_DIR/$MODEL_NAME"
ANNOS="$RUN_DIR/annos_test"
mkdir -p "$RUN_DIR/logs"
TAG=""
if [ "$SMOKE" = 1 ]; then
  TAG=" (smoke test)"; SPLIT_ARGS="--subset 1"; INFER_ARGS="--max_jobs 2 --duration 300"; STATUS_ARGS="--max_jobs 2 --duration 300"; NPROC=1
else
  SPLIT_ARGS=""; INFER_ARGS="--quiet"; STATUS_ARGS="--duration 6000"; NPROC=$((NGPU * PROCS_PER_GPU))
fi

echo "== games: $GAMES$TAG -> $ANNOS"
"$PY" paper/baseline_yes/prepare_split.py --games "$GAMES" $SPLIT_ARGS --video_root "$VIDEO_ROOT" --out "$ANNOS"
status() { "$PY" paper/baseline_yes/status.py --split "$ANNOS" --video_root "$VIDEO_ROOT" --output_root "$OUT" \
             $STATUS_ARGS --procs "$NPROC" "$@"; }
halves_left() {  # status output -> halves unfinished + not started
  grep -m1 '^finished' <<<"$1" | sed -E 's/.*unfinished ([0-9]+) \| not started ([0-9]+).*/\1 \2/' | awk '{print $1 + $2}'; }

for round in $(seq 1 "$ROUNDS"); do
  st=$(status --clean); echo "$st"
  left=$(halves_left "$st")
  [ "$left" = 0 ] && break
  echo "== round $round: $left halves to run on $NPROC processes ($NGPU GPU x $PROCS_PER_GPU), model $MODEL_PATH"
  pids=()
  for i in $(seq 0 $((NPROC - 1))); do
    ( cd "$SN_REPO" && CUDA_VISIBLE_DEVICES=$((i % NGPU)) PYTHONBREAKPOINT=0 HF_HUB_OFFLINE=1 FPS_MAX_FRAMES=64 \
        PYTHONIOENCODING=utf-8 PYTHONPATH="$REPO_DIR/paper" \
        "$PY" "$REPO_DIR/paper/baseline_yes/sn_compat.py" streaming-vlm/streaming_vlm/inference/baseline_infer.py \
        --model_path "$MODEL_PATH" --annos_root "$ANNOS" --video_root "$VIDEO_ROOT" --output_root "$OUT" \
        --num_shards "$NPROC" --shard_id "$i" $INFER_ARGS 2>&1 | grep --line-buffered -v -i warn \
        >> "$RUN_DIR/logs/shard$i.log" ) &
    pids+=($!)
  done
  echo "   logs: $RUN_DIR/logs/shard*.log   progress: watch the .vtt count in $OUT"
  for p in "${pids[@]}"; do wait "$p" || echo "   a process ended with an error (see its log); it is run again"; done
done
st=$(status); echo "$st"
left=$(halves_left "$st")
[ "$left" = 0 ] || { echo "STOP: $left halves still not finished after $ROUNDS rounds, see $RUN_DIR/logs"; exit 1; }

echo "== summary (no judge) -> $RUN_DIR/summary"
"$PY" paper/baseline_yes/summarize.py --split "$ANNOS" --output_root "$OUT" --labels_root "$VIDEO_ROOT" \
  --out "$RUN_DIR/summary"

echo "== SoccerNarrate-Eval (Qwen3 judge) -> $RUN_DIR/official_eval"
# JUDGE_DRY_RUN=1 (tests of these scripts only): their --dry-run, no API call, dummy judgements
if [ "${JUDGE_DRY_RUN:-0}" = 1 ]; then DRY=--dry-run; else DRY=""; "$PY" paper/server/check_judge.py; fi
# (v8.24) A judge call that still fails after their 3 tries is left out of the metrics (their script prints
# [judge_error] and goes on). Their script keeps the judged windows in the .jsonl and only asks for the missing ones
# when run again, so it is run again until a run has no error (at most JUDGE_ROUNDS times).
SUMMARY="$RUN_DIR/official_eval/$MODEL_NAME/sliding_window_event_mentions_summary.json"
for jr in $(seq 1 "${JUDGE_ROUNDS:-4}"); do
  ( cd "$SN_REPO" && "$PY" eval/llm_as_a_judge/soccernet_vtt_event_mentions.py --infer-root "$OUT" \
      --labels-root "$VIDEO_ROOT" --window-seconds 30 --stride-seconds 15 --delta-seconds 15 \
      --num-workers "$JUDGE_WORKERS" --out-dir "$RUN_DIR/official_eval" $DRY ) 2>&1 | tee -a "$RUN_DIR/logs/judge.log" | tail -5
  errs=$("$PY" -c "import json,sys; c=json.load(open(sys.argv[1]))['config']; print(c['error_samples'])" "$SUMMARY")
  [ "$errs" = 0 ] && break
  echo "   judge round $jr: $errs windows not judged (API errors, see logs/judge.log); asking again for those only"
  sleep "${JUDGE_RETRY_WAIT:-60}"
done
"$PY" paper/server/paper_table.py --summary "$SUMMARY" \
  --name "$MODEL_NAME$TAG" --out "$RUN_DIR"
[ "$SMOKE" = 1 ] && echo "(smoke test: 5 min of 2 halves scored against the labels of the full halves, so the numbers are low; only the pipeline is checked)"
echo "DONE: $RUN_DIR"
