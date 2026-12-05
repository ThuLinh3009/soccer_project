#!/usr/bin/env bash
# Results of a baseline run (v8.8):
#   1. summary: statistics + what the model said around the goals (no judge needed)
#   2. our quick scores: player names vs the roster (with the real commentators as reference) and event mentions vs
#      Labels-v2 (yes_flow/evaluate.py; not the official metric)
#   3. the official SoccerNarrate-Eval (their eval/llm_as_a_judge/soccernet_vtt_event_mentions.py), only when a
#      Qwen3-235B-A22B-Instruct-2507 endpoint is set: QWEN_API_URL (OpenAI-compatible chat URL), QWEN_API_KEY, QWEN_MODEL.
#      DRY=1: their script without judge calls (checks the inputs only)
#   bash paper/baseline_yes/run_eval.sh test
#   QWEN_API_URL=... QWEN_API_KEY=... bash paper/baseline_yes/run_eval.sh full
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/vm_env.sh
source "$VENV/bin/activate"
export PYTHONIOENCODING=utf-8
RUN=${1:-test}
BASE="$WORK/paper_runs/$RUN"
OUT="$BASE/SoccerNarrate-7B"
SPLIT="$BASE/split"
eval "$(cat "$BASE/status_command.txt")"

echo "== 1. summary"
python paper/baseline_yes/summarize.py --split "$SPLIT" --output_root "$OUT" --labels_root "$DATA" --out "$BASE/summary"

echo "== 2. names and event mentions (yes_flow/evaluate.py)"
ASR="$WORK/snd/sft/soccernet_test_with_seeks.jsonl"
[ -f "$ASR" ] || python -c "from huggingface_hub import hf_hub_download; hf_hub_download('JiaZihan1/SoccerNarrate-Data', \
'sft/soccernet_test_with_seeks.jsonl', repo_type='dataset', local_dir='$WORK/snd')"
python -m yes_flow.evaluate --runs_root "$BASE" --configs SoccerNarrate-7B --labels_root "$DATA" \
  --games "$SPLIT/games.txt" --asr_jsonl "$ASR" --out "$BASE/proxy_eval"

echo "== 3. SoccerNarrate-Eval (official)"
if [ -n "${QWEN_API_URL:-}" ] || [ "${DRY:-0}" = "1" ]; then
  (cd "$SN_REPO" && python eval/llm_as_a_judge/soccernet_vtt_event_mentions.py --infer-root "$OUT" \
    --labels-root "$DATA" --window-seconds 30 --stride-seconds 15 --delta-seconds 15 --num-workers 64 \
    --out-dir "$BASE/official_eval" $([ "${DRY:-0}" = "1" ] && echo --dry-run)) | tee "$BASE/logs/official_eval.log"
else
  echo "skipped: set QWEN_API_URL / QWEN_API_KEY / QWEN_MODEL (a Qwen3-235B-A22B-Instruct-2507 endpoint), or DRY=1"
fi
rclone copy "$BASE" "$REMOTE/paper_runs/$RUN" --exclude "split/**" >/dev/null 2>&1 && echo "copied to $REMOTE/paper_runs/$RUN"
