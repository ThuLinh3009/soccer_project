#!/usr/bin/env bash
# After the yes runs (v8.7): no-flow line pools, the live scheduler, the yes-flow scores. CPU only (+ OpenAI API
# if LLM=openai). Results are copied to $REMOTE/results/.
#   bash scripts/vm_run_rest.sh CONFIG GAMES SUBSET
#   bash scripts/vm_run_rest.sh c1 eval 0               all 45 eval games, scheduler on the c1 run
#   bash scripts/vm_run_rest.sh c1 eval 2               test: the same 2 games as run_yes.py --subset 2
#   LLM=openai bash scripts/vm_run_rest.sh c1 eval 0    no-flow lines rewritten by gpt-4o-mini (OPENAI_API_KEY in env)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/vm_env.sh
source "$VENV/bin/activate"
CONFIG=${1:-c1}
GAMES=${2:-eval}
SUBSET=${3:-0}
LLM=${LLM:-template}
export PYTHONIOENCODING=utf-8
mkdir -p "$WORK/logs"

echo "== 1. no-flow metadata from Labels-caption.json (pre-kickoff only; post-match files kept for the leak check)"
python -m crawler.soccernet_adapter --labels_root "$DATA" --video_root "$DATA" --games "$GAMES" --subset "$SUBSET" \
  --out "$WORK/no_meta"

echo "== 2. no-flow line pools (no events: the scheduler places them live), LLM=$LLM"
python -m yes_flow.games --list "$GAMES" --subset "$SUBSET" --out "$WORK/games_rest.txt" >/dev/null
while IFS= read -r g; do
  [ -z "$g" ] && continue
  league=$(echo "$g" | cut -d/ -f1); season=$(echo "$g" | cut -d/ -f2); match=$(echo "$g" | cut -d/ -f3-)
  d="$WORK/no_meta/${league}_${season}/$match"
  [ -f "$d/match_info.csv" ] || { echo "skip (no metadata): $g"; continue; }
  HL=$(cat "$d/half_lengths.txt" 2>/dev/null || echo 2760,2880)
  FILL=""; [ "$LLM" = "openai" ] && FILL="--fill_llm"
  python -m commentary.no_flow_v2 --metadata "$d" --no_events --live --llm "$LLM" --continuous --half_lengths "$HL" \
    --out_dir "$WORK/no_pool" $FILL > "$WORK/logs/no_pool_$(echo "$match" | tr ' /' '__').log" 2>&1 \
    && grep -h "LIVE leak check" "$WORK/logs/no_pool_$(echo "$match" | tr ' /' '__').log" | sed "s|^|$match: |" \
    || echo "FAILED: $g (see $WORK/logs)"
done < "$WORK/games_rest.txt"

echo "== 3. live scheduler (policies none / all / priority) on the $CONFIG run"
python -m voice.live_scheduler --runs_root "$WORK/yes_runs" --config "$CONFIG" --no_root "$WORK/no_pool" \
  --games "$GAMES" --subset "$SUBSET" --out "$WORK/sched_$CONFIG" | tee "$WORK/logs/sched_$CONFIG.log"

echo "== 4. yes-flow scores: names (r0 / c1, raw / checked, human reference) and events vs Labels-v2"
ASR="$WORK/snd/sft/soccernet_test_with_seeks.jsonl"
[ -f "$ASR" ] || python -c "from huggingface_hub import hf_hub_download; hf_hub_download('JiaZihan1/SoccerNarrate-Data', \
'sft/soccernet_test_with_seeks.jsonl', repo_type='dataset', local_dir='$WORK/snd')"
CFGS=$(ls -d "$WORK"/yes_runs/*/ 2>/dev/null | xargs -n1 basename | tr '\n' ' ')
python -m yes_flow.evaluate --runs_root "$WORK/yes_runs" --configs $CFGS --labels_root "$DATA" --games "$GAMES" \
  --subset "$SUBSET" --asr_jsonl "$ASR" --out "$WORK/yes_eval" | tee "$WORK/logs/yes_eval.log"

echo "== 5. copy results to $REMOTE/results"
rclone copy "$WORK/sched_$CONFIG" "$REMOTE/results/sched_$CONFIG"
rclone copy "$WORK/yes_eval" "$REMOTE/results/yes_eval"
rclone copy "$WORK/no_pool" "$REMOTE/results/no_pool"
rclone copy "$WORK/logs" "$REMOTE/results/logs"
echo "done"
