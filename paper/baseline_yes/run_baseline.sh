#!/usr/bin/env bash
# Yes flow only, exactly as SoccerNarrate published it (v8.10): their baseline_infer.py, their defaults, unchanged.
#   bash paper/baseline_yes/run_baseline.sh RUN GAMES SUBSET PROCS
#   bash paper/baseline_yes/run_baseline.sh test eval 2 1      test: 2 eval games, 5 min per half (DURATION=300)
#   bash paper/baseline_yes/run_baseline.sh full eval 0 8      full: the 45 eval games (90 halves), 8 processes
# Their script is started through paper/baseline_yes/sn_compat.py (transformers compatibility fix, their code
# unchanged). Only added around their script: the list of games (prepare_split.py), N processes in tmux (their own
# --num_shards / --shard_id), --quiet (no per-second print: same results), PYTHONBREAKPOINT=0 (their inference.py has
# breakpoint() calls in error branches), clean-up of halves cut by a crash (status.py --clean), a copy to Drive every
# 10 min of the files untouched for 5 min (finished halves).
# Watch:  tmux ls ; python paper/baseline_yes/status.py ... (printed below) ; tail -f $WORK/paper_runs/RUN/logs/*.log
# Resume: run the same command again (finished halves are skipped).
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO_DIR="$PWD"
source scripts/vm_env.sh
source "$VENV/bin/activate"
RUN=${1:-test}
GAMES=${2:-eval}
SUBSET=${3:-2}
PROCS=${4:-1}
if [ "$RUN" = "test" ]; then DURATION=${DURATION:-300}; else DURATION=${DURATION:-6000}; fi
BASE="$WORK/paper_runs/$RUN"
OUT="$BASE/SoccerNarrate-7B"          # the model folder name: SoccerNarrate-Eval names its results after it
SPLIT="$BASE/split"
mkdir -p "$BASE/logs" "$OUT"

LAUNCHER=${LAUNCHER:-tmux}   # tmux (VM) | nohup (Colab: background processes of the session, PIDs in $BASE/pids.txt)
if tmux ls 2>/dev/null | grep -q "^snb_${RUN}_"; then
  echo "run '$RUN' is still going (tmux ls): stop it first (tmux kill-session -t snb_${RUN}_0 ...) or just watch it"
  exit 1
fi
ALIVE=0
for p in $(cat "$BASE/pids.txt" 2>/dev/null); do kill -0 "$p" 2>/dev/null && ALIVE=1; done
if [ "$ALIVE" = 1 ]; then
  echo "run '$RUN' is still going (PIDs in $BASE/pids.txt): stop it first (kill \$(cat $BASE/pids.txt)) or just watch it"
  exit 1
fi
python paper/baseline_yes/prepare_split.py --games "$GAMES" --subset "$SUBSET" --video_root "$DATA" --out "$SPLIT"
STATUS="python paper/baseline_yes/status.py --split '$SPLIT' --video_root '$DATA' --output_root '$OUT' --duration $DURATION --procs $PROCS"
eval "$STATUS --clean"
echo "$STATUS" > "$BASE/status_command.txt"

rm -f "$BASE/pids.txt"
for k in $(seq 0 $((PROCS - 1))); do
  CMD="cd '$SN_REPO'; source '$VENV/bin/activate'; export PYTHONBREAKPOINT=0 HF_HOME='$HF_HOME' HF_HUB_OFFLINE=1; \
python '$REPO_DIR/paper/baseline_yes/sn_compat.py' streaming-vlm/streaming_vlm/inference/baseline_infer.py \
--model_path '$MODEL' --annos_root '$SPLIT' \
--video_root '$DATA' --output_root '$OUT' --duration $DURATION --num_shards $PROCS --shard_id $k --quiet"
  if [ "$LAUNCHER" = "nohup" ]; then
    nohup bash -c "$CMD" >> "$BASE/logs/shard${k}.log" 2>&1 &
    echo $! >> "$BASE/pids.txt"
    echo "started shard $k (PID $!), log $BASE/logs/shard${k}.log"
  else
    tmux new-session -d -s "snb_${RUN}_${k}" "$CMD 2>&1 | tee -a '$BASE/logs/shard${k}.log'; echo 'finished (Enter to close)'; read"
    echo "started snb_${RUN}_${k}"
  fi
  if [ "$k" -lt $((PROCS - 1)) ]; then sleep 20; fi  # stagger the model loads
done
if [ "$LAUNCHER" = "tmux" ] && command -v rclone >/dev/null; then
  tmux has-session -t "snb_${RUN}_sync" 2>/dev/null || tmux new-session -d -s "snb_${RUN}_sync" \
    "while true; do rclone copy '$OUT' '$REMOTE/paper_runs/$RUN/SoccerNarrate-7B' --min-age 5m >/dev/null 2>&1; \
rclone copy '$BASE/logs' '$REMOTE/paper_runs/$RUN/logs' >/dev/null 2>&1; sleep 600; done"
  tmux ls
fi
if [ "$LAUNCHER" = "nohup" ]; then
  # an import / environment error kills the process in the first seconds: check, and show the log if so
  sleep ${CHECK_AFTER:-90}
  DEAD=0
  k=0
  for p in $(cat "$BASE/pids.txt"); do
    if ! kill -0 "$p" 2>/dev/null; then
      DEAD=1
      echo "=== shard $k (PID $p) STOPPED. Last lines of $BASE/logs/shard${k}.log:"
      tail -n 30 "$BASE/logs/shard${k}.log"
    fi
    k=$((k + 1))
  done
  if [ "$DEAD" = 1 ]; then echo "ERROR: a process stopped right after starting (see the log above)"; exit 2; fi
  echo "all $PROCS processes running after ${CHECK_AFTER:-90} s:"
  tail -n 2 "$BASE"/logs/shard*.log
fi
echo "progress:  $(cat "$BASE/status_command.txt")"
echo "when all halves are finished:  bash paper/baseline_yes/run_eval.sh $RUN"
