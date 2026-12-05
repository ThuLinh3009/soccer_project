#!/usr/bin/env bash
# Start the yes flow in the background (tmux), N processes on the GPU, resumable (v8.7).
#   bash scripts/vm_run_yes.sh CONFIG GAMES SHARDS [extra run_yes.py arguments]
#   bash scripts/vm_run_yes.sh r0 eval 6                      the 45 eval games, original model, 6 processes
#   bash scripts/vm_run_yes.sh c1 eval 6                      the same with the roster (C1)
#   bash scripts/vm_run_yes.sh r0 eval 1 --subset 2 --duration 300     test: 2 games, 5 min per half
# Watch:   tmux ls ; tmux attach -t yes_r0_0 (Ctrl-b d to leave) ; tail -f $WORK/logs/yes_r0_shard0.log
# Stop:    tmux kill-session -t yes_r0_0   (restart the same command later: finished halves are skipped)
# After each half the .vtt and the manifest are copied to $REMOTE/yes_runs/<config>/ (Google Drive).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/vm_env.sh
CONFIG=${1:?config: r0 | c1 | c1_num | c1_list}
GAMES=${2:-eval}
SHARDS=${3:-1}
shift $(( $# < 3 ? $# : 3 ))
EXTRA="$*"
mkdir -p "$WORK/logs" "$WORK/yes_runs"
SYNC="rclone copyto {final} $REMOTE/yes_runs/{config}/{rel} && rclone copy {manifest} $REMOTE/yes_runs/{config}/"
for k in $(seq 0 $((SHARDS - 1))); do
  NAME="yes_${CONFIG}_${k}"
  if tmux has-session -t "$NAME" 2>/dev/null; then echo "$NAME already running"; continue; fi
  tmux new-session -d -s "$NAME" "source '$VENV/bin/activate'; cd '$PWD'; export HF_HOME='$HF_HOME' HF_HUB_OFFLINE=1; \
python -m yes_flow.run_yes --sn_repo '$SN_REPO' --model_path '$MODEL' --video_root '$DATA' --games '$GAMES' \
--config '$CONFIG' --out_root '$WORK/yes_runs' --num_shards $SHARDS --shard_id $k --sync \"$SYNC\" $EXTRA \
2>&1 | tee -a '$WORK/logs/yes_${CONFIG}_shard${k}.log'; echo 'finished (Enter to close)'; read"
  echo "started $NAME"
  sleep 20  # stagger the model loads (RAM / disk)
done
tmux ls
