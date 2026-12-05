#!/usr/bin/env bash
# Copy games (videos + Labels-v2.json + Labels-caption.json) from Google Drive to the VM disk with rclone (v8.7).
#   bash scripts/vm_fetch_data.sh eval            the 45 SoccerNarrate eval games (~92 GB)
#   bash scripts/vm_fetch_data.sh eval 2          2 of them (test of the code)
#   bash scripts/vm_fetch_data.sh train           the 392 training games (~780 GB), e.g. in the background
#   bash scripts/vm_fetch_data.sh labels          only the label files of all games (small)
# Copies, never mounts: decord reads a video in many small pieces, far too slow over a network mount.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/vm_env.sh
source "$VENV/bin/activate"
LIST=${1:-eval}
SUBSET=${2:-0}
mkdir -p "$WORK/logs"
FILTER="$WORK/rclone_filter_${LIST}_${SUBSET}.txt"
if [ "$LIST" = "labels" ]; then
  printf -- "+ */*/*/Labels-v2.json\n+ */*/*/Labels-caption.json\n- *\n" > "$FILTER"
else
  python -m yes_flow.games --list "$LIST" --subset "$SUBSET" --out "$WORK/games_${LIST}_${SUBSET}.txt" >/dev/null
  # one rule per game folder; rclone glob: escape the characters [ ] { } * ? \ of folder names
  sed -e 's/[][{}*?\\]/\\&/g' -e 's|^|+ /|' -e 's|$|/**|' "$WORK/games_${LIST}_${SUBSET}.txt" > "$FILTER"
  echo "- *" >> "$FILTER"
fi
echo "$(grep -c '^+' "$FILTER") rules -> $DATA"
rclone copy "$REMOTE/SoccerNet" "$DATA" --filter-from "$FILTER" --transfers 8 --checkers 16 \
  --drive-chunk-size 128M --fast-list -P --log-file "$WORK/logs/rclone_${LIST}.log" --log-level NOTICE
if [ "$LIST" != "labels" ]; then  # what arrived: halves found, games without Labels-caption.json
  python -m yes_flow.games --list "$WORK/games_${LIST}_${SUBSET}.txt" --video_root "$DATA"
fi
