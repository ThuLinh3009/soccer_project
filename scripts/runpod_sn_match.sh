#!/usr/bin/env bash
# (v8.46, v8.47) A SoccerNet TEST game with labels, live and without look-ahead, on RunPod (L40S): the same chain as the
# Brazil - Norway fill test (scripts/runpod_fill_run.sh), only the paths of the game change.
#   1. YES  SoccerNarrate-7B on the 720p video of both halves (scripts/fpt_yes_run.sh, GPU, ~80 min for 98 min of
#           video on an L40S; a half already done is kept, a half stopped in the middle goes on)
#   2. NO   openai/gpt-4o-mini through OpenRouter, pre-kickoff data only (line-up, coaches, referee, stadium,
#           form / head to head / table before the match day from football-data, and (v8.47) prekickoff/facts.csv:
#           Wikipedia pages as they were BEFORE the match day, crawler/prekickoff_club.py)
#   3. voice google/gemini-3.8-flash-tts through OpenRouter -> video with commentary
# The labels never go to the pod: the scoring (Labels-v2 of the game) is done on the PC afterwards.
# (v8.47) Everything runs FROM SCRATCH on the pod: new folders yes_v8.47/ and fill_v8.47/ (nothing of an older run,
# nothing of Modal is read: no .vtt, no NO pool, no voice clip); the run stops if one of them is not empty, unless
# RESUME=1 (to go on after a stop: a half of SoccerNarrate stopped in the middle goes on from where it was).
#
# Default game: england_epl/2015-2016/2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea (in SoccerNarrate's 45 held-out
# test games, never used to tune anything).
#
# On the PC first (repo root):
#   python -m crawler.soccernet_adapter --game "england_epl/2015-2016/$GAME" \
#       --labels_dir "../video_test/england_epl/2015-2016/$GAME" --video_dir "../video_test/england_epl/2015-2016/$GAME" \
#       --out_dir "../video_test/metadata/$GAME"
#   python -m crawler.prekickoff_club --metadata "../video_test/metadata/$GAME"      (v8.47, ~15 min: Wikipedia)
#   then copy to the pod (runpodctl send, or scp -P <port> -r ... root@<ip>:/workspace/data/...):
#       ../video_test/england_epl/2015-2016/$GAME/{1,2}_720p.mkv  ->  $DATA/video/$GAME/
#       ../video_test/metadata/$GAME/                             ->  $DATA/metadata/$GAME/
#   (only the videos and the metadata: NOT Labels-v2.json / Labels-caption.json)
#
# On the pod:
#   tmux new -s sn
#   cd /workspace/soccer_project && git pull
#   read -s OPENROUTER_API_KEY; export OPENROUTER_API_KEY
#   DATA=/workspace/data bash scripts/runpod_sn_match.sh                         # whole game
#   HALVES=1 TTS_START=10:00 TTS_END=15:00 DATA=/workspace/data bash scripts/runpod_sn_match.sh   # cheap first look
# Every option of scripts/runpod_fill_run.sh works (NO_LLM, TTS, VOICE_YES, OVERWRITE, SMALL, (v8.48) VIDEO=0 ...).
#
# Back on the PC: copy $DATA/output/fill_v8.47/fill_output.tgz (and the videos you want), unpack to
# <out>/<GAME>, then every score of YES and NO with the labels, one command (v8.47):
#   python -m evaluation.eval_sn_match --metadata "../video_test/metadata/$GAME" \
#       --labels_dir "../video_test/england_epl/2015-2016/$GAME" --fill "<out>/$GAME" --label v8.47
#   -> <out>/$GAME/eval/BAO_CAO.md
set -euo pipefail
cd "$(dirname "$0")/.."
export DATA=${DATA:-/workspace/data}
export GAME=${GAME:-"2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea"}
export VIDEO_DIR=${VIDEO_DIR:-$DATA/video/$GAME}
export META=${META:-$DATA/metadata/$GAME}
export YES_DIR=${YES_DIR:-$DATA/output/yes_v8.47/$GAME}
export OUT=${OUT:-$DATA/output/fill_v8.47/$GAME}
if [ "${RESUME:-0}" != 1 ]; then
  for d in "$YES_DIR" "$OUT"; do
    if [ -d "$d" ] && [ -n "$(ls -A "$d" 2>/dev/null)" ]; then
      echo "STOP: $d is not empty. A run from scratch needs empty folders: RESUME=1 to go on with it, or remove it"
      exit 1
    fi
  done
fi
for f in Labels-v2.json Labels-caption.json; do
  if [ -f "$META/$f" ] || [ -f "$VIDEO_DIR/$f" ]; then
    echo "STOP: $f is on the pod ($META or $VIDEO_DIR): the labels are the answer, score on the PC only"; exit 1
  fi
done
[ -f "$META/half_lengths.txt" ] && echo "half lengths (from the videos): $(cat "$META/half_lengths.txt") s"
if [ -f "$META/prekickoff/facts.csv" ]; then
  echo "pre-kickoff facts (Wikipedia before the match day): $(($(wc -l < "$META/prekickoff/facts.csv") - 1))"
else
  echo "WARNING: no $META/prekickoff/facts.csv (crawler/prekickoff_club.py on the PC): the NO flow has fewer facts"
fi
echo "== SoccerNet game $GAME"
exec bash scripts/runpod_fill_run.sh
