#!/usr/bin/env bash
# (v8.51) RunPod L40S: Newcastle Utd 2-2 Chelsea (SoccerNet test game, labels on the PC only), YES + NO with LOCAL
# models, EVERYTHING FROM SCRATCH, one model on the GPU at a time:
#   1. YES   SoccerNarrate-7B on the two 720p halves (scripts/fpt_yes_run.sh, ~80 min on an L40S) -> yes_local_v8.51/
#   2. NO    Qwen/Qwen3-4B-Instruct-2507 (vLLM) writes the no-flow pool from the pre-kickoff data, then stops
#   3. voice Qwen3-TTS 1.7B CustomVoice (Ryan) -> video with commentary                  -> fill_local_v8.51/
# No API key. Nothing of an older run is read (no .vtt, no NO pool, no voice clip): the run stops if one of its two
# folders is not empty, unless RESUME=1 (to go on after a stop: a half of SoccerNarrate stopped in the middle goes on,
# the pool and the clips already made are kept).
#
# On the PC first (only what the pod needs; NOT Labels-v2.json / Labels-caption.json):
#   G="2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea"
#   scp -P <port> "video_test/england_epl/2015-2016/$G/"{1,2}_720p.mkv root@<ip>:"/workspace/data/video/$G/"
#   scp -P <port> -r "video_test/metadata/$G" root@<ip>:"/workspace/data/metadata/"
#
# On the pod (L40S 48 GB; ~100 GB free on /workspace: 3 envs, SoccerNarrate 16.6 GB, Qwen3-4B ~8 GB, Qwen3-TTS ~4.5 GB):
#   tmux new -s local                                 # a lost SSH does not stop the run
#   cd /workspace/soccer_project && git pull
#   bash no_flow_local/runpod_newcastle.sh            # whole match
#   RESUME=1 bash no_flow_local/runpod_newcastle.sh   # after a stop: goes on
#   HALVES=1 DURATION=600 bash no_flow_local/runpod_newcastle.sh   # short test: first 10 min of half 1
# Every option of no_flow_local/run_local.sh works (VOICE=Aiden, WPS=2.8, VIDEO=0, SMALL=1, OVERWRITE=1 ...).
#
# Back on the PC: copy /workspace/data/output/fill_local_v8.51/local_output.tgz (+ video/match_commentary.mp4), unpack
# to video_test/output_local_v8.51/<G>, then every score with the labels (same report as the API run of v8.47):
#   python -m evaluation.eval_sn_match --metadata "../video_test/metadata/$G" \
#       --labels_dir "../video_test/england_epl/2015-2016/$G" --fill "../video_test/output_local_v8.51/$G" --label local-v8.51
set -euo pipefail
cd "$(dirname "$0")/.."
export DATA=${DATA:-/workspace/data}
export GAME=${GAME:-"2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea"}
export YES_DIR=${YES_DIR:-$DATA/output/yes_local_v8.51/$GAME}
export OUT=${OUT:-$DATA/output/fill_local_v8.51/$GAME}
export RUN_YES=1
if [ "${RESUME:-0}" != 1 ]; then
  for d in "$YES_DIR" "$OUT"; do
    if [ -d "$d" ] && [ -n "$(ls -A "$d" 2>/dev/null)" ]; then
      echo "STOP: $d is not empty. A run from scratch needs empty folders: RESUME=1 to go on with it, or remove it"
      exit 1
    fi
  done
fi
# L40S: room for a longer context and a bigger voice batch
export VLLM_ARGS=${VLLM_ARGS:-"--gpu-memory-utilization 0.85 --max-model-len 8192"}
export TTS_BATCH=${TTS_BATCH:-16}
echo "== RunPod, local models, from scratch, game $GAME"
exec bash no_flow_local/run_local.sh
