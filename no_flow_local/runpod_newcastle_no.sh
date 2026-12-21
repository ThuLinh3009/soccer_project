#!/usr/bin/env bash
# (v8.52) RunPod L40S: the NO flow ALONE for Newcastle Utd 2-2 Chelsea, with LOCAL models, to test it before the
# whole YES + NO run (no_flow_local/runpod_newcastle.sh). No SoccerNarrate, no .vtt, no labels, no API key:
#   1. NO    Qwen/Qwen3-4B-Instruct-2507 (vLLM) writes the commentary from the pre-kickoff data, then stops
#   2. voice Qwen3-TTS 1.7B CustomVoice (Ryan) speaks it -> one audio track per half (+ .m4a to listen to)
#   3. video the voice on the 720p halves (VIDEO=0: audio only, the videos are then not needed)
#   -> /workspace/data/output/no_local_v8.52/<game>/: NO_ONLY.md (what to check), LOCAL.md (speed),
#      no/<game>/commentary_timeline.txt (the text), video/*_demo.m4a or *_commentary.m4a (the voice), ../local_output.tgz
# The run stops if its folder is not empty, unless RESUME=1 (goes on: the text and the clips already made are kept).
#
# On the PC first (NOT Labels-v2.json / Labels-caption.json):
#   G="2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea"
#   scp -P <port> -r "video_test/metadata/$G" root@<ip>:"/workspace/data/metadata/"
#   scp -P <port> "video_test/england_epl/2015-2016/$G/"{1,2}_720p.mkv root@<ip>:"/workspace/data/video/$G/"   # VIDEO=1
#
# On the pod (~40 GB free on /workspace: 2 envs, Qwen3-4B ~8 GB, Qwen3-TTS ~4.5 GB):
#   tmux new -s no
#   cd /workspace/soccer_project && git pull
#   bash no_flow_local/runpod_newcastle_no.sh                       # first 10 min of half 1 (default here)
#   HALVES="1 2" DURATION=0 bash no_flow_local/runpod_newcastle_no.sh   # whole match
#   VIDEO=0 bash no_flow_local/runpod_newcastle_no.sh               # audio only
#   RESUME=1 bash no_flow_local/runpod_newcastle_no.sh              # after a stop
# Every option of no_flow_local/run_local.sh works (VOICE=Aiden, WPS=2.8, OVERWRITE=1, HALF_LENGTHS=2760,2880 ...).
#
# Back on the PC: scp the .tgz (text, reports, .m4a) and listen:
#   scp -P <port> root@<ip>:/workspace/data/output/no_local_v8.52/local_output.tgz .
set -euo pipefail
cd "$(dirname "$0")/.."
export DATA=${DATA:-/workspace/data}
export GAME=${GAME:-"2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea"}
export OUT=${OUT:-$DATA/output/no_local_v8.52/$GAME}
export NO_ONLY=1
export HALVES=${HALVES:-1}
export DURATION=${DURATION:-600}
if [ "${RESUME:-0}" != 1 ] && [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
  echo "STOP: $OUT is not empty. A run from scratch needs an empty folder: RESUME=1 to go on with it, or remove it"
  exit 1
fi
export VLLM_ARGS=${VLLM_ARGS:-"--gpu-memory-utilization 0.85 --max-model-len 8192"}
export TTS_BATCH=${TTS_BATCH:-16}
echo "== RunPod, NO flow alone, local models, game $GAME, halves $HALVES, duration $DURATION"
exec bash no_flow_local/run_local.sh
