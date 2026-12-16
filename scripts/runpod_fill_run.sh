#!/usr/bin/env bash
# YES + NO "fill" test (v8.38) on RunPod (L40S): SoccerNarrate-7B (the paper-test yes flow) -> its event lines and
# its background sentences that are not wrong; the no flow (gpt-4o-mini, pre-kickoff data) in the silences and in
# place of the wrong background -> voice (v8.44 default: OpenRouter google/gemini-3.8-flash-tts; TTS=openai:
# gpt-4o-mini-tts) -> video with commentary. pipeline/test_pipeline_fill.py.
#
#   tmux new -s fill                                  # always in tmux: a lost SSH does not stop the run
#   cd /workspace/soccer_project && git pull
#   read -s OPENROUTER_API_KEY; export OPENROUTER_API_KEY   # paste the key (not shown, never written to a file);
#                                                     # (v8.45) one key: gpt-4o-mini writes, gemini TTS reads
#   (NO_LLM=openai or TTS=openai only: read -s OPENAI_API_KEY; export OPENAI_API_KEY)
#   DATA=/workspace/data bash scripts/runpod_fill_run.sh
#
# Needs on the pod (copy with scp / runpodctl from the PC):
#   $VIDEO_DIR/1_720p.mp4, 2_720p.mp4       the two halves (already there from the v8.37 run; (v8.46) .mkv too)
#   $META/lineups.csv, match_info.csv ...   video_test/metadata/<match> of the PC (pre-kickoff files are read; the
#                                           post-match ones only by the leak check of the no flow)
# The yes flow: $YES_DIR/{1,2}_720p.vtt of the v8.37 L40S run are reused; if they are not there, scripts/
# fpt_yes_run.sh runs SoccerNarrate on the GPU first (~0.8 s per video second on an L40S: ~90 min for the match).
#
# Options (environment):
#   NO_LLM=openrouter|openai|template  (v8.45: openrouter by default = openai/gpt-4o-mini through OpenRouter)
#                            FILL_LLM=1 (gpt-4o-mini also writes the FILL lines, most of the lines)
#   TTS=openrouter|openai|fake|none  (v8.44: openrouter by default, OPENROUTER_API_KEY; TTS_MODEL=... another
#                            OpenRouter TTS model)   HALVES="1 2"   DURATION=0 (first N s of each half)
#   TTS_START=10:00 TTS_END=15:00 (voice of one part only, with HALVES=1: a cheap first look)
#   SMALL=1                  also a lighter copy of the match video (H.264 CRF 28: ~3x smaller to download)
#   ORIGINAL_VOLUME=0        (v8.50) volume of the broadcast sound under the AI voice; 0 = off (default), because
#                            it has the real commentator. 0.25 = the old mix (crowd + real commentator, quieter)
#   VIDEO=0                  (v8.48) no video with commentary: the voice clips and audio_timeline.json are still made
#                            (every metric is computed from them), only the ffmpeg mux into mp4 is left out
#   VOICE_YES= VOICE_NO=     voices; empty = the engine's: Puck (openrouter Gemini; also Fenrir, Charon, Orus ...)
#                            or ash (openai), one voice for every line (v8.41)
#   NO_STYLE=yes|presenter   (v8.41) the no lines said in the style of the yes lines (default) or as a presenter
#   MAX_LATE=20 MAX_GAP=15   (v8.41) no line more than 20 s late; silences of the real audio over 15 s get more lines
#   OVERWRITE=1              write the no-flow pool again (e.g. after a change of NO_LLM; a pool written by
#                            gpt-4o-mini through OpenAI is the same model: it can be kept)
# Cost (whole match, estimate): gpt-4o-mini ~1500 lines < 0.5 USD; voice ~100 min of speech: gemini-3.8-flash-tts
# through OpenRouter ~1.2-1.5 USD, gpt-4o-mini-tts ~1.5-2 USD. The voice clips are kept: running again costs nothing for the lines already spoken.
# Output: $OUT/video/match_commentary.mp4 (+ 1_/2_commentary.mp4), $OUT/summary.md, timeline/, background_live.csv,
#         and $OUT/../fill_output.tgz (everything but the clips and the videos) to copy back.
set -euo pipefail
cd "$(dirname "$0")/.."
export DATA=${DATA:-/workspace/data}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$DATA/uv/python} UV_CACHE_DIR=${UV_CACHE_DIR:-$DATA/uv/cache}
GAME=${GAME:-"2026-07-05 - Brazil 1 - 2 Norway"}
VIDEO_DIR=${VIDEO_DIR:-$DATA/video/$GAME}
# old Brazil - Norway folder name; (v8.46) only for that game, and not when the game has .mkv videos
if [ "$GAME" = "2026-07-05 - Brazil 1 - 2 Norway" ] && [ ! -f "$VIDEO_DIR/1_720p.mp4" ] && [ ! -f "$VIDEO_DIR/1_720p.mkv" ] \
   && [ -f "$DATA/video/bra_nor/1_720p.mp4" ]; then VIDEO_DIR=$DATA/video/bra_nor; fi
META=${META:-$DATA/metadata/$GAME}
YES_DIR=${YES_DIR:-$DATA/output/yes_v8.37/$GAME}
OUT=${OUT:-$DATA/output/fill_v8.38/$GAME}
NO_LLM=${NO_LLM:-openrouter}
FILL_LLM=${FILL_LLM:-1}
TTS=${TTS:-openrouter}
VOICE_YES=${VOICE_YES:-}
VOICE_NO=${VOICE_NO:-}
TTS_MODEL=${TTS_MODEL:-}
NO_STYLE=${NO_STYLE:-yes}
MAX_LATE=${MAX_LATE:-20}
MAX_GAP=${MAX_GAP:-15}
HALVES=${HALVES:-"1 2"}
DURATION=${DURATION:-0}
VENV=${NO_VENV:-$DATA/envs/no-tts}
SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
mkdir -p "$OUT"

echo "== 1. inputs"
for h in $HALVES; do  # (v8.46) .mp4 or .mkv (SoccerNet games)
  [ -f "$VIDEO_DIR/${h}_720p.mp4" ] || [ -f "$VIDEO_DIR/${h}_720p.mkv" ] || { echo "STOP: no $VIDEO_DIR/${h}_720p.mp4 / .mkv (VIDEO_DIR=...)"; exit 1; }
done
[ -f "$META/lineups.csv" ] || { echo "STOP: no $META/lineups.csv: copy video_test/metadata/$GAME from the PC (META=...)"; exit 1; }
if [ "$NO_LLM" = openai ] || [ "$TTS" = openai ]; then
  [ -n "${OPENAI_API_KEY:-}" ] || { echo "STOP: no OPENAI_API_KEY: read -s OPENAI_API_KEY; export OPENAI_API_KEY"; exit 1; }
fi
if [ "$NO_LLM" = openrouter ] || [ "$TTS" = openrouter ]; then
  [ -n "${OPENROUTER_API_KEY:-}" ] || { echo "STOP: no OPENROUTER_API_KEY: read -s OPENROUTER_API_KEY; export OPENROUTER_API_KEY"; exit 1; }
fi
echo "video $VIDEO_DIR | metadata $META | out $OUT | no flow $NO_LLM (fill $FILL_LLM) | voice $TTS ${TTS_MODEL:-(default model)} (${VOICE_YES:-default} / ${VOICE_NO:-default}, no style $NO_STYLE)"

echo "== 2. yes flow (SoccerNarrate .vtt)"
need=0
for h in $HALVES; do [ -f "$YES_DIR/${h}_720p.vtt" ] || need=1; done
if [ "$need" = 1 ]; then
  echo "no .vtt in $YES_DIR: SoccerNarrate runs now (scripts/fpt_yes_run.sh, GPU)"
  OUT="$YES_DIR" VIDEO_DIR="$VIDEO_DIR" DURATION="$DURATION" HALVES="$HALVES" bash scripts/fpt_yes_run.sh
else
  echo "reused: $(ls "$YES_DIR"/*_720p.vtt | tr '\n' ' ')"
fi

echo "== 3. system packages + Python env of the no flow and the voice ($VENV)"
command -v ffmpeg >/dev/null || { $SUDO apt-get update -qq; $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg >/dev/null; }
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
PY="$VENV/bin/python"
if ! "$PY" -c "import numpy, SoccerNet" 2>/dev/null; then
  rm -rf "$VENV"
  uv venv -q "$VENV" --python 3.12 --seed
  uv pip install -q --python "$PY" numpy tqdm SoccerNet
fi
"$PY" -c "import numpy, SoccerNet; print('env OK')"

echo "== 4. pipeline"
ARGS=(--metadata "$META" --yes_vtt_dir "$YES_DIR" --out "$OUT" --no_llm "$NO_LLM"
      --tts "$TTS" --python "$PY" --halves $HALVES --duration "$DURATION"
      --no_style "$NO_STYLE" --max_late "$MAX_LATE" --max_gap "$MAX_GAP")
[ "${VIDEO:-1}" = 1 ] && ARGS+=(--video_dir "$VIDEO_DIR")  # (v8.48) VIDEO=0: no mp4
ARGS+=(--original_volume "${ORIGINAL_VOLUME:-0}")          # (v8.50) no broadcast commentator under the voice
[ -n "$VOICE_YES" ] && ARGS+=(--voice_yes "$VOICE_YES")
[ -n "$VOICE_NO" ] && ARGS+=(--voice_no "$VOICE_NO")
[ -n "$TTS_MODEL" ] && ARGS+=(--tts_model "$TTS_MODEL")
[ "$FILL_LLM" = 1 ] && [ "$NO_LLM" != template ] && ARGS+=(--fill_llm)
{ [ "$NO_LLM" = openai ] || [ "$NO_LLM" = openrouter ]; } && ARGS+=(--no_extra "--min_llm_share 0.6")
[ -n "${TTS_START:-}" ] && ARGS+=(--tts_start "$TTS_START")
[ -n "${TTS_END:-}" ] && ARGS+=(--tts_end "$TTS_END")
[ "${OVERWRITE:-0}" = 1 ] && ARGS+=(--overwrite)
PYTHONIOENCODING=utf-8 "$PY" -m pipeline.test_pipeline_fill "${ARGS[@]}" 2>&1 | tee "$OUT/run.log"

echo "== 5. output $OUT"
cat "$OUT/summary.md"
if [ "${SMALL:-0}" = 1 ] && [ -f "$OUT/video/match_commentary.mp4" ]; then
  echo "lighter copy (CPU encode, 15-40 min)"
  ffmpeg -y -loglevel error -i "$OUT/video/match_commentary.mp4" -c:v libx264 -preset veryfast -crf 28 -c:a aac \
    -b:a 128k "$OUT/video/match_commentary_small.mp4"
fi
ls -la "$OUT/video/"*.mp4 2>/dev/null || true
( cd "$OUT" && tar czf ../fill_output.tgz --exclude=video/clips --exclude='*.mp4' --exclude='*.wav' . )
echo "packed: $(dirname "$OUT")/fill_output.tgz"
echo "DONE"
