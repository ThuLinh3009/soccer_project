# Settings shared by the server scripts (v8.17). Every value can be changed by exporting it before the run, e.g.
#   export DATA=/mnt/nvme/data; bash paper/server/run_test45_pretrained.sh
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export DATA=${DATA:-/data}                                  # big disk: videos, weights, envs, results
export VIDEO_ROOT=${VIDEO_ROOT:-$DATA/SoccerNet}            # <league>/<season>/<match>/{1,2}_720p.mkv + Labels-v2.json
export ZIP_DIR=${ZIP_DIR:-$DATA/zips}                       # the zip files made by pack_drive_dataset.py (if used)
export SN_REPO=${SN_REPO:-$DATA/SoccerNarrate}              # their code
export SN_COMMIT=${SN_COMMIT:-8bba5f3}                      # the commit every run of this project uses
export INFER_VENV=${INFER_VENV:-$DATA/envs/sn-infer}
export TRAIN_VENV=${TRAIN_VENV:-$DATA/envs/sn-train}
export HF_HOME=${HF_HOME:-$DATA/hf}
export WEIGHTS_DIR=${WEIGHTS_DIR:-$DATA/weights}
export WORK=${WORK:-$DATA/work}
export NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l)}   # GPUs used
export PROCS_PER_GPU=${PROCS_PER_GPU:-1}                    # inference processes per GPU (more on very large GPUs)
export JUDGE_WORKERS=${JUDGE_WORKERS:-16}                   # parallel calls to the Qwen3 judge
# The judge (Qwen3-235B-A22B-Instruct-2507) through any OpenAI-compatible API; set in the shell, never in a file:
#   export QWEN_API_URL=https://openrouter.ai/api/v1/chat/completions
#   export QWEN_MODEL=qwen/qwen3-235b-a22b-2507
#   read -s QWEN_API_KEY; export QWEN_API_KEY
# paper/sn_common/sn_compat.py applied in every Python process of their code (compat_site/sitecustomize.py)
export COMPAT_PATH="$REPO_DIR/paper/server/compat_site:$REPO_DIR/paper:$SN_REPO/streaming-vlm/streaming_vlm"
export HF_HUB_ENABLE_HF_TRANSFER=1
