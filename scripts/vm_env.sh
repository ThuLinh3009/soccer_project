# Paths used by the VM scripts (v8.7). Change them here or set them before running a script.
#   source scripts/vm_env.sh
export VENV=${VENV:-/opt/sn-venv}                      # Python 3.11 environment for SoccerNarrate
export SN_REPO=${SN_REPO:-/opt/SoccerNarrate}          # clone of github.com/MCG-NJU/SoccerNarrate
export SN_COMMIT=${SN_COMMIT:-8bba5f3}                 # the commit this code was checked against
export CODE=${CODE:-$HOME/soccernet-caption-deltalab}  # this repository
export DATA=${DATA:-/data/SoccerNet}                   # videos + labels: <league>/<season>/<match>/{1,2}_720p.mkv
export WORK=${WORK:-/data/work}                        # outputs: yes_runs, no_meta, no_pool, sched, yes_eval, logs
export REMOTE=${REMOTE:-gdrive:soccer_project}         # rclone remote: Drive folder of the project
export HF_HOME=${HF_HOME:-/data/hf}                    # Hugging Face cache (model 16.6 GB)
export MODEL=${MODEL:-JiaZihan1/SoccerNarrate-7B}
