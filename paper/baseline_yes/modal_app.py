"""SoccerNarrate-7B on the 45 SoccerNarrate test games, on Modal (v8.16): the same run as
notebooks/colab_sn_test45 (their README: weights from Hugging Face + their baseline_infer.py, unchanged), on rented
GPUs that do not disconnect, several in parallel.

Everything lives in one Modal Volume "sn-data", mounted at /data:
    /data/hf                       Hugging Face cache
    /data/weights/SoccerNarrate-7B the checkpoint (downloaded once)
    /data/SoccerNet/<league>/<season>/<match>/{1,2}_720p.mkv, Labels-v2.json, Labels-caption.json
    /data/work/<mode>/annos_test   the --annos_root of their README (folder names of the test games)
    /data/work/<mode>/SoccerNarrate-7B/<league>_<season>/<match>/{1,2}_720p.vtt   their output
    /data/work/<mode>/summary, official_eval, logs

One-time setup on your computer (secrets are typed in your terminal, never written into code):
    pip install modal
    modal token new
    modal secret create huggingface HF_TOKEN=<your Hugging Face token with SoccerNet access>
    (optional, for SoccerNarrate-Eval) modal secret create qwen-judge QWEN_API_URL=... QWEN_API_KEY=... QWEN_MODEL=...

Runs (from the repository folder):
    modal run paper/baseline_yes/modal_app.py --mode test                  # 1 game, 2 halves x 5 min (< $1)
    modal run --detach paper/baseline_yes/modal_app.py --mode full --shards 10   # 45 games, 10 GPUs in parallel
    modal run paper/baseline_yes/modal_app.py --mode full --action status  # progress
    $env:SN_JUDGE="1"; modal run paper/baseline_yes/modal_app.py --mode full --action eval   # + SoccerNarrate-Eval
    mkdir modal_dl; cd modal_dl; modal volume get sn-data work/test .       # copy results to your computer
                                                                           # (Windows: download into "." of an existing folder)
GPU: SN_GPU=H100 (default) | A100-80GB | L4, e.g.  SN_GPU=A100-80GB modal run ...
A run can be started again at any time: finished halves are skipped, unfinished ones run again from 0 s.
"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

GPU = os.environ.get("SN_GPU", "H100")
# this repository (only yes_flow/ and paper/ are uploaded). (v8.15) Only on your computer: in the container this file
# is /root/modal_app.py (no parents[2]; v8.14 crashed there with IndexError), and the code is already in /opt/mycode.
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/opt/mycode")
SN = "/opt/SoccerNarrate"
SN_COMMIT = "8bba5f3"
WEIGHTS = "/data/weights/SoccerNarrate-7B"
VIDEOS = "/data/SoccerNet"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg")
    .pip_install("torch==2.7.1", "torchvision==0.22.1", "torchaudio==2.7.1")
    # their streaming-vlm/scripts/env_infer.sh versions, except transformers 4.57.1 (the version that wrote the
    # checkpoint; their pins cannot import their code: yes_flow/sn_compat.py) and av unpinned (no 14.4.0 wheel)
    .pip_install("transformers==4.57.1", "accelerate==1.8.1", "qwen_vl_utils==0.0.11", "decord==0.6.0", "av",
                 "numpy==2.2.6", "liger_kernel==0.6.1", "ffmpeg-python", "opencv-python-headless", "pillow",
                 "sentencepiece", "timm", "einops", "huggingface_hub", "hf_transfer", "safetensors", "tqdm", "psutil")
    .run_commands(
        "python -c \"import torch; print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')\" > /tmp/abi && "
        "pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
        "flash_attn-2.8.3+cu12torch2.7cxx11abi$(cat /tmp/abi)-cp311-cp311-linux_x86_64.whl",
        f"git clone -q https://github.com/MCG-NJU/SoccerNarrate.git {SN} && git -C {SN} checkout -q {SN_COMMIT}",
        f"pip install -e {SN}/streaming-vlm/streaming_vlm/livecc_utils",
    )
    .env({"HF_HOME": "/data/hf", "PYTHONBREAKPOINT": "0", "FPS_MAX_FRAMES": "64", "PYTHONIOENCODING": "utf-8",
          "PYTHONPATH": "/opt/mycode"})
    .add_local_dir(REPO / "yes_flow", "/opt/mycode/yes_flow", ignore=["__pycache__"])
    .add_local_dir(REPO / "paper", "/opt/mycode/paper", ignore=["__pycache__"])
)
app = modal.App("soccernarrate-test45", image=image)
vol = modal.Volume.from_name("sn-data", create_if_missing=True)
HF = modal.Secret.from_name("huggingface")


def games_of(mode):
    sys.path.insert(0, "/opt/mycode")
    from yes_flow import games as G
    games = G.read_list("eval")
    if mode == "test":  # the first game in the order their script runs (sorted by <league>_<season>/<match>)
        games = sorted(games, key=G.league_season_dir)[:1]
    return games


def sh(cmd, cwd=None):
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, cwd=cwd).returncode


@app.function(volumes={"/data": vol}, secrets=[HF], timeout=6 * 3600, cpu=4)
def download(mode: str = "test"):
    """Weights (16.6 GB) + videos and labels of the chosen games from Hugging Face into the volume (skips files that
    are already there)."""
    from huggingface_hub import hf_hub_download, snapshot_download
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    token = os.environ["HF_TOKEN"]
    if not Path(WEIGHTS, "model.safetensors.index.json").exists():
        print("weights JiaZihan1/SoccerNarrate-7B ...", flush=True)
        snapshot_download("JiaZihan1/SoccerNarrate-7B", local_dir=WEIGHTS)
        vol.commit()
    games = games_of(mode)
    for i, g in enumerate(games, 1):
        for name in ("1_720p.mkv", "2_720p.mkv"):
            if not Path(VIDEOS, g, name).exists():
                hf_hub_download("SoccerNet/SoccerNet_raw_HQ", f"{g}/{name}", repo_type="dataset",
                                revision="videos-720p", local_dir=VIDEOS, token=token)
        for name in ("Labels-v2.json", "Labels-caption.json"):
            if not Path(VIDEOS, g, name).exists():
                try:
                    hf_hub_download("SoccerNet/SN-Labels", f"{g}/{name}", repo_type="dataset", local_dir=VIDEOS,
                                    token=token)
                except Exception as e:
                    print(f"  no {name} for {g}: {type(e).__name__}", flush=True)
        vol.commit()
        print(f"[{i}/{len(games)}] {g}", flush=True)
    sh(f"python /opt/mycode/paper/baseline_yes/prepare_split.py --games eval --video_root {VIDEOS} "
       f"--out /data/work/{mode}/annos_test")
    vol.commit()


@app.function(volumes={"/data": vol}, timeout=1800)
def prepare(mode: str = "test"):
    """Before the GPUs start: unfinished .vtt of an earlier run -> _incomplete/ (their script would skip them)."""
    vol.reload()
    extra = "--duration 300 --max_jobs 2" if mode == "test" else "--duration 6000"
    rc = sh(f"python /opt/mycode/paper/baseline_yes/status.py --split /data/work/{mode}/annos_test "
            f"--video_root {VIDEOS} --output_root /data/work/{mode}/SoccerNarrate-7B {extra} --clean")
    vol.commit()
    return rc


@app.function(volumes={"/data": vol}, gpu=GPU, timeout=24 * 3600)
def infer(mode: str, shard_id: int, num_shards: int):
    """Their README command (SoccerNarrate-Eval Test-Set Inference), started through sn_compat.py. The volume is
    committed every minute so that finished halves are kept if the container stops."""
    vol.reload()
    out = f"/data/work/{mode}/SoccerNarrate-7B"
    extra = "--max_jobs 2 --duration 300" if mode == "test" else "--quiet"
    log = Path(f"/data/work/{mode}/logs/shard{shard_id}.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    def committer():
        while not stop.wait(60):
            try:
                vol.commit()
            except Exception as e:
                print(f"commit: {e}", flush=True)
    threading.Thread(target=committer, daemon=True).start()
    cmd = (f"PYTHONBREAKPOINT=0 HF_HUB_OFFLINE=1 python /opt/mycode/paper/baseline_yes/sn_compat.py "
           f"streaming-vlm/streaming_vlm/inference/baseline_infer.py --model_path {WEIGHTS} "
           f"--annos_root /data/work/{mode}/annos_test --video_root {VIDEOS} --output_root {out} "
           f"--num_shards {num_shards} --shard_id {shard_id} {extra} 2>&1 | grep --line-buffered -v -i warn "
           f"| tee -a {log}")
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    t0 = time.time()
    rc = sh(cmd, cwd=SN)
    stop.set()
    vol.commit()
    print(f"shard {shard_id}/{num_shards}: exit {rc} after {(time.time() - t0) / 60:.1f} min", flush=True)
    return rc


@app.function(volumes={"/data": vol}, timeout=1800)
def status(mode: str = "test"):
    vol.reload()
    extra = "--duration 300 --max_jobs 2" if mode == "test" else "--duration 6000"
    sh(f"python /opt/mycode/paper/baseline_yes/status.py --split /data/work/{mode}/annos_test --video_root {VIDEOS} "
       f"--output_root /data/work/{mode}/SoccerNarrate-7B {extra}")


# (v8.16) Always exactly ONE secret object, so that this file defines the same objects on your computer and in the
# container (v8.15 had 0 or 1 secret depending on SN_JUDGE, which only exists on your computer: "Function has 2
# dependencies but container got 3 object ids"). With SN_JUDGE=1 it is the real "qwen-judge" secret, else an empty one.
JUDGE_SECRET = (modal.Secret.from_name("qwen-judge") if os.environ.get("SN_JUDGE") == "1"
                else modal.Secret.from_dict({}))


@app.function(volumes={"/data": vol}, timeout=6 * 3600, secrets=[JUDGE_SECRET])
def evaluate(mode: str = "test"):
    """Summary + goal excerpts (no judge), then SoccerNarrate-Eval if QWEN_API_URL is set (secret qwen-judge,
    enabled with SN_JUDGE=1)."""
    vol.reload()
    base = f"/data/work/{mode}"
    sh(f"python /opt/mycode/paper/baseline_yes/summarize.py --split {base}/annos_test --output_root "
       f"{base}/SoccerNarrate-7B --labels_root {VIDEOS} --out {base}/summary")
    if os.environ.get("QWEN_API_URL"):
        sh(f"python eval/llm_as_a_judge/soccernet_vtt_event_mentions.py --infer-root {base}/SoccerNarrate-7B "
           f"--labels-root {VIDEOS} --window-seconds 30 --stride-seconds 15 --delta-seconds 15 "
           f"--num-workers {os.environ.get('SN_JUDGE_WORKERS', '16')} --out-dir {base}/official_eval", cwd=SN)
    else:
        print("SoccerNarrate-Eval skipped: run with SN_JUDGE=1 after `modal secret create qwen-judge ...`")
    vol.commit()


@app.local_entrypoint()
def main(mode: str = "test", shards: int = 1, action: str = "run"):
    if mode not in ("test", "full"):
        raise SystemExit("--mode test | full")
    if action == "status":
        status.remote(mode)
        return
    if action == "eval":
        evaluate.remote(mode)
        return
    print(f"== download ({mode})")
    download.remote(mode)
    print("== prepare (unfinished halves -> _incomplete/)")
    prepare.remote(mode)
    n = 1 if mode == "test" else max(1, shards)
    print(f"== inference on {n} x {GPU}")
    codes = list(infer.starmap([(mode, k, n) for k in range(n)]))
    print(f"exit codes: {codes}")
    status.remote(mode)
    if mode == "test":
        evaluate.remote(mode)
    print(f"results: mkdir modal_dl; cd modal_dl; modal volume get sn-data work/{mode} .")
