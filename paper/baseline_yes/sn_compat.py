"""Run SoccerNarrate's own script unchanged, after the transformers compatibility fix (v8.10).

Their published code cannot be imported with the transformers versions of their requirement files: see
yes_flow/sn_compat.py (we use transformers 4.57.1, the version that wrote the checkpoint's config.json, and put back
two names used only by the Qwen2-VL path that SoccerNarrate-7B never runs). Then their script runs as
`python <script> <args>` (runpy, same argv): not one line of their code is changed.

usage (same arguments as their script):
    python paper/baseline_yes/sn_compat.py <SoccerNarrate>/streaming-vlm/streaming_vlm/inference/baseline_infer.py --model_path ...
"""
import os
import runpy
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # paper/ (v8.25)
from sn_common.sn_compat import patch  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    patch()
    script = os.path.abspath(sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
