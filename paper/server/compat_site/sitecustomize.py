"""Applies paper/sn_common/sn_compat.patch() when any Python process starts (v8.17).

Their training scripts start `torchrun ... train.py` themselves, one Python process per GPU, so the compatibility fix
cannot be applied by a wrapper script there. Python imports `sitecustomize` at start-up from any folder on
PYTHONPATH: the run scripts put this folder (and the repository root) on PYTHONPATH only for SoccerNarrate's commands.
Not one line of their code is changed. A failure here is printed and never stops the process.
"""
import os
import sys

if os.environ.get("SN_COMPAT", "1") == "1":
    try:
        sys.path.insert(1, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # paper/
        from sn_common.sn_compat import patch
        patch()
    except Exception as e:  # e.g. transformers not installed in this Python (pip, tools)
        print(f"[sn_compat] not applied: {type(e).__name__}: {e}", file=sys.stderr)
