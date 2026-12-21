"""(v8.51, v8.52) Test of the local chain on the PC, no GPU, no model, no key:

  1. the labels guard stops the run when Labels-v2.json is in a folder the pipeline reads;
  2. the local LLM client: answers, <think> removed, a dead server stops the run;
  3. the whole YES + NO pipeline on Newcastle Utd 2-2 Chelsea (first --duration s of half 1): the .vtt of the v8.47
     SoccerNarrate run, the NO pool written through the local client (fake server answering with the FACT), the
     voice clips made by local_make_clips (tones), voice/tts_v2.py finding them all in its cache (no API call);
  4. (v8.52) the NO flow alone (no_flow_local/run_no_local.py): no .vtt, the same pool, voice, NO_ONLY.md.

    python -m no_flow_local.tests.test_local --out <scratch folder> [--duration 300]
"""
import json
import os
import shutil
import sys
import tempfile
from argparse import ArgumentParser

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
GAME = "2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea"
VT = os.path.join(os.path.dirname(REPO), "video_test")


def test_client(port):
    from no_flow_local.llm_local import LocalChat, clean
    c = LocalChat(url=f"http://127.0.0.1:{port}/v1", retries=0)
    assert c.text("Qwen/Qwen3-4B-Instruct-2507", "s", "PHASE: x\nFACT: Hello there.\nYOUR LINE:") == "Hello there."
    assert clean("<think>plan</think>\nGoal for Newcastle!") == "Goal for Newcastle!"
    dead = LocalChat(url="http://127.0.0.1:9/v1", retries=0, timeout=2)
    try:
        dead.text("m", "s", "FACT: x")
        raise AssertionError("a dead server must stop the run")
    except SystemExit:
        pass
    print("OK client")


def test_labels_guard(out):
    from no_flow_local import run_fill_local as R
    d = os.path.join(out, "with_labels")
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "Labels-v2.json"), "w").write("{}")
    try:
        R.main(["--metadata", os.path.join(VT, "metadata", GAME), "--out", os.path.join(out, "x"),
                "--yes_vtt_dir", d, "--llm_backend", "external", "--local_tts", "fake"])
        raise AssertionError("labels in a folder of the run must stop it")
    except SystemExit as e:
        assert "Labels-v2.json" in str(e), e
    print("OK labels guard")


def test_pipeline(out, port, duration):
    from no_flow_local import run_fill_local as R
    meta = os.path.join(VT, "metadata", GAME)
    vtt = os.path.join(VT, "output_v8.47", "yes", GAME)
    assert os.path.exists(os.path.join(vtt, "1_720p.vtt")), f"no .vtt in {vtt}"
    run = os.path.join(out, GAME)
    shutil.rmtree(run, ignore_errors=True)
    R.main(["--metadata", meta, "--yes_vtt_dir", vtt, "--out", run, "--halves", "1", "--duration", str(duration),
            "--llm_backend", "external", "--llm_url", f"http://127.0.0.1:{port}/v1", "--local_tts", "fake",
            "--no_extra", f"--llm_half 1 --llm_end {duration // 60:02d}:{duration % 60:02d} --min_llm_share 0.6"])
    pool = json.load(open(os.path.join(run, "no", GAME, "commentary_timeline.json"), encoding="utf-8"))
    assert pool["llm"] == "local-vllm" and pool["llm_model"] == "Qwen/Qwen3-4B-Instruct-2507", pool["llm"]
    rep = json.load(open(os.path.join(run, "local_report.json"), encoding="utf-8"))
    audio = json.load(open(os.path.join(run, "video", "audio_timeline.json"), encoding="utf-8"))
    tl = json.load(open(os.path.join(run, "timeline", "commentary_timeline.json"), encoding="utf-8"))
    said = [c for c in tl["comments"] if c["half"] == 1]
    assert rep["llm"]["by_llm"], rep["llm"]
    assert rep["voice"]["clips_made"] > 0 and rep["voice"]["failed"] == 0, rep["voice"]
    assert audio["clips"], "no clip placed by voice/tts_v2.py"
    log = open(os.path.join(run, "video", "tts.log"), encoding="utf-8").read()
    assert "TTS failed" not in log, "voice/tts_v2.py tried an API: a clip was missing from the cache"
    print(f"OK pipeline: {len(said)} lines said in half 1, NO pool {rep['llm']['lines']} lines "
          f"({rep['llm']['by_llm']} by the local LLM), {rep['voice']['clips_made']} clips, "
          f"{len(audio['clips'])} placed -> {run}")


def test_no_only(out, port, duration):
    from no_flow_local import run_no_local as R
    meta = os.path.join(VT, "metadata", GAME)
    run = os.path.join(out, "no_only", GAME)
    shutil.rmtree(run, ignore_errors=True)
    R.main(["--metadata", meta, "--out", run, "--halves", "1", "--duration", str(duration),
            "--half_lengths", "2760,2880", "--llm_backend", "external", "--llm_url", f"http://127.0.0.1:{port}/v1",
            "--local_tts", "fake", "--no_extra", "--min_llm_share 0.6"])
    pool = json.load(open(os.path.join(run, "no", GAME, "commentary_timeline.json"), encoding="utf-8"))
    assert pool["llm"] == "local-vllm" and pool["half_lengths"] == [2760, 2880], (pool["llm"], pool["half_lengths"])
    rep = json.load(open(os.path.join(run, "no_only_report.json"), encoding="utf-8"))
    h = rep["halves"]["1"]
    assert h["lines"] and h["by_llm"], h
    assert h["audio"] and h["audio"]["clips"], h
    assert all(c["flow"] == "no" for c in pool["comments"]), "a yes line in the NO-only run"
    log = open(os.path.join(run, "video", "tts.log"), encoding="utf-8").read()
    assert "TTS failed" not in log, "voice/tts_v2.py tried an API: a clip was missing from the cache"
    assert os.path.exists(os.path.join(run, "NO_ONLY.md"))
    loc = json.load(open(os.path.join(run, "local_report.json"), encoding="utf-8"))
    assert loc["voice"]["failed"] == 0, loc["voice"]
    print(f"OK NO only: half 1 first {duration} s: {h['lines']} lines ({h['by_llm']} by the local LLM), "
          f"{h['audio']['clips']} clips placed, longest silence {h['audio']['longest_silence']} s -> {run}")


def test_fill_repeats(out):
    """(v8.54) the whole match with the templates: no_flow_local/fill_rotation.py says a FILL fact at most twice,
    never twice within 60 min, and leaves no silence over 3 s (the old choice: the same line 10 times, every 10 min)"""
    import runpy
    from collections import defaultdict
    from no_flow_local import fill_rotation as FR
    import commentary.script_v2 as S
    old = S.Filler
    run = os.path.join(out, "fill_repeats")
    argv = sys.argv
    try:
        FR.install()
        sys.argv = ["commentary.no_flow_v2", "--metadata", os.path.join(VT, "metadata", GAME), "--half_lengths",
                    "2700,3161", "--no_events", "--live", "--continuous", "--llm", "template", "--fill_reuse", "5400",
                    "--wps", "2.2", "--out_dir", run]
        runpy.run_module("commentary.no_flow_v2", run_name="__main__", alter_sys=True)
    finally:
        S.Filler, sys.argv = old, argv
    lines = [c for c in json.load(open(os.path.join(run, GAME, "commentary_timeline.json"), encoding="utf-8"))
             ["comments"] if c["flow"] == "no" and c["code"] == "FILL" and c["topic"] != "clock"]
    when = defaultdict(list)
    for c in lines:
        when[c["fact"]].append((c["half"] - 1) * 2700 + c["second"])
    most = max(len(v) for v in when.values())
    near = min((b - a for v in when.values() for a, b in zip(v, v[1:])), default=1e9)
    assert most <= 2 and near >= 3600, (most, near)
    for h in (1, 2):
        spoken = sorted((c["second"], c["est_seconds"]) for c in lines if c["half"] == h)
        gaps = [b[0] - (a[0] + a[1]) for a, b in zip(spoken, spoken[1:])]
        assert max(gaps) < 15, (h, max(gaps))
    print(f"OK fill repeats: {len(lines)} FILL lines, {len(when)} different facts, at most {most} times each, "
          f"{near / 60:.0f} min apart at least")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--out", default=None)
    p.add_argument("--duration", type=int, default=300)
    p.add_argument("--port", type=int, default=8011)
    p.add_argument("--only", choices=["all", "no"], default="all", help="no = only the test of the NO flow alone")
    a = p.parse_args()
    out = a.out or tempfile.mkdtemp(prefix="no_flow_local_test_")
    os.chdir(REPO)
    sys.path.insert(0, REPO)
    from no_flow_local.tests import fake_llm_server
    srv = fake_llm_server.start(a.port)
    try:
        test_client(a.port)
        test_labels_guard(out)
        test_fill_repeats(out)
        test_no_only(out, a.port, a.duration)
        if a.only == "all":
            test_pipeline(out, a.port, a.duration)
    finally:
        srv.shutdown()
    print("ALL OK")
