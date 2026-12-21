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
import re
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
    """(v8.54) the whole match with the templates: a FILL fact at most twice, never twice within 60 min, no silence over
    15 s in the plan (the old choice: the same line 10 times, every 10 min). (v8.55) the facts said right: no 'met 5
    times', '(1)', 'with International', and the Wikipedia sentences have their subject"""
    from collections import defaultdict
    from no_flow_local.no_local import run_no_flow
    run = os.path.join(out, "fill_repeats")
    run_no_flow(["--metadata", os.path.join(VT, "metadata", GAME), "--half_lengths", "2700,3161", "--no_events",
                 "--live", "--continuous", "--llm", "template", "--fill_reuse", "5400", "--wps", "2.1",
                 "--fill_pause", "0.45", "--out_dir", run])
    every = json.load(open(os.path.join(run, GAME, "commentary_timeline.json"), encoding="utf-8"))["comments"]
    lines = [c for c in every if c["flow"] == "no" and c["code"] == "FILL" and c["topic"] != "clock"]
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
    text = " ".join(c["text"] for c in every)
    for bad in (r"have met \d+ times", r"\(\d\)", r"with International\b", r"^Throughout its history",
                r"^The club was founded"):
        hit = [c["text"] for c in every if re.search(bad, c["text"])]
        assert not hit, (bad, hit[:2])
    assert "In their last 5 meetings" in text and "Throughout St James' Park's history" in text
    print(f"OK fill repeats + facts: {len(lines)} FILL lines, {len(when)} different facts, at most {most} times each, "
          f"{near / 60:.0f} min apart at least; no 'met 5 times' / '(1)' / 'International' / subject-less lead")


def test_answer_checks():
    """(v8.55) the two wrong answers of the v8.54 run are rejected, right ones are not"""
    from commentary.script_v2 import MatchContext
    from no_flow_local import fact_fix as FF
    ro = FF.Roster(MatchContext(os.path.join(VT, "metadata", GAME), live=True))
    fact = ("Jack Colback was born in Newcastle upon Tyne, England. Vurnon Anita was born in Willemstad, Netherlands "
            "Antilles.")
    assert ro.wrong_team("Jack Colback, born in Newcastle upon Tyne, plays for Newcastle United. Vurnon Anita, born "
                         "in Willemstad, represents Chelsea.", fact)
    assert not ro.wrong_team("Fabricio Coloccini dons number 2 for Newcastle Utd, while Gary Cahill wears number 24 "
                             "for Chelsea.", "Fabricio Coloccini wears 2 for Newcastle Utd. Gary Cahill wears 24 for "
                             "Chelsea.")
    assert not ro.wrong_team("Before joining Chelsea, Jose Mourinho coached Benfica and Porto.",
                             "Before Chelsea, Jose Mourinho coached Benfica and Porto.")
    fact = "Chelsea lost 3-1 to Everton away in September 2015. Chelsea lost 2-1 to Crystal Palace at home in August 2015."
    assert FF.unsupported_count("Chelsea suffered two losses in 2015, including a 3-1 defeat by Everton.", fact)
    assert not FF.unsupported_count("Chelsea have won two of their last five matches.",
                                    "Chelsea have won 2 of their last 5 games.")
    print("OK answer checks: wrong team and counts not in the fact are rejected")


def test_event_fix():
    """(v8.56) the two false P1 calls and the early shot of the v8.55 run are not events; real ones still are;
    a bench player is not on the pitch until his substitution is heard"""
    from no_flow_local import event_fix as EF
    from no_flow_local import fact_fix as FF
    from commentary.script_v2 import MatchContext
    from yes_flow import roster as R
    for kind, text, now in [("goal", "Now their goal is to win this match at St. James'", False),
                            ("penalty", "We have seen many penalty shots and from 25 meters, on", False),
                            ("penalty", "Into the penalty area, and it's", False),
                            ("shot", "Hazard is going to shoot this direct shot.", False),
                            ("goal", "He scores! What a goal from Mitrovic!", True),
                            ("goal", "His first goal this season.", True),
                            ("penalty", "The referee points to the spot, it is a penalty for Chelsea!", True),
                            ("shot", "Hazard shoots, and it is saved by Krul.", True)]:
        assert EF.still_said(kind, text) == now, (kind, text)
    meta = os.path.join(VT, "metadata", GAME)
    bench = EF.Bench(R.pre_kickoff_from_metadata(meta))
    recs = [{"id": i, "role": "sub", "verdict": "match", "surface": p["name"]} for i, p in list(bench.bench.items())[:1]]
    assert bench.names(recs, set()) and not bench.names(recs, {recs[0]["id"]})
    ro = FF.Roster(MatchContext(meta, live=True))
    assert ro.other_club("Newcastle United were founded in 1905.", "Founded in 1905, Chelsea have spent most of "
                         "their history in the top tier of English football.")
    assert not ro.other_club("Chelsea, founded in 1905, top tier.", "Founded in 1905, Chelsea have spent most of "
                             "their history in the top tier of English football.")
    w = ro.allowed_words()
    assert FF.unsupported_names("Mourinho studied at Lisbon Technical University.", "Jose Mourinho studied sports "
                                "science at the Technical University of Lisbon.", w) is None
    assert FF.unsupported_names("Mourinho studied at Oxford University.", "Jose Mourinho studied sports science at "
                                "the Technical University of Lisbon.", w)
    assert FF.unsupported_names("Newcastle United play at St. James' Park.", "The club is based in Newcastle.", w) is None
    print("OK event fix: not-now events dropped, real ones kept; bench players; other team; names not in the fact")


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
        test_answer_checks()
        test_event_fix()
        test_no_only(out, a.port, a.duration)
        if a.only == "all":
            test_pipeline(out, a.port, a.duration)
    finally:
        srv.shutdown()
    print("ALL OK")
