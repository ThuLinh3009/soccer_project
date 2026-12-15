"""Test pipeline (v8.30): one match, live, no look-ahead. Video + pre-kickoff metadata -> commentary timeline -> voice.

    metadata (crawled before kick-off: crawler/fifa_crawl.py + crawler/prepare_metadata.py, or
    crawler/soccernet_adapter.py for a SoccerNet game)
      |- line-up -> roster text in SoccerNarrate's previous text + the list of names allowed in the commentary
      '- no flow: commentary/no_flow_v2.py --no_events --live --continuous -> pool of lines written before kick-off
    video, half by half
      '- yes flow: SoccerNarrate-7B (weights JiaZihan1/SoccerNarrate-7B from Hugging Face), one cue per second (.vtt)
           '- yes_flow/event_lines.py: ONLY the event lines are kept (label classes: goal, penalty, cards, shot,
              corner, free kick, foul, offside, substitution, kick-off, whistle, injury, added time, throw-in, out,
              clearance, goal kick), names checked against the line-up; every other second (background) is dropped
    voice/live_scheduler.py --policy events: one voice channel; every event interrupts the no flow at the next phrase
      boundary (a goal / penalty / red card first gets a pre-rendered call), the no flow says the background in the
      rest of the time  ->  <out>/timeline/commentary_timeline.json (+ .txt)
    voice/tts_v2.py (optional, --tts openai | kokoro): audio and video of the commentary

Why the background comes from the no flow: SoccerNarrate's background is what it learned from its training seasons
(2014-2017): wrong squads, wrong referee, invented records. The no flow says only the pre-kickoff data of this game.

Steps that are done are reused (the .vtt of a half, the no-flow pool): run the same command again after a stop;
--overwrite runs them again. (v8.30) A half stopped in the middle goes on where it stopped (SoccerNarrate writes its
.vtt second by second; the model restarts with the roster + its last words as previous text; --no_resume = from 0 s).
Progress every --progress_every s; compute time per video second in <out>/yes/<half>_timing.json.

usage
  GPU machine (SoccerNarrate env: scripts/colab_setup.sh or paper/server/setup_env.sh infer):
    python -m pipeline.test_pipeline --metadata "<metadata>/<match>" --video_dir "<videos>/<match>" \
        --yes sn --sn_repo /content/SoccerNarrate --weights_dir /content/SoccerNarrate-7B --out "<out>/<match>"
  any computer, with .vtt files already made (no GPU):
    python -m pipeline.test_pipeline --metadata "<metadata>/<match>" --yes vtt --yes_vtt_dir "<folder with 1_720p.vtt>" \
        --out "<out>/<match>"
  any computer, no model at all (test of the chain): --yes fake --duration 300
  (v8.29) the yes flow alone, checked against the real match (pipeline/check_yes.py -> <out>/check_yes/): --only_yes
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from argparse import ArgumentParser

from voice import live_scheduler as LS
from yes_flow import event_lines as EL
from yes_flow import roster as R
from yes_flow.vtt import coverage, read_vtt, write_vtt

HALF_DEFAULT = 2760.0  # 46 min, when a half has no video and no .vtt


def log(msg):
    print(msg, flush=True)


def find_video(video_dir, half, names):
    for n in names:
        p = os.path.join(video_dir or "", n.format(half=half))
        if video_dir and os.path.exists(p):
            return p
    return None


def weights(a):
    """Local folder of SoccerNarrate-7B: downloaded from Hugging Face the first time (about 16.6 GB, public)."""
    if os.path.isdir(a.model_id):
        return a.model_id
    target = a.weights_dir
    if not os.path.exists(os.path.join(target, "model.safetensors.index.json")):
        from huggingface_hub import snapshot_download
        log(f"downloading {a.model_id} -> {target}")
        snapshot_download(a.model_id, local_dir=target)
    return target


def mmss(sec):
    sec = int(sec)
    return f"{sec // 60:02d}:{sec % 60:02d}"


def consolidate(work):
    """(v8.30) the .part of a half + the parts of the runs that went on after a stop (<work>.seg<start>) -> one .part"""
    segs = sorted(glob.glob(glob.escape(work) + ".seg*"), key=lambda p: int(p.rsplit(".seg", 1)[1]))
    if not segs:
        return
    cues = read_vtt(work) if os.path.exists(work) else []
    for p in segs:
        start = int(p.rsplit(".seg", 1)[1])
        cues = [c for c in cues if c["start"] < start] + read_vtt(p)
    tmp = work + ".tmp"
    write_vtt(tmp, cues)
    os.replace(tmp, work)
    for p in segs:
        os.remove(p)


def tail_words(cues, n=60):
    return " ".join(" ".join(c["text"] for c in cues if c["text"]).split()[-n:])


class Progress(threading.Thread):
    """(v8.30) SoccerNarrate runs quiet: every `every` s, how far the half is (it writes its .vtt second by second)."""

    def __init__(self, path, half, start, total, every=120.0):
        super().__init__(daemon=True)
        self.path, self.half, self.start_s, self.total, self.every = path, half, start, total, every
        self.done = threading.Event()

    def run(self):
        t0 = time.time()
        while not self.done.wait(self.every):
            try:
                covered = coverage(read_vtt(self.path))[0] if os.path.exists(self.path) else self.start_s
            except Exception:
                continue
            new, spent = covered - self.start_s, time.time() - t0
            if new > 0:
                rate = spent / new
                log(f"  half {self.half}: {mmss(covered)} / {mmss(self.total)} of the video done, {rate:.2f} s per "
                    f"video second, about {(self.total - covered) * rate / 60:.0f} min left")


def save_timing(out_yes, half, seg, gpu):
    """(v8.30) <out>/yes/<half>_timing.json: compute time per video second (the live claim needs it below 1)."""
    path = os.path.join(out_yes, f"{half}_timing.json")
    t = json.load(open(path)) if os.path.exists(path) else {"half": half, "segments": []}
    t["segments"] = [x for x in t["segments"] if x["start"] < seg["start"]] + [seg]
    t["gpu"] = gpu
    t["video_s"] = round(sum(x["end"] - x["start"] for x in t["segments"]), 1)
    t["compute_s"] = round(sum(x["compute_s"] for x in t["segments"]), 1)
    t["s_per_video_s"] = round(t["compute_s"] / t["video_s"], 3) if t["video_s"] else None
    t["resumed_at"] = [x["start"] for x in t["segments"] if x["start"] > 0]
    with open(path, "w") as f:
        json.dump(t, f, indent=1)
    return t


def run_yes(a, pk, game, out_yes):
    """-> {half: (vtt path, half length in s)}. A .vtt already there is reused."""
    from yes_flow import run_yes as RY
    os.makedirs(out_yes, exist_ok=True)
    previous = ""
    if a.roster_style != "none":
        previous = R.roster_text(pk, a.roster_style, with_subs=not a.no_subs)
        R.leak_check(previous)
        with open(os.path.join(a.out, "roster.txt"), "w", encoding="utf-8") as f:
            f.write(previous + "\n")
    backend, res = None, {}
    for half in a.halves:
        vtt = os.path.join(out_yes, f"{half}_720p.vtt")
        video = find_video(a.video_dir, half, a.video_names)
        if a.yes == "vtt":
            src = os.path.join(a.yes_vtt_dir, f"{half}_720p.vtt")
            if not os.path.exists(src):
                raise SystemExit(f"no {src}")
            if os.path.abspath(src) != os.path.abspath(vtt):
                shutil.copyfile(src, vtt)
            cues = read_vtt(vtt)
            res[half] = (vtt, cues[-1]["end"] if cues else HALF_DEFAULT)
            continue
        vsec = RY.video_seconds(video) if video else None
        if a.yes == "sn" and not video:
            raise SystemExit(f"half {half}: no video in {a.video_dir} ({', '.join(a.video_names)})")
        expected = min(a.duration or 1e9, vsec or a.duration or HALF_DEFAULT)
        if os.path.exists(vtt) and not a.overwrite:
            ok, covered, _ = RY.is_complete(vtt, expected)
            if ok:
                log(f"half {half}: yes flow already done ({covered:.0f} s) -> {vtt}")
                res[half] = (vtt, vsec or expected)
                continue
        if backend is None:
            backend = (RY.FakeBackend(crash_after=a.fake_crash_after) if a.yes == "fake"
                       else RY.SoccerNarrateBackend(a.sn_repo, weights(a)))
            if previous:
                log(f"roster in the previous text: {backend.count_tokens(previous)} tokens")
        seed = RY.stable_int(f"{a.seed}|{game}|{half}") % (2 ** 31)
        query = RY.pick_query(a.seed, f"test/pipeline/{game}", half)
        work = vtt + ".part"
        if a.overwrite:
            for p in glob.glob(glob.escape(work) + "*"):
                os.remove(p)
        consolidate(work)
        start, prev = 0, previous
        if os.path.exists(work):
            old = read_vtt(work)
            done = int(coverage(old)[0])
            if a.resume and 30 <= done < expected - 2:
                # (v8.30) go on where the run before stopped (Colab disconnect): the streaming state is lost, the
                # model gets the roster + the last words it said as its previous text
                start = done
                prev = (previous + "\n" + tail_words([c for c in old if c["start"] < done])).strip()
            else:
                os.remove(work)
        out_file = f"{work}.seg{start}" if start else work
        log(f"half {half}: yes flow on {video or '(fake, no video)'} ({expected / 60:.1f} min, query '{query}')"
            + (f", GOING ON from {mmss(start)} (the run before stopped there)" if start else ""))
        prog = Progress(out_file, half, start, expected, a.progress_every)
        prog.start()
        t0 = time.time()
        try:
            backend.run(video, out_file, query, prev, expected - start, seed, start=start)
        finally:
            prog.done.set()
        spent = time.time() - t0
        consolidate(work)
        ok, covered, n = RY.is_complete(work, expected)
        tm = save_timing(out_yes, half, {"start": start, "end": round(covered, 1), "compute_s": round(spent, 1)},
                         backend.gpu())
        if not ok:
            raise SystemExit(f"half {half}: the yes flow covers {covered:.0f} s of {expected:.0f} s ({n} cues): "
                             f"see the log above; run again")
        os.replace(work, vtt)
        log(f"half {half}: {covered:.0f} s of commentary in {spent:.0f} s -> {vtt} | {tm['s_per_video_s']} s of "
            f"compute per video second on {tm['gpu']} (< 1 = faster than real time)")
        res[half] = (vtt, vsec or expected)
    return res


def run_no(a, half_lens, out_no):
    """No-flow pool: lines from the pre-kickoff data only (no events, --live), continuous. Reused when present."""
    game = os.path.basename(os.path.normpath(a.metadata))
    pool = os.path.join(out_no, game, "commentary_timeline.json")
    if os.path.exists(pool) and not a.overwrite:
        log(f"no flow: pool already made -> {pool}")
        return pool
    cmd = [a.python, "-m", "commentary.no_flow_v2", "--metadata", a.metadata,
           "--half_lengths", ",".join(str(int(x)) for x in half_lens), "--no_events", "--live", "--continuous",
           "--llm", a.no_llm, "--out_dir", out_no]
    if a.no_llm in ("openai", "openrouter"):  # (v8.45) openrouter: openai/gpt-4o-mini, OPENROUTER_API_KEY
        cmd += ["--openai_model", a.openai_model]
    if a.fill_llm:
        cmd += ["--fill_llm"]
    cmd += ["--fill_reuse", str(a.fill_reuse)] + a.no_extra.split()
    log("no flow: " + " ".join(cmd[1:4]) + " ... --no_events --live --continuous --llm " + a.no_llm)
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = [ln for ln in r.stdout.splitlines() if not ln.startswith("[")]  # the per-line log is long
    log("\n".join("  " + ln for ln in tail[-12:]))
    if r.returncode or not os.path.exists(pool):
        log(r.stderr[-3000:])
        raise SystemExit("no flow failed (see above)")
    return pool


def schedule(a, lines, pool, half, half_len):
    sa = LS.defaults(p1_quiet=a.p1_quiet, gap_after_yes=a.gap_after_yes)
    m, tl = LS.simulate(lines, pool, half, half_len, a.policy, sa)
    types = {ln["text"]: ln["types"] for ln in lines}
    for c in tl:
        t = types.get(c["full_text"], [])
        c["types"] = t
        c["topic"] = "goal" if (c["kind"] == "call" and c["text"].startswith("Goal")) or "goal" in t else ""
    return m, tl


def main(a):
    if a.yes == "vtt" and not a.yes_vtt_dir:
        raise SystemExit("--yes vtt needs --yes_vtt_dir")
    os.makedirs(a.out, exist_ok=True)
    game = os.path.basename(os.path.normpath(a.metadata))
    pk = R.pre_kickoff_from_metadata(a.metadata)
    if pk is None:
        raise SystemExit(f"no lineups.csv in {a.metadata}: crawl the line-up first (published ~1 h before kick-off)")
    n_people = len(R.people(pk))
    log(f"== {game}: {pk['home']['team']} - {pk['away']['team']} | {n_people} names allowed (squads, coaches, "
        f"referee) | yes {a.yes} | no flow {a.no_llm} | policy {a.policy}")

    yes = run_yes(a, pk, game, os.path.join(a.out, "yes"))
    if a.only_yes:  # (v8.29) step 1 of the comparison: the yes flow alone, checked against the real match
        if a.no_check:
            return
        from pipeline import check_yes as CY
        args = ["--vtt_dir", os.path.join(a.out, "yes"), "--metadata", a.metadata, "--out",
                os.path.join(a.out, "check_yes"), "--halves", *map(str, a.halves), "--duration", str(a.duration)]
        if a.labels_dir:
            args += ["--labels_dir", a.labels_dir]
        if a.offset:
            args += ["--offset", a.offset]
        CY.main(CY.parser().parse_args(args))
        return
    half_lens = [yes[h][1] if h in yes else HALF_DEFAULT for h in (1, 2)]
    pool_path = run_no(a, half_lens, os.path.join(a.out, "no"))
    with open(pool_path, encoding="utf-8") as f:
        pool = [c for c in json.load(f)["comments"] if c.get("flow") == "no"]

    report, comments = {"game": game, "yes": a.yes, "policy": a.policy, "no_llm": a.no_llm, "halves": {}}, []
    for half in a.halves:
        vtt, half_len = yes[half]
        cues = read_vtt(vtt)
        if a.duration:
            cues = [c for c in cues if c["start"] < a.duration]
            half_len = min(half_len, a.duration)
        lines, st = EL.build(cues, pk, context=a.context, follow=a.follow, dedup=a.dedup)
        with open(os.path.join(a.out, "yes", f"{half}_events.json"), "w", encoding="utf-8") as f:
            json.dump({"stats": st, "lines": lines}, f, indent=1, ensure_ascii=False)
        m, tl = schedule(a, lines, pool, half, half_len)
        comments += tl
        report["halves"][half] = {"yes": st, "schedule": m}
        log(f"half {half} ({half_len / 60:.1f} min): yes {st['spoken_s']} s spoken -> {st['event_lines']} event lines "
            f"({', '.join(f'{k} {v}' for k, v in st['by_priority'].items())}), {st['background_s']} s of background "
            f"dropped, {st['goal_words_not_goals']} 'goal' words that were no goal | names: {st['names_removed']} "
            f"not in the game -> 'the player', {st['names_fixed']} spelling fixed")
        waits = ", ".join(f"P{p} {m[f'P{p}_wait_p50']}" for p in range(1, 5) if m.get(f"P{p}_wait_p50") is not None)
        log(f"  timeline: {sum(c['flow'] == 'yes' for c in tl)} yes + {m['no_lines']} no lines | speech "
            f"{100 * m['speech_share']:.0f}% of the time, longest silence {m['longest_silence']} s | wait p50 {waits} s"
            f" | events dropped (waited too long) {sum(m[f'P{p}_expired'] for p in range(1, 5))} | no lines cut "
            f"{m['no_cut']}")

    tl_dir = os.path.join(a.out, "timeline")
    os.makedirs(tl_dir, exist_ok=True)
    timeline = os.path.join(tl_dir, "commentary_timeline.json")
    with open(timeline, "w", encoding="utf-8") as f:
        json.dump({"game": game, "pipeline": "test_pipeline v8.30", "live": True, "policy": a.policy,
                   "half_lengths": [int(x) for x in half_lens], "wps": 2.6, "gap": 0.3, "comments": comments},
                  f, indent=1, ensure_ascii=False)
    with open(os.path.join(tl_dir, "commentary_timeline.txt"), "w", encoding="utf-8") as f:
        for c in comments:
            tag = "CALL" if c["kind"] == "call" else f"YES P{c['priority']}" if c["flow"] == "yes" else \
                f"NO {c['code'] or ''}".strip()
            f.write(f"{c['gameTime']}  [{tag:<11}] {c['text']}{'  [cut]' if c['cut'] else ''}\n")
    with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    log(f"timeline -> {timeline} (+ .txt) | report -> {os.path.join(a.out, 'report.json')}")

    if a.tts != "none":
        cmd = [a.python, "-m", "voice.tts_v2", "--timeline", timeline, "--engine", a.tts, "--halves",
               *map(str, a.halves)]
        if a.video_dir:
            cmd += ["--video_dir", a.video_dir, "--video_name", a.video_names[0]]
        if a.tts_start:
            cmd += ["--start", a.tts_start]
        if a.tts_end:
            cmd += ["--end", a.tts_end]
        log("voice: " + " ".join(cmd[1:]))
        r = subprocess.run(cmd, cwd=REPO)
        if r.returncode:
            raise SystemExit("voice failed (see above)")


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parser():
    p = ArgumentParser(description="Test pipeline: video + pre-kickoff metadata -> live commentary (yes events + no "
                                   "background)")
    p.add_argument("--metadata", required=True, help="metadata folder of the match (lineups.csv, match_info.csv, ...)")
    p.add_argument("--out", required=True, help="output folder of the match")
    p.add_argument("--video_dir", default=None, help="folder with the videos of the two halves")
    p.add_argument("--video_names", nargs="+", default=["{half}_720p.mp4", "{half}_720p.mkv", "{half}_224p.mp4"],
                   help="video file names tried in this order")
    p.add_argument("--halves", type=int, nargs="+", default=[1, 2])
    p.add_argument("--duration", type=float, default=0, help="only the first N s of each half (0 = whole half)")
    p.add_argument("--yes", choices=["sn", "vtt", "fake"], default="sn",
                   help="sn = SoccerNarrate-7B on the video (GPU); vtt = .vtt files already made; fake = no model")
    p.add_argument("--yes_vtt_dir", default=None, help="--yes vtt: folder with 1_720p.vtt / 2_720p.vtt")
    p.add_argument("--sn_repo", default="/content/SoccerNarrate", help="clone of github.com/MCG-NJU/SoccerNarrate")
    p.add_argument("--model_id", default="JiaZihan1/SoccerNarrate-7B", help="Hugging Face id (or a local folder)")
    p.add_argument("--weights_dir", default="/content/SoccerNarrate-7B", help="where the weights are downloaded")
    p.add_argument("--roster_style", default="spoken", help="line-up in the previous text: spoken | spoken_num | "
                                                            "list | none")
    p.add_argument("--no_subs", action="store_true", help="roster without the substitutes")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--context", type=int, default=2, help="event line: cues before the event cue")
    p.add_argument("--follow", type=int, default=3, help="event line: cues after it, until a sentence ends")
    p.add_argument("--dedup", type=float, default=10.0, help="same event type within this many s = not new")
    p.add_argument("--no_llm", choices=["template", "openai", "openrouter", "gemini"], default="template",
                   help="who writes the no-flow lines (openai = gpt-4o-mini, needs OPENAI_API_KEY, paid; (v8.45) "
                        "openrouter = the same model through OpenRouter, needs OPENROUTER_API_KEY)")
    p.add_argument("--openai_model", default="gpt-4o-mini")
    p.add_argument("--fill_llm", action="store_true", help="the LLM also writes the FILL lines (many calls)")
    p.add_argument("--fill_reuse", type=float, default=600,
                   help="a pre-kickoff fact may be said again after this many s (no_flow_v2 default 1500: the half "
                        "runs out of facts; here the no flow says all the background)")
    p.add_argument("--no_extra", default="", help="more options for commentary/no_flow_v2.py, e.g. '--fill_pause 1.5'")
    p.add_argument("--policy", default="events", choices=["events", "priority", "all", "none"])
    p.add_argument("--p1_quiet", type=float, default=8.0, help="s of no-flow silence after a goal / penalty / red")
    p.add_argument("--gap_after_yes", type=float, default=1.0)
    p.add_argument("--tts", choices=["none", "openai", "kokoro", "gemini"], default="none",
                   help="voice (openai = gpt-4o-mini-tts, needs OPENAI_API_KEY, paid)")
    p.add_argument("--tts_start", default=None, help="voice only from this time of the half (MM:SS)")
    p.add_argument("--tts_end", default=None, help="... to this time (MM:SS)")
    p.add_argument("--python", default=sys.executable, help="Python for the no flow and the voice")
    p.add_argument("--overwrite", action="store_true", help="run the yes flow and the no flow again")
    p.add_argument("--only_yes", action="store_true",
                   help="(v8.29) the yes flow alone, then pipeline/check_yes.py against the real match (no no flow)")
    p.add_argument("--labels_dir", default=None, help="--only_yes, SoccerNet game: folder with Labels-v2.json")
    p.add_argument("--offset", default="", help="--only_yes: video second = match second + offset, e.g. '1=35,2=10'")
    p.add_argument("--no_check", action="store_true", help="(v8.30) --only_yes without the check (halves run in "
                                                           "parallel: check once both are done)")
    p.add_argument("--no_resume", dest="resume", action="store_false",
                   help="(v8.30) after a stop, run the half again from 0 s instead of going on where it stopped")
    p.add_argument("--progress_every", type=float, default=120.0, help="(v8.30) s between two progress lines")
    p.add_argument("--fake_crash_after", type=int, default=0, help="--yes fake: stop after N s (test of the resume)")
    return p


if __name__ == "__main__":
    main(parser().parse_args())
