"""Test pipeline "fill" (v8.38): the yes flow of the paper test + the no flow in its gaps and in place of its wrong
background, then the voice and the video. One match, live, no look-ahead.

New file next to pipeline/test_pipeline.py (v8.30, unchanged). The difference: test_pipeline.py drops ALL of
SoccerNarrate's background and lets the no flow say the background; here SoccerNarrate's background is said when the
live check finds nothing wrong in it, and the no flow speaks only where SoccerNarrate is silent or wrong.

    yes   SoccerNarrate-7B .vtt of each half, as made by the paper test (scripts/fpt_yes_run.sh -> pipeline/
          yes_run.py: video only, one cue per second; on RunPod L40S: scripts/runpod_fill_run.sh)
      |- event lines (yes_flow/event_lines.py, unchanged): goal, penalty, cards, shots, corners ... said as before
      '- background sentences (pipeline/fill_check.py): checked live against the pre-kickoff data
            KEEP     said by the yes voice (names in the line-up spelling)
            REPLACE  not said: a name not in the match, another stadium / competition / team, records and history,
                     a score, a lead, a goal or a celebration (the score is not known live)
            SHORT    a piece of fewer than 3 words: not said
    no    commentary/no_flow_v2.py --no_events --live --continuous (gpt-4o-mini, through OpenAI or (v8.45)
          OpenRouter, pre-kickoff data only): a pool of
          lines; voice/live_scheduler_fill.py says them in every silence: where SoccerNarrate said nothing and where
          its sentence was REPLACE or SHORT
    voice voice/tts_v2.py --engine openai (gpt-4o-mini-tts, voice ash) or (v8.44) --tts openrouter
          (google/gemini-3.8-flash-tts, voice Puck, key OPENROUTER_API_KEY); clips made in parallel first,
          --tts_workers -> <out>/video/{1,2}_commentary.mp4 and match_commentary.mp4 (both halves)

Output (<out>)
    yes/<half>_720p.vtt, yes/<half>_events.json, yes/<half>_background.json
    no/<match>/commentary_timeline.json        the no-flow pool (reused when there; --overwrite makes it again)
    timeline/commentary_timeline.json / .txt   what is said, when, by whom (input of voice/tts_v2.py)
    background_live.csv                        every background sentence: KEEP / REPLACE / SHORT and why
    report.json, summary.md                    the numbers
    video/                                     clips, audio_timeline.json, {1,2}_commentary.wav/.mp4,
                                               match_commentary.mp4

usage
  python -m pipeline.test_pipeline_fill --metadata "<metadata>/<match>" --yes_vtt_dir "<folder with 1_720p.vtt>" \
      --video_dir "<folder with 1_720p.mp4>" --out "<out>/<match>" --no_llm openai --fill_llm --tts openai
  everything through OpenRouter (v8.45, one key OPENROUTER_API_KEY): --no_llm openrouter --fill_llm --tts openrouter
  voice through OpenRouter (v8.44): --tts openrouter [--tts_model google/gemini-3.8-flash-tts --voice_yes Puck]
  no cost (no LLM, tones instead of voices: test of the chain): --no_llm template --tts fake
  one part only (cheaper voice): --halves 1 --tts_start 10:00 --tts_end 15:00
"""
import csv
import json
import math
import os
import subprocess
import sys
from argparse import ArgumentParser, Namespace
from concurrent.futures import ThreadPoolExecutor, as_completed

from pipeline import fill_check as FC
from pipeline import test_pipeline as TP
from voice import live_scheduler_fill as LSF
from yes_flow import event_lines as EL
from yes_flow import roster as R
from yes_flow.vtt import read_vtt

VERSION = "v8.50"


def log(msg):
    print(msg, flush=True)


def run_yes(a, pk, game):
    """{half: (vtt, half length)} through pipeline/test_pipeline.py run_yes (vtt copied, or the fake model)."""
    ns = Namespace(**vars(a))
    ns.yes = a.yes
    ns.roster_style = "none"  # the paper test: video only, no line-up in the previous text
    ns.no_subs, ns.resume, ns.progress_every = False, True, 120.0
    ns.sn_repo, ns.model_id, ns.weights_dir = "none", "none", "none"
    return TP.run_yes(ns, pk, game, os.path.join(a.out, "yes"))


def other_half_len(a, half):
    """(v8.39) length of a half that this run does not say (--halves 1): from its .vtt when there is one, so that
    the no-flow pool (made for both halves) is right for a later run of the whole match."""
    if a.yes == "vtt" and a.yes_vtt_dir:
        p = os.path.join(a.yes_vtt_dir, f"{half}_720p.vtt")
        if os.path.exists(p):
            cues = read_vtt(p)
            if cues:
                return cues[-1]["end"]
    return TP.HALF_DEFAULT


def tag(c):
    if c["kind"] == "call":
        return "CALL"
    if c["kind"] == "bg":
        return "YES BG"
    if c["kind"] == "yes":
        return f"YES P{c['priority']}"
    return f"NO {c['code'] or ''}".strip()


# ------------------------------------------------------------------ voice

def api_engine(a):
    """voice/tts_v2.py engine of the clips: --tts openai | openrouter; --tts fake makes tones in the files of openai"""
    return a.tts if a.tts == "openrouter" else "openai"


def set_voice_defaults(a):
    """(v8.44) --tts_model / --voice_yes / --voice_no not given: those of the engine (openai: gpt-4o-mini-tts, ash,
    ash; openrouter: google/gemini-3.8-flash-tts, Puck, Puck). One voice for every line, as since v8.41."""
    from voice import tts_v2 as T
    model0, yes0, _ = T.API_DEFAULTS[api_engine(a)]
    a.tts_model = a.tts_model or model0
    a.voice_yes = a.voice_yes or yes0
    a.voice_no = a.voice_no or yes0


def set_style(a):
    """OpenAI speaking instructions of the run: epic; (v8.41) --no_style yes: the no lines are said in the style of
    the yes lines (one commentator, same energy: in the presenter style the voice ash said 2.0 words/s and the lines
    piled up to 40 s late). -> the instructions of the no lines"""
    from voice import tts_v2 as T
    T.set_openai_style(Namespace(openai_style="epic"))
    if a.no_style == "yes":
        T.OPENAI_STYLE["no"] = T.OPENAI_STYLE["yes"]
    return T.OPENAI_STYLE["no"]


def voice_lines(timeline_path, a):
    """The lines voice/tts_v2.py will speak (same filter), with the cache file of each."""
    from voice import tts_v2 as T
    set_style(a)
    data = json.load(open(timeline_path, encoding="utf-8"))
    clip_dir = os.path.join(a.out, "video", "clips")
    os.makedirs(clip_dir, exist_ok=True)
    t0, t1 = T.clock(a.tts_start), T.clock(a.tts_end)
    out = []
    for c in data["comments"]:
        if not c.get("text") or c["half"] not in a.halves:
            continue
        if (t0 is not None or t1 is not None) and not ((t0 or 0) <= c["second"] and (t1 is None or c["second"] < t1)):
            continue
        voice = a.voice_yes if c["flow"] == "yes" else a.voice_no
        say = T.spoken_text(T.neutral_caption(c["text"]) if "[" in c["text"] else c["text"])
        style = T.OPENAI_STYLE[T.style_key(c)]
        out.append({"c": c, "voice": voice, "say": say, "style": style,  # same cache file as voice/tts_v2.py
                    "path": T.clip_path(clip_dir, voice, T.api_style(api_engine(a), a.tts_model, style), say)})
    return out


def make_clips(items, a):
    """Every clip not in the cache yet: OpenAI gpt-4o-mini-tts in --tts_workers threads (voice/tts_v2.py would make
    them one by one: a whole match is ~2000 clips), or a tone of the length of the line (--tts fake: no key, no
    cost; --fake_wps: its speech rate). voice/tts_v2.py then finds them all in its cache."""
    import numpy as np
    from api.gemini_client import save_wav
    from voice import tts_v2 as T
    todo = list({x["path"]: x for x in items if not os.path.exists(x["path"])}.values())
    chars = sum(len(x["say"]) for x in todo)
    log(f"voice: {len(items)} lines, {len(todo)} clips to make ({chars} characters), {len(items) - len(todo)} cached")
    if not todo:
        return 0
    if a.tts == "fake":
        for x in todo:
            n = int(T.RATE * max(0.6, len(x["say"].split()) / a.fake_wps))
            f = 330.0 if x["c"]["flow"] == "yes" else 220.0
            tone = 0.25 * np.sin(2 * np.pi * f * np.arange(n) / T.RATE) * np.hanning(n) ** 0.1
            save_wav(x["path"], (tone * 32767).astype(np.int16).tobytes(), T.RATE)
        return 0
    tts = T.API_TTS[api_engine(a)](a.tts_model)  # needs OPENAI_API_KEY / (v8.44) OPENROUTER_API_KEY
    failed, stop = 0, []

    def one(x):
        if stop:
            return False
        pcm, rate = tts.speech(x["say"], x["voice"], x["style"])
        save_wav(x["path"], pcm, rate)
        return True

    with ThreadPoolExecutor(a.tts_workers) as ex:
        futs = {ex.submit(one, x): x for x in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except T.OpenAIStop as e:
                stop.append(str(e))
            except Exception as e:  # one clip failed after its retries: tts_v2 tries it once more
                failed += 1
                log(f"  TTS failed: {str(e)[:160]}")
            if i % 100 == 0:
                log(f"  {i}/{len(todo)} clips")
    if stop:
        raise SystemExit(f"{a.tts} TTS stopped: {stop[0][:300]}")
    return failed


def tts_pass(a, timeline_path, video_name, video):
    """clips + voice/tts_v2.py (the real length of every clip places the lines) -> audio_timeline.json; with video:
    also the videos of the halves"""
    items = voice_lines(timeline_path, a)
    make_clips(items, a)
    out_dir = os.path.join(a.out, "video")
    cmd = [a.python, "-m", "voice.tts_v2", "--timeline", timeline_path, "--engine", api_engine(a), "--openai_model",
           a.tts_model, "--openai_voice_yes", a.voice_yes, "--openai_voice_no", a.voice_no, "--out_dir", out_dir,
           "--openai_style_no", set_style(a), "--max_late", str(a.max_late), "--max_late_fill", str(a.max_late_fill),
           "--original_volume", str(a.original_volume), "--halves", *map(str, a.halves)]
    if video and a.video_dir and video_name:
        cmd += ["--video_dir", a.video_dir, "--video_name", video_name]
    if a.tts_start:
        cmd += ["--start", a.tts_start]
    if a.tts_end:
        cmd += ["--end", a.tts_end]
    log("voice: " + " ".join(cmd[2:4]) + " ... " + ("(with video)" if video else "(audio only: check of the silences)"))
    r = subprocess.run(cmd, cwd=TP.REPO, capture_output=True, text=True, encoding="utf-8", errors="replace")
    keep = [ln for ln in r.stdout.splitlines() if not ln.startswith("  ")]  # one line per clip: too long
    log("\n".join("  " + ln for ln in keep[-15:]))
    with open(os.path.join(out_dir, "tts.log"), "w", encoding="utf-8") as f:
        f.write(r.stdout + r.stderr)
    if r.returncode:
        log(r.stderr[-3000:])
        raise SystemExit("voice failed (see above, and video/tts.log)")
    return json.load(open(os.path.join(out_dir, "audio_timeline.json"), encoding="utf-8"))


def audio_check(audio, a, said_lens):
    """(v8.41) per half, on the real audio: silences (start, end) longer than --max_gap, longest silence, latest line,
    lines not said because too late"""
    from voice import tts_v2 as T
    t0, t1 = T.clock(a.tts_start), T.clock(a.tts_end)
    out = {}
    for half in a.halves:
        clips = sorted((c for c in audio["clips"] if c["half"] == half), key=lambda c: c["start"])
        lo = t0 or 0.0
        hi = min(t1, said_lens[half - 1]) if t1 is not None else said_lens[half - 1]
        gaps, cur = [], lo
        for c in clips:
            if c["start"] > cur:
                gaps.append((cur, c["start"]))
            cur = max(cur, c["end"])
        if hi > cur:
            gaps.append((cur, hi))
        late = [c["shift"] for c in clips]
        out[half] = {"long_gaps": [(round(g0, 1), round(g1, 1)) for g0, g1 in gaps if g1 - g0 > a.max_gap],
                     "longest_silence": round(max([g1 - g0 for g0, g1 in gaps] + [0.0]), 1),
                     "latest": round(max(late + [0.0]), 1),
                     "late_over_5s": sum(1 for s in late if s > 5),
                     "not_said_late": sum(1 for x in audio.get("skipped_late", []) if x["half"] == half),
                     "clips": len(clips)}
    return out


def fill_gaps(comments, check, pool, a):
    """(v8.41) a silence of the real audio longer than --max_gap gets more no lines: after --gap_wait s of silence
    (live: the channel is quiet) the next FILL line of the pool that was not said (else one said more than
    --fill_reuse s before), as long as it ends before the next line. -> lines added"""
    said = {}
    for c in comments:
        if c["flow"] == "no":
            said.setdefault(c["full_text"], []).append(c["half"] * 10000 + c["second"])
    cands = [l for l in pool if not l.get("mandatory") and (l.get("code") or "") == "FILL"
             and not LSF.CLOCK.search(l["text"])]
    added = []
    for half, ch in check.items():
        for g0, g1 in ch["long_gaps"]:
            s = g0 + a.gap_wait
            while g1 - s > a.gap_wait + 1.0:
                now = half * 10000 + s
                best = None
                for l in cands:
                    est = len(l["text"].split()) / a.wps_no
                    if est > min(a.max_len, g1 - s - 0.5):
                        continue
                    prev = said.get(l["text"], [])
                    if prev and min(abs(now - p) for p in prev) < a.fill_reuse:
                        continue
                    if l["half"] * 10000 + l["second"] > now + a.pull:  # not far ahead of its plan
                        continue
                    key = (bool(prev), abs(l["half"] * 10000 + l["second"] - now))  # never said first, then nearest
                    if best is None or key < best[0]:
                        best = (key, l, est)
                if best is None:
                    break
                _, l, est = best
                c = {"half": half, "second": round(s, 2), "gameTime": LSF.fmt(half, s), "flow": "no", "kind": "no",
                     "text": l["text"], "full_text": l["text"], "cut": False, "priority": 9, "code": "FILL",
                     "mandatory": False, "pulled": False, "gap_fill": True, "est_seconds": round(est, 2),
                     "wait": 0.0, "types": [], "topic": ""}
                added.append(c)
                said.setdefault(l["text"], []).append(now)
                s += est + 0.7
    comments += added
    comments.sort(key=lambda c: (c["half"], c["second"]))
    return added


def write_timeline(tl_dir, game, said_lens, comments, a):
    timeline = os.path.join(tl_dir, "commentary_timeline.json")
    with open(timeline, "w", encoding="utf-8") as f:
        json.dump({"game": game, "pipeline": f"test_pipeline_fill {VERSION}", "live": True,
                   "half_lengths": [int(math.ceil(x)) for x in said_lens], "wps": a.wps_no, "gap": 0.3,
                   "comments": comments}, f, indent=1, ensure_ascii=False)
    with open(os.path.join(tl_dir, "commentary_timeline.txt"), "w", encoding="utf-8") as f:
        for c in comments:
            note = ("  [cut]" if c["cut"] else "") + ("  [early]" if c.get("pulled") else "") + \
                   ("  [gap fill]" if c.get("gap_fill") else "")
            f.write(f"{c['gameTime']}  [{tag(c):<8}] {c['text']}{note}\n")
    return timeline


def run_voice(a, timeline_path, video_name, comments, pool, game, said_lens):
    """(v8.41) audio first; silences of the real audio longer than --max_gap get more no lines (--gap_passes times);
    then the videos. -> the check of the real audio per half"""
    for p in range(a.gap_passes):
        audio = tts_pass(a, timeline_path, video_name, video=False)
        check = audio_check(audio, a, said_lens)
        gaps = sum(len(ch["long_gaps"]) for ch in check.values())
        log(f"  real audio, pass {p + 1}: " + " | ".join(
            f"half {h}: longest silence {ch['longest_silence']} s, {len(ch['long_gaps'])} over {a.max_gap:g} s, "
            f"latest line {ch['latest']} s, {ch['not_said_late']} not said (too late)" for h, ch in check.items()))
        if not gaps:
            break
        added = fill_gaps(comments, check, pool, a)
        log(f"  {len(added)} no lines added in the silences over {a.max_gap:g} s")
        if not added:
            break
        timeline_path = write_timeline(os.path.dirname(timeline_path), game, said_lens, comments, a)
    audio = tts_pass(a, timeline_path, video_name, video=True)
    check = audio_check(audio, a, said_lens)
    out_dir = os.path.join(a.out, "video")
    halves = [os.path.join(out_dir, f"{h}_commentary.mp4") for h in a.halves]
    if len(halves) == 2 and all(os.path.exists(p) for p in halves) and not (a.tts_start or a.tts_end):
        lst = os.path.join(out_dir, "halves.txt")
        with open(lst, "w") as f:
            f.writelines(f"file '{os.path.abspath(p)}'\n" for p in halves)
        match = os.path.join(out_dir, "match_commentary.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                        match], check=True)
        log(f"video of the match (half 1 + half 2) -> {match}")
    return check


# ------------------------------------------------------------------ main

def pct(x):
    return f"{100 * x:.0f}%" if x is not None else "-"


def write_summary(path, game, report):
    L = [f"# Test luồng YES + NO lấp chỗ trống ({VERSION}): {game}", "",
         "- YES: SoccerNarrate-7B (bản chạy paper test, chỉ video). Câu sự kiện giữ như `test_pipeline.py`.",
         "- Câu nền của YES được kiểm tra trực tiếp, chỉ bằng dữ liệu trước giờ bóng lăn (đội hình, HLV, trọng tài, "
         "giải, vòng, sân) và đồng hồ trận: KEEP = đọc, REPLACE = không đọc (sai / không kiểm được / nói tỉ số, bàn "
         "thắng), SHORT = mẩu dưới 3 từ.",
         f"- NO: `{report['no_llm']}` viết câu từ dữ liệu trước trận, nói vào mọi khoảng lặng: chỗ YES im lặng và chỗ "
         "câu nền REPLACE / SHORT.", "",
         "| Hiệp | Câu sự kiện | Câu nền (KEEP / REPLACE / SHORT) | Giây câu nền KEEP / REPLACE | YES sự kiện | "
         "YES nền | NO | Có tiếng | Im lặng dài nhất | Giây REPLACE có NO nói |", "|---|---|---|---|---|---|---|---|---|---|"]
    for h, d in report["halves"].items():
        b, m, c = d["background"], d["schedule"], d["replace_coverage"]
        L.append(f"| {h} | {d['yes']['event_lines']} | {b['keep']} / {b['replace']} / {b['short']} | "
                 f"{b['keep_s']} / {b['replace_s']} | {pct(m['yes_share'] + m['call_share'])} | {pct(m['bg_share'])} | "
                 f"{pct(m['no_share'])} | {pct(m['speech_share'])} | {m['longest_silence']} s | "
                 f"{pct(c['replace_no_share'])} |")
    L += ["", "Lý do REPLACE (số lần, một câu có thể có nhiều lý do):", ""]
    for h, d in report["halves"].items():
        L.append(f"- hiệp {h}: " + ", ".join(f"{k} {v}" for k, v in d["background"]["replace_reasons"].items()))
    if any("audio" in d for d in report["halves"].values()):
        L += ["", f"Âm thanh thật (sau TTS; giới hạn: trễ ≤ {report['max_late']:g} s, im lặng ≤ 20 s):", "",
              "| Hiệp | Im lặng dài nhất | Câu trễ nhất | Câu trễ > 5 s | Câu bỏ vì quá trễ | Câu NO chèn vào khoảng lặng |",
              "|---|---|---|---|---|---|"]
        for h, d in report["halves"].items():
            if "audio" in d:
                x = d["audio"]
                L.append(f"| {h} | {x['longest_silence']} s | {x['latest']} s | {x['late_over_5s']} | "
                         f"{x['not_said_late']} | {x['gap_fill_lines']} |")
    L += ["", "Đọc kết quả: `timeline/commentary_timeline.txt` (ai nói gì, lúc nào), `background_live.csv` (từng câu "
          "nền của YES và lý do), `video/match_commentary.mp4` (video có giọng bình luận).", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def main(a):
    if a.yes == "vtt" and not a.yes_vtt_dir:
        raise SystemExit("--yes vtt needs --yes_vtt_dir")
    set_voice_defaults(a)
    os.makedirs(a.out, exist_ok=True)
    game = os.path.basename(os.path.normpath(a.metadata))
    pk = R.pre_kickoff_from_metadata(a.metadata)
    if pk is None:
        raise SystemExit(f"no lineups.csv in {a.metadata}: the line-up is needed (published ~1 h before kick-off)")
    log(f"== {VERSION} {game}: {pk['home']['team']} - {pk['away']['team']} | yes {a.yes} | no flow {a.no_llm}"
        f"{' (FILL lines too)' if a.fill_llm else ''} | voice {a.tts}")
    video_name = next((n for n in a.video_names if a.video_dir and
                       os.path.exists(os.path.join(a.video_dir, n.format(half=a.halves[0])))), None)
    if a.tts != "none" and a.video_dir and not video_name:
        raise SystemExit(f"no video of half {a.halves[0]} in {a.video_dir} ({', '.join(a.video_names)})")

    yes = run_yes(a, pk, game)
    half_lens = [yes[h][1] if h in yes else other_half_len(a, h) for h in (1, 2)]
    # (v8.39) the pool is made for both halves; one made with other half lengths (e.g. by a --halves 1 run before
    # v8.39: half 2 = 46 min instead of 58) is made again, else the end of a half would have no no-flow line
    pool_path = os.path.join(a.out, "no", game, "commentary_timeline.json")
    if os.path.exists(pool_path) and not a.overwrite:
        old = [int(x) for x in json.load(open(pool_path, encoding="utf-8")).get("half_lengths", [])]
        if old != [int(x) for x in half_lens]:
            log(f"no flow: the pool was made for halves of {old} s, the halves are {[int(x) for x in half_lens]} s: "
                f"made again")
            a.overwrite = True
    pool_path = TP.run_no(a, half_lens, os.path.join(a.out, "no"))
    with open(pool_path, encoding="utf-8") as f:
        pool = [c for c in json.load(f)["comments"] if c.get("flow") == "no"]

    checker = FC.LiveBackgroundCheck(pk, a.metadata, a.min_words)
    report = {"version": VERSION, "game": game, "yes": a.yes, "no_llm": a.no_llm, "fill_llm": a.fill_llm,
              "voices": [a.voice_yes, a.voice_no], "no_style": a.no_style, "max_late": a.max_late, "halves": {}}
    comments, bg_rows, said_lens = [], [], list(half_lens)
    for half in a.halves:
        vtt, half_len = yes[half]
        cues = read_vtt(vtt)
        if a.duration:
            cues = [c for c in cues if c["start"] < a.duration]
            half_len = min(half_len, a.duration)
        said_lens[half - 1] = half_len
        lines, st = EL.build(cues, pk, context=a.context, follow=a.follow, dedup=a.dedup)
        sents, bst = FC.judge_half(cues, lines, checker, half, a.context)
        with open(os.path.join(a.out, "yes", f"{half}_events.json"), "w", encoding="utf-8") as f:
            json.dump({"stats": st, "lines": lines}, f, indent=1, ensure_ascii=False)
        with open(os.path.join(a.out, "yes", f"{half}_background.json"), "w", encoding="utf-8") as f:
            json.dump({"stats": bst, "sentences": sents}, f, indent=1, ensure_ascii=False)
        kept = [s for s in sents if s["decision"] == "KEEP"]
        m, tl = LSF.simulate(lines, kept, pool, half, half_len, a)
        types = {ln["text"]: ln["types"] for ln in lines}
        for c in tl:
            t = types.get(c["full_text"], []) if c["kind"] == "yes" else []
            c["types"] = t
            c["topic"] = "goal" if (c["kind"] == "call" and c["text"].startswith("Goal")) or "goal" in t else ""
        cov = LSF.replaced_coverage(tl, [s for s in sents if s["decision"] != "KEEP"])
        comments += tl
        for s in sents:
            bg_rows.append({"half": half, "video": TP.mmss(s["t"]), "decision": s["decision"],
                            "words": len(s["text"].split()), "text": s["text"],
                            "said": s["said"] if s["decision"] == "KEEP" else "", "reasons": "; ".join(s["reasons"])})
        report["halves"][half] = {"half_len": half_len, "yes": st, "background": bst, "schedule": m,
                                  "replace_coverage": cov}
        log(f"half {half} ({half_len / 60:.1f} min): {st['event_lines']} event lines | background {bst['sentences']} "
            f"sentences: KEEP {bst['keep']} ({bst['keep_s']} s), REPLACE {bst['replace']} ({bst['replace_s']} s), "
            f"SHORT {bst['short']} | reasons: " + ", ".join(f"{k} {v}" for k, v in bst["replace_reasons"].items()))
        log(f"  said: events {m['yes_said']} + calls {m['call_said']} ({100 * (m['yes_share'] + m['call_share']):.0f}%"
            f" of the time), yes background {m['bg_said']} ({100 * m['bg_share']:.0f}%, {m['bg_dropped']} dropped: "
            f"channel busy), no {m['no_said']} ({100 * m['no_share']:.0f}%, {m['no_cut']} cut by an event or a yes sentence) | speech "
            f"{100 * m['speech_share']:.0f}%, longest silence {m['longest_silence']} s | REPLACE seconds with speech "
            f"{pct(cov['replace_spoken_share'])}, by the no flow {pct(cov['replace_no_share'])}")

    tl_dir = os.path.join(a.out, "timeline")
    os.makedirs(tl_dir, exist_ok=True)
    timeline = write_timeline(tl_dir, game, said_lens, comments, a)
    with open(os.path.join(a.out, "background_live.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["half", "video", "decision", "words", "text", "said", "reasons"])
        w.writeheader()
        w.writerows(bg_rows)
    with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    write_summary(os.path.join(a.out, "summary.md"), game, report)
    log(f"timeline -> {timeline} (+ .txt) | background_live.csv, report.json, summary.md -> {a.out}")
    if a.tts != "none":
        check = run_voice(a, timeline, video_name, comments, pool, game, said_lens)
        for h, ch in check.items():
            ch["gap_fill_lines"] = sum(1 for c in comments if c["half"] == h and c.get("gap_fill"))
            report["halves"][h]["audio"] = ch
            log(f"half {h}, real audio: longest silence {ch['longest_silence']} s ({len(ch['long_gaps'])} over "
                f"{a.max_gap:g} s), latest line {ch['latest']} s, {ch['late_over_5s']} lines > 5 s late, "
                f"{ch['not_said_late']} not said (too late), {ch['gap_fill_lines']} lines added in silences")
        with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1, ensure_ascii=False)
        write_summary(os.path.join(a.out, "summary.md"), game, report)
    log("DONE")


def parser():
    p = ArgumentParser(description="Test pipeline fill: yes flow (events + background that is not wrong) + no flow in "
                                   "the gaps and in place of the wrong background -> voice -> video")
    p.add_argument("--metadata", required=True, help="metadata folder of the match (lineups.csv, match_info.csv ...)")
    p.add_argument("--out", required=True)
    p.add_argument("--video_dir", default=None, help="folder with the videos of the two halves (for the video)")
    p.add_argument("--video_names", nargs="+", default=["{half}_720p.mp4", "{half}_720p.mkv", "{half}_224p.mp4"])
    p.add_argument("--halves", type=int, nargs="+", default=[1, 2])
    p.add_argument("--duration", type=float, default=0, help="only the first N s of each half (0 = whole half)")
    p.add_argument("--yes", choices=["vtt", "fake"], default="vtt",
                   help="vtt = the .vtt of SoccerNarrate (scripts/fpt_yes_run.sh); fake = no model (test)")
    p.add_argument("--yes_vtt_dir", default=None, help="folder with 1_720p.vtt / 2_720p.vtt")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fake_crash_after", type=int, default=0)
    p.add_argument("--context", type=int, default=2)
    p.add_argument("--follow", type=int, default=3)
    p.add_argument("--dedup", type=float, default=10.0)
    p.add_argument("--min_words", type=int, default=3, help="a background piece shorter than this is not said")
    p.add_argument("--no_llm", choices=["template", "openai", "openrouter", "gemini"], default="template",
                   help="who writes the no-flow lines (openai = gpt-4o-mini, needs OPENAI_API_KEY, paid; (v8.45) "
                        "openrouter = the same model through OpenRouter, needs OPENROUTER_API_KEY)")
    p.add_argument("--openai_model", default="gpt-4o-mini")
    p.add_argument("--fill_llm", action="store_true", help="the LLM also writes the FILL lines (most of the lines)")
    p.add_argument("--fill_reuse", type=float, default=600)
    p.add_argument("--no_extra", default="", help="more options for commentary/no_flow_v2.py")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--overwrite", action="store_true", help="make the no-flow pool again (the .vtt are copies)")
    LSF.add_args(p)
    p.add_argument("--tts", choices=["none", "openai", "openrouter", "fake"], default="none",
                   help="openai = gpt-4o-mini-tts (OPENAI_API_KEY, paid per character); (v8.44) openrouter = a TTS "
                        "model of OpenRouter, default google/gemini-3.8-flash-tts (OPENROUTER_API_KEY); fake = tones")
    p.add_argument("--tts_model", default=None,
                   help="default gpt-4o-mini-tts (openai) / google/gemini-3.8-flash-tts (openrouter)")
    p.add_argument("--voice_yes", default=None, help="voice of SoccerNarrate's lines; default ash (openai) / Puck "
                                                     "(openrouter Gemini: Puck, Fenrir, Charon, Orus ...)")
    p.add_argument("--voice_no", default=None,
                   help="voice of the no flow; default = --voice_yes (v8.41: one voice for every line)")
    p.add_argument("--tts_workers", type=int, default=8, help="clips made at the same time")
    p.add_argument("--tts_start", default=None, help="voice only from this time of the half (MM:SS)")
    p.add_argument("--tts_end", default=None, help="... to this time (MM:SS)")
    p.add_argument("--original_volume", type=float, default=0.0,
                   help="(v8.50) the video's own sound under the voice; 0 = off (default): it has the real commentator")
    p.add_argument("--no_style", choices=["yes", "presenter"], default="yes",
                   help="(v8.41) speaking style of the no lines: yes = that of the yes lines (lively play-by-play), "
                        "presenter = the presenter style of voice/tts_v2.py (slower)")
    p.add_argument("--max_late", type=float, default=20.0,
                   help="(v8.41) a line that would start more than this many s after its time is not said")
    p.add_argument("--max_late_fill", type=float, default=6.0,
                   help="(v8.41) ... for the no lines and the yes background (they make room for the events)")
    p.add_argument("--max_gap", type=float, default=15.0,
                   help="(v8.41) a silence of the real audio longer than this gets more no lines (limit 20 s)")
    p.add_argument("--gap_wait", type=float, default=2.0, help="(v8.41) s of silence before such an added line")
    p.add_argument("--gap_passes", type=int, default=3, help="(v8.41) times the silences are checked and filled")
    p.add_argument("--fake_wps", type=float, default=2.6, help="--tts fake: speech rate of the tones (test)")
    return p


if __name__ == "__main__":
    main(parser().parse_args())
