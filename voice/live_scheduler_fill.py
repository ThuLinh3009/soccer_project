"""Live speech scheduler with the yes background kept (v8.38, pipeline/test_pipeline_fill.py).

New module next to voice/live_scheduler.py (v8.7 / v8.28, unchanged). Same one voice channel, same steps of 0.1 s,
no look-ahead (at time t only what has arrived is known). Three kinds of speech instead of two:

    yes events      event lines of SoccerNarrate (yes_flow/event_lines.py), P1-P4: as policy "events" of
                    live_scheduler.py: each one cuts a no line at the next phrase boundary; a goal / penalty / red card
                    is first called ("Goal!") and the no flow then stays quiet for --p1_quiet s
    yes background  SoccerNarrate's background sentences that the live check kept (pipeline/fill_check.py, KEEP):
                    said when the channel is free; a kept sentence cuts a no FILL line at its next phrase boundary
                    (--bg_cuts_no, default on: the yes flow sees the picture, the no flow only fills), never an event
                    line or a mandatory no line; dropped when it could not start within --bg_expire s
    no              lines of the no flow (commentary/no_flow_v2.py --no_events --live --continuous, gpt-4o-mini):
                    they fill every silence: the seconds where SoccerNarrate said nothing, the seconds of the
                    background sentences it said WRONG (REPLACE: never said), and the seconds of the short pieces

The no flow starts a line when the channel is free, nothing of the yes flow waits, the yes flow stopped talking
--gap_after_yes s ago and the line fits: at most --max_len_hot s after a P1-P3 event (20 s), at most --max_len_bg s
while SoccerNarrate is talking background that is kept (a kept sentence in the last --bg_recent s: it has the
picture, the no line must not hold the channel long), else --max_len s.

Metrics per half: speech share per kind, longest silence, kept background said / dropped, and for the REPLACE
sentences the share of their seconds that got speech (and how much of it was the no flow).
"""
import re
import statistics
from collections import defaultdict

from voice.live_scheduler import CALLS, EXPIRE, cut_point, fmt, word_times

# (v8.41) a FILL line that speaks of the clock is never said before its time (pulled forward to end a silence)
CLOCK = re.compile(r"\b(minutes?|stoppage|added time|half[- ]time|first half|second half|kick[- ]?off|whistle|"
                   r"break|interval|restart|start of|end of|so far|still)\b", re.I)


def sentence_end(item, t):
    """Index of the last word of the sentence being said at time t (the next word ending with . ! ?), or None when
    that is the last word of the line (nothing to cut)."""
    ends, words = item["word_ends"], item["words_list"]
    now = next((i for i, e in enumerate(ends) if e >= t), len(ends) - 1)
    for i in range(now, len(words) - 1):
        if words[i][-1:] in ".!?":
            return i
    return None


def simulate(events, background, pool, half, half_len, a):
    """events: event lines (t, arrive, text, priority, new_types); background: kept background sentences (t, arrive,
    said); pool: no-flow lines of commentary_timeline.json (flow == 'no'). -> (metrics, timeline)"""
    dt = 0.1
    items = []
    for c in events:
        ready = c["arrive"] + a.tts_latency
        prio = c["priority"]
        items.append({"kind": "yes", "ready": ready, "arrive": c["arrive"], "t": c["t"], "text": c["text"],
                      "priority": prio, "dur": len(c["text"].split()) / a.wps_yes + 0.15,
                      "deadline": ready + EXPIRE[prio], "new_p1": [x for x in c["new_types"] if x in CALLS]})
        if items[-1]["new_p1"]:
            typ = items[-1]["new_p1"][0]
            items.append({"kind": "call", "ready": c["arrive"], "arrive": c["arrive"], "t": c["t"],
                          "text": CALLS[typ], "priority": 0, "dur": 0.8, "deadline": c["arrive"] + EXPIRE[0],
                          "new_p1": [typ]})
    for b in background:
        ready = b["arrive"] + a.tts_latency
        items.append({"kind": "bg", "ready": ready, "arrive": b["arrive"], "t": b["t"], "text": b["said"],
                      "priority": 5, "dur": len(b["said"].split()) / a.wps_yes + 0.15,
                      "deadline": ready + a.bg_expire, "new_p1": []})
    items.sort(key=lambda x: (x["ready"], x["priority"]))
    no_lines = sorted(({"kind": "no", "eligible": float(l["second"]), "text": l["text"], "code": l.get("code", ""),
                        "mandatory": bool(l.get("mandatory")), "priority": 9,
                        "dur": len(l["text"].split()) / a.wps_no} for l in pool if l["half"] == half),
                      key=lambda x: x["eligible"])
    pending, segs, dropped, dropped_no = [], [], [], 0
    speaking, k_it, k_no = None, 0, 0
    last_yes_end, last_p1, last_hot, last_bg = -1e9, -1e9, -1e9, -1e9
    last_end = 0.0  # (v8.41) end of the last speech of any kind
    t, end_t = 0.0, half_len + 60
    while t < end_t:
        while k_it < len(items) and items[k_it]["ready"] <= t:
            it = items[k_it]
            k_it += 1
            pending.append(it)
            if it["priority"] <= 3:
                last_hot = t
            if it["kind"] == "bg":
                last_bg = t
            if it["new_p1"] and it["kind"] != "call":
                last_p1 = t
        for it in [x for x in pending if x["deadline"] < t]:
            pending.remove(it)
            dropped.append(it)
        # an event (P1-P4) cuts a no line at the next phrase boundary; (--bg_cuts_no) a kept background sentence
        # cuts a FILL line of the no flow too (not a mandatory one: welcome, half-time...), but only at the end of
        # one of its sentences, never in the middle ("Ismail Elfath [cut]"): else it waits for the line to end
        if speaking and speaking["kind"] == "no" and not speaking.get("event_cut"):
            i = None
            if any(x["priority"] <= 4 for x in pending):  # also after a background cut further on
                i = cut_point(speaking, t)
                speaking["event_cut"] = True
            elif a.bg_cuts_no and not speaking["mandatory"] and not speaking.get("cut") and \
                    any(x["kind"] == "bg" for x in pending):
                i = sentence_end(speaking, t)
            if i is not None and i + 1 <= speaking["said_words"]:
                speaking["said_words"] = i + 1
                speaking["end"] = min(speaking["end"], speaking["word_ends"][i] + a.fade)
                speaking["cut"] = speaking["said_words"] < len(speaking["words_list"])
        if speaking and t >= speaking["end"]:
            segs.append(dict(speaking))
            if speaking["kind"] != "no":
                last_yes_end = speaking["end"]
            last_end = speaking["end"]
            speaking = None
        if speaking is None:
            if pending:
                it = min(pending, key=lambda x: (x["priority"], x["ready"]))
                pending.remove(it)
                speaking = dict(it, start=t, end=t + it["dur"])
            elif t - last_yes_end >= a.gap_after_yes and t - last_p1 >= a.p1_quiet:
                while k_no < len(no_lines) and no_lines[k_no].get("done"):
                    k_no += 1
                limit = a.max_len_hot if t - last_hot < 20 else a.max_len_bg if t - last_bg < a.bg_recent \
                    else a.max_len
                # (v8.41) the channel has been quiet --max_quiet s: any length (the limits above left silences of
                # 26 s when only long lines were due)
                quiet = a.max_quiet and t - last_end >= a.max_quiet
                if quiet:
                    limit = float("inf")
                choice = None
                for ln in no_lines[k_no:]:
                    if ln["eligible"] > t:
                        break
                    if ln.get("done"):
                        continue
                    if not ln["mandatory"] and t - ln["eligible"] > a.stale:
                        ln["done"], ln["dropped"] = True, True
                        dropped_no += 1
                        continue
                    if ln["mandatory"] or ln["dur"] <= limit:
                        choice = ln
                        break
                if choice is None and quiet:
                    # (v8.41) nothing due yet: the next FILL line planned in the next --pull s is said now (lines
                    # from pre-kickoff data, the time they were planned for is no fact of the match; not a line that
                    # speaks of the clock, not a mandatory one: welcome, half-time...)
                    for ln in no_lines[k_no:]:
                        if ln["eligible"] > t + a.pull:
                            break
                        if ln.get("done") or ln["mandatory"] or CLOCK.search(ln["text"]):
                            continue
                        choice = ln
                        choice["pulled"] = True
                        break
                if choice:
                    choice["done"] = True
                    words = choice["text"].split()
                    speaking = dict(choice, start=t, end=t + choice["dur"], words_list=words,
                                    word_ends=word_times(words, t, a.wps_no), said_words=len(words), cut=False,
                                    ready=choice["eligible"])
        t = round(t + dt, 1)
    if speaking:
        segs.append(speaking)
    return metrics(segs, dropped, dropped_no, items, no_lines, half_len), timeline(segs, half)


def covered(segs, lo, hi, kinds=None):
    """seconds of [lo, hi) with speech (of these kinds)"""
    tot = 0.0
    for s in segs:
        if kinds and s["kind"] not in kinds:
            continue
        tot += max(0.0, min(hi, s["end"]) - max(lo, s["start"]))
    return tot


def metrics(segs, dropped, dropped_no, items, no_lines, half_len):
    m = {"half_len": half_len, "segments": len(segs)}
    for kind in ("call", "yes", "bg", "no"):
        ss = [s for s in segs if s["kind"] == kind]
        m[f"{kind}_said"] = len(ss)
        m[f"{kind}_s"] = round(sum(s["end"] - s["start"] for s in ss), 1)
        m[f"{kind}_share"] = round(m[f"{kind}_s"] / max(half_len, 1), 3)
        if kind != "no":
            m[f"{kind}_dropped"] = sum(1 for d in dropped if d["kind"] == kind)
    waits = defaultdict(list)
    for s in segs:
        if s["kind"] in ("yes", "call"):
            waits[s["priority"]].append(s["start"] - s["ready"])
    for p in range(0, 5):
        w = waits.get(p, [])
        m[f"P{p}_wait_p50"] = round(statistics.median(w), 2) if w else None
    no_segs = [s for s in segs if s["kind"] == "no"]
    m["no_cut"] = sum(1 for s in no_segs if s.get("cut"))
    m["no_dropped_stale"] = dropped_no
    m["no_pulled"] = sum(1 for s in no_segs if s.get("pulled"))
    m["mandatory_total"] = sum(1 for l in no_lines if l["mandatory"])
    m["mandatory_said"] = sum(1 for s in no_segs if s["mandatory"])
    busy = sorted((s["start"], min(s["end"], half_len)) for s in segs if s["start"] < half_len)
    talk, gaps, cur = 0.0, [], 0.0
    for s, e in busy:
        if s > cur:
            gaps.append(s - cur)
        talk += max(0.0, e - max(s, cur))
        cur = max(cur, e)
    gaps.append(max(0.0, half_len - cur))
    m["speech_share"] = round(talk / max(half_len, 1), 3)
    m["longest_silence"] = round(max(gaps + [0.0]), 1)
    m["silences_over_5s"] = sum(1 for g in gaps if g > 5)
    return m


def replaced_coverage(segs_tl, replaced):
    """REPLACE sentences of a half: share of their seconds with speech, and with no-flow speech. segs_tl: timeline
    entries (second, est_seconds, flow, kind)."""
    segs = [{"start": c["second"], "end": c["second"] + c["est_seconds"], "kind": c["kind"]} for c in segs_tl]
    total = sum(r["t_last"] + 1 - r["t"] for r in replaced)
    if not total:
        return {"replace_s": 0, "replace_spoken_share": None, "replace_no_share": None}
    spoken = sum(covered(segs, r["t"], r["t_last"] + 1) for r in replaced)
    by_no = sum(covered(segs, r["t"], r["t_last"] + 1, {"no"}) for r in replaced)
    return {"replace_s": round(total), "replace_spoken_share": round(spoken / total, 3),
            "replace_no_share": round(by_no / total, 3)}


def timeline(segs, half):
    out = []
    for s in segs:
        flow = "no" if s["kind"] == "no" else "yes"
        out.append({"half": half, "second": round(s["start"], 2), "gameTime": fmt(half, s["start"]), "flow": flow,
                    "kind": s["kind"],
                    "text": " ".join(s["words_list"][:s["said_words"]]) if s["kind"] == "no" else s["text"],
                    "full_text": s["text"], "cut": bool(s.get("cut")), "priority": s["priority"],
                    "code": s.get("code", "") if s["kind"] == "no" else ("BG" if s["kind"] == "bg" else ""),
                    "mandatory": s.get("mandatory", False), "pulled": bool(s.get("pulled")),
                    "est_seconds": round(s["end"] - s["start"], 2),
                    "wait": round(s["start"] - s["ready"], 2)})
    return out


def add_args(p):
    """settings of this scheduler (pipeline/test_pipeline_fill.py adds them to its parser)"""
    p.add_argument("--wps_yes", type=float, default=2.45,
                   help="words per second of the yes voice (OpenAI ash measured 2.3-2.6; live_scheduler.py used 3.0)")
    p.add_argument("--wps_no", type=float, default=2.45,
                   help="(v8.41: 2.45, was 2.6) ash in the play-by-play style measured 2.45 words/s on the match")
    p.add_argument("--tts_latency", type=float, default=0.5)
    p.add_argument("--fade", type=float, default=0.1)
    p.add_argument("--p1_quiet", type=float, default=8.0, help="s of no-flow silence after a goal / penalty / red")
    p.add_argument("--gap_after_yes", type=float, default=1.0, help="s after the yes flow stops before a no line")
    p.add_argument("--max_len", type=float, default=15.0, help="longest no line (s) when the yes flow is quiet")
    p.add_argument("--max_len_hot", type=float, default=6.0, help="... in the 20 s after a P1-P3 event")
    p.add_argument("--max_len_bg", type=float, default=8.0,
                   help="... while SoccerNarrate talks kept background (a kept sentence in the last --bg_recent s)")
    p.add_argument("--bg_recent", type=float, default=6.0)
    p.add_argument("--bg_expire", type=float, default=4.0,
                   help="a kept background sentence that could not start within this many s is dropped")
    p.add_argument("--no_bg_cut", dest="bg_cuts_no", action="store_false",
                   help="a kept background sentence waits for the no line to end instead of cutting it")
    p.add_argument("--stale", type=float, default=90.0, help="a FILL line older than this many s is dropped")
    p.add_argument("--max_quiet", type=float, default=8.0,
                   help="(v8.41) after this many s without speech a no line of any length is said, or the next FILL "
                        "line planned in the next --pull s (0 = off)")
    p.add_argument("--pull", type=float, default=60.0, help="(v8.41) see --max_quiet")
    return p
