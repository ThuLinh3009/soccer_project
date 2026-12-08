"""Live speech scheduler (v8.7): one voice channel shared by the yes flow (SoccerNarrate, second by second) and the
no flow (pre-kickoff lines), simulated in steps of 0.1 s with NO look-ahead: at time t the scheduler knows only the
yes text that has arrived (end of its second + inference time + TTS start) and the no lines whose time has come.

Inputs
  yes: the .vtt of a half (yes_flow/run_yes.py) -> chunks with an event type and a priority (yes_flow/yes_events.py)
  no:  commentary_timeline.json of commentary/no_flow_v2.py --no_events --live (the pool: lines written before
       kick-off; their "second" is the earliest time they may be said, from the clock only)

Policies (--policies)
  none      never interrupt a no line: every yes item waits (and may expire)
  all       any yes event (P1-P4) interrupts a no line at the next phrase boundary
  events    (v8.28, test pipeline: the yes flow says only its event lines, yes_flow/event_lines.py) every event
            (P1-P4) interrupts a no line at the next phrase boundary; P1 is preceded by the pre-rendered call and the
            no flow stays quiet for --p1_quiet s
  priority  P1 (goal, penalty, red) interrupts at once (phrase boundary within 1 s, 100 ms fade) and is preceded by
            a pre-rendered call ("Goal!"), then the no flow stays quiet for --p1_quiet s; P2 (shot, yellow)
            interrupts a FILL line, and a mandatory line after --p2_wait s; P3 waits (expires after 6 s); P4 / P5
            never interrupt (expire after 3 / 4 s)

The no flow starts a line only when the channel is free, no yes item is waiting, the yes flow stopped talking at
least --gap_after_yes s ago, and the line fits: at most --max_len_hot s if a P1-P3 event came in the last 20 s,
else --max_len s. FILL lines older than --stale s are dropped (said later facts stay in the pool).

Metrics per policy: wait time per priority (p50 / p95), expired yes items, P1 wait and no-flow overrun after a P1
(how long the no line kept talking), share of no lines cut and of their words lost, mandatory lines said, share of
time with speech, longest silence.

usage (one half):
    python -m voice.live_scheduler --yes_vtt ".../1_720p.vtt" --no_timeline ".../commentary_timeline.json" --half 1
batch (all games of a run):
    python -m voice.live_scheduler --runs_root /data/yes_runs --config c1 --no_root /data/no_pool --games eval \
        --out /data/sched
"""
import json
import os
import re
import statistics
from argparse import ArgumentParser
from collections import Counter, defaultdict

from yes_flow import games as G
from yes_flow.vtt import read_vtt
from yes_flow.yes_events import stream

CALLS = {"goal": "Goal!", "penalty": "Penalty!", "red": "Red card!"}
EXPIRE = {0: 3.0, 1: 20.0, 2: 8.0, 3: 6.0, 4: 3.0, 5: 4.0}
BOUNDARY = re.compile(r"[,;:.!?—–-]$")
CONJ = {"and", "but", "while", "who", "which", "with", "as", "so", "after", "before"}


def fmt(half, sec):
    return f"{half} - {int(sec) // 60:02d}:{int(sec) % 60:02d}"


def word_times(words, start, wps):
    """end time of each word, spoken at wps words per second."""
    return [start + (i + 1) / wps for i in range(len(words))]


def cut_point(item, t, max_wait=1.0):
    """Index of the last word to say if the line is cut at time t: the next phrase boundary (punctuation, or before
    a conjunction) within max_wait s, else the word being said now."""
    ends = item["word_ends"]
    words = item["words_list"]
    now = next((i for i, e in enumerate(ends) if e >= t), len(ends) - 1)
    for i in range(now, len(words)):
        if ends[i] - t > max_wait:
            break
        nxt = words[i + 1].lower() if i + 1 < len(words) else ""
        if BOUNDARY.search(words[i]) or nxt in CONJ:
            return i
    return now


def simulate(chunks, pool, half, half_len, policy, a):
    dt = 0.1
    yes_items = []
    for c in chunks:
        ready = c["arrive"] + a.tts_latency
        prio = c["priority"]
        yes_items.append({"kind": "yes", "ready": ready, "arrive": c["arrive"], "t": c["t"], "text": c["text"],
                          "priority": prio, "dur": len(c["text"].split()) / a.wps_yes + 0.15,
                          "deadline": ready + EXPIRE[prio], "new_p1": [x for x in c["new_types"] if x in CALLS]})
        if policy in ("priority", "events") and yes_items[-1]["new_p1"]:
            typ = yes_items[-1]["new_p1"][0]
            yes_items.append({"kind": "call", "ready": c["arrive"], "arrive": c["arrive"], "t": c["t"],
                              "text": CALLS[typ], "priority": 0, "dur": 0.8, "deadline": c["arrive"] + EXPIRE[0],
                              "new_p1": [typ]})
    yes_items.sort(key=lambda x: (x["ready"], x["priority"]))
    no_lines = sorted(({"kind": "no", "eligible": float(l["second"]), "text": l["text"], "code": l.get("code", ""),
                        "mandatory": bool(l.get("mandatory")), "priority": 9,
                        "dur": len(l["text"].split()) / a.wps_no} for l in pool if l["half"] == half),
                      key=lambda x: x["eligible"])
    pending, segs, dropped_yes, dropped_no = [], [], [], 0
    speaking, k_yes, k_no = None, 0, 0
    last_yes_end, last_p1, last_hot = -1e9, -1e9, -1e9
    p1_events = []  # (arrive, no_overrun, wait)
    t, end_t = 0.0, half_len + 60
    while t < end_t:
        while k_yes < len(yes_items) and yes_items[k_yes]["ready"] <= t:
            it = yes_items[k_yes]
            k_yes += 1
            pending.append(it)
            if it["priority"] <= 3:
                last_hot = t
            if it["new_p1"] and it["kind"] != "call":
                last_p1 = t
                over = 0.0
                if speaking and speaking["kind"] == "no":
                    over = None  # filled when the no line stops
                p1_events.append({"arrive": it["arrive"], "no_active": bool(speaking and speaking["kind"] == "no"),
                                  "overrun": over, "wait": None, "item": it})
        for it in [x for x in pending if x["deadline"] < t]:
            pending.remove(it)
            dropped_yes.append(it)
        # interrupt a no line?
        if speaking and speaking["kind"] == "no" and pending and not speaking.get("cut"):
            top = min(pending, key=lambda x: (x["priority"], x["ready"]))
            cut = False
            if policy in ("all", "events"):
                cut = top["priority"] <= 4
            elif policy == "priority":
                if top["priority"] <= 1:
                    cut = True
                elif top["priority"] == 2:
                    cut = not speaking["mandatory"] or t - top["ready"] >= a.p2_wait
            if cut:
                i = cut_point(speaking, t)
                speaking["said_words"] = i + 1
                speaking["end"] = min(speaking["end"], speaking["word_ends"][i] + a.fade)
                speaking["cut"] = speaking["said_words"] < len(speaking["words_list"])
        # end of the current item
        if speaking and t >= speaking["end"]:
            seg = dict(speaking)
            segs.append(seg)
            if seg["kind"] in ("yes", "call"):
                last_yes_end = seg["end"]
            for ev in p1_events:
                if ev["overrun"] is None and seg["kind"] == "no":
                    ev["overrun"] = max(0.0, seg["end"] - ev["arrive"])
            speaking = None
        # start the next item
        if speaking is None:
            if pending:
                it = min(pending, key=lambda x: (x["priority"], x["ready"]))
                pending.remove(it)
                speaking = dict(it, start=t, end=t + it["dur"])
                for ev in p1_events:
                    if ev["wait"] is None and (it is ev["item"] or (it["kind"] == "call" and it["arrive"] == ev["arrive"])):
                        ev["wait"] = t - ev["arrive"]
            elif t - last_yes_end >= a.gap_after_yes and t - last_p1 >= (a.p1_quiet if policy in ("priority", "events") else 0):
                while k_no < len(no_lines) and no_lines[k_no].get("done"):
                    k_no += 1
                limit = a.max_len_hot if t - last_hot < 20 else a.max_len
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
                if choice:
                    choice["done"] = True
                    words = choice["text"].split()
                    speaking = dict(choice, start=t, end=t + choice["dur"], words_list=words,
                                    word_ends=word_times(words, t, a.wps_no), said_words=len(words), cut=False,
                                    ready=choice["eligible"])
        t = round(t + dt, 1)
    if speaking:
        segs.append(speaking)
    # metrics
    m = {"half_len": half_len, "segments": len(segs)}
    waits = defaultdict(list)
    for s in segs:
        if s["kind"] in ("yes", "call"):
            waits[s["priority"]].append(s["start"] - s["ready"])
    for p in range(0, 6):
        w = waits.get(p, [])
        n_drop = sum(1 for d in dropped_yes if d["priority"] == p)
        m[f"P{p}_n"] = len(w) + n_drop
        m[f"P{p}_wait_p50"] = round(statistics.median(w), 2) if w else None
        m[f"P{p}_wait_p95"] = round(sorted(w)[int(0.95 * (len(w) - 1))], 2) if w else None
        m[f"P{p}_expired"] = n_drop
    no_segs = [s for s in segs if s["kind"] == "no"]
    m["no_lines"] = len(no_segs)
    m["no_cut"] = sum(1 for s in no_segs if s.get("cut"))
    m["no_words"] = sum(len(s["words_list"]) for s in no_segs)
    m["no_words_lost"] = sum(len(s["words_list"]) - s["said_words"] for s in no_segs)
    m["no_dropped_stale"] = dropped_no
    m["mandatory_total"] = sum(1 for l in no_lines if l["mandatory"])
    m["mandatory_said"] = sum(1 for s in no_segs if s["mandatory"])
    m["p1_events"] = len(p1_events)
    m["p1_with_no_active"] = sum(1 for e in p1_events if e["no_active"])
    m["p1_waits"] = [round(e["wait"], 2) for e in p1_events if e["wait"] is not None]
    m["p1_no_overrun"] = [round(e["overrun"], 2) for e in p1_events if e["no_active"] and e["overrun"] is not None]
    busy = sorted((s["start"], s["end"]) for s in segs)
    talk, gaps, cur = 0.0, [], 0.0
    for s, e in busy:
        if s > cur:
            gaps.append(s - cur)
        talk += max(0.0, e - max(s, cur))
        cur = max(cur, e)
    m["speech_share"] = round(talk / max(half_len, 1), 3)
    m["longest_silence"] = round(max(gaps + [0.0]), 1)
    timeline = [{"half": half, "second": round(s["start"], 2), "gameTime": fmt(half, s["start"]),
                 "flow": "no" if s["kind"] == "no" else "yes", "kind": s["kind"],
                 "text": " ".join(s["words_list"][:s["said_words"]]) if s["kind"] == "no" else s["text"],
                 "full_text": s["text"], "cut": bool(s.get("cut")), "priority": s["priority"],
                 "code": s.get("code", ""), "mandatory": s.get("mandatory", False),
                 "est_seconds": round(s["end"] - s["start"], 2), "wait": round(s["start"] - s["ready"], 2)}
                for s in segs]
    return m, timeline


def aggregate(ms):
    out = Counter()
    lists = defaultdict(list)
    for m in ms:
        for k, v in m.items():
            if isinstance(v, list):
                lists[k] += v
            elif isinstance(v, (int, float)) and v is not None and not k.endswith(("_p50", "_p95")):
                out[k] += v
    r = {"halves": len(ms), "hours": round(out["half_len"] / 3600, 2)}

    def q(lst, p):
        return round(sorted(lst)[int(p * (len(lst) - 1))], 2) if lst else None
    r["P1_events"] = out["p1_events"]
    r["P1_wait_p50"], r["P1_wait_p95"] = q(lists["p1_waits"], 0.5), q(lists["p1_waits"], 0.95)
    r["P1_no_active_%"] = round(100 * out["p1_with_no_active"] / out["p1_events"], 1) if out["p1_events"] else None
    r["P1_no_overrun_p95"] = q(lists["p1_no_overrun"], 0.95)
    for p in range(2, 6):
        n = out[f"P{p}_n"]
        r[f"P{p}_expired_%"] = round(100 * out[f"P{p}_expired"] / n, 1) if n else None
    r["no_lines"] = out["no_lines"]
    r["no_cut_%"] = round(100 * out["no_cut"] / out["no_lines"], 1) if out["no_lines"] else None
    r["no_words_lost_%"] = round(100 * out["no_words_lost"] / out["no_words"], 1) if out["no_words"] else None
    r["mandatory_said_%"] = round(100 * out["mandatory_said"] / out["mandatory_total"], 1) if out["mandatory_total"] else None
    r["speech_share_%"] = round(100 * sum(m["speech_share"] * m["half_len"] for m in ms) / max(out["half_len"], 1), 1)
    r["longest_silence_max"] = max((m["longest_silence"] for m in ms), default=None)
    return r


def run_half(vtt_path, pool_path, half, a, policies):
    cues = read_vtt(vtt_path)
    chunks = stream(cues)
    half_len = cues[-1]["end"] if cues else 2700
    with open(pool_path, encoding="utf-8") as f:
        pool = [c for c in json.load(f)["comments"] if c.get("flow") == "no"]
    return {p: simulate(chunks, pool, half, half_len, p, a) for p in policies}


def main(a):
    policies = a.policies
    if a.yes_vtt:
        res = run_half(a.yes_vtt, a.no_timeline, a.half, a, policies)
        jobs = [("single", a.half, res)]
    else:
        jobs = []
        for g in G.subset(G.read_list(a.games), a.subset, a.subset_seed):
            match = g.split("/", 2)[2]
            pool = os.path.join(a.no_root, match, "commentary_timeline.json")
            for half in (1, 2):
                vtt = os.path.join(a.runs_root, a.config, G.league_season_dir(g), f"{half}_{a.quality}.vtt")
                if os.path.exists(vtt) and os.path.exists(pool):
                    jobs.append((g, half, run_half(vtt, pool, half, a, policies)))
    if not jobs:
        raise SystemExit("no half found (check --runs_root / --config / --no_root / --games)")
    os.makedirs(a.out, exist_ok=True)
    summary = {}
    for p in policies:
        summary[p] = aggregate([res[p][0] for _, _, res in jobs])
    for g, half, res in jobs:
        name = (G.league_season_dir(g).replace("/", "__") if g != "single" else "single") + f"_h{half}"
        for p in policies:
            m, tl = res[p]
            if p == a.save_policy or a.yes_vtt:
                with open(os.path.join(a.out, f"{name}_{p}.json"), "w", encoding="utf-8") as f:
                    json.dump({"game": g, "half": half, "policy": p, "metrics": m, "comments": tl}, f, indent=1,
                              ensure_ascii=False)
                with open(os.path.join(a.out, f"{name}_{p}.txt"), "w", encoding="utf-8") as f:
                    for c in tl:
                        tag = "CALL" if c["kind"] == "call" else f"P{c['priority']}" if c["flow"] == "yes" else (c["code"] or "NO")
                        f.write(f"{c['gameTime']} +{c['wait']:>4.1f}s [{tag:<5}] {c['text']}"
                                f"{'  [CUT: ' + c['full_text'][len(c['text']):].strip() + ']' if c['cut'] else ''}\n")
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    keys = list(next(iter(summary.values())).keys())
    print(f"{'':22}" + "".join(f"{p:>12}" for p in policies))
    for k in keys:
        print(f"{k:22}" + "".join(f"{str(summary[p][k]):>12}" for p in policies))
    print(f"\n{len(jobs)} halves -> {a.out}")


def parser():
    p = ArgumentParser(description="Live speech scheduler: yes + no flows on one voice, second by second")
    p.add_argument("--yes_vtt", default=None, help="one half: SoccerNarrate .vtt")
    p.add_argument("--no_timeline", default=None, help="one half: no-flow pool (commentary_timeline.json)")
    p.add_argument("--half", type=int, default=1)
    p.add_argument("--runs_root", default=None, help="batch: --out_root of yes_flow/run_yes.py")
    p.add_argument("--config", default="c1")
    p.add_argument("--no_root", default=None, help="batch: --out_dir of no_flow_v2.py (one folder per match)")
    p.add_argument("--games", default="eval")
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--subset_seed", type=int, default=0)
    p.add_argument("--quality", default="720p")
    p.add_argument("--policies", nargs="+", default=["none", "all", "priority"])
    p.add_argument("--save_policy", default="priority", help="batch: write the timelines of this policy")
    p.add_argument("--wps_yes", type=float, default=3.0, help="words per second of the play-by-play voice")
    p.add_argument("--wps_no", type=float, default=2.6)
    p.add_argument("--tts_latency", type=float, default=0.5, help="s from text to first audio (yes lines; the no "
                                                                   "lines and the P1 calls are rendered in advance)")
    p.add_argument("--fade", type=float, default=0.1)
    p.add_argument("--p2_wait", type=float, default=2.0)
    p.add_argument("--p1_quiet", type=float, default=20.0)
    p.add_argument("--gap_after_yes", type=float, default=1.5)
    p.add_argument("--max_len", type=float, default=15.0)
    p.add_argument("--max_len_hot", type=float, default=6.0)
    p.add_argument("--stale", type=float, default=90.0)
    p.add_argument("--out", default=os.path.join("outputs", "live_scheduler"))
    return p


def defaults(**changes):
    """(v8.28) the settings of this module as a namespace (for yes_flow / pipeline code that calls simulate())."""
    a = parser().parse_args([])
    for k, v in changes.items():
        setattr(a, k, v)
    return a


if __name__ == "__main__":
    main(parser().parse_args())
