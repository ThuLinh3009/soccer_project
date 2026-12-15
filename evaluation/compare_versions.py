"""(v8.43) The same scores for every version of the fill test (pipeline/test_pipeline_fill.py) on one match, side by
side: what SoccerNarrate SAID (the .vtt of the model) and what each version made HEARD (the clips, at the time they
are really played).

YES (events, vs the FIFA timeline: pipeline/check_yes.py, same truth, same windows, same video offsets)
    recall          real events (all types FIFA logs) with a yes line of that type heard in [v - 10 s, v + 20 s]
    recall@5/10     ... heard at most 5 / 10 s after the event
    latency p50/p90 heard time - event time, of the events caught
    precision       event lines heard that match a real event of their type (only lines whose types FIFA logs in
                    full count as wrong: a corner FIFA did not log is CHECK, not wrong)
    goal lines      event lines naming a goal, and how many were real goals
    short calls     the "Goal!" / "Penalty!" / "Red card!" clips said before the line (versions only)
    model row       the same on the .vtt, exactly as pipeline/check_yes.py (BAO_CAO_YES_Brazil_Norway.md): recall on
                    every mention in the text stream, latency = when the text arrives, precision on the event lines
NO
    LLM share, leak check (from run.log); no lines heard, share of the time; repeats (the same line heard again);
    distinct facts heard (facts of each line from the pool)
Voice / schedule
    speech share, longest silence, latest line, lines > 5 s late, lines not said (too late), clips at the 1.25x cap,
    measured words per second
Background of SoccerNarrate: KEEP / REPLACE / SHORT, kept sentences heard

(v8.46) --labels_dir: a SoccerNet test game. The truth is its Labels-v2.json (17 classes, video times, ~1 s precise)
instead of the FIFA timeline: offsets 0, and every Labels-v2 type is logged in full (precision on all of them).

usage (repo root):
    python -m evaluation.compare_versions --metadata "../video_test/metadata/<match>" --offset 1=12,2=0 \
        --model_vtt "<yes_v8.37>/<match>" --version v8.39="<out>/full" --version v8.40="<out>/full_ash" ... \
        --out "<out>/version_metrics"
    python -m evaluation.compare_versions --metadata "../video_test/metadata/<SoccerNet match>" \
        --labels_dir "../video_test/england_epl/2015-2016/<match>" --model_vtt "<yes>/<match>" \
        --version v8.46="<fill out>/<match>" --out "<fill out>/version_metrics"
"""
import csv
import json
import os
import re
import statistics
from argparse import ArgumentParser
from collections import Counter

from pipeline import check_yes as CY
from yes_flow import event_lines as EL
from yes_flow import roster as R
from yes_flow.vtt import read_vtt
from yes_flow.yes_events import stream

CALL_TYPES = {"goal!": ["goal"], "penalty!": ["penalty"], "red card!": ["red"]}


def pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def q(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))], 1)


def truth_of(meta, labels_dir=None):
    """-> (events, source, cover): FIFA timeline, or (v8.46) the SoccerNet labels of the game (Labels-v2, video
    times: offsets 0; every Labels-v2 class is logged in full, so a line of such a type with no event is wrong)"""
    if labels_dir:
        evs, _, source = CY.read_soccernet(labels_dir)
        return CY.merge_truth(evs), source, CY.COVER_V2
    info = {r["field"]: r["value"] for r in R._read_csv(os.path.join(meta, "match_info.csv"))}
    evs, source = CY.read_fifa(meta, info.get("home_team", ""))
    return CY.merge_truth(evs), source, CY.COVER_FIFA


def score_events(lines, truth, off, end, before=10.0, after=20.0, mentions=None, cover=None):
    """lines: [{s (time heard / said), types, new_types}] of one half; truth: the half's real events;
    mentions: [{s, types}] used for recall instead of lines (the model row: every mention in the .vtt, as check_yes).
    -> dict of counts and lists"""
    lines = sorted(lines, key=lambda x: x["s"])
    pool = sorted(mentions, key=lambda x: x["s"]) if mentions is not None else lines
    caught, lat, n_real = 0, [], 0
    for e in truth:
        v = e["t"] + off
        if not e["types"] or v < 0 or v > end:
            continue
        n_real += 1
        acc = set(e["types"]) | ({"goal"} if "shot" in e["types"] else set())
        hit = next((x for x in pool if v - before <= x["s"] <= v + after and acc & set(x["types"])), None)
        if hit:
            caught += 1
            lat.append(hit.get("arrive", hit["s"]) - v)
    ok = bad = check = 0
    goal_lines = goal_real = calls = calls_real = 0
    for x in lines:
        if not x["new_types"]:
            continue
        if x.get("call"):  # "Goal!" / "Penalty!" / "Red card!": its own count, not an event line
            ty = x["new_types"][0]
            calls += 1
            calls_real += any(ty in e["types"] and x["s"] - after <= e["t"] + off <= x["s"] + before for e in truth)
            continue
        marks = []
        for ty in x["new_types"]:
            acc = {"shot", "goal", "penalty"} if ty == "shot" else {ty}
            m = next((e for e in truth if acc & set(e["types"]) and x["s"] - after <= e["t"] + off <= x["s"] + before),
                     None)
            marks.append("OK" if m else "NOT_REAL" if (cover or CY.COVER_FIFA).get(ty) == CY.FULL else "CHECK")
            if ty == "goal":
                goal_lines += 1
                goal_real += bool(m)
        if "OK" in marks:
            ok += 1
        elif all(m == "NOT_REAL" for m in marks):
            bad += 1
        else:
            check += 1
    return {"real": n_real, "caught": caught, "lat": lat, "ok": ok, "not_real": bad, "check": check,
            "goal_lines": goal_lines, "goal_real": goal_real, "calls": calls, "calls_real": calls_real,
            "within5": sum(1 for x in lat if x <= 5), "within10": sum(1 for x in lat if x <= 10)}


def merge(rows):
    out = Counter()
    lat = []
    for r in rows:
        for k, v in r.items():
            if k == "lat":
                lat += v
            else:
                out[k] += v
    out = dict(out)
    out["lat"] = lat
    return out


def yes_cols(s):
    return {"YES recall %": pct(s["caught"], s["real"]), "YES recall@5s %": pct(s["within5"], s["real"]),
            "YES recall@10s %": pct(s["within10"], s["real"]),
            "YES latency p50 s": q(s["lat"], 0.5), "YES latency p90 s": q(s["lat"], 0.9),
            "YES precision %": pct(s["ok"], s["ok"] + s["not_real"]),
            "YES event lines (OK/wrong/check)": f"{s['ok']}/{s['not_real']}/{s['check']}",
            "goal lines real/total": f"{s['goal_real']}/{s['goal_lines']}",
            "short calls heard real/total": f"{s['calls_real']}/{s['calls']}" if s["calls"] else ""}


def model_row(model_dir, truth, offsets, halves, meta, cover=None):
    pk = R.pre_kickoff_from_metadata(meta)
    rows = []
    ends = {}
    for h in halves:
        p = os.path.join(model_dir, f"{h}_720p.vtt")
        if not os.path.exists(p):
            continue
        cues = read_vtt(p)
        ends[h] = max(c["end"] for c in cues)
        lines, _ = EL.build(cues, pk, context=2, follow=3, dedup=10.0)
        ls = [{"s": ln["event_t"], "types": ln["types"], "new_types": ln["new_types"]} for ln in lines]
        ms = [{"s": c["t"], "arrive": c["arrive"], "types": c["types"]} for c in stream(cues)]
        rows.append(score_events(ls, [e for e in truth if e["half"] == h], offsets[h], ends[h], mentions=ms,
                                 cover=cover))
    return yes_cols(merge(rows))


def version_row(path, truth, offsets, halves, game, cover=None):
    rep = json.load(open(os.path.join(path, "report.json"), encoding="utf-8"))
    audio = json.load(open(os.path.join(path, "video", "audio_timeline.json"), encoding="utf-8"))
    tl = json.load(open(os.path.join(path, "timeline", "commentary_timeline.json"), encoding="utf-8"))
    half_lens = tl.get("half_lengths", [0, 0])
    log = open(os.path.join(path, "run.log"), encoding="utf-8", errors="replace").read() \
        if os.path.exists(os.path.join(path, "run.log")) else ""
    pool_p = os.path.join(path, "no", game, "commentary_timeline.json")
    facts_of, src_of, pool = {}, {}, []
    if os.path.exists(pool_p):
        pool = [c for c in json.load(open(pool_p, encoding="utf-8"))["comments"] if c.get("flow") == "no"]
        for c in pool:
            facts_of[c["text"]] = tuple(c.get("facts") or [c.get("fact") or c.get("code", "")])
            src_of[c["text"]] = c.get("source", "")
    pool_reused = "pool already made" in log
    ev_rows, out = [], {}
    heard = {"yes": 0, "bg": 0, "no": 0}
    secs = Counter()
    speech, longest, latest, late5, cap = 0.0, 0.0, 0.0, 0, 0
    no_texts, no_facts, no_llm = [], [], 0
    for h in halves:
        ev = json.load(open(os.path.join(path, "yes", f"{h}_events.json"), encoding="utf-8"))["lines"]
        by_text = {}
        for ln in ev:
            by_text.setdefault(ln["text"], ln)
        clips = sorted((c for c in audio["clips"] if c["half"] == h), key=lambda c: c["start"])
        ls = []
        for c in clips:
            kind = "no" if c["flow"] == "no" else "bg" if c.get("code") == "BG" else "yes"
            heard[kind] += 1
            secs[kind] += c["duration"]
            if kind == "yes":
                call = CALL_TYPES.get(c["text"].strip().lower())
                ln = by_text.get(c["text"])
                if call:
                    ls.append({"s": c["start"], "types": call, "new_types": call, "call": True})
                elif ln:
                    ls.append({"s": c["start"], "types": ln["types"], "new_types": ln["new_types"]})
            if kind == "no":
                no_texts.append(c["text"])
                f = facts_of.get(c["text"])
                if f:
                    no_facts.append(f)
                no_llm += src_of.get(c["text"], "") not in ("", "template")
            latest = max(latest, c.get("shift", 0.0))
            late5 += c.get("shift", 0.0) > 5
            cap += c.get("speed", 1.0) >= 1.24
        end = half_lens[h - 1] if h - 1 < len(half_lens) else max((c["end"] for c in clips), default=0)
        ev_rows.append(score_events(ls, [e for e in truth if e["half"] == h], offsets[h], end, cover=cover))
        cur = 0.0
        for c in clips:
            if c["start"] > cur:
                longest = max(longest, c["start"] - cur)
            speech += max(0.0, c["end"] - max(c["start"], cur))
            cur = max(cur, c["end"])
        longest = max(longest, end - cur)
    total = sum(half_lens[h - 1] for h in halves)
    out.update(yes_cols(merge(ev_rows)))
    leak = re.search(r"LIVE leak check: (\d+)", log)
    rep_halves = rep["halves"]
    b = [rep_halves[str(h)]["background"] if str(h) in rep_halves else rep_halves[h]["background"] for h in halves]
    n_clips = sum(heard.values())
    out.update({
        "BG KEEP/REPLACE/SHORT": "/".join(str(sum(x[k] for x in b)) for k in ("keep", "replace", "short")),
        "BG kept heard": heard["bg"],
        "NO pool lines (LLM %)": f"{len(pool)} ({pct(sum(c.get('source') not in ('', 'template') for c in pool), len(pool))})"
        + (" reused" if pool_reused else ""),
        "NO pool distinct facts": len({k for c in pool for k in facts_of[c["text"]] if k}),
        "NO leak flags (run.log)": int(leak.group(1)) if leak else "same pool" if pool_reused else None,
        "NO heard by LLM %": pct(no_llm, heard["no"]),
        "NO lines heard": heard["no"], "NO repeats heard": len(no_texts) - len(set(no_texts)),
        "NO distinct facts heard": len({k for f in no_facts for k in f if k}),
        "time share YES events %": pct(secs["yes"], total), "time share YES bg %": pct(secs["bg"], total),
        "time share NO %": pct(secs["no"], total), "speech share %": pct(speech, total),
        "longest silence s": round(longest, 1), "latest line s": round(latest, 1), "lines > 5 s late": late5,
        "not said (too late)": len(audio.get("skipped_late", [])),
        "clips at 1.25x cap %": pct(cap, n_clips),
        "words/s measured": ", ".join(f"{k} {v}" for k, v in (audio.get("words_per_second") or {}).items())})
    return out


def main(a):
    truth, source, cover = truth_of(a.metadata, a.labels_dir)
    if a.labels_dir:  # Labels-v2 positions are video times: no offset
        a.offset = "1=0,2=0"
    offsets = {int(k): float(v) for k, v in (x.split("=") for x in a.offset.split(","))}
    game = os.path.basename(os.path.normpath(a.metadata))
    rows = []
    if a.model_vtt:
        r = model_row(a.model_vtt, truth, offsets, a.halves, a.metadata, cover)
        rows.append({"version": a.model_label, **r})
    for spec in a.version:
        name, path = spec.split("=", 1)
        rows.append({"version": name, **version_row(path, truth, offsets, a.halves, game, cover)})
    cols = ["version"] + list(dict.fromkeys(k for r in rows for k in r if k != "version"))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "version_metrics.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    json.dump({"truth": source, "offsets": offsets, "rows": rows}, open(os.path.join(a.out, "version_metrics.json"),
                                                                       "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    # transposed markdown: one column per version
    md = ["| metric | " + " | ".join(r["version"] for r in rows) + " |",
          "|---|" + "---|" * len(rows)]
    for c in cols[1:]:
        md.append(f"| {c} | " + " | ".join("" if r.get(c) is None else str(r.get(c)) for r in rows) + " |")
    text = "\n".join(md)
    with open(os.path.join(a.out, "version_metrics.md"), "w", encoding="utf-8") as f:
        f.write(f"Truth: {source}; video offsets {offsets}\n\n{text}\n")
    print(text)


def parser():
    p = ArgumentParser(description="scores of every version of the fill test on one match")
    p.add_argument("--metadata", required=True)
    p.add_argument("--offset", default="1=12,2=0", help="video second = match second + offset (as check_yes found)")
    p.add_argument("--labels_dir", default=None,
                   help="(v8.46) SoccerNet game folder with Labels-v2.json (+ Labels-caption.json): the truth instead "
                        "of the FIFA timeline of --metadata (offsets 0: Labels-v2 is in video time)")
    p.add_argument("--model_vtt", default=None, help="folder with 1_720p.vtt / 2_720p.vtt of SoccerNarrate")
    p.add_argument("--model_label", default="v8.37 model (.vtt)")
    p.add_argument("--version", action="append", default=[], help="name=output folder of a fill run")
    p.add_argument("--halves", type=int, nargs="+", default=[1, 2])
    p.add_argument("--out", required=True)
    return p


if __name__ == "__main__":
    main(parser().parse_args())
