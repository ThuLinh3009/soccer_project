"""Scores of the yes flow (v8.7): player names (C1) and event detection for the scheduler.

For every configuration (r0, c1, ...) and every half found under --runs_root/<config>/:
  names (two variants: "raw" = as SoccerNarrate said it, "checked" = after the name check of names.py)
    mentions/h        person-like mentions per hour of video
    in_roster         share of mentions matched to a person of the game's pre-kickoff roster (players, coaches,
                      referee) = name precision
    not_in_roster     share of mentions that match nobody of the game (a hallucinated name, or someone outside the
                      game such as a pundit; real commentators also do this: see the "human" row)
    unsure            share between the two thresholds
    on_pitch          of the matched players, share on the pitch at that second (subs from Labels-caption facts:
                      evaluation only)
    scorer_named      share of goals whose scorer is named within [goal - 5 s, goal + 60 s]
    scorer_right      of the goals where some player is named in that window, share where the scorer is among them
    booked_named      the same for yellow / red cards (the booked player)
  events (vs Labels-v2, the same classes as the scheduler's priorities)
    recall            share of Labels-v2 events of a type mentioned in [t - 2 s, t + 15 s]
    precision         share of new yes-flow mentions of a type with a Labels-v2 event of that type in [t - 15, t + 2]
    latency p50       arrival of the first mention - event time (seconds)
  human               (with --asr_jsonl) the same name scores on the real commentators' words of the same halves
                      (SoccerNarrate's cleaned ASR of the 45 eval games): the reference level

Ground truth (scorers, booked players, substitutions) is read here only, never by the runner.
Without Labels-v2.json the event times fall back to the Labels-caption annotations (minute-level, flagged).

usage:
    python -m yes_flow.evaluate --runs_root /data/yes_runs --configs r0 c1 --labels_root /data/SoccerNet \
        --games eval --asr_jsonl /data/snd/sft/soccernet_test_with_seeks.jsonl --out /data/yes_eval
"""
import csv
import json
import os
import re
import statistics
from argparse import ArgumentParser
from collections import Counter, defaultdict

from yes_flow import games as G
from yes_flow import names as N
from yes_flow import roster as R
from yes_flow.vtt import read_vtt
from yes_flow.yes_events import LABELS_V2, PRIORITY, stream

KEY_TYPES = ["goal", "penalty", "red", "shot", "yellow", "corner", "freekick", "foul", "offside", "sub", "throwin",
             "out", "clearance"]


def game_time(s):
    """'2 - 35:55' -> (2, 2155.0)"""
    m = re.match(r"\s*(\d)\s*-\s*(\d+):(\d+)", s or "")
    return (int(m.group(1)), int(m.group(2)) * 60 + int(m.group(3))) if m else (None, None)


def minute_to_half_sec(txt):
    """facts time "63'" / "45+2'" / "90+1'" -> (half, second in the half), about the middle of that minute."""
    m = re.match(r"\s*(\d+)(?:\+(\d+))?", txt or "")
    if not m:
        return None, None
    base, extra = int(m.group(1)), int(m.group(2) or 0)
    if base <= 45:
        return 1, (base - 1 + extra) * 60 + 30
    return 2, (base - 46 + extra) * 60 + 30


def truth(cap, labels_v2):
    """Evaluation-only facts of a game: goals [(half, t, scorer_id)], cards [(half, t, player_id)], substitutions
    {player_id: (half, t, 'on'|'off')}, events {half: [(t, type)]} (Labels-v2, else caption annotations)."""
    goals, cards, subs = [], [], {}
    for a in cap.get("annotations", []):
        h, t = game_time(a.get("gameTime"))
        ids = re.findall(r"\[PLAYER_(\w+)\]", a.get("identified", ""))
        if h and a.get("label") == "soccer-ball" and ids:
            goals.append([h, t, ids[0]])
        if h and a.get("label") in ("y-card", "r-card") and ids:
            cards.append([h, t, ids[0]])
    for side in ("home", "away"):
        for p in cap["lineup"][side]["players"]:
            for f in p.get("facts", []):
                if str(f.get("type")) == "6":  # substitution: this player off, linked player on
                    h, t = minute_to_half_sec(f.get("time"))
                    if h:
                        subs[p["hash"]] = (h, t, "off")
                        if f.get("linked_player_hash"):
                            subs[f["linked_player_hash"]] = (h, t, "on")
    events = defaultdict(list)
    if labels_v2:
        for a in labels_v2.get("annotations", []):
            h, _ = game_time(a.get("gameTime"))
            typ = LABELS_V2.get(a.get("label"))
            if h and typ:
                events[h].append((int(a.get("position", 0)) / 1000.0, typ))
        for lst in (goals, cards):  # caption times are minute-level: move them to the nearest Labels-v2 event
            for g in lst:
                kind = "goal" if lst is goals else None
                cands = [t for t, ty in events[g[0]] if (ty == kind if kind else ty in ("yellow", "red"))
                         and g[1] - 150 <= t <= g[1] + 30]
                if cands:
                    g[1] = min(cands, key=lambda t: abs(t - g[1]))
    else:
        cmap = {"soccer-ball": "goal", "y-card": "yellow", "r-card": "red", "corner": "corner",
                "substitution": "sub", "penalty": "penalty"}
        for a in cap.get("annotations", []):
            h, t = game_time(a.get("gameTime"))
            if h and a.get("label") in cmap:
                events[h].append((t, cmap[a["label"]]))
    return goals, cards, subs, events


def on_pitch(person, half, t, subs, starters):
    s = subs.get(person["id"])
    if person["id"] in starters:
        return not (s and s[2] == "off" and (half, t) >= (s[0], s[1]))
    return bool(s and s[2] == "on" and (half, t) >= (s[0], s[1]))


def name_records(chunks, idx, stop, check):
    """Run the name check over the chunks of a half (causal, chunk by chunk). -> [(t, record)]"""
    out, prev = [], ""
    for c in chunks:
        starts = not prev or prev.rstrip()[-1:] in ".!?"
        _, recs = N.check_text(c["text"], idx, stop, starts_sentence=starts)
        for r in recs:
            out.append((c["t"], r))
        prev = c["text"]
    return out


def name_scores(recs, half, pk, truth_, seconds, variant):
    goals, cards, subs, _ = truth_
    people = {p["id"]: p for p in R.people(pk)}
    starters = {p["id"] for s in ("home", "away") for p in pk[s]["starters"]}
    cnt = Counter()
    named = defaultdict(set)  # second -> matched player ids
    for t, r in recs:
        v = r["verdict"]
        if variant == "checked" and v == "unknown":
            continue  # replaced by "the player": no name said
        cnt[v] += 1
        if v == "match" and r["role"] in ("starter", "sub"):
            cnt["player"] += 1
            cnt["on_pitch"] += on_pitch(people[r["id"]], half, t, subs, starters)
            named[int(t)].add(r["id"])
    out = {"seconds": seconds, "mentions": sum(cnt[k] for k in ("match", "unknown", "unsure")), **cnt}
    for key, lst in (("goal", goals), ("card", cards)):
        n = hit = with_name = right = 0
        for h, t, pid in lst:
            if h != half:
                continue
            n += 1
            ids = set().union(*[named.get(s, set()) for s in range(int(t) - 5, int(t) + 61)])
            hit += pid in ids
            if ids:
                with_name += 1
                right += pid in ids
        out.update({f"{key}s": n, f"{key}_named": hit, f"{key}_with_name": with_name, f"{key}_right": right})
    return out


def event_scores(chunks, events_half):
    res = {}
    for typ in KEY_TYPES:
        gt = [t for t, ty in events_half if ty == typ]
        det = [c for c in chunks if typ in c["types"]]
        new = [c for c in chunks if typ in c["new_types"]]
        lat, found = [], 0
        for te in gt:
            m = [c for c in det if te - 2 <= c["t"] <= te + 15]
            if m:
                found += 1
                lat.append(m[0]["arrive"] - te)
        tp = sum(any(c["t"] - 15 <= te <= c["t"] + 2 for te in gt) for c in new)
        res[typ] = {"gt": len(gt), "found": found, "new": len(new), "new_tp": tp, "lat": lat}
    return res


def asr_halves(path, wanted):
    """SoccerNarrate SFT jsonl -> {(game, half): [cue]} of the real commentators' words (1 s cues)."""
    words = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.search(r'SoccerNet/videos/([^"]+?)/([12])_720p\.mkv', line[:4000])
            if not m or m.group(1) not in wanted:
                continue
            msg = json.loads(line)
            for c in msg[1]["content"]:
                if c.get("type") == "text_stream":
                    words[(m.group(1), int(m.group(2)))] += [(w[0], w[2]) for w in c["text_stream"]]
    out = {}
    for key, ws in words.items():
        by = defaultdict(list)
        for t, w in sorted(set(ws)):
            by[int(t)].append(w)
        out[key] = [{"start": float(s), "end": float(s + 1), "text": " ".join(by[s]), "infer": 0.0}
                    for s in sorted(by)]
    return out


def summarize(rows):
    s = Counter()
    for r in rows:
        for k, v in r.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                s[k] += v
    hours = s["seconds"] / 3600 or 1
    m = s["mentions"] or 1

    def pct(a, b):
        return round(100 * a / b, 1) if b else None
    return {"halves": len(rows), "hours": round(hours, 2), "mentions_per_h": round(s["mentions"] / hours, 1),
            "in_roster_%": pct(s["match"], m), "not_in_roster_%": pct(s["unknown"], m), "unsure_%": pct(s["unsure"], m),
            "on_pitch_%": pct(s["on_pitch"], s["player"]), "goals": s["goals"],
            "scorer_named_%": pct(s["goal_named"], s["goals"]), "scorer_right_%": pct(s["goal_right"], s["goal_with_name"]),
            "cards": s["cards"], "booked_named_%": pct(s["card_named"], s["cards"]),
            "booked_right_%": pct(s["card_right"], s["card_with_name"])}


def main(args):
    games = G.subset(G.read_list(args.games), args.subset, args.subset_seed)
    labels_root = args.labels_root
    names_rows, ev = defaultdict(list), defaultdict(lambda: defaultdict(lambda: Counter()))
    lat = defaultdict(lambda: defaultdict(list))
    per_half = []
    human = asr_halves(args.asr_jsonl, set(games)) if args.asr_jsonl else {}
    fallback = 0
    for g in games:
        cap = R.load_caption(os.path.join(labels_root, g))
        pk = R.pre_kickoff(cap)
        if pk is None:
            continue
        lv2_path = os.path.join(labels_root, g, "Labels-v2.json")
        lv2 = json.load(open(lv2_path, encoding="utf-8")) if os.path.exists(lv2_path) else None
        fallback += lv2 is None
        tr = truth(cap, lv2)
        idx = N.build_index(R.people(pk))
        stop = N.stop_words([pk["home"]["team"], pk["away"]["team"], pk["venue"], pk["venue"].split("(")[-1]])
        sources = [(cfg, os.path.join(args.runs_root, cfg, G.league_season_dir(g), f"{{half}}_{args.quality}.vtt"))
                   for cfg in args.configs]
        for half in (1, 2):
            items = []
            for cfg, pat in sources:
                path = pat.format(half=half)
                if os.path.exists(path):
                    items.append((cfg, read_vtt(path)))
            if (g, half) in human:
                items.append(("human", human[(g, half)]))
            for cfg, cues in items:
                chunks = stream(cues)
                seconds = cues[-1]["end"] if cues else 0
                recs = name_records(chunks, idx, stop, check=True)
                for variant in ("raw", "checked"):
                    if cfg == "human" and variant == "checked":
                        continue
                    sc = name_scores(recs, half, pk, tr, seconds, variant)
                    names_rows[(cfg, variant)].append(sc)
                    per_half.append({"config": cfg, "variant": variant, "game": g, "half": half, **sc})
                if cfg == "human":
                    continue
                for typ, r in event_scores(chunks, tr[3].get(half, [])).items():
                    for k in ("gt", "found", "new", "new_tp"):
                        ev[cfg][typ][k] += r[k]
                    lat[cfg][typ] += r["lat"]
    os.makedirs(args.out, exist_ok=True)
    summary = {"names": {f"{c}/{v}": summarize(rows) for (c, v), rows in sorted(names_rows.items())}, "events": {}}
    for cfg in ev:
        summary["events"][cfg] = {}
        for typ in KEY_TYPES:
            e, L = ev[cfg][typ], lat[cfg][typ]
            summary["events"][cfg][typ] = {
                "priority": PRIORITY[typ], "labels": e["gt"], "recall_%": round(100 * e["found"] / e["gt"], 1) if e["gt"] else None,
                "precision_%": round(100 * e["new_tp"] / e["new"], 1) if e["new"] else None, "mentions": e["new"],
                "latency_p50_s": round(statistics.median(L), 1) if L else None}
    summary["note"] = (f"{fallback} games without Labels-v2.json: event times from Labels-caption (minute-level)"
                       if fallback else "event times from Labels-v2.json")
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    if per_half:
        with open(os.path.join(args.out, "names_per_half.csv"), "w", newline="", encoding="utf-8") as f:
            keys = sorted({k for r in per_half for k in r})
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(per_half)
    cols = ["halves", "hours", "mentions_per_h", "in_roster_%", "not_in_roster_%", "unsure_%", "on_pitch_%",
            "goals", "scorer_named_%", "scorer_right_%", "cards", "booked_named_%"]
    print("\nNAMES (config/variant)\n" + f"{'':16}" + "".join(f"{c:>15}" for c in cols))
    for k, s in summary["names"].items():
        print(f"{k:16}" + "".join(f"{str(s[c]):>15}" for c in cols))
    for cfg, rows in summary["events"].items():
        print(f"\nEVENTS {cfg} ({summary['note']})\n{'type':10}{'P':>3}{'labels':>8}{'recall%':>9}{'prec%':>8}"
              f"{'mentions':>9}{'lat p50':>9}")
        for typ, r in rows.items():
            print(f"{typ:10}{r['priority']:>3}{r['labels']:>8}{str(r['recall_%']):>9}{str(r['precision_%']):>8}"
                  f"{r['mentions']:>9}{str(r['latency_p50_s']):>9}")
    print(f"\n-> {os.path.join(args.out, 'summary.json')}")


if __name__ == "__main__":
    p = ArgumentParser(description="Yes-flow scores: names (C1) and event detection")
    p.add_argument("--runs_root", required=True, help="--out_root of run_yes.py")
    p.add_argument("--configs", nargs="+", default=["r0", "c1"])
    p.add_argument("--labels_root", required=True, help="tree with Labels-caption.json / Labels-v2.json")
    p.add_argument("--games", default="eval")
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--subset_seed", type=int, default=0)
    p.add_argument("--quality", default="720p")
    p.add_argument("--asr_jsonl", default=None, help="SoccerNarrate sft/soccernet_test_with_seeks.jsonl: human row")
    p.add_argument("--out", required=True)
    main(p.parse_args())
