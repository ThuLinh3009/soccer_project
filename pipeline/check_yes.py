"""YES-only check (v8.29): SoccerNarrate's commentary of one match against what really happened.

Step 1 of the comparison (the yes flow alone, no no flow):
    1. events: is every real event of the match mentioned, and in time? are the events it reports real?
    2. background (everything that is not an event line): are its facts true for this match?

Inputs
  --vtt_dir    1_720p.vtt / 2_720p.vtt of SoccerNarrate (pipeline/test_pipeline.py --only_yes, or yes_flow/run_yes.py)
  --metadata   the pre-kickoff folder of the match (lineups.csv, match_info.csv, staff.csv): names, teams, venue
  truth, read HERE ONLY (it is the future of the match; the pipeline never reads it):
    FIFA       <metadata>/raw/timeline.json (crawler/fifa_crawl.py): every event with its time to the second
               (timestamp minus the start of the period), team and player from <metadata>/events.csv
    SoccerNet  --labels_dir with Labels-v2.json (all 17 classes, video times) + Labels-caption.json (substitutions)
  video time vs match clock: Labels-v2 positions are video times (offset 0). A FIFA time counts from the kick-off of
  the half and the video may start before it: --offset 1=35,2=10 (video second = match second + offset), else the
  offset that lines up the most events is used (written in summary.md: check it on the video).

Event check (video times; --before / --after)
  real event at v caught    = SoccerNarrate names its type in [v - before, v + after] (a shot is also caught by a goal)
  event line at v matched   = a real event of one of its new types in [v - after, v + before]
  FIFA does not log everything (throw-ins, goal kicks, clearances, free kicks, many fouls): an event line of such a
  type is "CHECK" (watch the video), not wrong. Precision is given only for the types the truth logs in full.

Background check: each background sentence is searched for facts that can be checked:
  names        in the line-up of this match (players on the pitch at that time, coaches, referee) or not
  score        "2-1", "goalless", "all square", "<team> lead" against the real score at that second
  clock        "the 30th minute", "20 minutes gone", "ten minutes left" against the match clock (3 min tolerance)
  competition  "this Premier League game" in a World Cup match
  venue        a stadium that is not this one
  history      records, runs, transfers, seasons, caps: cannot be checked from the match data (UNVERIFIABLE)
  sentence verdict: WRONG (a fact is false) > DOUBT > OK (facts checked and true) > UNVERIFIABLE > PLAY (only a
  description of the play: true or not only on the video)

Output (--out)
  summary.md        the scores (Vietnamese)
  yes_review.txt    everything SoccerNarrate said, in time order, one sentence per line, with its verdict, and the
                    real events it missed
  events_truth.csv  each real event: caught or not, when, by which sentence
  events_yes.csv    each event line: matched or not; column "manual" to fill in after watching the video
  background.csv    each background sentence: the facts found and the verdict of each

usage
  python -m pipeline.check_yes --vtt_dir "<out>/yes" --metadata "<metadata>/<match>" --out "<out>/check_yes"
  python -m pipeline.check_yes --vtt_dir ".../SoccerNarrate-7B/<league>/<match>" --metadata "<adapter metadata>" \
      --labels_dir "<SoccerNet>/<league>/<season>/<match>" --out ...
"""
import bisect
import csv
import datetime
import glob
import json
import os
import re
import statistics
from argparse import ArgumentParser
from collections import Counter, defaultdict

from yes_flow import event_lines as EL
from yes_flow import names as N
from yes_flow import roster as R
from yes_flow.vtt import read_vtt
from yes_flow.yes_events import LABELS_V2, PRIORITY, stream

FULL, PARTIAL, NONE = "full", "partial", "none"
COVER_FIFA = {"goal": FULL, "penalty": FULL, "red": FULL, "yellow": FULL, "sub": FULL, "kickoff": FULL,
              "whistle": FULL, "corner": PARTIAL, "shot": PARTIAL, "offside": PARTIAL, "foul": PARTIAL}
COVER_V2 = {t: FULL for t in set(LABELS_V2.values())}
ORDER = ["goal", "penalty", "red", "yellow", "shot", "corner", "freekick", "foul", "offside", "sub", "kickoff",
         "whistle", "injury", "addedtime", "throwin", "out", "goalkick", "clearance"]
SKIP_FIFA = ("assist", "resume", "coin toss", "match end")


def fifa_types(name):
    n = name.lower()
    if n.startswith(SKIP_FIFA):
        return None
    if "own goal" in n or n.startswith("goal!"):
        return ["goal"]
    if "penalty goal" in n:
        return ["goal", "penalty"]
    if "penalty" in n:
        return ["penalty"]
    if "yellow" in n and ("second" in n or "red" in n):
        return ["red"]
    for key, typ in (("yellow", "yellow"), ("red card", "red"), ("attempt", "shot"), ("goal prevention", "shot"),
                     ("corner", "corner"), ("foul", "foul"), ("offside", "offside"), ("substitution", "sub"),
                     ("start time", "kickoff"), ("end time", "whistle")):
        if key in n:
            return [typ]
    return []  # Delay (hydration break), VAR ...: listed, not scored


# ------------------------------------------------------------------ truth (evaluation only)

def read_fifa(meta, home):
    """-> [{half, t (match second of the half), types, label, team, side, player, player_off, desc}], precise"""
    rows = R._read_csv(os.path.join(meta, "events.csv"))
    pool = defaultdict(list)
    for r in rows:
        pool[(r.get("type_name", ""), r.get("minute", ""))].append(r)
    path = os.path.join(meta, "raw", "timeline.json")
    out = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = data.get("Event", [])

        def when(e):
            return datetime.datetime.fromisoformat(e["Timestamp"].replace("Z", "+00:00"))
        starts = {e["Period"]: when(e) for e in data if e.get("Type") == 7 and e.get("Timestamp")}
        halves = {p: i + 1 for i, p in enumerate(sorted(starts)[:2])}
        for e in data:
            name = (e.get("TypeLocalized") or [{}])[0].get("Description", "")
            types = fifa_types(name)
            if types is None:
                continue
            p = e.get("Period")
            if p in halves:
                half, t = halves[p], max(0.0, (when(e) - starts[p]).total_seconds())
            elif halves and p == min(halves) + 1:  # half-time break: before the second half
                half, t = 2, 0.0
            else:
                continue
            same = pool.get((name, e.get("MatchMinute") or ""), [])
            r = same.pop(0) if same else {}
            out.append({"half": half, "t": round(t, 1), "types": types, "label": name, "team": r.get("team", ""),
                        "side": "home" if r.get("team") == home else "away" if r.get("team") else "",
                        "player": r.get("player", ""), "player_off": r.get("player_off", ""),
                        "desc": (e.get("EventDescription") or [{}])[0].get("Description", "") or name})
        return out, "FIFA raw/timeline.json (to the second)"
    for r in rows:  # minute-level fallback
        types = fifa_types(r.get("type_name", ""))
        if types is None:
            continue
        half = int(r["half"]) if r.get("half") else 2
        t = float(r["second"]) if r.get("second") else 0.0
        out.append({"half": half, "t": t, "types": types, "label": r["type_name"], "team": r.get("team", ""),
                    "side": "home" if r.get("team") == home else "away", "player": r.get("player", ""),
                    "player_off": r.get("player_off", ""), "desc": r.get("description", "")})
    return out, "FIFA events.csv (minute only: windows are too tight for it)"


def read_soccernet(labels_dir):
    """Labels-v2 (video times) + the substitutions of Labels-caption (player ids)."""
    out, subs = [], {}
    with open(os.path.join(labels_dir, "Labels-v2.json"), encoding="utf-8") as f:
        v2 = json.load(f)
    for a in v2.get("annotations", []):
        typ = LABELS_V2.get(a.get("label"))
        m = re.match(r"\s*(\d)", a.get("gameTime", ""))
        if not typ or not m:
            continue
        out.append({"half": int(m.group(1)), "t": int(a.get("position", 0)) / 1000.0, "types": [typ],
                    "label": a["label"], "team": a.get("team", ""), "side": a.get("team", ""), "player": "",
                    "player_off": "", "desc": a["label"] + (f" ({a.get('team')})" if a.get("team") else "")})
    cap_path = os.path.join(labels_dir, "Labels-caption.json")
    if os.path.exists(cap_path):
        from yes_flow.evaluate import truth
        with open(cap_path, encoding="utf-8") as f:
            cap = json.load(f)
        _, _, subs, _ = truth(cap, v2)
    return out, subs, "SoccerNet Labels-v2 (video times)"


def merge_truth(evs):
    """One entry per real event: an attempt and its save (same second) are one shot; a shot within 5 s of a goal or
    a penalty is part of it."""
    evs = sorted(evs, key=lambda e: (e["half"], e["t"]))
    out = []
    for e in evs:
        if e["types"] == ["shot"] and any(o["half"] == e["half"] and abs(o["t"] - e["t"]) <= 5 and
                                          ({"goal", "penalty"} & set(o["types"])) for o in evs):
            continue
        prev = next((o for o in reversed(out) if o["half"] == e["half"] and e["t"] - o["t"] <= 5 and
                     o["types"] == e["types"] and e["types"] in (["shot"],)), None)
        if prev:
            prev["desc"] += " / " + e["desc"]
            continue
        out.append(dict(e))
    return out


# ------------------------------------------------------------------ yes flow

def mention_times(chunks):
    by = defaultdict(list)
    for c in chunks:
        for t in c["types"]:
            by[t].append(c["t"])
    return {k: sorted(v) for k, v in by.items()}


def any_in(times, lo, hi):
    i = bisect.bisect_left(times, lo)
    return i < len(times) and times[i] <= hi


def find_offset(truth_half, mtimes, lo=-180, hi=180):
    """The video offset that lines up the most real events with a mention of their type (tight window)."""
    pts = [e for e in truth_half if e["types"] and not (e["types"] == ["sub"] and e["t"] == 0)
           and e["types"][0] in ("kickoff", "corner", "goal", "penalty", "sub", "offside", "yellow", "red", "shot")]
    scores = {}
    for off in range(lo, hi + 1):
        scores[off] = sum(1 for e in pts if any(any_in(mtimes.get(ty, []), e["t"] + off - 3, e["t"] + off + 12)
                                                for ty in e["types"]))
    top = max(scores.values(), default=0)
    if top == 0:
        return 0, 0, len(pts)
    # the offsets with the top score form a plateau (the window is 15 s wide): its middle
    plateau = [o for o, n in scores.items() if n == top]
    return float(statistics.median(plateau)), top, len(pts)


# ------------------------------------------------------------------ background facts

NUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                  "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
NUM.update({"nil": 0, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
            "ninety": 90, "twenty-five": 25, "thirty-five": 35, "forty-five": 45})
NUMW = r"(\d{1,3}|" + "|".join(sorted(NUM, key=len, reverse=True)) + r")"
SC = r"(\d|nil|zero|one|two|three|four|five|six)"
SCORE_RE = re.compile(rf"(?<![\w\-–]){SC}\s*[-–]\s*{SC}(?![\w]|\s*[-–]\s*\w)", re.I)
NIL_RE = re.compile(r"\b(goalless|scoreless|no score|nil[- ]nil|no goals (yet|so far|in it))\b", re.I)
LEVEL_RE = re.compile(r"\b(all square|on level terms|honours even|(it'?s|still|are|is) level\b|level at)", re.I)
MINUTE_RE = re.compile(r"\b(\d{1,3})(?:st|nd|rd|th) minute", re.I)
GONE_RE = re.compile(rf"\b{NUMW} minutes? (gone|played|on the clock|into (the|this) (game|match|half))", re.I)
LEFT_RE = re.compile(rf"\b{NUMW} minutes? (left|to go|remaining|of normal time)", re.I)
COMP_RE = re.compile(r"\b(Premier League|Champions League|Europa League|La Liga|Serie A|Bundesliga|Ligue 1|FA Cup|"
                     r"League Cup|Capital One Cup|Carabao Cup|Copa del Rey|Coppa Italia|DFB[- ]Pokal|Club World Cup|"
                     r"World Cup|European Championship|Euro 20\d\d|Euros|Copa Am[eé]rica|Nations League|"
                     r"Community Shield)\b")
COMP_THIS = re.compile(r"(this|today'?s|tonight'?s|afternoon'?s|evening'?s)\s+$", re.I)
COMP_GAME = re.compile(r"^\s*(game|match|clash|fixture|encounter|tie|meeting|opener|showdown)\b", re.I)
GROUNDS = ("Anfield", "Old Trafford", "Etihad", "Emirates", "Stamford Bridge", "White Hart Lane", "Goodison",
           "St James", "Villa Park", "Wembley", "Bernabeu", "Bernabéu", "Camp Nou", "San Siro", "Allianz",
           "Signal Iduna", "Westfalenstadion", "Parc des Princes", "Mestalla", "Craven Cottage", "Selhurst Park",
           "Turf Moor", "King Power", "Britannia", "Liberty Stadium", "St Mary", "Carrow Road", "Vicarage Road",
           "Upton Park", "Olympic Stadium", "Juventus Stadium", "Vicente Calder")
GROUND_RE = re.compile(r"\b(" + "|".join(re.escape(g) for g in GROUNDS) +
                       r"|(?:[A-Z][\w'’]+\s+){1,3}(?:Stadium|Arena))\b")
HIST_RE = re.compile(r"\b(unbeaten|record|in a row|consecutive|straight (wins|defeats|games)|last (season|year|"
                     r"campaign|time (these|they|the two))|this season|top of the table|table|points? (clear|behind|"
                     r"adrift)|caps?|appearances|goals? (this|in the) (season|campaign)|years? (old|ago)|since (19|20)"
                     r"\d\d|first time since|history|historic|title|trophy|champions|signed|signing|transfer|million|"
                     r"fee|loan|contract|former|formerly|used to play|academy|debut|international|scored \w+ goals)\b",
                     re.I)


def clock_minute(half, t_match):
    return t_match / 60.0 + (45 if half == 2 else 0)


def num(s):
    s = s.lower()
    return int(s) if s.isdigit() else NUM.get(s)


class FactChecker:
    def __init__(self, pk, info, goals, subs, starters, offsets, have_truth):
        self.pk, self.info = pk, info
        self.check = EL.name_checker(pk) if pk else None
        self.people = {p["id"]: p for p in R.people(pk)} if pk else {}
        self.goals, self.subs, self.starters = goals, subs, starters
        self.offsets, self.have_truth = offsets, have_truth
        self.teams = [x for x in (info.get("home_team"), info.get("away_team")) if x]
        comp = " ".join(info.get(k, "") for k in ("competition", "competition_full", "stage"))
        self.comp = N.plain(comp)
        venue = " ".join(info.get(k, "") for k in ("stadium", "city")) or (pk or {}).get("venue", "")
        self.venue_words = {w for w in N.plain(venue).split() if len(w) > 2} - {"stadium", "arena", "park", "the"}
        others = set(N._read("team_names.txt"))
        mine = {N.plain(t) for t in self.teams}
        self.other_teams = sorted((t for t in others if N.plain(t) not in mine and len(t) > 3), key=len, reverse=True)

    def score(self, half, t_match):
        h = a = 0
        for gh, gt, side in self.goals:
            if (gh, gt) <= (half, t_match):
                h, a = h + (side == "home"), a + (side == "away")
        return h, a

    def on_pitch(self, pid, half, t_match):
        s = self.subs.get(pid)
        if pid in self.starters:
            return not (s and s[2] == "off" and (half, t_match) >= (s[0], s[1]))
        return bool(s and s[2] == "on" and (half, t_match) >= (s[0], s[1]))

    def facts(self, text, half, t_video):
        """-> [(kind, surface, verdict, why)]; verdict OK / WRONG / DOUBT / UNVERIFIABLE"""
        t_match = t_video - self.offsets.get(half, 0)
        out = []
        if self.check:
            _, recs = self.check(text)
            for r in recs:
                if r["verdict"] == "unknown":
                    out.append(("name", r["surface"], "WRONG", "not in this match"))
                elif r["verdict"] == "unsure":
                    out.append(("name", r["surface"], "DOUBT", f"unclear (closest: {r['person']})"))
                elif r["role"] in ("starter", "sub"):
                    if not self.have_truth or self.on_pitch(r["id"], half, t_match):
                        out.append(("name", r["surface"], "OK", r["person"]))
                    else:
                        out.append(("name", r["surface"], "DOUBT", f"{r['person']}: not on the pitch at this time"))
                else:
                    out.append(("name", r["surface"], "OK", f"{r['person']} ({r['role']})"))
        hs, as_ = self.score(half, t_match)
        real = f"real score {hs}-{as_}"
        for m in SCORE_RE.finditer(text):
            a, b = num(m.group(1)), num(m.group(2))
            if m.group(0).lower().startswith("one-two") or a is None or b is None:
                continue
            if not self.have_truth:
                out.append(("score", m.group(0), "UNVERIFIABLE", "no truth"))
            else:
                out.append(("score", m.group(0), "OK" if {a, b} == {hs, as_} and sorted((a, b)) == sorted((hs, as_))
                            else "WRONG", real))
        for rx, ok in ((NIL_RE, hs == as_ == 0), (LEVEL_RE, hs == as_)):
            for m in rx.finditer(text):
                out.append(("score", m.group(0), ("OK" if ok else "WRONG") if self.have_truth else "UNVERIFIABLE",
                            real))
        for team in self.teams:
            m = re.search(rf"\b{re.escape(team)}\s+(lead|leads|are leading|are ahead|are in front|go ahead|have the "
                          rf"lead|in the lead)\b", text, re.I)
            if m and self.have_truth:
                side_goals = (hs, as_) if team == self.teams[0] else (as_, hs)
                out.append(("score", m.group(0), "OK" if side_goals[0] > side_goals[1] else "WRONG", real))
        gm = clock_minute(half, t_match)
        half_min = t_match / 60.0
        for m in MINUTE_RE.finditer(text):
            x = int(m.group(1))
            ok = abs(x - gm) <= 3 or (half == 1 and 45 <= x <= gm + 1) or (half == 2 and 90 <= x <= gm + 1)
            out.append(("clock", m.group(0), "OK" if ok else "WRONG", f"clock {int(gm) + 1}'"))
        for m in GONE_RE.finditer(text):
            x = num(m.group(1))
            if x is not None:
                ok = abs(x - gm) <= 3 or abs(x - half_min) <= 3
                out.append(("clock", m.group(0), "OK" if ok else "WRONG", f"clock {int(gm) + 1}'"))
        for m in LEFT_RE.finditer(text):
            x = num(m.group(1))
            if x is not None:
                rest = [90 - gm] + ([45 - gm] if half == 1 else [])
                ok = any(abs(x - r) <= 3 for r in rest)
                out.append(("clock", m.group(0), "OK" if ok else "WRONG", f"clock {int(gm) + 1}'"))
        for m in COMP_RE.finditer(text):
            if N.plain(m.group(0)) in self.comp or (m.group(0) == "Euros" and "euro" in self.comp):
                out.append(("competition", m.group(0), "OK", self.info.get("competition", "")))
            elif COMP_THIS.search(text[:m.start()]) or COMP_GAME.search(text[m.end():]):
                out.append(("competition", m.group(0), "WRONG", f"this match: {self.info.get('competition', '')}"))
            else:
                out.append(("competition", m.group(0), "DOUBT", f"other competition (this match: "
                                                               f"{self.info.get('competition', '')})"))
        for m in GROUND_RE.finditer(text):
            words = {w for w in N.plain(m.group(0)).split() if len(w) > 2} - {"stadium", "arena", "the"}
            if not words:
                continue
            if words & self.venue_words:
                out.append(("venue", m.group(0), "OK", self.info.get("stadium", "")))
            else:
                out.append(("venue", m.group(0), "WRONG" if any(g.lower() in m.group(0).lower() for g in GROUNDS)
                            else "DOUBT", f"this match: {self.info.get('stadium', '')}"))
        low = text.lower()
        for team in self.other_teams:
            if re.search(rf"\b{re.escape(team.lower())}\b", low):
                out.append(("team", team, "DOUBT", "a team that is not in this match"))
                low = low.replace(team.lower(), " ")
        for m in HIST_RE.finditer(text):
            out.append(("history", m.group(0), "UNVERIFIABLE", "needs a source outside the match data"))
        return out


def verdict(facts):
    vs = {v for _, _, v, _ in facts}
    for v in ("WRONG", "DOUBT", "OK", "UNVERIFIABLE"):
        if v in vs:
            return v
    return "PLAY"


# ------------------------------------------------------------------ main

def fmt(t):
    t = max(0, int(t))
    return f"{t // 60:02d}:{t % 60:02d}"


def clock_txt(half, t_match):
    if t_match < 0:
        return "--"
    m = int(t_match // 60) + 1
    base = 45 if half == 1 else 90
    m += 0 if half == 1 else 45
    return f"{m}'" if m <= base else f"{base}+{m - base}'"


def background(cl, lines):
    """Background sentences: the spoken cues outside the event lines, joined and cut at sentence ends."""
    spans = [(ln["t"], ln.get("t_last", ln["event_t"])) for ln in lines]
    out, cur, start = [], [], None
    for c in cl:
        bg = bool(c["text"]) and not any(a <= c["start"] <= b for a, b in spans)
        if not bg or not c["new"]:
            if cur and (not bg):
                out.append((start, EL.tidy(" ".join(cur))))
                cur = []
            continue
        if not cur:
            start = c["start"]
        cur.append(c["new"])
        if EL.END.search(c["new"]) or len(" ".join(cur).split()) > 40:
            out.append((start, EL.tidy(" ".join(cur))))
            cur = []
    if cur:
        out.append((start, EL.tidy(" ".join(cur))))
    return [(t, s) for t, s in out if s.strip(" .")]


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def parse_offsets(s):
    out = {}
    for part in (s or "").split(","):
        if "=" in part:
            h, v = part.split("=")
            out[int(h)] = float(v)
    return out


def main(a):
    os.makedirs(a.out, exist_ok=True)
    pk = R.pre_kickoff_from_metadata(a.metadata) if a.metadata else None
    info = {r["field"]: r["value"] for r in R._read_csv(os.path.join(a.metadata or "", "match_info.csv"))}
    home = info.get("home_team") or (pk or {}).get("home", {}).get("team", "")
    subs_ids, source = {}, "none"
    if a.labels_dir:
        truth, subs_ids, source = read_soccernet(a.labels_dir)
        fixed = {1: 0.0, 2: 0.0}
    elif a.metadata and (os.path.exists(os.path.join(a.metadata, "raw", "timeline.json")) or
                         os.path.exists(os.path.join(a.metadata, "events.csv"))):
        truth, source = read_fifa(a.metadata, home)
        fixed = parse_offsets(a.offset)
    else:
        truth, fixed = [], {1: 0.0, 2: 0.0}
    have_truth = bool(truth)
    truth = merge_truth(truth)
    starters = {p["id"] for s in ("home", "away") for p in (pk or {}).get(s, {}).get("starters", [])} if pk else set()
    if not a.labels_dir and pk:  # FIFA substitutions: names -> roster ids
        by_name = {N.plain(p["name"]): p["id"] for p in R.people(pk)}
        for e in truth:
            if e["types"] == ["sub"]:
                for nm, way in ((e["player"], "on"), (e["player_off"], "off")):
                    pid = by_name.get(N.plain(nm))
                    if pid:
                        subs_ids[pid] = (e["half"], e["t"], way)
    goals = [(e["half"], e["t"], e["side"]) for e in truth if "goal" in e["types"]]
    cover = COVER_V2 if a.labels_dir else COVER_FIFA

    halves, offsets, review, rows_truth, rows_yes, rows_bg = {}, {}, [], [], [], []
    per_half = {}
    for half in a.halves:
        vtt = os.path.join(a.vtt_dir, f"{half}_{a.quality}.vtt")
        if not os.path.exists(vtt):
            print(f"half {half}: no {vtt}")
            continue
        cues = read_vtt(vtt)
        if a.duration:
            cues = [c for c in cues if c["start"] < a.duration]
        end = max((c["end"] for c in cues), default=0)
        chunks = stream(cues)
        mt = mention_times(chunks)
        th = [e for e in truth if e["half"] == half]
        if half in fixed:
            off, note = fixed[half], "given" if not a.labels_dir else "Labels-v2 = video time"
        elif th:
            off, n_ok, n_pts = find_offset(th, mt)
            note = f"auto: lines up {n_ok} of {n_pts} events" + ("" if n_ok >= 3 else " (too few: check it)")
        else:
            off, note = 0.0, "no truth"
        offsets[half] = (off, note)
        halves[half] = (cues, chunks, mt, th, end)
    fc = FactChecker(pk, info, goals, subs_ids, starters, {h: o for h, (o, _) in offsets.items()}, have_truth)

    for half, (cues, chunks, mt, th, end) in halves.items():
        off = offsets[half][0]
        lines, st = EL.build(cues, pk, context=a.context, follow=a.follow, dedup=a.dedup)
        by_t = sorted(chunks, key=lambda c: c["t"])
        # 1. real events: caught?
        res_truth = []
        for e in th:
            v = e["t"] + off
            if v < 0 or v > end:
                continue
            scored = bool(e["types"])
            acc = set(e["types"]) | ({"goal"} if "shot" in e["types"] else set())
            hit = next((c for c in by_t if v - a.before <= c["t"] <= v + a.after and acc & set(c["types"])), None)
            row = {"half": half, "video": fmt(v), "clock": clock_txt(half, e["t"]), "type": ",".join(e["types"]) or
                   "-", "label": e["label"], "team": e["team"], "player": e["player"], "desc": e["desc"],
                   "caught": ("yes" if hit else "NO") if scored else "-",
                   "yes_video": fmt(hit["t"]) if hit else "", "lag_s": round(hit["arrive"] - v, 1) if hit else "",
                   "yes_text": hit["text"] if hit else "", "_v": v, "_types": e["types"]}
            res_truth.append(row)
            if scored and not hit:
                review.append((half, v, 1, f"[MISSED {row['type']}]".ljust(26) + f" {e['desc']}" +
                               (f" ({e['team']})" if e["team"] and e["team"] not in e["desc"] else "")))
            elif not scored:
                review.append((half, v, 1, "[INFO, not scored]".ljust(26) + f" {e['desc']}"))
        rows_truth += res_truth
        # 2. event lines: real?
        res_yes = []
        for ln in lines:
            v = ln["event_t"]
            marks = []
            for ty in ln["new_types"]:
                acc = {"shot", "goal", "penalty"} if ty == "shot" else {ty}  # a goal call needs a real goal
                m = next((e for e in th if acc & set(e["types"]) and v - a.after <= e["t"] + off <= v + a.before),
                         None)
                if m:
                    marks.append((ty, "OK", m["desc"]))
                elif cover.get(ty, NONE) == FULL and have_truth:
                    marks.append((ty, "NOT_REAL", ""))
                else:
                    marks.append((ty, "CHECK", f"truth logs {cover.get(ty, NONE)} {ty}" if have_truth else ""))
            status = "OK" if any(s == "OK" for _, s, _ in marks) else \
                "NOT_REAL" if all(s == "NOT_REAL" for _, s, _ in marks) else "CHECK"
            names = "; ".join(f"{r['surface']}->{r['replaced_by'] or r['person']} ({r['verdict']})"
                              for r in ln["names"])
            row = {"half": half, "video": fmt(v), "clock": clock_txt(half, v - off), "priority": f"P{ln['priority']}",
                   "new_types": ",".join(ln["new_types"]), "status": status,
                   "per_type": "; ".join(f"{t}:{s}" for t, s, _ in marks),
                   "truth": " / ".join(d for _, _, d in marks if d and not d.startswith("truth logs")),
                   "text": ln["raw"], "said_after_name_check": ln["text"], "names": names, "manual": "",
                   "_marks": marks}
            res_yes.append(row)
            tag = {"OK": "OK", "NOT_REAL": "NOT REAL", "CHECK": "CHECK"}[status]
            review.append((half, v, 2, f"[EVENT {row['new_types']} {tag}]".ljust(26) + f" {ln['raw']}" +
                           (f"   <- {row['truth']}" if row["truth"] else "") +
                           (f"   [names: {names}]" if names else "")))
        rows_yes += res_yes
        # 3. background
        cl = EL.clean_cues(cues)
        res_bg = []
        for t, s in background(cl, lines):
            facts = fc.facts(s, half, t)
            vd = verdict(facts)
            res_bg.append({"half": half, "video": fmt(t), "clock": clock_txt(half, t - off), "verdict": vd,
                           "text": s, "words": len(s.split()),
                           "facts": " | ".join(f"{k} '{x}': {v}" + (f" ({w})" if w else "") for k, x, v, w in facts),
                           "_facts": facts})
            review.append((half, t, 3, f"[BG {vd}]".ljust(26) + f" {s}" +
                           ("   {" + "; ".join(f"{x}: {v}" + (f", {w}" if v != "OK" else "") for k, x, v, w in facts
                                             if v in ("WRONG", "DOUBT")) + "}" if vd in ("WRONG", "DOUBT") else "")))
        rows_bg += res_bg
        per_half[half] = {"end": end, "stats": st, "truth": res_truth, "yes": res_yes, "bg": res_bg}

    # ---- files
    write_csv(os.path.join(a.out, "events_truth.csv"), rows_truth,
              ["half", "video", "clock", "type", "label", "team", "player", "desc", "caught", "yes_video", "lag_s",
               "yes_text"])
    write_csv(os.path.join(a.out, "events_yes.csv"), rows_yes,
              ["half", "video", "clock", "priority", "new_types", "status", "per_type", "truth", "text",
               "said_after_name_check", "names", "manual"])
    write_csv(os.path.join(a.out, "background.csv"), rows_bg, ["half", "video", "clock", "verdict", "words", "text",
                                                               "facts"])
    with open(os.path.join(a.out, "yes_review.txt"), "w", encoding="utf-8") as f:
        f.write("video time (half - mm:ss of the video) | verdict | text\n"
                "EVENT ... OK = matches a real event | NOT REAL = no real event of that type near it | CHECK = the "
                "truth does not log that type in full: watch the video\n"
                "MISSED = real event not mentioned | BG = background: OK / WRONG / DOUBT / UNVERIFIABLE / PLAY\n\n")
        for half, t, _, txt in sorted(review, key=lambda x: (x[0], x[1], x[2])):
            f.write(f"{half} - {fmt(t)}  {txt}\n")
    summary = write_summary(a, per_half, offsets, source, cover, have_truth)
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary)
    print(summary)
    print(f"-> {a.out}: summary.md, yes_review.txt, events_truth.csv, events_yes.csv, background.csv")


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "-"


def write_summary(a, per_half, offsets, source, cover, have_truth):
    L = [f"# Kiểm tra luồng YES (SoccerNarrate): {os.path.basename(os.path.normpath(a.metadata or a.vtt_dir))}", "",
         f"- Đáp án: {source}. Đáp án chỉ dùng để chấm, pipeline không đọc.",
         f"- Cửa sổ khớp: sự kiện thật ở giây v được tính là bắt được nếu SoccerNarrate nói đúng loại đó trong "
         f"[v − {a.before:.0f} s, v + {a.after:.0f} s].",
         "- Độ lệch video so với đồng hồ trận (giây video = giây trận + độ lệch): " +
         ", ".join(f"hiệp {h}: {o:+.0f} s ({n})" for h, (o, n) in offsets.items()), ""]
    timing = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(glob.escape(a.vtt_dir), "*_timing.json")))]
    if timing:  # (v8.30) written by pipeline/test_pipeline.py
        L += ["## Tốc độ của SoccerNarrate", "",
              "| Hiệp | GPU | Video đã chạy | Thời gian tính | Giây tính / giây video | Chạy tiếp sau khi ngắt tại |",
              "|---|---|---|---|---|---|"]
        for t in timing:
            L.append(f"| {t['half']} | {t.get('gpu', '')} | {t['video_s'] / 60:.1f} phút | {t['compute_s'] / 60:.1f} phút "
                     f"| {t['s_per_video_s']} | {', '.join(fmt(x) for x in t.get('resumed_at', [])) or '-'} |")
        L += ["", "Dưới 1 = nhanh hơn thời gian thực (cần cho bình luận trực tiếp). Phần chạy dở trước khi bị ngắt "
                  "không được tính giờ.", ""]
    for half, d in per_half.items():
        truth, yes, bg, st = d["truth"], d["yes"], d["bg"], d["stats"]
        L += [f"## Hiệp {half} (đã chạy {d['end'] / 60:.1f} phút video)", "",
              "### 1. Sự kiện thật có được bình luận không (recall)", "",
              "| Loại | Đáp án ghi | Số sự kiện thật | Bắt được | Tỉ lệ | Độ trễ p50 (s) |", "|---|---|---|---|---|---|"]
        for ty in ORDER:
            rows = [r for r in truth if ty in r["_types"]]
            if not rows:
                continue
            hit = [r for r in rows if r["caught"] == "yes"]
            lag = [r["lag_s"] for r in hit if r["lag_s"] != ""]
            L.append(f"| {ty} | {cover.get(ty, NONE)} | {len(rows)} | {len(hit)} | {pct(len(hit), len(rows))} | "
                     f"{round(statistics.median(lag), 1) if lag else '-'} |")
        scored = [r for r in truth if r["caught"] != "-"]
        L.append(f"| **tổng** | | {len(scored)} | {sum(r['caught'] == 'yes' for r in scored)} | "
                 f"{pct(sum(r['caught'] == 'yes' for r in scored), len(scored))} | |")
        missed = [r for r in scored if r["caught"] == "NO"]
        key = [r for r in missed if min(PRIORITY.get(t, 5) for t in r["_types"]) <= 3]
        if key:
            L += ["", "Bị bỏ lỡ (P1–P3; P4 throw-in / bóng ra ngoài / phá bóng / phát bóng chỉ đếm ở bảng trên):"] +                  [f"- {r['video']} ({r['clock']}) {r['type']}: {r['desc']}" + (f" ({r['team']})" if r["team"] and
                                                                                r["team"] not in r["desc"] else "")
                  for r in key[:40]]
        L += ["", "### 2. Câu sự kiện của SoccerNarrate có thật không (precision)", "",
              f"{len(yes)} câu sự kiện ({', '.join(f'{k} {v}' for k, v in st['by_priority'].items())}).", "",
              "| Loại | Số lần nói (sự kiện mới) | Khớp đáp án | Không có trong đáp án | Precision |",
              "|---|---|---|---|---|"]
        cnt = defaultdict(Counter)
        for r in yes:
            for ty, s, _ in r["_marks"]:
                cnt[ty][s] += 1
        for ty in ORDER:
            if ty not in cnt:
                continue
            c = cnt[ty]
            n = sum(c.values())
            if cover.get(ty, NONE) == FULL and have_truth:
                L.append(f"| {ty} | {n} | {c['OK']} | {c['NOT_REAL']} (sai) | {pct(c['OK'], n)} |")
            else:
                L.append(f"| {ty} | {n} | {c['OK']} | {c['CHECK']} (cần xem video: đáp án ghi {cover.get(ty, NONE)}) "
                         f"| ≥ {pct(c['OK'], n)} |")
        fake = [r for r in yes if r["status"] == "NOT_REAL"]
        if fake:
            L += ["", "Câu sự kiện không có thật (theo đáp án):"] + \
                 [f"- {r['video']} ({r['clock']}) {r['new_types']}: {r['text']}" for r in fake[:25]]
        L += ["", "### 3. Câu nền có đúng không", "",
              f"{st['background_s']} giây câu nền / {st['spoken_s']} giây có lời "
              f"({pct(st['background_s'], st['spoken_s'])}), {len(bg)} câu.", "",
              "| Kết luận | Số câu | Tỉ lệ | Ý nghĩa |", "|---|---|---|---|"]
        mean = {"WRONG": "có ít nhất 1 thông tin sai", "DOUBT": "nghi ngờ (tên không rõ, cầu thủ không trên sân, đội / "
                "giải khác)", "OK": "mọi thông tin kiểm được đều đúng", "UNVERIFIABLE": "chỉ có thông tin lịch sử / "
                "kỷ lục / chuyển nhượng: dữ liệu trận không kiểm được", "PLAY": "chỉ mô tả lối chơi: phải xem video"}
        vc = Counter(r["verdict"] for r in bg)
        for v in ("WRONG", "DOUBT", "OK", "UNVERIFIABLE", "PLAY"):
            L.append(f"| {v} | {vc[v]} | {pct(vc[v], len(bg))} | {mean[v]} |")
        kc = defaultdict(Counter)
        for r in bg:
            for k, _, v, _ in r["_facts"]:
                kc[k][v] += 1
        L += ["", "Theo loại thông tin:", "", "| Loại | OK | WRONG | DOUBT | UNVERIFIABLE |", "|---|---|---|---|---|"]
        for k in ("name", "score", "clock", "competition", "venue", "team", "history"):
            if k in kc:
                c = kc[k]
                L.append(f"| {k} | {c['OK']} | {c['WRONG']} | {c['DOUBT']} | {c['UNVERIFIABLE']} |")
        wrong = [r for r in bg if r["verdict"] == "WRONG"]
        if wrong:
            L += ["", "Ví dụ câu nền sai:"]
            for r in wrong[:20]:
                why = "; ".join(f"{x}: {w}" for k, x, v, w in r["_facts"] if v == "WRONG")
                L.append(f"- {r['video']} ({r['clock']}) \"{r['text']}\" → {why}")
        L.append("")
    L += ["## Đọc kết quả", "",
          "- `yes_review.txt`: toàn bộ lời SoccerNarrate theo thời gian video, kèm kết luận từng câu và các sự kiện "
          "bị bỏ lỡ. Mở video ở đúng giây để đối chiếu.",
          "- `events_yes.csv`: cột `manual` để ghi tay (đúng / sai) sau khi xem video, nhất là các câu CHECK.",
          "- `events_truth.csv`, `background.csv`: chi tiết từng sự kiện thật và từng câu nền.",
          "- Giới hạn: câu PLAY (mô tả lối chơi) và câu CHECK chỉ kiểm được bằng mắt; câu UNVERIFIABLE cần nguồn "
          "ngoài (kỷ lục, chuyển nhượng, mùa giải trước).", ""]
    return "\n".join(L)


def parser():
    p = ArgumentParser(description="YES-only check: SoccerNarrate events and background against the real match")
    p.add_argument("--vtt_dir", required=True, help="folder with 1_720p.vtt / 2_720p.vtt")
    p.add_argument("--metadata", default=None, help="metadata folder of the match (pre-kickoff + FIFA raw/ truth)")
    p.add_argument("--labels_dir", default=None, help="SoccerNet game folder with Labels-v2.json (instead of FIFA)")
    p.add_argument("--out", required=True)
    p.add_argument("--halves", type=int, nargs="+", default=[1, 2])
    p.add_argument("--quality", default="720p")
    p.add_argument("--duration", type=float, default=0, help="only the first N s of each half (0 = all of the .vtt)")
    p.add_argument("--offset", default="", help="video second = match second + offset, e.g. '1=35,2=10' (FIFA); "
                                                "default: found from the events")
    p.add_argument("--before", type=float, default=10.0, help="s a mention may come before the logged event time")
    p.add_argument("--after", type=float, default=20.0, help="s a mention may come after it")
    p.add_argument("--context", type=int, default=2)
    p.add_argument("--follow", type=int, default=3)
    p.add_argument("--dedup", type=float, default=10.0)
    return p


if __name__ == "__main__":
    main(parser().parse_args())
