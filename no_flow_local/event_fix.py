"""(v8.56) The YES flow says the events, so the events must be right; the NO flow fills the background (SoccerNarrate's
own background when it is right, else a NO line) and the silences. Fixes of the old code, made in this process only
(yes_flow/event_lines.py and pipeline/fill_check.py are not changed):

1. An event line whose event word does not say that the event happens NOW is not an event line (its seconds become
   background, judged like any other background sentence). Found in the v8.55 run (Newcastle Utd 2-2 Chelsea, first
   10 min), where both P1 calls the viewer heard were false:
     "Now their goal is to win this match"            -> "Goal!"     (a goal as an aim)
     "We have seen many penalty shots and from 25 m"  -> "Penalty!"  (penalties in general)
     "Hazard is going to shoot this direct shot"      -> shot        (a shot that has not happened yet)
   Only goal, penalty and shot (P1 / P2: a call, a no line cut at once) are checked; a type stays when another word
   of the line still says it.
2. A bench player named by SoccerNarrate (role 'sub' in the pre-kickoff line-up) is not on the pitch until a
   substitution with his name has been heard (an earlier event line of type 'sub' that names him). Live, the
   starting line-up is known before kick-off; the old live check (FactChecker without truth) let every name of the
   squad through ("Ball recovered by Willian", "an opportunity for Kenedy" at minute 2).
     - background sentence with such a name: REPLACE (the no flow speaks there);
     - event line with such a name: the name becomes "the player" (the event is kept).

install() patches yes_flow.event_lines.build and pipeline.fill_check.judge_half, which pipeline/
test_pipeline_fill.py calls through their modules.
"""
import re

from yes_flow import event_lines as EL
from yes_flow import yes_events as YE

PATTERN = {t: rx for t, _, rx in YE.COMPILED}

# a goal as an aim: "their goal is to win", "the main goal", "our goal this season"
GOAL_AIM = re.compile(r"\bgoals?\s+(is|was|are|were|will be|would be|has to be|must be|for (the|this) "
                      r"(season|match|game|year))\b(\s+to\b)?|\b(main|only|big|ultimate|real|clear) (goal|aim)\b",
                      re.I)
# penalties in general, not one given now
PEN_GENERIC = re.compile(r"\b(many|several|some|lots of|a lot of|plenty of|few|no|more)\s+(\w+\s+){0,2}?"
                         r"penalt(y|ies)\b(\s+(shots?|kicks?|takers?|goals?))?|\bpenalt(y|ies)[- ]?(shots|takers?|"
                         r"specialists?|shoot-?outs?|records?|kicks? (in|this|last|of))\b|\bpenalties\b", re.I)
# something about to happen: not said as an event yet
INTENT = re.compile(r"\b(going to|gonna|about to|set to|ready to|wants? to|wanted to|looking to|hoping to|tries to|"
                    r"trying to|tried to)\s+(\w+\s+){0,2}?(shoot|shot|strike|score|take (the|a|his) (shot|penalty|"
                    r"kick))\w*(\s+(this|that|a|the)?\s*(\w+\s+)?shot)?", re.I)
NOT_NOW = {"goal": [GOAL_AIM, INTENT], "penalty": [PEN_GENERIC, INTENT], "shot": [INTENT]}


def still_said(kind, text):
    """the event type `kind` is still said by the line once the not-now phrases are taken out"""
    rest = text
    for rx in NOT_NOW[kind]:
        rest = rx.sub(" ", rest)
    if not PATTERN[kind].search(rest):
        return False
    return EL.goal_now(rest) if kind == "goal" else True


def real_events(lines):
    """-> (lines kept, lines dropped); in a kept line the types that are not said now are taken out"""
    kept, dropped = [], []
    for ln in lines:
        gone = [k for k in ("goal", "penalty", "shot") if k in ln["types"] and not still_said(k, ln["raw"])]
        if not gone:
            kept.append(ln)
            continue
        types = [k for k in ln["types"] if k not in gone]
        new = [k for k in ln["new_types"] if k not in gone]
        if not new:
            dropped.append(dict(ln, not_now=gone))
            continue
        kept.append(dict(ln, types=types, new_types=new, priority=min(YE.PRIORITY[k] for k in types),
                         not_now=gone))
    return kept, dropped


class Bench:
    """bench players of the pre-kickoff line-up and the substitutions heard so far (event lines of type 'sub')"""

    def __init__(self, pk):
        from yes_flow import roster as R
        self.bench = {p["id"]: p for p in R.people(pk) if p.get("role") == "sub"}

    def came_on(self, lines, t):
        return {r.get("id") for ln in lines if "sub" in ln["types"] and ln["t"] <= t for r in ln.get("names", [])
                if r.get("id")}

    def names(self, recs, on):
        """the bench players named in `recs` (yes_flow/names.py records) that have not come on"""
        return [r for r in recs if r.get("role") == "sub" and r.get("verdict") == "match" and r.get("id") in
                self.bench and r["id"] not in on]


STATS = {"event_lines_dropped": [], "event_types_removed": 0, "bench_names_in_events": 0, "bench_background": 0}


def install(pk_of=None):
    """patch EL.build and FC.judge_half (idempotent). pk_of: unused, the roster comes from the checker / build()"""
    from pipeline import fill_check as FC
    if getattr(EL.build, "_v856", False):
        return
    old_build, old_judge = EL.build, FC.judge_half

    def build(cues, pk=None, *args, **kw):
        lines, st = old_build(cues, pk, *args, **kw)
        kept, dropped = real_events(lines)
        STATS["event_lines_dropped"] += [{"t": ln["t"], "text": ln["text"], "not_now": ln["not_now"]}
                                         for ln in dropped]
        STATS["event_types_removed"] += sum(1 for ln in kept if ln.get("not_now"))
        if pk:
            bench = Bench(pk)
            for ln in kept:
                on = bench.came_on(kept, ln["t"])
                for r in bench.names(ln.get("names", []), on):
                    said = r.get("replaced_by") or r.get("surface")
                    if said and said in ln["text"]:
                        ln["text"] = EL.tidy(ln["text"].replace(said, "the player", 1))
                        STATS["bench_names_in_events"] += 1
        st = dict(st, event_lines=len(kept), not_now_dropped=len(dropped))
        return kept, st

    def judge_half(cues, lines, checker, half, context=2):
        out, st = old_judge(cues, lines, checker, half, context)
        bench = getattr(checker, "_bench", None)
        if bench is None:
            bench = checker._bench = Bench(checker._pk) if getattr(checker, "_pk", None) else None
        if bench is None:
            return out, st
        n = 0
        for s in out:
            if s["decision"] != "KEEP":
                continue
            _, recs = checker.fc.check(s["text"])
            gone = bench.names(recs, bench.came_on(lines, s["t"]))
            if gone:
                s["decision"] = "REPLACE"
                s["reasons"] = s["reasons"] + [f"name '{r['surface']}': bench player, no substitution heard"
                                               for r in gone]
                n += 1
        if n:
            STATS["bench_background"] += n
            secs = sum(s["t_last"] - s["t"] + 1 for s in out if s["decision"] == "REPLACE")
            st = dict(st, keep=sum(1 for s in out if s["decision"] == "KEEP"),
                      replace=sum(1 for s in out if s["decision"] == "REPLACE"),
                      keep_s=round(sum(s["t_last"] - s["t"] + 1 for s in out if s["decision"] == "KEEP")),
                      replace_s=round(secs), bench_replaced=n)
        return out, st

    old_init = FC.LiveBackgroundCheck.__init__

    def init(self, pk, *a, **kw):
        old_init(self, pk, *a, **kw)
        self._pk = pk

    build._v856 = True
    EL.build, FC.judge_half, FC.LiveBackgroundCheck.__init__ = build, judge_half, init
