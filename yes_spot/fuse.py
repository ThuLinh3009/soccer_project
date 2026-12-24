"""(v8.62) YES flow = SoccerNarrate + E2E-Spot, joined by rules (no LLM). The NO flow, the schedule and the voice are
not changed: the joined event lines have the form of yes_flow/event_lines.build() (t, event_t, t_last, arrive, text,
raw, types, priority, new_types, names), so pipeline/test_pipeline_fill.py and everything after it read them as before.

E2E-Spot says WHICH event and WHEN (17 Labels-v2 classes, a score per frame); SoccerNarrate says the WORDS (names of
the players). Everything is live: an event of E2E-Spot is known at its t_said (the last frame its score had seen), a
line of SoccerNarrate at its arrive; nothing is decided with what comes later.

Rules, per half (times in s of video):
 1. a Spot event e (group g of yes_flow/yes_events.LABELS_V2, priority p) takes the SoccerNarrate line of group g with
    event_t in [t_e - 5, t_e + 15] that has arrived by t_said + WAIT[p] (the first to arrive; a line serves one event
    of a group). Found: that line is said (no template). Not found: a TEMPLATE line of the label is said at
    t_said + WAIT[p] (P1: at t_said, at once: the schedule calls "Goal!" / "Penalty!" / "Red card!" before it, and a
    SoccerNarrate line that comes later is kept to say who, without a second call).
 2. a SoccerNarrate line of a CONFIRM group (goal, penalty, red, yellow: SoccerNarrate made up 15 goals, 6 penalties
    and 10 yellow cards in Newcastle-Chelsea) is said as that event only if a Spot event of that group with t_e in
    [event_t - 15, event_t + 5] is known by arrive + CONFIRM_WAIT; it is then said at max(arrive, t_said). Not
    confirmed: the group is taken out of the line; a line with no group left is not an event line (its seconds go
    back to the background check of pipeline/fill_check.py, which REPLACEs a sentence about a goal: the NO flow
    speaks there).
 3. lines of the other groups (shot, corner, foul ... : SoccerNarrate catches more of them than live E2E-Spot) are
    kept as they are.
 4. an event already said is not said twice: a second Spot event of the same group within DEDUP s, or a SoccerNarrate
    line arriving after the template of its event, loses that group (a line with no group left goes to the
    background).
 5. P4 events of E2E-Spot (throw-in, ball out, clearance: ~150 in a match) are not said by default (voice_p4=False):
    each would cut the NO flow for 1 s. SoccerNarrate's own P4 lines are kept (rule 3).

mode "fuse" (default) | "spot_only" (ablation: no SoccerNarrate event line, only templates) | "sn_only" (no change).
"""
import re
from collections import Counter, defaultdict

from yes_flow import event_lines as EL
from yes_flow.yes_events import LABELS_V2, PRIORITY

# English lines, a few per Labels-v2 class, said in turn. No team (E2E-Spot does not know it). A text is never shared
# by two groups (the scorer finds the type of a heard line by its text). Goal / Penalty / Red card: the schedule says
# the short call ("Goal!") first, so the text is not the call again.
TEMPLATES = {
    "Goal": ["It's in the back of the net!", "And they have scored!", "What a moment, it's a goal!"],
    "Penalty": ["The referee points to the spot!", "It's a penalty kick!"],
    "Red card": ["He's been sent off, red card!", "The referee shows a straight red!"],
    "Yellow->red card": ["Second yellow, and he's off!"],
    "Yellow card": ["That's a yellow card.", "He goes into the book.", "The referee shows a yellow."],
    "Shots on target": ["A shot on target!", "Good effort, the keeper has to deal with that!"],
    "Shots off target": ["The shot goes wide.", "That effort is off target.", "Off target from that attempt."],
    "Corner": ["Corner kick.", "It's going to be a corner.", "They win a corner."],
    "Direct free-kick": ["Free kick in a dangerous position.", "A free kick within shooting range."],
    "Indirect free-kick": ["Free kick.", "A free kick here.", "The free kick is given."],
    "Foul": ["That's a foul.", "Foul, the referee blows his whistle.", "The referee gives the foul."],
    "Offside": ["The flag is up, offside.", "Offside, the assistant raises his flag."],
    "Substitution": ["A substitution is being made.", "There's a change for one of the teams."],
    "Kick-off": ["And we're under way.", "Kick-off."],
    "Clearance": ["Cleared away.", "Clearance."],
    "Throw-in": ["Throw-in.", "A throw-in here."],
    "Ball out of play": ["The ball goes out of play.", "Out of play."],
}
WAIT = {1: 8.0, 2: 6.0, 3: 4.0, 4: 3.0}      # s a Spot event waits for the line of SoccerNarrate (P1: see rule 1)
MATCH_BEFORE, MATCH_AFTER = 5.0, 15.0        # SoccerNarrate event_t in [t_e - 5, t_e + 15] (it speaks ~6 s late)
CONFIRM = ("goal", "penalty", "red", "yellow")
CONFIRM_WAIT = 4.0
DEDUP = 10.0


class Config:
    def __init__(self, mode="fuse", voice_p4=False, confirm=CONFIRM, wait=None, confirm_wait=CONFIRM_WAIT,
                 match_before=MATCH_BEFORE, match_after=MATCH_AFTER, dedup=DEDUP, min_score=0.0):
        assert mode in ("fuse", "spot_only", "sn_only"), mode
        self.mode, self.voice_p4, self.confirm = mode, voice_p4, tuple(confirm)
        self.wait = dict(WAIT, **(wait or {}))
        self.confirm_wait, self.match_before, self.match_after = confirm_wait, match_before, match_after
        self.dedup, self.min_score = dedup, min_score

    def as_dict(self):
        return dict(vars(self))


def group(label):
    return LABELS_V2[label]


def spot_events(events, cfg):
    """the events of one half (yes_spot.live_multi json: t, t_said, label, score) -> sorted by t_said, with group"""
    out = []
    for e in events:
        if e.get("score", 1.0) < cfg.min_score or e["label"] not in LABELS_V2:
            continue
        g = group(e["label"])
        out.append(dict(e, group=g, priority=PRIORITY[g]))
    return sorted(out, key=lambda e: (e["t_said"], e["t"]))


def _prio(types):
    return min(PRIORITY[x] for x in types) if types else 9


def _without(line, g):
    """the line without group g among the NEW types (said already, or not confirmed); None when nothing new is left"""
    new = [x for x in line["new_types"] if x != g]
    if not new:
        return None
    types = [x for x in line["types"] if x != g or x in new]
    return dict(line, types=types, new_types=new, priority=_prio(types))


def fuse_half(sn_lines, events, cfg=None, half=None):
    """-> (event lines for the schedule, stats, decisions). sn_lines: event_lines.build() of the half (after the v8.56
    fixes); events: E2E-Spot events of the half."""
    cfg = cfg or Config()
    st = Counter()
    log = []
    if cfg.mode == "sn_only":
        return list(sn_lines), {"mode": "sn_only", "sn_lines": len(sn_lines)}, []
    ev = spot_events(events, cfg)
    sn = [dict(ln, source="sn", spot=[]) for ln in sorted(sn_lines, key=lambda x: x["arrive"])]
    if cfg.mode == "spot_only":
        st["sn_lines_not_used"] = len(sn)
        sn = []
    st["sn_lines_in"] = len(sn)
    st["spot_events"] = len(ev)
    used = defaultdict(set)             # group -> indexes of the sn lines that already serve an event of it
    out_tpl = []                        # template lines
    said = defaultdict(list)            # group -> [(event time, arrive)] already said (dedup)
    turn = Counter()

    # rule 1: each Spot event, in the order they are known
    for e in ev:
        g, p = e["group"], e["priority"]
        st[f"spot_{g}"] += 1
        if p == 4 and not cfg.voice_p4:
            st["spot_p4_not_said"] += 1
            log.append({"half": half, "t": e["t"], "t_said": e["t_said"], "label": e["label"], "decision": "p4_not_said"})
            continue
        if any(abs(e["t"] - t0) <= cfg.dedup for t0, _ in said[g]):
            st["spot_dup"] += 1
            log.append({"half": half, "t": e["t"], "t_said": e["t_said"], "label": e["label"], "decision": "dup"})
            continue
        wait = cfg.wait[p]
        cands = [i for i, ln in enumerate(sn) if g in ln["types"] and i not in used[g]
                 and e["t"] - cfg.match_before <= ln["event_t"] <= e["t"] + cfg.match_after
                 and ln["arrive"] <= e["t_said"] + wait]
        if cands and p > 1:
            i = min(cands, key=lambda k: sn[k]["arrive"])
            used[g].add(i)
            sn[i]["spot"].append({"label": e["label"], "t": e["t"], "t_said": e["t_said"], "score": e["score"]})
            said[g].append((e["t"], sn[i]["arrive"]))
            st["matched_sn"] += 1
            log.append({"half": half, "t": e["t"], "t_said": e["t_said"], "label": e["label"], "decision": "sn_line",
                        "text": sn[i]["text"]})
            continue
        # template: P1 at once (the SoccerNarrate line may follow to say who), else after the wait
        k = turn[e["label"]]
        turn[e["label"]] += 1
        text = TEMPLATES[e["label"]][k % len(TEMPLATES[e["label"]])]
        arrive = round(e["t_said"] + (0.0 if p == 1 else wait), 3)
        out_tpl.append({"t": e["t"], "event_t": e["t"], "t_last": e["t"] - 1.0,  # no second of the .vtt: none of the
                        "arrive": arrive, "text": text, "raw": text,           # background is taken by this line
                        "types": [g], "priority": p, "new_types": [g], "names": [], "source": "spot",
                        "label": e["label"], "score": e["score"], "t_said": e["t_said"]})
        said[g].append((e["t"], arrive))
        st["template"] += 1
        st[f"template_{g}"] += 1
        log.append({"half": half, "t": e["t"], "t_said": e["t_said"], "label": e["label"], "decision": "template",
                    "text": text, "arrive": arrive})

    # rules 2-4: the SoccerNarrate lines
    out_sn = []
    for ln in sn:
        cur, says_who = ln, False
        for g in list(ln["new_types"]):
            matched = [s for s in ln["spot"] if group(s["label"]) == g]
            tpl = [] if matched else [t for t in out_tpl if t["types"] == [g] and ln["event_t"] - cfg.match_after
                                      <= t["event_t"] <= ln["event_t"] + cfg.match_before]
            if tpl:  # rule 4: the event was said by its template; P1: this line still says who (no second call)
                if PRIORITY[g] == 1:
                    cur = dict(cur, arrive=round(max(cur["arrive"], min(t["arrive"] for t in tpl)), 3))
                    says_who = True
                    st["sn_after_call"] += 1
                else:
                    st["sn_dup_after_template"] += 1
                nxt = _without(cur, g)
                if nxt is None:
                    if says_who:
                        cur = dict(cur, new_types=[], kept_after_call=True)
                        continue
                    log.append({"half": half, "t": ln["event_t"], "decision": f"sn_{g}_said_by_template",
                                "text": ln["text"]})
                    cur = None
                    break
                cur = nxt
                continue
            if g not in cfg.confirm:  # rule 3: kept as it is
                continue
            conf = matched or [e for e in ev if e["group"] == g and ln["event_t"] - cfg.match_after <= e["t"] <=
                               ln["event_t"] + cfg.match_before and e["t_said"] <= ln["arrive"] + cfg.confirm_wait]
            if conf:  # rule 2: said when E2E-Spot has seen it too
                t_known = min(s["t_said"] for s in conf)
                if t_known > cur["arrive"]:
                    cur = dict(cur, arrive=round(t_known, 3))
                    st["sn_waited_for_spot"] += 1
                if not matched:
                    cur = dict(cur, spot=cur["spot"] + [{"label": c["label"], "t": c["t"], "t_said": c["t_said"],
                                                         "score": c["score"]} for c in conf[:1]])
                continue
            st[f"sn_not_confirmed_{g}"] += 1
            log.append({"half": half, "t": ln["event_t"], "decision": f"sn_{g}_not_confirmed", "text": ln["text"]})
            nxt = _without(cur, g)
            if nxt is None:
                cur = dict(cur, new_types=[], kept_after_call=True) if says_who else None
                if cur is None:
                    break
            else:
                cur = nxt
        if cur is None:
            st["sn_dropped"] += 1
            continue
        if not cur["spot"]:
            st["sn_kept_no_spot"] += 1
        out_sn.append(cur)

    lines = sorted(out_sn + out_tpl, key=lambda x: (x["arrive"], x["priority"]))
    st["lines_out"] = len(lines)
    st["sn_lines_out"] = len(out_sn)
    return lines, dict(st, mode=cfg.mode), log


# ------------------------------------------------------------------ plug into the old pipeline (this process only)

STATE = {"half": None, "events": {}, "cfg": None, "stats": {}, "log": []}
HALF_OF = re.compile(r"(?:^|[\\/])([12])_720p\.vtt$")


def install(events_by_half, cfg):
    """wrap yes_flow.event_lines.build (after no_flow_local.event_fix, which must be installed first) and
    pipeline.test_pipeline_fill.read_vtt (to know which half build() is called for). Idempotent."""
    from pipeline import test_pipeline_fill as TPF
    STATE.update(events=events_by_half, cfg=cfg, stats={}, log=[])
    if getattr(EL.build, "_v862", False):
        return
    inner, read = EL.build, TPF.read_vtt

    def read_vtt(path, *a, **kw):
        m = HALF_OF.search(str(path))
        STATE["half"] = int(m.group(1)) if m else None
        return read(path, *a, **kw)

    def build(cues, pk=None, *a, **kw):
        lines, st = inner(cues, pk, *a, **kw)
        h = STATE["half"]
        if h is None or h not in STATE["events"]:
            return lines, st
        fused, fst, flog = fuse_half(lines, STATE["events"][h], STATE["cfg"], half=h)
        STATE["stats"][h] = fst
        STATE["log"] += flog
        return fused, dict(st, event_lines=len(fused), fuse=fst)

    build._v862 = True
    build._v856 = getattr(inner, "_v856", False)  # event_fix.install() sees it is in place and does not wrap again
    EL.build, TPF.read_vtt = build, read_vtt
