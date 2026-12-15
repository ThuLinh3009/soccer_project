"""Live check of SoccerNarrate's background sentences (v8.38, pipeline/test_pipeline_fill.py).

The yes flow (SoccerNarrate-7B) talks almost every second. Its EVENT lines are kept as in pipeline/test_pipeline.py
(yes_flow/event_lines.py). Its BACKGROUND (everything else) is now kept too when it is not wrong, and only the wrong
sentences are left out: the no flow (pre-kickoff data, gpt-4o-mini) speaks in their place and in the silences.

Live, no look-ahead: a background sentence is judged when its last second has been said, from its own words, the
pre-kickoff data of the match (line-up, coaches, referee, teams, competition, round, stadium) and the match clock.
Nothing that is known only after kick-off is read (no score, no goals, no cards, no changes, no attendance).

    background sentence  = spoken seconds outside the event lines, joined and cut at a sentence end (pipeline/
                           check_yes.py background(), here with the time its last second arrives)
    facts                = pipeline/check_yes.py FactChecker without the truth: names against the line-up, clock,
                           competition, stadium, other teams, history / records
    + live claims        = a score, who leads, a celebration, a goal: the live match has no known score, and
                           SoccerNarrate makes goals up (Brazil-Norway v8.37: 28 of 31 goal calls were not real). A
                           goal is said only by the event lines (yes_flow/event_lines.py), never by the background
    decision             KEEP   no fact is wrong, doubtful or unverifiable and no live claim (names get the line-up
                                spelling)
                         REPLACE a fact is WRONG (name not in the match, other stadium / competition, clock off by
                                more than 3 min), DOUBT (unclear name, other team) or UNVERIFIABLE (records, history,
                                transfers: SoccerNarrate learned 2014-2017 football), or a live claim
                         SHORT  fewer than --min_words words (a piece cut by a silence): not said

usage (one half, print the decisions; no audio, no LLM):
    python -m pipeline.fill_check --vtt ".../1_720p.vtt" --metadata "<metadata>/<match>" --half 1
"""
import json
import os
import re
from argparse import ArgumentParser
from collections import Counter

from pipeline import check_yes as CY
from yes_flow import event_lines as EL
from yes_flow import names as N
from yes_flow import roster as R
from yes_flow.vtt import read_vtt

# match_info.csv fields known before kick-off that the fact checker reads (never score, attendance, winner...)
PRE_KICKOFF_INFO = ("home_team", "away_team", "competition", "competition_full", "stage", "matchday", "stadium",
                    "city")
# the state of the match (score, lead): unknown live. Like commentary/no_flow_v2.py LIVE_WORDS (not imported: it needs
# the SoccerNet package), without the words that also describe play ('behind the defence', 'ahead of him', 'level')
LIVE_CLAIM = re.compile(r"\b(goalless|scoreless|nil|all square|on level terms|level at|equali[sz]\w*|scored|scorer|"
                        r"scores|scoreboard|scoreline|deficit|(take|takes|took|have|has|had|extend|extends|double|"
                        r"doubles) (the|their|a|an) lead|in the lead|go ahead|goes ahead|(are|is|were|was|still) "
                        r"(winning|losing|ahead|behind|in front)|(lead|leads|leading) (by|\d|one|two|three)|celebrat\w*|"
                        r"final (results?|score|whistle))\b", re.I)
COUNTRIES = """Afghanistan Albania Algeria Andorra Angola Argentina Armenia Australia Austria Azerbaijan Belarus Belgium
Bolivia Bosnia Brazil Bulgaria Cameroon Canada Chile China Colombia Congo Croatia Cuba Cyprus Czechia Denmark Ecuador
Egypt England Estonia Finland France Georgia Germany Ghana Greece Haiti Honduras Hungary Iceland Iran Iraq Ireland
Israel Italy Ivory Jamaica Japan Jordan Kazakhstan Korea Kosovo Latvia Lithuania Luxembourg Mali Malta Mexico Moldova
Montenegro Morocco Netherlands Holland Nigeria Norway Panama Paraguay Peru Poland Portugal Qatar Romania Russia Arabia
Scotland Senegal Serbia Slovakia Slovenia Spain Sweden Switzerland Tunisia Turkey Ukraine Uruguay USA America States
Uzbekistan Venezuela Wales Zealand Curacao Europe Africa Asia"""


def background_sentences(cues, lines, context=2):
    """Background sentences of one half with their timing: [{t, t_last, arrive, text}]. Same cut as
    pipeline/check_yes.py background(); arrive = end of the last second + its inference time (live). A sentence that
    does not end with . ! ? (cut by a silence or at 40 words) waits `context` s more: the event line after it may
    still take its last seconds (yes_flow/event_lines.py looks back up to `context` cues)."""
    cl = EL.clean_cues(cues)
    spans = [(ln["t"], ln.get("t_last", ln["event_t"])) for ln in lines]
    out, cur, first, last = [], [], None, None

    def flush(ended):
        if not cur:
            return
        text = EL.tidy(" ".join(cur))
        if text.strip(" ."):
            c = cl[last]
            infer = c["infer"] if c["infer"] is not None else 0.3
            out.append({"t": cl[first]["start"], "t_last": c["start"],
                        "arrive": round(c["end"] + infer + (0 if ended else context), 3), "text": text})
        cur.clear()

    for i, c in enumerate(cl):
        bg = bool(c["text"]) and not any(a <= c["start"] <= b for a, b in spans)
        if not bg or not c["new"]:
            if cur and not bg:
                flush(False)
            continue
        if not cur:
            first = i
        cur.append(c["new"])
        last = i
        if EL.END.search(c["new"]) or len(" ".join(cur).split()) > 40:
            flush(bool(EL.END.search(c["new"])))
    flush(False)
    return out


class LiveBackgroundCheck:
    """Pre-kickoff data only. check(text, half, t_video) -> (decision, said_text, reasons)."""

    def __init__(self, pk, metadata, min_words=3, clock_offset=None):
        info_all = {r["field"]: r["value"] for r in R._read_csv(os.path.join(metadata, "match_info.csv"))}
        info = {k: v for k, v in info_all.items() if k in PRE_KICKOFF_INFO}
        # the clock: live, the broadcast clock is known; here video second = match second + offset (0: the half's
        # video starts at the kick-off; check_yes.py found +12 s / 0 s for Brazil-Norway, inside the 3 min tolerance)
        self.fc = CY.FactChecker(pk, info, goals=[], subs={}, starters=set(), offsets=clock_offset or {},
                                 have_truth=False)
        # names: the stop words of yes_flow/event_lines.py + plural nationalities ('Norwegians') and countries
        # ('France'): not person names. A country that is not in the match is still caught below ('other team').
        idx = N.build_index(R.people(pk))
        venue = pk.get("venue", "")
        demonyms = EL.DEMONYMS + " " + " ".join(w + "s" for w in EL.DEMONYMS.split())
        stop = N.stop_words([pk["home"]["team"], pk["away"]["team"], venue, venue.split("(")[-1], demonyms,
                             EL.NUMBER_WORDS, COUNTRIES])
        self.fc.check = lambda text: N.check_text(text, idx, stop, starts_sentence=False)
        mine = {N.plain(pk["home"]["team"]), N.plain(pk["away"]["team"])}
        self.other_countries = [c for c in COUNTRIES.split() if N.plain(c) not in mine
                                and c not in ("States", "America", "Europe", "Africa", "Asia", "Arabia", "Zealand")]
        # (two players with the same name, e.g. two Danilos: the match fails its margin but the name is right)
        self.exact = {N.plain(f) for p in R.people(pk) for f in N.forms(p)}
        self.min_words = min_words

    def check(self, text, half, t_video):
        said, _ = self.fc.check(text)
        if len(text.split()) < self.min_words:
            return "SHORT", said, ["fewer than %d words" % self.min_words]
        reasons = []
        for kind, surface, verdict, why in self.fc.facts(text, half, t_video):
            if kind == "name" and verdict == "DOUBT" and N.plain(surface) in self.exact:
                continue  # said exactly as a name of the line-up
            if verdict in ("WRONG", "DOUBT", "UNVERIFIABLE"):
                reasons.append(f"{kind} '{surface}': {verdict}" + (f" ({why})" if why else ""))
        for c in self.other_countries:
            if re.search(rf"\b{re.escape(c)}\b", text):
                reasons.append(f"team '{c}': not in this match")
        m = LIVE_CLAIM.search(text)
        if m:
            reasons.append(f"live '{m.group(0)}': the score is not known live")
        if any(not text[m.end():].lstrip().startswith(("kick", "keeper", "line", "-"))
               for m in EL.GOAL_WORD.finditer(text)):
            reasons.append("goal in the background (a goal is said by the event lines only)")
        return ("REPLACE" if reasons else "KEEP"), said, reasons


def judge_half(cues, lines, checker, half, context=2):
    """-> (background sentences with decision / said / reasons, stats)"""
    out = []
    for s in background_sentences(cues, lines, context):
        decision, said, reasons = checker.check(s["text"], half, s["t"])
        out.append(dict(s, half=half, decision=decision, said=EL.tidy(said), reasons=reasons))
    n = Counter(s["decision"] for s in out)
    sec = Counter()
    for s in out:
        sec[s["decision"]] += s["t_last"] - s["t"] + 1
    kinds = Counter(r.split(" ")[0] for s in out if s["decision"] == "REPLACE" for r in s["reasons"])
    stats = {"sentences": len(out), "keep": n["KEEP"], "replace": n["REPLACE"], "short": n["SHORT"],
             "keep_s": round(sec["KEEP"]), "replace_s": round(sec["REPLACE"]), "short_s": round(sec["SHORT"]),
             "replace_reasons": dict(kinds.most_common())}
    return out, stats


def main(a):
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    pk = R.pre_kickoff_from_metadata(a.metadata)
    if pk is None:
        raise SystemExit(f"no lineups.csv in {a.metadata}")
    cues = read_vtt(a.vtt)
    if a.duration:
        cues = [c for c in cues if c["start"] < a.duration]
    lines, _ = EL.build(cues, pk)
    sents, stats = judge_half(cues, lines, LiveBackgroundCheck(pk, a.metadata, a.min_words), a.half)
    for s in sents:
        t = int(s["t"])
        print(f"{t // 60:02d}:{t % 60:02d} {s['decision']:<7} {s['said']}" +
              (f"   <- {'; '.join(s['reasons'])}" if s["reasons"] else ""))
    print(json.dumps(stats))


if __name__ == "__main__":
    p = ArgumentParser(description="Live check of SoccerNarrate background sentences (pre-kickoff data only)")
    p.add_argument("--vtt", required=True)
    p.add_argument("--metadata", required=True)
    p.add_argument("--half", type=int, default=1)
    p.add_argument("--duration", type=float, default=0)
    p.add_argument("--min_words", type=int, default=3)
    main(p.parse_args())
