"""Yes flow -> event lines only (v8.28, test pipeline).

SoccerNarrate talks almost every second. In the test pipeline only its EVENT lines are said: the moments of the
label classes (Labels-v2 / Labels-caption: goal, penalty, cards, shots, corner, free kick, foul, offside,
substitution, kick-off, whistle, injury, added time, throw-in, ball out, clearance, goal kick; yes_flow/yes_events.py
TYPES). Every other second is background, and the background is said by the no flow (pre-kickoff data, always up to
date) instead: SoccerNarrate's background is from its training seasons (2014-2017) and is often wrong for the game.

Causal (live): an event line is built from what has been said up to its last second only.
    1. each cue (1 s) loses the words it repeats from the cue before ("touch. touch." -> "touch.");
    2. a cue with a NEW event type (not the same type in the last --dedup s) opens a line: up to `context` cues before
       it (back to the last sentence end or silence) + the cue + up to `follow` cues after it, until a sentence ends;
       the line is ready when its last cue has arrived (end of that second + inference time);
    3. names: every name is checked against the pre-kickoff roster (yes_flow/names.py): a name of the roster gets its
       right spelling, a name not in the game becomes "the player" (SoccerNarrate knows the players of 2014-2017).
A cue that repeats an event already reported (same type within --dedup s) is background.

usage (one half, print the lines):
    python -m yes_flow.event_lines --vtt ".../1_720p.vtt" --metadata "<metadata folder>"
"""
import json
import re
from argparse import ArgumentParser

from yes_flow import names as N
from yes_flow import roster as R
from yes_flow.vtt import read_vtt
from yes_flow.yes_events import PRIORITY, stream

END = re.compile(r"[.!?][\"'”]?$")


def strip_overlap(prev, cur, k_max=3):
    """SoccerNarrate starts a cue with the last word(s) of the cue before: drop them."""
    p, c = prev.split(), cur.split()
    for k in range(min(len(p), len(c), k_max), 0, -1):
        if [w.strip(",.!?;:\"'").lower() for w in p[-k:]] == [w.strip(",.!?;:\"'").lower() for w in c[:k]]:
            return " ".join(c[k:])
    return cur


def clean_cues(cues):
    out, prev = [], ""
    for c in cues:
        new = strip_overlap(prev, c["text"]) if c["text"] else ""
        out.append(dict(c, new=new))
        prev = c["text"]
    return out


def tidy(text):
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"([.!?])\1+", r"\1", text)
    text = re.sub(r"\b(\w+)(\s+\1\b)+", r"\1", text, flags=re.I)  # "Aguero Aguero", "The the": cue overlaps
    return text[:1].upper() + text[1:]


# a "goal" word that is not a goal now: "both teams can score", "easy to score", "wouldn't have scored", "need a goal",
# "the face of the goal", "shot on goal", "if the score stays"
GOAL_WORD = re.compile(r"\b(scores?|scored|goal|it'?s in|in the back of the net|into the (back of the )?net|"
                       r"finds the net|he'?s done it|own goal|equali[sz](er|es|ed))\b|goa+l+!", re.I)
NOT_NOW = re.compile(r"\b(can|could|would|wouldn'?t|will|won'?t|might|may|should|to|need|needs|needed|if|chance|"
                     r"hoping|looking for|try|trying|get|gets|find|finds|grab|of|on|at|towards|in|near|from|without|"
                     r"no|any|another)\s+(\w+\s+){0,2}$", re.I)


def goal_now(text):
    """True if at least one goal word of the line is said as a goal that just happened (not 'can score', 'need a
    goal', 'shot on goal', 'can find an equaliser')."""
    for m in GOAL_WORD.finditer(text):
        if not NOT_NOW.search(text[:m.start()][-40:]) and not text[m.end():].lstrip().startswith(("kick", "keeper",
                                                                                                  "line", "-")):
            return True
    return False


# nationalities said like names ("The Argentinean international", "The Scotsman"): not person names
DEMONYMS = """argentinean argentine scotsman englishman frenchman dutchman irishman welshman spaniard brazilian belgian
portuguese serbian ivorian nigerian ghanaian senegalese colombian uruguayan chilean croatian norwegian swede dane
austrian czech polish turkish greek russian ukrainian algerian moroccan egyptian cameroonian bosnian slovenian slovakian
mexican american canadian japanese korean australian italian german spanish french english welsh irish scottish dutch
swiss icelandic finnish danish swedish hungarian romanian bulgarian albanian georgian tunisian malian guinean congolese
jamaican venezuelan peruvian ecuadorian paraguayan bolivian brazilians argentines italians germans spaniards"""
# (v8.29) number words said at the start of a sentence ("Twelve minutes gone"): not names
NUMBER_WORDS = """eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty
sixty seventy eighty ninety hundred thousand"""


def name_checker(pk):
    """-> function(text) -> (checked text, records), or None without a roster."""
    if not pk:
        return None
    idx = N.build_index(R.people(pk))
    venue = pk.get("venue", "")
    stop = N.stop_words([pk["home"]["team"], pk["away"]["team"], venue, venue.split("(")[-1], DEMONYMS,
                         NUMBER_WORDS])
    # starts_sentence=False: a line often starts with a name ("Otamendi wanted it first"); common words at the start
    # of a sentence are still kept out by the word lists of names.py
    return lambda text: N.check_text(text, idx, stop, starts_sentence=False)


def build(cues, pk=None, context=2, follow=3, dedup=10.0, default_infer=0.3):
    """cues of one half (vtt.read_vtt) -> (event lines, stats). A line: t (first second), event_t, arrive, text,
    raw, types, priority, new_types, names. The live scheduler reads t / arrive / text / priority / new_types."""
    chunks = {c["t"]: c for c in stream(cues, dedup=dedup, default_infer=default_infer)}
    cl = clean_cues(cues)
    check = name_checker(pk)
    lines, used, i, dropped_goal = [], set(), 0, 0
    while i < len(cl):
        ch = chunks.get(cl[i]["start"])
        if not ch or not ch["new_types"] or ch["priority"] > 4:
            i += 1
            continue
        before = []
        for k in range(i - 1, max(-1, i - 1 - context), -1):
            t = cl[k]["new"]
            if not cl[k]["text"] or k in used or END.search(t or ""):
                break
            if t:
                before.insert(0, (k, t))
        first = before[0][0] if before else i
        parts = [t for _, t in before] + ([cl[i]["new"]] if cl[i]["new"] else [])
        types, new, last = list(ch["types"]), list(ch["new_types"]), i
        k = i + 1
        while k < len(cl) and k - i <= follow and not (parts and END.search(parts[-1])) and cl[k]["text"]:
            if cl[k]["new"]:
                parts.append(cl[k]["new"])
            nxt = chunks.get(cl[k]["start"])
            if nxt:
                types += [x for x in nxt["types"] if x not in types]
                new += [x for x in nxt["new_types"] if x not in new]
            last, k = k, k + 1
        raw = tidy(" ".join(parts))
        if "goal" in types and not goal_now(raw):  # "can score", "need a goal": not a goal now
            types.remove("goal")
            new = [x for x in new if x != "goal"]
            dropped_goal += 1
            if not new:  # nothing else new in it: background
                i += 1
                continue
        used.update(range(first, last + 1))
        text, recs = check(raw) if check else (raw, [])
        infer = cl[last]["infer"] if cl[last]["infer"] is not None else default_infer
        lines.append({"t": cl[first]["start"], "event_t": cl[i]["start"], "t_last": cl[last]["start"],
                      "arrive": round(cl[last]["end"] + infer, 3),
                      "text": tidy(text), "raw": raw, "types": types,
                      "priority": min(PRIORITY[x] for x in types), "new_types": new, "names": recs})
        i = last + 1
    spoken = [c for c in cl if c["text"]]
    in_lines = sum(1 for k in used if cl[k]["text"])
    recs = [r for ln in lines for r in ln["names"]]
    stats = {"cues": len(cl), "spoken_s": len(spoken), "event_lines": len(lines),
             "event_s": in_lines, "background_s": len(spoken) - in_lines,
             "by_priority": {f"P{p}": sum(1 for ln in lines if ln["priority"] == p) for p in range(1, 5)},
             "goal_words_not_goals": dropped_goal,
             "names_checked": len(recs), "names_fixed": sum(1 for r in recs if r["verdict"] == "match" and r["replaced_by"]),
             "names_removed": sum(1 for r in recs if r["verdict"] == "unknown"),
             "names_unsure": sum(1 for r in recs if r["verdict"] == "unsure")}
    return lines, stats


def main(a):
    pk = R.pre_kickoff_from_metadata(a.metadata) if a.metadata else None
    lines, stats = build(read_vtt(a.vtt), pk, context=a.context, follow=a.follow, dedup=a.dedup)
    for ln in lines:
        t = int(ln["event_t"])
        print(f"{t // 60:02d}:{t % 60:02d} P{ln['priority']} {','.join(ln['types']):<18} {ln['text']}"
              + (f"   [was: {ln['raw']}]" if ln["text"] != ln["raw"] else ""))
    print(json.dumps(stats))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"vtt": a.vtt, "stats": stats, "lines": lines}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    p = ArgumentParser(description="SoccerNarrate .vtt -> event lines only (names checked), causal")
    p.add_argument("--vtt", required=True)
    p.add_argument("--metadata", default=None, help="metadata folder (lineups.csv ...) for the name check")
    p.add_argument("--context", type=int, default=2, help="cues before the event cue (back to a sentence end)")
    p.add_argument("--follow", type=int, default=3, help="cues after it, until a sentence ends")
    p.add_argument("--dedup", type=float, default=10.0, help="same event type within this many s = not new")
    p.add_argument("--out", default=None)
    main(p.parse_args())
