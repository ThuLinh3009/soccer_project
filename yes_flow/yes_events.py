"""Yes-flow text -> events with a priority for the speech scheduler (v8.7). Causal: the label of second t is decided
from the text said up to second t only (this chunk and the one before it, which is already known).

Priorities (voice/live_scheduler.py):
    P1 goal, penalty, red card (also second yellow)                  cuts any no-flow line at once
    P2 shot (on / off target, save, post), yellow card               cuts a FILL line; a key line may finish (~2 s)
    P3 corner, free kick, foul, offside, substitution, kick-off,     waits (up to ~6 s), never cuts
       (v8.28) whistle (half / full time), injury, added time
    P4 throw-in, ball out of play, goal kick, clearance              never cuts, dropped after ~3 s
    P5 anything else said by the yes flow (description, build-up)    never cuts, dropped after ~4 s

Labels-v2 classes are mapped to the same types (LABELS_V2) so that evaluate.py can score the detection.

usage:
    python -m yes_flow.yes_events --vtt ".../1_720p.vtt" --out yes_stream_1.json
"""
import json
import re
from argparse import ArgumentParser

from yes_flow.vtt import read_vtt

TYPES = [  # (type, priority, pattern); checked in this order, a chunk may get several types
    ("goal", 1, r"\b(scores?|scored|it'?s in\b|in the back of the net|into the (back of the )?net|what a goal|"
                r"(?:a|his|her|their|the|first|second|third|opening|winning|equali[sz]ing|stunning|great|fine|"
                r"brilliant|superb|lovely|wonderful) goal\b(?![- ]?(kick|keeper|line|mouth|side|scorer))|goa+l+!|"
                r"he'?s done it|equali[sz]er|equali[sz]es|finds the net|own goal)"),
    ("penalty", 1, r"\b(penalty|spot[- ]kick)\b(?![- ]?(area|box|spot\b|appeal|shout))"),
    ("red", 1, r"\b(red card|sent off|second yellow|marching orders|straight red)\b"),
    ("shot", 2, r"\b(shoots?|shot|strike[sd]?|struck|effort|volley\w*|header|heads? (it )?(over|wide|at|towards)|"
                r"saved?|saves|keeper (holds|gathers|parries)|parried|off the (post|bar|crossbar)|hits the "
                r"(post|bar|woodwork)|over the bar|fires?|curls?|blocked shot)\b"),
    ("yellow", 2, r"\b(yellow card|booked|booking|cautioned|in the book|a yellow)\b"),
    ("corner", 3, r"\bcorners?\b(?![- ]flag)"),
    ("freekick", 3, r"\bfree[- ]kicks?\b"),
    ("foul", 3, r"\b(foul(ed|s)?|brought down|tripped|clipped|blows for)\b"),
    ("offside", 3, r"\boffside\b"),
    ("sub", 3, r"\b(substitution|comes on|coming on|replaced by|replaces|makes way|change for)\b"),
    ("kickoff", 3, r"\b(kick[- ]?off|we'?re under ?way|under ?way here)\b"),
    # (v8.28) the three Labels-caption classes that had no type: whistle (half-time / full-time), injury, time (added)
    ("whistle", 3, r"\b(half[- ]time|full[- ]time|final whistle|end of the (first |second )?half|blows (his|the|for) "
                   r"(whistle|half|full)|that'?s the (end|break))\b"),
    ("injury", 3, r"\b(injur(y|ed|ies)|treatment|physio|stretcher|medical staff|down injured)\b"),
    ("addedtime", 3, r"\b(added time|stoppage[- ]time|injury[- ]time|minutes? (of )?added|fourth official (holds|shows|"
                     r"puts))\b"),
    ("throwin", 4, r"\bthrow[- ]?ins?\b"),
    ("goalkick", 4, r"\bgoal[- ]kicks?\b"),
    ("out", 4, r"\b(out of play|goes out|out for a|over the (by-?)?line|behind for)\b"),
    ("clearance", 4, r"\b(clear(ed|s|ance)|hoofs?( it)?|headed away|hacked away)\b"),
]
PRIORITY = {t: p for t, p, _ in TYPES}
COMPILED = [(t, p, re.compile(rx, re.I)) for t, p, rx in TYPES]
# SoccerNet Labels-v2 (17 classes) -> type of this module
LABELS_V2 = {"Goal": "goal", "Penalty": "penalty", "Red card": "red", "Yellow->red card": "red",
             "Shots on target": "shot", "Shots off target": "shot", "Yellow card": "yellow", "Corner": "corner",
             "Direct free-kick": "freekick", "Indirect free-kick": "freekick", "Foul": "foul", "Offside": "offside",
             "Substitution": "sub", "Kick-off": "kickoff", "Throw-in": "throwin", "Ball out of play": "out",
             "Clearance": "clearance"}


def classify(text):
    """-> [types] found in the text (a goal mention also implies nothing else is needed)."""
    found = [t for t, _, rx in COMPILED if rx.search(text or "")]
    if "goal" in found and "goalkick" in found:
        found.remove("goal")
    if "red" in found and "yellow" in found:
        found.remove("yellow")  # "second yellow" is a red
    return found


def stream(cues, dedup=10.0, default_infer=0.3):
    """cues of one half (vtt.read_vtt) -> chunks [{t, arrive, text, words, types, priority, new_types}].
    arrive = end of the second + inference time: the earliest moment the text exists (live). Silent seconds are
    kept out. new_types: types not seen in the previous `dedup` seconds (a new event, not the same one again)."""
    out, last_seen, prev_text = [], {}, ""
    for c in cues:
        text = c["text"]
        if not text:
            prev_text = ""
            continue
        window = (prev_text + " " + text).strip()  # causal: the previous chunk is already known at second t
        types = classify(window)
        own = classify(text)
        # a type found only in the previous chunk was already reported there: keep it, but it is not new
        new = [t for t in types if t in own and c["start"] - last_seen.get(t, -1e9) > dedup]
        for t in own:
            last_seen[t] = c["start"]
        prio = min([PRIORITY[t] for t in own] or [5])
        out.append({"t": c["start"], "arrive": round(c["end"] + (c["infer"] if c["infer"] is not None else default_infer), 3),
                    "text": text, "words": len(text.split()), "types": own, "priority": prio, "new_types": new})
        prev_text = text
    return out


def main(args):
    chunks = stream(read_vtt(args.vtt), dedup=args.dedup)
    by = {}
    for c in chunks:
        for t in c["new_types"]:
            by[t] = by.get(t, 0) + 1
    print(f"{len(chunks)} spoken seconds, new events: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"vtt": args.vtt, "chunks": chunks}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    p = ArgumentParser(description="SoccerNarrate .vtt -> prioritised event stream (causal)")
    p.add_argument("--vtt", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--dedup", type=float, default=10.0)
    main(p.parse_args())
