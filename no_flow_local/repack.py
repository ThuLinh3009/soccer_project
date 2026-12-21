"""(v8.55) The lines placed on the REAL length of their voice clips, so that no silence is left between them.

The schedule (commentary/no_flow_v2.py, voice/live_scheduler_fill.py) plans every line with an estimated length
(words / words per second), but Qwen3-TTS Ryan says 1.5 to 2.9 words per second from one line to the next. When a
run of lines ends early, voice/tts_v2.py makes the next line wait for its planned time: 13 silences over 3 s in the
first 10 minutes of the v8.54 run.

Here, once the clips are made (their real length is known), before voice/tts_v2.py places them:
- FIXED lines keep their time: the yes flow (events, calls, kept background), the script lines (welcome, teams,
  half-time, full-time...), the clock ('Forty minutes remain...');
- FLEXIBLE lines (the no flow's FILL facts, known before kick-off and true at any time) are packed one after the
  other, --tts_pause s apart. A line that does not fit before the next fixed line gives its turn to the next one that
  fits (up to LOOKAHEAD lines further, at most MAX_PULL s earlier than planned); a fixed line is never moved earlier;
- no flexible line before the first fixed line of the half (the welcome, the second-half line); the rules of the
  live scheduler stay: --p1_quiet s without a no line after a goal call or a P1 event, at most --max_len_hot s of
  no line in the 20 s after a P1-P3 event;
- a flexible line of the said part that finds no room is not said (the pool has more lines than time).
-> <out>/video/placed_timeline.json (the input of voice/tts_v2.py; the timeline it was made from is not changed)
"""
import json
import os

from commentary.commentary_timeline import format_game_time
from voice import live_scheduler_fill as LSF
from voice import tts_v2 as T

LOOKAHEAD = 40
MAX_PULL = 180.0


def fixed(c):
    if c.get("flow") != "no" or c.get("kind") in ("yes", "call", "bg"):
        return True
    if c.get("mandatory") or (c.get("code") or "FILL") != "FILL":
        return True
    return c.get("topic") == "clock" or bool(LSF.CLOCK.search(c.get("text") or ""))


def clip_seconds(path):
    """length of the clip as voice/tts_v2.py says it (silence cut at both ends)"""
    return len(T.trim(T.load_clip(path))) / T.RATE


def repack(timeline_path, out_path, items, a, window_end=None):
    """items: [{"c", "path"}] of TPF.voice_lines (clips made). window_end: {half: s} end of the said part (lines
    planned after it may be pulled in, up to the end of `items`). -> out_path, stats"""
    data = json.load(open(timeline_path, encoding="utf-8"))
    length = {}
    for x in items:
        if os.path.exists(x["path"]):
            length[(x["c"]["half"], round(float(x["c"]["second"]), 2), x["c"]["text"])] = clip_seconds(x["path"])

    def dur(c):
        return length.get((c["half"], round(float(c["second"]), 2), c["text"]))

    pause = a.tts_pause
    half_lens = data.get("half_lengths") or []
    drop, stats = set(), {}
    t0 = T.clock(a.tts_start) or 0.0
    for half in a.halves:
        hi = (window_end or {}).get(half) or (half_lens[half - 1] if len(half_lens) >= half else 1e9)
        lines = [c for c in data["comments"] if c["half"] == half and c.get("text") and dur(c) is not None
                 and c["second"] >= t0]
        if not lines:
            continue
        for c in lines:
            c["_d"] = dur(c)
        fix = sorted((c for c in lines if fixed(c) and c["second"] < hi), key=lambda c: c["second"])
        flex = sorted((c for c in lines if not fixed(c)), key=lambda c: c["second"])
        cur = min(c["second"] for c in (fix or lines))
        fi, moved, pulled, quiet_until, hot_until = 0, 0, 0, -1.0, -1.0
        p1_quiet, max_hot = getattr(a, "p1_quiet", 8.0), getattr(a, "max_len_hot", 6.0)
        while True:
            f = fix[fi] if fi < len(fix) else None
            limit = min(f["second"] if f else hi, hi) - pause  # a flexible line ends before this
            start = max(cur, quiet_until)
            pick = None
            for j, x in enumerate(flex[:LOOKAHEAD]):
                if x["second"] - start > MAX_PULL:
                    break
                if start + x["_d"] <= limit and (start >= hot_until or x["_d"] <= max_hot):
                    pick = j
                    break
            if pick is not None:
                x = flex.pop(pick)
                moved += abs(x["second"] - start) > 0.5
                pulled += x["second"] >= hi
                x["second"] = round(start, 2)
                x["slot"] = round(x["_d"] + pause, 2)  # no speed-up: it fits
                cur = start + x["_d"] + pause
                continue
            if f is None:
                break
            cur = max(f["second"], cur) + f["_d"] + pause
            if f.get("flow") == "yes" and (f.get("kind") == "call" or f.get("priority", 9) <= 1):
                quiet_until = max(quiet_until, f["second"] + p1_quiet)  # a goal: the no flow waits
            if f.get("flow") == "yes" and f.get("priority", 9) <= 3:
                hot_until = max(hot_until, f["second"] + 20.0)
            fi += 1
        left = [x for x in flex if x["second"] < hi]  # no room in the said part: not said
        drop.update(id(x) for x in left)
        stats[half] = {"lines": len(lines), "fixed": len(fix), "moved": moved, "pulled_in": pulled,
                       "not_said_no_room": len(left)}
    for c in data["comments"]:
        c.pop("_d", None)
        if c["half"] in a.halves:
            c["gameTime"] = format_game_time(c["half"], int(c["second"]))
    data["comments"] = sorted((c for c in data["comments"] if id(c) not in drop),
                              key=lambda c: (c["half"], c["second"], c.get("flow") == "no"))
    data["repacked"] = {"pause": pause, "halves": stats}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    return out_path, stats
