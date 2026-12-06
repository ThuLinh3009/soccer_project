"""(copy of yes_flow/vtt.py, in paper/sn_common since v8.25) Read / write the WebVTT files of SoccerNarrate (streaming_vlm/inference/inference.py), v8.7.

One cue per second of video:
    00:12:03.000 --> 00:12:04.000
     Infer Time: 0.231s
     Costa cuts inside ...

The text of a cue ends with " ..." (the model's end-of-turn marker); a cue whose text is only " ..." is a silent
second. read_vtt() -> [{"start", "end", "text", "infer"}] with "text" cleaned ("" = silence).
"""
import re

TS = re.compile(r"(\d+):(\d{2}):(\d{2})\.(\d{3})\s*-->\s*(\d+):(\d{2}):(\d{2})\.(\d{3})")


def ts_to_sec(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def sec_to_ts(sec):
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{int(round((sec - int(sec)) * 1000)):03d}"


def clean_text(text):
    """' Costa shoots ...' -> 'Costa shoots'; ' ...' -> ''."""
    t = (text or "").strip()
    t = re.sub(r"\s*\.\.\.\s*$", "", t).strip()
    return "" if re.fullmatch(r"[.\s…]*", t) else t


def read_vtt(path):
    cues, cur = [], None
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\n")
            m = TS.search(line)
            if m:
                if cur:
                    cues.append(cur)
                g = m.groups()
                cur = {"start": ts_to_sec(*g[:4]), "end": ts_to_sec(*g[4:]), "text": "", "infer": None, "raw": ""}
                continue
            if cur is None:
                continue
            s = line.strip()
            mi = re.match(r"Infer Time:\s*([\d.]+)s", s)
            if mi:
                cur["infer"] = float(mi.group(1))
            elif s:
                cur["raw"] = (cur["raw"] + " " + s).strip()
    if cur:
        cues.append(cur)
    for c in cues:
        c["text"] = clean_text(c["raw"])
    return cues


def coverage(cues):
    """(seconds covered = end of the last cue, number of cues)."""
    return (cues[-1]["end"] if cues else 0.0), len(cues)


def write_vtt(path, cues):
    """cues: [{"start", "end", "text", "infer"?}] -> WebVTT in the same format as SoccerNarrate."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for c in cues:
            text = (c.get("text") or "").strip()
            f.write(f"{sec_to_ts(c['start'])} --> {sec_to_ts(c['end'])}\n"
                    f" Infer Time: {c.get('infer') or 0:.3f}s\n {text + ' ...' if text else '...'}\n\n")
