"""Subtitles of the AI commentary (v8.66, burn on the GPU v8.67), from what is really heard.

Input: video/audio_timeline.json of voice/tts_v2.py (pipeline/test_pipeline_fill.py writes it next to the videos).
Every clip there has the time it is heard (start / end, seconds of the half, after the moves and the speed-ups of the
voice step) and the words that are said (a no line cut by an event keeps only the words said). The commentary
timeline (timeline/commentary_timeline.json, optional) tells which line is an event, a yes background sentence or a no
line, and which line was cut.

    one clip  -> one or more cues: at most --max_lines lines of --width characters; a long clip is split at the
                 sentence ends, then at the words; the time of the clip is shared by the number of characters
    colours   -> event lines (goal, shot, card, corner ...)  yellow
                 yes background sentences (SoccerNarrate)     light green
                 no lines (pre-kickoff facts)                  white
                 a cut line ends with "…"
    halves    -> <out>/<half>_commentary.srt / .ass (time of the half video) and match_commentary.srt / .ass (time of
                 match_commentary.mp4: half 2 starts after the length of half 1, --half_lengths)

Video (ffmpeg, optional; --ffmpeg or the FFMPEG environment variable, default `ffmpeg`):
    --sidecar  match_commentary.srt / .ass next to the video, same name: VLC and most players load them by themselves
    --soft     <video>_sub.mp4: a subtitle track (mov_text, no colours) the viewer turns on and off; no re-encoding
    --mkv      <video>_sub.mkv: the .ass track (colours kept in VLC, mpv); no re-encoding
    --burn     <video>_burned.mp4: the text drawn on the picture, seen in every player (Drive, phone ...);
               re-encoded on the GPU (h264_nvenc) when there is one, else on the CPU (libx264); --encoder
    --start / --end  (match time, MM:SS or H:MM:SS) with --burn / --soft / --mkv: only that part of the match

usage
  python -m subtitles.make_subs --audio_timeline "<out>/video/audio_timeline.json" \
      --video "<out>/video/match_commentary.mp4" --sidecar --mkv
  a 2-minute burned sample:  ... --burn --start 17:00 --end 19:00
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import time

from subtitles import VERSION

COLOURS = {"event": "FFD84A", "bg": "B9F2B4", "no": "FFFFFF"}  # RGB
NAMES = {"event": "câu sự kiện (YES)", "bg": "câu nền SoccerNarrate (YES)", "no": "câu luồng NO"}
SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


# ------------------------------------------------------------------ reading

def game_seconds(game_time):
    """'1 - 03:07' -> (1, 187)"""
    half, clock = game_time.split(" - ")
    m, s = clock.split(":")
    return int(half), int(m) * 60 + int(s)


def kind_of(clip, comment=None):
    """event | bg | no. From the commentary timeline when the line is found there, else from the clip itself
    (flow no -> no; code BG -> yes background; any other yes line is an event line)."""
    if comment is not None:
        k = comment.get("kind")
        if k == "bg":
            return "bg"
        if k == "no" or comment.get("flow") == "no":
            return "no"
        return "event"
    if clip.get("flow") == "no":
        return "no"
    return "bg" if clip.get("code") == "BG" else "event"


def match_comments(clips, comments):
    """clip index -> its line of the commentary timeline (same half and text, nearest planned time)"""
    by_text = {}
    for c in comments:
        by_text.setdefault((c["half"], c["text"].strip()), []).append(c)
    found = {}
    for i, clip in enumerate(clips):
        cands = by_text.get((clip["half"], clip["text"].strip()))
        if not cands:
            continue
        planned = game_seconds(clip["planned"])[1] if clip.get("planned") else clip["start"]
        found[i] = min(cands, key=lambda c: abs(c["second"] - planned))
    return found


def load(audio_timeline, timeline=None):
    with open(audio_timeline, encoding="utf-8") as f:
        audio = json.load(f)
    clips = sorted(audio["clips"], key=lambda c: (c["half"], c["start"]))
    tl = None
    if timeline and os.path.exists(timeline):
        with open(timeline, encoding="utf-8") as f:
            tl = json.load(f)
    found = match_comments(clips, tl["comments"]) if tl else {}
    lines = []
    for i, clip in enumerate(clips):
        text = re.sub(r"\s+", " ", clip["text"]).strip()
        if not text:
            continue
        comment = found.get(i)
        cut = bool(comment and comment.get("cut"))
        if cut and not text.endswith(("…", "...")):
            text = text.rstrip(",;:- ") + "…"
        lines.append({"half": clip["half"], "start": float(clip["start"]), "end": float(clip["end"]), "text": text,
                      "kind": kind_of(clip, comment), "cut": cut, "matched": comment is not None})
    return audio, tl, lines


# ------------------------------------------------------------------ cues

def wrap(text, width):
    out, cur = [], ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > width:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    if cur:
        out.append(cur)
    if len(out) == 2:  # two lines of about the same length ("... the Newcastle Utd / head coach.", not ".../coach.")
        words = text.split()
        best = None
        for k in range(1, len(words)):
            a, b = " ".join(words[:k]), " ".join(words[k:])
            if len(a) <= width and len(b) <= width and (best is None or abs(len(a) - len(b)) < best[0]):
                best = (abs(len(a) - len(b)), [a, b])
        if best:
            out = best[1]
    return out


def pieces(text, width=42, max_lines=2):
    """the text of one clip -> cues, each a list of at most max_lines lines; sentences kept whole when they fit"""
    out, cur = [], ""
    for s in SENTENCE_END.split(text):
        joined = f"{cur} {s}" if cur else s
        if len(wrap(joined, width)) <= max_lines:
            cur = joined
            continue
        if cur:
            out.append(wrap(cur, width))
        lines = wrap(s, width)
        if len(lines) <= max_lines:
            cur = s
        else:
            for k in range(0, len(lines), max_lines):
                out.append(lines[k:k + max_lines])
            cur = ""
    if cur:
        out.append(wrap(cur, width))
    return out


def make_cues(lines, half_lengths, width=42, max_lines=2, hold=0.4, min_cue=0.6):
    """-> cues {half, start, end, lines, kind}; time of the half video, never past the half, never over the next line"""
    cues = []
    for i, ln in enumerate(lines):
        half_len = half_lengths.get(ln["half"])
        start, end = ln["start"], ln["end"]
        if half_len is not None:
            if start >= half_len:
                continue
            end = min(end, half_len)
        nxt = lines[i + 1]["start"] if i + 1 < len(lines) and lines[i + 1]["half"] == ln["half"] else None
        ps = pieces(ln["text"], width, max_lines)
        sizes = [max(len(" ".join(p)), 1) for p in ps]
        total, t = sum(sizes), start
        dur = max(end - start, min_cue)
        for k, (p, n) in enumerate(zip(ps, sizes)):
            a = t
            b = a + dur * n / total
            t = b
            if k == len(ps) - 1:  # the last piece stays a little after the voice, not over the next line
                limit = [b + hold]
                if nxt is not None:
                    limit.append(nxt - 0.05)
                if half_len is not None:
                    limit.append(half_len)
                b = max(min(limit), b if nxt is None or b <= nxt - 0.05 else a + 0.3)
            if half_len is not None:
                b = min(b, half_len)
            if b - a < 0.1:
                continue
            cues.append({"half": ln["half"], "start": round(a, 3), "end": round(b, 3), "lines": p, "kind": ln["kind"]})
    return cues


def shift(cues, offsets):
    return [dict(c, start=round(c["start"] + offsets[c["half"]], 3), end=round(c["end"] + offsets[c["half"]], 3))
            for c in cues]


def window(cues, t0, t1):
    """cues of [t0, t1) moved to start at 0"""
    out = []
    for c in cues:
        if c["end"] <= t0 or c["start"] >= t1:
            continue
        out.append(dict(c, start=round(max(c["start"], t0) - t0, 3), end=round(min(c["end"], t1) - t0, 3)))
    return out


# ------------------------------------------------------------------ writing

def srt_time(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def ass_time(t):
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def write_srt(path, cues, colours=True):
    with open(path, "w", encoding="utf-8") as f:
        for i, c in enumerate(cues, 1):
            text = "\n".join(c["lines"])
            if colours and c["kind"] != "no":
                text = f'<font color="#{COLOURS[c["kind"]]}">{text}</font>'
            f.write(f"{i}\n{srt_time(c['start'])} --> {srt_time(c['end'])}\n{text}\n\n")


def clock(t):
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def write_events(path, lines, offsets):
    """the event lines (yellow), one row each: where to look in match_commentary.mp4 and in the half video"""
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["match_video", "half", "half_video", "seconds_heard", "cut", "text"])
        for ln in lines:
            if ln["kind"] != "event":
                continue
            w.writerow([clock(ln["start"] + offsets.get(ln["half"], 0.0)), ln["half"], clock(ln["start"]),
                        f"{ln['end'] - ln['start']:.1f}", "yes" if ln["cut"] else "", ln["text"]])


def ass_colour(rgb, alpha="00"):
    return f"&H{alpha}{rgb[4:6]}{rgb[2:4]}{rgb[0:2]}"


def write_ass(path, cues, size=34, title="AI commentary"):
    style = ("Style: {name},Arial,{size},{colour},&H00FFFFFF,&H00000000,&H90000000,{bold},0,0,0,100,100,0,0,1,"
             "2.5,1,2,70,70,34,1")
    head = ["[Script Info]", f"Title: {title}", "ScriptType: v4.00+", "PlayResX: 1280", "PlayResY: 720",
            "WrapStyle: 2", "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
            "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
            "MarginL, MarginR, MarginV, Encoding"]
    names = {"event": "Event", "bg": "YesBackground", "no": "No"}
    for kind, name in names.items():
        head.append(style.format(name=name, size=size, colour=ass_colour(COLOURS[kind]),
                                 bold=-1 if kind == "event" else 0))
    head += ["", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(head) + "\n")
        for c in cues:
            text = r"\N".join(ln.replace("\\", "/").replace("{", "(").replace("}", ")") for ln in c["lines"])
            f.write(f"Dialogue: 0,{ass_time(c['start'])},{ass_time(c['end'])},{names[c['kind']]},,0,0,0,,{text}\n")


# ------------------------------------------------------------------ video

def ffmpeg_exe(given=None):
    exe = given or os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not exe:
        raise SystemExit("ffmpeg not found: give --ffmpeg <path> or set FFMPEG (e.g. pip install imageio-ffmpeg, "
                         "python -c \"import imageio_ffmpeg as i; print(i.get_ffmpeg_exe())\")")
    return exe


def run(cmd, cwd=None):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise SystemExit(f"ffmpeg failed ({r.returncode}):\n" + r.stderr[-2000:])


def seek_args(t0, t1):
    out = []
    if t0:
        out += ["-ss", f"{t0:.3f}"]
    if t1 is not None:
        out += ["-t", f"{t1 - (t0 or 0):.3f}"]
    return out


def soft_mp4(ff, video, srt, out, t0=None, t1=None):
    run([ff, "-y", "-loglevel", "error", *seek_args(t0, t1), "-i", video, "-i", srt, "-map", "0:v:0", "-map", "0:a?",
         "-map", "1:0", "-c:v", "copy", "-c:a", "copy", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng",
         "-disposition:s:0", "default", out])


def soft_mkv(ff, video, ass, out, t0=None, t1=None):
    run([ff, "-y", "-loglevel", "error", *seek_args(t0, t1), "-i", video, "-i", ass, "-map", "0:v:0", "-map", "0:a?",
         "-map", "1:0", "-c", "copy", "-metadata:s:s:0", "language=eng", "-disposition:s:0", "default", out])


NVENC = ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "23", "-b:v", "0"]


def x264(crf):
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf)]


def nvenc_works(ff):
    """h264_nvenc is in most ffmpeg builds; it works only with an NVIDIA GPU and its driver: try one short encode"""
    r = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=s=320x240:d=0.2:r=25",
                        *NVENC, "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode == 0


def pick_encoder(ff, want="auto", crf=21):
    """-> (name, ffmpeg args). auto = h264_nvenc (GPU) when it works, else libx264 (CPU)"""
    if want == "libx264":
        return "libx264", x264(crf)
    if nvenc_works(ff):
        return "h264_nvenc", NVENC
    if want == "h264_nvenc":
        raise SystemExit("h264_nvenc does not work here (no NVIDIA GPU / driver): --encoder auto or libx264")
    return "libx264", x264(crf)


def run_progress(cmd, cwd=None, total=None, every=30.0):
    """ffmpeg with -progress on stdout: prints the part done every `every` seconds"""
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    other, last, t_start, done, speed = [], 0.0, time.time(), 0.0, ""
    for line in p.stdout:
        key, _, val = line.strip().partition("=")
        if key in ("out_time_us", "out_time_ms") and val.strip().lstrip("-").isdigit():
            done = max(done, int(val) / 1e6)
        elif key == "speed":
            speed = val.strip()
        elif key == "progress":
            if time.time() - last >= every or val == "end":
                last = time.time()
                pct = f"{100 * done / total:5.1f}% " if total else ""
                print(f"  {pct}{clock(done)}{' / ' + clock(total) if total else ''} | speed {speed} | "
                      f"{(time.time() - t_start) / 60:.1f} min", flush=True)
        elif line.strip():
            other.append(line.rstrip())
    if p.wait():
        raise SystemExit(f"ffmpeg failed ({p.returncode}):\n" + "\n".join(other[-30:]))


def burn(ff, video, ass, out, t0=None, t1=None, crf=21, encoder="auto", total=None):
    """the text drawn on the picture. The .ass is given by its name, with its folder as the working folder (no drive
    letter in the filter). GPU (h264_nvenc) when it works, else CPU (libx264); a failed GPU run is done again on CPU"""
    folder, name = os.path.split(os.path.abspath(ass))
    enc, args = pick_encoder(ff, encoder, crf)
    print(f"  encoder {enc}", flush=True)

    def go(enc_args):
        run_progress([ff, "-y", "-loglevel", "error", "-nostats", "-progress", "pipe:1", *seek_args(t0, t1),
                      "-i", os.path.abspath(video), "-vf", f"ass={name}", *enc_args, "-c:a", "copy",
                      "-movflags", "+faststart", os.path.abspath(out)], cwd=folder, total=total)
    try:
        go(args)
    except SystemExit as e:
        if enc != "h264_nvenc" or encoder != "auto":
            raise
        print(f"  h264_nvenc failed, again with libx264 (CPU): {str(e)[-300:]}", flush=True)
        go(x264(crf))
    return enc


# ------------------------------------------------------------------ main

def match_time(value):
    """'17:00' / '1:17:00' / '1020' -> seconds"""
    if value in (None, ""):
        return None
    parts = [float(x) for x in str(value).split(":")]
    t = 0.0
    for p in parts:
        t = t * 60 + p
    return t


def half_lengths_of(a, tl, lines):
    if a.half_lengths:
        vals = [float(x) for x in a.half_lengths.split(",")]
        return {i + 1: v for i, v in enumerate(vals)}
    if tl and tl.get("half_lengths"):
        return {i + 1: float(v) for i, v in enumerate(tl["half_lengths"])}
    out = {}
    for ln in lines:
        out[ln["half"]] = max(out.get(ln["half"], 0.0), ln["end"])
    return out


def main(a):
    audio_dir = os.path.dirname(os.path.abspath(a.audio_timeline))
    timeline = a.timeline or os.path.join(os.path.dirname(audio_dir), "timeline", "commentary_timeline.json")
    out_dir = a.out_dir or os.path.join(audio_dir, "subtitles")
    os.makedirs(out_dir, exist_ok=True)
    audio, tl, lines = load(a.audio_timeline, timeline)
    halves = sorted({ln["half"] for ln in lines})
    lens = half_lengths_of(a, tl, lines)
    cues = make_cues(lines, lens, a.width, a.max_lines, a.hold)
    offsets, acc = {}, 0.0
    for h in sorted(set(halves) | set(lens)):
        offsets[h] = acc
        acc += lens.get(h, 0.0)
    written = []
    for h in halves:
        hc = [c for c in cues if c["half"] == h]
        for ext, fn in (("srt", lambda p, c: write_srt(p, c, not a.plain_srt)), ("ass", write_ass)):
            p = os.path.join(out_dir, f"{h}_commentary.{ext}")
            fn(p, hc)
            written.append(p)
    match_cues = shift(cues, offsets)
    match_srt = os.path.join(out_dir, "match_commentary.srt")
    match_ass = os.path.join(out_dir, "match_commentary.ass")
    write_srt(match_srt, match_cues, not a.plain_srt)
    write_ass(match_ass, match_cues, title=audio.get("game", "AI commentary"))
    plain = os.path.join(out_dir, "match_commentary_plain.srt")  # mov_text keeps no colours: no tags in it
    write_srt(plain, match_cues, colours=False)
    events = os.path.join(out_dir, "match_commentary_events.csv")
    write_events(events, lines, offsets)
    written += [match_srt, match_ass, plain, events]

    report = {"version": VERSION, "game": audio.get("game"), "audio_timeline": os.path.abspath(a.audio_timeline),
              "timeline": os.path.abspath(timeline) if tl else None, "half_lengths": lens, "match_offsets": offsets,
              "clips": len(lines), "clips_found_in_timeline": sum(ln["matched"] for ln in lines),
              "cut_lines": sum(ln["cut"] for ln in lines), "cues": len(cues),
              "cues_per_half": {h: sum(c["half"] == h for c in cues) for h in halves},
              "lines_per_kind": {k: sum(ln["kind"] == k for ln in lines) for k in COLOURS},
              "colours": {NAMES[k]: "#" + v for k, v in COLOURS.items()},
              "longest_line_chars": max((len(x) for c in cues for x in c["lines"]), default=0),
              "outputs": []}

    if a.video and (a.sidecar or a.soft or a.mkv or a.burn):
        video = os.path.abspath(a.video)
        base = os.path.splitext(video)[0]
        t0, t1 = match_time(a.start), match_time(a.end)
        part = t0 is not None or t1 is not None
        span = (t1 if t1 is not None else sum(lens.values())) - (t0 or 0.0)
        tag = f"_{int((t0 or 0) // 60):02d}m{int((t0 or 0) % 60):02d}" if part else ""
        srt_v, ass_v, plain_v = match_srt, match_ass, plain
        if part:  # the subtitles of that part, moved to start at 0 (the video is cut at the same time)
            wc = window(match_cues, t0 or 0.0, t1 if t1 is not None else float("inf"))
            srt_v = os.path.join(out_dir, f"part{tag}.srt")
            ass_v = os.path.join(out_dir, f"part{tag}.ass")
            plain_v = os.path.join(out_dir, f"part{tag}_plain.srt")
            write_srt(srt_v, wc, not a.plain_srt)
            write_ass(ass_v, wc, title=audio.get("game", "AI commentary"))
            write_srt(plain_v, wc, colours=False)
        if a.sidecar:
            for src, ext in ((match_srt, ".srt"), (match_ass, ".ass")):
                dst = base + ext
                if os.path.exists(dst) and not a.overwrite:
                    print(f"kept {dst} (already there; --overwrite to replace it)")
                    continue
                shutil.copyfile(src, dst)
                report["outputs"].append(dst)
                print(f"sidecar -> {dst}")
        ff = ffmpeg_exe(a.ffmpeg) if (a.soft or a.mkv or a.burn) else None
        jobs = [(a.soft, f"{base}{tag}_sub.mp4", lambda o: soft_mp4(ff, video, plain_v, o, t0, t1)),
                (a.mkv, f"{base}{tag}_sub.mkv", lambda o: soft_mkv(ff, video, ass_v, o, t0, t1)),
                (a.burn, f"{base}{tag}_burned.mp4",
                 lambda o: burn(ff, video, ass_v, o, t0, t1, a.crf, a.encoder, span))]
        for on, out, fn in jobs:
            if not on:
                continue
            if os.path.exists(out) and not a.overwrite:
                print(f"kept {out} (already there; --overwrite to replace it)")
                continue
            print(f"writing {out} ...", flush=True)
            fn(out)
            report["outputs"].append(out)
            print(f"  -> {out} ({os.path.getsize(out) / 1e6:.0f} MB)")

    with open(os.path.join(out_dir, "subs_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"{report['clips']} lines heard -> {report['cues']} cues "
          f"(half " + ", ".join(f"{h}: {n}" for h, n in report["cues_per_half"].items()) + ") | "
          + ", ".join(f"{NAMES[k]} {n}" for k, n in report["lines_per_kind"].items())
          + f" | {report['cut_lines']} cut | half lengths {lens} -> {out_dir}")
    return report


def parser():
    p = argparse.ArgumentParser(description="Subtitles of the AI commentary from audio_timeline.json")
    p.add_argument("--audio_timeline", required=True, help="video/audio_timeline.json of voice/tts_v2.py")
    p.add_argument("--timeline", default=None,
                   help="commentary_timeline.json (kind of each line, cut lines); default ../timeline/ next to it")
    p.add_argument("--out_dir", default=None, help="default: <folder of audio_timeline.json>/subtitles")
    p.add_argument("--half_lengths", default=None,
                   help="seconds of each half video, e.g. 2700,3161 (default: half_lengths of the timeline)")
    p.add_argument("--width", type=int, default=42, help="characters per subtitle line")
    p.add_argument("--max_lines", type=int, default=2, help="lines per cue")
    p.add_argument("--hold", type=float, default=0.4, help="seconds a cue stays after the voice (not over the next)")
    p.add_argument("--plain_srt", action="store_true", help=".srt without <font color> tags")
    p.add_argument("--video", default=None, help="match_commentary.mp4 (both halves) for --sidecar/--soft/--mkv/--burn")
    p.add_argument("--sidecar", action="store_true", help="copy match_commentary.srt / .ass next to --video")
    p.add_argument("--soft", action="store_true", help="<video>_sub.mp4 with a subtitle track (no colours)")
    p.add_argument("--mkv", action="store_true", help="<video>_sub.mkv with the .ass track (colours)")
    p.add_argument("--burn", action="store_true", help="<video>_burned.mp4, text drawn on the picture (re-encoded)")
    p.add_argument("--start", default=None, help="only this part of the match video: from (MM:SS or H:MM:SS)")
    p.add_argument("--end", default=None, help="... to")
    p.add_argument("--crf", type=int, default=21, help="quality of --burn with libx264")
    p.add_argument("--encoder", default="auto", choices=["auto", "h264_nvenc", "libx264"],
                   help="--burn: auto = GPU (h264_nvenc) when it works, else CPU (libx264)")
    p.add_argument("--ffmpeg", default=None, help="ffmpeg executable (default: FFMPEG variable, then PATH)")
    p.add_argument("--overwrite", action="store_true", help="replace outputs that are already there")
    return p


if __name__ == "__main__":
    main(parser().parse_args())
