"""python -m subtitles.tests.test_subs  (from the repo root); the ffmpeg part runs when ffmpeg is found (FFMPEG or PATH)"""
import json
import os
import re
import shutil
import subprocess
import tempfile

from subtitles import make_subs as ms


def clip(half, start, end, text, flow="yes", code="", planned=None):
    s = int(start)
    return {"half": half, "start": start, "end": end, "text": text, "flow": flow, "code": code,
            "planned": planned or f"{half} - {s // 60:02d}:{s % 60:02d}"}


def fixture(folder):
    long_no = ("In defence for Newcastle we have Daryl Janmaat, Chancel Mbemba, Fabricio Coloccini and Paul Dummett. "
               "The midfield features Moussa Sissoko, Jack Colback, Vurnon Anita,")
    clips = [clip(1, 5.0, 12.0, "Hello and welcome to St. James' Park.", "no", "A1"),
             clip(1, 53.0, 63.0, long_no, "no", "FILL"),
             clip(1, 63.2, 65.0, "Goal! Wijnaldum heads it in!"),
             clip(1, 66.0, 70.0, "Chelsea keep the ball in midfield.", code="BG"),
             clip(1, 2698.0, 2701.5, "And that is half time.", "no", "FILL"),
             clip(2, 3.0, 6.0, "We are back under way.", "no", "FILL")]
    comments = [{"half": c["half"], "second": int(c["start"]), "text": c["text"], "flow": c["flow"],
                 "kind": {"": "call", "BG": "bg"}.get(c["code"], "no") if c["flow"] == "yes" else "no",
                 "cut": c is clips[1]} for c in clips]
    os.makedirs(os.path.join(folder, "video"))
    os.makedirs(os.path.join(folder, "timeline"))
    with open(os.path.join(folder, "video", "audio_timeline.json"), "w", encoding="utf-8") as f:
        json.dump({"game": "test", "clips": clips}, f)
    with open(os.path.join(folder, "timeline", "commentary_timeline.json"), "w", encoding="utf-8") as f:
        json.dump({"half_lengths": [2700, 3000], "comments": comments}, f)
    return os.path.join(folder, "video", "audio_timeline.json")


def srt_cues(path):
    blocks = open(path, encoding="utf-8").read().strip().split("\n\n")
    out = []
    for b in blocks:
        lines = b.split("\n")
        a, z = lines[1].split(" --> ")
        sec = lambda t: (lambda h, m, s: int(h) * 3600 + int(m) * 60 + float(s.replace(",", ".")))(*t.split(":"))
        out.append((sec(a), sec(z), lines[2:]))
    return out


def test_cues(folder):
    at = fixture(folder)
    args = ms.parser().parse_args(["--audio_timeline", at])
    rep = ms.main(args)
    out = os.path.join(folder, "video", "subtitles")
    assert rep["clips_found_in_timeline"] == 6 and rep["cut_lines"] == 1, rep
    assert rep["lines_per_kind"] == {"event": 1, "bg": 1, "no": 4}, rep["lines_per_kind"]
    cues = srt_cues(os.path.join(out, "match_commentary.srt"))
    for (a1, z1, _), (a2, _, _) in zip(cues, cues[1:]):
        assert a1 < z1 <= a2 + 1e-6, (a1, z1, a2)  # in order, never over the next one
    for _, _, lines in cues:
        assert 1 <= len(lines) <= 2
        assert all(len(re.sub(r"<[^>]+>", "", x)) <= 42 for x in lines), lines
    text = open(os.path.join(out, "match_commentary.srt"), encoding="utf-8").read()
    assert "Anita…" in text, "a cut line ends with …"
    assert '<font color="#FFD84A">Goal! Wijnaldum heads it in!</font>' in text
    assert '<font color="#B9F2B4">' in text
    h1 = srt_cues(os.path.join(out, "1_commentary.srt"))
    assert max(z for _, z, _ in h1) <= 2700 + 1e-6, "half 1 never past its length"
    last = cues[-1]
    assert abs(last[0] - (2700 + 3.0)) < 1e-3, f"half 2 is moved by the length of half 1: {last}"
    ass = open(os.path.join(out, "match_commentary.ass"), encoding="utf-8").read()
    assert "Style: Event,Arial,34,&H004AD8FF" in ass and ",Event,,0,0,0,,Goal!" in ass
    plain = open(os.path.join(out, "match_commentary_plain.srt"), encoding="utf-8").read()
    assert "<font" not in plain
    ev = open(os.path.join(out, "match_commentary_events.csv"), encoding="utf-8-sig").read().splitlines()
    assert len(ev) == 2 and ev[1].startswith("01:03,1,01:03,1.8,,Goal!"), ev
    print(f"cues ok: {len(cues)} cues")
    return at


def test_ffmpeg(folder, at):
    ff = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not ff:
        print("ffmpeg not found: video part skipped")
        return
    video = os.path.join(folder, "video", "match_commentary.mp4")
    subprocess.run([ff, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=green:s=320x180:d=80:r=10",
                    "-f", "lavfi", "-i", "sine=f=440:d=80", "-c:v", "libx264", "-c:a", "aac", "-shortest", video],
                   check=True)
    ms.main(ms.parser().parse_args(["--audio_timeline", at, "--video", video, "--sidecar", "--soft", "--mkv",
                                    "--ffmpeg", ff]))
    ms.main(ms.parser().parse_args(["--audio_timeline", at, "--video", video, "--burn", "--start", "1:00",
                                    "--end", "1:10", "--ffmpeg", ff]))
    for name in ("match_commentary.srt", "match_commentary.ass", "match_commentary_sub.mp4",
                 "match_commentary_sub.mkv", "match_commentary_01m00_burned.mp4"):
        p = os.path.join(folder, "video", name)
        assert os.path.exists(p) and os.path.getsize(p) > 0, p
    probe = subprocess.run([ff, "-i", os.path.join(folder, "video", "match_commentary_sub.mkv")],
                           capture_output=True, text=True).stderr
    assert "Subtitle: ass" in probe, probe
    probe = subprocess.run([ff, "-i", os.path.join(folder, "video", "match_commentary_sub.mp4")],
                           capture_output=True, text=True).stderr
    assert "Subtitle: mov_text" in probe, probe
    part = srt_cues(os.path.join(folder, "video", "subtitles", "part_01m00.srt"))
    assert part and part[0][0] >= 0 and part[-1][1] <= 10 + 1e-6, part
    print("ffmpeg ok: sidecar, soft mp4, mkv, burned part")


if __name__ == "__main__":
    d = tempfile.mkdtemp()
    try:
        test_ffmpeg(d, test_cues(d))
        print("all subtitle tests passed")
    finally:
        shutil.rmtree(d, ignore_errors=True)
