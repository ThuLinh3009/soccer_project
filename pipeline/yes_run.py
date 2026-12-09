"""YES flow only (v8.32): SoccerNarrate-7B on the video of one match, nothing else.

No metadata, no roster, no check, no no flow: the model as its authors run it (yes_flow/run_yes.py SoccerNarrateBackend:
same decoding as their benchmark script), on each half of the match.

    video_dir/1_720p.mp4, 2_720p.mp4  ->  out/1_720p.vtt, 2_720p.vtt   one cue per second (what the model said)
                                          out/1_720p.txt, 2_720p.txt   the same as sentences with their video time
                                          out/timing.json              compute time per video second, GPU

A half stopped in the middle (Colab disconnect) goes on where it stopped when the same command is run again
(SoccerNarrate writes its .vtt second by second; the model restarts with its last words as previous text). A half
already done is not run again (--overwrite runs it again).

usage (GPU, SoccerNarrate env: scripts/colab_setup.sh):
    python -m pipeline.yes_run --video_dir "<videos>/2026-07-05 - Brazil 1 - 2 Norway" --out "<out>" \
        --sn_repo /content/SoccerNarrate --weights /content/SoccerNarrate-7B
test without a model: --fake --duration 300
"""
import glob
import json
import os
import time
from argparse import ArgumentParser

from pipeline.test_pipeline import Progress, consolidate, mmss, tail_words
from yes_flow import event_lines as EL
from yes_flow import run_yes as RY
from yes_flow.vtt import coverage, read_vtt


def log(msg):
    print(msg, flush=True)


def find_video(video_dir, half, names):
    for n in names:
        p = os.path.join(video_dir, n.format(half=half))
        if os.path.exists(p):
            return p
    return None


def sentences(cues):
    """cues of a half -> [(video second, sentence)]: repeated words between cues removed, cut at sentence ends."""
    out, cur, start = [], [], None
    for c in EL.clean_cues(cues):
        if not c["text"]:
            if cur:
                out.append((start, EL.tidy(" ".join(cur))))
                cur = []
            continue
        if not c["new"]:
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


def write_txt(vtt, txt, half):
    cues = read_vtt(vtt)
    lines = sentences(cues)
    with open(txt, "w", encoding="utf-8") as f:
        f.write(f"# half {half}: what SoccerNarrate said, as sentences, with the time in the video (mm:ss)\n")
        for t, s in lines:
            f.write(f"{mmss(t)}  {s}\n")
    spoken = sum(1 for c in cues if c["text"])
    return len(cues), spoken, len(lines)


def save_timing(tpath, half, h):
    """(v8.32) halves run in parallel by other processes write the same timing.json: under a lock file, re-read it
    and change only this half."""
    lock = tpath + ".lock"
    for _ in range(600):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.time() - os.path.getmtime(lock) > 60:  # left by a killed process
                os.remove(lock)
            time.sleep(0.1)
    else:
        fd = None
    try:
        now = json.load(open(tpath)) if os.path.exists(tpath) else {}
        now[str(half)] = h
        with open(tpath + f".tmp{half}", "w") as f:
            json.dump(now, f, indent=1)
        os.replace(tpath + f".tmp{half}", tpath)
    finally:
        if fd is not None:
            os.close(fd)
            os.remove(lock)


def main(a):
    os.makedirs(a.out, exist_ok=True)
    game = os.path.basename(os.path.normpath(a.video_dir or "fake"))
    tpath = os.path.join(a.out, "timing.json")
    timing = json.load(open(tpath)) if os.path.exists(tpath) else {}
    backend = None
    for half in a.halves:
        vtt = os.path.join(a.out, f"{half}_720p.vtt")
        video = find_video(a.video_dir, half, a.video_names) if a.video_dir else None
        if not video and not a.fake:
            raise SystemExit(f"half {half}: no video in {a.video_dir} ({', '.join(a.video_names)})")
        vsec = RY.video_seconds(video) if video else None
        expected = min(a.duration or 1e9, vsec or a.duration or 2760.0)
        work = vtt + ".part"
        if a.overwrite:
            for p in glob.glob(glob.escape(vtt) + "*"):
                os.remove(p)
        if os.path.exists(vtt):
            ok, covered, _ = RY.is_complete(vtt, expected)
            if ok:
                log(f"half {half}: already done ({covered / 60:.1f} min) -> {vtt}")
                write_txt(vtt, vtt[:-4] + ".txt", half)
                continue
            os.replace(vtt, work)  # shorter than asked (e.g. a 10-min test before): go on from its end
        consolidate(work)
        start, prev = 0, ""
        if os.path.exists(work):
            old = read_vtt(work)
            done = int(coverage(old)[0])
            if 30 <= done < expected - 2:
                start, prev = done, tail_words([c for c in old if c["start"] < done])
            else:
                os.remove(work)
        if backend is None:
            backend = RY.FakeBackend(crash_after=a.fake_crash_after) if a.fake else \
                RY.SoccerNarrateBackend(a.sn_repo, a.weights)
        seed = RY.stable_int(f"{a.seed}|{game}|{half}") % (2 ** 31)
        query = RY.pick_query(a.seed, f"test/yes/{game}", half)
        out_file = f"{work}.seg{start}" if start else work
        log(f"half {half}: SoccerNarrate on {video or '(fake)'} ({expected / 60:.1f} min, prompt '{query}')"
            + (f", GOING ON from {mmss(start)}" if start else ""))
        prog = Progress(out_file, half, start, expected, a.progress_every)
        prog.start()
        t0 = time.time()
        try:
            backend.run(video, out_file, query, prev, expected - start, seed, start=start)
        finally:
            prog.done.set()
        spent = time.time() - t0
        consolidate(work)
        ok, covered, n = RY.is_complete(work, expected)
        h = timing.setdefault(str(half), {"segments": []})
        h["segments"] = [x for x in h["segments"] if x["start"] < start] + \
                        [{"start": start, "end": round(covered, 1), "compute_s": round(spent, 1)}]
        h["gpu"] = backend.gpu()
        h["video_s"] = round(sum(x["end"] - x["start"] for x in h["segments"]), 1)
        h["compute_s"] = round(sum(x["compute_s"] for x in h["segments"]), 1)
        h["s_per_video_s"] = round(h["compute_s"] / h["video_s"], 3) if h["video_s"] else None
        h["resumed_at"] = [x["start"] for x in h["segments"] if x["start"] > 0]
        save_timing(tpath, half, h)
        if not ok:
            raise SystemExit(f"half {half}: the model covers {covered:.0f} s of {expected:.0f} s ({n} cues): see the "
                             f"log above; run the same command again to go on")
        os.replace(work, vtt)
        n_cues, spoken, n_sent = write_txt(vtt, vtt[:-4] + ".txt", half)
        log(f"half {half}: done, {covered / 60:.1f} min of video in {spent / 60:.1f} min ({h['s_per_video_s']} s of "
            f"compute per video second on {h['gpu']}) | {spoken} of {n_cues} seconds with words, {n_sent} sentences "
            f"-> {vtt} (+ .txt)")
    log(f"output: {a.out}")


def parser():
    p = ArgumentParser(description="YES flow only: SoccerNarrate-7B on the video of one match")
    p.add_argument("--video_dir", default=None, help="folder with 1_720p.mp4 / 2_720p.mp4")
    p.add_argument("--out", required=True)
    p.add_argument("--halves", type=int, nargs="+", default=[1, 2])
    p.add_argument("--duration", type=float, default=0, help="only the first N s of each half (0 = whole half)")
    p.add_argument("--video_names", nargs="+", default=["{half}_720p.mp4", "{half}_720p.mkv", "{half}_224p.mp4"])
    p.add_argument("--sn_repo", default="/content/SoccerNarrate", help="clone of github.com/MCG-NJU/SoccerNarrate")
    p.add_argument("--weights", default="/content/SoccerNarrate-7B", help="folder of JiaZihan1/SoccerNarrate-7B")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--progress_every", type=float, default=120.0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--fake", action="store_true", help="no model (test of this script)")
    p.add_argument("--fake_crash_after", type=int, default=0)
    return p


if __name__ == "__main__":
    main(parser().parse_args())
