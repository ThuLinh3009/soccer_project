"""Progress of a baseline run, and clean-up of halves left unfinished by a crash (v8.8).

SoccerNarrate's baseline_infer.py writes each .vtt second by second and, when run again, skips every half whose
.vtt exists, even one cut short by a crash or a disconnection. Before (re)starting a run, `--clean` moves those
unfinished files to <output_root>/../_incomplete/ so that their script runs those halves again from the start.
Never use --clean while the run is going (the files being written would look unfinished): run_baseline.sh calls it
only when no process of that run is alive.

A half is finished when its last cue reaches min(--duration, video length) - 2 s.

usage:
    python paper/baseline_yes/status.py --split /data/work/paper_runs/full/split --video_root /data/SoccerNet \
        --output_root /data/work/paper_runs/full/SoccerNarrate-7B [--duration 300] [--clean] [--procs 8]
"""
import os
import shutil
import statistics
import sys
from argparse import ArgumentParser

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # paper/ (v8.25)
from sn_common import games as G  # noqa: E402
from sn_common.media import video_seconds  # noqa: E402
from sn_common.vtt import read_vtt  # noqa: E402


def jobs(split, video_root, max_jobs=0):
    """The halves baseline_infer.py runs, in its order (sorted by <league>_<season>/<match>, then half); with
    max_jobs > 0 only the first ones, as its --max_jobs."""
    out = [(g, half, path) for g in G.read_list(os.path.join(split, "games.txt"))
           for half, path in G.halves_on_disk(video_root, g, "720p")]
    out.sort(key=lambda j: (G.league_season_dir(j[0]), j[1]))
    return out[:max_jobs] if max_jobs > 0 else out


def main(a):
    cap = a.duration if a.duration > 0 else 6000.0
    done, unfinished, todo, infer, video_done, video_left = [], [], [], [], 0.0, 0.0
    for g, half, path in jobs(a.split, a.video_root, a.max_jobs):
        vtt = os.path.join(a.output_root, G.league_season_dir(g), f"{half}_720p.vtt")
        vs = video_seconds(path) or cap
        expected = min(cap, vs)
        if not os.path.exists(vtt):
            todo.append((g, half))
            video_left += expected
            continue
        cues = read_vtt(vtt)
        covered = cues[-1]["end"] if cues else 0.0
        if covered >= expected - 2:
            done.append((g, half))
            video_done += covered
            infer += [c["infer"] for c in cues if c["infer"] is not None]
        else:
            unfinished.append((g, half, vtt, covered, expected))
            video_left += expected
    print(f"finished {len(done)} | unfinished {len(unfinished)} | not started {len(todo)} halves "
          f"({video_done / 3600:.1f} h of video done, {video_left / 3600:.1f} h of video left)")
    if infer:
        p50 = statistics.median(infer)
        p95 = sorted(infer)[int(0.95 * (len(infer) - 1))]
        mean = statistics.mean(infer)
        print(f"time per 1 s step: p50 {p50:.3f} s, p95 {p95:.3f} s, mean {mean:.3f} s (RTF per process {mean:.2f})")
        print(f"time left with {a.procs} processes: about {video_left * mean / a.procs / 3600:.1f} h")
    for g, half, vtt, cov, exp in unfinished:
        print(f"  unfinished: {g} half {half}: {cov:.0f} / {exp:.0f} s")
        if a.clean:
            dst = os.path.join(os.path.dirname(os.path.normpath(a.output_root)), "_incomplete",
                               G.league_season_dir(g), f"{half}_720p.vtt")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(vtt, dst)
            print(f"    moved to {dst} (it will run again from 0 s)")


if __name__ == "__main__":
    p = ArgumentParser(description="Progress of a SoccerNarrate baseline run; --clean unfinished halves")
    p.add_argument("--split", required=True, help="folder made by prepare_split.py")
    p.add_argument("--video_root", required=True)
    p.add_argument("--output_root", required=True, help="--output_root of baseline_infer.py")
    p.add_argument("--duration", type=float, default=0, help="the --duration given to baseline_infer.py (0 = 6000)")
    p.add_argument("--max_jobs", type=int, default=0, help="the --max_jobs given to baseline_infer.py (0 = all)")
    p.add_argument("--procs", type=int, default=1, help="processes running, for the time left")
    p.add_argument("--clean", action="store_true", help="move unfinished .vtt away (only when the run is stopped)")
    main(p.parse_args())
