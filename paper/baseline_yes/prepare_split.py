"""Choose the games of a baseline run and write them in the form SoccerNarrate's own script reads (v8.8).

SoccerNarrate's streaming-vlm/streaming_vlm/inference/baseline_infer.py runs every game found under --annos_root:
    <annos_root>/<league>_<season>/<match>/        (it only looks at the folder names)
So the split is a tree of empty folders, one per chosen game; their script is run unchanged on it.

usage:
    python paper/baseline_yes/prepare_split.py --games eval --subset 2 --video_root /data/SoccerNet --out /data/work/paper_runs/test/split
    -> <out>/<league>_<season>/<match>/ (empty), <out>/games.txt, <out>/.paper_split
"""
import os
import shutil
import sys
from argparse import ArgumentParser

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # paper/ (v8.25)
from sn_common import games as G  # noqa: E402

MARK = ".paper_split"


def main(a):
    if os.path.isdir(a.out):
        if not os.path.exists(os.path.join(a.out, MARK)):
            raise SystemExit(f"{a.out} exists and was not made by this script: not touching it")
        shutil.rmtree(a.out)
    games = G.subset(G.read_list(a.games), a.subset, a.seed)
    os.makedirs(a.out)
    open(os.path.join(a.out, MARK), "w").close()
    kept, halves, missing = [], 0, []
    for g in games:
        found = G.halves_on_disk(a.video_root, g, "720p") if a.video_root else [(1, ""), (2, "")]
        if a.video_root and not found:
            missing.append((g, "no video"))
            continue
        if len(found) < 2:
            missing.append((g, f"only half {found[0][0]}"))
        os.makedirs(os.path.join(a.out, G.league_season_dir(g)), exist_ok=True)
        kept.append(g)
        halves += len(found)
    with open(os.path.join(a.out, "games.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(kept) + "\n")
    print(f"split '{a.games}'{f' subset {a.subset} (seed {a.seed})' if a.subset else ''}: {len(kept)} games, "
          f"{halves} halves with a 720p video -> {a.out}")
    for g, why in missing:
        print(f"  {why}: {g}")


if __name__ == "__main__":
    p = ArgumentParser(description="Games of a SoccerNarrate baseline run (annos-style folder tree)")
    p.add_argument("--games", default="eval", help="eval (45) | train (392) | all | a text file")
    p.add_argument("--subset", type=int, default=0, help="this many games only (fixed seed, leagues mixed)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--video_root", default=None, help="check which halves have a 720p video")
    p.add_argument("--out", required=True)
    main(p.parse_args())
