"""Lists of SoccerNet games (copy of yes_flow/games.py v8.7, in paper/sn_common since v8.25).

lists/snarr_eval_45.txt   the 45 held-out SoccerNarrate games (90 halves): the test set of the paper
lists/snarr_train.txt     the SoccerNarrate training games (392 games, 782 halves; 2 games have one half only)
Both were read from the video paths of sft/soccernet_{test,train}_with_seeks.jsonl (HF JiaZihan1/SoccerNarrate-Data).

A game is "<league>/<season>/<match>" (the SoccerNet folder), e.g.
    england_epl/2015-2016/2015-08-16 - 18-00 Manchester City 3 - 0 Chelsea

usage (what is on disk, which halves are missing):
    python -m sn_common.games --video_root /data/SoccerNet --list eval --subset 2
"""
import os
import random
from argparse import ArgumentParser

HERE = os.path.dirname(os.path.abspath(__file__))
LISTS = {"eval": "snarr_eval_45.txt", "train": "snarr_train.txt"}


def read_list(name_or_path):
    """'eval' | 'train' | 'all' (eval + train) | a text file with one game per line."""
    if name_or_path == "all":
        return read_list("eval") + [g for g in read_list("train") if g not in set(read_list("eval"))]
    path = os.path.join(HERE, "lists", LISTS[name_or_path]) if name_or_path in LISTS else name_or_path
    with open(path, encoding="utf-8") as f:
        return [line.strip().replace("\\", "/") for line in f if line.strip() and not line.startswith("#")]


def subset(games, n, seed=0):
    """n games picked with a fixed seed, one league after the other (round robin), so a small test still covers
    several leagues. n <= 0: all games."""
    if n <= 0 or n >= len(games):
        return list(games)
    rng = random.Random(seed)
    by_league = {}
    for g in games:
        by_league.setdefault(g.split("/")[0], []).append(g)
    for lst in by_league.values():
        rng.shuffle(lst)
    out, leagues = [], sorted(by_league)
    while len(out) < n:
        for lg in leagues:
            if by_league[lg] and len(out) < n:
                out.append(by_league[lg].pop())
    return out


def halves_on_disk(video_root, game, quality="720p"):
    """[(half, path)] of the videos found: <video_root>/<game>/<half>_<quality>.mkv (or .mp4)."""
    out = []
    for half in (1, 2):
        for ext in ("mkv", "mp4"):
            p = os.path.join(video_root, game, f"{half}_{quality}.{ext}")
            if os.path.exists(p):
                out.append((half, p))
                break
    return out


def league_season_dir(game):
    """'england_epl/2015-2016/<match>' -> 'england_epl_2015-2016/<match>': the layout SoccerNarrate's eval reads."""
    league, season, match = game.split("/", 2)
    return f"{league}_{season}/{match}"


def main(args):
    games = subset(read_list(args.list), args.subset, args.seed)
    n_halves, missing, no_caption = 0, [], []
    for g in games:
        found = halves_on_disk(args.video_root, g, args.quality) if args.video_root else []
        n_halves += len(found)
        if args.video_root and len(found) < 2:
            missing.append((g, [h for h, _ in found]))
        if args.video_root and not os.path.exists(os.path.join(args.labels_root or args.video_root, g,
                                                               "Labels-caption.json")):
            no_caption.append(g)
    print(f"{len(games)} games ({args.list}{f', subset {args.subset} seed {args.seed}' if args.subset else ''})")
    if args.video_root:
        print(f"{n_halves} halves found under {args.video_root}")
        for g, hs in missing:
            print(f"  missing half: {g} (found {hs or 'none'})")
        print(f"{len(no_caption)} games without Labels-caption.json (no roster: C1 cannot run there)")
        for g in no_caption[:20]:
            print(f"  no caption: {g}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("\n".join(games) + "\n")
        print(f"-> {args.out}")


if __name__ == "__main__":
    p = ArgumentParser(description="Lists of SoccerNet games for the yes flow")
    p.add_argument("--list", default="eval", help="eval | train | all | a text file (one game per line)")
    p.add_argument("--subset", type=int, default=0, help="keep this many games (fixed seed, leagues mixed); 0 = all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--video_root", default=None, help="SoccerNet root: <league>/<season>/<match>/1_720p.mkv")
    p.add_argument("--labels_root", default=None, help="tree with Labels-caption.json (default: --video_root)")
    p.add_argument("--quality", default="720p")
    p.add_argument("--out", default=None, help="write the chosen games to this file")
    main(p.parse_args())
