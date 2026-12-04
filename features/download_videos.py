"""Download SoccerNet broadcast videos game by game from Hugging Face into a folder, e.g. Google Drive on Colab (v8.3).

The videos are on the gated Hugging Face dataset SoccerNet/SoccerNet_raw_HQ (challenge games: SoccerNet_raw_HQ_Challenge),
one branch per quality: videos-224p (398x224), videos-720p, videos-HQ. Access needs a Hugging Face account that SoccerNet
approved (NDA), logged in with `huggingface-cli login` or HF_TOKEN. This script never reads, prints or stores the token.

Each file is downloaded to a local staging folder (--tmp), copied to --out as <file>.part, renamed when the size matches the
size listed on Hugging Face, then deleted from --tmp. Files already in --out with the right size are skipped, so the script
can be stopped and run again (Colab disconnects, Drive quota) without downloading anything twice.

Google Drive accepts about 750 GB of uploads per user per day: --budget_gb (default 700) stops the run before that. Run it
again the next day to continue.

Order: --first snarr_eval puts the 45 SoccerNarrate evaluation games first (the main test set of the paper), then the other
SoccerNet-Caption test games, then everything else.

usage:
    python -m features.download_videos --out /content/drive/MyDrive/soccer_project/SoccerNet --quality 720p --dry_run
    python -m features.download_videos --out /content/drive/MyDrive/soccer_project/SoccerNet --quality 720p \
        --tmp /content/sn_tmp --first snarr_eval --labels --budget_gb 700
"""
import json
import os
import re
import shutil
import sys
import time
import urllib.request
from argparse import ArgumentParser

REPOS = {"main": "SoccerNet/SoccerNet_raw_HQ", "challenge": "SoccerNet/SoccerNet_raw_HQ_Challenge"}
BRANCHES = {"224p": "videos-224p", "720p": "videos-720p", "HQ": "videos-HQ"}
LABELS_REPO = "SoccerNet/SN-Labels"
SNARR_EVAL = ("https://huggingface.co/datasets/JiaZihan1/SoccerNarrate-Data/resolve/main/"
              "sft/soccernet_test_with_seeks.jsonl")


def norm(game):
    return game.replace("\\", "/")


def game_lists(splits):
    from SoccerNet.utils import getListGames
    return [(norm(g), s) for s in splits for g in getListGames(s, "spotting")]


def snarr_eval_games():
    """The 45 held-out SoccerNarrate games, read from the video paths of their eval file (~15 MB, streamed)."""
    games = set()
    with urllib.request.urlopen(urllib.request.Request(SNARR_EVAL, headers={"User-Agent": "research-script"}),
                                timeout=120) as r:
        for line in r:
            for m in re.finditer(r'SoccerNet/videos/([^"]+?)/[12]_720p\.mkv', line[:4000].decode("utf-8", "ignore")):
                games.add(m.group(1))
    return games


def remote_sizes(api, repo, branch):
    """{game/file.mkv: bytes} of every video on that branch (one paginated listing)."""
    sizes = {}
    for f in api.list_repo_tree(repo, revision=branch, repo_type="dataset", recursive=True):
        size = getattr(f, "size", None)
        if size is not None and f.path.endswith(".mkv"):
            lfs = getattr(f, "lfs", None)
            sizes[f.path] = getattr(lfs, "size", None) or size
    return sizes


def gb(n):
    return n / 1e9


def main(args):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    api = HfApi()
    names = [f"1_{args.quality}.mkv", f"2_{args.quality}.mkv"]
    branch = BRANCHES[args.quality]
    games = game_lists(args.splits)

    if args.first == "snarr_eval":
        from SoccerNet.utils import getListGames
        first = snarr_eval_games()
        cap_test = {norm(g) for g in getListGames("test", "caption")}
        rank = lambda g: 0 if g in first else 1 if g in cap_test else 2
        games.sort(key=lambda gs: rank(gs[0]))
        print(f"order: {len(first)} SoccerNarrate eval games first, then the other caption test games, then the rest")

    sizes = {}
    for key in sorted({"challenge" if s == "challenge" else "main" for _, s in games}):
        try:
            got = remote_sizes(api, REPOS[key], branch)
        except Exception as e:  # gated repo without access, missing branch...
            print(f"cannot list {REPOS[key]}@{branch}: {type(e).__name__}: {e}")
            got = {}
        sizes.update({(key, p): s for p, s in got.items()})
        print(f"{REPOS[key]}@{branch}: {len(got)} videos, {gb(sum(got.values())):.1f} GB")

    todo, done, missing = [], [], []
    for g, s in games:
        key = "challenge" if s == "challenge" else "main"
        for n in names:
            rel = f"{g}/{n}"
            size = sizes.get((key, rel))
            if size is None:
                missing.append(rel)
                continue
            dst = os.path.join(args.out, rel)
            (done if os.path.exists(dst) and os.path.getsize(dst) == size else todo).append((key, rel, size))

    os.makedirs(args.out, exist_ok=True)
    free = shutil.disk_usage(args.out).free
    left = sum(s for _, _, s in todo)
    print(f"\n{len(games)} games, {args.quality}: {len(done) + len(todo)} files on Hugging Face "
          f"({gb(sum(s for _, _, s in done + todo)):.1f} GB), {len(missing)} not on Hugging Face")
    print(f"already in {args.out}: {len(done)} files ({gb(sum(s for _, _, s in done)):.1f} GB)")
    print(f"to download: {len(todo)} files, {gb(left):.1f} GB | free space at --out: {gb(free):.1f} GB")
    print(f"at {args.budget_gb:g} GB per run/day: about {max(1, -(-gb(left) // args.budget_gb)):.0f} run(s)")
    if missing[:3]:
        print("  e.g. not on Hugging Face:", ", ".join(missing[:3]))
    if left > free:
        print("WARNING: not enough free space at --out for everything left")

    if args.labels and not args.dry_run:
        pats = [f"{g}/{n}" for g, _ in games for n in ("Labels-v2.json", "Labels-caption.json")]
        snapshot_download(repo_id=LABELS_REPO, repo_type="dataset", revision="main", local_dir=args.out,
                          allow_patterns=pats)
        print(f"labels: Labels-v2.json / Labels-caption.json -> {args.out}")
    if args.dry_run or not todo:
        return 0

    tmp = args.tmp or args.out
    budget, sent, t0 = args.budget_gb * 1e9, 0, time.time()
    for i, (key, rel, size) in enumerate(todo[:args.max_files or None], start=1):
        if sent + size > budget:
            print(f"\nbudget {args.budget_gb:g} GB reached ({gb(sent):.1f} GB copied): run again later to continue")
            return 2
        dst = os.path.join(args.out, rel)
        try:
            path = hf_hub_download(REPOS[key], rel, revision=branch, repo_type="dataset", local_dir=tmp)
            if os.path.getsize(path) != size:
                raise IOError(f"downloaded size {os.path.getsize(path)} != {size}")
            if os.path.abspath(path) != os.path.abspath(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(path, dst + ".part")
                if os.path.getsize(dst + ".part") != size:
                    raise IOError("copy is incomplete")
                os.replace(dst + ".part", dst)
                os.remove(path)
        except Exception as e:
            print(f"\nstopped at {rel}: {type(e).__name__}: {e}")
            print("Drive full or daily upload quota (~750 GB) reached, or the network dropped: run again later.")
            return 3
        sent += size
        rate = sent / max(1e-9, time.time() - t0)
        print(f"[{i}/{len(todo)}] {rel} {gb(size):.2f} GB | {gb(sent):.1f} GB this run, {rate / 1e6:.0f} MB/s", flush=True)
    print(f"\ndone: {gb(sent):.1f} GB copied to {args.out}")
    return 0


if __name__ == "__main__":
    p = ArgumentParser(description="Download SoccerNet videos from Hugging Face, game by game, resumable")
    p.add_argument("--out", required=True, help="target folder, e.g. /content/drive/MyDrive/soccer_project/SoccerNet")
    p.add_argument("--quality", choices=list(BRANCHES), default="720p")
    p.add_argument("--splits", nargs="+", default=["train", "valid", "test", "challenge"])
    p.add_argument("--first", choices=["none", "snarr_eval"], default="snarr_eval")
    p.add_argument("--tmp", help="local staging folder (Colab: /content/sn_tmp); default: download straight into --out")
    p.add_argument("--labels", action="store_true", help="also fetch Labels-v2.json and Labels-caption.json (small)")
    p.add_argument("--budget_gb", type=float, default=700, help="stop before copying more than this in one run")
    p.add_argument("--max_files", type=int, default=0, help="only the first N files (test)")
    p.add_argument("--dry_run", action="store_true", help="only list what would be downloaded")
    sys.exit(main(p.parse_args()))
