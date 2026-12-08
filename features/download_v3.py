"""Download SoccerNet-v3 (Frames-v3.zip + Labels-v3.json) from Hugging Face into a folder, e.g. Google Drive on Colab (v8.27).

Same data as
    SoccerNetDownloader(LocalDirectory="soccernetv3").downloadGames(
        files=["Labels-v3.json", "Frames-v3.zip"], split=["train", "valid", "test"], task="frames")
i.e. 400 games (train 290, valid 55, test 55), about 47 GB of zips. The SoccerNet library itself now fetches them from:
    Frames-v3.zip   SoccerNet/SoccerNet_raw_HQ, branch frames-v3   (gated: needs the SoccerNet-approved HF account)
    Labels-v3.json  SoccerNet/SN-Labels, branch main                 (public)
The 43 challenge games have frames but no public Labels-v3.json.

Each file is downloaded to a local staging folder (--tmp), copied to --out as <file>.part, renamed when the size matches
the size listed on Hugging Face, then deleted from --tmp. Files already in --out with the right size are skipped, so the
script can be stopped and run again (Colab disconnects) without downloading anything twice. The token is never read,
printed or stored here: huggingface_hub uses the login (HF_TOKEN / Colab secret).

usage:
    python -m features.download_v3 --out /content/drive/MyDrive/soccer_project/soccernetv3 --dry_run
    python -m features.download_v3 --out /content/drive/MyDrive/soccer_project/soccernetv3 --tmp /content/sn3_tmp
"""
import os
import shutil
import sys
import time
from argparse import ArgumentParser

FRAMES = ("SoccerNet/SoccerNet_raw_HQ", "frames-v3", "Frames-v3.zip")
LABELS = ("SoccerNet/SN-Labels", "main", "Labels-v3.json")


def gb(n):
    return n / 1e9


def game_list(splits):
    from SoccerNet.utils import getListGames
    return [(g.replace("\\", "/"), s) for s in splits for g in getListGames(s, task="frames")]


def remote_sizes(api, repo, branch, name):
    """{game/name: bytes} for every file called `name` on that branch (one paginated listing)."""
    sizes = {}
    for f in api.list_repo_tree(repo, revision=branch, repo_type="dataset", recursive=True):
        size = getattr(f, "size", None)
        if size is not None and f.path.endswith("/" + name):
            lfs = getattr(f, "lfs", None)
            sizes[f.path] = getattr(lfs, "size", None) or size
    return sizes


def main(args):
    from huggingface_hub import HfApi, auth_check

    try:
        auth_check(FRAMES[0], repo_type="dataset")
        print(f"access to {FRAMES[0]}: OK")
    except Exception as e:
        print(f"ERROR: no access to {FRAMES[0]} ({type(e).__name__}). Log in with the Hugging Face account SoccerNet "
              f"approved (https://huggingface.co/datasets/{FRAMES[0]} must not ask to request access); on Colab: "
              "Secrets -> HF_TOKEN with Notebook access on.")
        return 1

    api = HfApi()
    games = game_list(args.splits)
    todo, done, missing = [], [], []
    for repo, branch, name in (FRAMES, LABELS):
        sizes = remote_sizes(api, repo, branch, name)
        print(f"{repo}@{branch}: {len(sizes)} x {name}, {gb(sum(sizes.values())):.1f} GB")
        for g, s in games:
            rel = f"{g}/{name}"
            size = sizes.get(rel)
            if size is None:
                missing.append(rel)
                continue
            dst = os.path.join(args.out, rel)
            item = (repo, branch, rel, size)
            (done if os.path.exists(dst) and os.path.getsize(dst) == size else todo).append(item)

    print(f"\n{len(games)} games ({', '.join(args.splits)}): {len(done) + len(todo)} files on Hugging Face "
          f"({gb(sum(x[3] for x in done + todo)):.1f} GB), {len(missing)} not on Hugging Face")
    print(f"already in {args.out}: {len(done)} files ({gb(sum(x[3] for x in done)):.1f} GB)")
    print(f"to download: {len(todo)} files ({sum(x[2].endswith('.zip') for x in todo)} Frames-v3.zip), "
          f"{gb(sum(x[3] for x in todo)):.1f} GB")
    if missing[:3]:
        print("  e.g. not on Hugging Face:", ", ".join(missing[:3]))
    if args.dry_run or not todo:
        return 0
    return download(args, todo[:args.max_files or None])


def download(args, todo):
    from huggingface_hub import hf_hub_download

    tmp = args.tmp or args.out
    sent, t0 = 0, time.time()
    for i, (repo, branch, rel, size) in enumerate(todo, start=1):
        dst = os.path.join(args.out, rel)
        big = size > 1e6
        if big:
            print(f"[{i}/{len(todo)}] {rel} ({gb(size):.2f} GB) ...", flush=True)
        try:
            path = hf_hub_download(repo, rel, revision=branch, repo_type="dataset", local_dir=tmp)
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
            print(f"\nstopped at {rel}: {type(e).__name__}: {str(e).splitlines()[0][:300]}")
            print("Network dropped, Drive full or Drive daily upload quota (~750 GB) reached: run again to continue.")
            return 3
        sent += size
        if big:
            print(f"    on Drive: {gb(sent):.1f} GB this run, {sent / max(1e-9, time.time() - t0) / 1e6:.0f} MB/s",
                  flush=True)
        elif i % 50 == 0 or i == len(todo):
            print(f"[{i}/{len(todo)}] labels copied", flush=True)
    print(f"\ndone: {len(todo)} files, {gb(sent):.1f} GB copied to {args.out}")
    return 0


if __name__ == "__main__":
    p = ArgumentParser(description="Download SoccerNet-v3 frames + labels from Hugging Face, file by file, resumable")
    p.add_argument("--out", required=True, help="target folder, e.g. /content/drive/MyDrive/soccer_project/soccernetv3")
    p.add_argument("--splits", nargs="+", default=["train", "valid", "test"],
                   help="add 'challenge' for its 43 games (frames only, no public labels)")
    p.add_argument("--tmp", help="local staging folder (Colab: /content/sn3_tmp); default: download straight into --out")
    p.add_argument("--max_files", type=int, default=0, help="only the first N files to download (test)")
    p.add_argument("--dry_run", action="store_true", help="only list what would be downloaded")
    sys.exit(main(p.parse_args()))
