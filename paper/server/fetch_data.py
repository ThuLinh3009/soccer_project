"""Put the videos + labels of a set of games under VIDEO_ROOT, and check them (v8.17).

Two sources, the first one found is used:
  1. zip files made by paper/server/pack_drive_dataset.py, in --zip_dir (copied from Google Drive to the server):
     the split zips (SoccerNet_labels / _test45_ / _val45_ / _train_), or else the full-data zips (SoccerNet_full_*);
  2. Hugging Face, with an HF_TOKEN of an account that SoccerNet approved (NDA):
     videos SoccerNet/SoccerNet_raw_HQ (branch videos-720p), labels SoccerNet/SN-Labels (same as the Modal run).
Files already on disk are kept. Ends with a check: every game of the sets has both 720p halves and Labels-v2.json.

usage:
    python paper/server/fetch_data.py --sets test45 --video_root /data/SoccerNet --zip_dir /data/zips
    python paper/server/fetch_data.py --sets test45 val45 train --video_root /data/SoccerNet
"""
import glob
import os
import subprocess
import sys
from argparse import ArgumentParser

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from yes_flow import games as G  # noqa: E402

LISTS = os.path.join(os.path.dirname(os.path.abspath(G.__file__)), "lists")
SETS = {"test45": "snarr_eval_45.txt", "val45": "split3_val45.txt", "train": "split3_train.txt"}
NEEDED = ("1_720p.mkv", "2_720p.mkv", "Labels-v2.json")


def games_of(sets):
    return sorted({g for s in sets for g in G.read_list(os.path.join(LISTS, SETS[s]))})


def missing(video_root, games):
    return [(g, n) for g in games for n in NEEDED if not os.path.isfile(os.path.join(video_root, g, n))]


def from_zips(zip_dir, video_root, sets, verify):
    zips = sorted(glob.glob(os.path.join(zip_dir, "SoccerNet_labels.zip")))
    for s in sets:
        zips += sorted(glob.glob(os.path.join(zip_dir, f"SoccerNet_{s}_part*.zip")))
    if len(zips) <= 1:  # (v8.18) no split zips: the full-data zips (pack_drive_dataset.py --mode full), all of them
        zips += sorted(glob.glob(os.path.join(zip_dir, "SoccerNet_full_part*.zip")))
    dest = os.path.dirname(os.path.normpath(video_root))  # the zips hold SoccerNet/<league>/...
    if os.path.basename(os.path.normpath(video_root)) != "SoccerNet":
        raise SystemExit("with zips, --video_root must end with /SoccerNet (the folder name inside the zips)")
    marks = os.path.join(video_root, ".unzipped")
    os.makedirs(marks, exist_ok=True)
    for z in zips:
        mark = os.path.join(marks, os.path.basename(z))
        if os.path.exists(mark):
            continue
        if verify:
            print(f"checking {os.path.basename(z)} (CRC of every file) ...", flush=True)
            subprocess.run(["unzip", "-tq", z], check=True)
        print(f"unzipping {os.path.basename(z)} -> {dest}", flush=True)
        subprocess.run(["unzip", "-q", "-o", z, "-d", dest], check=True)
        open(mark, "w").close()
    return len(zips)


def from_hf(video_root, games):
    from huggingface_hub import hf_hub_download
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("no zip files and no HF_TOKEN: put the zips in --zip_dir, or export HF_TOKEN "
                         "(Hugging Face account approved by SoccerNet)")
    for i, g in enumerate(games, 1):
        for n in NEEDED[:2]:
            if not os.path.isfile(os.path.join(video_root, g, n)):
                hf_hub_download("SoccerNet/SoccerNet_raw_HQ", f"{g}/{n}", repo_type="dataset",
                                revision="videos-720p", local_dir=video_root, token=token)
        for n in ("Labels-v2.json", "Labels-caption.json"):
            if not os.path.isfile(os.path.join(video_root, g, n)):
                try:
                    hf_hub_download("SoccerNet/SN-Labels", f"{g}/{n}", repo_type="dataset", local_dir=video_root,
                                    token=token)
                except Exception as e:
                    print(f"  no {n} for {g}: {type(e).__name__}")
        print(f"[{i}/{len(games)}] {g}", flush=True)


def main(a):
    games = games_of(a.sets)
    todo = missing(a.video_root, games)
    print(f"sets {' '.join(a.sets)}: {len(games)} games; {len(todo)} files missing under {a.video_root}")
    if todo:
        n = from_zips(a.zip_dir, a.video_root, a.sets, a.verify) if a.zip_dir and os.path.isdir(a.zip_dir) else 0
        if n == 0:
            from_hf(a.video_root, games)
    todo = missing(a.video_root, games)
    if todo:
        for g, n in todo[:20]:
            print(f"  MISSING {n}: {g}")
        raise SystemExit(f"{len(todo)} files still missing")
    print(f"OK: {len(games)} games, {2 * len(games)} halves + labels under {a.video_root}")


if __name__ == "__main__":
    p = ArgumentParser(description="videos + labels for the server runs")
    p.add_argument("--sets", nargs="+", required=True, choices=list(SETS))
    p.add_argument("--video_root", required=True)
    p.add_argument("--zip_dir", default=None)
    p.add_argument("--verify", action="store_true", help="unzip -t every zip before unzipping (CRC check)")
    main(p.parse_args())
