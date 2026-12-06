"""Put the videos + labels of a set of games under VIDEO_ROOT, and check them (v8.17; one zip per set v8.21).

Two sources, the first one found is used:
  1. zip files made by paper/server/pack_drive_dataset.py, in --zip_dir (copied from Google Drive to the server):
     the split zips if there is one for every set asked (SoccerNet_test.zip / SoccerNet_val.zip / SoccerNet_train.zip,
     or the v8.17-v8.20 parts SoccerNet_<set>_partNN.zip + SoccerNet_labels.zip), else the full-data zip
     (SoccerNet_full.zip, or the parts SoccerNet_full_partNN.zip). Only the files of the games asked are extracted;
     files already there with the same size are skipped; every extracted file has its CRC-32 checked;
  2. Hugging Face, with an HF_TOKEN of an account that SoccerNet approved (NDA):
     videos SoccerNet/SoccerNet_raw_HQ (branch videos-720p), labels SoccerNet/SN-Labels (same as the Modal run).
Files already on disk are kept. Ends with a check: every game of the sets has both 720p halves and Labels-v2.json.

usage:
    python paper/server/fetch_data.py --sets test45 --video_root /data/SoccerNet --zip_dir /data/zips
    python paper/server/fetch_data.py --sets test45 val45 train --video_root /data/SoccerNet
"""
import glob
import os
import sys
from argparse import ArgumentParser

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # paper/ (v8.25)
from sn_common import games as G  # noqa: E402

LISTS = os.path.join(os.path.dirname(os.path.abspath(G.__file__)), "lists")
SETS = {"test45": "snarr_eval_45.txt", "val45": "split3_val45.txt", "train": "split3_train.txt"}
ONE_ZIP = {"test45": "SoccerNet_test.zip", "val45": "SoccerNet_val.zip", "train": "SoccerNet_train.zip"}  # v8.21
NEEDED = ("1_720p.mkv", "2_720p.mkv", "Labels-v2.json")


def games_of(sets):
    return sorted({g for s in sets for g in G.read_list(os.path.join(LISTS, SETS[s]))})


def missing(video_root, games):
    return [(g, n) for g in games for n in NEEDED if not os.path.isfile(os.path.join(video_root, g, n))]


def extract(zips, dest, games):
    """Only the files of `games` (and nothing else) out of the zips, into dest/SoccerNet/<league>/<season>/<match>/.
    Python zipfile checks the CRC-32 of every file it extracts. Code 1 with the full-data zip: 45 of about 500 games,
    about 92 GB on disk, not 1 TB."""
    import zipfile
    want = set(games)
    for z in zips:
        n = skip = 0
        with zipfile.ZipFile(z) as zf:
            for m in zf.infolist():
                parts = m.filename.split("/")
                if m.is_dir() or len(parts) < 5 or "/".join(parts[1:4]) not in want:
                    continue
                target = os.path.join(dest, *parts)
                if os.path.isfile(target) and os.path.getsize(target) == m.file_size:
                    skip += 1
                    continue
                zf.extract(m, dest)
                n += 1
                if m.file_size > 100e6:
                    print(f"  {m.filename[10:]}", flush=True)
        print(f"{os.path.basename(z)}: {n} files extracted, {skip} already there", flush=True)
    return len(zips)


def zips_for(zip_dir, sets):
    """The split zips if there is one for every set asked, else the full-data zip(s), else []."""
    split = []
    for s in sets:
        one = os.path.join(zip_dir, ONE_ZIP[s])
        got = [one] if os.path.isfile(one) else sorted(glob.glob(os.path.join(zip_dir, f"SoccerNet_{s}_part*.zip")))
        if not got:
            split = None
            break
        split += got
    if split:
        return split
    one = os.path.join(zip_dir, "SoccerNet_full.zip")
    return [one] if os.path.isfile(one) else sorted(glob.glob(os.path.join(zip_dir, "SoccerNet_full_part*.zip")))


def from_zips(zip_dir, video_root, sets, games):
    if os.path.basename(os.path.normpath(video_root)) != "SoccerNet":
        raise SystemExit("with zips, --video_root must end with /SoccerNet (the folder name inside the zips)")
    zips = zips_for(zip_dir, sets)
    labels = os.path.join(zip_dir, "SoccerNet_labels.zip")       # labels of the v8.17-v8.20 split parts
    first = os.path.basename(zips[0]) if zips else ""
    if "_part" in first and not first.startswith("SoccerNet_full") and os.path.isfile(labels):
        zips = [labels] + zips
    print("zips used: " + (" ".join(os.path.basename(z) for z in zips) or "none"), flush=True)
    return extract(zips, os.path.dirname(os.path.normpath(video_root)), games) if zips else 0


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
        n = from_zips(a.zip_dir, a.video_root, a.sets, games) if a.zip_dir and os.path.isdir(a.zip_dir) else 0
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
    main(p.parse_args())
