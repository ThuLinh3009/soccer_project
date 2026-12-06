"""Pack the SoccerNet videos + labels on Google Drive into zip files for a rented server (v8.17; --mode full v8.18; resume check v8.20).
Runs on Colab.

Input (what notebooks/colab_download_720p wrote on Drive):
    <src>/<league>/<season>/<match>/{1_720p.mkv, 2_720p.mkv, Labels-v2.json, Labels-caption.json}
Output, in <out> on Drive:
    SoccerNet_labels.zip            Labels-v2.json + Labels-caption.json of the 437 games and the split lists (small)
    SoccerNet_test45_partNN.zip     the 45 test games      (about 92 GB in all)
    SoccerNet_val45_partNN.zip      the 45 val games       (about 90 GB)
    SoccerNet_train_partNN.zip      the 347 train games    (about 690 GB)
    manifest.json                   which games are in which part, sizes, parts finished
--mode full (v8.18): EVERY game folder found under <src> (all leagues, all splits, every file in it: all videos,
Labels-v2, Labels-caption, ...), not grouped by split, in name order; default --out .../zips_full:
    SoccerNet_full_partNN.zip       (about 995 GB for the 500 games of SoccerNet with 720p videos)
    manifest_full.json
Inside every zip the paths are SoccerNet/<league>/<season>/<match>/<file>: on the server
    unzip -q '<zip>' -d /data      ->  /data/SoccerNet/<league>/<season>/<match>/...
Videos are stored, not compressed (.mkv is already compressed: compressing would only cost time).

Each part is at most --part_gb and holds whole games. A part is written to <out>/<name>.partial and renamed when it
is complete and checked, so a run cut off (Colab disconnect, Drive limit) leaves no broken zip: run the same command
again and it continues with the parts not finished. Drive accepts about 750 GB of uploads per account per day: the
run stops by itself after --budget_gb (default 700) and continues the next day.

usage (Colab, Drive mounted):
    python paper/server/pack_drive_dataset.py --src /content/drive/MyDrive/soccer_project/SoccerNet \
        --out /content/drive/MyDrive/soccer_project/zips [--sets labels test45 val45 train] [--dry_run]
    python paper/server/pack_drive_dataset.py --mode full --src ... --out /content/drive/MyDrive/soccer_project/zips_full
"""
import json
import os
import sys
import time
import zipfile
from argparse import ArgumentParser

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from yes_flow import games as G  # noqa: E402

LISTS = os.path.join(os.path.dirname(os.path.abspath(G.__file__)), "lists")
SETS = {"test45": os.path.join(LISTS, "snarr_eval_45.txt"),
        "val45": os.path.join(LISTS, "split3_val45.txt"),
        "train": os.path.join(LISTS, "split3_train.txt")}
VIDEO_FILES = ("1_720p.mkv", "2_720p.mkv")
LABEL_FILES = ("Labels-v2.json", "Labels-caption.json")
GB = 1e9


def files_of(src, game, names):
    out = []
    for n in names:
        p = os.path.join(src, game, n)
        if os.path.isfile(p):
            out.append((p, f"SoccerNet/{game}/{n}", os.path.getsize(p)))
    return out


def plan(src, part_gb):
    """{part name: [(source path, path in zip, bytes)]} and the problems found on Drive."""
    parts, problems, all_games = {}, [], []
    for set_name, list_file in SETS.items():
        games = sorted(G.read_list(list_file))
        all_games += games
        cur, cur_bytes, k = [], 0, 1
        for g in games:
            fs = files_of(src, g, VIDEO_FILES + ("Labels-v2.json",))
            have = {os.path.basename(p) for p, _, _ in fs}
            for need in VIDEO_FILES + ("Labels-v2.json",):
                if need not in have:
                    problems.append(f"{set_name}: no {need}: {g}")
            size = sum(s for _, _, s in fs)
            if cur and cur_bytes + size > part_gb * GB:
                parts[f"SoccerNet_{set_name}_part{k:02d}.zip"] = cur
                cur, cur_bytes, k = [], 0, k + 1
            cur += fs
            cur_bytes += size
        if cur:
            parts[f"SoccerNet_{set_name}_part{k:02d}.zip"] = cur
    labels = [f for g in sorted(set(all_games)) for f in files_of(src, g, LABEL_FILES)]
    labels += [(os.path.join(LISTS, os.path.basename(p)), f"SoccerNet/splits/{os.path.basename(p)}",
                os.path.getsize(p)) for p in SETS.values()]
    parts = {"SoccerNet_labels.zip": labels, **parts}
    return parts, problems


def plan_full(src, part_gb):
    """--mode full: every <league>/<season>/<match> folder under src with all its files (unfinished downloads,
    *.part, left out), whole games per part, in name order."""
    games = sorted(os.path.relpath(d, src).replace(os.sep, "/")
                   for d in (os.path.join(src, a, b, c) for a in sorted(os.listdir(src))
                             if os.path.isdir(os.path.join(src, a))
                             for b in sorted(os.listdir(os.path.join(src, a))) if os.path.isdir(os.path.join(src, a, b))
                             for c in sorted(os.listdir(os.path.join(src, a, b))))
                   if os.path.isdir(d))
    parts, problems, cur, cur_bytes, k = {}, [], [], 0, 1
    for g in games:
        names = sorted(n for n in os.listdir(os.path.join(src, g))
                       if os.path.isfile(os.path.join(src, g, n)) and not n.endswith((".part", ".partial", ".tmp")))
        fs = files_of(src, g, names)
        if not any(n.endswith((".mkv", ".mp4")) for n in names):
            problems.append(f"no video: {g}")
        size = sum(s for _, _, s in fs)
        if cur and cur_bytes + size > part_gb * GB:
            parts[f"SoccerNet_full_part{k:02d}.zip"] = cur
            cur, cur_bytes, k = [], 0, k + 1
        cur += fs
        cur_bytes += size
    if cur:
        parts[f"SoccerNet_full_part{k:02d}.zip"] = cur
    print(f"--mode full: {len(games)} game folders under {src}")
    return parts, problems


def write_zip(path, files):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for i, (src, arc, size) in enumerate(files, 1):
            t = time.time()
            z.write(src, arc)
            if size > 100e6:
                print(f"    [{i}/{len(files)}] {arc[10:]}  {size / GB:.2f} GB  "
                      f"{size / 1e6 / max(time.time() - t, 1e-3):.0f} MB/s", flush=True)


def check_zip(path, files):
    """Same file names and sizes as the sources (contents are checked on the server with unzip -t: CRC)."""
    with zipfile.ZipFile(path) as z:
        got = {i.filename: i.file_size for i in z.infolist()}
    want = {arc: size for _, arc, size in files}
    return got == want


def main(a):
    full = a.mode == "full"
    a.out = a.out or os.path.join(os.path.dirname(os.path.normpath(a.src)), "zips_full" if full else "zips")
    os.makedirs(a.out, exist_ok=True)
    parts, problems = plan_full(a.src, a.part_gb) if full else plan(a.src, a.part_gb)
    if a.sets and not full:
        keep = {"labels": ("SoccerNet_labels.zip",)}
        parts = {n: f for n, f in parts.items()
                 if any(n.startswith(f"SoccerNet_{s}_") or n in keep.get(s, ()) for s in a.sets)}
    man_path = os.path.join(a.out, "manifest_full.json" if full else "manifest.json")
    manifest = json.load(open(man_path, encoding="utf-8")) if os.path.exists(man_path) else {"done": {}}
    old_parts = manifest.get("parts", {})
    manifest["parts"] = {n: {"bytes": sum(s for _, _, s in fs), "files": len(fs),
                             "games": sorted({arc.split("/", 1)[1].rsplit("/", 1)[0] for _, arc, _ in fs})}
                         for n, fs in parts.items()}
    total = sum(p["bytes"] for p in manifest["parts"].values())
    def is_done(n):
        """(v8.20) finished = on Drive with the recorded size AND the same games as in the plan of this run (a part
        name can hold other games when --part_gb or the files on Drive changed: then it is made again)."""
        d = manifest["done"].get(n)
        z = os.path.join(a.out, n)
        if not d or not os.path.exists(z) or os.path.getsize(z) != d["zip_bytes"]:
            return False
        games = d.get("games") or old_parts.get(n, {}).get("games")  # entries written before v8.20: plan of then
        return games == manifest["parts"][n]["games"]

    todo = [n for n in parts if not is_done(n)]
    for n in todo:
        manifest["done"].pop(n, None)
    print(f"{len(parts)} zip files, {total / GB:.0f} GB in all; finished: {len(parts) - len(todo)}, "
          f"to do: {len(todo)} ({sum(manifest['parts'][n]['bytes'] for n in todo) / GB:.0f} GB)")
    for n in parts:
        p = manifest["parts"][n]
        print(f"  {'done ' if n not in todo else 'to do'}  {n:34s} {p['bytes'] / GB:6.1f} GB  "
              f"{len(p['games']):3d} games  {p['files']} files")
    if problems:
        print(f"MISSING on Drive ({len(problems)}): " + ("game folders without a video (their other files are "
              "still zipped)" if full else "these files will not be in the zips"))
        for x in problems[:40]:
            print("  ", x)
    prefix = "SoccerNet_full_" if full else "SoccerNet_"
    stale = sorted(f for f in os.listdir(a.out) if f.startswith(prefix) and f.endswith(".zip") and f not in parts
                   and (full or not f.startswith("SoccerNet_full_")) and (a.sets is None or full))
    if stale:  # (v8.20) zips of an earlier plan (other --part_gb): not used any more, never deleted by this script
        print(f"NOT IN THIS PLAN ({len(stale)}), left from an earlier --part_gb; delete them on Drive: {stale}")
    if a.dry_run:
        return
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)

    sent = 0.0
    for n in todo:
        size = manifest["parts"][n]["bytes"]
        if sent + size > a.budget_gb * GB:
            print(f"stopping: {sent / GB:.0f} GB written today, the next part would pass --budget_gb {a.budget_gb} "
                  "(Drive upload limit about 750 GB/day). Run the same command again tomorrow.")
            break
        tmp = os.path.join(a.out, n + ".partial")
        print(f"== {n} ({size / GB:.1f} GB)", flush=True)
        t0 = time.time()
        write_zip(tmp, parts[n])
        if not check_zip(tmp, parts[n]):
            raise SystemExit(f"{tmp}: file list or sizes differ from the sources, not renamed; run again")
        os.replace(tmp, os.path.join(a.out, n))
        manifest["done"][n] = {"zip_bytes": os.path.getsize(os.path.join(a.out, n)),
                               "games": manifest["parts"][n]["games"],
                               "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(man_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=1)
        sent += size
        print(f"   done in {(time.time() - t0) / 60:.1f} min; {sent / GB:.0f} GB written in this run", flush=True)
    left = [n for n in parts if n not in manifest["done"]]
    print("ALL PARTS DONE" if not left else f"{len(left)} parts left: run the same command again")


if __name__ == "__main__":
    p = ArgumentParser(description="Zip the SoccerNet data on Drive for a rented server")
    p.add_argument("--src", default="/content/drive/MyDrive/soccer_project/SoccerNet")
    p.add_argument("--out", default=None, help="default: zips/ (split) or zips_full/ (full) next to --src")
    p.add_argument("--mode", choices=["split", "full"], default="split",
                   help="split: test45 / val45 / train zips (437 games); full: every game on Drive, no split")
    p.add_argument("--sets", nargs="*", default=None, help="split mode: labels test45 val45 train (default: all)")
    p.add_argument("--part_gb", type=float, default=40, help="largest zip size (whole games per zip)")
    p.add_argument("--budget_gb", type=float, default=700, help="stop after this many GB in one run (Drive limit)")
    p.add_argument("--dry_run", action="store_true", help="only print the plan and the missing files")
    main(p.parse_args())
