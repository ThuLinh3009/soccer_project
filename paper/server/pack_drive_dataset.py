"""Pack the SoccerNet videos + labels on Google Drive into zip files for a rented server. Runs on Colab.
(v8.17 split zips in 40 GB parts; v8.18 --mode full; v8.20 resume check; v8.21 one zip per set, sent by the Drive API;
 v8.22 --mode full leaves out hidden folders such as .cache/huggingface; v8.23 cli() for notebooks)

Input (what notebooks/colab_download_720p wrote on Drive):
    <src>/<league>/<season>/<match>/{1_720p.mkv, 2_720p.mkv, Labels-v2.json, Labels-caption.json}

Default since v8.21 (--part_gb 0): ONE zip file per set, made on the fly and sent straight to Drive with the Drive API
(paper/server/drive_zip_upload.py: resumable upload, nothing stored on the Colab disk, so a zip can be any size):
  --mode split (437 SoccerNarrate games), in <out> (default soccer_project/dataset_split3):
    SoccerNet_test.zip    the 45 test games  (about 92 GB)
    SoccerNet_val.zip     the 45 val games   (about 90 GB)
    SoccerNet_train.zip   the 347 train games (about 690 GB)
    each game with 1_720p.mkv, 2_720p.mkv, Labels-v2.json, Labels-caption.json; each zip also has the 3 split lists
    (SoccerNet/splits/*.txt)
  --mode full (every game folder on Drive, every file in it, no split), in <out> (default soccer_project/dataset_full):
    SoccerNet_full.zip    (about 995 GB for the 500 games of SoccerNet with 720p videos)
Inside every zip the paths are SoccerNet/<league>/<season>/<match>/<file>.
A run cut off (Colab disconnect, Drive daily limit) continues the zip from the last byte Drive has when run again
(state in <out>_state/ on Drive). Drive creates a file only when it is complete: what is in <out> is always whole.
Drive accepts about 750 GB of uploads per account per day, but lets the first file that crosses the limit finish:
a run starts a zip only if it fits in --budget_gb (default 700), except the first zip of the run, which always starts.

--part_gb N > 0: the v8.17-v8.20 way, zips of at most N GB written on the Drive mount (SoccerNet_labels.zip,
SoccerNet_<set>_partNN.zip, SoccerNet_full_partNN.zip; default out soccer_project/zips or zips_full).

usage (Colab: drive.mount and google.colab.auth.authenticate_user() first, see notebooks/colab_pack_dataset_*.ipynb):
    import pack_drive_dataset as P          # with paper/server on sys.path; not %run (see cli())
    P.cli(["--mode", "split", "--sets", "test45", "val45", "train", "--dry_run"])
    P.cli(["--mode", "full"])
"""
import json
import os
import sys
import time
import zipfile
from argparse import ArgumentParser

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # paper/ (v8.25)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sn_common import games as G  # noqa: E402

LISTS = os.path.join(os.path.dirname(os.path.abspath(G.__file__)), "lists")
SETS = {"test45": os.path.join(LISTS, "snarr_eval_45.txt"),
        "val45": os.path.join(LISTS, "split3_val45.txt"),
        "train": os.path.join(LISTS, "split3_train.txt")}
ONE_ZIP = {"test45": "SoccerNet_test.zip", "val45": "SoccerNet_val.zip", "train": "SoccerNet_train.zip"}  # v8.21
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


def plan_one_zip(src):
    """(v8.21) one zip per set: videos + both label files of its games, and the 3 split lists."""
    lists = [(p, f"SoccerNet/splits/{os.path.basename(p)}", os.path.getsize(p)) for p in SETS.values()]
    parts, problems = {}, []
    for set_name, list_file in SETS.items():
        files = []
        for g in sorted(G.read_list(list_file)):
            fs = files_of(src, g, VIDEO_FILES + LABEL_FILES)
            have = {os.path.basename(p) for p, _, _ in fs}
            problems += [f"{set_name}: no {n}: {g}" for n in VIDEO_FILES + ("Labels-v2.json",) if n not in have]
            files += fs
        parts[ONE_ZIP[set_name]] = files + lists
    return parts, problems


def plan(src, part_gb):
    """{part name: [(source path, path in zip, bytes)]} and the problems found on Drive."""
    if part_gb <= 0:
        return plan_one_zip(src)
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
                             if os.path.isdir(os.path.join(src, a)) and not a.startswith(".")
                             for b in sorted(os.listdir(os.path.join(src, a))) if os.path.isdir(os.path.join(src, a, b))
                             and not b.startswith(".")
                             for c in sorted(os.listdir(os.path.join(src, a, b))) if not c.startswith("."))
                   if os.path.isdir(d))  # (v8.22) hidden folders left out: .cache/huggingface of the downloads
    parts, problems, cur, cur_bytes, k = {}, [], [], 0, 1
    for g in games:
        names = sorted(n for n in os.listdir(os.path.join(src, g))
                       if os.path.isfile(os.path.join(src, g, n)) and not n.endswith((".part", ".partial", ".tmp")))
        fs = files_of(src, g, names)
        if not any(n.endswith((".mkv", ".mp4")) for n in names):
            problems.append(f"no video: {g}")
        size = sum(s for _, _, s in fs)
        if cur and part_gb > 0 and cur_bytes + size > part_gb * GB:
            parts[f"SoccerNet_full_part{k:02d}.zip"] = cur
            cur, cur_bytes, k = [], 0, k + 1
        cur += fs
        cur_bytes += size
    if cur:
        parts["SoccerNet_full.zip" if part_gb <= 0 else f"SoccerNet_full_part{k:02d}.zip"] = cur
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


def games_in(files):
    return sorted({arc.split("/", 1)[1].rsplit("/", 1)[0] for _, arc, _ in files if arc.count("/") >= 4})


def print_problems(problems, full):
    if problems:
        print(f"MISSING on Drive ({len(problems)}): " + ("game folders without a video (their other files are "
              "still zipped)" if full else "these files will not be in the zips"))
        for x in problems[:40]:
            print("  ", x)


def main_one_zip(a, parts, problems, full):
    """(v8.21) one zip per set, streamed to Drive by the Drive API, resumable."""
    import drive_zip_upload as Z
    state_dir = os.path.normpath(a.out) + "_state"
    os.makedirs(state_dir, exist_ok=True)
    drive = Z.Drive()
    folder = drive.folder(a.out)
    on_drive = {}
    for f in drive.children(folder):
        on_drive.setdefault(f["name"], []).append(f)
    layouts = {n: Z.ZipLayout(fs) for n, fs in parts.items()}
    done = {n for n, L in layouts.items() if any(int(f.get("size", -1)) == L.total for f in on_drive.get(n, []))}
    todo = [n for n in parts if n not in done]
    print(f"{len(parts)} zip files, {sum(L.total for L in layouts.values()) / GB:.0f} GB in all, in {a.out}; "
          f"finished: {len(done)}, to do: {len(todo)} ({sum(layouts[n].total for n in todo) / GB:.0f} GB)")
    for n in parts:
        st = os.path.join(state_dir, n + ".json")
        sent = json.load(open(st, encoding="utf-8")).get("sent", 0) if n in todo and os.path.exists(st) else 0
        print(f"  {'done ' if n in done else 'to do'}  {n:22s} {layouts[n].total / GB:7.1f} GB  "
              f"{len(games_in(parts[n])):3d} games  {len(parts[n])} files"
              + (f"  (last run sent {sent / GB:.1f} GB: continues from there)" if sent else ""))
    print_problems(problems, full)
    other = sorted(n for n in on_drive if n not in parts or len(on_drive[n]) > 1 or n not in done)
    if other:
        print(f"ALSO in the folder (not a finished zip of this plan; this script never deletes): {other}")
    with open(os.path.join(state_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"parts": {n: {"bytes": layouts[n].total, "files": len(fs), "games": games_in(fs)}
                             for n, fs in parts.items()}}, f, indent=1)
    for n in sorted(done):  # (v8.26) a zip whose upload ended but whose check did not run (v8.25 stopped there)
        st = os.path.join(state_dir, n + ".json")
        if not os.path.exists(st):
            continue
        crcs = json.load(open(st, encoding="utf-8")).get("crcs", {})
        f = next(f for f in on_drive[n] if int(f.get("size", -1)) == layouts[n].total)
        bad = Z.check_uploaded(drive, f, layouts[n], crcs)
        if bad:
            raise SystemExit(f"{n} on Drive: {bad}. Delete it on Drive and run again.")
        os.remove(st)
        print(f"  checked {n} on Drive: size and the list of every file with its CRC "
              + ("(read back from Drive)" if all(e.arc in crcs for e in layouts[n].entries) else "(size only)"))
    if a.dry_run:
        return
    sent = 0.0
    for n in todo:
        L = layouts[n]
        if sent and sent + L.total > a.budget_gb * GB:
            print(f"stopping: {sent / GB:.0f} GB sent in this run; {n} ({L.total / GB:.0f} GB) would pass "
                  f"--budget_gb {a.budget_gb} (Drive: about 750 GB a day). Run the same cell again tomorrow.")
            break
        print(f"== {n} ({L.total / GB:.1f} GB, {len(L.entries)} files)", flush=True)
        t0, st = time.time(), os.path.join(state_dir, n + ".json")
        try:
            f, crcs = Z.upload(drive, folder, n, L, st)
        except Z.DriveError as e:
            hint = (" Drive daily upload limit (about 750 GB) or Drive full: run again tomorrow / free space;"
                    if e.code == 403 else "")
            raise SystemExit(f"stopped in {n}: {e}.{hint} Running the same cell again continues this zip.")
        bad = Z.check_uploaded(drive, f, L, crcs)
        if bad:
            raise SystemExit(f"{n} on Drive: {bad}. Delete it on Drive and run again.")
        os.remove(st)
        done.add(n)
        sent += L.total
        print(f"   done in {(time.time() - t0) / 3600:.1f} h, checked (size and the list of every file with its CRC)",
              flush=True)
    else:
        print("ALL ZIPS DONE")
        return
    print(f"{len([n for n in parts if n not in done])} zips not finished yet: run the same cell again")


def main(a):
    full = a.mode == "full"
    one = a.part_gb <= 0
    a.out = a.out or os.path.join(os.path.dirname(os.path.normpath(a.src)),
                                  ("dataset_full" if full else "dataset_split3") if one else
                                  ("zips_full" if full else "zips"))
    parts, problems = plan_full(a.src, a.part_gb) if full else plan(a.src, a.part_gb)
    if a.sets and not full:
        keep = {"labels": ("SoccerNet_labels.zip",)}
        parts = {n: f for n, f in parts.items()
                 if any(n.startswith(f"SoccerNet_{s}_") or n in keep.get(s, ()) or n == ONE_ZIP.get(s)
                        for s in a.sets)}
    if not parts:
        raise SystemExit(f"no zip file in the plan (--mode {a.mode} --sets {a.sets}): nothing done")
    if one:
        return main_one_zip(a, parts, problems, full)
    os.makedirs(a.out, exist_ok=True)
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


def cli(argv=None):
    """Command line; from a notebook: cli(["--mode", "split", ...]). (v8.23) The notebook imports this module and calls
    cli() instead of %run: %run copies the globals of the script (SETS, GB ...) into the notebook, which replaced the
    notebook's own SETS and gave an empty plan in the next cell."""
    p = ArgumentParser(description="Zip the SoccerNet data on Drive for a rented server")
    p.add_argument("--src", default="/content/drive/MyDrive/soccer_project/SoccerNet")
    p.add_argument("--out", default=None, help="default next to --src: dataset_split3/ or dataset_full/ "
                   "(--part_gb > 0: zips/ or zips_full/)")
    p.add_argument("--mode", choices=["split", "full"], default="split",
                   help="split: test45 / val45 / train zips (437 games); full: every game on Drive, no split")
    p.add_argument("--sets", nargs="*", default=None, choices=["labels", *SETS],
                   help="split mode: test45 val45 train (and labels with --part_gb > 0); default: all")
    p.add_argument("--part_gb", type=float, default=0,
                   help="0 (default, v8.21): one zip per set sent by the Drive API; N > 0: parts of at most N GB "
                        "written on the Drive mount (v8.17-v8.20)")
    p.add_argument("--budget_gb", type=float, default=700, help="stop after this many GB in one run (Drive limit)")
    p.add_argument("--dry_run", action="store_true", help="only print the plan and the missing files")
    main(p.parse_args(argv))


if __name__ == "__main__":
    cli()
