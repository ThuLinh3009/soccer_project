"""Train / val / test split for retraining SoccerNarrate (v8.17), and the matching training files.

The split (same games for everybody, written once into paper/sn_common/lists/ and committed):
    test   45 games  paper/sn_common/lists/snarr_eval_45.txt   SoccerNarrate's own test set, unchanged
    val    45 games  paper/sn_common/lists/split3_val45.txt     taken out of SoccerNarrate's training games
    train 347 games  paper/sn_common/lists/split3_train.txt     the other training games
The val games are drawn with a fixed seed, league by league in proportion to the number of training games of each
league (so val has the same mix of leagues as train).

SoccerNarrate's released training data (HF JiaZihan1/SoccerNarrate-Data) is then cut along these games:
    sft/soccernet_train_with_seeks.jsonl -> sft_train_with_seeks.jsonl (train games), sft_val_with_seeks.jsonl (val)
    dpo/dpo_cross_event_15s.jsonl        -> dpo_train.jsonl (pairs of train games only)
Their loader (streaming_vlm/data/lmm_dataset.py) reads the LAST line of an SFT file as the list of byte offsets of
the samples (the "seek index"): it is rebuilt here for the new files. The lines themselves are copied byte for byte.

usage:
    python paper/server/make_split.py lists                       # (done once, lists are in the repository)
    python paper/server/make_split.py data --hf_dir /data/hf_data/SoccerNarrate-Data --out /data/work/retrain/data
    (--limit 64: a few samples only, for the smoke test of the training code)
"""
import json
import os
import random
import sys
from argparse import ArgumentParser
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # paper/ (v8.25)
from sn_common import games as G  # noqa: E402

LISTS = os.path.join(os.path.dirname(os.path.abspath(G.__file__)), "lists")
VAL_FILE = os.path.join(LISTS, "split3_val45.txt")
TRAIN_FILE = os.path.join(LISTS, "split3_train.txt")


def game_of_video(path):
    """'SoccerNet/videos/<league>/<season>/<match>/1_720p.mkv' -> '<league>/<season>/<match>'."""
    p = path.replace("\\", "/")
    if "/videos/" in p:
        p = p.split("/videos/", 1)[1]
    return "/".join(p.split("/")[:3])


def pick_val(pool, n, seed):
    """n games of pool, per league in proportion to the league's share (largest remainder), fixed seed."""
    by_league = {}
    for g in sorted(pool):
        by_league.setdefault(g.split("/")[0], []).append(g)
    exact = {lg: n * len(gs) / len(pool) for lg, gs in by_league.items()}
    quota = {lg: int(x) for lg, x in exact.items()}
    for lg in sorted(exact, key=lambda k: (-(exact[k] - quota[k]), k))[: n - sum(quota.values())]:
        quota[lg] += 1
    rng = random.Random(seed)
    val = []
    for lg in sorted(by_league):
        val += rng.sample(by_league[lg], quota[lg])
    return sorted(val)


def write_list(path, games, header):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(header + "".join(g + "\n" for g in games))


def cmd_lists(a):
    test = set(G.read_list("eval"))
    pool = [g for g in G.read_list("train") if g not in test]
    val = pick_val(pool, a.n_val, a.seed)
    train = sorted(set(pool) - set(val))
    note = (f"# made by paper/server/make_split.py lists --n_val {a.n_val} --seed {a.seed} (v8.17)\n"
            f"# from yes_flow/lists/snarr_train.txt ({len(pool)} games) minus the 45 test games\n")
    write_list(VAL_FILE, val, note + f"# val: {len(val)} games\n")
    write_list(TRAIN_FILE, train, note + f"# train: {len(train)} games\n")
    print(f"test {len(test)} | val {len(val)} | train {len(train)} games")
    for name, gs in (("train", train), ("val", val), ("test", sorted(test))):
        print(f"  {name:5s}", dict(sorted(Counter(g.split('/')[0] for g in gs).items())))


def read_split():
    test, val, train = set(G.read_list("eval")), set(G.read_list(VAL_FILE)), set(G.read_list(TRAIN_FILE))
    assert not (test & val) and not (test & train) and not (val & train), "the three sets overlap"
    return train, val, test


def write_with_seeks(path, lines):
    """lines (bytes, each ending with \\n) + a last line with their byte offsets, as their loader expects."""
    seeks, pos = [], 0
    with open(path, "wb") as f:
        for line in lines:
            seeks.append(pos)
            f.write(line)
            pos += len(line)
        f.write(json.dumps(seeks).encode())
    return len(seeks)


def sft_lines(path):
    """Sample lines of an SFT file (the last line, the seek index, is left out) and the game of each."""
    with open(path, "rb") as f:
        lines = f.readlines()
    for line in lines[:-1]:
        if not line.strip():
            continue
        if not line.endswith(b"\n"):
            line += b"\n"
        conv = json.loads(line)
        yield line, game_of_video(conv[0]["content"][0]["video"])


def cmd_data(a):
    train, val, test = read_split()
    os.makedirs(a.out, exist_ok=True)
    out_tr, out_va, seen = [], [], Counter()
    for line, g in sft_lines(os.path.join(a.hf_dir, "sft", "soccernet_train_with_seeks.jsonl")):
        if g in test:
            raise SystemExit(f"test game in SoccerNarrate's training file: {g}")
        if g in train:
            out_tr.append(line)
        elif g in val:
            out_va.append(line)
        seen[g] += 1
    unknown = [g for g in seen if g not in train and g not in val]
    if a.limit:  # smoke test: a few samples spread over the games
        out_tr, out_va = out_tr[::max(1, len(out_tr) // a.limit)][:a.limit], out_va[::max(1, len(out_va) // 16)][:16]
    n_tr = write_with_seeks(os.path.join(a.out, "sft_train_with_seeks.jsonl"), out_tr)
    n_va = write_with_seeks(os.path.join(a.out, "sft_val_with_seeks.jsonl"), out_va)
    print(f"SFT: {n_tr} train samples ({len([g for g in seen if g in train])} games), "
          f"{n_va} val samples ({len([g for g in seen if g in val])} games)")
    if unknown:
        print(f"  WARNING {len(unknown)} games of their training file are in no set (left out): {unknown[:3]}")

    kept, dropped = [], Counter()
    with open(os.path.join(a.hf_dir, "dpo", "dpo_cross_event_15s.jsonl"), "rb") as f:
        for line in f:
            if not line.strip():
                continue
            if not line.endswith(b"\n"):
                line += b"\n"
            g = game_of_video(json.loads(line)["meta"]["video_path"])
            if g in test:
                raise SystemExit(f"test game in SoccerNarrate's preference pairs: {g}")
            if g in train:
                kept.append(line)
            else:
                dropped["val" if g in val else "no set"] += 1
    if a.limit:
        kept = kept[::max(1, len(kept) // (4 * a.limit))][:4 * a.limit]
    with open(os.path.join(a.out, "dpo_train.jsonl"), "wb") as f:
        f.writelines(kept)
    print(f"DPO: {len(kept)} pairs of train games kept, dropped {dict(dropped)}")

    if a.video_root:
        missing = [g for g in sorted(train | val) for h in (1, 2)
                   if not os.path.exists(os.path.join(a.video_root, g, f"{h}_720p.mkv"))]
        print(f"videos: {len(missing)} train/val halves missing under {a.video_root}" +
              (f", e.g. {missing[:3]}" if missing else ""))
    with open(os.path.join(a.out, "split.json"), "w", encoding="utf-8") as f:
        json.dump({"train": sorted(train), "val": sorted(val), "test": sorted(test),
                   "sft_train_samples": n_tr, "sft_val_samples": n_va, "dpo_train_pairs": len(kept)}, f, indent=1)


if __name__ == "__main__":
    p = ArgumentParser(description="train/val/test split for retraining SoccerNarrate")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("lists", help="write paper/sn_common/lists/split3_{val45,train}.txt")
    s.add_argument("--n_val", type=int, default=45)
    s.add_argument("--seed", type=int, default=2026)
    s = sub.add_parser("data", help="cut SoccerNarrate-Data into train / val files")
    s.add_argument("--hf_dir", required=True, help="folder with sft/ and dpo/ of JiaZihan1/SoccerNarrate-Data")
    s.add_argument("--out", required=True)
    s.add_argument("--video_root", default=None, help="<video_root>/<league>/<season>/<match>/{1,2}_720p.mkv")
    s.add_argument("--limit", type=int, default=0, help="smoke test: keep this many SFT train samples, 16 val "
                   "samples and 4x this many DPO pairs")
    a = p.parse_args()
    cmd_lists(a) if a.cmd == "lists" else cmd_data(a)
