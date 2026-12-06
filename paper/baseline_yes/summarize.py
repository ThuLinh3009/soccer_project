"""What SoccerNarrate said: simple statistics of a baseline run and excerpts around the goals (v8.8).

No judge model needed (the official SoccerNarrate-Eval needs a Qwen3-235B endpoint: run_eval.sh). Per half:
    covered_s       seconds written (should be the whole half)
    speaking_%      share of seconds with words (the rest is " ..." = silence)
    words_per_min   words per minute of video
    infer_p50/p95   time of one 1 s step (includes video decoding), RTF = mean step time
Excerpts: for the first goals of the run (Labels-v2 "Goal", else Labels-caption), what the model said from 10 s
before to 20 s after, to read the quality by eye.

usage:
    python paper/baseline_yes/summarize.py --split .../split --output_root .../SoccerNarrate-7B --labels_root /data/SoccerNet \
        --out .../summary
"""
import csv
import json
import os
import re
import statistics
import sys
from argparse import ArgumentParser

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # paper/ (v8.25)
from sn_common import games as G  # noqa: E402
from sn_common.vtt import read_vtt  # noqa: E402


def goal_times(labels_root, game):
    """[(half, second, source)] of the goals of a game."""
    p = os.path.join(labels_root, game, "Labels-v2.json")
    out = []
    if os.path.exists(p):
        for a in json.load(open(p, encoding="utf-8")).get("annotations", []):
            if a.get("label") == "Goal":
                out.append((int(a["gameTime"].split(" - ")[0]), int(a.get("position", 0)) / 1000.0, "Labels-v2"))
        return out
    p = os.path.join(labels_root, game, "Labels-caption.json")
    if os.path.exists(p):
        for a in json.load(open(p, encoding="utf-8")).get("annotations", []):
            m = re.match(r"(\d) - (\d+):(\d+)", a.get("gameTime", ""))
            if a.get("label") == "soccer-ball" and m:
                out.append((int(m.group(1)), int(m.group(2)) * 60 + int(m.group(3)), "Labels-caption (minute-level)"))
    return out


def main(a):
    rows, excerpts, all_infer = [], [], []
    for g in G.read_list(os.path.join(a.split, "games.txt")):
        goals = goal_times(a.labels_root, g) if a.labels_root else []
        for half in (1, 2):
            vtt = os.path.join(a.output_root, G.league_season_dir(g), f"{half}_720p.vtt")
            if not os.path.exists(vtt):
                continue
            cues = read_vtt(vtt)
            if not cues:
                continue
            spoken = [c for c in cues if c["text"]]
            words = sum(len(c["text"].split()) for c in spoken)
            infer = [c["infer"] for c in cues if c["infer"] is not None]
            all_infer += infer
            covered = cues[-1]["end"]
            rows.append({"game": g, "half": half, "covered_s": round(covered), "cues": len(cues),
                         "speaking_%": round(100 * len(spoken) / len(cues), 1),
                         "words_per_min": round(60 * words / max(covered, 1), 1),
                         "words_per_spoken_s": round(words / max(len(spoken), 1), 2),
                         "infer_p50": round(statistics.median(infer), 3) if infer else None,
                         "infer_p95": round(sorted(infer)[int(0.95 * (len(infer) - 1))], 3) if infer else None,
                         "rtf": round(statistics.mean(infer), 3) if infer else None})
            for h, t, src in goals:
                if h == half and len(excerpts) < a.max_excerpts:
                    said = [f"  {int(c['start']) // 60:02d}:{int(c['start']) % 60:02d}  {c['text']}" for c in cues
                            if t - 10 <= c["start"] <= t + 20 and c["text"]]
                    excerpts.append(f"### {g}, half {half}, goal at {int(t) // 60:02d}:{int(t) % 60:02d} ({src})\n"
                                    + ("\n".join(said) if said else "  (silent)"))
    if not rows:
        raise SystemExit("no .vtt found (check --split / --output_root)")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "per_half.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    hours = sum(r["covered_s"] for r in rows) / 3600
    total = {"halves": len(rows), "hours": round(hours, 2),
             "speaking_%": round(statistics.mean(r["speaking_%"] for r in rows), 1),
             "words_per_min": round(statistics.mean(r["words_per_min"] for r in rows), 1),
             "step_p50_s": round(statistics.median(all_infer), 3) if all_infer else None,
             "step_p95_s": round(sorted(all_infer)[int(0.95 * (len(all_infer) - 1))], 3) if all_infer else None,
             "rtf_per_process": round(statistics.mean(all_infer), 3) if all_infer else None}
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"total": total, "per_half": rows}, f, indent=1, ensure_ascii=False)
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("# SoccerNarrate-7B baseline run\n\n" + "\n".join(f"- {k}: {v}" for k, v in total.items()))
        f.write("\n\n## Around the goals\n\n" + "\n\n".join(excerpts) + "\n")
    print("\n".join(f"{k:>16}: {v}" for k, v in total.items()))
    print(f"\n{len(excerpts)} goal excerpts -> {os.path.join(a.out, 'summary.md')}")
    if excerpts:
        print("\n" + excerpts[0])


if __name__ == "__main__":
    p = ArgumentParser(description="Statistics and goal excerpts of a SoccerNarrate baseline run")
    p.add_argument("--split", required=True)
    p.add_argument("--output_root", required=True)
    p.add_argument("--labels_root", default=None)
    p.add_argument("--max_excerpts", type=int, default=30)
    p.add_argument("--out", required=True)
    main(p.parse_args())
