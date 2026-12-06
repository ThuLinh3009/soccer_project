"""SoccerNarrate-Eval results in the form of Table 2 of their paper (v8.17).

Their judge script (eval/llm_as_a_judge/soccernet_vtt_event_mentions.py) writes
<out>/<model>/sliding_window_event_mentions_summary.json. Table 2 of the paper reports, for 14 event classes:
    Recall    = event_recall@delta     Precision = temporal_precision     F1 = temporal_f1
    "Class"   = macro_avg (mean over the 14 classes)      "Overall" = overall (all events together)
Check of this reading on their own numbers: overall R 61.3, P 48.8 give F1 2RP/(R+P) = 54.3 (paper 54.4); the class
F1 (46.9) is the mean of the per-class F1, not 2RP/(R+P) of the class means (50.1), as macro_avg computes it.

usage:
    python paper/server/paper_table.py --summary <out>/SoccerNarrate-7B/sliding_window_event_mentions_summary.json \
        [--summary <other run> ...] --out <folder for metrics.md / metrics.json>
"""
import json
import os
from argparse import ArgumentParser

PAPER = {"model": "SoccerNarrate-7B (paper, Table 2)", "R_class": 71.8, "R_all": 61.3, "P_class": 38.5,
         "P_all": 48.8, "F1_class": 46.9, "F1_all": 54.4}


def row(path, name=None):
    d = json.load(open(path, encoding="utf-8"))
    m, o = d["macro_avg"], d["overall"]
    pct = lambda x: round(100 * x, 1)  # noqa: E731
    return {"model": name or os.path.basename(os.path.dirname(path)),
            "R_class": pct(m["event_recall@delta"]), "R_all": pct(o["event_recall@delta"]),
            "P_class": pct(m["temporal_precision"]), "P_all": pct(o["temporal_precision"]),
            "F1_class": pct(m["temporal_f1"]), "F1_all": pct(o["temporal_f1"]),
            "events": o["total_events"], "judged_windows": d["config"].get("done_samples"),
            "total_windows": d["config"].get("total_samples"),
            "judge_errors": d["config"].get("error_samples"), "judge_model": d["config"].get("judge_model"),
            "faithfulness_precision_all": pct(o["faithfulness_precision"]),
            "false_positive_rate_all": pct(o["false_positive_rate"])}


def table(rows):
    head = "| Model | Recall (Class / Overall) | Precision (Class / Overall) | F1 (Class / Overall) |\n|---|---|---|---|\n"
    return head + "".join(f"| {r['model']} | {r['R_class']} / {r['R_all']} | {r['P_class']} / {r['P_all']} | "
                          f"{r['F1_class']} / {r['F1_all']} |\n" for r in rows)


def main(a):
    rows = [row(p, n) for p, n in zip(a.summary, (a.name or []) + [None] * len(a.summary))]
    text = table([PAPER] + rows)
    extra = "".join(f"\n{r['model']}: {r['events']} events, {r['judged_windows']} of {r['total_windows']} windows "
                    f"judged by {r['judge_model']}"
                    + ("" if r["judged_windows"] == r["total_windows"] and not r["judge_errors"] else
                       f"  WARNING: NOT ALL WINDOWS JUDGED ({r['judge_errors']} API errors in the last run): the "
                       "numbers are on a part of the test set; run the same command again")
                    for r in rows)
    print(text + extra)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        open(os.path.join(a.out, "metrics.md"), "w", encoding="utf-8").write(text + extra + "\n")
        json.dump({"paper": PAPER, "runs": rows}, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
        print(f"\nwritten: {a.out}/metrics.md, metrics.json")


if __name__ == "__main__":
    p = ArgumentParser(description="Table 2 of the SoccerNarrate paper from judge summaries")
    p.add_argument("--summary", action="append", required=True)
    p.add_argument("--name", action="append", help="row name for each --summary (default: model folder)")
    p.add_argument("--out", default=None)
    main(p.parse_args())
