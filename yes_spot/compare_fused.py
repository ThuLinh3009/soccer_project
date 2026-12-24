"""(v8.62) Side by side: the runs of the YES fusion (SoccerNarrate only / + E2E-Spot live with each delay / offline /
E2E-Spot only), each scored by no_flow_local/eval_half.py (evaluation/eval_sn_match.py). Here the labels are read
(scoring only): per event group, what the viewer HEARD (the clips at the time they are played), on the same truth
as the scorer of the pipeline (pipeline/check_yes.py read_soccernet + merge_truth: 264 events in Newcastle-Chelsea:
a shot within 5 s of its goal is the goal).

    python -m yes_spot.compare_fused --labels_dir <game> --run A_sn="<out A>" --run B_L8="<out B>" ... \
        --eval_tag eval_h12 --out <md>
"""
import json
import os
from argparse import ArgumentParser
from collections import defaultdict

from evaluation.compare_versions import CALL_TYPES, pct, q
from pipeline import check_yes as CY
from yes_flow.yes_events import PRIORITY

ROWS = ["YES recall %", "YES recall@5s %", "YES recall@10s %", "YES latency p50 s", "YES latency p90 s",
        "YES precision %", "YES event lines (OK/wrong/check)", "goal lines real/total", "short calls heard real/total",
        "BG kept heard", "NO lines heard", "NO repeats heard", "NO distinct facts heard", "time share YES events %",
        "time share NO %", "speech share %", "longest silence s", "lines > 5 s late"]


def heard_lines(run, h):
    """the event lines heard in half h: [{s, types, new_types, call}] (as evaluation/compare_versions.version_row)"""
    ev = json.load(open(os.path.join(run, "yes", f"{h}_events.json"), encoding="utf-8"))["lines"]
    by_text = {}
    for ln in ev:
        by_text.setdefault(ln["text"], ln)
    audio = json.load(open(os.path.join(run, "video", "audio_timeline.json"), encoding="utf-8"))
    out = []
    for c in sorted((c for c in audio["clips"] if c["half"] == h), key=lambda c: c["start"]):
        if c["flow"] == "no" or c.get("code") == "BG":
            continue
        call = CALL_TYPES.get(c["text"].strip().lower())
        ln = by_text.get(c["text"])
        if call:
            out.append({"s": c["start"], "types": call, "new_types": call, "call": True})
        elif ln:
            out.append({"s": c["start"], "types": ln["types"], "new_types": ln["new_types"],
                        "source": ln.get("source", "sn")})
    return out


def per_group(run, truth, halves, before=10.0, after=20.0, duration=0.0):
    """-> {group: {n, caught, lat[], said, ok}} (duration: only the first N s of each half)"""
    res = defaultdict(lambda: {"n": 0, "caught": 0, "lat": [], "said": 0, "ok": 0})
    for h in halves:
        lines = [x for x in heard_lines(run, h) if not duration or x["s"] < duration]
        tr = [e for e in truth if e["half"] == h and (not duration or e["t"] < duration)]
        for e in tr:
            for g in e["types"]:
                acc = {g} | ({"goal"} if g == "shot" else set())
                hit = next((x for x in lines if e["t"] - before <= x["s"] <= e["t"] + after and acc & set(x["types"])),
                           None)
                r = res[g]
                r["n"] += 1
                if hit:
                    r["caught"] += 1
                    r["lat"].append(hit["s"] - e["t"])
        for x in lines:
            if x.get("call"):
                continue
            for g in x["new_types"]:
                acc = {"shot", "goal", "penalty"} if g == "shot" else {g}
                res[g]["said"] += 1
                res[g]["ok"] += any(acc & set(e["types"]) and x["s"] - after <= e["t"] <= x["s"] + before for e in tr)
    return res


def main(argv=None):
    p = ArgumentParser()
    p.add_argument("--labels_dir", required=True)
    p.add_argument("--run", action="append", required=True, help="NAME=output folder of a run")
    p.add_argument("--eval_tag", default="eval_h12", help="folder of no_flow_local.eval_half inside each run")
    p.add_argument("--halves", type=int, nargs="+", default=[1, 2])
    p.add_argument("--duration", type=float, default=0, help="only the first N s of each half (as eval_half)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    runs = [r.split("=", 1) for r in a.run]
    evs, _, _ = CY.read_soccernet(a.labels_dir)
    truth = [e for e in CY.merge_truth(evs) if e["half"] in a.halves and (not a.duration or e["t"] < a.duration)]
    cols, groups, fuse = {}, {}, {}
    model_row = None
    for name, d in runs:
        vm = os.path.join(d, a.eval_tag, "version_metrics", "version_metrics.json")
        if not os.path.exists(vm):
            raise SystemExit(f"no {vm}: run no_flow_local.eval_half on {d} first")
        rows = json.load(open(vm, encoding="utf-8"))["rows"]
        model_row = model_row or rows[0]
        cols[name] = rows[-1]
        groups[name] = per_group(d, truth, a.halves, duration=a.duration)
        fr = os.path.join(d, "fuse_report.json")
        fuse[name] = json.load(open(fr, encoding="utf-8"))["total"] if os.path.exists(fr) else {}
    names = [n for n, _ in runs]
    L = ["# So sánh các cách ghép SoccerNarrate + E2E-Spot cho luồng YES (Newcastle Utd 2-2 Chelsea)", "",
         "- Đáp án: Labels-v2 của trận, gộp như bộ chấm YES (một cú sút ngay trước bàn thắng là bàn thắng): "
         f"{len(truth)} sự kiện" + (f" ({a.duration:.0f} s đầu mỗi hiệp)" if a.duration else "") + ". Nhãn chỉ được đọc ở bước chấm này.",
         "- Mọi cột dùng cùng kho câu NO, cùng bộ xếp lịch, cùng cách đọc; chỉ câu sự kiện YES khác nhau.",
         "- Chấm theo **lúc câu được nghe**: bắt được nếu câu cùng nhóm được nghe trong [v − 10 s, v + 20 s].", "",
         "## 1. Tổng", "", "| Chỉ số | SoccerNarrate (.vtt, chưa lọc) | " + " | ".join(names) + " |",
         "|---" * (len(names) + 2) + "|"]
    for r in ROWS:
        L.append(f"| {r} | {model_row.get(r, '') if model_row else ''} | " +
                 " | ".join(str(cols[n].get(r, "")) for n in names) + " |")
    L += ["", "## 2. Theo nhóm sự kiện: recall khi nghe (bắt được / số sự kiện) và precision (câu đúng / câu nói)", "",
          "| Nhóm | Số sự kiện | " + " | ".join(names) + " |", "|---" * (len(names) + 2) + "|"]
    allg = sorted({g for n in names for g in groups[n]}, key=lambda g: (PRIORITY.get(g, 9), g))
    for g in allg:
        n_ev = max(groups[n][g]["n"] for n in names)
        cells = []
        for n in names:
            r = groups[n][g]
            cells.append(f"{r['caught']}/{r['n']} ({pct(r['caught'], r['n']) or 0}%) · P {r['ok']}/{r['said']}")
        L.append(f"| {g} (P{PRIORITY.get(g, '?')}) | {n_ev} | " + " | ".join(cells) + " |")
    L += ["", "## 3. Độ trễ khi nghe theo nhóm (p50, giây)", "", "| Nhóm | " + " | ".join(names) + " |",
          "|---" * (len(names) + 1) + "|"]
    for g in allg:
        L.append(f"| {g} | " + " | ".join(str(q(groups[n][g]["lat"], 0.5) if groups[n][g]["lat"] else "-")
                                         for n in names) + " |")
    L += ["", "## 4. Bộ ghép đã làm gì", "", "| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for k, lab in [("spot_events", "sự kiện E2E-Spot"), ("matched_sn", "dùng câu SoccerNarrate"),
                   ("template", "câu mẫu"), ("spot_p4_not_said", "P4 không đọc"), ("sn_lines_in", "câu SN vào"),
                   ("sn_dropped", "câu SN bỏ"), ("sn_waited_for_spot", "câu SN chờ xác nhận"),
                   ("lines_out", "câu sự kiện ra")]:
        L.append(f"| {lab} | " + " | ".join(str(fuse[n].get(k, "-")) for n in names) + " |")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("->", a.out)


if __name__ == "__main__":
    main()
