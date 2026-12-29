"""FP8 vs bf16 SoccerNarrate on one half (v8.65): what the model SAID (.vtt) against the labels, plus speed and memory.

Each run is a folder with <half>_720p.vtt (and, if it has them, timing.json, profile.json, quant.json from
quantization/run_sn_fp8.py or pipeline/yes_run.py). Every run is scored by pipeline/check_yes.py (the .vtt check of
week 6-8: Labels-v2, an event is caught if its type is named in [t - 10 s, t + 20 s]) on the SAME stretch of video:
the first --duration s, default the part every run covers. The labels are read here only.

The model samples (temperature 0.9): two bf16 runs of the same half already differ. A difference of a few points
between runs is noise; look for big changes (recall, invented goals, repeated sentences, wrong names).

usage:
    python -m quantization.compare --labels_dir "<SoccerNet game folder>" --metadata "<video_test/metadata/<game>>" \
        --run "bf16 L40S (v8.47)=<dir>" --run "fp8 L4=<dir>" --half 1 --out "<out>/SO_SANH_FP8_h1.md"
"""
import contextlib
import csv
import io
import json
import os
import re
from argparse import ArgumentParser
from collections import Counter, defaultdict

from pipeline import check_yes as CY
from pipeline import yes_run as YR
from yes_flow.vtt import coverage, read_vtt

GROUPS = ["goal", "penalty", "shot", "red", "yellow", "card", "corner", "foul", "freekick", "offside", "sub",
          "kickoff", "throwin", "out", "clearance"]


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


def q(vals, p):
    if not vals:
        return None
    vals = sorted(vals)
    k = (len(vals) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def fmt_s(x):
    return "-" if x is None else f"{x:.1f} s"


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def score(run_dir, half, duration, labels_dir, metadata, out):
    """check_yes on one half, first `duration` s -> its csv rows (stdout of check_yes kept in check_yes.log)."""
    args = CY.parser().parse_args(["--vtt_dir", run_dir, "--labels_dir", labels_dir, "--out", out,
                                   "--halves", str(half), "--duration", str(duration)] +
                                  (["--metadata", metadata] if metadata else []))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        CY.main(args)
    with open(os.path.join(out, "check_yes.log"), "w", encoding="utf-8") as f:
        f.write(buf.getvalue())
    return (read_csv(os.path.join(out, "events_truth.csv")), read_csv(os.path.join(out, "events_yes.csv")),
            read_csv(os.path.join(out, "background.csv")))


def text_stats(cues):
    sents = [s for _, s in YR.sentences(cues)]
    norm = [re.sub(r"[^a-z ]", "", s.lower()).strip() for s in sents]
    seen, rep = set(), 0
    for s in norm:
        if s and s in seen:
            rep += 1
        seen.add(s)
    words = sum(len(s.split()) for s in sents)
    return {"seconds_with_words": sum(1 for c in cues if c["text"]), "sentences": len(sents), "words": words,
            "repeated_sentences": rep}


def speed(run_dir, half, cues, duration):
    """compute per video second: from the .vtt (Infer Time of each cue, same window for every run) and timing.json."""
    inf = [c["infer"] for c in cues if c["infer"] is not None and c["start"] < duration]
    out = {"vtt_s_per_video_s": round(sum(inf) / len(inf), 3) if inf else None,
           "vtt_p90_s_per_chunk": round(q(inf, 0.9), 3) if inf else None}
    tp = os.path.join(run_dir, "timing.json")
    if os.path.exists(tp):
        h = json.load(open(tp)).get(str(half), {})
        out["timing_s_per_video_s"], out["gpu"] = h.get("s_per_video_s"), h.get("gpu")
    pp = os.path.join(run_dir, "profile.json")
    if os.path.exists(pp):
        segs = json.load(open(pp)).get(str(half), [])
        if segs:
            out["profile"] = segs[-1] if len(segs) == 1 else max(segs, key=lambda s: s.get("video_s", 0))
    qp = os.path.join(run_dir, "quant.json")
    if os.path.exists(qp):
        out["quant"] = json.load(open(qp))
    return out


def metrics(truth, yes, bg):
    scored = [r for r in truth if r["caught"] in ("yes", "NO")]
    caught = [r for r in scored if r["caught"] == "yes"]
    lags = [float(r["lag_s"]) for r in caught if r["lag_s"] not in ("", None)]
    st = Counter(r["status"] for r in yes)
    goal_ok = goal_bad = 0
    for r in yes:
        for part in r["per_type"].split("; "):
            if part.startswith("goal:"):
                if part.endswith(":OK"):
                    goal_ok += 1
                elif part.endswith(":NOT_REAL"):
                    goal_bad += 1
    per_type = defaultdict(lambda: [0, 0])
    for r in scored:
        for ty in r["type"].split(","):
            per_type[ty][1] += 1
            per_type[ty][0] += r["caught"] == "yes"
    bgc = Counter(r["verdict"] for r in bg)
    return {"events": len(scored), "caught": len(caught),
            "caught_5s": sum(1 for x in lags if x <= 5), "caught_10s": sum(1 for x in lags if x <= 10),
            "lag_p50": q(lags, 0.5), "lag_p90": q(lags, 0.9),
            "lines": len(yes), "ok": st["OK"], "not_real": st["NOT_REAL"], "check": st["CHECK"],
            "goal_ok": goal_ok, "goal_bad": goal_bad, "per_type": dict(per_type),
            "bg": dict(bgc), "bg_n": len(bg)}


def cell(v):
    return "-" if v is None or v == "" else str(v).replace("|", "/")


def report(runs, half, duration, res):
    names = [n for n, _ in runs]
    L = [f"# SoccerNarrate FP8 so với bf16, hiệp {half}, {duration / 60:.1f} phút đầu (v8.65)", "",
         "Chấm bằng `pipeline/check_yes.py` (như tuần 6-8): sự kiện thật được tính là bắt được nếu chữ của model nói "
         "đúng loại trong [t − 10 s, t + 20 s]. Mọi bản chấm trên **cùng một đoạn video**. Model lấy mẫu "
         "(temperature 0,9): hai lần chạy bf16 đã khác nhau vài điểm, chỉ chênh lệch lớn mới có ý nghĩa.", ""]
    head = "| | " + " | ".join(names) + " |"
    sep = "|---|" + "---|" * len(names)

    def row(label, fn):
        return f"| {label} | " + " | ".join(cell(fn(res[n])) for n in names) + " |"
    L += ["## Tốc độ và bộ nhớ", "", head, sep,
          row("GPU / chế độ", lambda r: (r["speed"].get("gpu") or r["speed"].get("quant", {}).get("gpu") or "-")),
          row("**s tính / s video** (Infer Time trong .vtt, cùng đoạn)",
              lambda r: f"**{r['speed']['vtt_s_per_video_s']}**" if r["speed"]["vtt_s_per_video_s"] else "-"),
          row("p90 s / đoạn 1 s", lambda r: r["speed"]["vtt_p90_s_per_chunk"]),
          row("s tính / s video (timing.json, cả lần chạy)", lambda r: r["speed"].get("timing_s_per_video_s")),
          row("thời gian thực? (< 1 s / s)", lambda r: "có" if (r["speed"]["vtt_s_per_video_s"] or 9) < 1 else "không")]
    prof = [n for n in names if res[n]["speed"].get("profile")]
    if prof:
        keys = list(res[prof[0]]["speed"]["profile"]["ms_per_video_s"].keys())
        L += ["", "### Thời gian của 1 s video, theo phần (ms; chỉ các bản chạy bằng `quantization.run_sn_fp8`)", "",
              "| phần | " + " | ".join(prof) + " |", "|---|" + "---|" * len(prof)]
        for k in keys:
            L.append(f"| {k.replace(' ', '&nbsp;', 2) if k.startswith('  ') else k} | " +
                     " | ".join(cell(res[n]["speed"]["profile"]["ms_per_video_s"].get(k)) for n in prof) + " |")
        for lab, k in (("decode ms / token", "decode_ms_per_token"), ("token sinh / đoạn 1 s", "decode_tokens_per_chunk"),
                       ("prefill ms / lần", "prefill_ms_per_call"), ("token prefill / lần", "prefill_tokens_per_call"),
                       ("vision ms / lần", "vision_ms_per_call"), ("GPU peak (GB)", "gpu_peak_GB")):
            L.append(f"| {lab} | " + " | ".join(cell(res[n]["speed"]["profile"].get(k)) for n in prof) + " |")
    qs = [n for n in names if res[n]["speed"].get("quant")]
    if qs:
        L += ["", "| model | " + " | ".join(qs) + " |", "|---|" + "---|" * len(qs),
              "| lượng tử hóa | " + " | ".join(res[n]["speed"]["quant"].get("label", "-") for n in qs) + " |",
              "| lớp FP8 (triệu weight) | " + " | ".join(
                  f"{(res[n]['speed']['quant'].get('fp8') or {}).get('layers', 0)} "
                  f"({(res[n]['speed']['quant'].get('fp8') or {}).get('params_fp8_M', 0)})" for n in qs) + " |",
              "| GPU sau khi nạp (GB) | " + " | ".join(str(res[n]["speed"]["quant"].get("gpu_mem_GB", "-")) for n in qs) + " |"]
    m = {n: res[n]["m"] for n in names}
    L += ["", "## Sự kiện (nhãn Labels-v2)", "", head, sep,
          row("sự kiện thật trong đoạn", lambda r: str(r["m"]["events"])),
          row("**recall** (nói đúng loại, −10/+20 s)", lambda r: f"**{pct(r['m']['caught'], r['m']['events'])}** "
              f"({r['m']['caught']})"),
          row("recall @5 s", lambda r: pct(r["m"]["caught_5s"], r["m"]["events"])),
          row("recall @10 s", lambda r: pct(r["m"]["caught_10s"], r["m"]["events"])),
          row("độ trễ p50 / p90", lambda r: f"{fmt_s(r['m']['lag_p50'])} / {fmt_s(r['m']['lag_p90'])}"),
          row("câu sự kiện (OK / không có thật / cần xem)",
              lambda r: f"{r['m']['lines']} ({r['m']['ok']} / {r['m']['not_real']} / {r['m']['check']})"),
          row("**precision** OK / (OK + không có thật)",
              lambda r: f"**{pct(r['m']['ok'], r['m']['ok'] + r['m']['not_real'])}**"),
          row("câu goal đúng / bịa", lambda r: f"{r['m']['goal_ok']} / {r['m']['goal_bad']}")]
    types = sorted({t for n in names for t in m[n]["per_type"]},
                   key=lambda t: GROUPS.index(t) if t in GROUPS else 99)
    L += ["", "### Recall theo loại", "", "| loại | " + " | ".join(names) + " |", sep]
    for t in types:
        L.append(f"| {t} | " + " | ".join(
            (lambda c: f"{c[0]}/{c[1]}")(m[n]["per_type"].get(t, [0, 0])) for n in names) + " |")
    verdicts = ["WRONG", "DOUBT", "OK", "UNVERIFIABLE", "PLAY"]
    L += ["", "## Chữ của model", "", head, sep,
          row("giây có chữ", lambda r: f"{r['text']['seconds_with_words']} ({pct(r['text']['seconds_with_words'], duration)})"),
          row("câu / từ", lambda r: f"{r['text']['sentences']} / {r['text']['words']}"),
          row("câu lặp lại nguyên văn", lambda r: f"{r['text']['repeated_sentences']} "
              f"({pct(r['text']['repeated_sentences'], r['text']['sentences'])})"),
          row("câu nền SAI (tên, tỉ số, phút...)", lambda r: f"{r['m']['bg'].get('WRONG', 0)} "
              f"({pct(r['m']['bg'].get('WRONG', 0), r['m']['bg_n'])})"),
          row("câu nền NGHI (tên không chắc)", lambda r: f"{r['m']['bg'].get('DOUBT', 0)} "
              f"({pct(r['m']['bg'].get('DOUBT', 0), r['m']['bg_n'])})"),
          row("câu nền " + " / ".join(verdicts[2:]), lambda r: " / ".join(str(r["m"]["bg"].get(v, 0)) for v in verdicts[2:]))]
    L += ["", "Chi tiết từng bản: `check_<tên>/yes_review.txt` (mọi câu, đúng / sai, sự kiện bị bỏ lỡ)."]
    return "\n".join(L) + "\n"


def main(a):
    runs = []
    for spec in a.run:
        name, _, path = spec.partition("=")
        if not path or not os.path.exists(os.path.join(path, f"{a.half}_720p.vtt")):
            raise SystemExit(f"--run {spec!r}: no {a.half}_720p.vtt in {path!r}")
        runs.append((name.strip(), path))
    cues = {n: read_vtt(os.path.join(p, f"{a.half}_720p.vtt")) for n, p in runs}
    covered = {n: coverage(c)[0] for n, c in cues.items()}
    duration = a.duration or min(covered.values())
    print("covered (s):", {n: round(v) for n, v in covered.items()}, "-> scored on the first", round(duration), "s")
    base = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(base, exist_ok=True)
    res = {}
    for n, p in runs:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", n).strip("_")
        truth, yes, bg = score(p, a.half, duration, a.labels_dir, a.metadata, os.path.join(base, f"check_{safe}"))
        c = [x for x in cues[n] if x["start"] < duration]
        res[n] = {"m": metrics(truth, yes, bg), "text": text_stats(c), "speed": speed(p, a.half, cues[n], duration),
                  "dir": p}
    md = report(runs, a.half, duration, res)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(md)
    with open(a.out[:-3] + ".json" if a.out.endswith(".md") else a.out + ".json", "w", encoding="utf-8") as f:
        json.dump({"half": a.half, "duration": duration, "runs": res}, f, indent=1, ensure_ascii=False, default=str)
    print(md)
    print("->", a.out)


def parser():
    p = ArgumentParser(description="FP8 vs bf16 SoccerNarrate on one half, against the labels")
    p.add_argument("--labels_dir", required=True, help="SoccerNet game folder with Labels-v2.json")
    p.add_argument("--metadata", default=None, help="video_test/metadata/<game> (names for the background check)")
    p.add_argument("--run", action="append", required=True, help="'name=folder with <half>_720p.vtt', repeatable")
    p.add_argument("--half", type=int, default=1)
    p.add_argument("--duration", type=float, default=0, help="first N s (0 = what every run covers)")
    p.add_argument("--out", required=True, help="report .md (a .json next to it)")
    return p


if __name__ == "__main__":
    main(parser().parse_args())
