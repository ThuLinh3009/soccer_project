"""(v8.61) E2E-Spot on a WHOLE match, scored against the labels of the match (all 17 Labels-v2 classes, one by one).

For each half: frames (yes_spot/frames.py) -> scores (yes_spot/spot.py, cached) -> events (offline: as the paper, looks
ahead ~24 s, a reference only; live: no look ahead, said the first time the score reaches the threshold). Scored
against Labels-v2 (read HERE ONLY) with the windows of the YES scorer ([-10 s, +20 s] around the real event, on the
time the event is SAID), as yes_spot/run_test.py.

SoccerNarrate side: a pipeline/check_yes.py folder of the same match (--sn_check: events_truth.csv = each label caught
or not by the .vtt, events_yes.csv = each event line of SoccerNarrate OK / NOT_REAL / CHECK).

Scored per Labels-v2 class, by the exact class name ("Shots on target" must be found as "Shots on target"): a
labelled event at v is caught if the model says the same class in [v - 10 s, v + 20 s] (also +-5 s); an event the
model says at s is real if a labelled event of the same class is in [s - 20 s, s + 10 s]. Every label and every
event said are written to csv. SoccerNarrate (text) can only be scored by event group (shot, free kick ...): a
second table by group, if --sn_check is given.

    python -m yes_spot.run_match --video_dir "<game>" --labels_dir "<game>" --out <out> --sn_check <check_yes dir> \
        [--lookahead 0 --live_step 1]          (no --lookahead: offline)
-> <out>/KET_QUA_TRAN_<mode>.md, nhan_<mode>.csv (each label), du_doan_<mode>.csv (each event said), tran_<mode>.json
"""
import csv
import json
import os
import re
import time
from argparse import ArgumentParser
from collections import defaultdict

import numpy as np

from yes_spot import VERSION
from yes_spot import frames as FR
from yes_spot import spot as SP
from yes_spot.run_test import LABELS_V2, MINOR, RANK, pct, score, total, truth

RARE = ["goal", "penalty", "red", "yellow", "sub", "offside"]


def mmss(t):
    return f"{int(t) // 60:02d}:{int(t) % 60:02d}"


def secs(s):
    p = [int(x) for x in s.split(":")]
    return p[0] * 60 + p[1] if len(p) == 2 else p[0] * 3600 + p[1] * 60 + p[2]


def run_half(a, half, model_box):
    video = next((os.path.join(a.video_dir, f"{half}_720p.{x}") for x in ("mkv", "mp4")
                  if os.path.exists(os.path.join(a.video_dir, f"{half}_720p.{x}"))), None)
    if video is None:
        raise SystemExit(f"no {half}_720p.mkv / .mp4 in {a.video_dir}")
    fdir = os.path.join(a.frames_root, f"frames_h{half}")
    t0 = time.time()
    fps = FR.extract(video, fdir)
    t_frames = time.time() - t0
    frames = SP.Frames(fdir)
    tag = f"h{half}_" + (f"live{a.lookahead}s{a.live_step}" if a.live else "offline")
    sc_path = os.path.join(a.out, f"scores_{tag}.npz")
    t_model = per_clip = None
    if os.path.exists(sc_path):
        z = np.load(sc_path)
        scores, decide = z["scores"], z["decide"]
        print(f"half {half}: scores reused ({sc_path})")
    else:
        if not model_box:
            model_box.append(SP.load_model())
        model, cfg, device = model_box[0]
        t1 = time.time()
        scores, decide, per_clip = SP.infer(model, cfg, frames, lookahead=a.lookahead, live_step=a.live_step,
                                            batch=a.batch or (8 if device == "cuda" else 1))
        t_model = time.time() - t1
        np.savez(sc_path, scores=scores, decide=decide)
    ev = (SP.events_online(scores, decide, fps, a.threshold, a.nms_s) if a.live
          else SP.events(scores, fps, a.threshold, a.nms_s))
    found = [dict(e, type=LABELS_V2[e["label"]], half=half) for e in ev]
    video_s = frames.n / fps
    all_real = truth(a.labels_dir, half)
    real = [dict(e, half=half) for e in all_real if e["t"] < video_s]
    return {"found": found, "real": real, "n_all": len(all_real), "video_s": video_s, "t_frames": t_frames,
            "t_model": t_model,
            "per_clip": per_clip}


def sn_tables(sn_check, halves, video_s):
    """-> per type {n, caught} (labels), per type {ok, bad, check} (event lines), label rows, NOT_REAL rare lines;
    only the part of each half that E2E-Spot ran (video_s[half])"""
    inside = lambda r: int(r["half"]) in video_s and secs(r["video"]) < video_s[int(r["half"])]
    truth_rows = [r for r in csv.DictReader(open(os.path.join(sn_check, "events_truth.csv"), encoding="utf-8-sig"))
                  if r["half"] in {str(h) for h in halves} and r["caught"] in ("yes", "NO") and inside(r)]
    rec = defaultdict(lambda: {"n": 0, "caught": 0})
    for r in truth_rows:
        rec[r["type"]]["n"] += 1
        rec[r["type"]]["caught"] += r["caught"] == "yes"
    lines = [r for r in csv.DictReader(open(os.path.join(sn_check, "events_yes.csv"), encoding="utf-8-sig"))
             if r["half"] in {str(h) for h in halves} and inside(r)]
    prec = defaultdict(lambda: {"ok": 0, "bad": 0, "check": 0})
    wrong_rare = []
    for r in lines:
        for ty, st in re.findall(r"(\w+):(OK|NOT_REAL|CHECK)", r.get("per_type", "")):
            prec[ty][{"OK": "ok", "NOT_REAL": "bad", "CHECK": "check"}[st]] += 1
            if ty in RARE and st == "NOT_REAL":
                wrong_rare.append({"half": r["half"], "video": r["video"], "type": ty, "text": r.get("text", "")})
    return rec, prec, truth_rows, wrong_rare


ORDER_V2 = ["Kick-off", "Goal", "Penalty", "Shots on target", "Shots off target", "Corner", "Direct free-kick",
            "Indirect free-kick", "Foul", "Offside", "Yellow card", "Red card", "Yellow->red card", "Substitution",
            "Clearance", "Throw-in", "Ball out of play"]


def score_label(found, real, before, after, mark=False):
    """per Labels-v2 class (exact name) -> {label: {n, caught, found, ok}}; mark=True writes hit / said / lag / real"""
    per = defaultdict(lambda: {"n": 0, "caught": 0, "found": 0, "ok": 0})
    for e in real:
        hits = [f for f in found if f["half"] == e["half"] and f["label"] == e["label"]
                and e["t"] - before <= f["t_said"] <= e["t"] + after]
        per[e["label"]]["n"] += 1
        per[e["label"]]["caught"] += bool(hits)
        if mark:
            first = min(hits, key=lambda f: f["t_said"]) if hits else None
            e.update(hit=bool(hits), said=first and first["t_said"], lag=first and first["t_said"] - e["t"],
                     score=first and first["score"])
    for f in found:
        ok = any(e["half"] == f["half"] and e["label"] == f["label"] and f["t_said"] - after <= e["t"] <= f["t_said"] + before
                 for e in real)
        per[f["label"]]["found"] += 1
        per[f["label"]]["ok"] += ok
        if mark:
            f["real"] = ok
    return per


def write_csv(path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    p = ArgumentParser()
    p.add_argument("--video_dir", required=True, help="folder with 1_720p.mkv / 2_720p.mkv")
    p.add_argument("--labels_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frames_root", default=None, help="default <out>")
    p.add_argument("--halves", type=int, nargs="+", default=[1, 2])
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--nms_s", type=float, default=10.0)
    p.add_argument("--lookahead", type=int, default=None, help="live (0 = no look ahead); none = offline")
    p.add_argument("--live_step", type=int, default=1)
    p.add_argument("--batch", type=int, default=0)
    p.add_argument("--sn_check", default=None, help="pipeline/check_yes.py folder of SoccerNarrate, same halves")
    p.add_argument("--sn_label", default="SoccerNarrate")
    a = p.parse_args(argv)
    a.live = a.lookahead is not None
    a.frames_root = a.frames_root or a.out
    os.makedirs(a.out, exist_ok=True)
    mode = f"live{a.lookahead}s{a.live_step}" if a.live else "offline"

    box, halves = [], {}
    for h in a.halves:
        print(f"=== half {h} ({mode}) ===", flush=True)
        halves[h] = run_half(a, h, box)
    found = [f for h in a.halves for f in halves[h]["found"]]
    real = [e for h in a.halves for e in halves[h]["real"]]
    per = score_label(found, real, 10.0, 20.0, mark=True)
    tight = score_label(found, real, 5.0, 5.0)
    labels = [x for x in ORDER_V2 if per[x]["n"] or per[x]["found"]]
    minutes = sum(halves[h]["video_s"] for h in a.halves) / 60
    n_used, n_all = len(real), sum(halves[h]["n_all"] for h in a.halves)
    if n_used < n_all:
        print(f"WARNING: video shorter than the labels, {n_all - n_used} labels left out", flush=True)

    def row(name, d, dt):
        return (f"| {name} | {d['n']} | {d['caught']} | {pct(d['caught'], d['n'])} | {pct(dt['caught'], dt['n'])} | "
                f"{d['found']} | {d['ok']} | {pct(d['ok'], d['found'])} |")

    def tot(pp, keys):
        return {k: sum(pp[x][k] for x in keys) for k in ("n", "caught", "found", "ok")}

    L = [f"# E2E-Spot so với nhãn của trận — cả trận ({len(a.halves)} hiệp, {minutes:.0f} phút) — {mode} — {VERSION}",
         "",
         f"- Trận: `{os.path.basename(os.path.normpath(a.labels_dir))}`; đáp án: **Labels-v2** của trận (17 loại; chỉ "
         "đọc ở bước chấm).",
         "- Model: E2E-Spot `soccer_rny008gsm_gru_rgb` (chỉ học tập train; trận này thuộc tập test, chưa từng thấy); "
         f"ngưỡng {a.threshold} chọn trước; mỗi loại im {a.nms_s:g} s sau khi báo.",
         "- Chế độ: " + ("**OFFLINE như paper**: mỗi ảnh được chấm bằng cả ~24 s ảnh sau nó, lọc trùng trên cả hiệp "
                         "(**nhìn trước**: mức trần, không dùng được khi chạy live)." if not a.live else
                         ("**LIVE, KHÔNG NHÌN TRƯỚC**: mỗi ảnh chỉ được chấm bằng các ảnh tới chính nó; báo ngay lần "
                          "đầu vượt ngưỡng, không rút lại; thời điểm chấm là **lúc báo**." if a.lookahead == 0 and
                          a.live_step == 1 else f"LIVE: đợi {a.lookahead + a.live_step - 1} ảnh rồi mới quyết định; "
                          "thời điểm chấm là lúc báo.")),
         "- Chấm theo **đúng tên nhãn** (\"Shots on target\" phải được báo là \"Shots on target\"). Nhãn ở giây v được "
         "tính là bắt được nếu model báo cùng loại trong [v − 10 s, v + 20 s]; cột ±5 s: trong [v − 5 s, v + 5 s]. "
         "Model báo ở giây s là đúng nếu có nhãn cùng loại trong [s − 20 s, s + 10 s].",
         "- Đã chạy: " + "; ".join(f"hiệp {h} {halves[h]['video_s'] / 60:.1f} phút video, {len(halves[h]['real'])}/"
                                    f"{halves[h]['n_all']} nhãn" for h in a.halves)
         + (" — **CẢ TRẬN**." if n_used == n_all else
            f" — **CHƯA ĐỦ TRẬN**: video ngắn hơn nhãn, bỏ {n_all - n_used} nhãn."), "",
         "## 1. Theo từng loại nhãn (cả trận)", "",
         "| Nhãn Labels-v2 | Số nhãn | Bắt được | Recall | Recall ±5 s | Model báo | Đúng | Precision |",
         "|---|---|---|---|---|---|---|---|"]
    L += [row(x, per[x], tight[x]) for x in labels]
    L.append(row("**Tất cả**", tot(per, labels), tot(tight, labels)))

    L += ["", "## 2. Theo hiệp", "", "| Hiệp | Số nhãn | Bắt được | Recall | Recall ±5 s | Model báo | Đúng | Precision |",
          "|---|---|---|---|---|---|---|---|"]
    for h in a.halves:
        ph = score_label([f for f in found if f["half"] == h], [dict(e) for e in real if e["half"] == h], 10.0, 20.0)
        th = score_label([f for f in found if f["half"] == h], [dict(e) for e in real if e["half"] == h], 5.0, 5.0)
        ks = list(ph)
        L.append(row(f"Hiệp {h}", tot(ph, ks), tot(th, ks)))

    lags = sorted(e["lag"] for e in real if e["hit"])
    if lags:
        L += ["", f"- Độ trễ từ nhãn tới lúc báo (nhãn bắt được): p50 {np.percentile(lags, 50):+.1f} s, p90 "
                  f"{np.percentile(lags, 90):+.1f} s" + (" (offline: báo ở thời điểm phát hiện, không phải lúc có thể "
                                                         "nói)" if not a.live else "") + "."]

    if a.sn_check:  # SoccerNarrate is text: scored by event group only
        rec, prec, _, _ = sn_tables(a.sn_check, a.halves, {h: halves[h]["video_s"] for h in a.halves})
        pg = defaultdict(lambda: {"n": 0, "caught": 0, "found": 0, "ok": 0})
        for h in a.halves:
            for t, d in score([dict(f) for f in found if f["half"] == h],
                              [dict(e) for e in real if e["half"] == h]).items():
                for k in d:
                    pg[t][k] += d[k]
        groups = sorted(set(pg) | set(rec), key=lambda t: RANK.get(t, 99))
        L += ["", f"## 3. So với {a.sn_label} theo nhóm loại", "",
              f"{a.sn_label} sinh chữ, nên chỉ chấm được theo nhóm (shot = sút trúng + sút trượt; freekick = đá phạt "
              "trực tiếp + gián tiếp; red = thẻ đỏ + thẻ vàng thứ hai), cùng cửa sổ [-10 s, +20 s]. Precision của "
              f"{a.sn_label}: câu OK / (OK + không có thật), bỏ câu cần xem video.", "",
              f"| Nhóm | Số nhãn | E2E-Spot recall | E2E-Spot precision | {a.sn_label} recall | {a.sn_label} precision |",
              "|---|---|---|---|---|---|"]
        for t in groups:
            d, r, q = pg[t], rec[t], prec[t]
            L.append(f"| {t} | {d['n'] or r['n']} | {d['caught']}/{d['n']} {pct(d['caught'], d['n'])} | "
                     f"{pct(d['ok'], d['found'])} ({d['found']} báo) | {r['caught']}/{r['n']} {pct(r['caught'], r['n'])} | "
                     f"{pct(q['ok'], q['ok'] + q['bad'])} ({q['ok'] + q['bad']} câu) |")
        d = {k: sum(pg[t][k] for t in groups) for k in ("n", "caught", "found", "ok")}
        rn, rc = sum(rec[t]["n"] for t in groups), sum(rec[t]["caught"] for t in groups)
        qo, qb = sum(prec[t]["ok"] for t in groups), sum(prec[t]["bad"] for t in groups)
        L.append(f"| **Tất cả** | {d['n']} | **{pct(d['caught'], d['n'])}** | **{pct(d['ok'], d['found'])}** | "
                 f"**{pct(rc, rn)}** | **{pct(qo, qo + qb)}** |")

    L += ["", "## 4. Tốc độ", ""]
    for h in a.halves:
        d = halves[h]
        L.append(f"- Hiệp {h}: {d['video_s'] / 60:.1f} phút video; tách ảnh {d['t_frames'] / 60:.1f} phút"
                 + (f"; model {d['t_model'] / 60:.1f} phút ({d['per_clip']:.2f} s / đoạn 100 ảnh)" if d["t_model"]
                    else "; điểm dùng lại") + ".")
    L += ["", f"- Chi tiết: `nhan_{mode}.csv` (từng nhãn: bắt được không, báo lúc nào, trễ bao nhiêu), "
              f"`du_doan_{mode}.csv` (từng sự kiện model báo: đúng hay không)."]

    for e in real:
        e["time"], e["said_time"] = mmss(e["t"]), e["said"] is not None and mmss(e["said"]) or ""
    write_csv(os.path.join(a.out, f"nhan_{mode}.csv"), sorted(real, key=lambda e: (e["half"], e["t"])),
              ["half", "time", "t", "label", "team", "visibility", "hit", "said_time", "said", "lag", "score"])
    for f in found:
        f["time_said"] = mmss(f["t_said"])
    write_csv(os.path.join(a.out, f"du_doan_{mode}.csv"), sorted(found, key=lambda f: (f["half"], f["t_said"])),
              ["half", "time_said", "t", "t_said", "label", "score", "real"])
    md = os.path.join(a.out, f"KET_QUA_TRAN_{mode}.md")
    open(md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"version": VERSION, "mode": mode, "threshold": a.threshold, "per_label": per, "per_label_5s": tight,
               "all": tot(per, labels), "all_5s": tot(tight, labels),
               "lag_p50_s": float(np.percentile(lags, 50)) if lags else None},
              open(os.path.join(a.out, f"tran_{mode}.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False,
              default=float)
    print("\n".join(L))
    print(f"-> {md}")


if __name__ == "__main__":
    main()
