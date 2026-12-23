"""(v8.59) Test of E2E-Spot on one half of a SoccerNet test game, scored like the YES flow, and policy B.

1. frames (yes_spot/frames.py) -> 2. scores per frame (yes_spot/spot.py, cached in <out>/scores_h<half>.npy)
-> 3. events (threshold, NMS) -> 4. scores against Labels-v2 (read HERE ONLY), same windows as pipeline/check_yes.py:
   a real event at v is caught if an event of its type is found in [v - 10 s, v + 20 s] (a shot also by a goal);
   a found event at s is real if a real event of its type is in [s - 20 s, s + 10 s] (a shot also by goal / penalty).
   Also a tight window (+-5 s): what a live commentary needs. All times are the time an event is SAID (t_said).
   (v8.60) --lookahead 0 --live_step 1: LIVE without looking ahead (yes_spot/spot.py events_online). Without
   --lookahead: offline as the paper (looks ~24 s ahead): a reference only.
5. policy B (what would be SAID): main events always (goal, penalty, cards, substitution, shot, corner, free kick,
   foul, offside, kick-off); throw-in / ball out / clearance only when the YES voice is silent at that moment
   (--audio_timeline: the clips of a run, e.g. v8.56; without it every minor event counts as said). Events found
   within --merge_s s of each other are one line (calls per minute = how dense the commentary gets).
6. SoccerNarrate side by side (--sn_check: the check_yes folder of a SoccerNarrate .vtt of the same half).

    python -m yes_spot.run_test --video "<game>/1_720p.mkv" --labels_dir "<game>" --half 1 --out "<out>" \
        [--frames "<frames dir>"] [--audio_timeline <run>/video/audio_timeline.json] [--sn_check <check_yes dir>]
-> <out>/KET_QUA_SPOT_h<half>.md, events_h<half>.json, scores_h<half>.npy, spot_report_h<half>.json
"""
import csv
import json
import os
import time
from argparse import ArgumentParser
from collections import Counter, defaultdict

import numpy as np

from yes_spot import VERSION
from yes_spot import frames as FR
from yes_spot import spot as SP

LABELS_V2 = {"Goal": "goal", "Penalty": "penalty", "Red card": "red", "Yellow->red card": "red",
             "Shots on target": "shot", "Shots off target": "shot", "Yellow card": "yellow", "Corner": "corner",
             "Direct free-kick": "freekick", "Indirect free-kick": "freekick", "Foul": "foul", "Offside": "offside",
             "Substitution": "sub", "Kick-off": "kickoff", "Throw-in": "throwin", "Ball out of play": "out",
             "Clearance": "clearance"}   # = yes_flow/yes_events.py LABELS_V2
MINOR = {"throwin", "out", "clearance"}
ORDER = ["goal", "penalty", "red", "yellow", "sub", "shot", "corner", "freekick", "foul", "offside", "kickoff",
         "throwin", "out", "clearance"]
RANK = {t: i for i, t in enumerate(ORDER)}


def truth(labels_dir, half):
    v2 = json.load(open(os.path.join(labels_dir, "Labels-v2.json"), encoding="utf-8"))
    out = []
    for a in v2["annotations"]:
        if a["gameTime"].strip().startswith(str(half)) and a["label"] in LABELS_V2:
            out.append({"t": int(a["position"]) / 1000.0, "type": LABELS_V2[a["label"]], "label": a["label"],
                        "team": a.get("team", ""), "visibility": a.get("visibility", "")})
    return sorted(out, key=lambda e: e["t"])


def accepts(real_type):
    """a found event of these types catches a real event of real_type"""
    return {real_type, "goal"} if real_type == "shot" else {real_type}


def score(found, real, before=10.0, after=20.0):
    """-> per type {n, caught, found, ok} and the lists"""
    per = defaultdict(lambda: {"n": 0, "caught": 0, "found": 0, "ok": 0})
    for e in real:
        per[e["type"]]["n"] += 1
        acc = accepts(e["type"])
        hit = [f for f in found if f["type"] in acc and e["t"] - before <= f["t_said"] <= e["t"] + after]
        e["hit"] = bool(hit)
        e["lag"] = min(f["t_said"] for f in hit) - e["t"] if hit else None
        per[e["type"]]["caught"] += e["hit"]
    for f in found:
        per[f["type"]]["found"] += 1
        acc = {"shot", "goal", "penalty"} if f["type"] == "shot" else {f["type"]}
        f["real"] = any(e["type"] in acc and f["t_said"] - after <= e["t"] <= f["t_said"] + before for e in real)
        per[f["type"]]["ok"] += f["real"]
    return per


def total(per, types=None):
    s = {"n": 0, "caught": 0, "found": 0, "ok": 0}
    for t, d in per.items():
        if types is None or t in types:
            for k in s:
                s[k] += d[k]
    return s


def pct(a, b):
    return f"{100.0 * a / b:.1f}%" if b else "-"


def busy_yes(audio_path, half):
    """the [start, end] of every YES clip heard in this half"""
    if not audio_path or not os.path.exists(audio_path):
        return None
    au = json.load(open(audio_path, encoding="utf-8"))
    return [(c["start"], c["end"]) for c in au["clips"] if c["half"] == half and c.get("flow") == "yes"]


def policy_b(found, busy, merge_s=4.0, slot=1.5):
    """-> (said events, lines). Minor events only when no YES clip plays in [t, t + slot]."""
    said = []
    for f in found:
        if f["type"] in MINOR and busy is not None and any(a < f["t_said"] + slot and b > f["t_said"] for a, b in busy):
            continue
        said.append(f)
    lines, cur = [], []
    for f in said:
        if cur and f["t_said"] - cur[0]["t_said"] > merge_s:
            lines.append(cur)
            cur = []
        cur.append(f)
    if cur:
        lines.append(cur)
    return said, [{"t": g[0]["t_said"], "types": sorted({x["type"] for x in g}, key=RANK.get),
                   "lead": min((x["type"] for x in g), key=RANK.get)} for g in lines]


def secs(mmss):
    parts = [int(x) for x in mmss.split(":")]
    return parts[0] * 60 + parts[1] if len(parts) == 2 else parts[0] * 3600 + parts[1] * 60 + parts[2]


def sn_side(sn_check, half, video_s):
    """SoccerNarrate per type (recall) and its event lines (precision), from a check_yes folder, cut at video_s"""
    if not sn_check:
        return None
    rows = list(csv.DictReader(open(os.path.join(sn_check, "events_truth.csv"), encoding="utf-8-sig")))
    per = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["half"] == str(half) and r["caught"] in ("yes", "NO") and secs(r["video"]) < video_s:
            per[r["type"]][0] += 1
            per[r["type"]][1] += r["caught"] == "yes"
    ev = Counter(r["status"] for r in csv.DictReader(open(os.path.join(sn_check, "events_yes.csv"),
                                                           encoding="utf-8-sig")) if r["half"] == str(half) and secs(r["video"]) < video_s)
    return {"per": per, "ok": ev.get("OK", 0), "bad": ev.get("NOT_REAL", 0), "check": ev.get("CHECK", 0)}


def main(argv=None):
    p = ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--labels_dir", required=True)
    p.add_argument("--half", type=int, default=1)
    p.add_argument("--out", required=True)
    p.add_argument("--frames", default=None, help="frame folder (default <out>/frames_h<half>)")
    p.add_argument("--end_s", type=float, default=0.0, help="only the first N s (test)")
    p.add_argument("--threshold", type=float, default=0.5, help="chosen BEFORE looking at this game (no tuning on "
                                                                 "a test game); the sweep is printed for information")
    p.add_argument("--nms_s", type=float, default=10.0)
    p.add_argument("--merge_s", type=float, default=4.0)
    p.add_argument("--lookahead", type=int, default=None, help="live: frames the clip may run after the frames it "
                                                               "scores (0 = none: no look ahead); None = offline "
                                                               "(looks ~24 s ahead: reference only)")
    p.add_argument("--live_step", type=int, default=1, help="live: frames scored per clip (1 = every frame by its "
                                                            "own clip)")
    p.add_argument("--batch", type=int, default=0, help="clips per forward pass (0 = 8 on GPU, 1 on CPU)")
    p.add_argument("--audio_timeline", default=None)
    p.add_argument("--sn_check", default=None)
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    live = a.lookahead is not None
    tag = f"h{a.half}" + (f"_live{a.lookahead}s{a.live_step}" if live else "_offline")
    fdir = a.frames or os.path.join(a.out, f"frames_h{a.half}")

    t0 = time.time()
    fps = FR.extract(a.video, fdir, end_s=a.end_s)
    t_frames = time.time() - t0
    frames = SP.Frames(fdir)
    sc_path = os.path.join(a.out, f"scores_{tag}.npz")
    if os.path.exists(sc_path):
        z = np.load(sc_path)
        scores, decide, per_clip, t_model = z["scores"], z["decide"], None, None
        print(f"scores reused: {sc_path}")
    else:
        model, cfg, device = SP.load_model()
        batch = a.batch or (8 if device == "cuda" else 1)
        t1 = time.time()
        scores, decide, per_clip = SP.infer(model, cfg, frames, lookahead=a.lookahead, live_step=a.live_step,
                                            batch=batch)
        t_model = time.time() - t1
        np.savez(sc_path, scores=scores, decide=decide)

    def pick(th):
        ev = SP.events_online(scores, decide, fps, th, a.nms_s) if live else SP.events(scores, fps, th, a.nms_s)
        return [dict(e, type=LABELS_V2[e["label"]]) for e in ev]
    video_s = frames.n / fps

    real = [e for e in truth(a.labels_dir, a.half) if e["t"] < video_s]
    sweep = []
    for th in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        f = pick(th)
        s = total(score(f, [dict(e) for e in real]))
        sweep.append((th, s, len(f)))
    found = pick(a.threshold)
    per = score(found, real)
    tight = score([dict(f) for f in found], [dict(e) for e in real], before=5.0, after=5.0)
    busy = busy_yes(a.audio_timeline, a.half)
    said, lines = policy_b(found, busy, a.merge_s)
    per_b = score([dict(f) for f in said], [dict(e) for e in real])
    sn = sn_side(a.sn_check, a.half, video_s)

    types = sorted(set(per), key=lambda t: RANK.get(t, 99))
    main_types = [t for t in types if t not in MINOR]
    L = [f"# E2E-Spot (soccer_rny008gsm_gru_rgb, chỉ học tập train) — hiệp {a.half} ({VERSION})", "",
         f"- Video: `{a.video}`, {video_s / 60:.1f} phút, {frames.n} ảnh ({fps:.3f} ảnh/giây).",
         f"- Ngưỡng {a.threshold} (chọn trước, không chỉnh theo trận này). "
         + ("**OFFLINE: NHÌN TRƯỚC** tới ~24 s và lọc trùng trên cả hiệp → chỉ để tham khảo, **không dùng được khi "
            "chạy live**." if not live else
            ("**LIVE, KHÔNG NHÌN TRƯỚC**: mỗi ảnh chỉ được chấm bằng các ảnh tới chính nó" if a.lookahead == 0 and
             a.live_step == 1 else f"LIVE: đoạn ảnh kết thúc tối đa {a.lookahead + a.live_step - 1} ảnh sau "
             f"({(a.lookahead + a.live_step - 1) / fps:.1f} s): sự kiện chỉ được nói sau khi các ảnh đó tới")
            + f"; sự kiện được nói ngay khi điểm vượt ngưỡng, không rút lại; mỗi loại im {a.nms_s:g} s sau khi nói. "
            "**Mọi thời điểm chấm là lúc NÓI**, không phải lúc xảy ra."),
         f"- Thời gian (CPU nếu không có GPU): tách ảnh {t_frames / 60:.1f} phút"
         + (f", model {t_model / 60:.1f} phút ({per_clip:.2f} s / đoạn 100 ảnh)" if t_model else ", model: điểm dùng lại")
         + ".", "",
         "## 1. Bắt sự kiện (cùng cửa sổ với bộ chấm YES: [-10 s, +20 s])", "",
         "| Loại | Số nhãn | Spotter bắt | Recall | ±5 s | Spotter báo | Đúng | Precision |"
         + (" SoccerNarrate recall |" if sn else ""),
         "|---|---|---|---|---|---|---|---|" + ("---|" if sn else "")]
    for t in types:
        d, dt = per[t], tight[t]
        row = (f"| {t} | {d['n']} | {d['caught']} | {pct(d['caught'], d['n'])} | {pct(dt['caught'], dt['n'])} | "
               f"{d['found']} | {d['ok']} | {pct(d['ok'], d['found'])} |")
        if sn:
            n, c = sn["per"].get(t, [0, 0])
            row += f" {c}/{n} {pct(c, n)} |"
        L.append(row)
    for name, ts in (("**sự kiện chính** (bỏ ném biên / bóng ra ngoài / phá bóng)", main_types),
                     ("**tất cả**", None)):
        s, st = total(per, ts), total(tight, ts)
        row = (f"| {name} | {s['n']} | {s['caught']} | **{pct(s['caught'], s['n'])}** | {pct(st['caught'], st['n'])} "
               f"| {s['found']} | {s['ok']} | **{pct(s['ok'], s['found'])}** |")
        if sn:
            n = sum(v[0] for k, v in sn["per"].items() if ts is None or k in ts)
            c = sum(v[1] for k, v in sn["per"].items() if ts is None or k in ts)
            row += f" **{c}/{n} {pct(c, n)}** |"
        L.append(row)
    if sn:
        L += ["", f"- SoccerNarrate cùng hiệp: câu sự kiện đúng {sn['ok']}, không có thật {sn['bad']}, cần xem video "
                  f"{sn['check']} → precision {pct(sn['ok'], sn['ok'] + sn['bad'])} (`{a.sn_check}`)."]
    lags = sorted(e["lag"] for e in real if e["hit"])
    if lags:
        L += ["", f"- Độ trễ từ lúc xảy ra tới lúc nói (sự kiện bắt được): p50 {np.percentile(lags, 50):.1f} s, "
                  f"p90 {np.percentile(lags, 90):.1f} s, sớm nhất {lags[0]:.1f} s, muộn nhất {lags[-1]:.1f} s"
                  + ("" if live else " (offline: ghi ở lúc xảy ra, không phải lúc nói)") + "."]
    missed = [e for e in real if not e["hit"] and e["type"] not in MINOR]
    L += ["", f"Sự kiện chính bị bỏ lỡ ({len(missed)}):"]
    L += [f"- {int(e['t']) // 60:02d}:{int(e['t']) % 60:02d} {e['label']} ({e['team']}, {e['visibility']})"
          for e in missed[:30]]
    fake = [f for f in found if not f["real"] and f["type"] not in MINOR]
    L += ["", f"Sự kiện chính báo sai ({len(fake)}):"]
    L += [f"- {int(f['t_said']) // 60:02d}:{int(f['t_said']) % 60:02d} {f['label']} (điểm {f['score']})"
          for f in fake[:30]]

    sb, sbm = total(per_b), total(per_b, main_types)
    minutes = video_s / 60
    L += ["", "## 2. Cách B: những gì sẽ được NÓI", "",
          "Sự kiện chính luôn nói; ném biên / bóng ra ngoài / phá bóng chỉ nói khi giọng YES đang im"
          + (f" (theo `{a.audio_timeline}`)" if busy is not None else " (không có audio_timeline: coi như luôn im)")
          + f"; các sự kiện cách nhau ≤ {a.merge_s:g} s gộp thành 1 câu.", "",
          f"- Recall (nhãn được nói tới): tất cả **{pct(sb['caught'], sb['n'])}** ({sb['caught']}/{sb['n']}), "
          f"sự kiện chính **{pct(sbm['caught'], sbm['n'])}** ({sbm['caught']}/{sbm['n']}).",
          f"- Precision câu sự kiện: {pct(sb['ok'], sb['found'])}.",
          f"- Số câu sự kiện: {len(lines)} trong {minutes:.0f} phút = **{len(lines) / minutes:.1f} câu/phút** "
          f"(trong đó {sum(1 for x in lines if x['lead'] not in MINOR)} câu có sự kiện chính); "
          f"{len(found) - len(said)} sự kiện phụ không nói vì YES đang nói.", "",
          "## 3. Ngưỡng khác (chỉ để tham khảo: không được chọn ngưỡng theo trận test)", "",
          "| Ngưỡng | Sự kiện báo | Recall | Precision |", "|---|---|---|---|"]
    L += [f"| {th} | {n} | {pct(s['caught'], s['n'])} | {pct(s['ok'], s['found'])} |" for th, s, n in sweep]
    md = os.path.join(a.out, f"KET_QUA_SPOT_{tag}.md")
    open(md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"found": found, "said_lines": lines}, open(os.path.join(a.out, f"events_{tag}.json"), "w",
                                                          encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump({"version": VERSION, "video_s": video_s, "frames": frames.n, "fps": fps, "threshold": a.threshold,
               "t_frames_s": round(t_frames, 1), "t_model_s": t_model and round(t_model, 1),
               "s_per_clip": per_clip and round(per_clip, 2),
               "mode": "live" if live else "offline (looks ahead: reference only)", "lookahead": a.lookahead,
               "live_step": a.live_step if live else None,
               "lag_p50_s": float(np.percentile(lags, 50)) if lags else None,
               "lag_p90_s": float(np.percentile(lags, 90)) if lags else None,
               "recall": total(per), "recall_main": total(per, main_types), "policy_b": sb},
              open(os.path.join(a.out, f"spot_report_{tag}.json"), "w"), indent=1)
    print("\n".join(L[:40]))
    print(f"-> {md}")


if __name__ == "__main__":
    main()
