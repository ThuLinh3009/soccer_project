"""(v8.62) E2E-Spot LIVE with several delays in ONE pass, + offline, for the YES fusion (yes_spot/fuse.py).

Live with delay L (frames, ~0.48 s each): frame j is scored by the clip of 100 frames that ENDS at frame j + L, so the
model has seen L frames after j and nothing more; the event is known at frame j + L (t_said). L = 0 is
yes_spot/spot.py infer(lookahead=0, live_step=1). Every clip ending at frame f gives, for each L, the score of frame
f - L: one pass over the clips gives all the delays (the same numbers as spot.infer(lookahead=L, live_step=1) for each
L, checked by yes_spot/tests/test_fuse.py).

No label is read here. Output, per half h, in --out:
    scores_h<h>_live<L>s1.npz, scores_h<h>_offline.npz    (same names as yes_spot/run_match.py: it reuses them)
    spot_events_h<h>_live<L>s1.json, spot_events_h<h>_offline.json    [{t, t_said, label, score}]
    spot_live_report.json    frames, clips, seconds per clip, minutes per half

    python -m yes_spot.live_multi --video_dir <folder with 1_720p.mkv> --out <out> --lookaheads 0 4 8 12 --offline
    python -m yes_spot.live_multi --video_dir <folder with 1_720p.mkv> --out <out> --lookaheads --offline   (offline only)
"""
import json
import os
import time
from argparse import ArgumentParser

import numpy as np

from yes_spot import VERSION
from yes_spot import frames as FR
from yes_spot import spot as SP


def infer_live_multi(model, cfg, frames, lookaheads, batch=8, log_every=400):
    """-> {L: (scores (n, 18), decide (n,))}, seconds per clip"""
    L = cfg["clip_len"]
    n = frames.n
    las = sorted(set(int(x) for x in lookaheads))
    assert las[0] >= 0 and las[-1] < L, las
    out = {la: np.zeros((n, len(SP.CLASSES) + 1), np.float32) for la in las}
    starts = list(range(1 - L, n - L + 1 + las[-1]))  # clip [s, s + L): frame j = s + L - 1 - la for each la
    t0, took = time.time(), []
    for k in range(0, len(starts), batch):
        t1 = time.time()
        ss = starts[k:k + batch]
        x = np.stack([frames.clip(s, L) for s in ss])
        _, p = model.predict(x, use_amp=False)
        for s, q in zip(ss, p):
            for la in las:
                j = s + L - 1 - la
                if 0 <= j < n:
                    out[la][j] = q[L - 1 - la]
        took.append((time.time() - t1) / len(ss))
        done = k + len(ss)
        if (done // batch) % max(1, log_every // batch) == 0 or done >= len(starts):
            f = done / len(starts)
            print(f"  clip {done}/{len(starts)}: {np.mean(took):.3f} s/clip, {(time.time() - t0) / 60:.1f} min, "
                  f"~{(time.time() - t0) * (1 / f - 1) / 60:.0f} min left", flush=True)
    res = {la: (out[la], np.minimum(n - 1, np.arange(n) + la).astype(np.int64)) for la in las}
    return res, float(np.mean(took)) if took else 0.0


def event_rows(ev):
    return [{"t": e["t"], "t_said": e["t_said"], "label": e["label"], "score": e["score"]} for e in ev]


def run(a):
    os.makedirs(a.out, exist_ok=True)
    for d in (a.video_dir,):
        for name in ("Labels-v2.json", "Labels-caption.json"):
            if os.path.exists(os.path.join(d, name)):
                raise SystemExit(f"STOP: {name} in {d}: the labels are the answer, copy only the videos")
    rep_path = os.path.join(a.out, "spot_live_report.json")
    rep = json.load(open(rep_path, encoding="utf-8")) if os.path.exists(rep_path) else {}
    rep.update(version=VERSION, threshold=a.threshold, refractory_s=a.refractory_s, lookaheads=a.lookaheads)
    box = []

    def model():
        if not box:
            box.append(SP.load_model())
        return box[0]

    for h in a.halves:
        video = next((os.path.join(a.video_dir, f"{h}_720p.{x}") for x in ("mkv", "mp4")
                      if os.path.exists(os.path.join(a.video_dir, f"{h}_720p.{x}"))), None)
        if video is None:
            raise SystemExit(f"no {h}_720p.mkv / .mp4 in {a.video_dir}")
        fdir = os.path.join(a.frames_root or a.out, f"frames_h{h}")
        t0 = time.time()
        fps = FR.extract(video, fdir)
        frames = SP.Frames(fdir)
        hr = rep.setdefault(f"half{h}", {})
        hr.update(frames=frames.n, fps=fps, video_min=round(frames.n / fps / 60, 1),
                  frames_min=round((time.time() - t0) / 60, 1))
        todo = [la for la in a.lookaheads if not os.path.exists(os.path.join(a.out, f"scores_h{h}_live{la}s1.npz"))]
        if todo:
            m, cfg, device = model()
            print(f"=== half {h}: live, delays {todo} frames ({[round(la / fps, 1) for la in todo]} s), one pass",
                  flush=True)
            t1 = time.time()
            res, per_clip = infer_live_multi(m, cfg, frames, todo, batch=a.batch or (8 if device == "cuda" else 1))
            hr["live_pass"] = {"lookaheads": todo, "minutes": round((time.time() - t1) / 60, 1),
                               "s_per_clip": round(per_clip, 3), "device": device,
                               "x_real_time": round((time.time() - t1) / (frames.n / fps), 3)}
            for la, (sc, de) in res.items():
                np.savez(os.path.join(a.out, f"scores_h{h}_live{la}s1.npz"), scores=sc, decide=de)
        for la in a.lookaheads:
            z = np.load(os.path.join(a.out, f"scores_h{h}_live{la}s1.npz"))
            ev = SP.events_online(z["scores"], z["decide"], fps, a.threshold, a.refractory_s)
            json.dump({"half": h, "mode": f"live{la}s1", "delay_s": round(la / fps, 2), "fps": fps,
                       "threshold": a.threshold, "events": event_rows(ev)},
                      open(os.path.join(a.out, f"spot_events_h{h}_live{la}s1.json"), "w", encoding="utf-8"), indent=1)
            hr[f"events_live{la}s1"] = len(ev)
        if a.offline:
            sp = os.path.join(a.out, f"scores_h{h}_offline.npz")
            if not os.path.exists(sp):
                m, cfg, device = model()
                print(f"=== half {h}: offline (looks ~24 s ahead: a reference only)", flush=True)
                t1 = time.time()
                sc, de, per_clip = SP.infer(m, cfg, frames, lookahead=None,
                                            batch=a.batch or (8 if device == "cuda" else 1))
                hr["offline"] = {"minutes": round((time.time() - t1) / 60, 1), "s_per_clip": round(per_clip, 3)}
                np.savez(sp, scores=sc, decide=de)
            z = np.load(sp)
            ev = SP.events(z["scores"], fps, a.threshold, a.refractory_s)
            json.dump({"half": h, "mode": "offline", "delay_s": None, "fps": fps, "threshold": a.threshold,
                       "events": event_rows(ev)},
                      open(os.path.join(a.out, f"spot_events_h{h}_offline.json"), "w", encoding="utf-8"), indent=1)
            hr["events_offline"] = len(ev)
        json.dump(rep, open(rep_path, "w", encoding="utf-8"), indent=1)
        print(f"half {h}: " + ", ".join(f"{k} {v}" for k, v in hr.items() if k.startswith("events")), flush=True)
    return rep


def parser():
    p = ArgumentParser(description="E2E-Spot live with several delays in one pass (+ offline) -> events for the fusion")
    p.add_argument("--video_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frames_root", default=None)
    p.add_argument("--halves", type=int, nargs="+", default=[1, 2])
    p.add_argument("--lookaheads", type=int, nargs="*", default=[0, 4, 8, 12],
                   help="live delays in frames; give the flag with no number for none (offline only)")
    p.add_argument("--offline", action="store_true", help="also offline (a reference: looks ahead)")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--refractory_s", type=float, default=10.0)
    p.add_argument("--batch", type=int, default=0)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
