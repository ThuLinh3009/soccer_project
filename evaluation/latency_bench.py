"""Latency of live commentary: time from an event on the pitch to the moment its commentary starts playing (v8.1).

The YES flow (deltalab/infer_match.py) was built for finished matches. Replayed second by second as a live stream,
the delay of one commentary line splits into:

1. observation: the spotting clip of frame i covers frames i-off .. i+(clip-off-1) (dataset.LazyClips), so the score of
   frame i is known (clip_length - off - 1) / framerate seconds later (14 s with window 30 at 1 fps). The caption clip
   (dataset.SoccerNetVideoProcessor) is centred the same way.
2. decision: offline NMS (infer_match.nms) needs the whole half. Online policies, replayed frame by frame:
   - first:   speak at the first frame whose score is >= threshold (then silent for NMS_window / 2 seconds)
   - peak<d>: speak when a score >= threshold is the highest of [i-d, i+d], so d seconds after it
   - offline: the current pipeline (whole-half NMS); accuracy reference only, its latency is not defined live
3. compute: spotting model on one clip (batch 1) and caption model per spot, on --device
4. LLM: time to first token (gpt-4o-mini, streaming), only with --api_trials N and OPENAI_API_KEY in the environment
5. TTS: time to first audio byte (gpt-4o-mini-tts, streaming), same condition
6. queue: when an event happens while another line is still being spoken (--timeline commentary_timeline.json of
   commentary/no_flow_v2.py)

Detector (--detector):
- model:  the trained checkpoint models/<model_name>/spotting (--random_init: untrained weights, plumbing test only)
- oracle: Gaussian bumps on every label + noise, i.e. a perfect detector. Its latency is the floor set by
  observation + decision alone, whatever the model quality.

Ground truth: Labels-v2.json (action spotting, ~1 s precise) when the game folder has it, else Labels-caption.json
(times of the live text commentary: noisy, can be tens of seconds off). FIFA events.csv gives the minute only, so it
cannot measure latency.

A target event (--targets) is "called" by the first online commit whose position lies within --tolerance seconds of it.
latency = commit time - event time, where commit time = position + decision wait + observation + compute.

Outputs in --out_dir: summary.json, sweep.csv (every policy x threshold), per_label.csv (operating point),
latency_curves.png.

usage:
    python -m evaluation.latency_bench --root dataset/caption-2024 --detector oracle
    python -m evaluation.latency_bench --root dataset/caption-2024 --split test --detector model \
        --model_name gpt2-video60-mlp --features baidu_from_timesformer.npy --api_trials 5 \
        --timeline "video_test/output/timeline_v2/2026-07-05 - Brazil 1 - 2 Norway/commentary_timeline.json"
"""
import csv
import glob
import json
import os
import time
from argparse import ArgumentParser, Namespace

import numpy as np

CAPTION_TARGETS = "soccer-ball,soccer-ball-own,penalty,penalty-missed,y-card,r-card,yr-card,corner,substitution,injury"
V2_TARGETS = "Goal,Penalty,Yellow card,Red card,Yellow->red card,Corner,Substitution"
DELTAS = [2, 3, 5, 8, 10, 15, 20, 30]
REACT_PROMPT = ("You are a live English football commentator. In at most 8 words, react to this event that just "
                "happened: a goal for the home side.")
REACT_LINE = "It's in the net! A goal here at the stadium!"


# ---------------------------------------------------------------- data

def load_labels(game_dir):
    """[(half, second, label)] of every annotation, and the label file used."""
    for name in ("Labels-v2.json", "Labels-caption.json"):
        path = os.path.join(game_dir, name)
        if os.path.exists(path):
            out = []
            for a in json.load(open(path, encoding="utf-8"))["annotations"]:
                half = int(a["gameTime"].split(" - ")[0])
                if half in (1, 2):
                    out.append((half, int(a["position"]) / 1000, a.get("label", "")))
            return out, name
    return None, None


def find_games(args):
    dirs = list(args.game_dirs or [])
    if args.root:
        dirs += sorted({os.path.dirname(p) for p in glob.glob(os.path.join(args.root, "**", f"1_{args.features}"),
                                                              recursive=True)})
    games = [d for d in dirs if os.path.exists(os.path.join(d, f"2_{args.features}")) and load_labels(d)[0]]
    if args.split:  # only the games of these SoccerNet splits (e.g. test: never seen in training)
        from SoccerNet.utils import getListGames
        keep = {g.replace("\\", "/") for sp in args.split for g in getListGames(sp, "caption")}
        games = [d for d in games if any(d.replace("\\", "/").endswith(k) for k in keep)]
    return games[:args.max_games] if args.max_games else games


# ---------------------------------------------------------------- detectors

def oracle_scores(n_frames, times, framerate, sigma, noise, rng):
    """Perfect detector: a bump of height ~0.9 on each label, plus uniform noise."""
    t = np.arange(n_frames) / framerate
    s = np.zeros(n_frames)
    for x in times:
        s = np.maximum(s, 0.9 * np.exp(-0.5 * ((t - x) / sigma) ** 2))
    return np.clip(s + rng.uniform(0, noise, n_frames), 0, 1)


def model_scores(model, feats, clip_length, device, batch=256):
    """Event probability per frame, same as infer_match.spot_half (copied: infer_match pulls the training imports)."""
    import torch
    from deltalab.dataset import LazyClips
    clips, out = LazyClips(torch.from_numpy(feats).to(device), clip_length), []
    with torch.no_grad():
        for s in range(0, len(clips), batch):
            p = torch.softmax(model(clips[slice(s, min(s + batch, len(clips)))]), dim=1)
            out.append(p[:, 1:].max(dim=1).values.cpu().numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- decision policies

def commit_first(s, thr, refractory):
    """[(position frame, decision frame)]: first frame >= thr, then silent for `refractory` frames."""
    out, last = [], -10 ** 9
    for i, v in enumerate(s):
        if v >= thr and i - last >= refractory:
            out.append((i, i))
            last = i
    return out


def commit_peak(s, thr, d, refractory):
    """A frame >= thr that is the highest of [i-d, i+d], decided d frames after it (once i+d is known)."""
    out, last, n = [], -10 ** 9, len(s)
    for i, v in enumerate(s):
        if v < thr or i - last < refractory:
            continue
        before, after = s[max(0, i - d):i], s[i + 1:min(n, i + d + 1)]
        if (len(before) == 0 or v > before.max()) and (len(after) == 0 or v >= after.max()):
            out.append((i, min(n - 1, i + d)))
            last = i
    return out


def commit_offline(s, thr, nms_window):
    """Greedy whole-half NMS, same as infer_match.nms (copied: importing it pulls the training dependencies)."""
    s, out = np.copy(s), []
    while len(s) and s.max() >= thr:
        i = int(np.argmax(s))
        out.append((i, len(s) - 1))
        s[max(0, i - nms_window // 2):min(len(s), i + nms_window // 2)] = -1
    return sorted(out)


def policies(args):
    return ["first"] + [f"peak{d}" for d in args.peak_waits] + ["offline"]


def run_policy(name, s, thr, args):
    refr = max(1, args.NMS_window * args.framerate // 2)
    if name == "first":
        return commit_first(s, thr, refr)
    if name == "offline":
        return commit_offline(s, thr, args.NMS_window * args.framerate)
    return commit_peak(s, thr, int(name[4:]) * args.framerate, refr)


# ---------------------------------------------------------------- matching

def evaluate(per_half, targets, args, look_s, compute_s):
    """per_half: [(game, half, scores, labels)] -> metrics of each (policy, threshold), and matched latencies."""
    rows, detail = [], {}
    for pol in policies(args):
        for thr in args.thresholds:
            lat, labels_of, n_target, n_commit, n_valid, games = [], [], 0, 0, 0, set()
            for game, half, s, labels in per_half:
                games.add(game)
                commits = run_policy(pol, s, thr, args)
                pos = np.array([p / args.framerate for p, _ in commits])
                when = np.array([dec / args.framerate + look_s + compute_s for _, dec in commits])
                all_t = np.array([t for t, _ in labels])
                n_commit += len(commits)
                if len(all_t):
                    n_valid += int(sum(np.abs(all_t - p).min() <= args.tolerance for p in pos))
                for t, lab in labels:
                    if lab not in targets:
                        continue
                    n_target += 1
                    near = np.abs(pos - t) <= args.tolerance if len(pos) else np.array([], bool)
                    if near.any():
                        lat.append(float(when[near].min() - t))
                        labels_of.append(lab)
            lat_a = np.array(lat)
            row = {"policy": pol, "threshold": thr, "targets": n_target, "called": len(lat),
                   "recall": len(lat) / max(1, n_target),
                   "precision_any_label": n_valid / max(1, n_commit),
                   "calls_per_game": n_commit / max(1, len(games)),
                   "false_calls_per_game": (n_commit - n_valid) / max(1, len(games))}
            if pol != "offline":
                row.update({"latency_p50": float(np.median(lat_a)) if len(lat_a) else None,
                            "latency_p90": float(np.percentile(lat_a, 90)) if len(lat_a) else None,
                            **{f"recall@{d}s": float((lat_a <= d).sum() / max(1, n_target)) for d in DELTAS}})
            rows.append(row)
            detail[(pol, thr)] = (lat, labels_of)
    return rows, detail


# ---------------------------------------------------------------- compute / API timing

def timed(fn, n, warmup=2, sync=None):
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        out.append(time.perf_counter() - t0)
    return out


def stats(xs):
    if not xs:
        return None
    a = np.array(xs)
    return {"n": len(xs), "p50": float(np.median(a)), "p90": float(np.percentile(a, 90)), "mean": float(a.mean())}


def time_models(spot_model, cap_model, feats, clip_length, args):
    import torch
    from deltalab.dataset import SoccerNetVideoProcessor
    sync = torch.cuda.synchronize if args.device == "cuda" else None
    x = torch.from_numpy(np.ascontiguousarray(feats[:clip_length])).to(args.device)[None]
    with torch.no_grad():
        out = {"spotting_per_clip": stats(timed(lambda: spot_model(x), args.compute_trials, sync=sync))}
        if cap_model is not None:
            clip = SoccerNetVideoProcessor(clip_length)((0, 0, clip_length), [(feats, feats)])
            c = torch.from_numpy(clip).to(args.device)
            n = max(3, args.compute_trials // 10)
            out["caption_per_spot"] = stats(timed(lambda: cap_model.sample(c), n, warmup=1, sync=sync))
    return out


def time_api(args):
    """Time to first token (LLM) and first audio byte (TTS), streaming. The key is read from the environment only."""
    if not args.api_trials:
        return {"skipped": "--api_trials 0"}
    if not os.environ.get("OPENAI_API_KEY"):
        return {"skipped": "OPENAI_API_KEY is not set"}
    try:
        from openai import OpenAI
    except ImportError:
        return {"skipped": "pip install openai"}
    client = OpenAI()
    ttft, llm_total, ttfa, tts_total = [], [], [], []
    for _ in range(args.api_trials):
        t0 = time.perf_counter()
        first = None
        for chunk in client.chat.completions.create(model=args.llm_model, max_tokens=30, stream=True,
                                                    messages=[{"role": "user", "content": REACT_PROMPT}]):
            if first is None and chunk.choices and chunk.choices[0].delta.content:
                first = time.perf_counter() - t0
        llm_total.append(time.perf_counter() - t0)
        ttft.append(first if first is not None else llm_total[-1])

        t0 = time.perf_counter()
        first = None
        with client.audio.speech.with_streaming_response.create(
                model=args.tts_model, voice=args.voice, input=REACT_LINE, response_format="pcm",
                instructions="Excited football commentator.") as r:
            for b in r.iter_bytes(1024):
                if first is None and b:
                    first = time.perf_counter() - t0
        tts_total.append(time.perf_counter() - t0)
        ttfa.append(first if first is not None else tts_total[-1])
    return {"llm_model": args.llm_model, "llm_ttft": stats(ttft), "llm_total": stats(llm_total),
            "tts_model": args.tts_model, "tts_first_audio": stats(ttfa), "tts_total": stats(tts_total)}


# ---------------------------------------------------------------- queue

def queue_wait(path):
    """Seconds until the line already playing ends, when an event arrives.

    as_scheduled: at the YES lines of the timeline. The timeline was built offline, knowing every event, so the NO lines
    already leave room for them: this is optimistic.
    live: an event at any second of the half, against the NO lines only (the NO filler cannot know what comes next).
    """
    data = json.load(open(path, encoding="utf-8"))
    comments = data["comments"]
    spoken = [c for c in comments if not c.get("muted") and c.get("text")]
    live = []
    for h, length in enumerate(data.get("half_lengths") or [], start=1):
        rem = np.zeros(int(length) + 1)
        for o in spoken:
            if o["flow"] == "no" and o["half"] == h:
                a, d = o["second"], o.get("est_seconds", 0)
                for t in range(int(np.ceil(a)), min(len(rem), int(a + d) + 1)):
                    rem[t] = max(rem[t], a + d - t)
        live += rem.tolist()
    waits, busy, goal_waits = [], 0, []
    for c in spoken:
        if c["flow"] != "yes":
            continue
        t, end = c["second"], 0.0
        for o in spoken:
            if o is not c and o["half"] == c["half"] and o["second"] < t < o["second"] + o.get("est_seconds", 0):
                end = max(end, o["second"] + o["est_seconds"] - t)
        waits.append(end)
        busy += end > 0
        if c.get("topic") == "goal" or c.get("code") == "B1":
            goal_waits.append(end)
    live_busy = [w for w in live if w > 0]
    return {"timeline": path, "as_scheduled": {"yes_lines": len(waits), "share_busy": busy / max(1, len(waits)),
                                               "wait": stats(waits), "goal_or_reaction_wait": stats(goal_waits)},
            "live": {"seconds": len(live), "share_busy": len(live_busy) / max(1, len(live)),
                     "wait": stats(live), "wait_busy_only": stats(live_busy)}}


# ---------------------------------------------------------------- report

def plot(rows, detail, args, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5))
    xs = np.linspace(0, 40, 161)
    for pol in policies(args):
        if pol == "offline":
            continue
        lat, _ = detail[(pol, args.op_threshold)]
        n = next(r["targets"] for r in rows if r["policy"] == pol and r["threshold"] == args.op_threshold)
        a.plot(xs, [(np.array(lat) <= x).sum() / max(1, n) for x in xs], label=pol)
        pts = [(r["latency_p50"], r["recall"]) for r in rows if r["policy"] == pol and r["latency_p50"] is not None]
        if pts:
            b.plot(*zip(*pts), marker="o", label=pol)
    a.set(xlabel="latency budget δ (s)", ylabel="recall@δ", title=f"threshold {args.op_threshold}")
    b.set(xlabel="median latency (s)", ylabel=f"recall (±{args.tolerance:g} s)", title="threshold sweep")
    for ax in (a, b):
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    return path


def fmt(x, unit="s"):
    return "n/a" if x is None else f"{x:.2f} {unit}"


def main(args):
    games = find_games(args)
    assert games, f"no game folder with 1_/2_{args.features} and Labels-*.json (--root / --game_dirs)"
    clip_length = args.window_size * args.framerate
    off = clip_length // 2
    look_s = (clip_length - off - 1) / args.framerate if args.lookahead is None else args.lookahead
    os.makedirs(args.out_dir, exist_ok=True)

    spot_model = cap_model = None
    if args.detector == "model":
        import torch
        from SoccerNet.Evaluation.utils import getMetaDataTask
        from deltalab.model import Video2Spot
        FEATURE_SIZE = {"gpt2": 768, "gpt2-medium": 1024, "gpt2-large": 1280, "gpt2-xl": 1600}
        if args.device == "cuda" and not torch.cuda.is_available():
            args.device = "cpu"
        _, _, dict_event, _ = getMetaDataTask("caption", "SoccerNet", 2)
        args.feature_dim = np.load(os.path.join(games[0], f"1_{args.features}"), mmap_mode="r").shape[-1]
        if args.random_init:
            spot_model = Video2Spot(input_size=args.feature_dim, num_classes=len(dict_event), window_size=args.window_size,
                                    vlad_k=args.vlad_k, framerate=args.framerate, pool=args.pool,
                                    proj_size=FEATURE_SIZE[args.gpt_type]).to(args.device).eval()
        else:
            from deltalab.retune import load_caption, load_spotting
            spot_model = load_spotting(args, Namespace(dict_event=dict_event), args.device).eval()
            if not args.no_caption:
                cap_model = load_caption(args, vocab_size=50257, device=args.device).eval()
                cap_model.top_k = args.top_k

    label_files, per_half, rng = set(), [], np.random.default_rng(args.seed)
    first_feats = None
    for g in games:
        labels, name = load_labels(g)
        label_files.add(name)
        for h in (1, 2):
            feats = np.load(os.path.join(g, f"{h}_{args.features}")).astype(np.float32)
            first_feats = feats if first_feats is None else first_feats
            lab_h = [(t, l) for hh, t, l in labels if hh == h]
            if args.detector == "oracle":
                s = oracle_scores(len(feats), [t for t, _ in lab_h], args.framerate, args.oracle_sigma,
                                  args.oracle_noise, rng)
            else:
                s = model_scores(spot_model, feats, clip_length, args.device)
                s = np.concatenate([s, s[-1:]])  # LazyClips gives n-1 clips
            per_half.append((g, h, s, lab_h))
        print(f"  {os.path.basename(g)}: {sum(1 for _, _, l in labels if l in args.targets)} target events ({name})")

    compute = time_models(spot_model, cap_model, first_feats, clip_length, args) if spot_model is not None else {}
    compute_s = (compute.get("spotting_per_clip") or {}).get("p50", 0.0)
    rows, detail = evaluate(per_half, set(args.targets), args, look_s, compute_s)
    api = time_api(args)
    queue = queue_wait(args.timeline) if args.timeline else None

    with open(os.path.join(args.out_dir, "sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))  # rows[0] is "first": it has every column
        w.writeheader()
        w.writerows(rows)

    op = (args.op_policy, args.op_threshold)
    lat, labs = detail[op]
    per_label = []
    for lab in sorted(set(args.targets)):
        n = sum(1 for _, _, _, L in per_half for _, l in L if l == lab)
        x = np.array([v for v, l in zip(lat, labs) if l == lab])
        if n:
            per_label.append({"label": lab, "events": n, "called": len(x), "recall": len(x) / n,
                              "latency_p50": float(np.median(x)) if len(x) else None,
                              "latency_p90": float(np.percentile(x, 90)) if len(x) else None})
    with open(os.path.join(args.out_dir, "per_label.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["label", "events", "called", "recall", "latency_p50", "latency_p90"])
        w.writeheader()
        w.writerows(per_label)

    op_row = next(r for r in rows if r["policy"] == op[0] and r["threshold"] == op[1])
    decision_s = 0.0 if op[0] == "first" else int(op[0][4:]) if op[0].startswith("peak") else None
    budget = {"observation": look_s, "decision_wait": decision_s,
              "spotting_compute": compute_s if spot_model is not None else None,
              "caption_compute": (compute.get("caption_per_spot") or {}).get("p50"),
              "llm_first_token": ((api.get("llm_ttft") or {}).get("p50")),
              "tts_first_audio": ((api.get("tts_first_audio") or {}).get("p50")),
              "queue_wait_mean": (queue["live"]["wait"] or {}).get("mean") if queue else None}
    budget["total_known_parts"] = sum(v for v in budget.values() if v)
    summary = {"detector": args.detector + (" (random init)" if args.random_init else ""), "games": len(games),
               "label_files": sorted(label_files), "targets": args.targets, "tolerance_s": args.tolerance,
               "framerate": args.framerate, "window_size": args.window_size, "operating_point": op_row,
               "budget_seconds": budget, "compute": compute, "api": api, "queue": queue, "per_label": per_label,
               "plot": plot(rows, detail, args, os.path.join(args.out_dir, "latency_curves.png"))}
    json.dump(summary, open(os.path.join(args.out_dir, "summary.json"), "w"), indent=2)

    print(f"\n{len(games)} games, labels {sorted(label_files)}, detector {summary['detector']}, "
          f"tolerance ±{args.tolerance:g} s")
    if "Labels-caption.json" in label_files:
        print("  note: Labels-caption.json times come from live text commentary (noisy); Labels-v2.json is more precise")
    print(f"\n{'policy':<9}{'thr':>5}{'recall':>8}{'prec*':>7}{'calls/g':>9}{'p50':>8}{'p90':>8}"
          f"{'R@5s':>7}{'R@10s':>7}{'R@20s':>7}")
    for r in rows:
        if r["threshold"] not in args.print_thresholds:
            continue
        p = lambda k: f"{r[k]:.2f}" if r.get(k) is not None else "-"
        print(f"{r['policy']:<9}{r['threshold']:>5}{r['recall']:>8.2f}{r['precision_any_label']:>7.2f}"
              f"{r['calls_per_game']:>9.1f}{p('latency_p50'):>8}{p('latency_p90'):>8}"
              f"{p('recall@5s'):>7}{p('recall@10s'):>7}{p('recall@20s'):>7}")
    print("  prec* = share of calls within the tolerance of any label (the spotting model is class-agnostic)")

    print(f"\nper label at {op[0]}, threshold {op[1]}:")
    for r in per_label:
        print(f"  {r['label']:<18}{r['called']:>3}/{r['events']:<4} p50 {fmt(r['latency_p50'])}  p90 {fmt(r['latency_p90'])}")

    print(f"\nlatency budget at {op[0]}, threshold {op[1]} (median of each part):")
    names = {"observation": "observation (clip after the frame)", "decision_wait": "decision wait",
             "spotting_compute": "spotting compute (1 clip)", "caption_compute": "caption compute (1 spot)",
             "llm_first_token": "LLM first token", "tts_first_audio": "TTS first audio",
             "queue_wait_mean": "queue (line still playing), mean"}
    for k, label in names.items():
        print(f"  {label:<36}{fmt(budget[k])}")
    print(f"  {'total of the measured parts':<36}{fmt(budget['total_known_parts'])}")
    print(f"  measured event -> call (incl. spot position error): p50 {fmt(op_row.get('latency_p50'))}, "
          f"p90 {fmt(op_row.get('latency_p90'))}")
    if "skipped" in api:
        print(f"  LLM / TTS not timed: {api['skipped']}")
    if queue:
        q, b = queue["live"], queue["live"]["wait_busy_only"] or {}
        print(f"  queue, live: {q['share_busy']:.0%} of the seconds fall inside a NO line; then the event waits "
              f"p50 {fmt(b.get('p50'))}, p90 {fmt(b.get('p90'))} (as scheduled offline: "
              f"{queue['as_scheduled']['share_busy']:.0%} busy, the NO lines already leave room for known events)")
    print(f"\n-> {args.out_dir}/summary.json, sweep.csv, per_label.csv{', latency_curves.png' if summary['plot'] else ''}")


if __name__ == "__main__":
    p = ArgumentParser(description="Event -> speech latency of the live commentary pipeline")
    p.add_argument("--root", help="folder searched recursively for games (e.g. dataset/caption-2024)")
    p.add_argument("--game_dirs", nargs="*", help="game folders with 1_/2_<features> and Labels-v2/caption.json")
    p.add_argument("--split", nargs="*", help="keep only games of these SoccerNet caption splits, e.g. test")
    p.add_argument("--max_games", type=int, default=0)
    p.add_argument("--features", default="baidu_soccer_embeddings.npy")
    p.add_argument("--detector", choices=["model", "oracle"], default="oracle")
    p.add_argument("--model_name", default="gpt2-video60-mlp")
    p.add_argument("--random_init", action="store_true", help="untrained spotting model: plumbing / compute test only")
    p.add_argument("--no_caption", action="store_true", help="do not time the caption model")
    p.add_argument("--targets", type=lambda s: s.split(","), default=(CAPTION_TARGETS + "," + V2_TARGETS).split(","),
                   help=f"labels that need a fast call (default caption: {CAPTION_TARGETS}; v2: {V2_TARGETS})")
    p.add_argument("--tolerance", type=float, default=15.0, help="max |commit position - label| in seconds")
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    p.add_argument("--print_thresholds", type=float, nargs="+", default=[0.3, 0.4, 0.5])
    p.add_argument("--peak_waits", type=int, nargs="+", default=[1, 2, 3, 5, 8, 15], help="d of the peak<d> policies (s)")
    p.add_argument("--op_policy", default="peak3")
    p.add_argument("--op_threshold", type=float, default=0.4)
    p.add_argument("--lookahead", type=float, default=None,
                   help="observation delay in s; default from the clip: (window*framerate - window*framerate//2 - 1) "
                        "/ framerate = 14 s. 0 = a causal detector that only looks at the past")
    p.add_argument("--oracle_sigma", type=float, default=2.0)
    p.add_argument("--oracle_noise", type=float, default=0.15)
    p.add_argument("--compute_trials", type=int, default=50)
    p.add_argument("--api_trials", type=int, default=0, help="LLM + TTS calls to time (costs a few cents); 0 = skip")
    p.add_argument("--llm_model", default="gpt-4o-mini")
    p.add_argument("--tts_model", default="gpt-4o-mini-tts")
    p.add_argument("--voice", default="ash")
    p.add_argument("--timeline", help="commentary_timeline.json of commentary/no_flow_v2.py, for the queue wait")
    p.add_argument("--out_dir", default=os.path.join("outputs", "latency"))
    p.add_argument("--NMS_window", type=int, default=30)
    p.add_argument("--framerate", type=int, default=1)
    p.add_argument("--window_size", type=int, default=30)
    p.add_argument("--pool", default="QFormer")
    p.add_argument("--vlad_k", type=int, default=64)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--gpt_type", default="gpt2")
    p.add_argument("--top_k", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.op_threshold not in a.thresholds:
        a.thresholds = sorted(a.thresholds + [a.op_threshold])
    main(a)
