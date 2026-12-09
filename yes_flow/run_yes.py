"""Batch runner of the yes flow (v8.7): SoccerNarrate-7B on SoccerNet 720p halves, one .vtt per half, resumable.

Same decoding as SoccerNarrate's own benchmark script (streaming-vlm/streaming_vlm/inference/baseline_infer.py):
window 16 s, 1 s chunks, text_round 16, text sink 512 + sliding 512, temperature 0.9, repetition penalty 1.05,
FPS_MAX_FRAMES 64, duration min(6000 s, video), the same prompt per half (picked from their 10 prompts with seed 42).
Added here:
- configurations: r0 = no previous text (the original model); c1 = pre-kickoff roster in the previous text
  (yes_flow/roster.py, styles spoken / spoken_num / list). Same seed per half in every configuration (paired runs);
- resume: a half is written to <out>/<config>/_work/..., checked (it must cover the whole half: SoccerNarrate stops
  silently when a frame cannot be read), then moved (atomic rename) to its final place and logged in
  manifest_shard<k>.jsonl. A crash loses at most the half being run; the next run starts that half again from 0 s
  (a streaming state cannot be restored exactly in the middle of a half);
- shards: --num_shards N --shard_id k, several processes on one GPU (B300: 288 GB) or several machines;
- --sync: a shell command run after each half, e.g. rclone to Google Drive;
- --backend fake: no model, a quick stand-in that writes a .vtt like SoccerNarrate (local tests of this runner).

Output layout (what SoccerNarrate's eval reads): <out>/<config>/<league>_<season>/<match>/{1,2}_720p.vtt

usage (VM):
    python -m yes_flow.run_yes --sn_repo /opt/SoccerNarrate --video_root /data/SoccerNet --games eval \
        --config r0 --out_root /data/yes_runs --num_shards 4 --shard_id 0
local test of the runner (no GPU):
    python -m yes_flow.run_yes --backend fake --video_root ../videos_raw/Dataset --quality 224p \
        --games my_games.txt --labels_root dataset/caption-2024 --config c1 --out_root outputs/yes_runs --duration 120
"""
import hashlib
import json
import os
import random
import re
import shlex
import socket
import statistics
import subprocess
import sys
import time
import traceback
from argparse import ArgumentParser

from yes_flow import games as G
from yes_flow import roster as R
from yes_flow.vtt import coverage, read_vtt, sec_to_ts

CONFIGS = {"r0": None, "c1": "spoken", "c1_num": "spoken_num", "c1_list": "list"}

# streaming-vlm/streaming_vlm/inference/baseline_infer.py: SOCCER_COMMENTARY_QUERIES and _pick_query_for_job
QUERIES = ["Commentate on this match.", "Describe what's happening in this video.",
           "Provide live commentary for this clip.", "Give a live commentary of this play.",
           "What's going on in this match?", "Provide commentary for this moment.", "Give me a live commentary.",
           "Comment on this football moment.", "Provide match commentary.", "Commentate on this scene."]


def stable_int(text):
    return int.from_bytes(hashlib.md5(text.encode("utf-8")).digest()[:8], byteorder="little", signed=False)


def pick_query(query_seed, game, half):
    league, season, match = game.split("/", 2)
    return random.Random(stable_int(f"{query_seed}|{league}|{season}|{match}|{half}")).choice(QUERIES)


def video_seconds(path):
    """Length of a video in seconds. PyAV first: it reads only the container header (fast, also over a Drive mount);
    decord builds a frame index of the whole file (slow over a network mount)."""
    try:
        import av
        with av.open(path) as c:
            if c.duration:
                return c.duration / 1e6
            s = c.streams.video[0]
            if s.duration:
                return float(s.duration * s.time_base)
    except Exception:
        pass
    try:
        import decord
        vr = decord.VideoReader(path, num_threads=1)
        last = vr.get_frame_timestamp(len(vr) - 1)
        return float(last[1] if len(last) >= 2 else last[0])
    except Exception:
        return None


def code_version():
    try:
        with open(os.path.join(os.path.dirname(G.HERE), "CHANGELOG.md"), encoding="utf-8") as f:
            for line in f:
                if line.startswith("## v"):
                    return line[3:].split()[0]
    except OSError:
        pass
    return "?"


# ------------------------------------------------------------------ backends
class SoccerNarrateBackend:
    def __init__(self, sn_repo, model_path, model_base="Qwen2_5"):
        os.environ.setdefault("FPS_MAX_FRAMES", "64")  # as baseline_infer.py, before qwen_vl_utils is imported
        os.environ["PYTHONBREAKPOINT"] = "0"  # inference.py has breakpoint() calls in process_past_kv: never stop
        root = os.path.join(sn_repo, "streaming-vlm")
        for p in (root, os.path.join(root, "streaming_vlm")):
            if p not in sys.path:
                sys.path.insert(0, p)
        from yes_flow.sn_compat import patch
        patch()  # their code needs transformers 4.57.1 + two old names (yes_flow/sn_compat.py)
        from streaming_vlm.inference.inference import load_model_and_processor, streaming_inference
        self.streaming_inference = streaming_inference
        self.model_path, self.model_base = model_path, model_base
        t = time.time()
        self.model, self.processor = load_model_and_processor(model_path, model_base)
        print(f"model {model_path} loaded in {time.time() - t:.0f} s", flush=True)
        try:  # same prompt list as their benchmark script?
            from streaming_vlm.inference.baseline_infer import SOCCER_COMMENTARY_QUERIES
            if list(SOCCER_COMMENTARY_QUERIES) != QUERIES:
                print("WARNING: SoccerNarrate's prompt list differs from yes_flow/run_yes.py QUERIES", flush=True)
        except Exception:
            pass

    def count_tokens(self, text):
        return len(self.processor.tokenizer(text)["input_ids"]) if text else 0

    def gpu(self):
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    def run(self, video, out_vtt, query, previous_text, duration, seed, start=0):
        """start (v8.30): first second of the video (chunks of 1 s are skipped), to go on after a stop."""
        from transformers import set_seed
        set_seed(seed)
        self.streaming_inference(
            model_path=self.model_path, model_base=self.model_base, model=self.model, processor=self.processor,
            video_path=video, output_dir=out_vtt, window_size=16, chunk_duration=1, text_round=16,
            previous_text=previous_text, pos_mode="shrink", all_text=False, skip_first_chunk=int(start),
            recompute=False,
            text_sink=512, text_sliding_window=512, temperature=0.9, duration=duration, query=query,
            repetition_penalty=1.05, quiet=True, emit_json=False)


class FakeBackend:
    """No model: writes one cue per second like SoccerNarrate (silence, short phrases, names from the previous
    text or invented ones, now and then a goal). For local tests of the runner, the scheduler and the metrics."""
    PHRASES = ["{a} on the ball", "{a} plays it to {b}", "{a} shoots, but it's wide", "corner kick for them",
               "{a} goes down, that's a foul", "throw-in on the far side", "and it's in! {a} scores!",
               "good save from the keeper", "the ball goes out of play", "{a} with the cross", "offside, flag is up"]
    INVENTED = ["Johnson", "Smithers", "Kovalenko", "Marquez"]

    def __init__(self, speed=0.0, crash_after=0):
        self.speed, self.crash_after, self.t0 = speed, crash_after, time.time()
        self.seconds_done = 0

    def count_tokens(self, text):
        return R.approx_tokens(text) if text else 0

    def gpu(self):
        return "fake"

    def run(self, video, out_vtt, query, previous_text, duration, seed, start=0):
        rng = random.Random(seed + int(start))
        names = re.findall(r"\b([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)\b(?= in goal| at the back| in midfield| up front|,| and)",
                           previous_text or "")
        names = [n.split()[-1] for n in names if n not in ("The", "On")] or []
        with open(out_vtt, "w", encoding="utf-8") as f:
            f.write("WEBVTT\n\n")
        n = int(duration + 0.999)
        for i in range(int(start), int(start) + n):
            if self.crash_after and self.seconds_done >= self.crash_after:
                print(f"\nFAKE CRASH after {self.seconds_done} s of video (test of the resume)", flush=True)
                os._exit(3)
            self.seconds_done += 1
            text = ""
            if rng.random() < 0.35:
                pool = names if names and rng.random() < 0.8 else self.INVENTED
                text = rng.choice(self.PHRASES).format(a=rng.choice(pool), b=rng.choice(pool))
            with open(out_vtt, "a", encoding="utf-8") as f:
                f.write(f"{sec_to_ts(i)} --> {sec_to_ts(i + 1)}\n Infer Time: {0.2 + rng.random() * 0.1:.3f}s\n"
                        f" {text + ' ...' if text else ' ...'}\n\n")
            if self.speed:
                time.sleep(self.speed)


# ------------------------------------------------------------------ jobs, manifest
def jobs_of(args):
    games = G.subset(G.read_list(args.games), args.subset, args.subset_seed)
    jobs = []
    for g in games:
        for half, path in G.halves_on_disk(args.video_root, g, args.quality):
            if half in args.halves:
                jobs.append({"game": g, "half": half, "video": path})
    jobs.sort(key=lambda j: (games.index(j["game"]), j["half"]))  # list order: e.g. the eval games first
    return [j for i, j in enumerate(jobs) if i % args.num_shards == args.shard_id], len(games)


def rel_vtt(job, quality="720p"):
    return os.path.join(G.league_season_dir(job["game"]), f"{job['half']}_{quality}.vtt")


def read_manifests(cfg_dir):
    done = {}
    if not os.path.isdir(cfg_dir):
        return done
    for name in os.listdir(cfg_dir):
        if name.startswith("manifest") and name.endswith(".jsonl"):
            with open(os.path.join(cfg_dir, name), encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if r.get("status") in ("done", "no_roster"):  # no_roster: never runnable in this config
                        done[(r["game"], r["half"])] = r
    return done


def is_complete(path, expected):
    if not os.path.exists(path):
        return False, 0.0, 0
    covered, n = coverage(read_vtt(path))
    return covered >= expected - 2 and n >= expected - 2, covered, n


def run_sync(cmd, **kw):
    if not cmd:
        return
    full = cmd.format(**{k: shlex.quote(str(v)) for k, v in kw.items()})
    try:
        r = subprocess.run(full, shell=True, capture_output=True, text=True, timeout=900)
        if r.returncode:
            print(f"  sync failed ({r.returncode}): {r.stderr.strip()[:300]}", flush=True)
    except Exception as e:
        print(f"  sync failed: {e}", flush=True)


def main(args):
    if args.config not in CONFIGS and not args.roster_style:
        raise SystemExit(f"--config {args.config}: not one of {list(CONFIGS)} (or give --roster_style)")
    style = args.roster_style or CONFIGS.get(args.config)
    style = None if style == "none" else style
    cfg_dir = os.path.join(args.out_root, args.config)
    work_dir = os.path.join(cfg_dir, "_work", f"shard{args.shard_id}")
    os.makedirs(work_dir, exist_ok=True)
    jobs, n_games = jobs_of(args)
    done = read_manifests(cfg_dir)
    labels_root = args.labels_root or args.video_root
    duration_cap = args.duration if args.duration > 0 else 6000.0
    todo = []
    for j in jobs:
        final = os.path.join(cfg_dir, rel_vtt(j, args.quality))
        j["final"] = final
        prev = done.get((j["game"], j["half"]))
        if prev and not args.overwrite and (prev["status"] == "no_roster" or os.path.exists(final)):
            continue
        todo.append(j)
    print(f"config {args.config} (roster: {style or 'none'}) | {n_games} games, {len(jobs)} halves in shard "
          f"{args.shard_id}/{args.num_shards} | done {len(jobs) - len(todo)} | to run {len(todo)}", flush=True)
    if args.dry_run:
        for j in todo[:30]:
            print(f"[dry] {j['video']} -> {j['final']}")
        return
    if not todo:
        return
    backend = (FakeBackend(args.fake_speed, args.fake_crash_after) if args.backend == "fake"
               else SoccerNarrateBackend(args.sn_repo, args.model_path))
    gpu, host, version = backend.gpu(), socket.gethostname(), code_version()
    manifest = os.path.join(cfg_dir, f"manifest_shard{args.shard_id}.jsonl")
    t_start, video_done = time.time(), 0.0
    for k, j in enumerate(todo, 1):
        previous, n_tok = "", 0
        if style:
            pk = R.pre_kickoff(R.load_caption(os.path.join(labels_root, j["game"])))
            if pk is None:
                print(f"[{k}/{len(todo)}] skip {j['game']} half {j['half']}: no Labels-caption.json (no roster)")
                with open(manifest, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"game": j["game"], "half": j["half"], "config": args.config,
                                        "status": "no_roster"}) + "\n")
                continue
            previous = R.roster_text(pk, style, with_subs=not args.no_subs)
            R.leak_check(previous)
            n_tok = backend.count_tokens(previous)
            if n_tok > args.max_roster_tokens:
                print(f"  WARNING: roster {n_tok} tokens > {args.max_roster_tokens}: part of it may leave the 512-token "
                      f"sink. Try --no_subs or --roster_style list", flush=True)
        vsec = video_seconds(j["video"])
        expected = min(duration_cap, vsec) if vsec else duration_cap
        seed = stable_int(f"{args.seed}|{j['game']}|{j['half']}") % (2 ** 31)
        query = pick_query(args.query_seed, j["game"], j["half"])
        work = os.path.join(work_dir, rel_vtt(j, args.quality))
        os.makedirs(os.path.dirname(work), exist_ok=True)
        if os.path.exists(work):
            os.remove(work)
        print(f"[{k}/{len(todo)}] {j['game']} half {j['half']} ({expected / 60:.1f} min, query '{query}'"
              f"{f', roster {n_tok} tokens' if style else ''})", flush=True)
        t0, status, err = time.time(), "done", ""
        try:
            backend.run(j["video"], work, query, previous, expected, seed)
        except Exception as e:
            status, err = "fail", f"{type(e).__name__}: {e}"
            traceback.print_exc()
        wall = time.time() - t0
        ok, covered, n = is_complete(work, expected)
        if status == "done" and not ok:
            status, err = "incomplete", f"covers {covered:.0f} s of {expected:.0f} s ({n} cues)"
        infer = [c["infer"] for c in (read_vtt(work) if os.path.exists(work) else []) if c["infer"] is not None]
        rec = {"game": j["game"], "half": j["half"], "config": args.config, "status": status, "error": err,
               "video_s": round(vsec or 0, 1), "expected_s": round(expected, 1), "covered_s": round(covered, 1),
               "cues": n, "wall_s": round(wall, 1), "rtf": round(wall / max(covered, 1), 3),
               "infer_p50": round(statistics.median(infer), 3) if infer else None,
               "infer_p95": round(sorted(infer)[int(0.95 * (len(infer) - 1))], 3) if infer else None,
               "roster_style": style, "roster_tokens": n_tok, "query": query, "seed": seed, "gpu": gpu, "host": host,
               "code": version, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        if status == "done":
            os.makedirs(os.path.dirname(j["final"]), exist_ok=True)
            os.replace(work, j["final"])  # atomic: the final name only ever holds a complete half
            video_done += covered
        with open(manifest, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        left = len(todo) - k
        speed = video_done / max(time.time() - t_start, 1)
        print(f"  -> {status} {err} | {covered:.0f} s in {wall:.0f} s (RTF {rec['rtf']}, step p50 {rec['infer_p50']} s)"
              f" | ~{left * expected / max(speed, 1e-6) / 3600:.1f} h left in this shard", flush=True)
        if status == "done":
            run_sync(args.sync, final=j["final"], rel=rel_vtt(j, args.quality), config=args.config,
                     config_dir=cfg_dir, manifest=manifest)


if __name__ == "__main__":
    p = ArgumentParser(description="Yes flow batch runner (SoccerNarrate-7B), resumable")
    p.add_argument("--video_root", required=True, help="<league>/<season>/<match>/{1,2}_720p.mkv")
    p.add_argument("--labels_root", default=None, help="folder tree with Labels-caption.json (default: --video_root)")
    p.add_argument("--games", default="eval", help="eval (45) | train (392) | all | text file, one game per line")
    p.add_argument("--subset", type=int, default=0, help="only this many games (fixed seed, leagues mixed)")
    p.add_argument("--subset_seed", type=int, default=0)
    p.add_argument("--halves", type=int, nargs="+", default=[1, 2])
    p.add_argument("--quality", default="720p")
    p.add_argument("--config", default="r0", help="r0 | c1 | c1_num | c1_list (output folder name)")
    p.add_argument("--roster_style", default=None, help="override: none | spoken | spoken_num | list")
    p.add_argument("--no_subs", action="store_true", help="roster without the substitutes (shorter)")
    p.add_argument("--max_roster_tokens", type=int, default=480)
    p.add_argument("--out_root", required=True)
    p.add_argument("--duration", type=float, default=0, help="seconds per half (0 = whole half, as the benchmark)")
    p.add_argument("--seed", type=int, default=42, help="sampling seed base (same per half in every config)")
    p.add_argument("--query_seed", type=int, default=42, help="prompt choice, as baseline_infer.py")
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--sync", default="", help="shell command after each half; fields {final} {rel} {config} "
                                               "{config_dir} {manifest}")
    p.add_argument("--backend", choices=["sn", "fake"], default="sn")
    p.add_argument("--sn_repo", default="/opt/SoccerNarrate", help="clone of github.com/MCG-NJU/SoccerNarrate")
    p.add_argument("--model_path", default="JiaZihan1/SoccerNarrate-7B")
    p.add_argument("--fake_speed", type=float, default=0.0, help="fake backend: seconds of sleep per video second")
    p.add_argument("--fake_crash_after", type=int, default=0, help="fake backend: exit after this many video seconds")
    main(p.parse_args())
