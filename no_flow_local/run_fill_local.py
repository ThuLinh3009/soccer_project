"""(v8.51) The YES + NO "fill" pipeline (pipeline/test_pipeline_fill.py, unchanged) with LOCAL models only:

    YES   SoccerNarrate-7B .vtt of the two halves (already local: scripts/fpt_yes_run.sh / pipeline.yes_run)
    NO    Qwen/Qwen3-4B-Instruct-2507 writes the no-flow pool from the pre-kickoff data (vLLM server started here,
          stopped when the pool is written: the GPU is free again for the voice)
    voice Qwen3-TTS (Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice, voice Ryan) makes every clip in this process
    video voice/tts_v2.py (unchanged) places the clips, speeds up the ones that are too long, mixes the video

How it plugs in without changing the old files (only in this process):
  - pipeline.test_pipeline.run_no  -> local_run_no: the pool is made by no_flow_local/no_local.py (no_flow_v2 with
    the local client) at the same place <out>/no/<game>/commentary_timeline.json (reused when there, as before);
  - pipeline.test_pipeline_fill.make_clips -> local_make_clips: every clip of the cache voice/tts_v2.py reads is made
    by Qwen3-TTS (the same cache file names: tts_v2 then finds them all and calls no API). --tts fake of the old
    pipeline works the same way.

Every option of pipeline/test_pipeline_fill.py works (--halves, --duration, --max_gap, --wps_yes ...), plus the
local ones below. No API key is read.

usage (repo root, the Python env with qwen-tts):
    python -m no_flow_local.run_fill_local --metadata "<meta>/<game>" --yes_vtt_dir "<folder with 1_720p.vtt>" \
        --video_dir "<folder with 1_720p.mkv>" --out "<out>/<game>" --vllm_python "<vllm env>/bin/python" --fill_llm
    test without GPU: --llm_backend external --llm_url <fake server> --local_tts fake
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

from no_flow_local import VERSION
from no_flow_local.llm_local import DEFAULT_MODEL as LLM_MODEL, DEFAULT_URL, server_models, wait_server
from no_flow_local.tts_qwen import DEFAULT_MODEL as TTS_MODEL, make_engine
from pipeline import test_pipeline as TP
from pipeline import test_pipeline_fill as TPF

STATS = {"llm": {}, "tts": {"clips": 0, "words": 0, "speech_s": 0.0, "wall_s": 0.0, "failed": [], "load_s": 0.0}}
_ENGINE = []


def log(msg):
    print(f"[{VERSION}] {msg}", flush=True)


# ------------------------------------------------------------------ NO: the pool with the local LLM

def start_vllm(a):
    """vLLM server of --llm_model on --llm_url (port), in its own process group. -> Popen"""
    port = re.search(r":(\d+)", a.llm_url.split("//", 1)[-1])
    port = port.group(1) if port else "8000"
    vbin = os.path.join(os.path.dirname(a.vllm_python), "vllm")
    cmd = ([vbin, "serve", a.llm_model] if os.path.exists(vbin) else
           [a.vllm_python, "-m", "vllm.entrypoints.openai.api_server", "--model", a.llm_model])
    cmd += ["--host", "127.0.0.1", "--port", port, "--seed", str(a.llm_seed)] + a.vllm_args.split()
    vlog = os.path.join(a.out, "vllm.log")
    log(f"LLM: starting vLLM ({' '.join(cmd[1:3])} ...), log {vlog}; the first start downloads the weights (~8 GB)")
    f = open(vlog, "a", encoding="utf-8")
    return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, "VLLM_LOGGING_LEVEL": "WARNING"})


def stop_vllm(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (AttributeError, ProcessLookupError, PermissionError):
        proc.terminate()
    try:
        proc.wait(90)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (AttributeError, ProcessLookupError, PermissionError):
            proc.kill()
        proc.wait(30)
    if shutil.which("nvidia-smi"):  # wait until the GPU memory of the server is given back
        for _ in range(30):
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout
            if str(proc.pid) not in out.split():
                break
            time.sleep(2)
    log("LLM: vLLM server stopped (GPU free for the voice)")


def follow(proc, path, every=60):
    """Wait for the no-flow process, printing its progress ([i/n] lines) every `every` s."""
    last = 0
    while proc.poll() is None:
        time.sleep(5)
        if time.time() - last >= every:
            last = time.time()
            try:
                lines = [ln for ln in open(path, encoding="utf-8", errors="replace").read().splitlines()
                         if ln.startswith("[") and "/" in ln.split("]")[0]]
            except OSError:
                lines = []
            if lines:
                log(f"  NO flow: {lines[-1][:110]}")
    return proc.returncode


def local_run_no(a, half_lens, out_no):
    """Replaces pipeline.test_pipeline.run_no: the same pool, written by the local LLM."""
    game = os.path.basename(os.path.normpath(a.metadata))
    pool = os.path.join(out_no, game, "commentary_timeline.json")
    rest = ["--metadata", a.metadata, "--half_lengths", ",".join(str(int(x)) for x in half_lens), "--no_events",
            "--live", "--continuous", "--llm", "openrouter", "--openai_model", a.llm_model, "--rpm", "0",
            "--out_dir", out_no, "--fill_reuse", str(a.no_fill_reuse)]
    if "--wps" not in a.no_extra.split():  # (v8.54) the pace of the voice, measured: Ryan 2.17 words/s
        rest += ["--wps", str(a.no_wps)]
    if "--fill_pause" not in a.no_extra.split():  # (v8.55) the pool planned with the pause the voice keeps
        rest += ["--fill_pause", str(a.tts_pause)]
    if a.fill_llm:
        rest += ["--fill_llm"]
    if a.duration and "--llm_end" not in a.no_extra.split():  # (v8.55) the LLM writes only the part that is
        rest += ["--llm_end", f"{int(a.duration) // 60:02d}:{int(a.duration) % 60:02d}"]  # planned; the rest: templates
    if len(a.halves) == 1 and "--llm_half" not in a.no_extra.split():  # (v8.56) one half said: the LLM writes
        rest += ["--llm_half", str(a.halves[0])]                         # that half, the other one: templates
    rest += a.no_extra.split()
    # (v8.56) the pool is used again only if it was made the same way (a 10-min run has templates after 12:00, a
    # one-half run templates in the other half): else it is written again
    made = {"no_args": [x for x in rest if x != out_no], "llm_model": a.llm_model, "old_filler": a.old_filler,
            "version": VERSION}
    mark = os.path.join(out_no, "made_with_fill.json")
    if os.path.exists(pool) and not a.overwrite:
        old = json.load(open(mark, encoding="utf-8")) if os.path.exists(mark) else None
        if old == made:
            log(f"NO flow: pool already made -> {pool}")
            STATS["llm"]["reused_pool"] = True
            return pool
        log(f"NO flow: the pool was made another way ({'no record' if old is None else 'other options'}): written again")
    backend = "hf" if a.llm_backend == "hf" else "vllm"
    cmd = [a.python, "-m", "no_flow_local.no_local", "--llm_backend", backend, "--llm_url", a.llm_url,
           "--llm_seed", str(a.llm_seed)] + (["--old_filler"] if a.old_filler else []) + ["--"] + rest
    server, t0 = None, time.time()
    try:
        if a.llm_backend == "vllm":
            if server_models(a.llm_url) is None:
                server = start_vllm(a)
            waited = wait_server(a.llm_url, a.llm_model, timeout=a.llm_start_timeout, proc=server)
            log(f"LLM: {a.llm_model} ready at {a.llm_url} after {waited:.0f} s")
        elif a.llm_backend == "external":
            wait_server(a.llm_url, a.llm_model, timeout=60)
        nlog = os.path.join(a.out, "no_local.log")
        log(f"NO flow: {a.llm_model} ({a.llm_backend}) writes the pool, log {nlog}")
        with open(nlog, "w", encoding="utf-8") as f:
            proc = subprocess.Popen(cmd, cwd=TP.REPO, stdout=f, stderr=subprocess.STDOUT,
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            code = follow(proc, nlog)
        text = open(nlog, encoding="utf-8", errors="replace").read()
        tail = [ln for ln in text.splitlines() if not ln.startswith("[") or VERSION in ln]
        log("NO flow output:\n" + "\n".join("    " + ln for ln in tail[-14:]))
        if code or not os.path.exists(pool):
            raise SystemExit(f"NO flow failed (exit code {code}): see {nlog}")
        with open(mark, "w", encoding="utf-8") as f:
            json.dump(made, f, indent=1)
        m = re.search(r"(\d+) no-flow lines: (\d+) by the LLM", text)
        s = re.search(r"LLM wrote (\d+) of the (\d+) lines", text)
        r = re.search(r"local LLM: (\d+) answers, ([\d.]+) s each", text)
        STATS["llm"].update({"model": a.llm_model, "backend": a.llm_backend,
                             "lines": int(m.group(1)) if m else None, "by_llm": int(m.group(2)) if m else None,
                             "asked": int(s.group(2)) if s else None, "answers": int(r.group(1)) if r else None,
                             "s_per_answer": float(r.group(2)) if r else None,
                             "minutes": round((time.time() - t0) / 60, 1)})
    finally:
        stop_vllm(server)
    return pool


# ------------------------------------------------------------------ voice: every clip with Qwen3-TTS

def engine(a):
    if not _ENGINE:
        t0 = time.time()
        _ENGINE.append(make_engine(a.local_tts, model=a.tts_model_id, use_instruct=not a.no_instruct,
                                   wps=a.fake_wps))
        STATS["tts"]["load_s"] = round(time.time() - t0, 1)
    return _ENGINE[0]


def local_make_clips(items, a):
    """Replaces pipeline.test_pipeline_fill.make_clips: the same cache files, made by Qwen3-TTS (batches of
    --tts_batch lines of similar length). A line that still fails after one more try alone gets 0.3 s of silence
    (voice/tts_v2.py would otherwise ask an API for it) and is listed in local_report.json. -> failed"""
    from api.gemini_client import save_wav
    todo = list({x["path"]: x for x in items if not os.path.exists(x["path"])}.values())
    log(f"voice: {len(items)} lines, {len(todo)} clips to make, {len(items) - len(todo)} cached")
    if not todo:
        return 0
    tts = engine(a)
    todo.sort(key=lambda x: len(x["say"]))
    st, t0, failed, done = STATS["tts"], time.time(), 0, 0

    def save(x, pcm, rate):
        save_wav(x["path"], pcm, rate)
        st["clips"] += 1
        st["words"] += len(x["say"].split())
        st["speech_s"] += len(pcm) / 2 / rate

    for i in range(0, len(todo), a.tts_batch):
        batch = todo[i:i + a.tts_batch]
        req = [{"text": x["say"], "speaker": x["voice"], "instruct": x["style"]} for x in batch]
        try:
            for x, (pcm, rate) in zip(batch, tts.speak(req)):
                save(x, pcm, rate)
        except SystemExit:
            raise
        except Exception as e:  # the batch failed: each line alone
            log(f"  batch failed ({str(e)[:120]}): one line at a time")
            for x, r in zip(batch, req):
                try:
                    (pcm, rate), = tts.speak([r])
                    save(x, pcm, rate)
                except Exception as e1:
                    failed += 1
                    st["failed"].append({"text": x["say"], "error": str(e1)[:200]})
                    save_wav(x["path"], b"\0\0" * int(0.3 * 24000), 24000)
        done += len(batch)
        if done % (a.tts_batch * 10) < a.tts_batch or done == len(todo):
            el = time.time() - t0
            log(f"  {done}/{len(todo)} clips, {el / 60:.1f} min, ~{el / done * (len(todo) - done) / 60:.0f} min left")
    st["wall_s"] += time.time() - t0
    if st["speech_s"]:
        log(f"voice: {st['words'] / st['speech_s']:.2f} words/s of speech (the schedule assumes --wps_yes "
            f"{a.wps_yes}, --wps_no {a.wps_no}), x{st['speech_s'] / max(st['wall_s'], 1e-6):.1f} real time")
    return failed


# ------------------------------------------------------------------ main

def local_tts_pass(a, timeline_path, video_name, video):
    """(v8.55) pipeline/test_pipeline_fill.tts_pass with shorter silences: the clips are made first (also those of
    the lines planned up to --pull_extra s after the said part, which may be pulled in), the lines are packed on the
    real length of their clips (no_flow_local/repack.py), then placed by voice/tts_v2.py through
    no_flow_local/tts_place.py (--tts_pause s between two lines, no rounding up to the whole second, --tts_spread)"""
    from argparse import Namespace
    from no_flow_local import repack as RP
    from voice import tts_v2 as T
    # (v8.56) a FILL line the schedule cut short for an event ("Ayoze Perez", "Chelsea, based in Fulham, London,") is
    # placed again on the length of its clip below, so it is said whole or not at all: no fragment on its own
    data = json.load(open(timeline_path, encoding="utf-8"))
    whole = 0
    for c in data["comments"]:
        if c.get("flow") == "no" and c.get("cut") and (c.get("code") or "FILL") == "FILL" and c.get("full_text"):
            c["text"], c["cut"], whole = c["full_text"], False, whole + 1
    if whole:
        timeline_path = os.path.join(os.path.dirname(timeline_path), "commentary_timeline_whole.json")
        with open(timeline_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
        log(f"voice: {whole} FILL lines cut short by the schedule are said whole (placed again below)")
    wide = Namespace(**vars(a))
    t1 = T.clock(a.tts_end)
    if t1 is not None and a.pull_extra:
        wide.tts_end = f"{int(t1 + a.pull_extra) // 60:02d}:{int(t1 + a.pull_extra) % 60:02d}"
    items = TPF.voice_lines(timeline_path, wide)
    TPF.make_clips(items, a)
    out_dir = os.path.join(a.out, "video")
    os.makedirs(out_dir, exist_ok=True)
    ends = {h: t1 for h in a.halves} if t1 is not None else None
    placed, stats = RP.repack(timeline_path, os.path.join(out_dir, "placed_timeline.json"), items, a, ends)
    STATS.setdefault("repack", []).append(stats)
    log("voice: lines packed on the real length of their clips: " + " | ".join(
        f"half {h}: {s['moved']} moved, {s['pulled_in']} pulled in, {s['not_said_no_room']} without room"
        for h, s in stats.items()))
    cmd = [a.python, "-m", "no_flow_local.tts_place", "--timeline", placed, "--engine", TPF.api_engine(a),
           "--openai_model", a.tts_model, "--openai_voice_yes", a.voice_yes, "--openai_voice_no", a.voice_no,
           "--out_dir", out_dir, "--openai_style_no", TPF.set_style(a), "--max_late", str(a.max_late),
           "--max_late_fill", str(a.max_late_fill), "--original_volume", str(a.original_volume),
           "--pause", str(a.tts_pause), "--spread", str(a.tts_spread), "--halves", *map(str, a.halves)]
    if video and a.video_dir and video_name:
        cmd += ["--video_dir", a.video_dir, "--video_name", video_name]
    if a.tts_start:
        cmd += ["--start", a.tts_start]
    if a.tts_end:
        cmd += ["--end", a.tts_end]
    log("voice: no_flow_local.tts_place (voice/tts_v2.py) ... " + ("(with video)" if video else "(audio only)"))
    r = subprocess.run(cmd, cwd=TP.REPO, capture_output=True, text=True, encoding="utf-8", errors="replace")
    keep = [ln for ln in r.stdout.splitlines() if not ln.startswith("  ")]
    log("\n".join("  " + ln for ln in keep[-15:]))
    with open(os.path.join(out_dir, "tts.log"), "w", encoding="utf-8") as f:
        f.write(r.stdout + r.stderr)
    if r.returncode:
        log(r.stderr[-3000:])
        raise SystemExit("voice failed (see above, and video/tts.log)")
    return json.load(open(os.path.join(out_dir, "audio_timeline.json"), encoding="utf-8"))


def local_report(a, t_start):
    st = STATS["tts"]
    rep = {"version": VERSION, "game": os.path.basename(os.path.normpath(a.metadata)),
           "llm": STATS["llm"], "voice": {"backend": a.local_tts, "model": a.tts_model_id,
                                          "voices": [a.voice_yes, a.voice_no], "instruct": not a.no_instruct,
                                          "clips_made": st["clips"], "failed": len(st["failed"]),
                                          "failed_lines": st["failed"][:50], "load_s": st["load_s"],
                                          "minutes": round(st["wall_s"] / 60, 1),
                                          "words_per_s": round(st["words"] / st["speech_s"], 2) if st["speech_s"]
                                          else None,
                                          "x_real_time": round(st["speech_s"] / st["wall_s"], 2) if st["wall_s"]
                                          else None},
           "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip() if shutil.which("nvidia-smi") else None,
           "event_fix": STATS.get("event_fix"),
           "minutes": round((time.time() - t_start) / 60, 1)}
    with open(os.path.join(a.out, "local_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    L, v = STATS["llm"], rep["voice"]
    md = [f"# Chạy local ({VERSION}): {rep['game']}", "",
          f"- GPU: {rep['gpu'] or '-'}; tổng thời gian {rep['minutes']} phút",
          f"- NO: `{a.llm_model}` ({a.llm_backend})" + (" — dùng lại pool có sẵn" if L.get("reused_pool") else
          f": {L.get('lines')} câu, LLM viết {L.get('by_llm')} / {L.get('asked')} câu được hỏi, "
          f"{L.get('s_per_answer')} s mỗi câu trả lời, {L.get('minutes')} phút"),
          f"- Giọng: `{v['model']}` ({v['backend']}), giọng {v['voices'][0]} / {v['voices'][1]}, "
          f"lệnh phong cách {'có' if v['instruct'] else 'không'}: {v['clips_made']} clip mới, {v['failed']} lỗi, "
          f"{v['words_per_s']} từ/giây, x{v['x_real_time']} thời gian thực, {v['minutes']} phút",
          f"- Lịch đọc giả định {a.wps_yes} từ/giây (YES), {a.no_wps} từ/giây (kho câu NO); nghỉ {a.tts_pause} s giữa "
          f"hai câu. Nếu tốc độ thật khác nhiều, chạy lại với WPS=<số đo được> (chỉ bước xếp lịch + giọng; clip đã "
          f"làm được dùng lại).",
          "- Sự kiện YES (v8.56): " + (lambda e: f"{e.get('event_lines_dropped', 0)} câu sự kiện bỏ (sự kiện không "
          f"xảy ra lúc đó), {e.get('event_types_removed', 0)} câu bớt loại sự kiện, {e.get('bench_names_in_events', 0)} "
          f"tên cầu thủ dự bị → 'the player', {e.get('bench_background', 0)} câu nền nhắc cầu thủ dự bị → câu NO")(
              STATS.get("event_fix") or {}),
          "- Xếp lại theo độ dài thật của clip (v8.55): " + (" | ".join(
              f"hiệp {h}: {s['moved']} câu dời, {s['pulled_in']} câu kéo vào, {s['not_said_no_room']} câu không còn chỗ"
              for h, s in (STATS.get("repack") or [{}])[-1].items()) or "-"), "",
          "Chấm với nhãn (trên PC hoặc ô cuối của notebook): `python -m evaluation.eval_sn_match --metadata ... "
          f"--labels_dir ... --fill <out> --label {VERSION}`"]
    with open(os.path.join(a.out, "LOCAL.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    log("local report -> " + os.path.join(a.out, "local_report.json") + " and LOCAL.md")


def parser():
    p = TPF.parser()
    p.description = "YES + NO fill pipeline with local models: Qwen3-4B-Instruct-2507 (NO) and Qwen3-TTS (voice)"
    g = p.add_argument_group("local models (v8.51)")
    g.add_argument("--llm_backend", choices=["vllm", "hf", "external"], default="vllm",
                   help="vllm: start a vLLM server (--vllm_python) for the pool, stop it after; hf: transformers in "
                        "the no-flow process; external: a server already running at --llm_url")
    g.add_argument("--llm_model", default=LLM_MODEL)
    g.add_argument("--llm_url", default=DEFAULT_URL)
    g.add_argument("--llm_seed", type=int, default=0)
    g.add_argument("--vllm_python", default=None, help="python of the vLLM env (its own env: vLLM pins torch)")
    g.add_argument("--vllm_args", default="--gpu-memory-utilization 0.85 --max-model-len 8192",
                   help="more options of vllm serve")
    g.add_argument("--llm_start_timeout", type=float, default=1800)
    g.add_argument("--local_tts", choices=["qwen", "fake", "none"], default="qwen")
    g.add_argument("--tts_model_id", default=TTS_MODEL)
    g.add_argument("--tts_batch", type=int, default=8)
    g.add_argument("--no_instruct", action="store_true", help="no speaking style (e.g. the 0.6B model)")
    g.add_argument("--no_fill_reuse", type=float, default=5400,
                   help="(v8.54) NO pool: a FILL fact is said again only this many seconds of match later (90 min: "
                        "once per match while new facts are left; the old 600 repeated small topics every 10 min)")
    g.add_argument("--no_wps", type=float, default=2.1,
                   help="(v8.54) NO pool: words per second of the voice for the schedule (Qwen3-TTS Ryan measured "
                        "2.17; the old 2.6 made lines too long: sped up, up to 10 s late). WPS= overrides it")
    g.add_argument("--tts_pause", type=float, default=0.45,
                   help="(v8.55) s of silence between two lines (voice/tts_v2.py: 0.2 s + up to the next whole "
                        "second + up to 2 s spread: 1.65 s on average in the v8.54 run); also the pause of the NO pool")
    g.add_argument("--tts_spread", type=float, default=0.3,
                   help="(v8.55) at most this many s more per pause when a run of lines ends early (tts_v2: 2.0)")
    g.add_argument("--pull_extra", type=float, default=120,
                   help="(v8.55) with --duration (a part of each half): the schedule is made for --duration + this "
                        "many s, the voice stops at --duration, and the no lines planned after it may be pulled in "
                        "(no silence at the end of the part). Also with --tts_end")
    g.add_argument("--old_filler", action="store_true",
                   help="(v8.54) the old choice of the FILL facts (equal turns of topics: small topics repeat)")
    g.add_argument("--no_fill_llm", dest="fill_llm", action="store_false",
                   help="the FILL lines stay templates (default here: the local LLM writes them too, it costs nothing)")
    # (v8.55) Qwen3-TTS Ryan says 2.08-2.17 words/s; no silence: a no line after 3 s without speech (was 8 s), 0.6 s
    # after the yes flow (was 1 s), the real-audio silences over 2.5 s filled (was 15 s); a fact once per match
    p.set_defaults(voice_yes="Ryan", fill_llm=True, wps_yes=2.1, wps_no=2.1, max_quiet=3.0, gap_after_yes=0.6,
                   max_gap=2.5, gap_wait=0.45, fill_reuse=5400)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    t_start = time.time()
    for d in (a.metadata, a.video_dir, a.yes_vtt_dir):
        for name in ("Labels-v2.json", "Labels-caption.json"):
            if d and os.path.exists(os.path.join(d, name)):
                raise SystemExit(f"STOP: {name} is in {d}: the labels are the answer, the pipeline must not see them "
                                 f"(copy only the videos / metadata / .vtt; score with evaluation.eval_sn_match)")
    if a.llm_backend == "vllm" and not a.vllm_python and server_models(a.llm_url) is None:
        raise SystemExit("--llm_backend vllm needs --vllm_python (the python of the vLLM env), or a server already "
                         f"running at {a.llm_url}")
    a.voice_no = a.voice_no or a.voice_yes
    a.no_llm = f"local {a.llm_model}"
    # the old pipeline's voice path with every clip made here: engine name "openai" only names the cache files
    a.tts = "none" if a.local_tts == "none" else "openai"
    a.tts_model = f"local:{a.local_tts}:{a.tts_model_id}:{'instruct' if not a.no_instruct else 'plain'}"
    if a.duration and a.pull_extra:  # (v8.55) plan past the part that is said, say only the part
        a.tts_end = a.tts_end or f"{int(a.duration) // 60:02d}:{int(a.duration) % 60:02d}"
        a.duration += a.pull_extra
    os.makedirs(a.out, exist_ok=True)
    TP.run_no = local_run_no
    from no_flow_local import event_fix as EF
    EF.install()  # (v8.56) events said only when they happen now; bench players not on the pitch
    TPF.make_clips = local_make_clips
    TPF.tts_pass = local_tts_pass
    log(f"YES {a.yes_vtt_dir} | NO {a.llm_model} ({a.llm_backend}) | voice {a.local_tts} {a.tts_model_id} "
        f"({a.voice_yes}/{a.voice_no}) | out {a.out}")
    try:
        TPF.main(a)
    finally:
        STATS["event_fix"] = {k: (len(v) if isinstance(v, list) else v) for k, v in EF.STATS.items()}
        local_report(a, t_start)
    if EF.STATS["event_lines_dropped"]:
        log("YES: event lines not said as events (the event does not happen now): " + " | ".join(
            f"{int(x['t']) // 60:02d}:{int(x['t']) % 60:02d} {x['text'][:60]}" for x in EF.STATS["event_lines_dropped"][:12]))


if __name__ == "__main__":
    sys.exit(main())
