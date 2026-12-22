"""(v8.57) Scores and speed of ONE half of a local run, also while the match is still running.

What it measures
  1. metrics against the labels of the game (evaluation/eval_sn_match.py, unchanged, on a trimmed copy):
     recall / precision / latency of the YES events heard, goal lines, speech share, longest silence, late lines,
     NO lines true / wrong / leak, YES names. --duration N: only the first N s of each half (labels, .vtt, clips,
     NO pool and the end of the half are all cut at N s), so a half still running is not scored as "missed" /
     "silent" after the part already made.
  2. speed of each model, from what the run wrote:
       SoccerNarrate-7B   <yes_dir>/timing.json (pipeline/yes_run.py): compute s per video s, GPU; load time from
                          yes_run.log
       Qwen3-4B (vLLM)    local_report.json / no_local.log: answers, s per answer; vLLM start time from the run log
       Qwen3-TTS          local_report.json / video/tts.log / run log: load time, clips made, x real time
     A model that did not run (clips all from the cache, NO pool reused) is "not measured" and can be measured
     again on the lines of this half:
       --bench_tts N      Qwen3-TTS speaks the first N lines of the half (new wav files in the eval folder, the
                          cache of the run is not touched)
       --bench_llm N      Qwen3-4B answers N requests (the system prompt of the NO flow, one fact of the pool per
                          request) on the vLLM server --llm_url; --vllm_python starts it when nothing answers there

The labels are read here only (as in evaluation/eval_sn_match.py); their trimmed copy is in a temporary folder that is
deleted at the end, never in the output folder (which is copied to Drive).

usage (repo root; Colab: notebook cell 8, env /content/envs/local-main)
    python -m no_flow_local.eval_half --out "<out>/<game>" --metadata "<meta>/<game>" \
        --labels_dir "<SoccerNet game folder>" --yes_dir "<folder with 1_720p.vtt + timing.json>" --halves 1 \
        [--duration 600] [--bench_tts 40] [--bench_llm 20 --vllm_python <env>/bin/python]
    -> <out>/eval_h1[_600s]/KET_QUA.md (speed + scores), BAO_CAO.md, speed.json, and the csv of eval_sn_match
"""
import glob
import json
import os
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from argparse import ArgumentParser

from no_flow_local import VERSION
from no_flow_local.llm_local import DEFAULT_MODEL as LLM_MODEL, DEFAULT_URL, server_models, wait_server
from no_flow_local.tts_qwen import DEFAULT_MODEL as TTS_MODEL


def log(msg):
    print(f"[{VERSION} eval_half] {msg}", flush=True)


def jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def jdump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


def read(path):
    return open(path, encoding="utf-8", errors="replace").read() if path and os.path.exists(path) else ""


def keep(half, t, halves, duration):
    """a thing of `half` at `t` s of video is scored"""
    return half in halves and (not duration or t < duration)


# ------------------------------------------------------------------ 1. the trimmed copy, then eval_sn_match

def trim_vtt(src, dst, duration):
    """copy of a .vtt with only the cues that start before `duration` s (0 = all)"""
    text = read(src)
    if not duration:
        open(dst, "w", encoding="utf-8").write(text)
        return
    blocks, out = re.split(r"\n\s*\n", text.replace("\r\n", "\n")), []
    for b in blocks:
        m = re.search(r"(\d+):(\d\d):(\d\d)[.,](\d+)\s*-->", b) or re.search(r"(?<!\d)()(\d+):(\d\d)[.,](\d+)\s*-->", b)
        if not m:
            out.append(b)  # WEBVTT header, notes
            continue
        h = int(m.group(1) or 0)
        start = h * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        if start < duration:
            out.append(b)
    open(dst, "w", encoding="utf-8").write("\n\n".join(out).strip() + "\n")


def trim_labels(labels_dir, dst, halves, duration):
    """Labels-v2.json + Labels-caption.json with only the annotations of the scored part (the other halves untouched)"""
    for name in ("Labels-v2.json", "Labels-caption.json"):
        data = jload(os.path.join(labels_dir, name))
        anns = []
        for x in data.get("annotations", []):
            m = re.match(r"\s*(\d)", x.get("gameTime", ""))
            h, t = (int(m.group(1)) if m else 0), int(x.get("position", 0) or 0) / 1000.0
            if h not in halves or not duration or t < duration:
                anns.append(x)
        data["annotations"] = anns
        jdump(data, os.path.join(dst, name))


def stage(a, game, work):
    """the run folder as evaluation/eval_sn_match.py reads it, cut at --duration. -> notes on what was rebuilt"""
    notes = []
    tl_p = os.path.join(a.out, "timeline", "commentary_timeline.json")
    au_p = os.path.join(a.out, "video", "audio_timeline.json")
    for p, what in ((tl_p, "the schedule"), (au_p, "the clips heard (made when the voice of the half is finished)")):
        if not os.path.exists(p):
            raise SystemExit(f"no {p} ({what}): the half is not voiced yet")
    for d in ("yes", "video", "timeline", os.path.join("no", game)):
        os.makedirs(os.path.join(work, d), exist_ok=True)

    tl = jload(tl_p)
    lens = list(tl.get("half_lengths") or [0, 0])
    for h in a.halves:
        if a.duration and h <= len(lens):
            lens[h - 1] = min(lens[h - 1] or a.duration, a.duration)
    tl["half_lengths"] = lens
    tl["comments"] = [c for c in tl["comments"] if c["half"] not in a.halves or keep(c["half"], c["second"],
                                                                                         a.halves, a.duration)]
    jdump(tl, os.path.join(work, "timeline", "commentary_timeline.json"))

    au = jload(au_p)
    clips = [c for c in au["clips"] if keep(c["half"], c["start"], a.halves, a.duration)]
    if a.duration:  # a clip running over the end: cut at the end (the silence after it is not counted)
        clips = [dict(c, end=min(c["end"], a.duration), duration=round(min(c["end"], a.duration) - c["start"], 2))
                 for c in clips]
    if not clips:
        raise SystemExit(f"no clip of halves {a.halves} in {au_p}")
    au["clips"] = clips
    jdump(au, os.path.join(work, "video", "audio_timeline.json"))
    last = max(c["end"] for c in clips)
    if a.duration and last < a.duration - 60:
        notes.append(f"clip cuối kết thúc ở phút {last / 60:.1f}, trước mốc --duration {a.duration / 60:.1f} phút: "
                     f"phần sau bị tính là im lặng / bỏ sót")

    pool_p = os.path.join(a.out, "no", game, "commentary_timeline.json")
    if os.path.exists(pool_p):
        pool = jload(pool_p)
        pool["comments"] = [c for c in pool["comments"] if keep(c["half"], c["second"], a.halves, a.duration)]
        jdump(pool, os.path.join(work, "no", game, "commentary_timeline.json"))
    else:
        notes.append(f"không có kho câu NO ({pool_p}): không lần ra fact nguồn của câu NO, mục 4 (NO đúng/sai) "
                     f"không dùng được")

    for h in a.halves:
        vtt = os.path.join(a.yes_dir, f"{h}_720p.vtt")
        if not os.path.exists(vtt):
            raise SystemExit(f"no {vtt}: the .vtt of SoccerNarrate for half {h} (--yes_dir)")
        trim_vtt(vtt, os.path.join(work, "yes", f"{h}_720p.vtt"), a.duration)
        ev = os.path.join(a.out, "yes", f"{h}_events.json")
        if os.path.exists(ev):
            shutil.copy(ev, os.path.join(work, "yes", f"{h}_events.json"))
        else:  # the event types of each YES line, as the schedule has them
            lines = [{"text": c["text"], "types": c["types"], "new_types": c["types"], "event_t": c["second"]}
                     for c in tl["comments"] if c["half"] == h and c["flow"] == "yes" and c.get("kind") != "bg"]
            jdump({"stats": {}, "lines": lines}, os.path.join(work, "yes", f"{h}_events.json"))
            notes.append(f"không có yes/{h}_events.json: loại sự kiện lấy từ lịch đọc (timeline)")

    rep = os.path.join(a.out, "report.json")
    if os.path.exists(rep):
        shutil.copy(rep, os.path.join(work, "report.json"))
    else:
        bg = {str(h): {"background": {"keep": sum(1 for c in tl["comments"] if c["half"] == h and c.get("kind") == "bg"),
                                      "replace": 0, "short": 0}} for h in a.halves}
        jdump({"version": VERSION, "halves": bg}, os.path.join(work, "report.json"))
        notes.append("không có report.json: BG KEEP đếm từ lịch đọc, REPLACE / SHORT không biết")
    for name in ("run.log", "colab_run.log"):
        if os.path.exists(os.path.join(a.out, name)):
            shutil.copy(os.path.join(a.out, name), os.path.join(work, "run.log"))
            break
    return notes


def score(a, game, out):
    from evaluation import eval_sn_match as EV
    tmp = tempfile.mkdtemp(prefix="eval_half_")
    try:
        work, labels = os.path.join(tmp, game), os.path.join(tmp, "labels")
        os.makedirs(labels)
        notes = stage(a, game, work)
        trim_labels(a.labels_dir, labels, a.halves, a.duration)
        EV.main(EV.parser().parse_args(["--metadata", a.metadata, "--labels_dir", labels, "--fill", work,
                                        "--label", a.label, "--halves", *map(str, a.halves), "--out", out]))
        return notes
    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # the trimmed labels go with it


# ------------------------------------------------------------------ 2. speed of each model

def run_logs(a):
    paths = [os.path.join(a.out, n) for n in ("run.log", "colab_run.log", "no_local.log")] + list(a.log or [])
    return "\n".join(read(p) for p in paths)


def vtt_infer_times(path, duration):
    """'Infer Time: 0.362s' of each cue of a SoccerNarrate .vtt starting before `duration` s (0 = all) -> [s]"""
    out = []
    for b in re.split(r"\n\s*\n", read(path).replace("\r\n", "\n")):
        m = re.search(r"(\d+):(\d\d):(\d\d)[.,]\d+\s*-->", b)
        t = re.search(r"Infer Time:\s*([\d.]+)\s*s", b)
        if m and t and (not duration or int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) < duration):
            out.append(float(t.group(1)))
    return out


def speed(a):
    """-> {model: {...}} from the files of the run"""
    rep = jload(os.path.join(a.out, "local_report.json")) if os.path.exists(os.path.join(a.out, "local_report.json")) \
        else {}
    logs = run_logs(a)
    res = {"run_minutes": rep.get("minutes"), "gpu": rep.get("gpu")}

    # SoccerNarrate-7B
    y = {"model": "SoccerNarrate-7B", "halves": {}}
    tp = os.path.join(a.yes_dir, "timing.json")
    if os.path.exists(tp):
        for h, t in jload(tp).items():
            if int(h) in a.halves:
                y["halves"][h] = {k: t.get(k) for k in ("video_s", "compute_s", "s_per_video_s", "gpu", "resumed_at")}
                if t.get("compute_s"):
                    y["halves"][h]["x_real_time"] = round(t["video_s"] / t["compute_s"], 2)
    m = re.search(r"model \S+ loaded in (\d+) s", read(os.path.join(a.yes_dir, "yes_run.log")) + logs)
    y["load_s"] = int(m.group(1)) if m else None
    for h in a.halves:  # each cue of the .vtt (one per video second) has the time SoccerNarrate took for it
        inf = vtt_infer_times(os.path.join(a.yes_dir, f"{h}_720p.vtt"), a.duration)
        if inf:
            inf.sort()
            y["halves"].setdefault(str(h), {}).update({
                "infer_cues": len(inf), "infer_s_p50": round(inf[len(inf) // 2], 3),
                "infer_s_p90": round(inf[int(len(inf) * 0.9)], 3), "infer_s_max": round(inf[-1], 3),
                "infer_s_mean": round(sum(inf) / len(inf), 3), "infer_s_total": round(sum(inf), 1)})
    if not any("video_s" in t for t in y["halves"].values()):
        y["note"] = (f"không có {tp} (pipeline/yes_run.py ghi): thời gian chạy cả hiệp chỉ ước từ Infer Time; "
                     f"đưa --yes_dir là thư mục .vtt của lần chạy")
    res["yes"] = y

    # Qwen3-4B
    L = dict(rep.get("llm") or {})
    L.setdefault("model", LLM_MODEL)
    r = re.findall(r"local LLM: (\d+) answers, ([\d.]+) s each", logs)
    if r and not L.get("s_per_answer"):
        L["answers"], L["s_per_answer"] = int(r[-1][0]), float(r[-1][1])
    r = re.findall(r"LLM: \S+ ready at \S+ after (\d+) s", logs)
    L["server_start_s"] = int(r[-1]) if r else None
    if L.get("reused_pool") or "pool already made" in logs:
        L["note"] = "kho câu NO dùng lại từ lần chạy trước: lần này không đo (dùng --bench_llm N)"
    elif not L.get("s_per_answer"):
        L["note"] = "không có số đo LLM trong local_report.json / no_local.log (dùng --bench_llm N)"
    res["llm"] = L

    # Qwen3-TTS
    v = dict(rep.get("voice") or {})
    v.setdefault("model", TTS_MODEL)
    tlog = read(os.path.join(a.out, "video", "tts.log"))
    m = re.search(r"(\d+) clips \((\d+) from cache\)", tlog)
    if m:
        v["clips_in_timeline"], v["from_cache"] = int(m.group(1)), int(m.group(2))
    r = re.findall(r"Qwen3-TTS \S+ loaded in (\d+) s", logs)
    if r and not v.get("load_s"):
        v["load_s"] = int(r[-1])
    r = re.findall(r"voice: ([\d.]+) words/s of speech .*x([\d.]+) real time", logs)
    if r and not v.get("x_real_time"):
        v["words_per_s"], v["x_real_time"] = float(r[-1][0]), float(r[-1][1])
    m = re.search(r"measured speech rate.*?: (.+?)\s+->", tlog)
    v["measured_rate"] = m.group(1).strip() if m else None
    if not v.get("clips_made") and not v.get("x_real_time"):
        v["note"] = "mọi clip lấy từ cache: lần chạy này không đo giọng (dùng --bench_tts N)"
    res["tts"] = v
    return res


def half_lines(a):
    """the lines of the scored part of the half, in time order (the schedule the voice read)"""
    tl = jload(os.path.join(a.out, "timeline", "commentary_timeline.json"))
    return sorted((c for c in tl["comments"] if c.get("text") and keep(c["half"], c["second"], a.halves, a.duration)),
                  key=lambda c: (c["half"], c["second"]))


def bench_tts(a, out):
    """Qwen3-TTS speaks the first --bench_tts lines of the half again (no cache), batches of --tts_batch"""
    from api.gemini_client import save_wav
    from no_flow_local.tts_qwen import make_engine
    from voice import tts_v2 as T
    T.set_openai_style(type("A", (), {"openai_style": "epic"})())
    lines = half_lines(a)[:a.bench_tts]
    items = [{"text": T.spoken_text(T.neutral_caption(c["text"]) if "[" in c["text"] else c["text"]),
              "speaker": a.voice, "instruct": T.OPENAI_STYLE[T.style_key(c)]} for c in lines]
    d = os.path.join(out, "bench_tts")
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    tts = make_engine(a.local_tts, model=a.tts_model_id, use_instruct=True, wps=2.6)
    load = time.time() - t0
    words, speech, batches, t1 = 0, 0.0, [], time.time()
    for i in range(0, len(items), a.tts_batch):
        b, tb = items[i:i + a.tts_batch], time.time()
        for j, (x, (pcm, rate)) in enumerate(zip(b, tts.speak(b)), i):
            save_wav(os.path.join(d, f"{j + 1:03d}.wav"), pcm, rate)
            words, speech = words + len(x["text"].split()), speech + len(pcm) / 2 / rate
        batches.append(time.time() - tb)
    wall = time.time() - t1
    r = {"backend": a.local_tts, "lines": len(items), "batch": a.tts_batch, "load_s": round(load, 1),
         "wall_s": round(wall, 1), "speech_s": round(speech, 1), "x_real_time": round(speech / wall, 2) if wall else None,
         "words_per_s": round(words / speech, 2) if speech else None,
         "s_per_batch_p50": round(sorted(batches)[len(batches) // 2], 2) if batches else None,
         "first_batch_s": round(batches[0], 2) if batches else None, "wav": d}
    log(f"bench TTS: {r}")
    return r


def chat(url, model, system, user, seed):
    body = {"model": model, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": 200, "seed": seed,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 method="POST", headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode())
    return time.time() - t0, data.get("usage") or {}


def bench_llm(a, game, out):
    """--bench_llm requests to Qwen3-4B with the system prompt of the NO flow, one fact of the pool each"""
    from commentary import no_flow_v2 as NF
    system = NF.SYSTEM_PROMPT.format(language="English") + NF.LIVE_RULES
    pool_p = os.path.join(a.out, "no", game, "commentary_timeline.json")
    pool = [c for c in jload(pool_p)["comments"] if c.get("flow") == "no"] if os.path.exists(pool_p) else []
    facts = [c.get("fact") or c.get("full_text") or c["text"] for c in pool if keep(c["half"], c["second"], a.halves,
                                                                                    a.duration)]
    facts = facts or [c["text"] for c in half_lines(a) if c["flow"] == "no"]
    if not facts:
        raise SystemExit("--bench_llm: no NO line in this half to ask about")
    facts = (facts * (a.bench_llm // len(facts) + 1))[:a.bench_llm]
    server, started = None, None
    try:
        if server_models(a.llm_url) is None:
            if not a.vllm_python:
                raise SystemExit(f"--bench_llm: nothing answers at {a.llm_url}; give --vllm_python to start vLLM")
            from argparse import Namespace
            from no_flow_local import run_fill_local as RF
            server = RF.start_vllm(Namespace(llm_url=a.llm_url, vllm_python=a.vllm_python, llm_model=a.llm_model,
                                             llm_seed=0, vllm_args=a.vllm_args, out=out))
            started = round(wait_server(a.llm_url, a.llm_model, timeout=1800, proc=server), 1)
        chat(a.llm_url, a.llm_model, system, "PHASE: first half\nFACT: warm-up.\nYOUR LINE:", 0)  # not timed
        lat, toks = [], 0
        for i, f in enumerate(facts):
            s, u = chat(a.llm_url, a.llm_model, system, f"PHASE: first half\nFACT: {f}\nYOUR LINE:", i)
            lat.append(s)
            toks += u.get("completion_tokens", 0)
    finally:
        if server is not None:
            from no_flow_local import run_fill_local as RF
            RF.stop_vllm(server)
    lat.sort()
    r = {"model": a.llm_model, "requests": len(lat), "server_start_s": started,
         "s_per_answer_p50": round(lat[len(lat) // 2], 2), "s_per_answer_p90": round(lat[int(len(lat) * 0.9)], 2),
         "s_per_answer_mean": round(sum(lat) / len(lat), 2),
         "tokens_per_s": round(toks / sum(lat), 1) if toks else None,
         "note": "gửi lần lượt từng yêu cầu: system prompt của luồng NO + một fact của kho câu (lúc chạy thật message dài hơn)"}
    log(f"bench LLM: {r}")
    return r


# ------------------------------------------------------------------ report

def fmt(x, unit=""):
    return "-" if x is None else f"{x}{unit}"


def speed_md(s, half_s):
    y, L, v = s["yes"], s["llm"], s["tts"]
    rows = []
    for h, t in sorted(y["halves"].items()):
        inf = (f"mỗi giây video: p50 {t['infer_s_p50']} s, p90 {t['infer_s_p90']} s, max {t['infer_s_max']} s "
               f"({t['infer_cues']} giây, theo 'Infer Time' của .vtt)") if "infer_cues" in t else ""
        if "video_s" in t:
            rows.append(f"| SoccerNarrate-7B (YES) | hiệp {h}: {fmt(t['video_s'])} s video | {fmt(t['compute_s'])} s "
                        f"({fmt(round(t['compute_s'] / 60, 1) if t.get('compute_s') else None)} phút) | "
                        f"{fmt(t['s_per_video_s'])} s tính / 1 s video (x{fmt(t.get('x_real_time'))} thời gian thực)"
                        f"{'; ' + inf if inf else ''} | nạp {fmt(y.get('load_s'), ' s')}; GPU {t.get('gpu') or '-'}"
                        + (f"; chạy tiếp từ {t['resumed_at']}" if t.get("resumed_at") else "") + " |")
        elif inf:
            x = round(1 / t["infer_s_mean"], 2) if t["infer_s_mean"] else None
            rows.append(f"| SoccerNarrate-7B (YES) | hiệp {h}: {t['infer_cues']} s video | {t['infer_s_total']} s "
                        f"suy luận ({round(t['infer_s_total'] / 60, 1)} phút, chưa tính đọc video) | {inf}; "
                        f"trung bình {t['infer_s_mean']} s → x{fmt(x)} thời gian thực | "
                        f"{y.get('note', '')} |")
    if not y["halves"]:
        rows.append(f"| SoccerNarrate-7B (YES) | - | - | - | {y.get('note', '')} |")
    rows.append(f"| {L.get('model')} (NO) | {fmt(L.get('answers'))} câu trả lời, {fmt(L.get('lines'))} câu NO "
                f"({fmt(L.get('by_llm'))} do LLM viết) | {fmt(L.get('minutes'), ' phút')} (cả bật/tắt server) | "
                f"{fmt(L.get('s_per_answer'), ' s')} / câu trả lời | bật vLLM {fmt(L.get('server_start_s'), ' s')}"
                + (f"; {L['note']}" if L.get("note") else "") + " |")
    rows.append(f"| {v.get('model')} (giọng) | {fmt(v.get('clips_made'))} clip mới"
                + (f" / {v['clips_in_timeline']} clip ({v['from_cache']} từ cache)" if "from_cache" in v else "")
                + f" | {fmt(v.get('minutes'), ' phút')} | x{fmt(v.get('x_real_time'))} thời gian thực, "
                f"{fmt(v.get('words_per_s'))} từ/giây | nạp {fmt(v.get('load_s'), ' s')}; tốc độ đọc đo trên clip: "
                f"{v.get('measured_rate') or '-'}" + (f"; {v['note']}" if v.get("note") else "") + " |")
    md = ["## Tốc độ từng model", "",
          f"- GPU: {s.get('gpu') or '-'}; tổng thời gian lần chạy NO + giọng + video: {fmt(s.get('run_minutes'), ' phút')}",
          f"- Độ dài phần được đo: {half_s / 60:.1f} phút video. Muốn chạy live, mỗi model phải nhanh hơn thời gian "
          f"thực (x > 1) khi chạy cùng lúc trên một GPU; hiện các model chạy lần lượt.", "",
          "| Model | Việc đã làm | Thời gian | Tốc độ | Ghi chú |", "|---|---|---|---|---|", *rows]
    b = s.get("bench_tts")
    if b:
        md += ["", f"- **Đo lại Qwen3-TTS** ({b['backend']}, {b['lines']} câu đầu hiệp, lô {b['batch']}): nạp "
                   f"{b['load_s']} s; {b['speech_s']} s lời nói trong {b['wall_s']} s → **x{b['x_real_time']} thời gian "
                   f"thực**, {b['words_per_s']} từ/giây; lô đầu {b['first_batch_s']} s, lô p50 {b['s_per_batch_p50']} s. "
                   f"File wav: `{b['wav']}`"]
    b = s.get("bench_llm")
    if b:
        md += ["", f"- **Đo lại {b['model']}** ({b['requests']} yêu cầu, lần lượt): p50 {b['s_per_answer_p50']} s, "
                   f"p90 {b['s_per_answer_p90']} s, trung bình {b['s_per_answer_mean']} s / câu, "
                   f"{fmt(b['tokens_per_s'])} token/s; bật vLLM {fmt(b['server_start_s'], ' s')}. {b['note']}"]
    return md


def run_version(out):
    """(v8.58) the version that made the run (not the version of this scorer): local_report.json, else the log of the
    run ([local-v8.56] ...). report.json is not used: it has the version of the old pipeline (v8.50)."""
    p = os.path.join(out, "local_report.json")
    if os.path.exists(p) and jload(p).get("version"):
        return jload(p)["version"]
    for name in ("colab_run.log", "run.log", "no_local.log"):
        m = re.findall(r"\[(local-v[\d.]+)\]", read(os.path.join(out, name)))
        if m:
            return m[-1]
    return None


def parser():
    p = ArgumentParser(description="Scores (labels) and model speed of one half of a local run, also unfinished")
    p.add_argument("--out", required=True, help="output folder of the run (<out>/<game>): timeline/, video/, no/")
    p.add_argument("--metadata", required=True, help="pre-kickoff folder of the game")
    p.add_argument("--labels_dir", default=None, help="SoccerNet game folder with Labels-v2.json + "
                                                      "Labels-caption.json (needed unless --no_score)")
    p.add_argument("--yes_dir", default=None, help="folder with <half>_720p.vtt (+ timing.json, yes_run.log); "
                                                   "default <out>/yes")
    p.add_argument("--halves", type=int, nargs="+", default=[1])
    p.add_argument("--duration", type=float, default=0, help="only the first N s of each half (0 = the whole half)")
    p.add_argument("--label", default=None, help="name of the run in the report; default: the version the run wrote "
                                                "(local_report.json, else its log)")
    p.add_argument("--eval_dir", default=None, help="default <out>/eval_h<halves>[_<N>s]")
    p.add_argument("--log", nargs="*", default=[], help="more log files of the run to read timings from")
    p.add_argument("--no_score", action="store_true", help="speed only (no labels needed)")
    p.add_argument("--bench_tts", type=int, default=0, help="time Qwen3-TTS again on the first N lines (0 = no)")
    p.add_argument("--tts_batch", type=int, default=8)
    p.add_argument("--voice", default="Ryan")
    p.add_argument("--local_tts", default="qwen", choices=["qwen", "fake"])
    p.add_argument("--tts_model_id", default=TTS_MODEL)
    p.add_argument("--bench_llm", type=int, default=0, help="time Qwen3-4B again on N requests (0 = no)")
    p.add_argument("--llm_model", default=LLM_MODEL)
    p.add_argument("--llm_url", default=DEFAULT_URL)
    p.add_argument("--vllm_python", default=None, help="python of the vLLM env: start the server if none answers")
    p.add_argument("--vllm_args", default="--gpu-memory-utilization 0.80 --max-model-len 8192")
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    if not a.no_score and not a.labels_dir:
        raise SystemExit("--labels_dir is needed for the scores (or --no_score: speed only)")
    a.out = os.path.normpath(a.out)
    a.label = a.label or run_version(a.out) or "phiên bản lần chạy chưa rõ"
    a.yes_dir = a.yes_dir or os.path.join(a.out, "yes")
    game = os.path.basename(os.path.normpath(a.metadata))
    tag = "h" + "".join(map(str, a.halves)) + (f"_{int(a.duration)}s" if a.duration else "")
    out = a.eval_dir or os.path.join(a.out, f"eval_{tag}")
    os.makedirs(out, exist_ok=True)

    notes = []
    if not a.no_score:
        log(f"scores against the labels, halves {a.halves}" + (f", first {a.duration:.0f} s" if a.duration else ""))
        notes = score(a, game, out)
    s = speed(a)
    if a.bench_tts:
        s["bench_tts"] = bench_tts(a, out)
    if a.bench_llm:
        s["bench_llm"] = bench_llm(a, game, out)
    jdump(s, os.path.join(out, "speed.json"))

    tl = jload(os.path.join(a.out, "timeline", "commentary_timeline.json"))
    lens = tl.get("half_lengths") or [0, 0]
    half_s = sum(min(lens[h - 1], a.duration) if a.duration else lens[h - 1] for h in a.halves if h <= len(lens))
    md = [f"# Kết quả hiệp {', '.join(map(str, a.halves))}" + (f" ({a.duration / 60:.0f} phút đầu)" if a.duration else "")
          + f": {game} ({a.label})", "",
          f"- Phiên bản lần chạy được chấm: **{a.label}**; công cụ chấm: `no_flow_local.eval_half` {VERSION}.",
          f"- Lần chạy: `{a.out}`; chữ SoccerNarrate: `{a.yes_dir}`.",
          "- Phạm vi chấm: chỉ phần đã chạy (nhãn, câu nói, clip và kho câu NO đều cắt ở cùng mốc), nên chạy được cả "
          "khi trận chưa xong." if a.duration else "- Phạm vi chấm: cả hiệp."]
    md += [f"- Lưu ý: {n}" for n in notes] + [""] + speed_md(s, half_s) + [""]
    bao = os.path.join(out, "BAO_CAO.md")
    if os.path.exists(bao) and not a.no_score:
        body = read(bao).split("\n", 1)[1] if read(bao).startswith("#") else read(bao)
        md += ["## Điểm theo nhãn (evaluation/eval_sn_match.py)", "",
               "Cột đáng xem ở mục 3 là cột của lần chạy (câu thật sự phát ra); cột \"SoccerNarrate (.vtt)\" là chữ "
               "của model trước khi lọc / xếp lịch.", "", body.replace("\n## ", "\n### ")]
    with open(os.path.join(out, "KET_QUA.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    log(f"-> {out}: KET_QUA.md, speed.json" + ("" if a.no_score else ", BAO_CAO.md + csv"))
    return out


if __name__ == "__main__":
    main()
