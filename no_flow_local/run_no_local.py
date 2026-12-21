"""(v8.52, v8.53) The NO flow ALONE with the local models: test it before the whole YES + NO pipeline.

    NO    Qwen/Qwen3-4B-Instruct-2507 (vLLM server started here, stopped after) writes the no-flow commentary of the
          match from the pre-kickoff data only (commentary/no_flow_v2.py --live --continuous --no_events, the same
          pool the YES + NO run uses)
    voice Qwen3-TTS (Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice, voice Ryan) speaks it
    track voice/tts_v2.py (unchanged) places the clips -> one audio track per half, + the video with --video_dir

No SoccerNarrate, no .vtt, no labels: the NO flow does not know what happens on the pitch, so what is checked here is
the text (facts right, English, nothing known only after kick-off), the voice (Qwen3-TTS: clear, speed) and the
timing (silences, lines too late). The same functions as no_flow_local/run_fill_local.py (local_run_no,
local_make_clips): what works here works in the whole run.

usage (repo root, the Python env with qwen-tts; no_flow_local/run_local.sh with NO_ONLY=1 does it all):
    python -m no_flow_local.run_no_local --metadata "<meta>/<game>" --out "<out>/<game>" \
        --vllm_python "<vllm env>/bin/python" [--video_dir "<folder with 1_720p.mkv>"] [--halves 1 --duration 600]
    test without GPU: --llm_backend external --llm_url <fake server> --local_tts fake
-> <out>/no/<game>/commentary_timeline.json + .txt (the text), <out>/video/ (clips, audio of the halves,
   audio_timeline.json, videos), NO_ONLY.md (what to look at), no_only_report.json, LOCAL.md, local_report.json
"""
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter

from no_flow_local import VERSION
from no_flow_local import run_fill_local as RFL
from pipeline import test_pipeline as TP
from pipeline import test_pipeline_fill as TPF

log = RFL.log


def mmss(s):
    s = int(round(s))
    return f"{s // 60:02d}:{s % 60:02d}"


def video_len(path):
    """seconds of a video (ffprobe), None when it cannot be read"""
    if not shutil.which("ffprobe"):
        return None
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


def half_lengths(a, video_name):
    """--half_lengths, else the length of the videos, else (v8.53) <metadata>/half_lengths.txt (the lengths of the
    SoccerNet videos, crawler/soccernet_adapter.py), else 46 min (pipeline/test_pipeline.py HALF_DEFAULT)"""
    if a.half_lengths:
        return [float(x) for x in a.half_lengths.split(",")]
    meta = []
    p = os.path.join(a.metadata, "half_lengths.txt")
    if os.path.exists(p):
        try:
            meta = [float(x) for x in open(p).read().strip().split(",")][:2]
        except ValueError:
            meta = []
    out = []
    for h in (1, 2):
        n = video_name and video_len(os.path.join(a.video_dir, video_name.format(half=h)))
        out.append(n or (meta[h - 1] if len(meta) == 2 else TP.HALF_DEFAULT))
    return out


def pool_stats(pool_path, a, said_lens):
    """what the NO flow wrote, per half, in the part that is spoken"""
    data = json.load(open(pool_path, encoding="utf-8"))
    out = {}
    for h in a.halves:
        end = said_lens[h - 1]
        lines = [c for c in data["comments"] if c["flow"] == "no" and c["half"] == h and c["second"] < end
                 and c.get("text")]
        llm = [c for c in lines if c.get("source") not in (None, "template")]
        talk = sum(c.get("est_seconds", 0) for c in lines)
        out[h] = {"lines": len(lines), "by_llm": len(llm), "templates": len(lines) - len(llm),
                  "codes": dict(Counter(c["code"] for c in lines).most_common()),
                  "speech_share_planned": round(talk / end, 2) if end else None,
                  "over_slot": sum(1 for c in lines if c.get("over")),
                  "words_per_line": round(sum(c.get("words", 0) for c in lines) / max(len(lines), 1), 1)}
    return data, out


def write_no_report(a, game, pool_path, data, stats, check, said_lens):
    rep = {"version": VERSION, "game": game, "llm": a.llm_model, "voice": a.tts_model_id, "speaker": a.voice_no,
           "halves": {h: {**stats[h], "said_s": said_lens[h - 1], "audio": (check or {}).get(h)} for h in a.halves}}
    with open(os.path.join(a.out, "no_only_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    md = [f"# Luồng NO local ({VERSION}): {game}", "",
          f"- LLM `{a.llm_model}` viết lời từ dữ liệu trước giờ bóng lăn; giọng `{a.tts_model_id}` ({a.voice_no})",
          f"- Lời: `{os.path.relpath(pool_path.replace('.json', '.txt'), a.out)}`; âm thanh / video: `video/`", ""]
    for h in a.halves:
        s, ch = stats[h], (check or {}).get(h)
        md += [f"## Hiệp {h} ({said_lens[h - 1] / 60:.1f} phút được đọc)", "",
               f"- {s['lines']} câu: LLM viết {s['by_llm']}, giữ mẫu {s['templates']}; {s['words_per_line']} từ/câu; "
               f"{s['over_slot']} câu dài hơn chỗ của nó; kế hoạch nói {100 * (s['speech_share_planned'] or 0):.0f}% "
               f"thời gian",
               "- loại câu: " + ", ".join(f"{k} {v}" for k, v in s["codes"].items())]
        if ch:
            md += [f"- âm thanh thật: {ch['clips']} clip, khoảng lặng dài nhất {ch['longest_silence']} s "
                   f"({len(ch['long_gaps'])} lần trên {a.max_gap:g} s), câu trễ nhất {ch['latest']} s, "
                   f"{ch['late_over_5s']} câu trễ hơn 5 s, {ch['not_said_late']} câu bỏ vì quá trễ"]
        first = [c for c in data["comments"] if c["flow"] == "no" and c["half"] == h and c.get("text")][:10]
        md += ["", "10 câu đầu:", ""] + [f"    {c['gameTime']}  [{c['code']}] {c['text']}" for c in first] + [""]
    md += ["## Nghe và kiểm tra", "",
           "- Đúng sự thật trước trận (đội hình, sân, HLV, phong độ) và không nói điều chỉ biết sau khi bóng lăn "
           "(dòng `LIVE leak check` trong `no_local.log`).",
           "- Giọng Qwen3-TTS: tên cầu thủ có đọc rõ không, tốc độ (từ/giây trong LOCAL.md) có gần WPS lịch đọc không.",
           "- Nếu ổn: chạy cả luồng YES + NO (`no_flow_local/runpod_newcastle.sh` / notebook "
           "`colab_local_newcastle_v8.55.ipynb`)."]
    with open(os.path.join(a.out, "NO_ONLY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    log("NO-only report -> " + os.path.join(a.out, "NO_ONLY.md") + " and no_only_report.json")


def parser():
    p = RFL.parser()
    p.description = "NO flow alone with local models: Qwen3-4B-Instruct-2507 (text) and Qwen3-TTS (voice)"
    p.set_defaults(pull_extra=180)  # (v8.55) a part of a half (--duration): lines of the next 3 min may be pulled in
    p.add_argument("--half_lengths", default=None,
                   help="seconds of the two halves, e.g. 2760,2880; default: the length of the videos, else "
                        "<metadata>/half_lengths.txt, else 46 min")
    return p


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    t_start = time.time()
    if a.wps_no != p.get_default("wps_no") and "--wps" not in a.no_extra:  # WPS=...: the pace of the NO script
        a.no_extra += f" --wps {a.wps_no}"
    for d in (a.metadata, a.video_dir):
        for name in ("Labels-v2.json", "Labels-caption.json"):
            if d and os.path.exists(os.path.join(d, name)):
                raise SystemExit(f"STOP: {name} is in {d}: the labels are the answer, the pipeline must not see them")
    if a.llm_backend == "vllm" and not a.vllm_python and RFL.server_models(a.llm_url) is None:
        raise SystemExit("--llm_backend vllm needs --vllm_python (the python of the vLLM env), or a server already "
                         f"running at {a.llm_url}")
    a.voice_no = a.voice_no or a.voice_yes
    a.no_llm = f"local {a.llm_model}"
    a.tts = "none" if a.local_tts == "none" else "openai"  # the engine name only names the cache files
    a.tts_model = f"local:{a.local_tts}:{a.tts_model_id}:{'instruct' if not a.no_instruct else 'plain'}"
    os.makedirs(a.out, exist_ok=True)
    TPF.make_clips = RFL.local_make_clips
    TPF.tts_pass = RFL.local_tts_pass
    game = os.path.basename(os.path.normpath(a.metadata))
    if not os.path.exists(os.path.join(a.metadata, "lineups.csv")):
        raise SystemExit(f"no lineups.csv in {a.metadata}: the line-up is needed (published ~1 h before kick-off)")
    video_name = next((n for n in a.video_names if a.video_dir and
                       os.path.exists(os.path.join(a.video_dir, n.format(half=a.halves[0])))), None)
    if a.video_dir and not video_name:
        raise SystemExit(f"no video of half {a.halves[0]} in {a.video_dir} ({', '.join(a.video_names)})")
    half_lens = half_lengths(a, video_name)
    said_lens = [min(x, a.duration) if a.duration else x for x in half_lens]
    if a.duration and not a.tts_end:
        a.tts_end = mmss(a.duration)  # voice only the first --duration s of each half
    if a.duration and "--llm_end" not in a.no_extra:  # the LLM only where it is heard (+ the lines that may be
        a.no_extra += f" --llm_end {mmss(a.duration + a.pull_extra)}"  # pulled in, v8.55); the rest: templates
    if len(a.halves) == 1 and "--llm_half" not in a.no_extra:
        a.no_extra += f" --llm_half {a.halves[0]}"
    log(f"NO only | {game} | halves {a.halves} of {[mmss(x) for x in half_lens]}"
        f"{f', first {mmss(a.duration)} of each' if a.duration else ''} | LLM {a.llm_model} ({a.llm_backend}) | "
        f"voice {a.local_tts} {a.tts_model_id} ({a.voice_no}) | video {video_name or 'no'} | out {a.out}")
    try:
        pool_path = os.path.join(a.out, "no", game, "commentary_timeline.json")
        # the text is made again when the halves or the part written by the LLM changed (e.g. a whole-match run after
        # the 10-min test: that pool has templates after 10:00); the voice clips of lines that stay are reused
        made = {"half_lengths": [int(x) for x in half_lens], "llm_model": a.llm_model, "fill_llm": a.fill_llm,
                "no_extra": " ".join(a.no_extra.split()), "no_fill_reuse": a.no_fill_reuse, "no_wps": a.no_wps,
                "old_filler": a.old_filler, "version": VERSION}
        mark = os.path.join(a.out, "no", "made_with.json")
        if os.path.exists(pool_path) and not a.overwrite:
            old = json.load(open(mark, encoding="utf-8")) if os.path.exists(mark) else None
            if old != made:
                log(f"NO flow: the text was made with {old}, now {made}: made again")
                a.overwrite = True
        pool_path = RFL.local_run_no(a, half_lens, os.path.join(a.out, "no"))
        with open(mark, "w", encoding="utf-8") as f:
            json.dump(made, f, indent=1)
        data, stats = pool_stats(pool_path, a, said_lens)
        for h, s in stats.items():
            log(f"half {h}: {s['lines']} no lines in the part said (LLM {s['by_llm']}, templates {s['templates']}), "
                f"{s['words_per_line']} words each, planned speech {100 * (s['speech_share_planned'] or 0):.0f}%")
        check = None
        if a.tts != "none":
            audio = TPF.tts_pass(a, pool_path, video_name, video=bool(video_name))
            check = TPF.audio_check(audio, a, said_lens)
            for h, ch in check.items():
                log(f"half {h}, real audio: {ch['clips']} clips, longest silence {ch['longest_silence']} s "
                    f"({len(ch['long_gaps'])} over {a.max_gap:g} s), latest line {ch['latest']} s, "
                    f"{ch['not_said_late']} not said (too late)")
        write_no_report(a, game, pool_path, data, stats, check, said_lens)
    finally:
        RFL.local_report(a, t_start)
    log("DONE")


if __name__ == "__main__":
    sys.exit(main())
