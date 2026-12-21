"""(v8.51) Qwen3-TTS on this machine: text -> 16-bit mono PCM at 24 kHz, the format voice/tts_v2.py works with.

Model: Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice (pip install -U qwen-tts; weights from HuggingFace, no key). English
voices: Ryan, Aiden. `instruct` = the speaking style in words (only the 1.7B CustomVoice follows it; the 0.6B one
does not, per the README). bf16 + FlashAttention 2 when the GPU has them (L4, L40S), else fp16 / default attention.

    QwenTTS().speak([{"text": ..., "speaker": "Ryan", "instruct": "..."}, ...]) -> [(pcm_bytes, 24000), ...]
    FakeTTS: tones of the length of the text (test of the chain without GPU)

quick listen (GPU):
    python -m no_flow_local.tts_qwen --out /content/tts_test --text "Goal! Newcastle score." --instruct "Very excited."
    python -m no_flow_local.tts_qwen --out /content/tts_test --timeline "<out>/timeline/commentary_timeline.json" -n 20
"""
import json
import os
import re
import time
from argparse import ArgumentParser

import numpy as np

RATE = 24000
DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"


def to_pcm(wav, sr):
    """float waveform at sr -> int16 PCM bytes at 24 kHz"""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if sr != RATE and len(wav) > 1:
        x = np.linspace(0, len(wav) - 1, int(round(len(wav) * RATE / sr)))
        wav = np.interp(x, np.arange(len(wav)), wav)
    return (np.clip(wav, -1, 1) * 32767).astype(np.int16).tobytes()


class QwenTTS:
    name = "qwen3-tts"

    def __init__(self, model=DEFAULT_MODEL, language="English", use_instruct=True, max_new_tokens=2048):
        import torch
        from qwen_tts import Qwen3TTSModel
        self.model_id, self.language, self.use_instruct = model, language, use_instruct
        self.max_new_tokens = max_new_tokens
        bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        kw = {"device_map": "cuda:0", "dtype": torch.bfloat16 if bf16 else torch.float16}
        try:
            import flash_attn  # noqa: F401  (L4 / L40S: prebuilt wheel or built; T4: not supported)
            kw["attn_implementation"] = "flash_attention_2"
        except ImportError:
            pass
        t0 = time.time()
        self.model = Qwen3TTSModel.from_pretrained(model, **kw)
        try:
            self.speakers = {s.lower(): s for s in self.model.get_supported_speakers()}
        except Exception:  # older package without the helper: names are checked by the model itself
            self.speakers = {}
        print(f"  Qwen3-TTS {model} loaded in {time.time() - t0:.0f} s ({kw['dtype']}, "
              f"{kw.get('attn_implementation', 'default attention')}); speakers: "
              f"{', '.join(self.speakers.values()) or '?'}")

    def speaker(self, name):
        if self.speakers and name.lower() not in self.speakers:
            raise SystemExit(f"Qwen3-TTS has no speaker {name}: {', '.join(self.speakers.values())}")
        return self.speakers.get(name.lower(), name)

    def speak(self, items):
        """items: [{"text", "speaker", "instruct"}] -> [(pcm, 24000)] (one batch)"""
        kw = {"text": [x["text"] for x in items], "language": [self.language] * len(items),
              "speaker": [self.speaker(x["speaker"]) for x in items]}
        if self.use_instruct:
            kw["instruct"] = [x.get("instruct") or "" for x in items]
        wavs, sr = self.model.generate_custom_voice(max_new_tokens=self.max_new_tokens, **kw)
        return [(to_pcm(w, sr), RATE) for w in wavs]


class FakeTTS:
    """No model: a tone as long as the line would be at `wps` words per second."""
    name = "fake"

    def __init__(self, wps=2.6, **_):
        self.wps = wps

    def speak(self, items):
        out = []
        for x in items:
            n = int(RATE * max(0.6, len(x["text"].split()) / self.wps))
            f = 330.0 if "excit" in (x.get("instruct") or "").lower() else 220.0
            tone = 0.2 * np.sin(2 * np.pi * f * np.arange(n) / RATE) * np.hanning(n) ** 0.1
            out.append(((tone * 32767).astype(np.int16).tobytes(), RATE))
        return out


def make_engine(backend, **kw):
    return FakeTTS(**kw) if backend == "fake" else QwenTTS(**{k: v for k, v in kw.items() if k != "wps"})


def samples_from_timeline(path, n):
    """n lines of a timeline to listen to: goals first, then yes, then no lines with long / hard names"""
    from voice import tts_v2 as T
    data = json.load(open(path, encoding="utf-8"))
    lines = [c for c in data["comments"] if c.get("text")]
    goal = [c for c in lines if c.get("topic") == "goal"]
    yes = [c for c in lines if c["flow"] == "yes" and c not in goal]
    no = sorted((c for c in lines if c["flow"] == "no"), key=lambda c: -len(c["text"]))
    pick = (goal[:3] + yes[:n // 3] + no)[:n]
    T.set_openai_style(type("A", (), {"openai_style": "epic"})())
    return [{"text": T.spoken_text(T.neutral_caption(c["text"]) if "[" in c["text"] else c["text"]),
             "instruct": T.OPENAI_STYLE[T.style_key(c)], "kind": T.style_key(c)} for c in pick]


if __name__ == "__main__":
    from api.gemini_client import save_wav
    p = ArgumentParser(description="Listen to Qwen3-TTS: a few lines -> wav files + speed")
    p.add_argument("--out", required=True)
    p.add_argument("--text", nargs="*", default=[])
    p.add_argument("--instruct", default="Passionate British TV football commentator, high energy.")
    p.add_argument("--timeline", default=None, help="take the lines from a commentary_timeline.json")
    p.add_argument("-n", type=int, default=20)
    p.add_argument("--speaker", default="Ryan")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--no_instruct", action="store_true")
    a = p.parse_args()
    items = [{"text": t, "instruct": a.instruct, "kind": "text"} for t in a.text]
    if a.timeline:
        items += samples_from_timeline(a.timeline, a.n)
    if not items:
        items = [{"text": "Hello and welcome to St James' Park for this Premier League clash between Newcastle United "
                          "and Chelsea.", "instruct": "Lead TV football commentator, warm and energetic.", "kind": "no"},
                 {"text": "Goal! Aleksandar Mitrovic scores for Newcastle!", "instruct": "Football commentator "
                  "erupting for a goal, explosive and euphoric.", "kind": "goal"}]
    for x in items:
        x["speaker"] = a.speaker
    os.makedirs(a.out, exist_ok=True)
    tts = QwenTTS(a.model, use_instruct=not a.no_instruct)
    words, secs, t0 = 0, 0.0, time.time()
    for i in range(0, len(items), a.batch):
        batch = items[i:i + a.batch]
        for j, (x, (pcm, rate)) in enumerate(zip(batch, tts.speak(batch)), i):
            path = os.path.join(a.out, f"{j + 1:02d}_{x['kind']}.wav")
            save_wav(path, pcm, rate)
            d = len(pcm) / 2 / rate
            words, secs = words + len(x["text"].split()), secs + d
            shown = re.sub(r"\s+", " ", x["text"])[:90]
            print(f"{path}  {d:5.1f} s  {shown}")
    took = time.time() - t0
    print(f"{len(items)} clips, {secs:.0f} s of speech in {took:.0f} s (x{secs / took:.1f} real time), "
          f"{words / secs:.2f} words per second of speech")
