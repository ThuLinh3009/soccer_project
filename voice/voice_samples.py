"""(v6.2) Listen before choosing: one short wav per voice, each reading the same 3 lines of a match:
an event (yes style), a goal (goal style) and a presenter line (no style), with the --openai_style of voice/tts_v2.py.

Engines (v8.44, --engine):
  openai      OpenAI voices (gpt-4o-mini-tts). Key: OPENAI_API_KEY environment variable.
  openrouter  a TTS model of OpenRouter, default google/gemini-3.8-flash-tts with some of its 30 Gemini voices.
              Key: OPENROUTER_API_KEY environment variable.
Keys are read from the environment only, never written to a file. About 3 short requests per voice.
(v8.44) the lines are those of a men's match (Brazil - Norway), not the WSL match of v6.2.

usage:
    python -m voice.voice_samples --out_dir outputs/voice_samples --style epic
    python -m voice.voice_samples --voices ash,verse,onyx --style calm
    python -m voice.voice_samples --engine openrouter --out_dir outputs/voice_samples_gemini
"""
import os
from argparse import ArgumentParser, Namespace

import numpy as np

from voice import tts_v2
from api.gemini_client import save_wav

VOICES = {"openai": "alloy,ash,ballad,coral,echo,fable,nova,onyx,sage,shimmer,verse,marin,cedar",
          # (v8.44) Gemini voices that suit a commentator (Google's words: upbeat, excitable, informative, firm,
          # gravelly, firm, clear, knowledgeable); all 30: Zephyr, Puck, Charon, Kore, Fenrir, Leda, Orus, Aoede ...
          "openrouter": "Puck,Fenrir,Charon,Orus,Algenib,Alnilam,Iapetus,Sadaltager"}
LINES = [  # (style, text): lines of a men's match (v8.44)
    ("yes", "Martin Odegaard, Norway, takes a corner kick."),
    ("goal", "Goal! Norway are level in the 70th minute! Brazil 1, Norway 1."),
    ("no", "Welcome to MetLife Stadium, where Brazil take on Norway in the round of sixteen of the World Cup."),
]


def main(args):
    tts_v2.set_openai_style(Namespace(openai_style=args.style))
    model = args.model or tts_v2.API_DEFAULTS[args.engine][0]
    client = tts_v2.API_TTS[args.engine](model, min_interval=1.0)
    os.makedirs(args.out_dir, exist_ok=True)
    pause = np.zeros(int(0.8 * tts_v2.RATE), dtype=np.int16)
    for voice in [v.strip() for v in (args.voices or VOICES[args.engine]).split(",") if v.strip()]:
        parts = []
        try:
            for style, text in LINES:
                pcm, rate = client.speech(text, voice, tts_v2.OPENAI_STYLE[style])
                if rate != tts_v2.RATE:
                    raise RuntimeError(f"audio at {rate} Hz, not {tts_v2.RATE}")
                parts += [np.frombuffer(pcm, dtype=np.int16), pause]
        except (RuntimeError, OSError) as e:
            print(f"{voice:<12} failed: {str(e)[:150]}")
            if isinstance(e, tts_v2.OpenAIStop):
                break
            continue
        path = os.path.join(args.out_dir, f"{args.style}_{voice}.wav")
        save_wav(path, np.concatenate(parts).tobytes(), tts_v2.RATE)
        print(f"{voice:<12} -> {path}")


if __name__ == "__main__":
    p = ArgumentParser(description="One sample per voice, to choose the commentary voices")
    p.add_argument("--engine", choices=sorted(tts_v2.API_TTS), default="openai")
    p.add_argument("--voices", default=None, help="comma-separated voices (default: a list per engine)")
    p.add_argument("--style", choices=["epic", "calm"], default="epic", help="speaking style (voice/tts_v2.py)")
    p.add_argument("--model", default=None, help="default gpt-4o-mini-tts / google/gemini-3.8-flash-tts")
    p.add_argument("--out_dir", default=os.path.join("outputs", "voice_samples"))
    main(p.parse_args())
