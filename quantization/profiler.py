"""Where the time of one video second goes (v8.65), to know what quantisation can speed up.

Two sources:
1. SoccerNarrate's own timers (streaming_inference(time_test=True)): per 1 s chunk, PKV (moving the text cache),
   VIDEO (reading + resizing the frames), INPUT (processor), GEN (model.generate), POST (decoding the text).
2. Hooks on the modules (CUDA-synchronised): GEN split into
       vision    model.model.visual (the ViT on the new frames; bf16 unless --scope llm_vision)
       prefill   a call of the language model with more than one new token (frame tokens + prompt)
       decode    a call with one new token (one word piece; batch 1: reading the weights is what costs)
   the rest of GEN (lm_head, sampling, generate's bookkeeping) is "other".
FP8 of the language model can only speed up prefill and decode: if vision or VIDEO dominate, it will not help much.
"""
import json
import os
import time

import torch

SECTIONS = ["PKV", "CHECK", "VIDEO", "INPUT", "GEN", "POST"]


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _find(model, paths):
    for p in paths:
        try:
            return model.get_submodule(p)
        except AttributeError:
            continue
    return None


def _seq_len(args, kwargs):
    for key in ("inputs_embeds", "input_ids"):
        t = kwargs.get(key)
        if torch.is_tensor(t) and t.dim() >= 2:
            return int(t.shape[1])
    for t in args:
        if torch.is_tensor(t) and t.dim() >= 2:
            return int(t.shape[1])
    return 0


class SNProfiler:
    def __init__(self, model, sync=True):
        self.sync = sync
        self.vision = _find(model, ["model.visual", "visual"])
        self.lm = _find(model, ["model.language_model", "language_model", "model"])
        self.handles = []
        self.reset()
        if self.vision is not None:
            self._hook(self.vision, "vision")
        if self.lm is not None:
            self._hook(self.lm, "lm")

    @staticmethod
    def empty():
        return {"vision_n": 0, "vision_s": 0.0, "prefill_n": 0, "prefill_s": 0.0, "prefill_tokens": 0,
                "decode_n": 0, "decode_s": 0.0}

    def reset(self):
        self.c = self.empty()
        self._t = {}

    def _hook(self, module, kind):
        def pre(mod, args, kwargs):
            if self.sync:
                _sync()
            self._t[kind] = (time.perf_counter(), _seq_len(args, kwargs))

        def post(mod, args, kwargs, out):
            if self.sync:
                _sync()
            t0, n = self._t.pop(kind, (None, 0))
            if t0 is None:
                return
            dt = time.perf_counter() - t0
            if kind == "vision":
                self.c["vision_n"] += 1
                self.c["vision_s"] += dt
            elif n > 1:
                self.c["prefill_n"] += 1
                self.c["prefill_s"] += dt
                self.c["prefill_tokens"] += n
            else:
                self.c["decode_n"] += 1
                self.c["decode_s"] += dt

        self.handles.append(module.register_forward_pre_hook(pre, with_kwargs=True))
        self.handles.append(module.register_forward_hook(post, with_kwargs=True))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def summarise(sections, counters, video_s, wall_s):
    """sections: list of SoccerNarrate's per-chunk dicts (may be empty); counters: SNProfiler.c."""
    tot = {k: round(sum(s.get(k, 0.0) for s in sections), 2) for k in SECTIONS}
    c = dict(counters)
    per = (lambda x: round(1000 * x / video_s, 1)) if video_s else (lambda x: None)
    gen = tot["GEN"]
    other = gen - c["vision_s"] - c["prefill_s"] - c["decode_s"] if gen else None
    out = {
        "video_s": round(video_s, 1), "wall_s": round(wall_s, 1),
        "s_per_video_s": round(wall_s / video_s, 3) if video_s else None,
        "chunks": len(sections),
        "sections_s": tot,
        "ms_per_video_s": {
            "read_frames (VIDEO)": per(tot["VIDEO"]), "processor (INPUT)": per(tot["INPUT"]),
            "text cache (PKV)": per(tot["PKV"]), "decode text (POST)": per(tot["POST"]),
            "generate (GEN)": per(gen), "  vision encoder": per(c["vision_s"]), "  LLM prefill": per(c["prefill_s"]),
            "  LLM decode": per(c["decode_s"]), "  other in GEN (lm_head, sampling)": per(other) if other else None},
        "counters": {k: round(v, 3) if isinstance(v, float) else v for k, v in c.items()},
        "decode_ms_per_token": round(1000 * c["decode_s"] / c["decode_n"], 2) if c["decode_n"] else None,
        "decode_tokens_per_chunk": round(c["decode_n"] / len(sections), 2) if sections else None,
        "prefill_ms_per_call": round(1000 * c["prefill_s"] / c["prefill_n"], 1) if c["prefill_n"] else None,
        "prefill_tokens_per_call": round(c["prefill_tokens"] / c["prefill_n"], 1) if c["prefill_n"] else None,
        "vision_ms_per_call": round(1000 * c["vision_s"] / c["vision_n"], 1) if c["vision_n"] else None,
    }
    if torch.cuda.is_available():
        out["gpu_peak_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return out


def save(path, half, start, summary):
    """profile.json: {half: [segment, ...]} (a resumed half has several segments)."""
    data = json.load(open(path)) if os.path.exists(path) else {}
    segs = [s for s in data.get(str(half), []) if s.get("start", 0) < start]
    data[str(half)] = segs + [{"start": start, **summary}]
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)
