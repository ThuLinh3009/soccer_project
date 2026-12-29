"""(v8.65) Tests of quantization/ on the PC: CPU, no GPU, no SoccerNarrate.

  1. FP8Linear (emulated: same FP8 rounding, plain float product instead of torch._scaled_mm): close to the bf16
     layer, per row and per tensor, w8a8 and w8, with a bias, a token count that is not a multiple of 16, 3-D input;
  2. pick_layers / quantize on a small model with the module names of Qwen2.5-VL: only the decoder layers of the
     language model, the vision encoder / lm_head / sizes not multiple of 16 left in bf16; output still close;
  3. SNProfiler: vision, prefill (many tokens) and decode (one token) calls counted apart;
  4. quantization.run_sn_fp8 end to end through pipeline.yes_run with a stand-in for SoccerNarrate's loader (the small
     model, a fake streaming_inference that calls it each second and writes a .vtt): quant.json, profile.json,
     timing.json "gpu" with the FP8 label; run again = half already done; stopped at 45 s of 80 s (as a Colab
     disconnect) then the same command again = goes on from 45 s, one .vtt of 80 s, timing.json resumed_at [45].
  5. (if the files are on the PC) quantization.compare on the v8.47 .vtt of Newcastle half 1 and the .vtt of test 4.

    python -m quantization.tests.test_quant [--out <scratch folder>]
"""
import json
import os
import sys
import tempfile
from argparse import ArgumentParser, Namespace

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
GAME = "2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea"
VT = os.path.join(os.path.dirname(REPO), "video_test")


# ------------------------------------------------------------------ a small model with Qwen2.5-VL's module names
class Attn(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(d, d, bias=True) for _ in range(3))
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, h):
        return self.o_proj(torch.tanh(self.q_proj(h)) * self.k_proj(h) + self.v_proj(h))


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(d, 2 * d, bias=False), nn.Linear(d, 2 * d, bias=False)
        self.down_proj = nn.Linear(2 * d, d, bias=False)

    def forward(self, h):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(h)) * self.up_proj(h))


class Layer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.self_attn, self.mlp = Attn(d), MLP(d)

    def forward(self, h):
        h = h + self.self_attn(h)
        return h + self.mlp(h)


class LM(nn.Module):
    def __init__(self, d, n=2):
        super().__init__()
        self.layers = nn.ModuleList(Layer(d) for _ in range(n))

    def forward(self, input_ids=None, inputs_embeds=None):
        h = inputs_embeds
        for layer in self.layers:
            h = layer(h)
        return h


class VisBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return x + self.proj(q * k + v)


class Visual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.blocks = nn.ModuleList([VisBlock(d)])
        self.merger = nn.Linear(d, 50)  # not a multiple of 16: must stay bf16 even with scope llm_vision

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return self.merger(x)


class Inner(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.visual, self.language_model = Visual(d), LM(d)


class TinyQwen(nn.Module):
    def __init__(self, d=64, vocab=96):
        super().__init__()
        self.model = Inner(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, x):
        return self.lm_head(self.model.language_model(inputs_embeds=x))


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


# ------------------------------------------------------------------ 1
def test_fp8_linear():
    from quantization.fp8 import FP8Linear
    torch.manual_seed(0)
    for rowwise in (True, False):
        for mode in ("w8a8", "w8"):
            lin = nn.Linear(128, 256, bias=True).to(torch.bfloat16)
            x = torch.randn(2, 7, 128, dtype=torch.bfloat16)  # 14 tokens: padded to 16 inside
            ref = lin(x)
            q = FP8Linear(lin, mode=mode, rowwise=rowwise, emulate=True)
            y = q(x)
            assert y.shape == ref.shape and y.dtype == ref.dtype, (y.shape, y.dtype)
            e = rel(y, ref)
            assert e < 0.08, (mode, rowwise, e)
            assert q.weight.dtype == torch.bfloat16 and q.weight_fp8.dtype == torch.float8_e4m3fn
            print(f"  FP8Linear {mode} {'row' if rowwise else 'tensor'}: relative error {e:.4f}")
    # an outlier token: per-row scales keep the other tokens precise, one scale per tensor does not
    lin = nn.Linear(128, 128, bias=False).to(torch.bfloat16)
    x = torch.randn(32, 128, dtype=torch.bfloat16)
    x[0] *= 300
    ref = lin(x)
    e_row = rel(FP8Linear(lin, rowwise=True, emulate=True)(x)[1:], ref[1:])
    e_ten = rel(FP8Linear(lin, rowwise=False, emulate=True)(x)[1:], ref[1:])
    print(f"  outlier token: error of the other tokens row {e_row:.4f} vs tensor {e_ten:.4f}")
    assert e_row < e_ten
    print("1. FP8Linear OK")


# ------------------------------------------------------------------ 2
def test_quantize_model():
    from quantization import fp8 as Q
    torch.manual_seed(1)
    m = TinyQwen().to(torch.bfloat16)
    take, skip = Q.pick_layers(m)
    assert len(take) == 2 * 7 and all(".language_model.layers." in n for n in take), take
    why = dict(skip)
    assert why["lm_head"] == "lm_head" and why["model.visual.merger"] == "vision", why
    take_v, skip_v = Q.pick_layers(m, scope="llm_vision", lm_head=True)
    assert "model.visual.blocks.0.qkv" in take_v and "lm_head" in take_v
    assert "multiple of 16" in dict(skip_v)["model.visual.merger"]
    x = torch.randn(1, 20, 64, dtype=torch.bfloat16)
    ref = m(x)
    info = Q.quantize(m, emulate=True, log=lambda s: print("  " + s))
    y = m(x)
    e = rel(y, ref)
    print(f"  model output after FP8: relative error {e:.4f}")
    assert e < 0.1, e
    assert info["layers"] == 14 and info["impl"] == "native" and info["granularity"] == "row", info
    assert isinstance(m.model.language_model.layers[0].self_attn.q_proj, Q.FP8Linear)
    assert isinstance(m.model.visual.blocks[0].qkv, nn.Linear) and isinstance(m.lm_head, nn.Linear)
    assert Q.label(info) == "fp8 w8a8 native row" and Q.label(None) == "bf16"
    try:
        Q.quantize(nn.Sequential(nn.Linear(16, 16)), emulate=True, log=lambda s: None)
        raise AssertionError("a model without decoder layers must be refused")
    except RuntimeError as err:
        assert "no layer" in str(err)
    print("2. quantize OK")


# ------------------------------------------------------------------ 3
def test_profiler():
    from quantization.profiler import SNProfiler, summarise
    m = TinyQwen()
    p = SNProfiler(m, sync=False)
    sections = []
    for _ in range(3):  # 3 chunks: 1 vision call, 1 prefill of 20 tokens, 4 decode steps
        m.model.visual(torch.randn(1, 10, 64))
        m.model.language_model(inputs_embeds=torch.randn(1, 20, 64))
        for _ in range(4):
            m.model.language_model(inputs_embeds=torch.randn(1, 1, 64))
        sections.append({"PKV": 0.01, "CHECK": 0, "VIDEO": 0.05, "INPUT": 0.02, "GEN": 0.3, "POST": 0.001})
    c = p.c
    assert (c["vision_n"], c["prefill_n"], c["prefill_tokens"], c["decode_n"]) == (3, 3, 60, 12), c
    s = summarise(sections, c, 3.0, 1.2)
    assert s["decode_tokens_per_chunk"] == 4 and s["prefill_tokens_per_call"] == 20 and s["chunks"] == 3, s
    assert s["ms_per_video_s"]["generate (GEN)"] == 300.0 and s["s_per_video_s"] == 0.4
    p.remove()
    m.model.visual(torch.randn(1, 10, 64))
    assert p.c["vision_n"] == 3
    print("3. profiler OK")


# ------------------------------------------------------------------ 4
class StubSN:
    """Stand-in for yes_flow.run_yes.SoccerNarrateBackend: same attributes and run() call, a small model.
    crash_at > 0: the run stops (exception) when it reaches that video second, as a Colab disconnect."""
    crash_at = 0
    calls = []

    def __init__(self, sn_repo, model_path, model_base="Qwen2_5"):
        torch.manual_seed(2)
        self.model = TinyQwen().to(torch.bfloat16)
        self.streaming_inference = self._streaming_inference

    def gpu(self):
        return "cpu"

    def count_tokens(self, text):
        return len((text or "").split())

    def run(self, video, out_vtt, query, previous_text, duration, seed, start=0):
        StubSN.calls.append({"start": start, "previous_text": previous_text, "out": os.path.basename(out_vtt)})
        self.streaming_inference(video_path=video, output_dir=out_vtt, duration=duration, skip_first_chunk=int(start),
                                 previous_text=previous_text, query=query)

    def _streaming_inference(self, video_path="", output_dir=None, duration=0, skip_first_chunk=0, time_test=False,
                             **kw):
        from yes_flow.vtt import sec_to_ts
        words = ["Newcastle on the ball", "corner kick", "shot, wide", "foul by Matic", "free kick", ""]
        res = []
        with open(output_dir, "w", encoding="utf-8") as f:
            f.write("WEBVTT\n\n")
            for i in range(int(duration)):
                t = skip_first_chunk + i
                if StubSN.crash_at and t >= StubSN.crash_at:
                    f.flush()
                    raise RuntimeError(f"stub: disconnected at {t} s")
                with torch.no_grad():
                    self.model.model.visual(torch.randn(1, 10, 64, dtype=torch.bfloat16))
                    self.model.model.language_model(inputs_embeds=torch.randn(1, 20, 64, dtype=torch.bfloat16))
                    for _ in range(2):
                        self.model(torch.randn(1, 1, 64, dtype=torch.bfloat16))
                txt = words[t % len(words)]
                f.write(f"{sec_to_ts(t)} --> {sec_to_ts(t + 1)}\n Infer Time: 0.010s\n {txt + ' ...' if txt else '...'}\n\n")
                res.append({"PKV": 0.001, "CHECK": 0.0, "VIDEO": 0.002, "INPUT": 0.001, "GEN": 0.005, "POST": 0.0})
        return res if time_test else []


def test_runner(out):
    from quantization import run_sn_fp8 as RS
    vdir = os.path.join(out, "video", GAME)
    os.makedirs(vdir, exist_ok=True)
    open(os.path.join(vdir, "1_720p.mp4"), "wb").close()  # never read by the stand-in
    run_out = os.path.join(out, "fp8_run")
    a = RS.parser().parse_args(["--video_dir", vdir, "--out", run_out, "--halves", "1", "--duration", "40",
                                "--progress_every", "1000", "--overwrite"])
    a.emulate = True
    orig = RS.RY.SoccerNarrateBackend
    RS.RY.SoccerNarrateBackend = StubSN
    RS.ORIGINAL_BACKEND = StubSN
    try:
        RS.main(a)
        assert RS.RY.SoccerNarrateBackend is StubSN  # put back after the run
        q = json.load(open(os.path.join(run_out, "quant.json")))
        assert q["label"] == "fp8 w8a8 native row" and q["fp8"]["layers"] == 14, q
        prof = json.load(open(os.path.join(run_out, "profile.json")))["1"][0]
        assert prof["chunks"] == 40 and prof["counters"]["decode_n"] == 80 and prof["counters"]["vision_n"] == 40, prof
        tim = json.load(open(os.path.join(run_out, "timing.json")))["1"]
        assert tim["gpu"] == "cpu (fp8 w8a8 native row)" and tim["video_s"] == 40.0, tim
        assert os.path.exists(os.path.join(run_out, "1_720p.vtt")) and os.path.exists(os.path.join(run_out, "1_720p.txt"))
        a2 = RS.parser().parse_args(["--video_dir", vdir, "--out", run_out, "--halves", "1", "--duration", "40"])
        a2.emulate = True
        RS.main(a2)  # already done: nothing run, no new profile segment
        assert len(json.load(open(os.path.join(run_out, "profile.json")))["1"]) == 1
        # bf16 baseline through the same runner
        b_out = os.path.join(out, "bf16_run")
        a3 = RS.parser().parse_args(["--video_dir", vdir, "--out", b_out, "--halves", "1", "--duration", "20",
                                     "--fp8", "off", "--overwrite"])
        RS.main(a3)
        assert json.load(open(os.path.join(b_out, "timing.json")))["1"]["gpu"] == "cpu (bf16)"
        # resume: stopped at 45 s of 80 s, run again -> goes on from 45 s with the last words as previous text
        r_out = os.path.join(out, "fp8_resume")
        ra = ["--video_dir", vdir, "--out", r_out, "--halves", "1", "--duration", "80", "--overwrite"]
        StubSN.crash_at, StubSN.calls[:] = 45, []
        a4 = RS.parser().parse_args(ra)
        a4.emulate = True
        try:
            RS.main(a4)
            raise AssertionError("the stub should have stopped")
        except RuntimeError as err:
            assert "disconnected at 45" in str(err)
        assert os.path.exists(os.path.join(r_out, "1_720p.vtt.part")) and not os.path.exists(os.path.join(r_out, "1_720p.vtt"))
        assert not os.path.exists(os.path.join(r_out, "profile.json"))  # no profile for a stopped segment
        StubSN.crash_at = 0
        a5 = RS.parser().parse_args(ra[:-1])  # same command without --overwrite
        a5.emulate = True
        RS.main(a5)
        c2 = StubSN.calls[-1]
        assert c2["start"] == 45 and c2["out"] == "1_720p.vtt.part.seg45" and c2["previous_text"], c2
        from yes_flow.vtt import coverage, read_vtt
        cues = read_vtt(os.path.join(r_out, "1_720p.vtt"))
        assert len(cues) == 80 and coverage(cues)[0] == 80 and [c["start"] for c in cues] == list(range(80)), len(cues)
        tim = json.load(open(os.path.join(r_out, "timing.json")))["1"]
        # pipeline.yes_run writes timing.json only when a segment ends: the stopped one (0-45 s) is not in it, so
        # timing.json covers 45-80 s; the Infer Time of every cue (what compare.py uses) is in the .vtt
        assert tim["resumed_at"] == [45] and tim["video_s"] == 35.0 and tim["gpu"] == "cpu (fp8 w8a8 native row)", tim
        assert all(c["infer"] is not None for c in cues)
        prof = json.load(open(os.path.join(r_out, "profile.json")))["1"]
        assert [s["start"] for s in prof] == [45] and prof[0]["chunks"] == 35, prof
        print(f"  resume: stopped at 45 s, run again from {c2['start']} s with previous text "
              f"'...{c2['previous_text'][-40:]}' -> 80 cues, timing resumed_at {tim['resumed_at']}")
    finally:
        StubSN.crash_at = 0
        RS.RY.SoccerNarrateBackend = orig
        RS.ORIGINAL_BACKEND = orig
    print("4. runner OK ->", run_out)
    return run_out


# ------------------------------------------------------------------ 5
def test_compare(out, run_out):
    base = os.path.join(VT, "output_v8.47", "yes", GAME)
    labels = os.path.join(VT, "england_epl", "2015-2016", GAME)
    if not (os.path.exists(os.path.join(base, "1_720p.vtt")) and os.path.exists(os.path.join(labels, "Labels-v2.json"))):
        print("5. compare SKIPPED (no v8.47 .vtt / labels on this PC)")
        return
    from quantization import compare as C
    rep = os.path.join(out, "cmp", "SO_SANH_FP8_h1.md")
    C.main(C.parser().parse_args(["--labels_dir", labels, "--metadata", os.path.join(VT, "metadata", GAME),
                                  "--run", f"bf16 L40S (v8.47)={base}", "--run", f"fp8 test={run_out}",
                                  "--half", "1", "--out", rep]))
    j = json.load(open(rep[:-3] + ".json", encoding="utf-8"))
    assert j["duration"] == 40 and set(j["runs"]) == {"bf16 L40S (v8.47)", "fp8 test"}, j["duration"]
    assert j["runs"]["fp8 test"]["speed"]["profile"]["chunks"] == 40
    md = open(rep, encoding="utf-8").read()
    assert "LLM decode" in md and "precision" in md
    print("5. compare OK ->", rep)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or tempfile.mkdtemp(prefix="quant_test_")
    os.chdir(REPO)
    sys.path.insert(0, REPO)
    test_fp8_linear()
    test_quantize_model()
    test_profiler()
    run_out = test_runner(out)
    test_compare(out, run_out)
    print("ALL OK", out)
