"""SoccerNarrate-7B with FP8 weights on one match (v8.65): pipeline.yes_run, unchanged, with a model quantised after
loading (quantization/fp8.py) and timers on each part of a video second (quantization/profiler.py).

Same as pipeline.yes_run: same decoding (their benchmark settings), same prompt and seed per half (so a bf16 run and
an FP8 run of a half are paired), resume after a disconnect, timing.json. Added in --out:
    quant.json     what was quantised, how, GPU memory before / after, load time
    profile.json   per half: ms per video second in reading frames / vision encoder / LLM prefill / LLM decode ...,
                   decode ms per token, peak GPU memory
--fp8 off runs the same code in bf16 (the baseline on the same GPU, with the same timers).

usage (Colab L4, SoccerNarrate venv: scripts/colab_setup.sh + torchao):
    python -m quantization.run_sn_fp8 --video_dir "<videos>/<match>" --out "<out>/fp8" --halves 1 \
        --sn_repo /content/SoccerNarrate --weights /content/SoccerNarrate-7B --fp8 w8a8
"""
import json
import os
import time

from pipeline import yes_run as YR
from quantization import VERSION
from quantization import fp8 as Q
from quantization import profiler as P
from yes_flow import run_yes as RY

ORIGINAL_BACKEND = RY.SoccerNarrateBackend


def make_backend(a, base=None):
    """A SoccerNarrateBackend class that quantises the model after their loader and profiles each half."""
    Base = base or ORIGINAL_BACKEND

    class QuantSNBackend(Base):
        def __init__(self, sn_repo, model_path, model_base="Qwen2_5"):
            t = time.time()
            super().__init__(sn_repo, model_path, model_base)
            self.load_s = time.time() - t
            self.qinfo = None
            if a.fp8 != "off":
                self.qinfo = Q.quantize(self.model, mode=a.fp8, impl=a.fp8_impl, granularity=a.fp8_granularity,
                                        scope=a.fp8_scope, lm_head=a.fp8_lm_head, emulate=getattr(a, "emulate", False))
            self.write_info()
            self.prof = None if a.no_profile else P.SNProfiler(self.model)
            self.sections = []
            inner = self.streaming_inference

            def timed(*args, **kwargs):  # their own per-chunk timers (time_test=True: same output, timers returned)
                res = inner(*args, time_test=True, **kwargs)
                self.sections = res if isinstance(res, list) else []
                return res
            self.streaming_inference = timed

        def write_info(self):
            import torch
            info = {"version": VERSION, "label": Q.label(self.qinfo), "fp8": self.qinfo, "load_s": round(self.load_s, 1),
                    "gpu": self.gpu_name(), "torch": torch.__version__}
            try:
                import torchao
                info["torchao"] = torchao.__version__
            except ImportError:
                info["torchao"] = None
            if torch.cuda.is_available():
                info["gpu_mem_GB"] = round(torch.cuda.memory_allocated() / 1e9, 2)
            os.makedirs(a.out, exist_ok=True)
            with open(os.path.join(a.out, "quant.json"), "w") as f:
                json.dump(info, f, indent=1)

        def gpu_name(self):
            return Base.gpu(self)

        def gpu(self):
            return f"{self.gpu_name()} ({Q.label(self.qinfo)})"

        def run(self, video, out_vtt, query, previous_text, duration, seed, start=0):
            import torch
            if self.prof:
                self.prof.reset()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            self.sections = []
            t = time.time()
            super().run(video, out_vtt, query, previous_text, duration, seed, start=start)
            # (a crash raises before this: no profile for a half that did not finish its segment)
            wall = time.time() - t
            half = os.path.basename(out_vtt).split("_")[0]
            video_s = float(len(self.sections)) or float(duration)  # one chunk = 1 s of video
            counters = self.prof.c if self.prof else P.SNProfiler.empty()
            summ = P.summarise(self.sections, counters, video_s, wall)
            summ["label"] = Q.label(self.qinfo)
            P.save(os.path.join(a.out, "profile.json"), half, int(start), summ)
            ms = summ["ms_per_video_s"]
            print(f"profile half {half}: {summ['s_per_video_s']} s per video s | vision {ms['  vision encoder']} "
                  f"prefill {ms['  LLM prefill']} decode {ms['  LLM decode']} frames {ms['read_frames (VIDEO)']} "
                  f"ms per video s | decode {summ['decode_ms_per_token']} ms/token", flush=True)

    return QuantSNBackend


def parser():
    p = YR.parser()
    p.description = "SoccerNarrate-7B with FP8 weights (pipeline.yes_run + quantisation after loading)"
    p.add_argument("--fp8", choices=["w8a8", "w8", "off"], default="w8a8",
                   help="w8a8 = FP8 weights and activations (the test); w8 = weights only; off = bf16 baseline")
    p.add_argument("--fp8_impl", choices=["auto", "torchao", "native"], default="auto")
    p.add_argument("--fp8_granularity", choices=["auto", "row", "tensor"], default="auto")
    p.add_argument("--fp8_scope", choices=["llm", "llm_vision"], default="llm")
    p.add_argument("--fp8_lm_head", action="store_true", help="also lm_head (152k x 3584): faster, riskier")
    p.add_argument("--no_profile", action="store_true", help="no CUDA-synchronised hooks (a little faster)")
    return p


def main(a):
    if a.fake:
        print("--fake: no model, nothing is quantised (test of the runner only)", flush=True)
    RY.SoccerNarrateBackend = make_backend(a)
    try:
        YR.main(a)
    finally:
        RY.SoccerNarrateBackend = ORIGINAL_BACKEND


if __name__ == "__main__":
    main(parser().parse_args())
