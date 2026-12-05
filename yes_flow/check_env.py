"""Check the GPU environment for SoccerNarrate before a long run (v8.7). Each check prints OK / FAIL.

    1 torch + CUDA see the GPU (name, compute capability, memory)
    2 a bf16 matrix product runs on the GPU (the torch build has kernels for this GPU: B300 = Blackwell)
    3 flash-attn imports and runs (SoccerNarrate forces attn_implementation="flash_attention_2")
    4 decord reads a frame of a 720p video (--video)
    5 SoccerNarrate's inference module imports (--sn_repo)
    6 (--load_model) the model loads and its tokenizer counts a roster text

usage:
    python -m yes_flow.check_env --sn_repo /opt/SoccerNarrate --video "/data/SoccerNet/<game>/1_720p.mkv"
"""
import os
import sys
import time
import traceback
from argparse import ArgumentParser


def step(name, fn):
    t = time.time()
    try:
        out = fn()
        print(f"OK   {name} ({time.time() - t:.1f} s){': ' + str(out) if out else ''}", flush=True)
        return True
    except Exception as e:
        print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
        traceback.print_exc(limit=2)
        return False


def main(a):
    ok = True

    def gpu():
        import torch
        assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
        p = torch.cuda.get_device_properties(0)
        return (f"torch {torch.__version__} (CUDA {torch.version.cuda}), {p.name}, capability "
                f"{p.major}.{p.minor}, {p.total_memory / 1e9:.0f} GB, arch list {torch.cuda.get_arch_list()}")
    ok &= step("1 torch sees the GPU", gpu)

    def matmul():
        import torch
        x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(20):
            y = x @ x
        torch.cuda.synchronize()
        return f"{20 * 2 * 4096 ** 3 / (time.time() - t) / 1e12:.0f} TFLOP/s bf16"
    ok &= step("2 bf16 matmul on the GPU", matmul)

    def fa():
        import torch
        from flash_attn import __version__, flash_attn_func
        q = torch.randn(1, 512, 28, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 512, 4, 128, device="cuda", dtype=torch.bfloat16)
        out = flash_attn_func(q, k, k, causal=True)
        torch.cuda.synchronize()
        return f"flash-attn {__version__}, output {tuple(out.shape)}"
    ok &= step("3 flash-attn runs", fa)

    if a.video:
        def dec():
            import decord
            vr = decord.VideoReader(a.video, num_threads=1)
            f = vr[min(100, len(vr) - 1)].asnumpy()
            last = vr.get_frame_timestamp(len(vr) - 1)
            return f"{len(vr)} frames, {vr.get_avg_fps():.2f} fps, {f.shape[1]}x{f.shape[0]}, {float(last[1]) / 60:.1f} min"
        ok &= step("4 decord reads the video", dec)

    if a.sn_repo:
        def imp():
            os.environ.setdefault("FPS_MAX_FRAMES", "64")
            root = os.path.join(a.sn_repo, "streaming-vlm")
            for p in (root, os.path.join(root, "streaming_vlm")):
                sys.path.insert(0, p)
            from yes_flow.sn_compat import patch
            patch()
            from streaming_vlm.inference import inference as inf
            return f"MAX_PIXELS {inf.MAX_PIXELS}, MAX_TOKEN_PER_DURATION {inf.MAX_TOKEN_PER_DURATION}"
        ok &= step("5 SoccerNarrate inference imports", imp)

    if a.load_model and a.sn_repo:
        def load():
            from yes_flow.run_yes import SoccerNarrateBackend
            b = SoccerNarrateBackend(a.sn_repo, a.model_path)
            import torch
            text = "Chelsea line up in a 4-2-3-1 under Jose Mourinho: Thibaut Courtois in goal."
            return f"{b.count_tokens(text)} tokens for a sample roster line, GPU memory {torch.cuda.memory_allocated() / 1e9:.1f} GB"
        ok &= step("6 model loads", load)
    print("ALL OK" if ok else "SOME CHECKS FAILED (see above)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    p = ArgumentParser(description="Check the GPU environment for SoccerNarrate")
    p.add_argument("--sn_repo", default=None)
    p.add_argument("--video", default=None)
    p.add_argument("--load_model", action="store_true")
    p.add_argument("--model_path", default="JiaZihan1/SoccerNarrate-7B")
    main(p.parse_args())
