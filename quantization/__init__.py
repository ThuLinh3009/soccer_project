"""Quantised SoccerNarrate-7B (v8.65): the authors' weights, converted at load time (FP8), no retraining.

    fp8.py         FP8 linear layers (torchao, or our own torch._scaled_mm layer) for the language model
    profiler.py    where the time of one video second goes: vision encoder, prefill, decode
    run_sn_fp8.py  pipeline.yes_run with the quantised model (same decoding, resume, timing.json)
    compare.py     one half against the labels: runs side by side (events, precision, latency, speed, memory)
"""
VERSION = "quant-v8.65"
