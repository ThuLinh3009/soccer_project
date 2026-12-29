"""FP8 weights for SoccerNarrate-7B (v8.65): the model their code loads (Qwen2.5-VL-7B, bf16) is changed in place
after loading. No retraining, no calibration data, no new checkpoint on disk.

What is quantised (default): the 196 nn.Linear of the 28 decoder layers of the language model (q, k, v, o, gate, up,
down). Kept in bf16: the vision encoder (--scope llm_vision quantises it too), lm_head (--lm_head), embeddings, norms,
and every layer whose in/out size is not a multiple of 16 (FP8 matrix products need it).

Modes
    w8a8  weights in float8_e4m3fn + activations quantised at each call -> FP8 matrix product (torch._scaled_mm).
          Half the bytes to read per token, FP8 tensor cores for the prefill. The mode to test.
    w8    weights only in FP8, turned back to bf16 at each call: less memory, no faster (for comparison)
Scales
    row     one scale per output row of W and one per token of x (finer; needs a GPU / torch that has row-wise
            _scaled_mm)
    tensor  one scale for all of W and one for all of x
    auto    row if a self-test on the GPU passes, else tensor
Implementations
    torchao  torchao.quantization.quantize_ (Float8DynamicActivationFloat8WeightConfig / Float8WeightOnlyConfig)
    native   FP8Linear below (torch._scaled_mm), no extra package
    auto     torchao if it imports and passes the self-test, else native

FP8 needs compute capability 8.9 or more: L4, L40S (Ada), H100 (Hopper). Not T4 / A100.
"""
import gc
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

FP8 = getattr(torch, "float8_e4m3fn", None)
FP8_MAX = 448.0
DECODER_MARK = ".layers."      # model.language_model.layers.<i>.self_attn.q_proj ...
VISION_MARK = "visual"


def gpu_has_fp8():
    return bool(torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9) and FP8 is not None)


def pick_layers(model, scope="llm", lm_head=False):
    """Names of the nn.Linear to quantise, and the ones left out (name, why)."""
    take, skip = [], []
    for name, m in model.named_modules():
        if not isinstance(m, nn.Linear):
            continue
        parts = name.split(".")
        vision = VISION_MARK in parts
        head = parts[-1] == "lm_head"
        if head and not lm_head:
            skip.append((name, "lm_head"))
        elif vision and scope != "llm_vision":
            skip.append((name, "vision"))
        elif not vision and not head and DECODER_MARK not in f".{name}.":
            skip.append((name, "not a decoder layer"))
        elif m.in_features % 16 or m.out_features % 16:
            skip.append((name, f"size {m.in_features}x{m.out_features} not a multiple of 16"))
        else:
            take.append(name)
    return take, skip


class _WeightInfo:
    """What callers read from layer.weight (their attention reads q_proj.weight.dtype)."""
    def __init__(self, dtype, device, shape):
        self.dtype, self.device, self.shape = dtype, device, torch.Size(shape)


class FP8Linear(nn.Module):
    """y = x W^T + b, W in float8_e4m3fn with its scales; x quantised per token (row) or per tensor at each call.
    emulate=True: the same numbers without torch._scaled_mm (CPU tests): x and W are turned back to float and
    multiplied, so the result shows the rounding of FP8 but not its speed."""

    def __init__(self, lin, mode="w8a8", rowwise=True, emulate=False):
        super().__init__()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.mode, self.rowwise, self.emulate = mode, rowwise, emulate
        self.out_dtype = lin.weight.dtype
        w = lin.weight.data.float()
        amax = (w.abs().amax(dim=1, keepdim=True) if rowwise else w.abs().amax()).clamp(min=1e-12)
        scale = amax / FP8_MAX
        self.register_buffer("weight_fp8", (w / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8))
        # _scaled_mm: scale_b is (1, N) row-wise, a 0-d tensor per tensor
        self.register_buffer("weight_scale", scale.reshape(1, -1).contiguous() if rowwise else scale.reshape(()))
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.data.clone(), requires_grad=False)

    @property
    def weight(self):
        return _WeightInfo(self.out_dtype, self.weight_fp8.device, (self.out_features, self.in_features))

    def extra_repr(self):
        return f"{self.in_features}, {self.out_features}, mode={self.mode}, rowwise={self.rowwise}"

    def _w_float(self):
        s = self.weight_scale.reshape(-1, 1) if self.rowwise else self.weight_scale
        return self.weight_fp8.float() * s

    def forward(self, x):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        if self.mode == "w8":
            y = F.linear(x2, self._w_float().to(x.dtype), None)
        else:
            m = x2.shape[0]
            xf = x2.float()
            pad = (-m) % 16  # _scaled_mm wants both sizes of x to be multiples of 16
            if pad:
                xf = F.pad(xf, (0, 0, 0, pad))
            amax = xf.abs().amax(dim=1, keepdim=True) if self.rowwise else xf.abs().amax()
            sa = amax.clamp(min=1e-12) / FP8_MAX
            xq = (xf / sa).clamp(-FP8_MAX, FP8_MAX).to(FP8)
            if self.emulate:
                y = (xq.float() * sa) @ self._w_float().t()
                y = y.to(x.dtype)
            else:
                y = torch._scaled_mm(xq, self.weight_fp8.t(), scale_a=sa, scale_b=self.weight_scale,
                                     out_dtype=x.dtype)
            y = y[:m]
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y.reshape(*shape[:-1], self.out_features)


def _swap(model, name, new):
    parent_name, _, child = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child, new)


def _native(model, names, mode, rowwise, emulate=False):
    for name in names:
        lin = model.get_submodule(name)
        _swap(model, name, FP8Linear(lin, mode=mode, rowwise=rowwise, emulate=emulate))
        del lin


def _torchao_cfg(mode, rowwise):
    import torchao.quantization as tq
    if mode == "w8":
        return tq.Float8WeightOnlyConfig()
    try:
        from torchao.quantization import PerRow, PerTensor
    except ImportError:
        from torchao.quantization.granularity import PerRow, PerTensor
    return tq.Float8DynamicActivationFloat8WeightConfig(granularity=PerRow() if rowwise else PerTensor())


def _torchao(model, names, mode, rowwise):
    from torchao.quantization import quantize_
    sel = set(names)
    quantize_(model, _torchao_cfg(mode, rowwise), filter_fn=lambda m, fqn: isinstance(m, nn.Linear) and fqn in sel)


def self_test(impl, mode, rowwise, device="cuda", emulate=False):
    """A small bf16 layer quantised the same way, run on this GPU: (ok, relative error or the error message)."""
    try:
        torch.manual_seed(0)
        lin = nn.Linear(256, 512, bias=True).to(device=device, dtype=torch.bfloat16)
        x = torch.randn(3, 5, 256, device=device, dtype=torch.bfloat16)
        ref = lin(x).float()
        box = nn.Sequential()
        box.add_module("layers", nn.Sequential(lin))  # name "layers.0": like a decoder layer
        if impl == "torchao":
            _torchao(box, ["layers.0"], mode, rowwise)
        else:
            _native(box, ["layers.0"], mode, rowwise, emulate=emulate)
        with torch.no_grad():
            y = box(x).float()
        if device == "cuda":
            torch.cuda.synchronize()
        err = ((y - ref).norm() / ref.norm()).item()
        return err < 0.08, round(err, 4)
    except Exception as e:  # noqa: BLE001 (any failure = this combination cannot be used here)
        return False, f"{type(e).__name__}: {str(e)[:200]}"


def quantize(model, mode="w8a8", impl="auto", granularity="auto", scope="llm", lm_head=False, emulate=False,
             log=print):
    """Quantise the model in place. Returns what was done (for quant.json)."""
    if mode not in ("w8a8", "w8"):
        raise ValueError(f"mode {mode}")
    if FP8 is None:
        raise RuntimeError(f"torch {torch.__version__} has no float8_e4m3fn")
    device = "cpu" if emulate else "cuda"
    if not emulate and not gpu_has_fp8():
        name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
        raise RuntimeError(f"FP8 needs compute capability >= 8.9 (L4, L40S, H100); this is {name}")
    names, skipped = pick_layers(model, scope, lm_head)
    if not names:
        raise RuntimeError("no layer to quantise: the module names are not those of Qwen2.5-VL")
    impls = ["torchao", "native"] if impl == "auto" else [impl]
    if emulate:
        impls = ["native"]
    rows = [True, False] if granularity == "auto" else [granularity == "row"]
    tried, chosen = [], None
    for im in impls:
        for rw in rows:
            ok, err = self_test(im, mode, rw, device=device, emulate=emulate)
            tried.append({"impl": im, "rowwise": rw, "ok": ok, "error": err})
            log(f"fp8 self-test {im} {'row' if rw else 'tensor'}: {'OK' if ok else 'no'} ({err})")
            if ok:
                chosen = (im, rw)
                break
        if chosen:
            break
    if not chosen:
        raise RuntimeError(f"no FP8 implementation works here: {tried}")
    im, rw = chosen
    mem0 = torch.cuda.memory_allocated() if device == "cuda" else 0
    params0 = sum(model.get_submodule(n).weight.numel() for n in names)
    t = time.time()
    with torch.no_grad():
        if im == "torchao":
            _torchao(model, names, mode, rw)
        else:
            _native(model, names, mode, rw, emulate=emulate)
    gc.collect()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    mem1 = torch.cuda.memory_allocated() if device == "cuda" else 0
    info = {"mode": mode, "impl": im, "granularity": "row" if rw else "tensor", "scope": scope, "lm_head": lm_head,
            "layers": len(names), "params_fp8_M": round(params0 / 1e6, 1), "skipped": len(skipped),
            "skipped_why": sorted({w for _, w in skipped}), "self_tests": tried, "seconds": round(time.time() - t, 1),
            "gpu_mem_before_GB": round(mem0 / 1e9, 2), "gpu_mem_after_GB": round(mem1 / 1e9, 2)}
    log(f"fp8: {len(names)} layers ({info['params_fp8_M']} M weights) -> {mode} {im} {info['granularity']} in "
        f"{info['seconds']} s; GPU memory {info['gpu_mem_before_GB']} -> {info['gpu_mem_after_GB']} GB")
    return info


def label(info):
    """'fp8 w8a8 torchao row' / 'bf16'."""
    return f"fp8 {info['mode']} {info['impl']} {info['granularity']}" if info else "bf16"
