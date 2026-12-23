"""(v8.59) E2E-Spot on the frames of one half -> a score per frame and class -> events.

The model code is imported from ../third_party/spot (git clone https://github.com/jhong93/spot), unchanged. Two
runtime fixes, only in this process:
  - model/impl/gsm.py builds its zero padding with the legacy torch.cuda.FloatTensor: replaced by torch.zeros on the
    model's device (same zeros, same shape; also works without CUDA);
  - timm.create_model(..., pretrained=True) would download ImageNet weights that the checkpoint overwrites anyway:
    pretrained=False.
timm must be 0.6.x (the model code uses timm.models.layers of that time; 0.6.13 loads the checkpoint with 0 missing /
0 unexpected keys).

Inference as the author's test_e2e.py (offline): clips of 100 frames, overlap 50, the first clip starts 5 frames
before the video (zero padding), the scores of the clips covering a frame are averaged; softmax over 18 classes
(0 = background, then the 17 Labels-v2 names sorted, as parse_soccernet.py writes class.txt).

--lookahead N (live): each frame is scored only by a clip that ends at most N frames after it (steps of --live_step
frames): what a live system knows N frames (N / 2.08 s) after the frame. Default: offline (up to 50 frames ahead).

Events: per class, the peaks of the score >= --threshold, --nms_s apart (greedy NMS on the frame scores).
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # the folder that holds soccernet-caption-deltalab
SPOT_DIR = os.path.join(ROOT, "third_party", "spot")
MODEL_DIR = os.path.join(ROOT, "third_party", "e2e_spot_models", "soccer_rny008gsm_gru_rgb")
CLASSES = sorted(["Ball out of play", "Clearance", "Corner", "Direct free-kick", "Foul", "Goal", "Indirect free-kick",
                  "Kick-off", "Offside", "Penalty", "Red card", "Shots off target", "Shots on target", "Substitution",
                  "Throw-in", "Yellow card", "Yellow->red card"])
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def load_model(model_dir=MODEL_DIR, spot_dir=SPOT_DIR, device=None):
    import torch
    import timm
    if not os.path.isdir(os.path.join(spot_dir, "model")):
        raise SystemExit(f"no E2E-Spot code in {spot_dir}: git clone https://github.com/jhong93/spot {spot_dir}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if spot_dir not in sys.path:
        sys.path.insert(0, spot_dir)
    orig = timm.create_model
    timm.create_model = lambda name, pretrained=False, **kw: orig(name, pretrained=False, **kw)
    try:
        import train_e2e as T
        import model.impl.gsm as G  # its zero padding: torch.cuda.FloatTensor (legacy) -> zeros on the device
        G.ftens = lambda *shape: torch.zeros(*shape, device=device)
        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        assert cfg["dataset"] == "soccernetv2" and cfg["num_classes"] == 17, cfg
        m = T.E2EModel(cfg["num_classes"] + 1, cfg["feature_arch"], cfg["temporal_arch"], clip_len=cfg["clip_len"],
                       modality=cfg["modality"], device=device)
    finally:
        timm.create_model = orig
    ckpt = sorted(glob.glob(os.path.join(model_dir, "checkpoint_*.pt")))[-1]
    sd = torch.load(ckpt, map_location=device, weights_only=True)
    r = m._model.load_state_dict(sd, strict=True)
    print(f"E2E-Spot {os.path.basename(model_dir)}/{os.path.basename(ckpt)} on {device} ({r})", flush=True)
    return m, cfg, device


def read_frame(path):
    import cv2
    img = cv2.imread(path)[:, :, ::-1].astype(np.float32) / 255.0  # BGR -> RGB, as torchvision.io.read_image
    return (img.transpose(2, 0, 1) - MEAN) / STD


class Frames:
    """the jpg frames of one half, read on demand, the last few kept"""

    def __init__(self, frame_dir):
        self.dir = frame_dir
        self.fps = float(open(os.path.join(frame_dir, "fps.txt")).read())
        self.n = len(glob.glob(os.path.join(frame_dir, "*.jpg")))
        self.cache = {}

    def clip(self, start, length):
        """frames [start, start + length) as (length, 3, 224, 398); outside the video: zeros (as the author pads)"""
        out = np.zeros((length, 3, 224, 398), np.float32)
        for k, i in enumerate(range(start, start + length)):
            if 0 <= i < self.n:
                if i not in self.cache:
                    self.cache[i] = read_frame(os.path.join(self.dir, f"{i:06d}.jpg"))
                out[k] = self.cache[i]
        for i in [i for i in self.cache if i < start]:
            del self.cache[i]
        return out


def infer(model, cfg, frames, lookahead=None, live_step=10, pad=5, log_every=20):
    """-> scores (n_frames, 18), seconds of compute per clip"""
    L = cfg["clip_len"]
    scores = np.zeros((frames.n, len(CLASSES) + 1), np.float32)
    support = np.zeros(frames.n, np.float32)
    if lookahead is None:  # offline, as test_e2e.py: overlap L/2
        starts = list(range(-pad, max(1, frames.n - L // 2), L - L // 2))
        keep = lambda s: (max(0, s), min(frames.n, s + L))
    else:  # live: the clip ends `lookahead` frames after the frames it scores
        ends = list(range(live_step, frames.n + live_step, live_step))
        starts = [e + lookahead - L for e in ends]
        keep = lambda s: (max(0, s + L - lookahead - live_step), min(frames.n, s + L - lookahead))
    t0, took = time.time(), []
    for k, s in enumerate(starts):
        t1 = time.time()
        x = frames.clip(s, L)
        _, p = model.predict(x, use_amp=False)
        p = p[0]
        a, b = keep(s)
        if b > a:
            scores[a:b] += p[a - s:b - s]
            support[a:b] += 1
        took.append(time.time() - t1)
        if (k + 1) % log_every == 0 or k + 1 == len(starts):
            done = (k + 1) / len(starts)
            print(f"  clip {k + 1}/{len(starts)}: {np.mean(took):.1f} s/clip, {(time.time() - t0) / 60:.1f} min, "
                  f"~{(time.time() - t0) * (1 / done - 1) / 60:.0f} min left", flush=True)
    support[support == 0] = 1
    return scores / support[:, None], float(np.mean(took)) if took else 0.0


def events(scores, fps, threshold=0.5, nms_s=10.0, nms_by_class=None):
    """per class: greedy NMS on the frame scores -> [{t, label, score}] sorted by time"""
    out = []
    for c, name in enumerate(CLASSES, 1):
        s = scores[:, c].copy()
        w = int(round((nms_by_class or {}).get(name, nms_s) * fps / 2))
        while s.size and s.max() >= threshold:
            i = int(s.argmax())
            out.append({"t": round(i / fps, 2), "frame": i, "label": name, "score": round(float(s[i]), 3)})
            s[max(0, i - w):i + w + 1] = -1
    return sorted(out, key=lambda e: e["t"])
