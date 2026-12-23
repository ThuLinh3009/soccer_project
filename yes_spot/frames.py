"""(v8.59) Frames for E2E-Spot, as its own frames_as_jpg_soccernet.py makes them (the model was trained on these):
one frame every int(fps / 2) video frames (25 fps -> every 12th -> 2.083 frames/s), resized to 398 x 224, jpg by
OpenCV, <out>/000000.jpg ..., and <out>/fps.txt = the effective frame rate. Frame i is at i / fps s of video.

    python -m yes_spot.frames --video ".../1_720p.mkv" --out ".../frames/1"
"""
import os
import time
from argparse import ArgumentParser

W, H = 398, 224


def extract(video, out, sample_fps=2, start_s=0.0, end_s=0.0):
    """-> effective fps. Resumable: a folder with fps.txt is done (end_s: stop there, 0 = whole video)."""
    import cv2
    fps_path = os.path.join(out, "fps.txt")
    if os.path.exists(fps_path):
        return float(open(fps_path).read())
    os.makedirs(out, exist_ok=True)
    vc = cv2.VideoCapture(video)
    if not vc.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = vc.get(cv2.CAP_PROP_FPS)
    stride = max(1, int(fps / sample_fps))
    out_fps = fps / stride
    last = int(end_s * fps) if end_s else None
    i = n = 0
    t0 = time.time()
    while True:
        if last is not None and i >= last:
            break
        if i % stride == 0:
            ok, frame = vc.read()
            if not ok:
                break
            if frame.shape[0] != H or frame.shape[1] != W:
                frame = cv2.resize(frame, (W, H))
            cv2.imwrite(os.path.join(out, f"{n:06d}.jpg"), frame)
            n += 1
            if n % 1000 == 0:
                print(f"  {n} frames ({n / out_fps / 60:.1f} min of video) in {time.time() - t0:.0f} s", flush=True)
        else:
            if not vc.grab():
                break
        i += 1
    vc.release()
    with open(fps_path, "w") as f:
        f.write(str(out_fps))
    print(f"{video}: {n} frames at {out_fps:.4f} fps (stride {stride} of {fps:g}) in {time.time() - t0:.0f} s")
    return out_fps


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--end_s", type=float, default=0.0)
    a = p.parse_args()
    extract(a.video, a.out, end_s=a.end_s)
