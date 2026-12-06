"""Length of a video (copy of yes_flow/run_yes.video_seconds, v8.25)."""


def video_seconds(path):
    """Length of a video in seconds. PyAV first: it reads only the container header (fast, also over a Drive mount);
    decord builds a frame index of the whole file (slow over a network mount)."""
    try:
        import av
        with av.open(path) as c:
            if c.duration:
                return c.duration / 1e6
            s = c.streams.video[0]
            if s.duration:
                return float(s.duration * s.time_base)
    except Exception:
        pass
    try:
        import decord
        vr = decord.VideoReader(path, num_threads=1)
        last = vr.get_frame_timestamp(len(vr) - 1)
        return float(last[1] if len(last) >= 2 else last[0])
    except Exception:
        return None
