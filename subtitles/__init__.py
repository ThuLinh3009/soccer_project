"""Subtitles of the AI commentary (v8.66): what the viewer hears, on the screen, at the time it is heard.

    make_subs.py   video/audio_timeline.json (voice/tts_v2.py) -> .srt / .ass per half and for the whole match,
                   optional video with a subtitle track (soft) or with the text drawn on the picture (burn)
    notebooks/colab_subs_v8.67.ipynb   the same on Colab for an output already on Drive (default: v8.63 fused): text drawn
                                       on the picture of the whole match (GPU NVENC, else CPU)
"""
VERSION = "subs-v8.67"
