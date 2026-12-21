"""(v8.55) voice/tts_v2.py (unchanged) places the clips with shorter pauses between the lines.

The v8.54 run had 1.65 s of silence between two lines on average (up to 3.9 s): tts_v2 starts a line that follows
the previous one at math.ceil(prev_end + pause), the next WHOLE second (0-1 s more), and when a run of lines ends
early it spreads the time left over the pauses, up to --spread 2 s more each. Here, in this process only:
- tts_v2's `math.ceil` rounds up to 0.05 s instead of 1 s;
- the pause and the spread come from the caller (no_flow_local/run_fill_local.py --tts_pause / --tts_spread).
The silences that are left (a line that must wait for its time: a yes event, the clock) are filled with more
no lines by the caller (run_fill_local.local_run_voice).

usage: python -m no_flow_local.tts_place <the options of voice/tts_v2.py>
"""
import math
import sys

STEP = 0.05


class FineMath:
    """math, with ceil to the next STEP seconds (tts_v2 uses it only for times)"""

    def __getattr__(self, name):
        return getattr(math, name)

    @staticmethod
    def ceil(x):
        return round(math.ceil(round(x / STEP, 6)) * STEP, 2)


def main(argv=None):
    from voice import tts_v2 as T
    from no_flow_local.oldmain import args_of
    T.math = FineMath()
    T.main(args_of(T, sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    main()
