"""yes_spot (v8.59): a second model in the YES flow that decides WHICH event happens and WHEN.

E2E-Spot (Hong et al., ECCV 2022, https://github.com/jhong93/spot, BSD-3), checkpoint soccer_rny008gsm_gru_rgb of
https://github.com/jhong93/e2e-spot-models: SoccerNet-v2, the 17 classes of Labels-v2, trained on the TRAIN split
only (valid only to pick the epoch). The test games (e.g. Newcastle Utd 2-2 Chelsea) were never seen: no leak.
The checkpoint soccer_challenge_* (trained on train + valid + test) must NOT be scored on SoccerNet test games.

The code of E2E-Spot is imported from ../third_party/spot, never changed (see spot.py for the two runtime fixes).
SoccerNarrate stays the voice of the events. (v8.62) fuse.py joins both for the YES flow (run_fused.py: the local
NO flow and voice of no_flow_local, unchanged).
"""
VERSION = "spot-v8.62"
