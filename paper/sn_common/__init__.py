"""What the paper code (paper/server, paper/baseline_yes) needs from the rest of the repository, copied here at
v8.25 so that paper/ runs on its own and does not change when yes_flow/ changes:
    games.py      game lists (yes_flow/games.py)
    sn_compat.py  the transformers 4.57.1 compatibility fix for SoccerNarrate's code (yes_flow/sn_compat.py)
    vtt.py        reading .vtt files (yes_flow/vtt.py)
    media.py      video length (yes_flow/run_yes.video_seconds)
    lists/        snarr_eval_45 (test 45), snarr_train (392 training games), split3_val45, split3_train
"""
