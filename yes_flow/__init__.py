"""Yes flow v8.7: SoccerNarrate-7B on the SoccerNet 720p videos, roster grounding (C1), events for the scheduler.

Modules:
    games.py         lists of games (the 45 SoccerNarrate eval games, a fixed test subset, all games on disk)
    roster.py        pre-kickoff line-up of Labels-caption.json -> text for --previous_text (no in-match facts)
    run_yes.py       batch runner: one model load, one .vtt per half, resume after a crash, manifest, Drive sync
    vtt.py           read the .vtt files written by SoccerNarrate
    yes_events.py    .vtt -> per-second chunks with an event type and a priority P1-P5 (causal: text up to t only)
    names.py         player-name mentions, phonetic match to the roster, name check (C1 part 2)
    evaluate.py      name metrics (R0 / C1, with and without the check) and event detection vs Labels-v2
"""
