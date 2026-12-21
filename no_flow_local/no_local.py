"""(v8.51) commentary/no_flow_v2.py with a LOCAL LLM, without changing that file. (v8.54) The FILL facts are
chosen by no_flow_local/fill_rotation.py (fewer repeats, no silence; --old_filler = the old choice). (v8.55) The
facts are said right and two more checks reject wrong answers (run_no_flow, no_flow_local/fact_fix.py).

no_flow_v2 --llm openrouter makes its client with api.openai_client.OpenRouterChat(read_key("OPENROUTER_API_KEY"),
min_interval=...) and then only calls client.text(...). Here both names are replaced, in this process only, by the
local client of no_flow_local/llm_local.py: same prompts, same checks of every answer (numbers, names, length,
banned words, live words), same fall-back to the template line, same output. No key is read, nothing is sent out.

usage (the options after -- go to commentary/no_flow_v2.py as they are):
    python -m no_flow_local.no_local --llm_backend vllm --llm_url http://127.0.0.1:8000/v1 -- \
        --metadata "<metadata>/<game>" --half_lengths 2760,2880 --no_events --live --continuous \
        --llm openrouter --openai_model Qwen/Qwen3-4B-Instruct-2507 --rpm 0 --fill_llm --out_dir "<out>/no"
"""
import json
import os
import sys
from argparse import ArgumentParser

from no_flow_local import VERSION
from no_flow_local.llm_local import DEFAULT_URL, HFChat, LocalChat


def value(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else default


CLIP_EDGE = 0.15  # s of a clip around its words once cut (voice/tts_v2.py trim keeps 0.05 s at each end)


def run_no_flow(rest, old_filler=False):
    """(v8.55) commentary/no_flow_v2.py main() with `rest` as its options, in this process, with:
    - the FILL facts of no_flow_local/fill_rotation.py (v8.54: fewer repeats, no silence; v8.55: facts said right,
      one piece of information once) unless old_filler;
    - two more checks of every LLM answer (no_flow_local/fact_fix.py): a player or coach put with the other team,
      a count the fact does not give. A rejected answer is replaced by the fact itself, as for the old checks.
    The old file is imported and its functions replaced here only (oldmain.args_of reads its options)."""
    from collections import Counter
    from commentary import no_flow_v2 as NF
    from commentary import script_v2 as S
    from commentary.script_v2 import MatchContext
    from no_flow_local import fact_fix as FF
    from no_flow_local.oldmain import args_of
    saved = (S.Filler, NF.build_schedule, NF.fill_continuous, NF.check)
    timing = (S.speech_len, NF.speech_len, S.LEAD)
    # (v8.55) a line lasts its words / --wps: script_v2 adds 1 s to every line (speech_len) and keeps 0.5 s at each end
    # of a slot (LEAD) for the delay of an API voice. The local clips are cut at both ends (0.05 s kept): with that
    # second the schedule ran ~6 min early per half and voice/tts_v2.py spread it as silences
    S.LEAD = CLIP_EDGE

    def speech_len(text):
        return CLIP_EDGE + S.word_count(text) / S.WORDS_PER_SECOND

    S.speech_len = NF.speech_len = speech_len
    filler = None
    if not old_filler:
        from no_flow_local.fill_rotation import install
        filler = install(NF)
        filler.last = None
        print(f"[{VERSION}] FILL facts: no_flow_local/fill_rotation.py (a fact comes back only after --fill_reuse "
              f"{value(rest, '--fill_reuse', '1500')} s or when every fact has been said)")
    args = args_of(NF, rest)
    roster = FF.Roster(MatchContext(args.metadata, live=args.live))
    new_reasons = Counter()
    team_words = roster.allowed_words()

    def check(answer, message, fact, phase, budget=None, names=None, live=False):
        why = saved[3](answer, message, fact, phase, budget, names, live=live)
        if not why and answer:
            why = (roster.wrong_team(answer, fact) or roster.other_club(answer, fact)
                   or FF.unsupported_count(answer, fact)
                   or FF.unsupported_names(answer, f"{fact} {message!s}", team_words))
            if why:
                new_reasons[why.split(" (")[0].split(" '")[0]] += 1
        return why

    NF.check = check
    try:
        NF.main(args)
    finally:
        S.Filler, NF.build_schedule, NF.fill_continuous, NF.check = saved
        S.speech_len, NF.speech_len, S.LEAD = timing
        if filler is not None and filler.last is not None:
            print(f"[{VERSION}] FILL facts: {filler.last.ways} (rotation = the old turn of topics, new_fact = a fact "
                  f"never said, oldest_again = every fact said: the one said longest ago)")
            print(f"[{VERSION}] facts fixed: {filler.last.fixes} (wording = 'met 5 times', '(1)', 'International'; "
                  f"subject_added = a Wikipedia sentence given its subject; not_said = no subject to give it)")
        print(f"[{VERSION}] answers rejected by the v8.55-v8.56 checks: {dict(new_reasons) or 'none'}")
    return filler


def main():
    if "--" not in sys.argv:
        raise SystemExit("usage: python -m no_flow_local.no_local [local options] -- [no_flow_v2 options]")
    cut = sys.argv.index("--")
    p = ArgumentParser(description="no_flow_v2 with a local LLM")
    p.add_argument("--llm_backend", choices=["vllm", "hf"], default="vllm")
    p.add_argument("--llm_url", default=DEFAULT_URL)
    p.add_argument("--llm_model_path", default=None, help="hf: a local folder of the weights (default: the model id)")
    p.add_argument("--llm_seed", type=int, default=0)
    p.add_argument("--old_filler", action="store_true",
                   help="(v8.54) the old choice of the FILL facts (topics in equal turns: small topics repeat)")
    a = p.parse_args(sys.argv[1:cut])
    rest = sys.argv[cut + 1:]
    if value(rest, "--llm") != "openrouter":
        raise SystemExit("give --llm openrouter to no_flow_v2: its OpenRouter client is the one replaced here")

    if a.llm_backend == "vllm":
        client = LocalChat(url=a.llm_url, seed=a.llm_seed)
    else:
        client = HFChat(model_path=a.llm_model_path, seed=a.llm_seed)

    import api.gemini_client as G
    import api.openai_client as O
    O.OpenRouterChat = lambda *args, **kw: client       # the client no_flow_v2 makes
    G.read_key = lambda env="GEMINI_API_KEY": "local"   # no key needed (none is read from the environment)
    print(f"[{VERSION}] NO flow with a LOCAL LLM: {value(rest, '--openai_model')} ({a.llm_backend}"
          f"{' ' + a.llm_url if a.llm_backend == 'vllm' else ''}); the 'OpenRouter' lines below are this local model")

    try:
        run_no_flow(rest, old_filler=a.old_filler)
    finally:
        if client.calls:
            print(f"[{VERSION}] local LLM: {client.calls} answers, {client.seconds / client.calls:.2f} s each, "
                  f"{client.seconds / 60:.1f} min in all")

    # the pool says which model wrote it (no_flow_v2 writes "openrouter")
    game = os.path.basename(os.path.normpath(value(rest, "--metadata")))
    pool = os.path.join(value(rest, "--out_dir", os.path.join("outputs", "no_flow_v2")), game,
                        "commentary_timeline.json")
    if os.path.exists(pool):
        with open(pool, encoding="utf-8") as f:
            data = json.load(f)
        data.update({"llm": f"local-{a.llm_backend}", "local_version": VERSION,
                     "llm_seconds_per_answer": round(client.seconds / client.calls, 3) if client.calls else None})
        with open(pool, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
