"""Pre-kickoff line-up from Labels-caption.json -> text for SoccerNarrate's --previous_text (C1, v8.7).

Only what is published before kick-off is read, through an allow-list of fields:
    teams, coaches, formation, starting XI (shirt number, name, position from the formation, captain), substitutes
    (sorted by shirt number: the file may list them in the order they came on), referee, venue, date.
Never read here: "facts" of each player (goals, cards, substitution minutes), "annotations" (the live text of the
match), "score", "attendance". Those are used only to score the output (yes_flow/evaluate.py).

The text goes into the "previous text" turn of SoccerNarrate. Its first 512 tokens are an attention sink that is
never evicted from the KV cache, so the roster stays visible for the whole half if it is shorter than that
(run_yes.py counts the tokens with the model's tokenizer and warns above --max_roster_tokens).

Styles (--roster_style):
    spoken      "Chelsea line up in a 4-2-3-1 under Jose Mourinho: Thibaut Courtois in goal; ..." (default: close to
                what a commentator says before kick-off, i.e. close to the previous-text turns seen in training)
    spoken_num  the same with shirt numbers ("number 19 Diego Costa"): numbers can be read on the shirts
    list        "Chelsea (4-2-3-1): 13 Thibaut Courtois (GK), 2 Branislav Ivanovic, ... Bench: ... Coach: ..."

usage (print the roster text of one game, with the leak check):
    python -m yes_flow.roster "dataset/caption-2024/england_epl/2014-2015/2015-02-21 - 18-00 Chelsea 1 - 1 Burnley"
"""
import json
import os
import re
import unicodedata
from argparse import ArgumentParser

STYLES = ("spoken", "spoken_num", "list")


def plain(s):
    """lower case, no accents: 'Özil' == 'Ozil'."""
    s = unicodedata.normalize("NFKD", (s or "").replace("ø", "o").replace("Ø", "O").replace("æ", "ae").replace("ß", "ss"))
    return "".join(ch for ch in s if not unicodedata.combining(ch)).lower().strip()


def load_caption(game_dir):
    path = os.path.join(game_dir, "Labels-caption.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _groups(tactic):
    """'1-4-2-3-1' -> [4, 2, 3, 1] (the goalkeeper '1' first is dropped)."""
    nums = [int(x) for x in re.findall(r"\d+", tactic or "")]
    if nums and nums[0] == 1 and sum(nums) == 11:
        nums = nums[1:]
    return nums if sum(nums) == 10 else []


def _position(index, groups):
    """lineup index 1..11 (1 = goalkeeper, then the units of the formation in order) -> GK / DF / MF / FW."""
    if index == 1:
        return "GK"
    if not groups or not index:
        return ""
    k, start = 0, 2
    for k, n in enumerate(groups):
        if index < start + n:
            break
        start += n
    return "DF" if k == 0 else "FW" if k == len(groups) - 1 else "MF"


def pre_kickoff(cap):
    """Labels-caption dict -> pre-kickoff facts only (allow-list). None if there is no line-up."""
    if not cap or not cap.get("lineup"):
        return None
    out = {"referee": (cap.get("referee_matched") or cap.get("referee") or [""])[0],
           "venue": (cap.get("venue") or [""])[0], "date": cap.get("gameDate", ""), "round": cap.get("round", "")}
    for side in ("home", "away"):
        team = (cap.get(side) or {}).get("name") or cap.get("gameHomeTeam" if side == "home" else "gameAwayTeam", "")
        lu = cap["lineup"].get(side) or {}
        groups = _groups(lu.get("tactic", ""))
        coach = (lu.get("coach") or [{}])[0]

        def player(p):
            return {"id": p.get("hash", ""), "name": p.get("long_name") or p.get("name", ""),
                    "short": p.get("short_name") or "", "number": str(p.get("shirt_number") or ""),
                    "captain": bool(p.get("captain")), "position": _position(p.get("lineup"), groups) if p.get("starting") else ""}

        starters = sorted((p for p in lu.get("players", []) if p.get("starting")), key=lambda p: p.get("lineup") or 99)
        subs = sorted((p for p in lu.get("players", []) if not p.get("starting")),
                      key=lambda p: int(p["shirt_number"]) if str(p.get("shirt_number", "")).isdigit() else 999)
        out[side] = {"team": team, "coach": coach.get("long_name") or coach.get("name", ""),
                     "formation": "-".join(map(str, groups)), "starters": [player(p) for p in starters],
                     "subs": [player(p) for p in subs]}
    return out


def _read_csv(path):
    import csv
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pre_kickoff_from_metadata(meta_dir):
    """(v8.28) The same pre-kickoff dict from a metadata folder (crawler/fifa_crawl.py, crawler/prepare_metadata.py or
    crawler/soccernet_adapter.py): a new match has no Labels-caption.json. Allow-list again: lineups.csv (name,
    number, position, starter / substitute, captain), staff.csv (head coaches, referee), match_info.csv (teams,
    formations, referee, stadium, date, matchday). Never read: score, attendance, events, goals. None if no line-up."""
    rows = _read_csv(os.path.join(meta_dir, "lineups.csv"))
    if not rows:
        return None
    info = {r["field"]: r["value"] for r in _read_csv(os.path.join(meta_dir, "match_info.csv"))
            if r.get("field") in ("home_team", "away_team", "home_tactics", "away_tactics", "referee", "stadium",
                                  "date_utc", "matchday", "stage", "home_head_coach", "away_head_coach")}
    staff = _read_csv(os.path.join(meta_dir, "staff.csv"))
    referee = info.get("referee") or next((r["name"] for r in staff if (r.get("role") or "").lower() == "referee"), "")
    out = {"referee": referee, "venue": info.get("stadium", ""), "date": info.get("date_utc", ""),
           "round": info.get("matchday") or info.get("stage", "")}
    for side in ("home", "away"):
        mine = [r for r in rows if r.get("side") == side]
        team = info.get(f"{side}_team") or (mine[0]["team"] if mine else "")
        coach = info.get(f"{side}_head_coach") or next(
            (r["name"] for r in staff if r.get("side") == side and r.get("role") == "head_coach"), "")

        def player(r):
            pos = (r.get("position") or "").upper()
            return {"id": r.get("id_player") or r.get("name", ""), "name": r.get("name", ""),
                    "short": r.get("short_name") or "", "number": str(r.get("shirt_number") or ""),
                    "captain": str(r.get("captain", "")).lower() == "true",
                    "position": pos if pos in ("GK", "DF", "MF", "FW") else ""}

        def num(r):
            return int(r["shirt_number"]) if str(r.get("shirt_number", "")).isdigit() else 999
        starters = [player(r) for r in mine if r.get("role") == "starter"]
        order = {"GK": 0, "DF": 1, "MF": 2, "FW": 3}
        starters.sort(key=lambda p: order.get(p["position"], 4))
        subs = [player(r) for r in sorted((r for r in mine if r.get("role") != "starter"), key=num)]
        groups = _groups(info.get(f"{side}_tactics", ""))
        out[side] = {"team": team, "coach": coach, "formation": "-".join(map(str, groups)), "starters": starters,
                     "subs": subs}
    return out


def _join(names):
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1] if names else ""


def roster_text(pk, style="spoken", with_subs=True):
    if style not in STYLES:
        raise ValueError(f"style {style} not in {STYLES}")
    parts = []
    for side in ("home", "away"):
        s = pk[side]
        if style == "list":
            def item(p):
                pos = f" ({p['position']})" if p["position"] == "GK" else ""
                cap = " (captain)" if p["captain"] else ""
                return f"{p['number']} {p['name']}{pos}{cap}".strip()
            txt = f"{s['team']}" + (f" ({s['formation']})" if s["formation"] else "") + ": " + \
                ", ".join(item(p) for p in s["starters"]) + "."
            if with_subs and s["subs"]:
                txt += " Bench: " + ", ".join(item(p) for p in s["subs"]) + "."
            if s["coach"]:
                txt += f" Coach: {s['coach']}."
            parts.append(txt)
            continue

        def nm(p):
            return f"number {p['number']} {p['name']}" if style == "spoken_num" and p["number"] else p["name"]
        by = {k: [nm(p) for p in s["starters"] if p["position"] == k] for k in ("GK", "DF", "MF", "FW")}
        units = []
        if by["GK"]:
            units.append(f"{_join(by['GK'])} in goal")
        if by["DF"]:
            units.append(f"{_join(by['DF'])} at the back")
        if by["MF"]:
            units.append(f"{_join(by['MF'])} in midfield")
        if by["FW"]:
            units.append(f"{_join(by['FW'])} up front")
        if not units:  # no formation: plain list
            units = [_join([nm(p) for p in s["starters"]])]
        head = f"{s['team']} line up" + (f" in a {s['formation']}" if s["formation"] else "") + \
            (f" under {s['coach']}" if s["coach"] else "")
        txt = f"{head}: " + "; ".join(units) + "."
        cap = [p["name"] for p in s["starters"] if p["captain"]]
        if cap:
            txt += f" {cap[0]} is the captain."
        if with_subs and s["subs"]:
            txt += " On the bench: " + _join([nm(p) for p in s["subs"]]) + "."
        parts.append(txt)
    if pk.get("referee"):
        parts.append(f"The referee is {pk['referee']}.")
    return " ".join(parts)


LEAK = re.compile(r"\d+\s*'|(?<!in )\b(goals?|scored?|scorer|assist\w*|yellow|red card|booked|substitut\w*|came on|"
                  r"replaced|half-time|full-time|\d+\s*[-:]\s*\d+)\b", re.I)


def leak_check(text):
    """The roster text must not say anything about the match itself (minutes, goals, cards, changes, score).
    Raises ValueError. Formations ('4-2-3-1') are allowed: they have 3+ numbers."""
    for m in LEAK.finditer(text):
        span = m.group(0)
        if re.fullmatch(r"\d+\s*[-:]\s*\d+", span):  # part of a formation like 4-2-3-1 ?
            around = text[max(0, m.start() - 3): m.end() + 3]
            if re.search(r"\d-\d-\d", around):
                continue
        raise ValueError(f"roster text says something about the match: '{span}' in ...{text[max(0, m.start() - 40): m.end() + 40]}...")
    return True


def people(pk):
    """[{id, side, team, role, name, short, number, starting}] of everyone named in the roster (players, coaches,
    referee): the names a commentator may say for this game."""
    out = []
    for side in ("home", "away"):
        s = pk[side]
        for role, lst in (("starter", s["starters"]), ("sub", s["subs"])):
            for p in lst:
                out.append({"id": p["id"], "side": side, "team": s["team"], "role": role, "name": p["name"],
                            "short": p["short"], "number": p["number"]})
        if s["coach"]:
            out.append({"id": f"coach_{side}", "side": side, "team": s["team"], "role": "coach", "name": s["coach"],
                        "short": s["coach"].split()[-1], "number": ""})
    if pk.get("referee"):
        out.append({"id": "referee", "side": "", "team": "", "role": "referee", "name": pk["referee"],
                    "short": pk["referee"].split()[-1], "number": ""})
    return out


def approx_tokens(text):
    return int(len(text) / 3.6) + 1  # English with names: about 3.6 characters per Qwen token (run_yes.py counts exactly)


def main(args):
    cap = load_caption(args.game_dir)
    if cap is None:
        raise SystemExit(f"no Labels-caption.json in {args.game_dir}")
    pk = pre_kickoff(cap)
    for style in STYLES if args.style == "all" else [args.style]:
        text = roster_text(pk, style, with_subs=not args.no_subs)
        leak_check(text)
        print(f"--- {style} (~{approx_tokens(text)} tokens, leak check OK)\n{text}\n")
    print(f"{len(people(pk))} people in the roster")


if __name__ == "__main__":
    p = ArgumentParser(description="Pre-kickoff roster text of one SoccerNet game (C1)")
    p.add_argument("game_dir", help="folder with Labels-caption.json")
    p.add_argument("--style", default="all", help="spoken | spoken_num | list | all")
    p.add_argument("--no_subs", action="store_true")
    main(p.parse_args())
