"""SoccerNet Labels-caption.json -> a metadata folder for the no flow (commentary/no_flow_v2.py), v8.7.

Writes the same CSV files as crawler/fifa_crawl.py so that MatchContext reads a SoccerNet game like a FIFA one:
    match_info.csv      competition, season, matchday / stage, stadium, city, date, referee, teams, formations
    staff.csv           head coaches
    lineups.csv         starters and substitutes (shirt number, name, position from the formation, captain)
    teams.csv           the two teams
    form.csv, head_to_head.csv, standings_before.csv: empty (Labels-caption has none; football-data.co.uk later)
Check-only files (never read in --live mode, only by the leak check at the end of no_flow_v2.py):
    goals.csv, events.csv (goals, cards, substitutions from the "facts" of the players), and in match_info.csv
    the post-match fields (score, attendance), blanked by MatchContext(live=True).

The pre-kickoff part goes through yes_flow/roster.pre_kickoff (allow-list), the same as the yes flow's roster.

usage:
    python -m crawler.soccernet_adapter --labels_root /data/SoccerNet --games eval --out /data/no_meta
    -> /data/no_meta/<league>_<season>/<match>/match_info.csv ... (+ half_lengths.txt with --video_root)
"""
import csv
import os
import re
from argparse import ArgumentParser

from yes_flow import games as G
from yes_flow import roster as R

COMPETITIONS = {"england_epl": "Premier League", "spain_laliga": "La Liga", "italy_serie-a": "Serie A",
                "germany_bundesliga": "Bundesliga", "france_ligue-1": "Ligue 1",
                "europe_uefa-champions-league": "UEFA Champions League"}


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def iso_date(game_date):
    """'21/02/2015 - 16:00' -> '2015-02-21T16:00:00Z'"""
    m = re.match(r"(\d{2})/(\d{2})/(\d{4})\s*-\s*(\d{2}):(\d{2})", game_date or "")
    return f"{m.group(3)}-{m.group(2)}-{m.group(1)}T{m.group(4)}:{m.group(5)}:00Z" if m else ""


def convert(game, cap, out_dir):
    pk = R.pre_kickoff(cap)
    if pk is None:
        return False
    league, season, _ = game.split("/", 2)
    venue = pk["venue"]
    m = re.match(r"(.+?)\s*\((.+)\)\s*$", venue)
    stadium, city = (m.group(1), m.group(2)) if m else (venue, "")
    rnd = str(pk.get("round") or "")
    is_league = league != "europe_uefa-champions-league"
    home, away = pk["home"], pk["away"]
    score = re.findall(r"\d+", cap.get("score", ""))
    info = [("competition", COMPETITIONS.get(league, league)), ("season", season.replace("-", "/")),
            ("stage", "" if is_league else rnd), ("group", ""), ("matchday", rnd if is_league and rnd.isdigit() else ""),
            ("date_utc", iso_date(pk["date"])), ("date_local", iso_date(pk["date"])), ("stadium", stadium),
            ("city", city), ("country", ""), ("referee", pk["referee"]), ("home_team", home["team"]),
            ("away_team", away["team"]), ("home_tactics", home["formation"]), ("away_tactics", away["formation"]),
            ("home_head_coach", home["coach"]), ("away_head_coach", away["coach"]), ("gender", "men"),
            # post-match fields: blanked by MatchContext(live=True); kept only for the leak check
            ("attendance", re.sub(r"\D", "", (cap.get("attendance") or [""])[0])),
            ("home_score", score[0] if len(score) == 2 else ""), ("away_score", score[1] if len(score) == 2 else "")]
    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, "match_info.csv"), ["field", "value"], info)
    write_csv(os.path.join(out_dir, "staff.csv"), ["side", "team", "role", "name"],
              [(s, pk[s]["team"], "head_coach", pk[s]["coach"]) for s in ("home", "away") if pk[s]["coach"]])
    rows = []
    for s in ("home", "away"):
        for role, lst in (("starter", pk[s]["starters"]), ("substitute", pk[s]["subs"])):
            for p in lst:
                rows.append((s, pk[s]["team"], p["number"], p["name"], p["short"], p["position"], role,
                             "True" if p["captain"] else "False", p["id"]))
    write_csv(os.path.join(out_dir, "lineups.csv"),
              ["side", "team", "shirt_number", "name", "short_name", "position", "role", "captain", "id_player"], rows)
    write_csv(os.path.join(out_dir, "teams.csv"), ["side", "name", "tactics", "head_coach", "gender"],
              [(s, pk[s]["team"], pk[s]["formation"], pk[s]["coach"], "men") for s in ("home", "away")])
    for name, header in (("form.csv", ["team", "date", "competition", "season", "venue", "opponent", "goals_for",
                                       "goals_against", "result", "id_match"]),
                         ("head_to_head.csv", ["team", "date", "opponent", "goals_for", "goals_against", "result"]),
                         ("standings_before.csv", ["position", "team", "P", "W", "D", "L", "GF", "GA", "GD", "Pts"])):
        write_csv(os.path.join(out_dir, name), header, [])
    # check-only (leak check): goals and events from the players' facts
    goals, events = [], []
    for s in ("home", "away"):
        for p in cap["lineup"][s]["players"]:
            for f in p.get("facts", []):
                typ = str(f.get("type"))
                minute = (re.match(r"\s*([\d+]+)", f.get("time", "")) or [None, ""])[1]
                name = p.get("long_name") or p.get("name", "")
                if typ == "3":
                    goals.append(("", minute + "'", pk[s]["team"], name, pk[s]["team"], "", "goal", p.get("hash", "")))
                elif typ in ("1", "2"):
                    events.append(("", "", "", minute + "'", "", typ, "Yellow card" if typ == "1" else "Red card",
                                   pk[s]["team"], name, "", "", "", ""))
                elif typ == "6":
                    events.append(("", "", "", minute + "'", "", typ, "Substitution", pk[s]["team"],
                                   f.get("description", ""), "", "", "", name))
    write_csv(os.path.join(out_dir, "goals.csv"),
              ["game_time", "minute", "team", "scorer", "scorer_team", "assist", "goal_type", "id_scorer"], goals)
    write_csv(os.path.join(out_dir, "events.csv"),
              ["game_time", "half", "second", "minute", "period", "type", "type_name", "team", "player", "home_goals",
               "away_goals", "description", "player_off"], events)
    return True


def main(args):
    games = G.subset(G.read_list(args.games), args.subset, args.subset_seed)
    n = 0
    for g in games:
        cap = R.load_caption(os.path.join(args.labels_root, g))
        out = os.path.join(args.out, G.league_season_dir(g))
        if cap and convert(g, cap, out):
            n += 1
            if args.video_root:  # half lengths for no_flow_v2.py --half_lengths (the .mkv are not read there)
                from yes_flow.run_yes import video_seconds
                lens = []
                for half, path in G.halves_on_disk(args.video_root, g, args.quality):
                    s = video_seconds(path)
                    lens.append(str(int(s)) if s else "2760")
                if len(lens) == 2:
                    with open(os.path.join(out, "half_lengths.txt"), "w") as f:
                        f.write(",".join(lens))
        else:
            print(f"skip (no Labels-caption.json / no line-up): {g}")
    print(f"{n}/{len(games)} games -> {args.out}")


if __name__ == "__main__":
    p = ArgumentParser(description="SoccerNet Labels-caption.json -> no-flow metadata folders")
    p.add_argument("--labels_root", required=True)
    p.add_argument("--games", default="eval")
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--subset_seed", type=int, default=0)
    p.add_argument("--video_root", default=None, help="also write half_lengths.txt from the videos")
    p.add_argument("--quality", default="720p")
    p.add_argument("--out", required=True)
    main(p.parse_args())
