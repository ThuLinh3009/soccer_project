"""SoccerNet Labels-caption.json -> a metadata folder for the no flow (commentary/no_flow_v2.py), v8.7.

Writes the same CSV files as crawler/fifa_crawl.py so that MatchContext reads a SoccerNet game like a FIFA one:
    match_info.csv      competition, season, matchday / stage, stadium, city, date, referee, teams, formations
    staff.csv           head coaches
    lineups.csv         starters and substitutes (shirt number, name, position from the formation, captain)
    teams.csv           the two teams
    form.csv, head_to_head.csv, standings_before.csv: (v8.46) from football-data.co.uk (crawler/football_data.py),
                        league games played BEFORE the match day only (last 5 games of each team, last 5 meetings
                        of the two, the table of the season so far); empty for the Champions League (not covered)
Check-only files (never read in --live mode, only by the leak check at the end of no_flow_v2.py):
    goals.csv, events.csv (goals, cards, substitutions from the "facts" of the players), and in match_info.csv
    the post-match fields (score, attendance), blanked by MatchContext(live=True).

The pre-kickoff part goes through yes_flow/roster.pre_kickoff (allow-list), the same as the yes flow's roster.

usage:
    python -m crawler.soccernet_adapter --labels_root /data/SoccerNet --games eval --out /data/no_meta
    -> /data/no_meta/<league>_<season>/<match>/match_info.csv ... (+ half_lengths.txt with --video_root)
  (v8.46) one game, labels in its own folder, metadata straight into --out_dir (the folder the pipeline reads):
    python -m crawler.soccernet_adapter --game "england_epl/2015-2016/2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea" \
        --labels_dir "../video_test/england_epl/2015-2016/<match>" \
        --out_dir "../video_test/metadata/2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea"
"""
import csv
import os
import re
from argparse import ArgumentParser
from datetime import datetime

from crawler.football_data import LeagueHistory, match_team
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


def history(game, pk, cache_dir):
    """(v8.46) form.csv / head_to_head.csv / standings_before.csv rows from football-data, games before the match day
    only (a game later the same day is left out too). The two teams keep their SoccerNet names (the names the no flow
    uses); the other teams have the football-data names. -> (form, h2h, standings, note)"""
    league, season, _ = game.split("/", 2)
    m = re.match(r"(\d{2})/(\d{2})/(\d{4})", pk.get("date", ""))
    if not m:
        return [], [], [], "no match date"
    day = datetime(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    hist = LeagueHistory(league, season, cache_dir)
    if not hist.available:
        return [], [], [], f"no football-data history for {league} {season}"
    names = {}
    for side in ("home", "away"):
        fd = match_team([pk[side]["team"]], hist.teams())
        if fd is None:
            return [], [], [], f"{pk[side]['team']} not found in football-data"
        names[fd] = pk[side]["team"]
    sn = lambda t: names.get(t, t)
    comp, season_s = COMPETITIONS.get(league, league), season.replace("-", "/")
    form = []
    for fd in names:
        for g in hist.form(fd, day):
            form.append((sn(fd), g["date"].strftime("%Y-%m-%d"), comp, season_s, "home" if g["home"] else "away",
                         sn(g["opponent"]), g["gf"], g["ga"], g["result"], ""))
    h2h = []
    home_fd, away_fd = list(names)
    for g in hist.head_to_head(home_fd, away_fd, day):
        for fd in (home_fd, away_fd):
            gf, ga = (g["hg"], g["ag"]) if g["home"] == fd else (g["ag"], g["hg"])
            other = away_fd if fd == home_fd else home_fd
            h2h.append((sn(fd), g["date"].strftime("%Y-%m-%d"), sn(other), gf, ga,
                        "W" if gf > ga else "D" if gf == ga else "L"))
    table = sorted(hist.standings(day).values(), key=lambda r: r["position"])
    standings = [(r["position"], sn(r["team"]), r["played"], r["won"], r["drawn"], r["lost"], r["gf"], r["ga"],
                  r["gf"] - r["ga"], r["points"]) for r in table]
    played = max((r["played"] for r in table), default=0)
    return form, h2h, standings, (f"football-data: {len(form)} form rows, {len(h2h) // 2} meetings, table after "
                                  f"{played} games (before {day:%Y-%m-%d}), names {names}")


def convert(game, cap, out_dir, fd_cache=None):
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
    form, h2h, table, note = history(game, pk, fd_cache) if fd_cache else ([], [], [], "no --football_data")
    print(f"  {note}")
    for name, header, rows in (("form.csv", ["team", "date", "competition", "season", "venue", "opponent",
                                             "goals_for", "goals_against", "result", "id_match"], form),
                               ("head_to_head.csv", ["team", "date", "opponent", "goals_for", "goals_against",
                                                     "result"], h2h),
                               ("standings_before.csv", ["position", "team", "P", "W", "D", "L", "GF", "GA", "GD",
                                                         "Pts"], table)):
        write_csv(os.path.join(out_dir, name), header, rows)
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
    if args.game:  # (v8.46) one game: labels in --labels_dir, metadata into --out_dir
        if not (args.labels_dir and args.out_dir):
            raise SystemExit("--game needs --labels_dir and --out_dir")
        cap = R.load_caption(args.labels_dir)
        if not cap or not convert(args.game, cap, args.out_dir, args.football_data):
            raise SystemExit(f"no Labels-caption.json / no line-up in {args.labels_dir}")
        if args.video_dir:
            from yes_flow.run_yes import video_seconds
            lens = [video_seconds(os.path.join(args.video_dir, f"{h}_{args.quality}.mkv")) or
                    video_seconds(os.path.join(args.video_dir, f"{h}_{args.quality}.mp4")) for h in (1, 2)]
            if all(lens):
                with open(os.path.join(args.out_dir, "half_lengths.txt"), "w") as f:
                    f.write(",".join(str(int(x)) for x in lens))
        print(f"-> {args.out_dir}")
        return
    if not (args.labels_root and args.out):
        raise SystemExit("--labels_root and --out (or --game)")
    games = G.subset(G.read_list(args.games), args.subset, args.subset_seed)
    n = 0
    for g in games:
        cap = R.load_caption(os.path.join(args.labels_root, g))
        out = os.path.join(args.out, G.league_season_dir(g))
        if cap and convert(g, cap, out, args.football_data):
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
    p.add_argument("--labels_root", default=None)
    p.add_argument("--games", default="eval")
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--subset_seed", type=int, default=0)
    p.add_argument("--video_root", default=None, help="also write half_lengths.txt from the videos")
    p.add_argument("--quality", default="720p")
    p.add_argument("--out", default=None)
    p.add_argument("--game", default=None, help="(v8.46) one game <league>/<season>/<match> instead of --games")
    p.add_argument("--labels_dir", default=None, help="--game: folder with its Labels-caption.json")
    p.add_argument("--out_dir", default=None, help="--game: metadata folder to write (video_test/metadata/<match>)")
    p.add_argument("--video_dir", default=None, help="--game: folder with 1_720p.mkv / .mp4 -> half_lengths.txt")
    p.add_argument("--football_data", default=os.path.join("metadata", "football-data"),
                   help="(v8.46) football-data.co.uk CSV cache (downloaded when missing); '' = no form / table")
    main(p.parse_args())
