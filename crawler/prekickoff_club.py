"""(v8.47) Facts known BEFORE KICK-OFF for a CLUB match (a SoccerNet game: no FIFA data), from Wikipedia only, each
page AS IT WAS BEFORE THE MATCH DAY (the last revision older than the cut-off; the page of today knows the result).

Pages: every player of the line-up (starters and bench), the two head coaches, the two clubs, the stadium, the league
season and the season page of each club. The same fact builders as crawler/prekickoff_facts.py (v8.42, the World Cup
match): infobox and honours through fixed sentences, whole lead sentences of the article, nothing invented, no LLM.

Cut-off: the START of the match day (00:00 UTC), not the kick-off: the kick-off time of SoccerNet is not reliable UTC
(Newcastle - Chelsea: "18:30" in SoccerNet, 16:30 UTC in reality), and a page edited on the morning of the match is
left out anyway (team news, predicted line-ups).

Which page is the player: the Wikipedia search gives the candidates ("<name> footballer"); a candidate is kept only if
its revision before the cut-off is a football biography whose CURRENT club (last senior club with no end year, not a
loan) is the club of this match. No page passes -> the player has no facts (listed in the log and in rejected.csv).
The national team of a player is the last senior national team of his infobox: only "made his senior debut for X in
YEAR" and youth levels (no caps / goals numbers: no second source for a club player, rejected.csv says so).

Output (<out> = <metadata of the match>/prekickoff), the same files as prekickoff_facts.py:
    facts.csv     key, category, subject, team, text, alt, source, url, revid, as_of, check
    rejected.csv  facts dropped and why            sources.csv  every page used, with its revision
    raw/wiki      cache of the downloads (a second run reads it: no request); raw/search.json the searches
The no flow reads facts.csv (commentary/script_v2.py MatchContext; rows dated at / after kick-off are never read).

usage (repo root):
    python -m crawler.prekickoff_club --metadata "../video_test/metadata/2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea"
"""
import json
import os
import re
import sys
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone

import mwparserfromhell as mw

from crawler import prekickoff_facts as P

DASH = "–"
NOT_SENIOR = re.compile(r"U-?\d\d|Under-?\d\d|Olympic|\bB\b|\bA'|Youth|Amateur|Catalonia|Basque Country|"
                        r"Galicia|Andalusia", re.I)


class Search:
    """Wikipedia full-text search (current index: used only to FIND a title; the text read is the old revision)"""

    def __init__(self, wiki, path):
        self.wiki, self.path = wiki, path
        self.cache = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}

    def __call__(self, query, n=6):
        if query not in self.cache:
            if self.wiki.offline:
                return []
            q = self.wiki._get({"action": "query", "list": "search", "srsearch": query, "srlimit": n,
                                "srnamespace": 0})
            self.cache[query] = [r["title"] for r in q.get("query", {}).get("search", [])]
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            json.dump(self.cache, open(self.path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return self.cache[query]


def box_of(page):
    return P.infobox(mw.parse(page["wikitext"])) if page else None


def box_kind(box):
    return str(box.name).strip().lower() if box is not None else ""


def current_clubs(box):
    """the clubs a player is at: his own club and a club he is on loan at (Falcao: Monaco, on loan at Chelsea)"""
    clubs = [c for c in P.senior_clubs(box) if not c["reserve"]]
    out = [c["club"] for c in clubs if c["to"] is None]
    cur = P.plain(P.raw_param(box, "currentclub"))
    return out + ([cur] if cur else [])


def same_club(a, b):
    a, b = P.norm(a), P.norm(b)
    return bool(a and b) and (a == b or a in b or b in a)


def nation_of(box):
    rows = P.national_rows(box)
    senior = [r for r in rows if r["team"] and not NOT_SENIOR.search(r["team"])]
    if senior:  # the one with the most caps (Fabregas: Spain, not the unofficial Catalonia team listed after it)
        caps = lambda r: int(re.sub(r"\D", "", r["caps"]) or 0)
        return max(enumerate(senior), key=lambda x: (caps(x[1]), x[0]))[1]["team"]
    youth = [r for r in rows if r["team"]]
    if youth:  # only youth teams: the country is the youth team without its age
        return re.sub(r"\s*(U-?\d\d|Under-?\d\d|Olympic).*$", "", youth[-1]["team"], flags=re.I).strip()
    return ""


def name_ok(page_title, name):
    """the title (without the disambiguation) shares the surname / the single name of the line-up"""
    t = P.norm(re.sub(r"\s*\(.*\)$", "", page_title))
    words = [w for w in P.norm(name).split() if len(w) > 2]
    return bool(words) and words[-1] in t.split()


def find_player(W, S, name, club, F):
    """-> (page, tried titles): the first candidate whose revision before the cut-off is a football biography with
    the club of this match as current club"""
    tried = []
    for query in (f"{name} footballer {club}", f"{name} footballer", name):
        for title in S(query):
            if title in tried or not name_ok(title, name):
                continue
            tried.append(title)
            page = W.page(title)
            box = box_of(page)
            if "football biography" not in box_kind(box):
                continue
            cur = current_clubs(box)
            if any(same_club(c, club) for c in cur):
                return page, tried
            F.reject(f"page:{name}", f"{name} -> {page['title']}", f"current club before the match day: "
                                                                      f"{', '.join(cur) or '?'} (not {club})",
                     "Wikipedia")
        if tried and len(tried) >= 6:
            break
    return None, tried


def find_coach(W, S, name, club):
    for query in (f"{name} football manager", f"{name} manager {club}", name):
        for title in S(query):
            if not name_ok(title, name):
                continue
            page = W.page(title)
            box = box_of(page)
            if "football biography" not in box_kind(box):
                continue
            jobs = P.numbered(box, {"years": "manageryears", "team": "managerclubs"}, ["years", "team"])
            if any(same_club(j["team"], club) for j in jobs):
                return page
    return None


def find_club(W, S, team):
    """the club page: '<team> F.C.' or the search; its infobox is a football club"""
    full = re.sub(r"\bUtd\b\.?", "United", team)
    titles = [f"{full} F.C.", f"{full} A.F.C."] + S(f"{team} football club")
    for title in titles:
        page = W.page(title)
        if page and "football club" in box_kind(box_of(page)) and same_club(
                re.sub(r"\s*\(.*\)$", "", page["title"]), full):
            return page
    return None


def club_name(page):
    """'Newcastle United F.C.' -> 'Newcastle United'"""
    return re.sub(r"\s+(A\.F\.C\.|F\.C\.|C\.F\.|A\.C\.|S\.C\.)$", "", page["title"]).strip()


def club_facts(F, page, club, about):
    box = box_of(page)
    ref = P.ref_of(page)
    get = lambda f: P.plain(P.raw_param(box, f))
    nick = get("nickname")
    if nick and len(nick.split()) <= 10:
        nick = re.sub(r",\s*([^,]+)$", r" and \1", nick)  # "The Blues, The Pensioners" -> "... and ..."
        F.add(f"nick:{club}", "history", club, club, f"{club} are nicknamed {nick}.", **ref)
    founded = get("founded")
    m = re.search(r"\b(1[89]\d\d|20\d\d)\b", founded)
    if m:
        F.add(f"founded:{club}", "history", club, club, f"{club} were founded in {m.group(1)}.", **ref)
    ground, cap = get("ground"), get("capacity")
    capn = re.search(r"\d{1,3}(?:,\d{3})+|\d{4,6}", cap)
    if ground and capn:
        F.add(f"ground:{club}", "stadium", club, club, f"{club} play their home games at {ground}, which holds "
                                                       f"{capn.group(0)}.", **ref)
    season, pos = get("season"), get("position")
    m = re.match(r"\s*(.+?),\s*(\d+(?:st|nd|rd|th))\b", pos or "")  # "Premier League, 15th"
    if season and m:
        F.add(f"lastseason:{club}", "history", club, club,
              f"In {season}, {club} finished {m.group(2)} in the {m.group(1)}.", **ref)
    for group, comp, years in P.honours(mw.parse(page["wikitext"]), "player"):  # a club page: no "Manager" part
        if len(years) >= 1 and not re.search(r"individual|record", group, re.I):
            F.add(f"hon:{club}:{comp}", "honours", club, club,
                  f"{club} have won the {comp} {P.years_phrase(years)}.".replace("won the the ", "won the "), **ref)
    for s in P.lead_sentences(page, club, 6, about):
        F.add(f"lead:{club}:{s[:40]}", "history", club, club, s, check="sentence of the article", **ref)


def season_dash(season):
    """'2015/2016' -> '2015–16'"""
    m = re.match(r"(\d{4})\D+(\d{2,4})", season or "")
    return f"{m.group(1)}{DASH}{m.group(2)[-2:]}" if m else ""


def main(a):
    for stream_ in (sys.stdout, sys.stderr):  # a name like Mitrović on a Windows console (cp1252)
        try:
            stream_.reconfigure(errors="replace")
        except AttributeError:
            pass
    meta = a.metadata
    info = {r["field"]: r["value"] for r in P.read_csv(os.path.join(meta, "match_info.csv"))}
    day = info["date_utc"][:10]
    cutoff = datetime.strptime(a.cutoff or day, "%Y-%m-%d" if not a.cutoff or len(a.cutoff) == 10
                               else "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    out = a.out or os.path.join(meta, "prekickoff")
    raw = os.path.join(out, "raw")
    home, away = info["home_team"], info["away_team"]
    P.log(f"== pre-kickoff facts (club match, Wikipedia only): {home} - {away}, match day {day}, "
          f"cut-off {cutoff:%Y-%m-%d %H:%M} UTC -> {out}")
    lineup = P.read_csv(os.path.join(meta, "lineups.csv"))
    staff = P.read_csv(os.path.join(meta, "staff.csv"))
    W = P.Wiki(cutoff, os.path.join(raw, "wiki"), a.offline, a.contact)
    S = Search(W, os.path.join(raw, "search.json"))
    F = P.Facts()

    P.log("Wikipedia: the two clubs")
    full = {}
    club_pages = {}
    for team in (home, away):
        page = find_club(W, S, team)
        if not page:
            raise SystemExit(f"no club page found for {team}")
        club_pages[team] = page
        full[team] = club_name(page)
        P.log(f"  {team} -> {page['title']} (revision {page['revid']}, {page['timestamp']})")
    about = tuple(full[t] for t in (home, away))  # a sentence naming both clubs could be about this match: left out
    for team in (home, away):
        club_facts(F, club_pages[team], full[team], about)

    P.log("Wikipedia: players (search, then the revision before the cut-off must give the club of this match)")
    missing = []
    for i, r in enumerate(lineup, 1):
        club = full[r["team"]]
        page, tried = find_player(W, S, r["name"], club, F)
        if not page:
            missing.append(r["name"])
            F.reject(f"page:{r['name']}", r["name"], f"no page with {club} as club before the match day "
                                                     f"(tried: {', '.join(tried) or 'nothing found'})", "Wikipedia")
            continue
        box = box_of(page)
        ctx = {"squad_club": club, "club_match": True, "nation": nation_of(box), "about_match": about}
        person_facts_count = len(F.rows)
        P.person_facts(F, page, r["name"], club, "player", ctx)
        P.log(f"  {r['name']:<22} -> {page['title']:<42} {len(F.rows) - person_facts_count:>3} facts"
              f" (nation {ctx['nation'] or '-'})")

    P.log("Wikipedia: head coaches")
    for c in staff:
        if c.get("role") != "head_coach":
            continue
        club = full.get(c["team"], c["team"])
        page = find_coach(W, S, c["name"], club)
        if page:
            P.person_facts(F, page, c["name"], club, "manager", {"about_match": about})
            P.log(f"  {c['name']} -> {page['title']}")
        else:
            missing.append(c["name"])
            F.reject(f"page:{c['name']}", c["name"], f"no manager page with {club}", "Wikipedia")

    P.log("Wikipedia: stadium, league season, season of each club")
    stadium = a.stadium_page or info.get("stadium", "").replace("St. ", "St ")
    page = W.page(stadium) if stadium else None
    if page and "stadium" in box_kind(box_of(page)) and full[home].split()[0].lower() in page["wikitext"][:6000].lower():
        P.page_sentences(F, page, page["title"], full[home], "stadium", 6, about)
    elif stadium:
        F.reject("stadium", stadium, "no stadium page of the home club with this title", "Wikipedia")
    sd = season_dash(info.get("season", ""))
    if sd and info.get("competition"):
        page = W.page(f"{sd} {info['competition']}")
        if page:
            P.page_sentences(F, page, "The league", "", "tourn", 5, about)
        for team in (home, away):
            page = W.page(f"{sd} {club_pages[team]['title']} season")
            if page:
                n0 = len(F.rows)
                P.page_sentences(F, page, full[team], full[team], "history", 4, about)
                # "The season covers the period from 1 July 2015 to 30 June 2016": the same for every club
                F.rows[n0:] = [f for f in F.rows[n0:] if "covers the period" not in f["text"]]

    keep = []
    cut = cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")
    for f in F.rows:
        if f["as_of"] and f["as_of"] >= cut:  # never: every revision is older; checked all the same
            F.reject(f["key"], f["text"], "dated after the cut-off", f["source"])
        else:
            keep.append(f)
    F.rows = keep
    P.write_csv(os.path.join(out, "facts.csv"), F.rows, P.FIELDS)
    P.write_csv(os.path.join(out, "rejected.csv"), F.rejected, ["key", "text", "reason", "source"])
    P.write_csv(os.path.join(out, "sources.csv"), W.sources, ["source", "page", "url", "revid", "as_of"])
    by = Counter(f["category"] for f in F.rows)
    subj = Counter(f["subject"] for f in F.rows)
    P.log(f"facts: {len(F.rows)} ({', '.join(f'{k} {v}' for k, v in by.most_common())}) | subjects {len(subj)} | "
          f"rejected {len(F.rejected)} | {len(W.sources)} Wikipedia pages | no page: {', '.join(missing) or 'none'}")
    P.log(f"-> {os.path.join(out, 'facts.csv')}")


def parser():
    p = ArgumentParser(description="facts known before a club match: Wikipedia revisions before the match day")
    p.add_argument("--metadata", required=True, help="video_test/metadata/<match> (match_info.csv, lineups.csv, "
                                                     "staff.csv: crawler/soccernet_adapter.py)")
    p.add_argument("--out", default=None, help="default: <metadata>/prekickoff")
    p.add_argument("--cutoff", default=None, help="YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ (default: 00:00 UTC of the "
                                                  "match day)")
    p.add_argument("--stadium_page", default=None, help="Wikipedia title of the stadium (default: from match_info)")
    p.add_argument("--offline", action="store_true", help="no Wikipedia request: only the pages in raw/wiki")
    p.add_argument("--contact", default=os.environ.get("WIKI_CONTACT", ""),
                   help="contact added to the User-Agent (env WIKI_CONTACT); empty by default")
    return p


if __name__ == "__main__":
    main(parser().parse_args())
