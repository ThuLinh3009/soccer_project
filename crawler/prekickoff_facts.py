"""(v8.42) Facts known BEFORE KICK-OFF, for the no flow of a live match, from two sources only:

    FIFA      the official FIFA API (api.fifa.com, as crawler/fifa_crawl.py): every match of the tournament that
              ended before the kick-off of this one (scorers, assists, team goals, clean sheets, the scoring chart,
              the next round), and every earlier meeting of the two teams (head to head)
    Wikipedia each page AS IT WAS BEFORE KICK-OFF: the last revision older than the kick-off time (the page of
              today knows the result: e.g. "World Cup best: Quarter-finals (2026)" for Norway after beating Brazil).
              Players of both squads, the two head coaches, the two national teams and their World Cup pages, the
              stadium

Nothing is invented and no LLM is used here: the infobox and the honours list give facts through fixed sentences;
the lead section gives whole sentences of the article (only the brackets are removed, "He" becomes the name).
Checks before a fact is kept (else it goes to rejected.csv with the reason):
    - the revision is older than the kick-off (and every FIFA match ended before it)
    - birth place, height, current club and national caps are compared with the other source (Wikidata / FIFA /
      the Wikipedia squad list of the tournament): a conflict drops the fact
    - caps and goals of the infobox are used only when the infobox was updated after the team's last game before
      this one, and its goals agree with the FIFA goals of the tournament
    - sentences: 8-32 words, no [citation needed], no sentence about this match

Output (<out> = <metadata of the match>/prekickoff):
    facts.csv     key, category, subject, team, text, alt, source, url, revid, as_of, check
    rejected.csv  facts dropped and why            sources.csv  every page / API call used, with its revision
    raw/          cache of the downloads (a second run reads it: no request)
The no flow reads facts.csv (commentary/script_v2.py MatchContext, Filler): one fill item per fact.

usage (repo root):
    python -m crawler.prekickoff_facts --metadata "../video_test/metadata/2026-07-05 - Brazil 1 - 2 Norway" \
        --extra metadata/brazil_norway_2026
"""
import csv
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser

import mwparserfromhell as mw

from crawler import fifa_crawl as fc

WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_URL = "https://en.wikipedia.org/w/index.php?oldid={}"
UA = "soccer-commentary-research/1.0 (pre-kickoff facts for live commentary)"
FIELDS = ["key", "category", "subject", "team", "text", "alt", "source", "url", "revid", "as_of", "check"]
DASH = "–"
ABBR = {"F.C", "C.F", "A.C", "S.C", "U.S", "S.S", "St", "Jr", "Sr", "Dr", "Mr", "No", "vs", "U.S.A", "e.g", "i.e",
        "A.F.C", "R.C", "C.D", "S.L", "S.A", "Co", "Inc", "Ltd", "Mt", "Ft", "Nos"}
RESERVE = re.compile(r"(\b(2|B|II|III|C|U-?\d\d|Reserves?|Youth|Juniors?|Academy|Primavera|Castilla|Jong|Sub-\d\d)"
                     r"|\bAtl[eè]tic)\s*$", re.I)
NUMBER_WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


def log(msg):
    print(msg, flush=True)


def num_word(n):
    return NUMBER_WORDS[n] if 0 <= n < len(NUMBER_WORDS) else str(n)


def plural(n, word):
    return f"{num_word(n)} {word}{'' if n == 1 else 's'}"


def name_list(xs):
    xs = [x for x in xs if x]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1] if xs else ""


def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def norm(s):
    """for comparisons: lower case, no accents, no punctuation, no club suffixes"""
    import unicodedata
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(f\.?c\.?|a\.?f\.?c\.?|c\.?f\.?|s\.?c\.?|club|football|futebol|de|the)\b", " ", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


# ------------------------------------------------------------------ Wikipedia, as it was before kick-off

class Wiki:
    def __init__(self, kickoff, cache, offline=False, contact=""):
        self.kickoff, self.cache, self.sources, self.offline = kickoff, cache, [], offline
        self.ua = f"{UA} {contact}".strip()
        os.makedirs(cache, exist_ok=True)

    def _get(self, params):
        params = dict(params, format="json", formatversion=2)
        url = WIKI_API + "?" + urllib.parse.urlencode(params)
        for attempt in range(8):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": self.ua, "Accept-Encoding": "identity"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = json.loads(r.read().decode("utf-8"))
                time.sleep(1.5)  # one request at a time, well under one a second (Wikimedia robot policy)
                return data
            except urllib.error.HTTPError as e:
                if attempt == 7 or e.code not in (429, 500, 502, 503, 504):
                    raise
                wait = e.headers.get("Retry-After")
                wait = int(wait) if wait and wait.isdigit() else 30 * (attempt + 1)
                log(f"    Wikipedia {e.code}: waiting {wait} s")
                time.sleep(wait)
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == 7:
                    raise
                time.sleep(5 * (attempt + 1))

    def _path(self, title):
        return os.path.join(self.cache, re.sub(r'[<>:"/\|?*]', "_", title) + ".json")

    def prefetch(self, titles):
        """light requests first (the id of the last revision before kick-off, one page each), then the texts of
        those revisions 50 at a time: few heavy requests (the Wikimedia robot policy blocks bursts)"""
        todo = [t for t in dict.fromkeys(titles) if t and not os.path.exists(self._path(t))]
        if self.offline:  # --offline: only the pages already in the cache
            return
        for depth in range(3):  # a page that was a redirect at that time: its target in the next round
            if not todo:
                return
            log(f"  Wikipedia: {len(todo)} pages: revision before kick-off")
            revs = {}
            for i, t in enumerate(todo, 1):
                q = self._get({"action": "query", "prop": "revisions", "titles": t, "rvlimit": 1,
                               "rvstart": self.kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"), "rvdir": "older",
                               "rvprop": "ids|timestamp", "redirects": 1})
                p = q["query"]["pages"][0]
                if p.get("missing") or not p.get("revisions"):
                    json.dump({"title": t, "missing": True}, open(self._path(t), "w", encoding="utf-8"))
                else:
                    revs[p["revisions"][0]["revid"]] = (t, p["title"], p["revisions"][0]["timestamp"])
                if i % 20 == 0:
                    log(f"    {i}/{len(todo)}")
            nxt = []
            ids = list(revs)
            for k in range(0, len(ids), 50):
                q = self._get({"action": "query", "prop": "revisions", "revids": "|".join(map(str, ids[k:k + 50])),
                               "rvprop": "ids|timestamp|content", "rvslots": "main"})
                for p in q["query"].get("pages", []):
                    for r in p.get("revisions", []):
                        asked, title, ts = revs[r["revid"]]
                        wt = r["slots"]["main"]["content"]
                        target = re.match(r"#REDIRECT\s*\[\[([^\]|#]+)", wt, re.I)
                        if target:
                            d = {"title": asked, "redirect": target.group(1).strip()}
                            nxt.append(target.group(1).strip())
                        else:
                            d = {"title": title, "revid": r["revid"], "timestamp": ts, "wikitext": wt}
                        json.dump(d, open(self._path(asked), "w", encoding="utf-8"), ensure_ascii=False)
                        if title != asked and not target:
                            json.dump(d, open(self._path(title), "w", encoding="utf-8"), ensure_ascii=False)
                log(f"  Wikipedia: texts {min(k + 50, len(ids))}/{len(ids)}")
            todo = [t for t in dict.fromkeys(nxt) if not os.path.exists(self._path(t))]

    def page(self, title):
        """the last revision of the page before kick-off: {title, revid, timestamp, wikitext} or None"""
        if not os.path.exists(self._path(title)):
            self.prefetch([title])
            if not os.path.exists(self._path(title)):
                return None
        d = json.load(open(self._path(title), encoding="utf-8"))
        if d.get("redirect"):
            return self.page(d["redirect"])
        if d.get("missing"):
            return None
        ts = datetime.strptime(d["timestamp"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        if ts >= self.kickoff:  # never: rvstart asks for older revisions; checked all the same
            raise SystemExit(f"revision {d['revid']} of {d['title']} is not older than the kick-off")
        if not any(s["page"] == d["title"] for s in self.sources):
            self.sources.append({"source": "Wikipedia", "page": d["title"], "url": WIKI_URL.format(d["revid"]),
                                 "revid": d["revid"], "as_of": d["timestamp"]})
        return d


class LeadText(HTMLParser):
    """text of the <p> paragraphs of the lead (not in a table: the infobox; no <sup>: the references)"""

    def __init__(self):
        super().__init__()
        self.paras, self.cur, self.in_p, self.skip = [], [], False, 0

    SKIP = ("table", "sup", "style", "script")

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        if tag == "p" and not self.skip:
            self.in_p, self.cur = True, []

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        if tag == "p" and self.in_p:
            self.in_p = False
            t = re.sub(r"\s+", " ", "".join(self.cur)).strip()
            if t:
                self.paras.append(t)

    def handle_data(self, data):
        if self.in_p and not self.skip:
            self.cur.append(data)


def lead_paragraphs(page):
    """paragraphs of the lead section (before the first heading), from the wikitext: no infobox, no hatnote, no
    file, no reference; links -> their label"""
    if page.get("lead_html"):  # cache of an older version of this crawler
        p = LeadText()
        p.feed(page["lead_html"])
        return p.paras
    lead = re.split(r"\n==[^=]", page["wikitext"], maxsplit=1)[0]
    code = mw.parse(lead)
    for t in code.filter_templates(recursive=False):  # infobox, hatnotes, short description...: whole blocks
        if not re.match(r"\s*(nowrap|convert|cvt|lang|transl|nobr|abbr|sortname|ill|interlanguage link)",
                        str(t.name), re.I):
            try:
                code.remove(t)
            except ValueError:
                pass
    for w in code.filter_wikilinks(recursive=False):
        if re.match(r"\s*(File|Image|Category):", str(w.title), re.I):
            try:
                code.remove(w)
            except ValueError:
                pass
    for t in code.filter_templates(recursive=True):  # the kept ones: their text
        n = str(t.name).strip().lower()
        try:
            if n in ("lang", "transl") and len(t.params) >= 2:
                code.replace(t, str(t.params[1].value))
            elif n in ("ill", "interlanguage link") and t.params:
                code.replace(t, str(t.params[0].value))
        except ValueError:
            pass
    paras = []
    for para in re.split(r"\n\s*\n", str(code)):
        text = plain(para)
        if len(text.split()) >= 8 and not text.startswith(("{", "|", "!")):
            paras.append(text)
    return paras


def split_sentences(text):
    out, start = [], 0
    for m in re.finditer(r"[.!?](?=\s+[A-Z\"'])", text):
        word = re.search(r"(\S+)$", text[start:m.start()])
        w = word.group(1) if word else ""
        if w in ABBR or re.fullmatch(r"[A-Z]", w) or re.fullmatch(r"(?:[A-Z]\.)+[A-Z]?", w):
            continue
        out.append(text[start:m.end()].strip())
        start = m.end()
    if text[start:].strip():
        out.append(text[start:].strip())
    return out


def drop_brackets(s):
    for _ in range(3):
        s = re.sub(r"\s*\([^()]*\)", "", s)
    return re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s+", " ", s)).strip()


def lead_sentences(page, name, max_n, about_match=()):
    """whole sentences of the lead, brackets removed, a leading He / She / It / They -> the name"""
    out = []
    for para in lead_paragraphs(page)[:4]:
        for s in split_sentences(para):
            s = drop_brackets(html.unescape(s))
            if "citation needed" in s.lower() or "[" in s or not s.endswith((".", "!")):
                continue
            s = re.sub(r"^(He|She|It|They)\b", name, s)
            n = len(s.split())
            if not 8 <= n <= 32:
                continue
            if about_match and all(t.lower() in s.lower() for t in about_match):  # about this very match
                continue
            out.append(s)
            if len(out) >= max_n:
                return out
    return out


# ---------------- wikitext values

def infobox(code):
    for t in code.filter_templates(recursive=False):
        if str(t.name).strip().lower().startswith("infobox"):
            return t
    return None


def raw_param(box, name):
    return str(box.get(name).value) if box is not None and box.has(name) else ""


def plain(value):
    """wikitext value -> text: no references, no comments, links -> their label, a few templates read"""
    code = mw.parse(value)
    for tag in code.filter_tags(recursive=True):
        if str(tag.tag).lower() in ("ref", "sup", "small") or str(tag.tag).lower() == "br":
            try:
                code.replace(tag, " " if str(tag.tag).lower() == "br" else "")
            except ValueError:
                pass
    for c in code.filter_comments(recursive=True):
        try:
            code.remove(c)
        except ValueError:
            pass
    for t in code.filter_templates(recursive=False):
        n = str(t.name).strip().lower()
        rep = ""
        if n in ("height", "convert", "cvt") and t.has("m"):
            rep = f"{str(t.get('m').value).strip()} m"
        elif n in ("convert", "cvt") and t.params:
            rep = f"{str(t.params[0].value).strip()} {str(t.params[1].value).strip() if len(t.params) > 1 else ''}"
        elif n in ("nowrap", "nobr", "small", "abbr") and t.params:
            rep = plain(str(t.params[0].value))
        elif n in ("sortname",) and len(t.params) >= 2:
            rep = f"{str(t.params[0].value).strip()} {str(t.params[1].value).strip()}"
        elif n in ("flagicon", "flag icon", "efn", "refn", "sfn", "nbsp", "ref label", "#tag:ref", "as of"):
            rep = ""
        elif n.startswith("fb") or n in ("flag", "flagcountry", "flagathlete") and t.params:
            rep = str(t.params[0].value).strip()
        try:
            code.replace(t, rep)
        except ValueError:
            pass
    s = code.strip_code(normalize=True, collapse=True)
    s = s.replace(" ", " ").replace("&nbsp;", " ")
    return re.sub(r"\s+", " ", s).strip(" ,;")


def years_of(s):
    """'2019–2021' -> (2019, 2021); '2022–' -> (2022, None); '2017' -> (2017, 2017)"""
    ys = re.findall(r"\d{4}", s)
    if not ys:
        return None, None
    open_end = bool(re.search(r"[–-]\s*$", s.strip())) or "present" in s
    a = int(ys[0])
    return a, (None if open_end else int(ys[-1]) if len(ys) > 1 else a)


def numbered(box, prefix, fields, n=40):
    rows = []
    for i in range(1, n):
        row = {f: plain(raw_param(box, f"{prefix.get(f, f)}{i}")) for f in fields}
        if not any(row.values()):  # (v8.47) gaps are skipped, not the end (Mourinho: manager rows 1, then 5-10)
            continue
        rows.append(row)
    return rows


def senior_clubs(box):
    rows = numbered(box, {}, ["years", "clubs", "caps", "goals"])
    out = []
    for r in rows:
        club = r["clubs"]
        if not club:
            continue
        loan = bool(re.search(r"\(loan\)|→", club))
        club = re.sub(r"\s*\(loan\)|→|\s*\(on loan\)", "", club).strip()
        a, b = years_of(r["years"])
        out.append({"club": club, "from": a, "to": b, "loan": loan, "reserve": bool(RESERVE.search(club)),
                    "caps": r["caps"], "goals": r["goals"]})
    return out


def national_rows(box):
    out = []
    for r in numbered(box, {"years": "nationalyears", "team": "nationalteam", "caps": "nationalcaps",
                            "goals": "nationalgoals"}, ["years", "team", "caps", "goals"]):
        a, b = years_of(r["years"])
        out.append({"team": r["team"], "from": a, "to": b, "caps": r["caps"], "goals": r["goals"]})
    return out


def update_date(box, field):
    s = plain(raw_param(box, field))
    m = re.search(r"(\d{1,2}) (\w+) (\d{4})", s)
    if not m:
        return None
    try:
        return datetime.strptime(" ".join(m.groups()), "%d %B %Y").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def honours(code, role):
    """[(group, competition, [years])] of the Honours section; role 'player' skips the Manager part, 'manager' keeps
    only it. Runners-up / third places are left out."""
    secs = code.get_sections(matches=r"^\s*Honou?rs\s*$", flat=False)
    if not secs:
        return []
    out, group, part = [], "", "player"
    for line in str(secs[0]).splitlines()[1:]:
        line = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", line).rstrip()  # '''Corinthians'''<ref .../>
        h = re.match(r"^\s*(=+)\s*(.*?)\s*\1\s*$", line)
        b = re.match(r"^\s*(?:'''(.+?)'''|;\s*(.+?))\s*:?\s*$", line)
        if h or b:
            title = plain(h.group(2) if h else (b.group(1) or b.group(2)))
            if re.search(r"\bmanager|\bcoach|head coach", title, re.I):
                part = "manager"
            elif re.search(r"\bplayer\b", title, re.I):
                part = "player"
            group = "" if re.fullmatch(r"(Player|Manager|Coach|Club|Honours)", title, re.I) else title
            continue
        if not line.startswith("*") or part != role:
            continue
        body = plain(line.lstrip("*").strip())
        m = re.match(r"^(.*?):\s*(.+)$", body)
        if not m:
            continue
        comp, rest = m.group(1).strip(), m.group(2)
        lost = r"runner|second place|third place|fourth place|finalist|silver|bronze|\b2nd\b|\b3rd\b"
        if re.search(lost, comp, re.I):  # "FIFA Club World Cup runner-up: 2025"
            continue
        rest = re.split(r";|" + lost, rest, flags=re.I)[0]  # "2024–25, 2025–26; runner-up: 2019–20"
        years = re.findall(r"\b(?:19|20)\d\d(?:[–-]\d\d(?:\d\d)?)?\b", rest)
        if comp and years and len(comp.split()) <= 8:
            out.append((group, comp, years))
    return out


def years_phrase(years):
    if len(years) == 1:
        return f"in {years[0]}"
    if len(years) <= 3:
        return "in " + name_list(years)
    return f"{num_word(len(years))} times, most recently in {years[-1]}"


# ------------------------------------------------------------------ facts

class Facts:
    def __init__(self):
        self.rows, self.rejected, self.keys = [], [], Counter()

    def add(self, key, category, subject, team, text, source, url="", revid="", as_of="", check="", alt=""):
        text = re.sub(r"\s+", " ", text).strip()
        self.keys[key] += 1
        if self.keys[key] > 1:
            key = f"{key}#{self.keys[key]}"
        self.rows.append({"key": key, "category": category, "subject": subject, "team": team, "text": text,
                          "alt": alt, "source": source, "url": url, "revid": revid, "as_of": as_of, "check": check})

    def reject(self, key, text, reason, source=""):
        self.rejected.append({"key": key, "text": text, "reason": reason, "source": source})


def ref_of(page):
    return {"source": "Wikipedia", "url": WIKI_URL.format(page["revid"]), "revid": page["revid"],
            "as_of": page["timestamp"]}


def person_facts(F, page, name, team, role, ctx):
    """a player (role player) or a head coach (role manager)"""
    code = mw.parse(page["wikitext"])
    box = infobox(code)
    ref = ref_of(page)
    cat = "career" if role == "player" else "coach"
    his = "his"
    # birth place, cross-checked with Wikidata and FIFA (the places are spelt differently: one must contain a
    # word of the other)
    place = plain(raw_param(box, "birth_place"))
    if place:
        others = [x for x in (ctx.get("wd_birth_place"), ctx.get("fifa_birth_place")) if x]
        words = lambda s: {w for w in norm(s).split() if len(w) > 2}
        if others and not any(words(place) & words(o) for o in others):
            F.reject(f"born:{name}", f"{name} was born in {place}.", f"birth place differs: {others}", "Wikipedia")
        else:
            F.add(f"born:{name}", cat, name, team, f"{name} was born in {place}.", check=(
                "Wikidata/FIFA agree" if others else "one source"), **ref)
    if role == "player":
        h = plain(raw_param(box, "height"))
        m = re.search(r"(\d\.\d\d)\s*m", h)
        if m:
            cm = round(float(m.group(1)) * 100)
            fifa = ctx.get("fifa_height_cm")
            if fifa and abs(cm - fifa) > 2:
                F.reject(f"height:{name}", f"{name} is {m.group(1)} metres tall.", f"FIFA says {fifa} cm", "Wikipedia")
            else:
                F.add(f"height:{name}", cat, name, team, f"{name} stands {m.group(1)} metres tall.",
                      check="FIFA agrees" if fifa else "one source", **ref)
        youth = [plain(raw_param(box, f"youthclubs{i}")) for i in range(1, 12)]
        youth = [y for y in youth if y]
        if youth:
            F.add(f"youth:{name}", cat, name, team, f"{name} came through the youth ranks at {youth[-1]}.",
                  alt=f"{name} started out in the academy of {youth[0]}." if len(youth) > 1 else "", **ref)
        clubs = [c for c in senior_clubs(box) if not c["reserve"]]
        current = next((c for c in reversed(clubs) if c["to"] is None and not c["loan"]), None)
        squad_club = ctx.get("squad_club", "")
        if current:
            same = not squad_club or norm(squad_club) in norm(current["club"]) or norm(current["club"]) in norm(
                squad_club)
            if not same:
                F.reject(f"joined:{name}", f"{name} joined {current['club']} in {current['from']}.",
                         f"club of the World Cup squad list: {squad_club}", "Wikipedia")
            elif current["from"]:
                F.add(f"joined:{name}", cat, name, team, f"{name} joined {current['club']} in {current['from']}.",
                      check="squad list agrees" if squad_club else "one source", **ref)
        before = []
        for c in clubs:
            if c is current or c["to"] is None:
                continue
            if c["club"] not in before and norm(c["club"]) != norm(current["club"] if current else ""):
                before.append(c["club"])  # a loan and the transfer that followed: one club
        if len(before) >= 2 and current:
            F.add(f"clubs:{name}", cat, name, team, f"Before {current['club']}, {name} played for "
                                                    f"{name_list(before[-4:])}.", **ref)
        elif len(before) == 1 and current:
            F.add(f"clubs:{name}", cat, name, team, f"Before {current['club']}, {name} played for {before[0]}.", **ref)
        k = 0
        for c in reversed(clubs):
            if c is current or c["to"] is None or not c["caps"].isdigit() or not c["goals"].isdigit():
                continue
            caps, goals = int(c["caps"]), int(c["goals"])
            if caps < 15 or k >= 3:
                continue
            k += 1
            # (v8.47) one year: "In 2009, ..." (was "Between 2009, ...")
            spell = f"Between {c['from']} and {c['to']}" if c["from"] != c["to"] else f"In {c['from']}"
            F.add(f"spell:{name}:{c['club']}", cat, name, team,
                  f"{spell}, {name} played {caps} league games for {c['club']}" +
                  (f" and scored {goals}." if goals else "."), **ref)
        # national team
        nat = national_rows(box)
        # (v8.47) a club match: the player's national team comes from ctx["nation"] (crawler/prekickoff_club.py)
        club_match = bool(ctx.get("club_match"))
        nation = ctx.get("nation") or ("" if club_match else team)
        senior = [r for r in nat if nation and norm(r["team"]) == norm(nation)]
        youth_teams = [r for r in nat if r not in senior and re.search(r"U-?\d\d", r["team"])] if nation else []
        if senior and senior[0]["from"]:
            F.add(f"debut:{name}", cat, name, team,
                  f"{name} made his senior debut for {nation} in {senior[0]['from']}." if club_match else
                  f"{name} has played for {team} since {senior[0]['from']}.", **ref)
        if youth_teams:
            ages = sorted({int(re.search(r"U-?(\d\d)", r["team"]).group(1)) for r in youth_teams})
            F.add(f"youthint:{name}", cat, name, team,
                  f"{name} played for {nation} at youth level, from under-{ages[0]} to under-{ages[-1]}."
                  if len(ages) > 1 else f"{name} played for {nation} at under-{ages[0]} level.", **ref)
        if senior and club_match:  # no second source for the caps of a club player: no numbers
            F.reject(f"natcaps:{name}", f"{name}: {senior[-1]['caps']} caps for {nation}",
                     "club match: caps not checked against a second source", "Wikipedia")
        elif senior:
            caps, goals = re.sub(r"\D", "", senior[-1]["caps"]), re.sub(r"\D", "", senior[-1]["goals"])
            upd = update_date(box, "nationalteam-update")
            last = ctx.get("team_last_game")
            before_t = ctx.get("caps_before_tournament")
            t_goals = ctx.get("tournament_goals", 0)
            g_before = ctx.get("goals_before_tournament")
            text = f"{name} goes into this game with {caps} caps and {goals} goals for {team}." if caps else ""
            if not caps or not goals:
                pass
            elif not upd or not last or upd.date() < last.date():
                F.reject(f"natcaps:{name}", text, f"infobox updated {upd.date() if upd else '?'}, before the team's "
                                                  f"last game {last.date() if last else '?'}", "Wikipedia")
            elif before_t is not None and not (before_t <= int(caps) <= before_t + ctx.get("team_games", 0)):
                F.reject(f"natcaps:{name}", text, f"caps {caps}: before the tournament {before_t}, "
                                                  f"{ctx.get('team_games', 0)} games since", "Wikipedia")
            elif g_before is not None and int(goals) != g_before + t_goals:
                F.reject(f"natcaps:{name}", text, f"goals {goals} != {g_before} before + {t_goals} FIFA at the "
                                                  f"tournament", "Wikipedia")
            else:
                F.add(f"natcaps:{name}", "caps", name, team, text, check="FIFA goals + squad list agree", **ref)
    else:  # head coach: managerial career
        rows = numbered(box, {"years": "manageryears", "team": "managerclubs"}, ["years", "team"])
        jobs = []
        for r in rows:
            a, b = years_of(r["years"])
            t = re.sub(r"\s*\((caretaker|interim|assistant)\)", "", r["team"], flags=re.I).strip()
            # (v8.47) "Queens Park Rangers (coach)": a coach under the manager, not the manager
            if t and "assistant" not in r["team"].lower() and not re.search(r"\((first[- ]team )?coach\)", t, re.I):
                jobs.append((a, b, t))
        # (v8.47) the current spell is the LAST job at this team (Mourinho: Chelsea 2004-07, then again from 2013),
        # and "before" is the jobs before it, without this team
        same = lambda j: norm(j[2]) == norm(team) or norm(team) in norm(j[2])
        here = next((j for j in reversed(jobs) if same(j)), None)
        if here and here[0]:
            F.add(f"coachsince:{name}", cat, name, team, f"{name} took charge of {team} in {here[0]}.", **ref)
        before = [j[2] for j in (jobs[:jobs.index(here)] if here else jobs) if not same(j)]
        if before:
            F.add(f"coachclubs:{name}", cat, name, team,
                  f"Before {team}, {name} coached {name_list(list(dict.fromkeys(before))[-5:])}.", **ref)
        played = [c["club"] for c in senior_clubs(box) if not c["reserve"]]
        if played:
            F.add(f"coachplayed:{name}", cat, name, team,
                  f"As a player, {name} turned out for {name_list(list(dict.fromkeys(played))[-4:])}.", **ref)
    # honours
    for group, comp, years in honours(code, role):
        who = name
        if role == "manager":
            text = f"As a coach, {who} won the {comp} {years_phrase(years)}" + (f" with {group}." if group else ".")
        elif group and group.lower() not in ("individual", "orders", "records"):
            text = f"{who} won the {comp} with {group} {years_phrase(years)}."
        elif re.search(r"team of|squad|\bXI\b|all-star|dream team", comp, re.I):
            text = f"{who} was named in the {comp} {years_phrase(years)}."
        else:
            text = f"{who} won the {comp} {years_phrase(years)}."
        text = text.replace("won the the ", "won the ")
        F.add(f"hon:{name}:{group}:{comp}", "honours", name, team, text, **ref)
    for s in lead_sentences(page, name, 4 if role == "player" else 5, ctx.get("about_match", ())):
        F.add(f"lead:{name}:{s[:40]}", "career" if role == "player" else "coach", name, team, s,
              check="sentence of the article", **ref)


def team_facts(F, page, team, about):
    box = infobox(mw.parse(page["wikitext"]))
    ref = ref_of(page)
    get = lambda f: plain(raw_param(box, f))
    nick = get("Nickname")
    if nick and len(nick.split()) <= 8:
        F.add(f"nick:{team}", "history", team, team, f"{team} are nicknamed {nick}.", **ref)
    mc, ts = get("Most caps"), get("Top scorer")
    if mc:
        m = re.match(r"(.+?)\s*\((\d+)\)", mc)
        if m:
            F.add(f"mostcaps:{team}", "history", team, team, f"{m.group(1)} holds the {team} record for caps, with "
                                                               f"{m.group(2)}.", **ref)
    if ts:
        m = re.match(r"(.+?)\s*\((\d+)\)", ts)
        if m:
            F.add(f"topscorer:{team}", "history", team, team, f"{m.group(1)} is {team}'s all-time top scorer, with "
                                                                f"{m.group(2)} goals.", **ref)
    for f, phrase in (("First game", "{team} played their first international: {v}."),
                      ("Largest win", "{team}'s record win: {v}."),
                      ("Largest loss", "{team}'s heaviest defeat: {v}.")):
        v = get(f)
        if v and len(v.split()) <= 16:
            F.add(f"{f.lower().replace(' ', '')}:{team}", "history", team, team, phrase.format(team=team, v=v), **ref)
    first, best = get("World cup first"), get("World cup best")
    if first:
        F.add(f"wcfirst:{team}", "history", team, team, f"{team} first played at a World Cup in {first}.", **ref)
    if best:
        F.add(f"wcbest:{team}", "history", team, team, f"{team}'s best World Cup finish: {best}.", **ref)
    for s in lead_sentences(page, team, 5, about):
        F.add(f"lead:{team}:{s[:40]}", "history", team, team, s, check="sentence of the article", **ref)


def page_sentences(F, page, subject, team, category, n, about):
    for s in lead_sentences(page, subject, n, about):
        F.add(f"lead:{page['title']}:{s[:40]}", category, subject, team, s, check="sentence of the article",
              **ref_of(page))


# ------------------------------------------------------------------ FIFA: the tournament before kick-off

def fifa_cached(cache, path, **params):
    f = os.path.join(cache, re.sub(r"[^A-Za-z0-9]+", "_", path + "_" + "_".join(f"{k}{v}" for k, v in
                                                                                 sorted(params.items()))) + ".json")
    if os.path.exists(f):
        return json.load(open(f, encoding="utf-8"))
    d = fc.get(path, **params)
    json.dump(d, open(f, "w", encoding="utf-8"), ensure_ascii=False)
    return d


def tournament_facts(F, m, kickoff, cache, sources, lineup):
    """scorers, team goals, clean sheets, scoring chart, next round: from the matches that ended before kick-off"""
    os.makedirs(cache, exist_ok=True)
    allm = (fifa_cached(cache, "calendar/matches", idCompetition=m["IdCompetition"], idSeason=m["IdSeason"],
                        count=500) or {}).get("Results", [])
    sources.append({"source": "FIFA", "page": "calendar/matches", "url": f"{fc.API}/calendar/matches?idCompetition="
                    f"{m['IdCompetition']}&idSeason={m['IdSeason']}", "revid": "", "as_of": ""})
    # a match counts when it started 3 h before kick-off (it has ended, extra time and penalties included)
    prior = [x for x in allm if fc.finished(x) and fc.parse_date(x["Date"]) <= kickoff - timedelta(hours=3)]
    log(f"  FIFA: {len(allm)} matches in the tournament, {len(prior)} ended before kick-off")
    ids = {m["Home"]["IdTeam"]: fc.team_name(m["Home"]), m["Away"]["IdTeam"]: fc.team_name(m["Away"])}
    scorers, assists, team_games = Counter(), Counter(), defaultdict(list)
    names, teams_of = {}, {}
    for i, x in enumerate(prior, 1):
        path = "/".join(["live/football", x["IdCompetition"], x["IdSeason"], x["IdStage"], x["IdMatch"]])
        live = fifa_cached(cache, path) or {}
        for side in ("HomeTeam", "AwayTeam"):
            t = live.get(side) or {}
            for p in t.get("Players") or []:
                names[p["IdPlayer"]] = fc.pretty(fc.txt(p["PlayerName"]))
                teams_of[p["IdPlayer"]] = fc.team_name(t)
                sp = (p.get("Properties") or {}).get("IdStatsPerform")
                if sp:
                    names[sp], teams_of[sp] = names[p["IdPlayer"]], fc.team_name(t)
        for side in ("HomeTeam", "AwayTeam"):
            for g in (live.get(side) or {}).get("Goals") or []:
                if g.get("Type") == 3:  # own goal
                    continue
                scorers[g.get("IdPlayer")] += 1
                if g.get("IdAssistPlayer"):
                    assists[g["IdAssistPlayer"]] += 1
        for tid in (x["Home"]["IdTeam"], x["Away"]["IdTeam"]):
            if tid in ids:
                team_games[tid].append(x)
        if i % 20 == 0:
            log(f"    {i}/{len(prior)} matches read")
    as_of = max((x["Date"] for x in prior), default="")
    src = {"source": "FIFA", "url": f"{fc.API}/calendar/matches?idCompetition={m['IdCompetition']}&idSeason="
                                    f"{m['IdSeason']}", "revid": "", "as_of": as_of}
    goals_of = {}
    for r in lineup:
        pid = r.get("id_player")
        sp = r.get("id_statsperform")
        g = scorers.get(pid, 0) + (scorers.get(sp, 0) if sp else 0)
        a = assists.get(pid, 0) + (assists.get(sp, 0) if sp else 0)
        goals_of[r["name"]] = g
        if g:
            F.add(f"tgoals:{r['name']}", "tourn", r["name"], r["team"],
                  f"{r['name']} has scored {plural(g, 'goal')} at this World Cup so far.",
                  alt=f"{r['name']} comes into this game with {plural(g, 'goal')} at the tournament.", **src)
        if a:
            F.add(f"tassists:{r['name']}", "tourn", r["name"], r["team"],
                  f"{r['name']} has set up {plural(a, 'goal')} at this World Cup.", **src)
    last_game = {}
    for tid, team in ids.items():
        games = sorted(team_games[tid], key=lambda x: x["Date"])
        if not games:
            continue
        last_game[team] = fc.parse_date(games[-1]["Date"])
        gf = sum(x["HomeTeamScore"] if x["Home"]["IdTeam"] == tid else x["AwayTeamScore"] for x in games)
        ga = sum(x["AwayTeamScore"] if x["Home"]["IdTeam"] == tid else x["HomeTeamScore"] for x in games)
        cs = sum(1 for x in games if (x["AwayTeamScore"] if x["Home"]["IdTeam"] == tid else x["HomeTeamScore"]) == 0)
        F.add(f"tteam:{team}", "tourn", team, team, f"{team} have scored {gf} and conceded {ga} in "
                                                     f"{plural(len(games), 'game')} at this World Cup.", **src)
        if cs:
            F.add(f"tcs:{team}", "tourn", team, team, f"{team} have kept {plural(cs, 'clean sheet')} at the "
                                                       f"tournament so far.", **src)
        mine = [(g, n) for n, g in goals_of.items() if g and any(r["name"] == n and r["team"] == team for r in lineup)]
        if mine:
            top = max(g for g, _ in mine)
            who = [n for g, n in mine if g == top]
            F.add(f"ttop:{team}", "tourn", team, team, f"{name_list(who)} {'is' if len(who) == 1 else 'are'} "
                                                        f"{team}'s top scorer{'s' if len(who) > 1 else ''} at this "
                                                        f"World Cup, with {plural(top, 'goal')}.", **src)
    chart = Counter()
    for pid, g in scorers.items():
        if pid in names:
            chart[(names[pid], teams_of[pid])] += g
    if chart:
        top = max(chart.values())
        lead = [f"{n} of {t}" for (n, t), g in chart.items() if g == top]
        if len(lead) <= 3:
            F.add("tchart", "tourn", "tournament", "", f"Going into this game, {name_list(lead)} "
                                                      f"{'leads' if len(lead) == 1 else 'lead'} the World Cup scoring "
                                                      f"chart with {plural(top, 'goal')}.", **src)
    # next round: the match whose placeholder is the winner of this one
    tag = f"W{m.get('MatchNumber')}"
    nxt = next((x for x in allm if tag in (x.get("PlaceHolderA"), x.get("PlaceHolderB"))), None)
    if nxt:
        other = nxt["PlaceHolderB"] if nxt.get("PlaceHolderA") == tag else nxt["PlaceHolderA"]
        om = next((x for x in allm if f"W{x.get('MatchNumber')}" == other), None)
        rnd = fc.txt(nxt.get("StageName")).lower() or "next round"
        if om and om in prior and om.get("Winner"):
            w = fc.team_name(om["Home"]) if om["Winner"] == om["Home"]["IdTeam"] else fc.team_name(om["Away"])
            F.add("tnext", "tourn", "tournament", "", f"The winners of this game will face {w} in the {rnd}.", **src)
        elif om and om.get("Home") and om.get("Away"):
            F.add("tnext", "tourn", "tournament", "", f"The winners here will meet {fc.team_name(om['Home'])} or "
                                                      f"{fc.team_name(om['Away'])} in the {rnd}.", **src)
    return goals_of, last_game, {ids[t]: len(v) for t, v in team_games.items()}


def h2h_facts(F, m, kickoff, cache, sources):
    home, away = m["Home"], m["Away"]
    hn, an = fc.team_name(home), fc.team_name(away)
    path = os.path.join(cache, f"h2h_{home['IdTeam']}_{away['IdTeam']}.json")
    if os.path.exists(path):
        games = json.load(open(path, encoding="utf-8"))
    else:
        games = [x for x in fc.team_matches(home["IdTeam"], datetime(1930, 1, 1, tzinfo=timezone.utc), kickoff)
                 if fc.finished(x) and away["IdTeam"] in (x["Home"]["IdTeam"], x["Away"]["IdTeam"])]
        json.dump(games, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    games = [x for x in games if fc.parse_date(x["Date"]) < kickoff]
    sources.append({"source": "FIFA", "page": f"calendar/matches idTeam={home['IdTeam']} (1930 - kick-off)",
                    "url": f"{fc.API}/calendar/matches?idTeam={home['IdTeam']}", "revid": "", "as_of": ""})
    log(f"  FIFA: {len(games)} earlier meetings of {hn} and {an}")
    if not games:
        return
    w = d = l = 0
    for x in games:
        hs = x["HomeTeamScore"] if x["Home"]["IdTeam"] == home["IdTeam"] else x["AwayTeamScore"]
        as_ = x["AwayTeamScore"] if x["Home"]["IdTeam"] == home["IdTeam"] else x["HomeTeamScore"]
        w, d, l = w + (hs > as_), d + (hs == as_), l + (hs < as_)
        when = fc.parse_date(x["Date"])
        comp = fc.txt(x.get("CompetitionName")).replace("™", "").strip()
        res = (f"{hn} beat {an} {hs}-{as_}" if hs > as_ else f"{an} beat {hn} {as_}-{hs}" if as_ > hs
               else f"{hn} and {an} drew {hs}-{as_}")
        F.add(f"h2hgame:{x['IdMatch']}", "h2h", "head to head", "", f"In {when:%B %Y}, {res}" +
              (f" at the {comp}." if comp else "."), source="FIFA", url=f"{fc.API}/calendar/matches?idTeam="
              f"{home['IdTeam']}", as_of=x["Date"])
    # no "have met N times": the FIFA calendar does not hold every friendly of the past (here: only 1998)
    comps = {fc.txt(x.get("CompetitionName")).replace("™", "").strip() for x in games}
    if len(comps) == 1 and "World Cup" in next(iter(comps)):
        F.add("h2hwc", "h2h", "head to head", "", f"At the World Cup, {hn} and {an} have met "
                                                  f"{'once' if len(games) == 1 else plural(len(games), 'time')} "
                                                  f"before this game: {plural(w, 'win')} for {hn}, "
                                                  f"{plural(l, 'win')} for {an}.".replace("zero wins", "no wins"),
              source="FIFA", url=f"{fc.API}/calendar/matches?idTeam={home['IdTeam']}", as_of=games[-1]["Date"])


# ------------------------------------------------------------------ main

def main(a):
    meta = a.metadata
    info = {r["field"]: r["value"] for r in read_csv(os.path.join(meta, "match_info.csv"))}
    kickoff = fc.parse_date(info["date_utc"])
    out = a.out or os.path.join(meta, "prekickoff")
    raw = os.path.join(out, "raw")
    match = json.load(open(os.path.join(a.fifa or meta, "raw", "match.json"), encoding="utf-8"))
    home, away = info["home_team"], info["away_team"]
    about = (home, away, "Round of 16")  # a lead sentence with all three would be about this match: left out
    log(f"== pre-kickoff facts: {home} - {away}, kick-off {kickoff:%Y-%m-%d %H:%M} UTC -> {out}")
    lineup = read_csv(os.path.join(meta, "lineups.csv"))
    squads = {(r["team"], r["shirt_number"]): r for r in read_csv(os.path.join(a.extra, "wikipedia", "squads.csv"))}
    wd = {r["wikipedia_page"]: r for r in read_csv(os.path.join(a.extra, "wikidata", "people.csv"))}
    coaches = read_csv(os.path.join(a.extra, "wikipedia", "coaches.csv"))
    F, sources = Facts(), []

    log("FIFA (official): the tournament before kick-off, head to head")
    goals_of, last_game, games_n = tournament_facts(F, match, kickoff, os.path.join(raw, "fifa"), sources, lineup)
    h2h_facts(F, match, kickoff, os.path.join(raw, "fifa"), sources)

    W = Wiki(kickoff, os.path.join(raw, "wiki"), a.offline, a.contact)
    stadium = a.stadium_page or info.get("stadium", "")
    W.prefetch([(squads.get((r["team"], str(r["shirt_number"]))) or {}).get("wikipedia_page") for r in lineup]
               + [c["wikipedia_page"] for c in coaches]
               + [f"{t} national football team" for t in (home, away)] + [f"{t} at the FIFA World Cup" for t in
                                                                          (home, away)]
               + [stadium, a.competition_page])
    log("Wikipedia (revisions before kick-off): players")
    missing = []
    for i, r in enumerate(lineup, 1):
        sq = squads.get((r["team"], str(r["shirt_number"])))
        title = (sq or {}).get("wikipedia_page")
        if not title:
            missing.append(r["name"])
            continue
        page = W.page(title)
        if not page:
            missing.append(r["name"])
            continue
        h = r.get("height_cm")
        ctx = {"wd_birth_place": (wd.get(title) or {}).get("birth_place", ""),
               "fifa_birth_place": (r.get("birth_place") or "").split("/")[0],
               "fifa_height_cm": round(float(h)) if h and h.replace(".", "").isdigit() else None,
               "squad_club": (sq or {}).get("club", ""), "team_last_game": last_game.get(r["team"]),
               "team_games": games_n.get(r["team"], 0), "tournament_goals": goals_of.get(r["name"], 0),
               "caps_before_tournament": int(sq["caps_before_tournament"]) if (sq or {}).get(
                   "caps_before_tournament", "").isdigit() else None,
               "goals_before_tournament": int(sq["goals_before_tournament"]) if (sq or {}).get(
                   "goals_before_tournament", "").isdigit() else None,
               "about_match": about}
        person_facts(F, page, r["name"], r["team"], "player", ctx)
        if i % 10 == 0:
            log(f"    {i}/{len(lineup)} players, {len(F.rows)} facts")
    log("Wikipedia: head coaches, national teams, World Cup history, stadium")
    for c in coaches:
        page = W.page(c["wikipedia_page"])
        if page:
            person_facts(F, page, c["name"], c["team"], "manager", {"about_match": about})
    for team in (home, away):
        page = W.page(f"{team} national football team")
        if page:
            team_facts(F, page, team, about)
        page = W.page(f"{team} at the FIFA World Cup")
        if page:
            page_sentences(F, page, team, team, "history", 6, about)
    page = W.page(stadium) if stadium else None
    if page:
        page_sentences(F, page, page["title"], "", "stadium", 6, about)
    comp = W.page(a.competition_page) if a.competition_page else None
    if comp:
        page_sentences(F, comp, "The tournament", "", "tourn", 4, about)

    # nothing about this match, nothing dated on / after kick-off
    keep = []
    for f in F.rows:
        if f["as_of"] and f["as_of"] >= kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"):
            F.reject(f["key"], f["text"], "dated after kick-off", f["source"])
        else:
            keep.append(f)
    F.rows = keep
    write_csv(os.path.join(out, "facts.csv"), F.rows, FIELDS)
    write_csv(os.path.join(out, "rejected.csv"), F.rejected, ["key", "text", "reason", "source"])
    write_csv(os.path.join(out, "sources.csv"), sources + W.sources, ["source", "page", "url", "revid", "as_of"])
    by = Counter(f["category"] for f in F.rows)
    log(f"facts: {len(F.rows)} ({', '.join(f'{k} {v}' for k, v in by.most_common())}) | rejected {len(F.rejected)}"
        f" | {len(W.sources)} Wikipedia pages | players without a page: {', '.join(missing) or 'none'}")
    log(f"-> {os.path.join(out, 'facts.csv')}")


def parser():
    p = ArgumentParser(description="facts known before kick-off: FIFA API + Wikipedia revisions before kick-off")
    p.add_argument("--metadata", required=True, help="video_test/metadata/<match> (match_info.csv, lineups.csv)")
    p.add_argument("--extra", required=True, help="metadata/<match> of the multi-source crawl (wikipedia/squads.csv "
                                                  "gives the page of each player, wikidata/people.csv)")
    p.add_argument("--fifa", default=None, help="folder with raw/match.json (default: --metadata)")
    p.add_argument("--out", default=None, help="default: <metadata>/prekickoff")
    p.add_argument("--stadium_page", default="MetLife Stadium",
                   help="Wikipedia page of the stadium (FIFA names it differently during the World Cup)")
    p.add_argument("--competition_page", default="2026 FIFA World Cup")
    p.add_argument("--offline", action="store_true", help="no Wikipedia request: only the pages in raw/wiki")
    p.add_argument("--contact", default=os.environ.get("WIKI_CONTACT", ""),
                   help="contact (URL or e-mail) added to the User-Agent, as the Wikimedia robot policy asks "
                        "(env WIKI_CONTACT)")
    return p


if __name__ == "__main__":
    main(parser().parse_args())
