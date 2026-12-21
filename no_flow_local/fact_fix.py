"""(v8.55) The facts of the NO flow said right, and the LLM answers that change them rejected.

Found in the v8.53 / v8.54 runs (Newcastle Utd 2-2 Chelsea), all in this file:
- fix_text: "These two sides have met 5 times" (only the LAST 5 meetings are in head_to_head.csv: they have met
  more than 150 times) -> "In their last 5 meetings"; "(1)" after an award; "with International" (a national
  team without its name) -> "with his national team";
- Subjects: a Wikipedia lead sentence without its subject ("The club was founded in 1892", "Throughout its
  history, the desire for expansion...") was said next to another club or stadium and heard as theirs ("Newcastle
  were founded in 1905", "Stamford Bridge ... conflict with local residents"). The subject is put in ("The club" ->
  "Newcastle United", "he" -> "Cesar Azpilicueta"); a sentence that cannot get it ("This has led to...") is
  not said;
- Roster.wrong_team: an answer that puts a player or a coach of one team with the other ("Vurnon Anita ...
  represents Chelsea") when the fact does not;
- unsupported_count: a count the fact does not give ("Chelsea suffered two losses in 2015" from two results);
- signatures: one piece of information from two sources (the table "19th on 2 points", a capacity "52,405")
  is said once, not once per source.
"""
import re
import unicodedata

NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
             "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
COUNT_NOUNS = (r"wins?|losses|defeats?|victor(?:y|ies)|draws?|games|matches|goals|times|meetings|points|seasons|"
               r"titles|trophies|caps|appearances|clean sheets|league titles|cups")
COUNT_RE = re.compile(rf"\b(\d+|{'|'.join(NUM_WORDS[2:])})\s+(?:[\w-]+\s+){{0,2}}?({COUNT_NOUNS})\b", re.I)
ANAPHORA = re.compile(r"^(This|These|That|Those|Such|\w+ years? later|The following|The latter|The former)\b")


def number_of(token):
    t = token.lower()
    return NUM_WORDS.index(t) if t in NUM_WORDS else int(t) if t.isdigit() else None


def says_number(text, n):
    """n as a number of its own in text: '2' in '2 wins' or 'two', not in '2-1', '2015' or '22'"""
    if re.search(rf"(?<![\d\-–:./,]){n}(?![\d\-–:,]|\.\d)", text):
        return True
    return 0 <= n < len(NUM_WORDS) and re.search(rf"\b{NUM_WORDS[n]}\b", text, re.I) is not None


def fix_text(text, gender="men"):
    """wording of a fact that says something wrong or odd when read out"""
    if not text:
        return text
    t = re.sub(r"These two sides have met (\d+) times:", r"In their last \1 meetings:", text)
    t = re.sub(r"\b[Hh]ave met (\d+) times\b", r"in their last \1 meetings", t)
    t = re.sub(r"\s*\((\d+)\)", "", t)  # 'Goal of the Season (1) in 2005-06'
    t = re.sub(r"\bwith International\b", "with " + ("her" if gender == "women" else "his") + " national team", t)
    return re.sub(r"\s+", " ", t).strip()


def teams_of(ctx):
    """team name -> words that name it in a sentence ('Newcastle Utd': Newcastle Utd / United, Newcastle)"""
    out = {}
    for team in (ctx.home, ctx.away):
        if not team:
            continue
        names = {team, team.replace("Utd", "United"), team.replace("United", "Utd")}
        first = team.split()[0]
        if len(team.split()) > 1 and len(first) >= 5 and first.lower() not in ("real", "sporting", "athletic", "inter"):
            names.add(first)
        out[team] = names
    return out


def team_re(names):
    # 'Newcastle upon Tyne', 'Newcastle East End' are places / old clubs, not the team
    alts = "|".join(sorted((re.escape(n) for n in names), key=len, reverse=True))
    return re.compile(rf"\b(?:{alts})\b(?!\s+(?:upon|East|West)\b)")


class Roster:
    """who plays for / coaches which team (lineups.csv, staff.csv)"""

    def __init__(self, ctx):
        self.teams = teams_of(ctx)
        self.team_res = {t: team_re(n) for t, n in self.teams.items()}
        words = {}
        for r in list(ctx.lineups) + list(ctx.staff):
            team = r.get("team", "")
            if team not in self.teams:
                continue
            for w in {r.get("name", "").split()[-1] if r.get("name") else "", r.get("short_name", "")}:
                if len(w) >= 3:
                    words.setdefault(w, set()).add(team)
        # a word used by both teams names nobody for sure
        self.person = {w: next(iter(t)) for w, t in words.items() if len(t) == 1}
        self.person_re = re.compile(r"\b(" + "|".join(sorted(map(re.escape, self.person), key=len, reverse=True))
                                    + r")\b") if self.person else None
        self.name_words = {plain(w) for r in list(ctx.lineups) + list(ctx.staff)
                           for w in re.findall(r"[\w'’-]+", f"{r.get('name', '')} {r.get('short_name', '')}")}
        info = getattr(ctx, "info", {}) or {}  # pre-kickoff fields only: the venue, city, referee, coaches, teams
        self.name_words |= {plain(w) for k in ("competition", "stadium", "city", "country", "referee", "home_team",
                                               "away_team", "home_head_coach", "away_head_coach")
                            for w in re.findall(r"[\w'’-]+", str(info.get(k) or ""))}
        self.kind = {}
        for r in list(ctx.lineups) + list(ctx.staff):
            self.kind[r.get("name", "")] = "person"
        for t in self.teams:
            self.kind[t] = "club"

    def pairs(self, text):
        """(person word, team of the person, team named) in each part of the text"""
        out = set()
        if not self.person_re:
            return out
        for seg in re.split(r";|\.\s+|\bwhile\b|\bwhereas\b|\bbut\b", text):
            people = {(m.group(1), self.person[m.group(1)]) for m in self.person_re.finditer(seg)}
            named = {t for t, rx in self.team_res.items() if rx.search(seg)}
            for word, own in people:
                for t in named:
                    if t != own and own not in named:
                        out.add((word, own, t))
        return out

    def wrong_team(self, answer, fact):
        bad = self.pairs(answer) - self.pairs(fact)
        if bad:
            word, own, t = sorted(bad)[0]
            return f"wrong team ({word} of {own} said with {t})"
        return None

    def other_club(self, answer, fact):
        """(v8.56) the fact names one team only, the answer names the other one and not it: 'Founded in 1905,
        Chelsea have...' said as 'Newcastle United were founded in 1905' (v8.53 run)"""
        in_fact = {t for t, rx in self.team_res.items() if rx.search(fact)}
        in_answer = {t for t, rx in self.team_res.items() if rx.search(answer)}
        if len(in_fact) == 1 and in_answer and not in_answer & in_fact:
            return f"other team ({sorted(in_answer)[0]} instead of {next(iter(in_fact))})"
        return None

    def allowed_words(self):
        return {plain(w) for names in self.teams.values() for n in names for w in re.findall(r"[\w'’-]+", n)} \
            | self.name_words

    def subject_kind(self, subject):
        if subject in self.kind:
            return self.kind[subject]
        if any(subject in names for names in self.teams.values()):
            return "club"
        return "other"

    def mentions(self, text, subject):
        if subject in self.teams or any(subject in n for n in self.teams.values()):
            team = subject if subject in self.teams else next(t for t, n in self.teams.items() if subject in n)
            return bool(self.team_res[team].search(text)) or subject in text
        words = [w for w in re.findall(r"[\w'’]+", subject) if len(w) >= 4 and w.lower() not in ("league", "park")]
        return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words) or subject in text


def plain(word):
    return unicodedata.normalize("NFKD", word).encode("ascii", "ignore").decode().lower()


COMMON_NAMES = {"i", "premier", "league", "english", "uefa", "fifa", "fc", "afc"}


def unsupported_names(answer, allowed_text, extra=()):
    """(v8.56) a name (capitalised word, not the first of a sentence) of the answer that is in neither the fact nor
    the prompt (allowed_text) nor the team names: the LLM added it ('Lisbon Technical University' when the fact says
    'Technical University of Lisbon' passes: same words)"""
    allowed = {plain(w) for w in re.findall(r"[\w'’-]+", allowed_text)} | set(extra) | COMMON_NAMES
    for sent in re.split(r"(?<=[.!?;:—])\s+", answer):
        for i, tok in enumerate(re.findall(r"[\w'’-]+", sent)):
            if i == 0 or not tok[:1].isupper():
                continue
            w = plain(re.sub(r"['’]s$", "", tok))
            if w in allowed or all(p in allowed for p in re.split(r"[-']", w) if p):
                continue
            return f"name not in the fact '{tok}'"
    return None


def unsupported_count(answer, fact):
    """'two losses' when the fact gives no 2 of its own (only '3-1' and '2-1' results)"""
    for m in COUNT_RE.finditer(answer):
        n = number_of(m.group(1))
        if n is not None and n >= 2 and not says_number(fact, n):
            return f"count not in the fact '{m.group(0)}'"
    return None


def with_subject(text, subject, kind, competition=""):
    """the fact with its subject named, or None when it cannot be said alone (the subject is not in it)"""
    if ANAPHORA.search(text):
        return None
    t = text
    if kind == "club":
        t = re.sub(r"\b([Tt])he club's\b", subject + "'s", t, count=1)
        t = re.sub(r"\b([Tt])he club\b", subject, t, count=1)
        t = re.sub(r"\b[Tt]he ground\b", subject + "'s ground", t, count=1)
    elif kind == "person":
        if re.search(r"\b[Hh]e\b", t):
            t = re.sub(r"\b[Hh]e\b", subject, t, count=1)
        elif re.search(r"\b[Hh]is\b", t):
            t = re.sub(r"\b[Hh]is\b", subject + "'s", t, count=1)
        elif re.search(r"\bhim\b", t):
            t = re.sub(r"\bhim\b", subject, t, count=1)
    elif subject.lower().startswith("the league") and competition:
        t = re.sub(r"^The (season|fixtures)\b", rf"The {competition} \1", t)
    else:  # a stadium, a competition...
        t = re.sub(r"\b[Ii]ts\b", subject + "'s", t, count=1)
        t = re.sub(r"\bIt\b", subject, t, count=1)
    return t if t != text else None


def signatures(text):
    """pieces of information that two sources give in other words: the table place, a big number"""
    out = {"num:" + m.replace(",", "") for m in re.findall(r"\b\d{1,3}(?:,\d{3})+\b", text)}
    if re.search(r"\bpoints?\b", text, re.I):  # '19th with just 2 points, Chelsea are 15th on 7'
        for place, pts in re.findall(r"\b(\d+)(?:st|nd|rd|th)\s+(?:place\s+)?(?:with|on)\s+(?:just\s+|only\s+)?"
                                     r"(\d+|" + "|".join(NUM_WORDS) + r")\b", text, re.I):
            out.add(f"table:{place}:{number_of(pts)}")
    return out
