"""Player names in the yes-flow text: find the mentions, match them to the pre-kickoff roster, check them (C1, v8.7).

Mentions: runs of capitalised words ("Diego Costa", "Costa", "de Gea"), minus common words, team / place /
competition words. A mention is matched to the people of the roster (players, coaches, referee: roster.people)
with a phonetic + spelling score, as SoccerNarrate's own name fixing (data_pipeline/asr_curation/
phonetic_roster_linker.py: phoneme Levenshtein with a small weight on Jaro-Winkler; accept when top1 > tau and
top1 - top2 > margin). No espeak here: a light English phonetic key (no dependency) stands in for the phonemes.

    score(mention, person) = max over the person's forms (full name, surname, short name) of
                             W_PH * sim(key(mention), key(form)) + (1 - W_PH) * sim(plain(mention), plain(form))

Name check (C1 part 2), applied to each chunk as soon as it is said (causal):
    matched (score >= --tau and margin >= --margin)       -> the roster spelling of that person
    unknown (best score < --tau_unknown)                  -> "the player" (never say a name not in the game)
    in between                                            -> kept as said
"""
import os
import re
import unicodedata
from difflib import SequenceMatcher

LISTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lists")


def _read(name):
    try:
        with open(os.path.join(LISTS, name), encoding="utf-8") as f:
            return [l.strip() for l in f if l.strip() and not l.startswith("#")]
    except OSError:
        return []

W_PH = 0.5
TAU, MARGIN, TAU_UNKNOWN = 0.80, 0.06, 0.70

COMMON = set("""a an the and but or so if then than that this these those there here it its it's he she they we you i
his her their our your my me him them us what who whom whose which when where why how now well oh ah yes no not just
only also still very really great good nice lovely brilliant superb fine super big huge little first second third
last next final early late half time full minute minutes goal goals corner corners free kick kicks penalty penalties
referee ref keeper goalkeeper captain manager boss coach sir mr mister fans crowd ball side team teams club clubs
league cup champions premier europa uefa fifa var world european english spanish italian german french dutch
portuguese brazilian argentine argentinian belgian swiss scottish welsh irish african american
monday tuesday wednesday thursday friday saturday sunday january february march april may june july august
september october november december god christ and ok okay wow look come go get let lets let's that's what's
there's he's she's they're we're you're it'll that'll who's one two three four five six seven eight nine ten
north south east west city united real athletic atletico sporting inter ac fc as bayern borussia
stadium park road lane bridge arena ground""".split())
# words said in lower case in the SoccerNarrate commentary (not names), and words of the team names
LEX = set(_read("common_words.txt"))
TEAM_WORDS = {w for t in _read("team_names.txt") for w in re.sub(r"[^a-z ]", " ", t.lower()).split() if len(w) > 2}
PARTICLES = {"de", "da", "di", "del", "della", "van", "von", "der", "den", "dos", "das", "le", "la", "ter", "el", "al"}
WORD = r"[A-ZÀ-ÖØ-Þ][\w'’\-]*"
MENTION = re.compile(rf"{WORD}(?:\s+(?:(?:{'|'.join(PARTICLES)})\s+)?{WORD})*")


def plain(s):
    s = unicodedata.normalize("NFKD", (s or "").replace("ø", "o").replace("Ø", "O").replace("æ", "ae").replace("ß", "ss"))
    return re.sub(r"[^a-z ]", "", "".join(ch for ch in s if not unicodedata.combining(ch)).lower()).strip()


def phon_key(s):
    """Light English sound key: similar-sounding spellings get the same key ('Ranaldo' ~ 'Ronaldo', 'Ozil' ~
    'Oezil', 'Kante' ~ 'Kanté'). Vowels are kept (names are short: merging them makes 'Tarek' ~ 'Toure')."""
    s = plain(s).replace(" ", "")
    if not s:
        return ""
    for a, b in (("sch", "sh"), ("tch", "ch"), ("ph", "f"), ("ck", "k"), ("qu", "kw"), ("gh", "g"), ("th", "t"),
                 ("dj", "j"), ("ll", "l"), ("ou", "u"), ("oe", "o"), ("ae", "e"), ("ue", "u"), ("ie", "i"),
                 ("ei", "i"), ("y", "i"), ("w", "v"), ("z", "s"), ("x", "ks"), ("q", "k")):
        s = s.replace(a, b)
    s = re.sub(r"c(?=[eiy])", "s", s).replace("c", "k")
    s = re.sub(r"[aeiou]+", "a", s)  # every vowel group is one vowel
    s = re.sub(r"(.)\1+", r"\1", s)  # double letters
    s = re.sub(r"h(?![a])", "", s)  # silent h
    return s


def sim(a, b):
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def forms(person):
    name = person.get("name", "")
    toks = name.split()
    out = {name}
    if toks:
        out.add(toks[-1])
        if len(toks) >= 2:
            out.add(toks[0])  # "Cesc", "Sergio": commentators use first names too (ambiguous ones fail the margin)
        if len(toks) >= 3 and toks[-2].lower() in PARTICLES:
            out.add(" ".join(toks[-2:]))
    if person.get("short"):
        out.add(re.sub(r"\s+[A-Z]\.$", "", person["short"]))
    return {f for f in out if f}


def build_index(people):
    idx = []
    for p in people:
        for f in forms(p):
            idx.append((p, f, plain(f), phon_key(f)))
    return idx


def stop_words(extra):
    """Common words plus the words of team names, venue, city, competition (not person names)."""
    s = set(COMMON) | TEAM_WORDS
    for e in extra:
        s.update(plain(e).split())
    return s


def _common(word, stop):
    """'We've', "Hasn't", "There's" -> True: a contraction of a common word, not a name. (v8.28) any n't / 're / 've /
    'll / 'd / 'm form too ("Didn't", "Couldn't": their base is not a word of the lists)."""
    w = plain(word.replace("’", "'"))
    base = re.split(r"'", word.replace("’", "'").lower())[0]
    return w in stop or (("'" in word or "’" in word) and (plain(base) in LEX or plain(base) in COMMON
                                                         or re.search(r"(n't|'re|'ve|'ll|'d|'m)$",
                                                                      word.replace("’", "'").lower()) is not None))


def mentions(text, stop, starts_sentence=True):
    """[(start, end, surface, sentence_initial_single_word)] of capitalised runs that may be person names."""
    out = []
    for m in MENTION.finditer(text or ""):
        words = m.group(0).split()
        # drop leading / trailing common words ("And Costa" -> "Costa", "Costa There" -> "Costa")
        while words and (_common(words[0], stop) or (len(words) > 1 and plain(words[0]) in LEX)):
            words = words[1:]
        while words and (_common(words[-1], stop) or (len(words) > 1 and plain(words[-1]) in LEX)):
            words = words[:-1]
        if not words:
            continue
        surface = " ".join(words)
        if len(plain(surface)) < 3 or all(plain(w) in stop or plain(w) in PARTICLES for w in words):
            continue
        surface = re.sub(r"['’]s$", "", surface)  # possessive: "Costa's" -> "Costa"
        start = text.find(surface, m.start())
        before = text[:start].strip()
        initial = (starts_sentence and not before) or before[-1:] in (".", "!", "?")
        out.append((start, start + len(surface), surface, initial and len(words) == 1))
    return out


def match(surface, index):
    """-> (best person or None, best score, margin to the best *other* person, matched form)."""
    pm, km = plain(surface), phon_key(surface)
    best = {}
    for p, f, pf, kf in index:
        s = W_PH * sim(km, kf) + (1 - W_PH) * sim(pm, pf)
        if s > best.get(p["id"], (0, None, ""))[0]:
            best[p["id"]] = (s, p, f)
    ranked = sorted(best.values(), key=lambda x: -x[0])
    if not ranked:
        return None, 0.0, 0.0, ""
    s1, p1, f1 = ranked[0]
    s2 = ranked[1][0] if len(ranked) > 1 else 0.0
    return p1, s1, s1 - s2, f1


def check_text(text, index, stop, tau=TAU, margin=MARGIN, tau_unknown=TAU_UNKNOWN, replace_unknown="the player",
               starts_sentence=True):
    """-> (checked text, [mention records]). Each record: surface, person id / name, score, margin, verdict
    ('match' | 'unknown' | 'unsure'), replaced_by."""
    recs, out, pos = [], [], 0
    for a, b, surface, initial in mentions(text, stop, starts_sentence):
        p, s, mg, form = match(surface, index)
        ok = p and s >= tau and mg >= margin
        if not ok and (initial or all(plain(w) in LEX or plain(w) in stop for w in surface.split())):
            continue  # "Both", "Could", "Looking", "Chelsea": a capital at the start of a sentence, or not a name
        if p and s >= tau and mg >= margin:
            verdict, rep = "match", (form if len(surface.split()) == 1 else p["name"])
        elif s < tau_unknown:
            verdict, rep = "unknown", replace_unknown
        else:
            verdict, rep = "unsure", surface
        recs.append({"surface": surface, "id": p["id"] if p else None, "person": p["name"] if p else None,
                     "role": p.get("role") if p else None, "score": round(s, 3), "margin": round(mg, 3),
                     "verdict": verdict, "replaced_by": rep if rep != surface else ""})
        out.append(text[pos:a])
        out.append(rep if rep is not None else surface)
        pos = b
    out.append(text[pos:])
    return re.sub(r"\s+", " ", "".join(out)).strip(), recs
