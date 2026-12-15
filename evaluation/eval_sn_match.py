"""(v8.47) One command, on the PC, after a RunPod run of a SoccerNet test game: every score of the YES flow and of the
NO flow against the labels of the game, and one report in Vietnamese.

The labels (Labels-v2.json + Labels-caption.json) are the answer: they are read HERE ONLY, never on the pod.

1. YES, what SoccerNarrate SAID (<fill>/yes/{1,2}_720p.vtt) - pipeline/check_yes.py --labels_dir:
       event recall / precision per type, latency, missed events; background sentences of SoccerNarrate checked
2. YES names (yes_flow/evaluate.py, the scores of the 45-game baseline): mentions in the line-up, players on the pitch
       at that second, scorer named within 60 s of a goal, booked player named
3. YES + NO, what was HEARD (the clips, at the time they are really played) - evaluation/compare_versions.py
       --labels_dir: recall / recall@5 s / latency of the event lines heard, precision, short calls; NO share, LLM
       share, leak flags, repeats, distinct facts; speech share, longest silence, late lines
4. NO lines, are they TRUE (new in v8.47): every NO line heard (and every line of the NO pool) is checked with the
   fact checker of check_yes (names in the line-up and on the pitch, score / clock / competition / venue against the
   labels at that second) and against its SOURCE fact (the pre-kickoff fact the line was written from: the LLM may
   only rephrase it):
       WRONG        a checked fact is false (a score that is not the score at that second, a player not in the match,
                    a wrong clock, a wrong venue / competition)
       UNSUPPORTED  a number or a name the source fact does not have (the LLM added it: maybe true, not grounded)
       DOUBT        a name the checker is not sure of, a player not on the pitch at that time, another team
       OK           every checked fact is true      SOURCED  the claims come from the source fact (Wikipedia before
                                                              the match day, form / table / head to head)
       UNVERIFIABLE / PLAY   nothing that can be checked
   and the leak check: a NO line that says the final score, a goal before it happened, or the attendance.

usage (repo root):
    python -m evaluation.eval_sn_match --metadata "../video_test/metadata/<game>" \
        --labels_dir "../video_test/england_epl/2015-2016/<game>" --fill "<out>/<game>" --label v8.47 \
        [--yes_vtt "<folder with 1_720p.vtt>"]      (default <fill>/yes)
    -> <fill>/eval: BAO_CAO.md, no_check.csv, no_pool_check.csv, names_yes.json, check_yes/, version_metrics/
"""
import csv
import json
import os
import re
from argparse import ArgumentParser
from collections import Counter

from evaluation import compare_versions as CV
from pipeline import check_yes as CY
from yes_flow import evaluate as YE
from yes_flow import names as N
from yes_flow import roster as R
from yes_flow.vtt import read_vtt
from yes_flow.yes_events import stream

LIVE_TOPICS = {"score", "recap", "clock", "stats"}
LIVE_PHASES = {"half_time", "second_half", "late_game", "full_time"}
ORDER = ["WRONG", "UNSUPPORTED", "DOUBT", "OK", "SOURCED", "UNVERIFIABLE", "PLAY"]
NUMW = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                   "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
NUMW.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
             "hundred": 100, "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
             "eighth": 8, "ninth": 9, "tenth": 10, "half": None, "once": 1, "twice": 2, "nil": 0})
ORD = re.compile(r"(\d+)(st|nd|rd|th)\b")
COMMON = set("""I The A An It He His She They Their This That These Those What When Where Who And But Or So With Now
Here There We Our You Your Welcome Both Still Well Yes No Not Just Only Also Even Today Tonight Tonight's Today's
Let's Let Meanwhile Over Under After Before Since As At In On Of For From To By Into Out Up Down Off All Every Some
Any One Two Three Four Five Six Seven Eight Nine Ten Half Second First Third Minute Minutes Goal Goals Corner Free
Kick Throw Penalty Card Yellow Red Remember Keep Plenty Lots Quite Very Such Big Great Good Real Mr""".split())
MONTHS = set("January February March April May June July August September October November December Monday Tuesday "
             "Wednesday Thursday Friday Saturday Sunday".split())


def pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def numbers(text):
    """the numbers a text states: digits (1,234 -> 1234), ordinals, number words; 'thirty-five' -> 35"""
    out = set()
    t = text.lower().replace(",", "")
    for m in re.finditer(r"\b\d+(?:\.\d+)?\b", t):
        out.add(float(m.group(0)))
    for m in re.finditer(r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[- ](one|two|three|four|five|six|"
                         r"seven|eight|nine)\b", t):
        out.add(float(NUMW[m.group(1)] + NUMW[m.group(2)]))
    for w in re.findall(r"[a-z]+", t):
        if NUMW.get(w) is not None:
            out.add(float(NUMW[w]))
    return out


def proper_names(text):
    """runs of capitalised words that are not the first word of a sentence (unless followed by another one)"""
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        toks = re.findall(r"[A-Za-zÀ-ÿ][\w'’\-À-ÿ]*", sent)
        run = []
        for i, w in enumerate(toks + [""]):
            cap = bool(w) and w[0].isupper() and w not in COMMON and w not in MONTHS
            if cap and not (i == 0 and not (len(toks) > 1 and toks[1][0].isupper())):
                run.append(w)
            elif run:
                out.append(" ".join(run))
                run = []
    return out


class NoChecker:
    """the check_yes fact checker + grounding against the source fact of the line"""

    def __init__(self, fc, pk, info, extra_names):
        self.fc = fc
        known = " ".join([info.get(k, "") for k in ("home_team", "away_team", "stadium", "city", "competition",
                                                    "referee", "home_head_coach", "away_head_coach")] + extra_names)
        known += " " + " ".join(p["name"] for p in R.people(pk)) if pk else ""
        self.known = set(N.plain(known).split()) | {"united", "utd", "premier", "league", "st", "james", "park"}

    def check(self, text, src, half, t_video, wrote_llm, live):
        """live: a line about this match now (score, clock, recap, half-time / full-time): its scores and clock are
        checked against the labels; else a score of the source fact is a PAST result (form, head to head)"""
        text = POSS.sub(r"\1", text)          # (v8.49) "Chelsea's Stamford Bridge" is Chelsea + Stamford Bridge
        facts = self.fc.facts(text, half, t_video)
        src_p = N.plain(src or "")
        past = () if live else ("score",)
        out = []
        for kind, surf, v, why in facts:
            if v in ("WRONG", "DOUBT", "UNVERIFIABLE") and kind in ("name", "team", "history", "venue", "competition")\
                    + past and in_text(surf, src):
                v, why = "SOURCED", "in the source fact" + (" (a past result)" if kind == "score" else "")
            out.append((kind, surf, v, why))
        if wrote_llm and src and text.strip() != src.strip():
            checked = {N.plain(s) for k, s, _, _ in facts if k in ("score", "clock")}
            extra = numbers(text) - numbers(src) - form_counts(src)
            for n in sorted(extra):
                if any(str(int(n)) in c or c in str(int(n)) for c in checked):
                    continue
                if n in (1.0,):  # "one of", "the first": too common to mean a claim
                    continue
                out.append(("number", f"{n:g}", "UNSUPPORTED", "not in the source fact"))
            src_words = set(src_p.split())
            for nm in proper_names(text):
                words = set(N.plain(nm).split())
                if words and not words <= (src_words | self.known) and not in_text(nm, src):
                    out.append(("name", nm, "UNSUPPORTED", "not in the source fact nor in the match data"))
        if src and not out:
            out.append(("fact", "", "SOURCED", "line written from a pre-kickoff fact"))
        return out


POSS = re.compile(r"(\w)['’]s\b")
FORM = re.compile(r"last (?:five|5) results?:([^.]*)", re.I)


def form_counts(src):
    """(v8.49) 'last five results: loss, win, loss, loss and win' -> {5, 2, 3}: counting them is not inventing"""
    m = FORM.search(src or "")
    if not m:
        return set()
    words = re.findall(r"\b(win|draw|loss|won|drew|lost)\b", m.group(1).lower())
    kind = {"won": "win", "drew": "draw", "lost": "loss"}
    c = {}
    for w in words:
        c[kind.get(w, w)] = c.get(kind.get(w, w), 0) + 1
    return {float(v) for v in c.values()} | {float(len(words))}


def flat(s):
    """for 'is it in the source': lower case, one kind of dash, no spaces around it, digits kept"""
    s = re.sub(r"\s*[-–—]\s*", "-", (s or "").lower())
    return " " + re.sub(r"[^\w\-']+", " ", s).strip() + " "


def in_text(surf, src):
    f = flat(surf).strip()
    return bool(f) and (f in flat(src) or (bool(N.plain(surf)) and N.plain(surf) in N.plain(src or "")))


def verdict(facts):
    vs = {v for _, _, v, _ in facts}
    return next((v for v in ORDER if v in vs), "PLAY")


def leak_flags(text, info, goals, half, t_video):
    """a NO line that knows the future: the final score before full time, a goal before it happened, attendance"""
    flags = []
    hs, as_ = info.get("home_score", ""), info.get("away_score", "")
    low = text.lower()
    if hs and as_ and re.search(rf"\b{hs}\s*[-–]\s*{as_}\b|\b{as_}\s*[-–]\s*{hs}\b", text):
        done = [g for g in goals if (g[0], g[1]) <= (half, t_video)]
        if len(done) < len(goals):
            flags.append(f"final score {hs}-{as_} said before the last goal")
    att = info.get("attendance", "")
    if att and (att in text.replace(",", "") or f"{int(att):,}" in text if att.isdigit() else False):
        flags.append("attendance (known only after the match)")
    if re.search(r"\b(went on to|would go on|ended (?:in|with)|final score|full-time score)\b", low):
        flags.append("talks about the end of the match")
    return flags


def no_lines(fill, game):
    """-> (heard NO clips [(half, start, text, rec)], pool [(half, second, text, rec)])"""
    pool_p = os.path.join(fill, "no", game, "commentary_timeline.json")
    pool = [c for c in json.load(open(pool_p, encoding="utf-8"))["comments"] if c.get("flow") == "no"] \
        if os.path.exists(pool_p) else []
    by_text = {}
    for c in pool:
        by_text.setdefault(c["text"], c)
    audio = json.load(open(os.path.join(fill, "video", "audio_timeline.json"), encoding="utf-8"))
    # the schedule says which NO lines an event cut (live scheduler) and their full text (= the pool line)
    tl_p = os.path.join(fill, "timeline", "commentary_timeline.json")
    sched = {c["text"]: c for c in json.load(open(tl_p, encoding="utf-8"))["comments"] if c.get("flow") == "no"} \
        if os.path.exists(tl_p) else {}

    def rec_of(text):
        s = sched.get(text, {})
        full = s.get("full_text") or text
        rec = by_text.get(full) or by_text.get(text)
        if rec is None:
            t = text.strip()
            rec = next((c for c in pool if t and c["text"].startswith(t)), {})
        if s.get("cut") or (rec and rec.get("text") != text):
            # cut at a sentence end: heard whole sentences; else cut in the middle of a sentence
            return dict(rec, cut="mid-sentence" if not re.search(r"[.!?][\"')]*\s*$", text) else "sentence end")
        return rec
    heard = [(c["half"], c["start"], c["text"], rec_of(c["text"])) for c in audio["clips"] if c.get("flow") == "no"]
    return sorted(heard, key=lambda x: (x[0], x[1])), [(c["half"], c["second"], c["text"], c) for c in pool]


def yes_names(yes_dir, labels_dir, pk_cap, halves):
    cap = json.load(open(os.path.join(labels_dir, "Labels-caption.json"), encoding="utf-8"))
    v2 = json.load(open(os.path.join(labels_dir, "Labels-v2.json"), encoding="utf-8"))
    pk = R.pre_kickoff(cap)
    tr = YE.truth(cap, v2)
    idx = N.build_index(R.people(pk))
    stop = N.stop_words([pk["home"]["team"], pk["away"]["team"], pk["venue"], pk["venue"].split("(")[-1]])
    rows = {"raw": [], "checked": []}
    for h in halves:
        p = os.path.join(yes_dir, f"{h}_720p.vtt")
        if not os.path.exists(p):
            continue
        cues = read_vtt(p)
        recs = YE.name_records(stream(cues), idx, stop, check=True)
        for variant in rows:
            rows[variant].append(YE.name_scores(recs, h, pk, tr, cues[-1]["end"] if cues else 0, variant))
    return {k: YE.summarize(v) for k, v in rows.items() if v}


def main(a):
    game = os.path.basename(os.path.normpath(a.metadata))
    out = a.out or os.path.join(a.fill, "eval")
    yes_dir = a.yes_vtt or os.path.join(a.fill, "yes")
    os.makedirs(out, exist_ok=True)
    info = {r["field"]: r["value"] for r in R._read_csv(os.path.join(a.metadata, "match_info.csv"))}
    pk = R.pre_kickoff_from_metadata(a.metadata)

    print("== 1. YES (.vtt of SoccerNarrate) vs Labels-v2: pipeline/check_yes.py")
    CY.main(CY.parser().parse_args(["--vtt_dir", yes_dir, "--metadata", a.metadata, "--labels_dir", a.labels_dir,
                                    "--out", os.path.join(out, "check_yes"), "--halves", *map(str, a.halves)]))
    bg_yes = Counter(r["verdict"] for r in R._read_csv(os.path.join(out, "check_yes", "background.csv")))
    truth_rows = R._read_csv(os.path.join(out, "check_yes", "events_truth.csv"))
    by_type = {}
    for r in truth_rows:
        if r["caught"] in ("yes", "NO"):
            d = by_type.setdefault(r["type"], [0, 0])
            d[0] += 1
            d[1] += r["caught"] == "yes"
    ev_yes = Counter(r["status"] for r in R._read_csv(os.path.join(out, "check_yes", "events_yes.csv")))

    print("== 2. YES names: yes_flow/evaluate.py scores")
    names = yes_names(yes_dir, a.labels_dir, pk, a.halves)
    json.dump(names, open(os.path.join(out, "names_yes.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    print("== 3. heard (YES + NO): evaluation/compare_versions.py")
    CV.main(CV.parser().parse_args(["--metadata", a.metadata, "--labels_dir", a.labels_dir, "--model_vtt", yes_dir,
                                    "--model_label", "SoccerNarrate (.vtt)", "--version", f"{a.label}={a.fill}",
                                    "--out", os.path.join(out, "version_metrics"),
                                    "--halves", *map(str, a.halves)]))
    vm = json.load(open(os.path.join(out, "version_metrics", "version_metrics.json"), encoding="utf-8"))["rows"]

    print("== 4. NO lines: true? grounded? leak?")
    truth, subs, _ = CY.read_soccernet(a.labels_dir)
    truth = CY.merge_truth(truth)
    goals = [(e["half"], e["t"], e["side"]) for e in truth if "goal" in e["types"]]
    starters = {p["id"] for s in ("home", "away") for p in pk.get(s, {}).get("starters", [])}
    fc = CY.FactChecker(pk, info, goals, subs, starters, {1: 0.0, 2: 0.0}, True)
    facts_csv = R._read_csv(os.path.join(a.metadata, "prekickoff", "facts.csv"))
    nc = NoChecker(fc, pk, info, [f["subject"] for f in facts_csv])
    heard, pool = no_lines(a.fill, game)
    res = {}
    for name, items in (("no_check", heard), ("no_pool_check", pool)):
        rows = []
        for half, t, text, rec in items:
            llm = rec.get("source", "") not in ("", "template")
            live = rec.get("topic") in LIVE_TOPICS or rec.get("phase") in LIVE_PHASES or not rec
            facts = nc.check(text, rec.get("fact", ""), half, t, llm, live)
            lk = leak_flags(text, info, goals, half, t)
            rows.append({"half": half, "video": CY.fmt(t), "clock": CY.clock_txt(half, t), "verdict": verdict(facts),
                         "leak": "; ".join(lk), "writer": rec.get("source", "?"), "topic": rec.get("topic", ""),
                         "cut": rec.get("cut", ""),
                         "text": text, "source_fact": rec.get("fact", ""),
                         "facts": " | ".join(f"{k} '{x}': {v}" + (f" ({w})" if w else "") for k, x, v, w in facts)})
        CY.write_csv(os.path.join(out, f"{name}.csv"), rows, ["half", "video", "clock", "verdict", "leak", "writer",
                                                             "topic", "cut", "text", "source_fact", "facts"])
        res[name] = rows

    # ---- report
    L = [f"# Đánh giá trận SoccerNet: {game} ({a.label})", "",
         f"- Đáp án: Labels-v2.json + Labels-caption.json của trận (chỉ đọc ở bước chấm này, pod không có).",
         f"- Luồng YES: SoccerNarrate-7B ({yes_dir}). Luồng NO: {a.fill}/no.", ""]
    L += ["## 1. YES: SoccerNarrate nói gì (file .vtt)", "",
          "| Loại sự kiện | Số nhãn | Bắt được | Recall |", "|---|---|---|---|"]
    for typ in CY.ORDER:
        if typ in by_type:
            n, k = by_type[typ]
            L.append(f"| {typ} | {n} | {k} | {pct(k, n)}% |")
    n_all = sum(v[0] for v in by_type.values())
    k_all = sum(v[1] for v in by_type.values())
    L += [f"| **tổng** | {n_all} | {k_all} | {pct(k_all, n_all)}% |", "",
          f"- Câu sự kiện của YES: đúng (có nhãn thật gần đó) {ev_yes.get('OK', 0)}, không có thật "
          f"{ev_yes.get('NOT_REAL', 0)}, cần xem video {ev_yes.get('CHECK', 0)} → precision "
          f"{pct(ev_yes.get('OK', 0), ev_yes.get('OK', 0) + ev_yes.get('NOT_REAL', 0))}%.",
          "- Câu nền của SoccerNarrate: " + ", ".join(f"{k} {bg_yes.get(k, 0)}" for k in
                                                     ("WRONG", "DOUBT", "OK", "UNVERIFIABLE", "PLAY")) +
          f" (sai {pct(bg_yes.get('WRONG', 0), sum(bg_yes.values()))}%).", ""]
    if names:
        s = names.get("checked") or names.get("raw")
        r0 = names.get("raw", {})
        L += ["## 2. YES: tên cầu thủ", "",
              f"- Tên nhắc tới / giờ: {r0.get('mentions_per_h')}; đúng người của trận (trước kiểm tra tên): "
              f"{r0.get('in_roster_%')}%, không có trong trận: {r0.get('not_in_roster_%')}%.",
              f"- Cầu thủ được nhắc đang trên sân lúc đó: {s.get('on_pitch_%')}%.",
              f"- Bàn thắng: {s.get('goals')}; nêu tên người ghi trong 60 s: {s.get('scorer_named_%')}%; khi có nêu "
              f"tên thì đúng người: {s.get('scorer_right_%')}%. Thẻ: {s.get('cards')}; nêu tên người bị thẻ: "
              f"{s.get('booked_named_%')}%.", ""]
    L += ["## 3. Nghe được gì (YES + NO, theo thời điểm clip thật sự phát)", "",
          "| metric | " + " | ".join(r["version"] for r in vm) + " |", "|---|" + "---|" * len(vm)]
    cols = list(dict.fromkeys(k for r in vm for k in r if k != "version"))
    for c in cols:
        L.append(f"| {c} | " + " | ".join("" if r.get(c) is None else str(r.get(c)) for r in vm) + " |")
    L.append("")
    for name, title in (("no_check", "câu NO được nghe"), ("no_pool_check", "toàn bộ câu NO đã viết (pool)")):
        rows = res[name]
        c = Counter(r["verdict"] for r in rows)
        llm = [r for r in rows if r["writer"] not in ("template", "?", "")]
        cl = Counter(r["verdict"] for r in llm)
        leaks = [r for r in rows if r["leak"]]
        L += [f"## 4. NO: {title} ({len(rows)} câu, LLM viết {len(llm)})", "",
              "| Kết luận | Tất cả | Câu LLM viết |", "|---|---|---|"]
        for v in ORDER:
            L.append(f"| {v} | {c.get(v, 0)} ({pct(c.get(v, 0), len(rows))}%) | {cl.get(v, 0)} |")
        cuts = [r for r in rows if r.get("cut")]
        mid = [r for r in cuts if r["cut"] == "mid-sentence"]
        if cuts:
            L += ["", f"- Câu NO bị cắt vì có sự kiện YES chen vào: {len(cuts)}; trong đó {len(mid)} bị cắt **giữa câu**"
                      f" (nghe dở dang, có thể gây hiểu nhầm" + (f", vd. \"{mid[0]['text']}\"" if mid else "") +
                  f"), còn lại cắt ở cuối một câu. Câu bị cắt được chấm theo câu gốc trong kho."]
        L += ["", f"- Lộ tương lai (leak): {len(leaks)} câu." + "".join(
            f"\n  - {r['half']} - {r['video']}: {r['text']} ← {r['leak']}" for r in leaks[:10])]
        bad = [r for r in rows if r["verdict"] in ("WRONG", "UNSUPPORTED")]
        if bad:
            L += ["- Các câu sai / thêm thông tin không có nguồn (tối đa 15):"]
            L += [f"  - {r['half']} - {r['video']} [{r['verdict']}] {r['text']}  {{{r['facts']}}}" for r in bad[:15]]
        L.append("")
    if facts_csv:
        by = Counter(f["category"] for f in facts_csv)
        L += ["## 5. Dữ liệu trước giờ bóng lăn mà NO dùng", "",
              f"- prekickoff/facts.csv: {len(facts_csv)} fact ({', '.join(f'{k} {v}' for k, v in by.most_common())}), "
              f"{len({f['subject'] for f in facts_csv})} chủ thể; mọi fact có revision Wikipedia cũ hơn ngày đấu.", ""]
    L += ["## Cách đọc", "",
          "- WRONG: một thông tin kiểm tra được mà sai (tỉ số, đồng hồ, cầu thủ không có trong trận, sân, giải).",
          "- UNSUPPORTED: LLM thêm con số / tên không có trong fact nguồn (có thể đúng nhưng không có căn cứ).",
          "- DOUBT: tên không chắc, cầu thủ không có trên sân lúc đó, nhắc một đội khác.",
          "- OK: các thông tin kiểm tra được đều đúng. SOURCED: thông tin lấy từ fact trước trận (Wikipedia trước "
          "ngày đấu, phong độ, BXH, đối đầu).",
          "- UNVERIFIABLE / PLAY: không có gì kiểm tra được.",
          "- Chi tiết: check_yes/yes_review.txt, no_check.csv, no_pool_check.csv, version_metrics/."]
    text = "\n".join(L) + "\n"
    with open(os.path.join(out, "BAO_CAO.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"-> {os.path.join(out, 'BAO_CAO.md')}")


def parser():
    p = ArgumentParser(description="every score of a SoccerNet test game (YES + NO) against its labels")
    p.add_argument("--metadata", required=True, help="video_test/metadata/<game> (the pre-kickoff data of the run)")
    p.add_argument("--labels_dir", required=True, help="the game folder with Labels-v2.json + Labels-caption.json")
    p.add_argument("--fill", required=True, help="output folder of the RunPod run (fill_output.tgz unpacked)")
    p.add_argument("--yes_vtt", default=None, help="folder with 1_720p.vtt / 2_720p.vtt (default <fill>/yes)")
    p.add_argument("--label", default="v8.47")
    p.add_argument("--halves", type=int, nargs="+", default=[1, 2])
    p.add_argument("--out", default=None, help="default <fill>/eval")
    return p


if __name__ == "__main__":
    main(parser().parse_args())
