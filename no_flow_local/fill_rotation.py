"""(v8.54) Fewer repeats in the FILL lines of the NO flow, with no silences.

What was wrong (commentary/script_v2.py Filler, kept unchanged):
- the topics take equal turns. A small topic (venue 3 facts, competition 5, stadium 8, team 8) ran out after a few
  turns and came back every --fill_reuse seconds (600 = 10 min in the pipeline), while 300+ career / honours facts
  were never said. In the 10-min test, "The 2015-16 Premier League is the 24th season..." was said 10 times;
- the time of a line is half * 10000 + second, so at the start of half 2 every fact of half 1 looks 10000 s old
  and can come back at once.

What this does (in this process only: install() puts LocalFiller in place of script_v2.Filler before
commentary/no_flow_v2.py runs; the file itself is not changed):
1. the half-1 times are moved onto the half-2 clock when half 2 starts, so the cooldown counts real match time;
2. when the old filler has no line (every topic said recently, or its facts are cooling down), a fact NEVER said
   comes first, even from the topic just said: no silence and no repeat while new facts are left;
3. only when every fact has been said does one come back: the one said longest ago (with its next wording).
   Silence only if not a single fact fits the time left.
A long --fill_reuse (run_fill_local --no_fill_reuse, default 5400 s) then keeps a fact from coming back while
others are left.
(v8.55) The facts are said right (no_flow_local/fact_fix.py): their wording is fixed, a Wikipedia sentence gets its
subject or is not said, and one piece of information (the table, a capacity) is said once even when two facts
give it (also when the script said it: welcome, teams, table).
"""
from commentary import script_v2 as S
from no_flow_local import fact_fix as FF

DYNAMIC = ("stats", "score", "clock", "recap")  # made from the time of the line: their cooldown stays
HALF2 = 20000


class LocalFiller(S.Filler):
    script = []  # (half, second, text) of the script lines (welcome, teams, table...), set by install()

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.half1_len, self.rebased = None, False
        self.ways = {"rotation": 0, "new_fact": 0, "oldest_again": 0, "nothing": 0}
        type(self).last = self  # the filler of the run (its counts are printed at the end)
        self.roster = FF.Roster(self.ctx)
        self.fixes = {"wording": 0, "subject_added": 0, "not_said": 0, "same_info_as_script": 0}
        self._fix_items()
        self.sig = {id(it): FF.signatures(it.variants[0]) for it in self.items}
        for h, s, text in self.script:  # what the script says is not said again by a FILL line
            said = FF.signatures(text)
            for it in self.items:
                if self.sig[id(it)] & said:
                    it.uses += 1
                    it.last = max(it.last, h * 10000 + s)
                    self.fixes["same_info_as_script"] += 1

    def _fix_items(self):
        comp = self.ctx.info.get("competition", "") or ""
        keep = []
        for it in self.items:
            subject = it.key.split(":")[2] if it.key.startswith("pk:lead:") and it.key.count(":") >= 3 else None
            out = []
            for v in it.variants:
                t = FF.fix_text(v, self.ctx.gender)
                if t != v:
                    self.fixes["wording"] += 1
                if subject and not self.roster.mentions(t, subject):
                    t = FF.with_subject(t, subject, self.roster.subject_kind(subject), comp)
                    if t is None or not self.roster.mentions(t, subject):
                        continue
                    self.fixes["subject_added"] += 1
                out.append(t)
            if out:
                it.variants = out
                keep.append(it)
            else:
                self.fixes["not_said"] += 1
        self.items = keep

    def _use(self, it, now):
        """(v8.55) the facts that give the same information count as said too"""
        super()._use(it, now)
        mine = self.sig.get(id(it)) or set()
        if mine:
            for other in self.items:
                if other is not it and self.sig.get(id(other), set()) & mine:
                    other.uses += 1
                    other.last = max(other.last, now)

    def _rebase(self):
        """half-1 times (10000 + s) -> the half-2 clock (20000 + s - half-1 length): now - last = match seconds"""
        shift = HALF2 - 10000 - (self.half1_len or 2700)

        def move(v):
            return v + shift if 10000 <= v < HALF2 else v

        for it in self.items:
            it.last = move(it.last)
        self.last_cat = {k: move(v) for k, v in self.last_cat.items()}
        self.recap_last = {k: move(v) for k, v in self.recap_last.items()}
        self.rebased = True

    def _usable(self, half, second):
        stale = S.LINEUP_CATS if self.lineup_changed(half, second) else ()  # live: no line-up after the break
        off = self.gone_off(half, second)
        return [it for it in self.items if it.category not in stale and not (
                it.category in S.PLAYER_CATS and any(name in it.variants[0] for name in off))]

    def _take(self, it, budget, now):
        k = it.uses % len(it.variants)
        fit = self._fits(it.variants[k:] + it.variants[:k], budget)
        if not fit:
            return None
        self._use(it, now)
        self.last_cat[it.category] = now
        self.last_keys = [it.key]
        return it.category, fit[0]

    def pick(self, half, second, budget, half_len, after_yes="", relaxed=False):
        if half == 1:
            self.half1_len = half_len
        elif not self.rebased:
            self._rebase()
        cat, text = super().pick(half, second, budget, half_len, after_yes=after_yes, relaxed=relaxed)
        if text:
            self.ways["rotation"] += 1
            return cat, text
        now = half * 10000 + second
        last = max(self.last_cat, key=self.last_cat.get)  # the topic just said goes last
        usable = self._usable(half, second)
        new = sorted((it for it in usable if it.uses == 0),
                     key=lambda it: (it.category == last, self.last_cat.get(it.category, -1e9)))
        for it in new:
            got = self._take(it, budget, now)
            if got:
                self.ways["new_fact"] += 1
                return got
        again = sorted((it for it in usable if it.uses), key=lambda it: (it.last, it.category == last))
        for it in again:
            got = self._take(it, budget, now)
            if got:
                self.ways["oldest_again"] += 1
                return got
        self.ways["nothing"] += 1
        return None, None


def install(nf=None):
    """use LocalFiller in this process (fill_continuous looks script_v2.Filler up when it runs). nf: the module
    commentary.no_flow_v2 (imported, not run): its script lines get the same wording fixes, and the filler learns
    what they say"""
    S.Filler = LocalFiller
    if nf is not None:
        build, fill = nf.build_schedule, nf.fill_continuous

        def build_schedule(ctx, *args, **kw):
            lines, muted = build(ctx, *args, **kw)
            for line in lines:
                line.text = FF.fix_text(line.text, ctx.gender)
            return lines, muted

        def fill_continuous(ctx, lines, *args, **kw):
            LocalFiller.script = [(l.half, l.second, l.text) for l in lines]
            return fill(ctx, lines, *args, **kw)

        nf.build_schedule, nf.fill_continuous = build_schedule, fill_continuous
    return LocalFiller
