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
A long --fill_reuse (run_fill_local --no_fill_reuse, default 3600 s) then keeps a fact from coming back while
others are left.
"""
from commentary import script_v2 as S

DYNAMIC = ("stats", "score", "clock", "recap")  # made from the time of the line: their cooldown stays
HALF2 = 20000


class LocalFiller(S.Filler):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.half1_len, self.rebased = None, False
        self.ways = {"rotation": 0, "new_fact": 0, "oldest_again": 0, "nothing": 0}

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


def install():
    """use LocalFiller in this process (fill_continuous looks script_v2.Filler up when it runs)"""
    S.Filler = LocalFiller
    return LocalFiller
