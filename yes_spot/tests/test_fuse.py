"""(v8.62) Tests of the YES fusion on the PC, no GPU, no model, no key:

  1. live_multi: one pass gives, for every delay L, exactly spot.infer(lookahead=L, live_step=1) (a fake model whose
     output depends on the whole clip and the position in it);
  2. the rules of yes_spot/fuse.py on hand-made lines and events;
  3. the whole local pipeline (Newcastle Utd 2-2 Chelsea, first --duration s of half 1, the .vtt of the v8.47 run, a
     fake LLM server, tones for the voice) with the fusion, and SoccerNarrate only; both scored by
     no_flow_local.eval_half, then yes_spot.compare_fused. The E2E-Spot events of this test are MADE UP (fixed times,
     not from the labels): it checks the plumbing, not the scores.

    python -m yes_spot.tests.test_fuse --out <scratch folder> [--duration 300]
"""
import json
import os
import shutil
import sys
import tempfile
from argparse import ArgumentParser

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
GAME = "2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea"
VT = os.path.join(os.path.dirname(REPO), "video_test")


class FakeFrames:
    def __init__(self, n):
        self.n = n
        rng = np.random.default_rng(0)
        self.v = rng.normal(size=(n, 3, 2, 2)).astype(np.float32)

    def clip(self, start, length):
        out = np.zeros((length, 3, 2, 2), np.float32)
        for k, i in enumerate(range(start, start + length)):
            if 0 <= i < self.n:
                out[k] = self.v[i]
        return out


class FakeModel:
    """per frame: softmax of (its own pixels, the mean of the clip, its position): the score of a frame changes with
    the clip it is seen in, as the GRU of E2E-Spot"""
    W = np.random.default_rng(1).normal(size=(3 * 2 * 2 + 2, 18)).astype(np.float32)

    def predict(self, x, use_amp=False):
        b, L = x.shape[:2]
        flat = x.reshape(b, L, -1)
        feat = np.concatenate([flat, np.broadcast_to(flat.mean(axis=(1, 2), keepdims=True), (b, L, 1)),
                               np.broadcast_to(np.arange(L, dtype=np.float32)[None, :, None] / L, (b, L, 1))], -1)
        z = feat @ self.W
        z = np.exp(z - z.max(-1, keepdims=True))
        return None, z / z.sum(-1, keepdims=True)


def test_live_multi():
    from yes_spot import live_multi as LM
    from yes_spot import spot as SP
    frames, model, cfg = FakeFrames(47), FakeModel(), {"clip_len": 10}
    res, _ = LM.infer_live_multi(model, cfg, frames, [0, 3, 6], batch=4, log_every=10 ** 6)
    for la in (0, 3, 6):
        sc, de, _ = SP.infer(model, cfg, frames, lookahead=la, live_step=1, batch=3, log_every=10 ** 6)
        assert np.allclose(res[la][0], sc, atol=1e-6), la
        assert (res[la][1] == de).all(), la
    print("OK live_multi: one pass = spot.infer(lookahead=L, live_step=1) for L = 0, 3, 6 (scores and decision times)")


def line(t, types, arrive, text="x", new=None):
    from yes_flow.yes_events import PRIORITY
    return {"t": t - 1, "event_t": t, "t_last": t + 1, "arrive": arrive, "text": text, "raw": text, "types": types,
            "priority": min(PRIORITY[x] for x in types), "new_types": new or list(types), "names": []}


def test_rules():
    from yes_spot import fuse as FU
    sn = [line(103, ["goal"], 108, "Mitrovic scores for Newcastle!"),       # goal: Spot 100 -> template at once + this
          line(300, ["goal"], 305, "What a goal from Hazard"),              # goal Spot never saw: dropped
          line(506, ["corner"], 507, "Corner for Chelsea"),                 # Spot corner 500 said 503: this line
          line(800, ["shot"], 802, "Hazard shoots wide"),                   # no Spot: kept as it is
          line(1012, ["corner"], 1013, "Another corner"),                   # Spot corner 1000, template at 1007: dup
          line(1200, ["yellow"], 1204, "Booked, Cahill"),                   # yellow, Spot 1198 known 1207: waits
          line(1400, ["shot", "goal"], 1403, "He shoots and scores!")]      # goal not confirmed, shot stays
    ev = [{"t": 100, "t_said": 104, "label": "Goal", "score": 0.9},
          {"t": 500, "t_said": 503, "label": "Corner", "score": 0.8},
          {"t": 700, "t_said": 703, "label": "Corner", "score": 0.8},        # no SoccerNarrate line: template
          {"t": 705, "t_said": 708, "label": "Corner", "score": 0.7},        # same corner again: dup
          {"t": 900, "t_said": 903, "label": "Throw-in", "score": 0.9},      # P4: not said
          {"t": 950, "t_said": 952, "label": "Shots on target", "score": 0.6},
          {"t": 955, "t_said": 957, "label": "Shots off target", "score": 0.6},  # same shot group within 10 s: dup
          {"t": 1000, "t_said": 1003, "label": "Corner", "score": 0.8},
          {"t": 1198, "t_said": 1207, "label": "Yellow card", "score": 0.7}]
    lines, st, log = FU.fuse_half(sn, ev, FU.Config(), half=1)
    by = {ln["text"]: ln for ln in lines}
    goal_tpl = [ln for ln in lines if ln.get("source") == "spot" and ln["types"] == ["goal"]]
    assert len(goal_tpl) == 1 and goal_tpl[0]["arrive"] == 104 and goal_tpl[0]["new_types"] == ["goal"], goal_tpl
    m = by["Mitrovic scores for Newcastle!"]
    assert m["new_types"] == [] and m["arrive"] == 108, m                 # says who, no second "Goal!"
    assert "What a goal from Hazard" not in by
    assert by["Corner for Chelsea"]["spot"] and not any(ln.get("source") == "spot" and ln["t"] == 500 for ln in lines)
    assert by["Hazard shoots wide"]["new_types"] == ["shot"]
    tpl700 = [ln for ln in lines if ln.get("source") == "spot" and ln["t"] == 700]
    assert len(tpl700) == 1 and tpl700[0]["arrive"] == 707 and tpl700[0]["text"] in FU.TEMPLATES["Corner"]
    assert not any(ln.get("source") == "spot" and ln["t"] in (705, 900, 955) for ln in lines)
    assert "Another corner" not in by and any(ln.get("source") == "spot" and ln["t"] == 1000 for ln in lines)
    assert by["Booked, Cahill"]["arrive"] == 1207
    assert by["He shoots and scores!"]["new_types"] == ["shot"] and "goal" not in by["He shoots and scores!"]["types"]
    assert st["spot_p4_not_said"] == 1 and st["spot_dup"] == 2 and st["sn_not_confirmed_goal"] == 2, st
    assert all(ln["t_last"] < ln["t"] for ln in lines if ln.get("source") == "spot")  # takes no background second
    texts = [ln["text"] for ln in lines if ln.get("source") == "spot"]
    assert all(t not in ("Goal!", "Penalty!", "Red card!") for t in texts)
    only, st2, _ = FU.fuse_half(sn, ev, FU.Config(mode="spot_only"), half=1)
    assert all(ln.get("source") == "spot" for ln in only) and st2["sn_lines_not_used"] == len(sn)
    same, _, _ = FU.fuse_half(sn, ev, FU.Config(mode="sn_only"), half=1)
    assert same == sn
    p4, _, _ = FU.fuse_half([], ev, FU.Config(voice_p4=True), half=1)
    assert any(ln["types"] == ["throwin"] for ln in p4)
    from yes_flow.yes_events import LABELS_V2
    seen = {}
    for lab, txts in FU.TEMPLATES.items():
        assert lab in LABELS_V2, lab
        for t in txts:
            assert seen.setdefault(t, LABELS_V2[lab]) == LABELS_V2[lab], (t, lab)  # a text names one group only
    print(f"OK fuse rules: template P1 at once + SoccerNarrate says who; unconfirmed goals dropped; matched line used; "
          f"P4 / duplicates not said; yellow waits for E2E-Spot; spot_only / sn_only / voice_p4 ({st['lines_out']} lines)")


def fake_events(out, duration):
    """MADE-UP events for the plumbing test (fixed times, not from the labels)"""
    labels = ["Kick-off", "Corner", "Foul", "Shots on target", "Throw-in", "Yellow card", "Indirect free-kick", "Goal"]
    ev = [{"t": float(t), "t_said": float(t) + 4.0, "label": labels[k % len(labels)], "score": 0.7}
          for k, t in enumerate(range(5, duration - 20, 35))]
    os.makedirs(out, exist_ok=True)
    json.dump({"half": 1, "mode": "live8s1", "events": ev},
              open(os.path.join(out, "spot_events_h1_live8s1.json"), "w", encoding="utf-8"), indent=1)
    return len(ev)


def test_pipeline(out, port, duration):
    from no_flow_local import eval_half as EH
    from yes_spot import compare_fused as CF
    from yes_spot import fuse as FU
    from yes_spot import run_fused as RF
    meta = os.path.join(VT, "metadata", GAME)
    vtt = os.path.join(VT, "output_v8.47", "yes", GAME)
    labels = os.path.join(VT, "england_epl", "2015-2016", GAME)
    assert os.path.exists(os.path.join(vtt, "1_720p.vtt")), f"no .vtt in {vtt}"
    spot = os.path.join(out, "spot")
    n_ev = fake_events(spot, duration)
    common = ["--metadata", meta, "--yes_vtt_dir", vtt, "--halves", "1", "--duration", str(duration),
              "--llm_backend", "external", "--llm_url", f"http://127.0.0.1:{port}/v1", "--local_tts", "fake",
              "--no_extra", f"--llm_half 1 --llm_end {duration // 60:02d}:{duration % 60:02d} --min_llm_share 0.6"]
    runs = {}
    for name, mode in (("B_fuse", "fuse"), ("A_sn", "sn_only")):
        run = os.path.join(out, name, GAME)
        shutil.rmtree(run, ignore_errors=True)
        if name == "A_sn":  # the same NO pool as the first run (as in the notebook): reused, not written again
            shutil.copytree(os.path.join(runs["B_fuse"], "no"), os.path.join(run, "no"))
        RF.main(["--spot_dir", spot, "--spot_mode", "live8s1", "--fuse_mode", mode, "--out", run] + common)
        runs[name] = run
    ev = json.load(open(os.path.join(runs["B_fuse"], "yes", "1_events.json"), encoding="utf-8"))["lines"]
    tpl = [ln for ln in ev if ln.get("source") == "spot"]
    assert tpl, "no template line in the fused run"
    rep = json.load(open(os.path.join(runs["B_fuse"], "fuse_report.json"), encoding="utf-8"))
    assert rep["total"]["spot_events"] == n_ev, rep["total"]
    pool_a = json.load(open(os.path.join(runs["A_sn"], "no", GAME, "commentary_timeline.json"), encoding="utf-8"))
    pool_b = json.load(open(os.path.join(runs["B_fuse"], "no", GAME, "commentary_timeline.json"), encoding="utf-8"))
    assert pool_a["comments"] == pool_b["comments"], "the NO pool must be the same in both runs"
    tl = json.load(open(os.path.join(runs["B_fuse"], "timeline", "commentary_timeline.json"), encoding="utf-8"))
    said_tpl = [c for c in tl["comments"] if c["flow"] == "yes" and c["text"] in {ln["text"] for ln in tpl}]
    assert said_tpl, "no template line in the schedule"
    for name, run in runs.items():
        EH.main(["--out", run, "--metadata", meta, "--labels_dir", labels, "--yes_dir", vtt, "--halves", "1",
                 "--duration", str(duration), "--label", name])
    md = os.path.join(out, "SO_SANH_test.md")
    CF.main(["--labels_dir", labels, "--run", f"A_sn={runs['A_sn']}", "--run", f"B_fuse={runs['B_fuse']}",
             "--eval_tag", f"eval_h1_{duration}s", "--halves", "1", "--duration", str(duration), "--out", md])
    text = open(md, encoding="utf-8").read()
    assert "B_fuse" in text and "## 2." in text
    print(f"OK pipeline: fused run {len(ev)} event lines ({len(tpl)} templates, {len(said_tpl)} in the schedule), "
          f"same NO pool in both runs, eval_half + compare_fused -> {md}")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--out", default=None)
    p.add_argument("--duration", type=int, default=300)
    p.add_argument("--port", type=int, default=8012)
    p.add_argument("--only", choices=["all", "unit"], default="all")
    a = p.parse_args()
    out = a.out or tempfile.mkdtemp(prefix="yes_spot_fuse_test_")
    os.chdir(REPO)
    sys.path.insert(0, REPO)
    test_live_multi()
    test_rules()
    if a.only == "all":
        from no_flow_local.tests import fake_llm_server
        srv = fake_llm_server.start(a.port)
        try:
            test_pipeline(out, a.port, a.duration)
        finally:
            srv.shutdown()
    print("ALL OK")
