"""(v8.62) The local YES + NO pipeline (no_flow_local/run_fill_local.py: Qwen3-4B-Instruct-2507 writes the NO pool,
Qwen3-TTS speaks) with the YES events of SoccerNarrate + E2E-Spot joined by yes_spot/fuse.py. Nothing of the NO flow,
the schedule or the voice changes: only the event lines the schedule gets.

    python -m yes_spot.run_fused --spot_dir <live_multi out> --spot_mode live8s1 [--fuse_mode fuse] \
        <every option of no_flow_local.run_fill_local>
The fuse options also come from the environment (no_flow_local/run_local.sh with FILL_MODULE=yes_spot.run_fused):
SPOT_DIR, SPOT_MODE, FUSE_MODE, FUSE_VOICE_P4, FUSE_CONFIRM.
-> as run_fill_local, plus <out>/fuse_report.json, FUSE.md, yes/fuse_decisions.json
"""
import json
import os
import sys
from argparse import ArgumentParser
from collections import Counter

from yes_spot import VERSION
from yes_spot import fuse as FU


def fuse_parser():
    p = ArgumentParser(add_help=False)
    p.add_argument("--spot_dir", default=os.environ.get("SPOT_DIR"))
    p.add_argument("--spot_mode", default=os.environ.get("SPOT_MODE", "live8s1"),
                   help="live<L>s1 (L frames of delay, ~0.48 s each) or offline (looks ahead: a reference only)")
    p.add_argument("--fuse_mode", default=os.environ.get("FUSE_MODE", "fuse"), choices=["fuse", "spot_only", "sn_only"])
    p.add_argument("--voice_p4", action="store_true", default=os.environ.get("FUSE_VOICE_P4", "0") == "1",
                   help="also say the throw-ins, balls out and clearances E2E-Spot finds (default: not said)")
    p.add_argument("--confirm", default=os.environ.get("FUSE_CONFIRM", ",".join(FU.CONFIRM)),
                   help="groups SoccerNarrate says only when E2E-Spot confirms them ('' = none)")
    return p


def load_events(spot_dir, mode, halves):
    out = {}
    for h in halves:
        p = os.path.join(spot_dir, f"spot_events_h{h}_{mode}.json")
        if not os.path.exists(p):
            raise SystemExit(f"no {p}: run yes_spot.live_multi first (--lookaheads / --offline)")
        d = json.load(open(p, encoding="utf-8"))
        if any("real" in e or "hit" in e for e in d["events"]):
            raise SystemExit(f"{p} has a column made from the labels: use the events of yes_spot.live_multi")
        out[h] = d["events"]
    return out


def report(out, f, events, stats, flog):
    tot = Counter()
    for st in stats.values():
        tot.update({k: v for k, v in st.items() if isinstance(v, (int, float))})
    rep = {"version": VERSION, "spot_dir": f.spot_dir, "spot_mode": f.spot_mode, "fuse_mode": f.fuse_mode,
           "config": FU.STATE["cfg"].as_dict() if FU.STATE["cfg"] else None,
           "events_in": {h: len(e) for h, e in events.items()}, "halves": stats, "total": dict(tot)}
    json.dump(rep, open(os.path.join(out, "fuse_report.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    os.makedirs(os.path.join(out, "yes"), exist_ok=True)
    json.dump(flog, open(os.path.join(out, "yes", "fuse_decisions.json"), "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    g = lambda k: tot.get(k, 0)
    groups = sorted({k.split("_", 1)[1] for k in tot if k.startswith("spot_") and k[5:] in FU.PRIORITY},
                    key=lambda x: FU.PRIORITY[x])
    md = [f"# Ghép SoccerNarrate + E2E-Spot cho luồng YES ({VERSION})", "",
          f"- E2E-Spot: `{f.spot_mode}`" + (" (nhìn trước ~24 s: chỉ là mức trần, không dùng được khi live)"
                                             if f.spot_mode == "offline" else ""),
          f"- Chế độ ghép: `{f.fuse_mode}`; nhóm cần E2E-Spot xác nhận: {f.confirm or '(không)'}; "
          f"đọc sự kiện P4 của E2E-Spot: {'có' if f.voice_p4 else 'không'}.",
          "- Luồng NO, bộ xếp lịch, giọng đọc: **không đổi** (no_flow_local/run_fill_local.py).", "",
          "| | Số |", "|---|---|",
          f"| Sự kiện E2E-Spot báo | {g('spot_events')} |",
          f"| → dùng câu của SoccerNarrate | {g('matched_sn')} |",
          f"| → câu mẫu (SoccerNarrate không nói kịp) | {g('template')} |",
          f"| → P4 không đọc (ném biên, bóng ra ngoài, phá bóng) | {g('spot_p4_not_said')} |",
          f"| → trùng sự kiện vừa nói (bỏ) | {g('spot_dup')} |",
          f"| Câu sự kiện SoccerNarrate vào | {g('sn_lines_in')} |",
          f"| → giữ, không cần E2E-Spot (sút, phạt góc, phạm lỗi...) | {g('sn_kept_no_spot')} |",
          f"| → chờ E2E-Spot xác nhận rồi mới nói | {g('sn_waited_for_spot')} |",
          f"| → bỏ hẳn (thành câu nền: bàn thắng / penalty / thẻ không được xác nhận, hoặc trùng câu mẫu) | "
          f"{g('sn_dropped')} |",
          f"| → nói sau câu mẫu P1 để nêu tên (không hô lại) | {g('sn_after_call')} |",
          f"| Câu sự kiện cuối cùng đưa vào lịch đọc | {g('lines_out')} |", "",
          "Sự kiện E2E-Spot theo nhóm: " + ", ".join(f"{x} {g('spot_' + x)} (mẫu {g('template_' + x)})" for x in groups),
          "", "Không được xác nhận (SoccerNarrate nói, E2E-Spot không thấy): " + (", ".join(
              f"{k[len('sn_not_confirmed_'):]} {v}" for k, v in sorted(tot.items()) if
              k.startswith("sn_not_confirmed_")) or "0"),
          "", "Từng quyết định: `yes/fuse_decisions.json`."]
    open(os.path.join(out, "FUSE.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    f, rest = fuse_parser().parse_known_args(argv)
    from no_flow_local import event_fix as EF
    from no_flow_local import run_fill_local as RFL
    a = RFL.parser().parse_args(rest)  # only to read --out / --halves; run_fill_local parses again
    cfg = FU.Config(mode=f.fuse_mode, voice_p4=f.voice_p4, confirm=[x for x in f.confirm.split(",") if x])
    events = {}
    if f.fuse_mode != "sn_only":
        if not f.spot_dir:
            raise SystemExit("--spot_dir (or SPOT_DIR) is needed: the events of yes_spot.live_multi")
        events = load_events(f.spot_dir, f.spot_mode, a.halves)
    EF.install()                # (v8.56) first: the SoccerNarrate lines are cleaned, then joined with E2E-Spot
    FU.install(events, cfg)
    print(f"[{VERSION}] YES = SoccerNarrate + E2E-Spot ({f.fuse_mode}, {f.spot_mode}): " +
          ", ".join(f"half {h} {len(e)} events" for h, e in events.items()), flush=True)
    try:
        RFL.main(rest)
    finally:
        if os.path.isdir(a.out):
            report(a.out, f, events, FU.STATE["stats"], FU.STATE["log"])


if __name__ == "__main__":
    sys.exit(main())
