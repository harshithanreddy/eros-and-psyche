"""Summarise human-pair logs and compare with the trained agents.

  python -m human_study.analyze_logs                 # reads human_study/logs/*.jsonl and results/*.csv
Practice episodes are excluded. Agent numbers come from the detection CSVs (clean levels only).
"""
import argparse, csv, glob, json, os
from collections import Counter, defaultdict
from statistics import mean, median


def load_episodes(log_dir):
    eps = []
    for p in sorted(glob.glob(os.path.join(log_dir, "*_episodes.jsonl"))):
        eps += [json.loads(line) for line in open(p) if line.strip()]
    return eps


def agent_reference(results_dir):
    """level -> (mean pair success, median solution length) from the detection CSVs."""
    ref = {}
    for fn, succ_col in (("detection_sampled.csv", "pair_success"), ("plates_detection_sampled.csv", "pair_success"),
                         ("box_detection_sampled.csv", "success")):
        p = os.path.join(results_dir, fn)
        if not os.path.exists(p):
            continue
        by = defaultdict(list)
        for r in csv.DictReader(open(p)):
            by[r["level"]].append(r)
        for lv, rows in by.items():
            lens = [float(r["median_len"]) for r in rows if r.get("median_len") not in ("", "None", None)]
            ref[lv] = (mean(float(r[succ_col]) for r in rows), median(lens) if lens else None)
    return ref


def signal_stats(ep):
    sigs = [s["e_sig"] for s in ep["steps_log"] if s["e_sig"] >= 0]   # -1 = lamp off
    return len(set(sigs)), sum(a != b for a, b in zip(sigs, sigs[1:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default="human_study/logs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--include-practice", action="store_true")
    ap.add_argument("--example-code", choices=["any", "yes", "no"], default="any",
                    help="filter by whether the example lamp code was shown (old logs without the field count as 'unknown')")
    ap.add_argument("--pair", default=None, help="keep only this pair_id (e.g. P01)")
    ap.add_argument("--episodes", action="store_true", help="also print every episode with its lamp sequence")
    ap.add_argument("--session", default=None, help="keep only this session_id (see the session list printed below)")
    a = ap.parse_args()
    all_eps = load_episodes(a.log_dir)
    print("Sessions in the logs (pair, session_id, example_code, episodes):")
    for k, n in sorted(Counter((e["pair_id"], e.get("session_id", "unknown"), e.get("example_code", "unknown"))
                               for e in all_eps).items(), key=str):
        print(f"  {k[0]}  {k[1]}  example_code={k[2]}  episodes={n}")
    if len({e.get("session_id", "unknown") for e in all_eps if True}) > 1:
        print("  WARNING: more than one session is mixed in these logs; use --session to separate them.\n")
    eps = [e for e in all_eps if a.include_practice or not e["practice"]]
    if a.pair:
        eps = [e for e in eps if e["pair_id"] == a.pair]
    if a.session:
        eps = [e for e in eps if e.get("session_id", "unknown") == a.session]
    if a.example_code != "any":
        want = a.example_code == "yes"
        eps = [e for e in eps if e.get("example_code") is want]
    if not eps:
        print(f"No episodes match the filters (practice {'included' if a.include_practice else 'excluded'}, pair={a.pair}, "
              f"session={a.session}, example-code={a.example_code}) in {a.log_dir}")
        return
    ref = agent_reference(a.results)
    by = defaultdict(list)
    for e in eps:
        by[e["level"]].append(e)
    pairs = sorted({e["pair_id"] for e in eps})
    print(f"{len(eps)} episodes ({'INCLUDING' if a.include_practice else 'excluding'} practice) from "
          f"{len(pairs)} pair(s): {', '.join(pairs)}\n")
    hdr = f"{'level':20s} {'n':>3s} {'human success':>14s} {'human median steps':>19s} {'lamps used':>11s} {'lamp switches':>14s} | {'agent success':>13s} {'agent steps':>11s}"
    print(hdr + "\n" + "-" * len(hdr))
    for lv, rows in by.items():
        wins = [r for r in rows if r["outcome"] == "success"]
        med = median(r["steps"] for r in wins) if wins else None
        ss = [signal_stats(r) for r in rows]
        ag = ref.get(lv)
        print(f"{lv:20s} {len(rows):3d} {len(wins) / len(rows):14.2f} {str(med):>19s} "
              f"{mean(s[0] for s in ss):11.1f} {mean(s[1] for s in ss):14.1f} | "
              f"{'-' if not ag else format(ag[0], '.2f'):>13s} {'-' if not ag or ag[1] is None else format(ag[1], '.0f'):>11s}")
    if a.episodes:
        print("\nEvery episode (lamp sequence: lamp number sent each step, '-' = lamp off):")
        for e in eps:
            lamps = ",".join("-" if s["e_sig"] < 0 else str(s["e_sig"] + 1) for s in e["steps_log"])
            who = ""
            if e["outcome"] == "box" and e["steps_log"]:
                last = e["steps_log"][-1]
                pressed = [n for n, hit in (("psyche", last["p_act"] == 4), ("eros", last["e_move"] == 4)) if hit]
                who = "  [Interact on last step: " + (", ".join(pressed) or "?") + "]"
            print(f"  {e['pair_id']} {e['level']:18s} ep{e['episode'] + 1} {'(practice) ' if e['practice'] else ''}"
                  f"{e['outcome']:8s} {e['steps']:2d} steps  lamps: {lamps}{who}")
    print("\nOutcomes per level:")
    for lv, rows in by.items():
        c = defaultdict(int)
        for r in rows:
            c[r["outcome"]] += 1
        print(f"  {lv}: {dict(c)}")
    print("\nNote: humans have memory (trail) and an exit glow for Psyche that the agents lack; compare with care.")


if __name__ == "__main__":
    main()
