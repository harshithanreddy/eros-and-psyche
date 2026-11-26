"""Level 2 flaw detectors, scored against the exact solver (solver/plate_solver.py).

  unsolvable : pair success from the normal start < --unsolvable-thresh
  solo       : Psyche-alone success > --solo-thresh            (Eros inert, `--psyche-alone` run)
  shortcut   : median solution length < --shortcut-ratio * intended
  softlock   : RECOVERY test. Start the trained pair from states reached by a short uniform-random walk
               (3-20 steps) and measure how often it fails to win. Reversible levels recover; a level with
               an inescapable trap fails whenever the random walk fell into it.
               Reported next to the solver's exact unwinnable fraction for the same starts (calibration).

Train first (per level L, seed S):
  python -m train.ppo_independent --level L --seed S --steps 1200000 --warmstart-frac 0.4
  python -m train.ppo_independent --level L --seed S --steps 600000 --psyche-alone
Then:  python -m eval.detect_plate_flaws --seeds 0
"""
import argparse, csv, json, os
import numpy as np

from envs.plate_levels import PLATE_LEVELS
from envs.plate_rooms import PlateRoomsEnv
from solver.plate_solver import label_plate_level, goal_distance_table


# ---- torch-free helpers (unit-tested) ----------------------------------------------------------
def random_walk_start(env, rng, kmin=3, kmax=20):
    """Put env into a state reached by a random walk from the start (None if the walk won)."""
    return env.random_walk_reset(rng, kmin, kmax)


def unwinnable_fraction(spec, n=2000, seed=0, kmin=3, kmax=20):
    """Exact share of random-walk states from which the goal is unreachable (solver ground truth)."""
    env, rng, table = PlateRoomsEnv(spec), np.random.default_rng(seed), goal_distance_table(spec)
    states = []
    for _ in range(n):
        if random_walk_start(env, rng, kmin, kmax) is not None:
            states.append((env.pos["psyche"], env.pos["eros"]))
    return float(np.mean([s not in table for s in states])) if states else float("nan")


# ---- trained-agent evaluation (needs torch) ----------------------------------------------------
def recovery_failure_rate(env, agents, n, greedy, rng):
    import torch
    from torch.distributions import Categorical
    fails = total = 0
    while total < n:
        obs = random_walk_start(env, rng)
        if obs is None:
            continue
        info = {}
        while env.agents:
            acts = {}
            for k in ("psyche", "eros"):
                with torch.no_grad():
                    lg = agents[k].actor(torch.tensor(obs[k]).unsqueeze(0))
                    acts[k] = int(lg.argmax(-1)) if greedy else int(Categorical(logits=lg).sample())
            obs, _, _, _, infos = env.step(acts)
            info = infos["psyche"]
        fails += info["outcome"] != "success"
        total += 1
    return fails / total


def prf(tp, fp, fn):
    return (tp / (tp + fp) if tp + fp else float("nan"), tp / (tp + fn) if tp + fn else float("nan"))


def main():
    from eval.detect_flaws import load_pair, eval_pair, alone_success
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--unsolvable-thresh", type=float, default=0.05)
    ap.add_argument("--solo-thresh", type=float, default=0.5)
    ap.add_argument("--shortcut-ratio", type=float, default=0.8)
    ap.add_argument("--softlock-thresh", type=float, default=0.2)
    ap.add_argument("--greedy", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(11)

    rows = []
    for name, spec in PLATE_LEVELS.items():
        lab = label_plate_level(spec)
        truth = {"unsolvable": not lab["solvable"], "solo": lab["psyche_solo"],
                 "shortcut": lab["min_steps"] is not None and lab["min_steps"] < spec.intended_steps,
                 "softlock": lab["softlock"]}
        ref_unwinnable = unwinnable_fraction(spec)
        for seed in a.seeds:
            try:
                env, agents = load_pair(name, seed, a.out)
            except FileNotFoundError:
                print(f"[skip] no pair checkpoint for {name} seed {seed}")
                continue
            oc, med = eval_pair(env, agents, a.episodes, a.greedy, rng)
            alone = alone_success(name, seed, a.out)
            rec = None if not lab["solvable"] else recovery_failure_rate(env, agents, a.episodes, a.greedy, rng)
            pred = {"unsolvable": oc["success"] < a.unsolvable_thresh,
                    "solo": None if alone is None else alone > a.solo_thresh,
                    "shortcut": None if med is None else med < a.shortcut_ratio * spec.intended_steps,
                    "softlock": None if rec is None else rec > a.softlock_thresh}
            rows.append({"level": name, "seed": seed, "pair_success": round(oc["success"], 3),
                         "median_len": med, "alone_success": alone,
                         "recovery_fail": None if rec is None else round(rec, 3),
                         "solver_unwinnable": round(ref_unwinnable, 3),
                         **{f"true_{k}": v for k, v in truth.items()},
                         **{f"pred_{k}": v for k, v in pred.items()}})
    if not rows:
        print("No checkpoints found. Train some first (see module docstring).")
        return

    hdr = ["level", "seed", "pair_success", "median_len", "alone_success", "recovery_fail", "solver_unwinnable"]
    print("\n" + "  ".join(f"{h:>18}" for h in hdr))
    for r in rows:
        print("  ".join(f"{str(r[h]):>18}" for h in hdr))
    print("\nDetection quality vs exact solver (Level 2):")
    for flaw in ("unsolvable", "solo", "shortcut", "softlock"):
        if flaw == "unsolvable":
            # A single seed at ~0% could be a training fluke, so flag a level only if EVERY seed fails.
            by_level = {}
            for r in rows:
                by_level.setdefault(r["level"], []).append(r)
            sc = [{"true": rs[0]["true_unsolvable"], "pred": all(x["pred_unsolvable"] for x in rs)}
                  for rs in by_level.values()]
        else:
            sc = [{"true": r[f"true_{flaw}"], "pred": r[f"pred_{flaw}"]} for r in rows if r[f"pred_{flaw}"] is not None]
        tp = sum(x["true"] and x["pred"] for x in sc)
        fp = sum((not x["true"]) and x["pred"] for x in sc)
        fn = sum(x["true"] and (not x["pred"]) for x in sc)
        tn = sum((not x["true"]) and (not x["pred"]) for x in sc)
        p, rc = prf(tp, fp, fn)
        unit = "levels (all-seeds rule)" if flaw == "unsolvable" else "level-seeds"
        print(f"  {flaw:10s} n={len(sc):2d} {unit:24s} TP={tp} FP={fp} FN={fn} TN={tn}  precision={p:.2f} recall={rc:.2f}")
    path = os.path.join(a.out, "plates_detection_" + ("greedy" if a.greedy else "sampled") + ".csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("saved", path)


if __name__ == "__main__":
    main()
