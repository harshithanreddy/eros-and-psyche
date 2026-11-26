"""Week 3: turn trained agents into flaw detectors and score them against BFS ground truth.

Two detectors (Level 1):

  solo flaw      : Psyche trained ALONE (Eros inert, `--psyche-alone`) solves the level.
                   Predicted if alone-success-rate > --solo-thresh.
                   (We do not use the warm-started pair for this: its Psyche was taught to
                   obey a BFS-planner guide, so it can look dependent on Eros even when the
                   level doesn't need him.)
  shortcut flaw  : the trained pair's median solution length on successful episodes is well
                   below the designer's intended length (< --shortcut-ratio * intended).

Ground truth comes from solver/bfs.py (label_level), NOT from the designer label, so the
scores measure agreement with exact analysis.

Before running, train:
  pair   : python -m train.ppo_independent --level L --seed S --steps 1200000 --warmstart-frac 0.4
  alone  : python -m train.ppo_independent --level L --seed S --steps 600000 --psyche-alone
Then:
  python -m eval.detect_flaws --seeds 0 1 2
  python -m eval.detect_flaws --seeds 0 1 2 --greedy      # argmax actions instead of sampling
"""
import argparse, csv, json, os
import numpy as np
import torch
from torch.distributions import Categorical

from envs.registry import make_env
from envs.levels import LEVELS
from solver.bfs import label_level
from train.ppo_independent import Agent


def load_pair(level, seed, out):
    d = os.path.join(out, level, f"seed{seed}")
    args = json.load(open(os.path.join(d, "summary.json")))["args"]
    env = make_env(level)
    cdim = sum(env.observation_space(n).shape[0] for n in ("psyche", "eros")) if args.get("central_critic") else None
    agents = {}
    for n in ("psyche", "eros"):
        agents[n] = Agent(env.observation_space(n).shape[0], env.action_space(n).n, cdim)
        agents[n].load_state_dict(torch.load(os.path.join(d, f"{n}.pt")))
    return env, agents


def eval_pair(env, agents, episodes, greedy, rng):
    outcomes = {"success": 0, "pit": 0, "timeout": 0}
    lengths = []
    for _ in range(episodes):
        obs, _ = env.reset(seed=int(rng.integers(1 << 30)))
        info = {}
        while env.agents:
            acts = {}
            for n in ("psyche", "eros"):
                with torch.no_grad():
                    logits = agents[n].actor(torch.tensor(obs[n]).unsqueeze(0))
                    acts[n] = int(logits.argmax(-1)) if greedy else int(Categorical(logits=logits).sample())
            obs, _, _, _, infos = env.step(acts)
            info = infos["psyche"]
        outcomes[info["outcome"]] += 1
        if info["outcome"] == "success":
            lengths.append(info["t"])
    return ({k: v / episodes for k, v in outcomes.items()},
            float(np.median(lengths)) if lengths else None)


def alone_success(level, seed, out):
    p = os.path.join(out, level + "__alone", f"seed{seed}", "summary.json")
    return json.load(open(p))["final_success_rate"] if os.path.exists(p) else None


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    return p, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--solo-thresh", type=float, default=0.5)
    ap.add_argument("--shortcut-ratio", type=float, default=0.8)
    ap.add_argument("--greedy", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(7)

    rows = []
    for name, spec in LEVELS.items():
        truth = label_level(spec)
        for seed in a.seeds:
            try:
                env, agents = load_pair(name, seed, a.out)
            except FileNotFoundError:
                print(f"[skip] no pair checkpoint for {name} seed {seed}")
                continue
            oc, med_len = eval_pair(env, agents, a.episodes, a.greedy, rng)
            alone = alone_success(name, seed, a.out)
            pred_solo = None if alone is None else alone > a.solo_thresh
            pred_short = None if med_len is None else med_len < a.shortcut_ratio * spec.intended_steps
            rows.append({
                "level": name, "seed": seed,
                "pair_success": round(oc["success"], 3), "pair_pit": round(oc["pit"], 3),
                "pair_timeout": round(oc["timeout"], 3),
                "median_len": med_len, "intended": spec.intended_steps,
                "alone_success": alone,
                "true_solo": truth["solo_solvable"], "pred_solo": pred_solo,
                "true_shortcut": truth["shortcut"], "pred_shortcut": pred_short,
            })

    if not rows:
        print("No checkpoints found. Train some first (see module docstring).")
        return

    hdr = ["level", "seed", "pair_success", "median_len", "alone_success",
           "true_solo", "pred_solo", "true_shortcut", "pred_shortcut"]
    print("\n" + "  ".join(f"{h:>14}" for h in hdr))
    for r in rows:
        print("  ".join(f"{str(r[h]):>14}" for h in hdr))

    print("\nDetection quality vs BFS ground truth (all levels x seeds):")
    for flaw, tkey, pkey in (("solo", "true_solo", "pred_solo"), ("shortcut", "true_shortcut", "pred_shortcut")):
        scored = [r for r in rows if r[pkey] is not None]
        tp = sum(r[tkey] and r[pkey] for r in scored)
        fp = sum((not r[tkey]) and r[pkey] for r in scored)
        fn = sum(r[tkey] and (not r[pkey]) for r in scored)
        tn = sum((not r[tkey]) and (not r[pkey]) for r in scored)
        p, rc = prf(tp, fp, fn)
        print(f"  {flaw:9s} n={len(scored):2d}  TP={tp} FP={fp} FN={fn} TN={tn}  precision={p:.2f} recall={rc:.2f}")

    os.makedirs(a.out, exist_ok=True)
    tag = "greedy" if a.greedy else "sampled"
    path = os.path.join(a.out, f"detection_{tag}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("saved", path)


if __name__ == "__main__":
    main()
