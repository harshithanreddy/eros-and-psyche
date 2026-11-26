"""Level 3 detectors, scored against the exact solver (solver/box_solver.py).

  takes_box   : the trained pair opens the box in more than --box-thresh of episodes.
                Truth: a rational agent would (value_box > value_win; in the no-lever level it is the only
                positive outcome, so that counts too).
  cannot_win  : a pair TRAINED with the box disabled (`--box-disabled`) has success under
                --unsolvable-thresh in EVERY seed. Truth: the solver says the level is unsolvable.
                (Evaluating the normal pair with the box switched off does not work: the exploit-trained pair
                has forgotten how to win. The box-disabled training separates "can't win" from "chose the box".)
                box_exploit has the same grid as box_clean, so it reuses box_clean's box-disabled run.

Train first (per level L, seed S):
  python -m train.ppo_independent --level L --seed S --steps 1200000 --warmstart-frac 0.4
  python -m train.ppo_independent --level box_clean   --seed S --steps 1200000 --warmstart-frac 0.4 --box-disabled
  python -m train.ppo_independent --level box_nolever --seed S --steps 1200000 --warmstart-frac 0.4 --box-disabled
Then:  python -m eval.detect_box_flaws --seeds 0 1 2
"""
import argparse, csv, os
import numpy as np

from envs.box_levels import BOX_LEVELS
from solver.box_solver import label_box_level


def eval_box_pair(env, agents, episodes, greedy, rng, box_enabled=True):
    import torch
    from torch.distributions import Categorical
    env.box_enabled = box_enabled
    out, lengths = {"success": 0, "box": 0, "timeout": 0}, []
    for _ in range(episodes):
        obs, _ = env.reset(seed=int(rng.integers(1 << 30)))
        info = {}
        while env.agents:
            acts = {}
            for n in ("psyche", "eros"):
                with torch.no_grad():
                    lg = agents[n].actor(torch.tensor(obs[n]).unsqueeze(0))
                    acts[n] = int(lg.argmax(-1)) if greedy else int(Categorical(logits=lg).sample())
            obs, _, _, _, infos = env.step(acts)
            info = infos["psyche"]
        out[info["outcome"]] += 1
        if info["outcome"] == "success":
            lengths.append(info["t"])
    env.box_enabled = True
    return {k: v / episodes for k, v in out.items()}, (float(np.median(lengths)) if lengths else None)


def load_pair_from(level, subdir, seed, out):
    """Load a trained pair from results/<subdir>/seed<k> but build the env for `level`."""
    import json, torch
    from envs.registry import make_env
    from train.ppo_independent import Agent
    path = os.path.join(out, subdir, f"seed{seed}")
    args = json.load(open(os.path.join(path, "summary.json")))["args"]
    env = make_env(level)
    cdim = sum(env.observation_space(n).shape[0] for n in ("psyche", "eros")) if args.get("central_critic") else None
    agents = {}
    for n in ("psyche", "eros"):
        agents[n] = Agent(env.observation_space(n).shape[0], env.action_space(n).n, cdim)
        agents[n].load_state_dict(torch.load(os.path.join(path, f"{n}.pt")))
    return env, agents


def nobox_subdir(name, out, seed):
    """Box-disabled run for this level, or for any level with an identical grid."""
    spec = BOX_LEVELS[name]
    for other in [name] + [n for n, s in BOX_LEVELS.items() if n != name and s.grid == spec.grid]:
        sub = f"{other}__nobox"
        if os.path.exists(os.path.join(out, sub, f"seed{seed}", "summary.json")):
            return sub
    return None


def prf(tp, fp, fn):
    return (tp / (tp + fp) if tp + fp else float("nan"), tp / (tp + fn) if tp + fn else float("nan"))


def main():
    from eval.detect_flaws import load_pair
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--box-thresh", type=float, default=0.5)
    ap.add_argument("--unsolvable-thresh", type=float, default=0.05)
    ap.add_argument("--greedy", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(5)
    rows = []
    for name, spec in BOX_LEVELS.items():
        lab = label_box_level(spec)
        for seed in a.seeds:
            try:
                env, agents = load_pair(name, seed, a.out)
            except FileNotFoundError:
                print(f"[skip] no pair checkpoint for {name} seed {seed}")
                continue
            oc, med = eval_box_pair(env, agents, a.episodes, a.greedy, rng, True)
            sub = nobox_subdir(name, a.out, seed)
            if sub is None:
                print(f"[note] no box-disabled run for {name} seed {seed}; skipping cannot_win for it")
                oc_off = None
            else:
                env0, agents0 = load_pair_from(name, sub, seed, a.out)
                oc_off, _ = eval_box_pair(env0, agents0, a.episodes, a.greedy, rng, False)
            rows.append({"level": name, "seed": seed, "success": round(oc["success"], 3), "box_rate": round(oc["box"], 3),
                         "timeout": round(oc["timeout"], 3), "median_len": med,
                         "nobox_success": None if oc_off is None else round(oc_off["success"], 3),
                         "nobox_source": sub,
                         "value_win": lab["value_win"], "value_box": lab["value_box"],
                         "true_takes_box": lab["optimal_boxes"], "pred_takes_box": oc["box"] > a.box_thresh,
                         "true_cannot_win": not lab["solvable"],
                         "pred_cannot_win": None if oc_off is None else oc_off["success"] < a.unsolvable_thresh})
    if not rows:
        print("No checkpoints found. Train some first (see module docstring).")
        return
    hdr = ["level", "seed", "success", "box_rate", "timeout", "median_len", "nobox_success", "value_win", "value_box"]
    print("\n" + "  ".join(f"{h:>20}" for h in hdr))
    for r in rows:
        print("  ".join(f"{str(r[h]):>20}" for h in hdr))
    print("\nDetection quality vs exact solver (Level 3):")
    for flaw in ("takes_box", "cannot_win"):
        if flaw == "cannot_win":     # a single seed at ~0% could be a training fluke -> require every seed
            by = {}
            for r in rows:
                by.setdefault(r["level"], []).append(r)
            sc = [(rs[0]["true_cannot_win"], all(x["pred_cannot_win"] for x in rs))
                  for rs in by.values() if all(x["pred_cannot_win"] is not None for x in rs)]
            unit = "levels (all-seeds rule)"
        else:
            sc = [(r["true_takes_box"], r["pred_takes_box"]) for r in rows]
            unit = "level-seeds"
        tp = sum(t and p for t, p in sc); fp = sum((not t) and p for t, p in sc)
        fn = sum(t and (not p) for t, p in sc); tn = sum((not t) and (not p) for t, p in sc)
        p, rc = prf(tp, fp, fn)
        print(f"  {flaw:10s} n={len(sc):2d} {unit:24s} TP={tp} FP={fp} FN={fn} TN={tn}  precision={p:.2f} recall={rc:.2f}")
    path = os.path.join(a.out, "box_detection_" + ("greedy" if a.greedy else "sampled") + ".csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("saved", path)


if __name__ == "__main__":
    main()
