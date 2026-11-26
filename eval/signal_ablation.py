"""Does Psyche actually listen to Eros?

Runs the trained pair on fresh pit layouts under three conditions:
  normal   : Eros's signals reach Psyche as trained
  shuffled : Psyche receives a random signal each step (Eros's message is destroyed)
  silent   : Psyche always receives "no signal"
If success under `normal` is not clearly above `shuffled`/`silent`, Psyche is ignoring
Eros and any success is just a memorised route that happens to dodge the pits.

  python -m eval.signal_ablation --level dark_palace_clean --seed 0
"""
import argparse, json, os
import numpy as np
import torch

from envs.registry import make_env
from torch.distributions import Categorical
from train.ppo_independent import Agent


def run(env, agents, mode, episodes, rng):
    out = {"success": 0, "pit": 0, "timeout": 0}
    for ep in range(episodes):
        obs, _ = env.reset(seed=int(rng.integers(1 << 30)))
        info = {}
        while env.agents:
            if mode == "shuffled" and env.t > 0:
                env.last_signal = int(rng.integers(env.n_signals)); obs = env._obs()
            elif mode == "silent":
                env.last_signal = env.no_signal; obs = env._obs()
            acts = {}
            for n in ("psyche", "eros"):
                with torch.no_grad():
                    a = Categorical(logits=agents[n].actor(torch.tensor(obs[n]).unsqueeze(0))).sample()
                acts[n] = int(a)
            obs, _, _, _, infos = env.step(acts)
            info = infos["psyche"]
        out[info["outcome"]] = out.get(info["outcome"], 0) + 1   # "box" only occurs in Level 3
    return {k: v / episodes for k, v in out.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--level", default="dark_palace_clean")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--out", default="results")
    a = p.parse_args()
    d = os.path.join(a.out, a.level, f"seed{a.seed}")
    args = json.load(open(os.path.join(d, "summary.json")))["args"]
    env = make_env(a.level)
    cdim = sum(env.observation_space(n).shape[0] for n in ("psyche", "eros")) if args.get("central_critic") else None
    agents = {}
    for n in ("psyche", "eros"):
        agents[n] = Agent(env.observation_space(n).shape[0], env.action_space(n).n, cdim)
        agents[n].load_state_dict(torch.load(os.path.join(d, f"{n}.pt")))
    rng = np.random.default_rng(123)
    res = {}
    for mode in ("normal", "shuffled", "silent"):
        res[mode] = run(env, agents, mode, a.episodes, rng)
        print(f"{mode:9s}", res[mode])
    json.dump(res, open(os.path.join(d, "ablation.json"), "w"), indent=2)
