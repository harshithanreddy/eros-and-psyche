"""Random-policy pair baseline.  python -m eval.baselines"""
import numpy as np
from envs.dark_palace import DarkPalaceEnv
from envs.levels import LEVELS


def random_pair(level, episodes=2000, seed=0):
    env = DarkPalaceEnv(level)
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    out = {"success": 0, "pit": 0, "timeout": 0}
    for ep in range(episodes):
        env.reset()
        info = {}
        while env.agents:
            acts = {a: env.action_space(a).sample() for a in env.agents}
            _, _, _, _, infos = env.step(acts)
            info = infos["psyche"]
        out[info["outcome"]] += 1
    return {k: v / episodes for k, v in out.items()}


if __name__ == "__main__":
    for name in LEVELS:
        print(name, random_pair(name))
