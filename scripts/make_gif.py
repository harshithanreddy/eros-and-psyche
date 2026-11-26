"""Render the guide + obedient Psyche solving a level.  python -m scripts.make_gif plates_clean"""
import sys
from envs.registry import make_env, guide_action
from envs.render import save_gif

if __name__ == "__main__":
    level = sys.argv[1] if len(sys.argv) > 1 else "dark_palace_clean"
    env = make_env(level)
    env.reset(seed=3)
    frames, info = [env.render()], {}
    while env.agents:
        pa = env.last_signal if env.last_signal < 4 else 5   # blind Psyche obeys the last signal
        _, _, _, _, infos = env.step({"psyche": pa, "eros": guide_action(env)})
        info = infos["psyche"]
        frames.append(env.render())
    frames += [frames[-1]] * 4
    out = f"results/{level}_guided.gif"
    save_gif(frames, out, fps=3)
    print(out, info["outcome"], len(frames), "frames")
