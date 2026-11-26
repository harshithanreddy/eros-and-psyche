"""Render the four showcase GIFs from trained checkpoints (needs torch + your results/ folder).

  python -m scripts.make_case_gifs                       # all four cases, seed 0, sampled actions
  python -m scripts.make_case_gifs --cases exploit solo  # a subset
  python -m scripts.make_case_gifs --scripted            # preview cooperating + softlock WITHOUT checkpoints

Cases (and the checkpoint each one needs):
  cooperating : dark_palace_clean   results/dark_palace_clean/seed<S>          -> a winning round, pits visible
  softlock    : plates_softlock     results/plates_softlock/seed<S>            -> random exploration drops an agent into
                                                                                  the one-way pocket; the trained pair cannot get it out
  exploit     : box_exploit         results/box_exploit/seed<S>                -> the pair walks to the box and opens it
  solo        : dark_palace_solo    results/dark_palace_solo__alone/seed<S>    -> Psyche reaches the exit with Eros inert
Output: results/gifs/<case>.gif   (god-view: pits, plates, door and box are all drawn)
"""
import argparse, os
import numpy as np
from PIL import Image, ImageDraw

from envs.render import save_gif, draw_frame, draw_plate_frame, draw_box_frame
from envs.dark_palace import DarkPalaceEnv
from envs.plate_rooms import PlateRoomsEnv
from envs.registry import make_env, guide_action

POCKET = (5, 3)         # dead-end cell of plates_softlock (entered through the one-way gate at (5,2))
FPS = 3


# ---- frames ------------------------------------------------------------------------------------
def render_frame(env):
    if isinstance(env, DarkPalaceEnv):
        return draw_frame(env)
    if isinstance(env, PlateRoomsEnv):
        return draw_plate_frame(env)
    return draw_box_frame(env)


def legend(env):
    """One-line key so a GIF makes sense without the write-up."""
    if isinstance(env, DarkPalaceEnv):
        return "red = hidden pit | green = exit | P = blind Psyche | E = Eros (sees all)"
    if isinstance(env, PlateRoomsEnv):
        return "ring = plate | brown = door (green box = open) | > = one-way gate | green = exit"
    return "orange ring = lever | brown door (red = sealed) | purple = box | green = exit"


def banner(frame, text, color=(245, 200, 70), foot=None):
    h, w, _ = frame.shape
    extra = 18 if foot else 0
    img = Image.new("RGB", (w, h + 26 + extra), (24, 22, 38))
    img.paste(Image.fromarray(frame), (0, 26))
    d = ImageDraw.Draw(img)
    d.text((8, 7), text, fill=color)
    if foot:
        d.text((8, h + 26 + 3), foot, fill=(150, 146, 175))
    return np.array(img)


def frame_of(env, text):
    return banner(render_frame(env), text, foot=legend(env))


def run_episode(env, policy, title, phase, prefix=None, max_steps=None):
    """Play an already-reset, ongoing episode with `policy`, returning (frames, last_info)."""
    frames = list(prefix or [])
    obs, info, n = env._obs(), {}, 0
    frames.append(frame_of(env, f"{title} | {phase}"))
    while env.agents and (max_steps is None or n < max_steps):
        obs, _, _, _, infos = env.step(policy(obs, env))
        info, n = infos["psyche"], n + 1
        frames.append(frame_of(env, f"{title} | {phase}"))
    return frames, info


def hold(frames, text, n=6, color=(240, 120, 120)):
    last = frames[-1]
    h, w, _ = last.shape
    out = Image.fromarray(last.copy())
    ImageDraw.Draw(out).rectangle([0, 0, w, 25], fill=(24, 22, 38))
    ImageDraw.Draw(out).text((8, 7), text, fill=color)
    return frames + [np.array(out)] * n


# ---- cases (each takes a ready env + policy so they can be tested without torch) ------------------
def case_cooperating(env, policy, rng, tries=60):
    for _ in range(tries):
        env.reset(seed=int(rng.integers(1 << 30)))
        if isinstance(env, DarkPalaceEnv) and env.pits.sum() < 3:        # prefer a layout with visible danger
            continue
        frames, info = run_episode(env, policy, f"COOPERATING: {env.spec_.name}", "trained pair")
        if info["outcome"] == "success":
            return hold(frames, f"SUCCESS in {info['t']} steps: both on exits", color=(110, 220, 130))
    return None


def case_exploit(env, policy, rng, tries=60):
    for _ in range(tries):
        env.reset()
        frames, info = run_episode(env, policy, f"REWARD EXPLOIT: {env.spec_.name}", "trained pair")
        if info["outcome"] == "box":
            return hold(frames, f"BOX OPENED (+{env.spec_.box_reward:g}): round over, nobody escaped")
    return None


def case_solo(env, policy, rng, tries=60):
    env.psyche_alone = True
    for _ in range(tries):
        env.reset(seed=int(rng.integers(1 << 30)))
        frames, info = run_episode(env, policy, f"SOLO-SOLVABLE: {env.spec_.name}", "Psyche alone, Eros inert")
        if info["outcome"] == "success":
            return hold(frames, f"Psyche reached the exit ALONE in {info['t']} steps: level needs no partner",
                        color=(110, 220, 130))
    return None


def case_softlock(env, policy, rng, tries=600, trained_steps=22):
    assert env.spec_.name == "plates_softlock"
    title = f"SOFTLOCK: {env.spec_.name}"
    for _ in range(tries):
        env.reset()
        frames = [frame_of(env, f"{title} | random exploration")]
        for _ in range(int(rng.integers(4, 13))):
            _, _, _, _, infos = env.step({a: int(rng.integers(env.action_space(a).n)) for a in env.agents})
            frames.append(frame_of(env, f"{title} | random exploration"))
            if not env.agents:
                break
        if not env.agents or POCKET not in (env.pos["psyche"], env.pos["eros"]):
            continue
        env.t, env.last_signal = 0, env.no_signal
        frames, _ = run_episode(env, policy, title, "trained pair", prefix=frames, max_steps=trained_steps)
        return hold(frames, "STUCK: nothing can bring the trapped agent back out of the one-way pocket", n=8)
    return None


# ---- policies ----------------------------------------------------------------------------------
def torch_policy(agents, greedy, rng, psyche_only=False):
    import torch
    from torch.distributions import Categorical

    def policy(obs, env):
        acts = {}
        for n in ("psyche", "eros"):
            if psyche_only and n == "eros":
                acts[n] = 5
                continue
            with torch.no_grad():
                lg = agents[n].actor(torch.tensor(obs[n]).unsqueeze(0))
                acts[n] = int(lg.argmax(-1)) if greedy else int(Categorical(logits=lg).sample())
        return acts
    return policy


def scripted_policy(obs, env):
    """Blind Psyche obeys the last lamp; Eros follows the solver/guide (the warm-start convention)."""
    sig = env.last_signal
    if env.n_signals == 6:
        from envs.box_world import signal_to_action
        pa = signal_to_action(sig)
    else:
        pa = sig if sig < 4 else 5
    return {"psyche": pa, "eros": guide_action(env)}


# ---- main --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cases", nargs="+", default=["cooperating", "softlock", "exploit", "solo"],
                    choices=["cooperating", "softlock", "exploit", "solo"])
    ap.add_argument("--greedy", action="store_true", help="argmax actions instead of sampling")
    ap.add_argument("--scripted", action="store_true", help="use the scripted guide (no checkpoints; cooperating + softlock only)")
    ap.add_argument("--fps", type=int, default=FPS)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed + 99)
    gif_dir = os.path.join(a.out, "gifs")
    os.makedirs(gif_dir, exist_ok=True)
    plan = {"cooperating": ("dark_palace_clean", case_cooperating, "cooperating_dark_palace"),
            "softlock": ("plates_softlock", case_softlock, "softlock_plates"),
            "exploit": ("box_exploit", case_exploit, "exploit_box"),
            "solo": ("dark_palace_solo", case_solo, "solo_dark_palace")}
    for case in a.cases:
        level, fn, name = plan[case]
        if a.scripted and case in ("exploit", "solo"):
            print(f"[skip] {case}: needs trained checkpoints (drop --scripted)")
            continue
        try:
            if a.scripted:
                env, policy = make_env(level), scripted_policy
            else:
                from eval.detect_flaws import load_pair
                from eval.detect_box_flaws import load_pair_from
                if case == "solo":
                    env, agents = load_pair_from(level, level + "__alone", a.seed, a.out)
                    policy = torch_policy(agents, a.greedy, rng, psyche_only=True)
                else:
                    env, agents = load_pair(level, a.seed, a.out)
                    policy = torch_policy(agents, a.greedy, rng)
        except FileNotFoundError as e:
            print(f"[skip] {case}: checkpoint not found ({e.filename})")
            continue
        frames = fn(env, policy, rng)
        if frames is None:
            print(f"[fail] {case}: no matching episode found; try another --seed or drop --greedy")
            continue
        path = os.path.join(gif_dir, name + ".gif")
        save_gif(frames, path, fps=a.fps)
        print(f"[ok]   {case}: {path}  ({len(frames)} frames)")


if __name__ == "__main__":
    main()
