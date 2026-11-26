"""Scripted Eros+Psyche pair: proves each level is solvable via signalling.

Protocol (hand-assigned here; the RL agents must discover their own):
  signal k  ->  Psyche moves in direction k (0 up, 1 down, 2 left, 3 right)
Eros knows the pits, plans a pit-free route for Psyche, and emits the move she
should take on her NEXT step (Psyche sees the signal one step late).
"""
import numpy as np
from collections import deque

from envs.dark_palace import DarkPalaceEnv, MOVES, N_MOVES, NO_SIGNAL


def safe_path(env, src, goals):
    q, prev = deque([src]), {src: None}
    while q:
        s = q.popleft()
        if s in goals:
            path = []
            while prev[s] is not None:
                s, a = prev[s][0], prev[s][1]
                path.append(a)
            return path[::-1]
        for a, (dr, dc) in enumerate(MOVES[:4]):
            n = (s[0] + dr, s[1] + dc)
            if not env.walls[n] and not env.pits[n] and n not in prev:
                prev[n] = (s, a)
                q.append(n)
    return None


def scripted_actions(env):
    """Stateless scripted Eros action (move + 6*signal) from the current env state.

    Eros predicts where blind Psyche will stand after she obeys the signal he sent
    last step, then signals the first move of a pit-free route from there
    (0 up, 1 down, 2 left, 3 right). On an exit tile he signals 3 (bump east wall,
    i.e. "stay"). Replans every step, so it still works if Psyche disobeys.
    """
    exits = {tuple(x) for x in np.argwhere(env.exits)}
    ps = env.pos["psyche"]
    pred = ps
    if env.last_signal < 4:
        dr, dc = MOVES[env.last_signal]
        n = (ps[0] + dr, ps[1] + dc)
        pred = ps if env.walls[n] else n
    route = safe_path(env, pred, exits)
    sig = route[0] if route else 3
    e_route = safe_path(env, env.pos["eros"], exits)
    e_move = e_route[0] if e_route else 5
    return e_move + N_MOVES * sig


def run_episode(env, seed=0, frames=None):
    env.reset(seed=seed)
    exits = [tuple(x) for x in np.argwhere(env.exits)]
    p_route = safe_path(env, env.pos["psyche"], set(exits)) or []
    p_goal = env.pos["psyche"]
    for a in p_route:
        dr, dc = MOVES[a]; p_goal = (p_goal[0] + dr, p_goal[1] + dc)
    e_route = safe_path(env, env.pos["eros"], set(exits) - {p_goal}) or []
    sig_prev = NO_SIGNAL
    info = {}
    if frames is not None:
        frames.append(env.render())
    t = 0
    while env.agents:
        # Psyche (blind) does what the last signal said; waits before hearing anything.
        p_act = sig_prev if sig_prev < 4 else 5
        # Eros emits route[t]; after the route ends he sends "right" (bumps the east
        # wall beside both exits), which parks Psyche on her exit tile.
        sig_now = p_route[t] if t < len(p_route) else 3
        e_move = e_route[t] if t < len(e_route) else 5
        obs, r, term, trunc, infos = env.step({"psyche": p_act, "eros": e_move + N_MOVES * sig_now})
        sig_prev = sig_now
        t += 1
        info = infos["psyche"]
        if frames is not None:
            frames.append(env.render())
    return info


if __name__ == "__main__":
    import sys
    from envs.levels import LEVELS
    for name in LEVELS:
        env = DarkPalaceEnv(name)
        out = [run_episode(env, seed=s)["outcome"] for s in range(50)]
        print(name, {k: out.count(k) for k in set(out)})
