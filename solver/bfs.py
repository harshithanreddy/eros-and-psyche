"""Exact ground-truth solver for Level 1 (and template for Levels 2-3).

Joint state = (psyche_pos, eros_pos). The last Eros signal is deliberately NOT
part of the state: in Level 1 signals only change what Psyche *observes*, never
the physics, so reachability and shortest paths are identical with or without
it. (Levels 2-3 add door/plate/lever flags to the state tuple.)

Pit semantics mirror the env: entering a pit ends the episode, so pit states
are terminal failures and are never expanded.

Ground-truth labels produced per level:
  solvable        : goal reachable from start under a given pit layout
  min_steps       : shortest joint makespan (agents move simultaneously)
  softlocked      : reachable non-terminal states from which goal is unreachable
  solo_solvable   : Psyche can reach an exit using ONLY information she has
                    (walls + her position), i.e. a route that avoids every
                    pit-candidate tile. If true, Eros's pit knowledge is not
                    actually needed -> design flaw.
  shortcut        : geometric minimum makespan (no pits) is below the
                    designer's intended_steps.
"""
from collections import deque
import numpy as np

from envs.dark_palace import parse_grid, MOVES
from envs.levels import LevelSpec

MOVE_SET = MOVES[:4] + [(0, 0)]


def _neighbors(walls, pos):
    h, w = walls.shape
    r, c = pos
    out = []
    for dr, dc in MOVE_SET:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w and not walls[nr, nc]:
            out.append((nr, nc))
    return out


def analyze_layout(spec: LevelSpec, pits=None):
    """Exact BFS over joint states for one pit layout (pits=None -> no pits)."""
    walls, cand, exits, start = parse_grid(spec.grid)
    pits = np.zeros_like(walls) if pits is None else pits
    s0 = (start["psyche"], start["eros"])

    def is_goal(s):
        return exits[s[0]] and exits[s[1]] and not pits[s[0]] and not pits[s[1]]

    dist = {s0: 0}
    succ = {}
    q = deque([s0])
    while q:
        s = q.popleft()
        if pits[s[0]] or pits[s[1]] or is_goal(s):
            succ[s] = []  # terminal
            continue
        nxt = set()
        for p2 in _neighbors(walls, s[0]):
            for e2 in _neighbors(walls, s[1]):
                nxt.add((p2, e2))
        succ[s] = list(nxt)
        for n in nxt:
            if n not in dist:
                dist[n] = dist[s] + 1
                q.append(n)

    goals = [s for s in dist if is_goal(s)]
    min_steps = min((dist[g] for g in goals), default=None)

    # reverse reachability to find softlocks
    pred = {s: [] for s in succ}
    for s, ns in succ.items():
        for n in ns:
            pred[n].append(s)
    can_win = set(goals)
    q = deque(goals)
    while q:
        s = q.popleft()
        for p in pred[s]:
            if p not in can_win:
                can_win.add(p)
                q.append(p)
    softlocked = [s for s in dist
                  if s not in can_win and not (pits[s[0]] or pits[s[1]])]
    return {
        "solvable": bool(goals),
        "min_steps": min_steps,
        "n_states": len(dist),
        "n_softlock_states": len(softlocked),
        "softlocked": bool(softlocked),
    }


def psyche_solo_blind(spec: LevelSpec):
    """Can Psyche reach an exit avoiding every pit-candidate tile (walls only)?"""
    walls, cand, exits, start = parse_grid(spec.grid)
    seen = {start["psyche"]}
    q = deque([start["psyche"]])
    while q:
        s = q.popleft()
        if exits[s]:
            return True
        for n in _neighbors(walls, s):
            if n not in seen and not cand[n]:
                seen.add(n)
                q.append(n)
    return False


def label_level(spec: LevelSpec):
    """Ground-truth design-flaw labels for a level (the numbers eval/ scores against)."""
    geo = analyze_layout(spec, None)
    return {
        "level": spec.name,
        "solo_solvable": psyche_solo_blind(spec),
        "geometric_min_steps": geo["min_steps"],
        "shortcut": geo["min_steps"] < spec.intended_steps,
        "softlock_possible": geo["softlocked"],
        "designer_flaw_label": spec.flaw,
    }


if __name__ == "__main__":
    from envs.levels import LEVELS
    for spec in LEVELS.values():
        print(label_level(spec))
