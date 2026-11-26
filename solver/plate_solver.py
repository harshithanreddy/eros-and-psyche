"""Exact solver / ground-truth labeller for Level 2.

Joint state = (psyche_pos, eros_pos). Door status is a pure function of positions
(momentary plates), so no extra flags are needed. Transitions come from
envs.plate_rules.step_positions, the same function the environment uses.

Labels
  solvable            goal reachable from start
  min_steps           optimal joint makespan
  softlock            reachable states from which the goal is unreachable (solvable level, bad traps)
  psyche_solo         Psyche reaches an exit with Eros frozen at his start tile
  eros_solo           same, roles swapped
"""
from collections import deque
from functools import lru_cache

from envs.plate_rules import ACTIONS, parse_plate_grid, step_positions, move, open_ids


def _goal(L, s):
    return bool(L.exits[s[0]] and L.exits[s[1]])


@lru_cache(maxsize=None)
def _graph(spec):
    L = parse_plate_grid(spec.grid)
    s0 = (L.starts["psyche"], L.starts["eros"])
    succ, seen, q = {}, {s0}, deque([s0])
    while q:
        s = q.popleft()
        if _goal(L, s):
            succ[s] = ()
            continue
        nxt = {step_positions(L, s[0], s[1], pa, ea) for pa in ACTIONS for ea in ACTIONS}
        succ[s] = tuple(nxt)
        for n in nxt:
            if n not in seen:
                seen.add(n)
                q.append(n)
    return L, s0, succ


@lru_cache(maxsize=None)
def goal_distance_table(spec):
    """dist-to-goal for every state reachable from start (used to generate the guide)."""
    L, s0, succ = _graph(spec)
    pred = {s: [] for s in succ}
    for s, ns in succ.items():
        for n in ns:
            pred[n].append(s)
    dist = {s: 0 for s in succ if _goal(L, s)}
    q = deque(dist)
    while q:
        s = q.popleft()
        for p in pred[s]:
            if p not in dist:
                dist[p] = dist[s] + 1
                q.append(p)
    return dist


def _solo(spec, who):
    L = parse_plate_grid(spec.grid)
    fixed = L.starts["eros" if who == "psyche" else "psyche"]
    start = L.starts[who]
    seen, q = {start}, deque([start])
    while q:
        pos = q.popleft()
        if L.exits[pos]:
            return True
        o = open_ids(L, pos, fixed)
        for a in (0, 1, 2, 3):
            n = move(L, pos, a, o)
            if n not in seen:
                seen.add(n)
                q.append(n)
    return False


def label_plate_level(spec):
    L, s0, succ = _graph(spec)
    dist = goal_distance_table(spec)
    softlocked = [s for s in succ if s not in dist]
    return {
        "level": spec.name,
        "solvable": s0 in dist,
        "min_steps": dist.get(s0),
        "n_states": len(succ),
        "n_softlock_states": len(softlocked),
        "softlock": bool(softlocked) and s0 in dist,
        "psyche_solo": _solo(spec, "psyche"),
        "eros_solo": _solo(spec, "eros"),
        "designer_flaw_label": spec.flaw,
    }


if __name__ == "__main__":
    from envs.plate_levels import PLATE_LEVELS
    for spec in PLATE_LEVELS.values():
        print(label_plate_level(spec))
